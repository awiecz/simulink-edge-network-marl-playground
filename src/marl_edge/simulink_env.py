"""MATLAB engine bridge for the Simulink edge-network model.

This module starts a MATLAB engine, points it at the `simulink/` folder,
and exposes a tiny gym-like API (`reset`, `step`, `close`) that wraps the
`env_reset.m` and `env_step.m` functions.

It does NOT depend on EPyMARL — keep it that way so the Simulink side
can be exercised standalone (see `scripts/smoke_test.py`).
"""

from __future__ import annotations

import logging
import os
from typing import Mapping, Sequence

import numpy as np

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────
AGENTS: tuple[str, ...] = ("A", "B", "C", "D", "E")
N_AGENTS = 5
N_ACTIONS = 5  # 1-indexed MATLAB actions: 1=local … 5=full offload
OBS_DIM = 7  # per-agent: w, s, l, d, drop, qNb1, qNb2
STATE_DIM = OBS_DIM * N_AGENTS  # 35

# Normalisation caps — clip raw values from Simulink to [0, 1].
_W_CAP = 10.0  # max queue wait / service / link time (seconds)
_D_CAP = 800.0  # max cumulative departures per episode
_DROP_CAP = 200.0  # max cumulative drops per episode

# Default Simulink folder lives next to this package.
_DEFAULT_SIMULINK_DIR = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "simulink")
)


def _compute_drop_thresholds(q_caps: Mapping[str, float]) -> dict[int, int]:
    """Per-node safety-drop thresholds for `EdgeDecisionA.PacketEntry`.

    Drops kick in once a node's queue length crosses 25% of its capacity
    (with a hard floor of 3). The 25% factor is a conservative headroom
    that accounts for SimEvents' stale `qLen` problem under simultaneous
    arrivals.
    """
    node_ids = {a: i + 1 for i, a in enumerate(AGENTS)}
    return {
        node_ids[name]: max(3, int(cap * 0.25))
        for name, cap in q_caps.items()
    }


def _norm(v: float, cap: float) -> float:
    """Clip a raw scalar value and normalise it to [0, 1]."""
    return float(np.clip(float(v), 0.0, cap) / cap)


def obs_struct_to_arrays(
    obs: Mapping[str, float], q_caps: Mapping[str, float]
) -> dict[str, np.ndarray]:
    """Convert the MATLAB obs struct into per-agent normalised numpy arrays.

    Each output vector has shape `(OBS_DIM,)` and lies in [0, 1].
    """

    def _vec(w, s, lq, d, drop, q_nb1, cap_nb1, q_nb2, cap_nb2):
        return np.array(
            [
                _norm(w, _W_CAP),
                _norm(s, _W_CAP),
                _norm(lq, _W_CAP),
                _norm(d, _D_CAP),
                _norm(drop, _DROP_CAP),
                _norm(q_nb1, cap_nb1),
                _norm(q_nb2, cap_nb2),
            ],
            dtype=np.float32,
        )

    # Ring topology neighbours:
    # A→(B,E), B→(A,C), C→(B,D), D→(C,E), E→(D,A)
    qc = {k: float(v) for k, v in q_caps.items()}
    return {
        "A": _vec(obs["wA"], obs["sA"], obs["lA"], obs["dA"], obs["dropA"],
                  obs["qB"], qc["B"], obs["qE"], qc["E"]),
        "B": _vec(obs["wB"], obs["sB"], obs["lB"], obs["dB"], obs["dropB"],
                  obs["qA"], qc["A"], obs["qC"], qc["C"]),
        "C": _vec(obs["wC"], obs["sC"], obs["lC"], obs["dC"], obs["dropC"],
                  obs["qB"], qc["B"], obs["qD"], qc["D"]),
        "D": _vec(obs["wD"], obs["sD"], obs["lD"], obs["dD"], obs["dropD"],
                  obs["qC"], qc["C"], obs["qE"], qc["E"]),
        "E": _vec(obs["wE"], obs["sE"], obs["lE"], obs["dE"], obs["dropE"],
                  obs["qD"], qc["D"], obs["qA"], qc["A"]),
    }


def obs_struct_to_state(
    obs: Mapping[str, float], q_caps: Mapping[str, float]
) -> np.ndarray:
    """Concatenate all agent observations into a global state vector."""
    arrays = obs_struct_to_arrays(obs, q_caps)
    return np.concatenate([arrays[a] for a in AGENTS]).astype(np.float32)


_INFO_FIELDS = (
    "stepLatency", "stepDeparted",
    "LA", "LB", "LC", "LD", "LE",
    "lA", "lB", "lC", "lD", "lE",
    "t0", "t1",
    "stepDropA", "stepDropB", "stepDropC", "stepDropD", "stepDropE",
    "stepDrops", "stepDropRate", "dropTot",
    "rewardA", "rewardB", "rewardC", "rewardD", "rewardE",
    "echoActA", "echoActB", "echoActC", "echoActD", "echoActE",
)


def _matlab_struct_to_dict(struct) -> dict[str, float]:
    """Convert the MATLAB info struct returned by env_step into a Python dict."""
    return {f: float(struct[f]) for f in _INFO_FIELDS}


# ── Environment wrapper ─────────────────────────────────────────────


class SimulinkEnv:
    """Python wrapper around `env_reset.m` / `env_step.m`.

    Parameters
    ----------
    model_name :
        Simulink model file name (without `.slx`), e.g. ``"edge_network"``.
    dt :
        Simulation step size in seconds.
    t_end :
        Episode length in seconds.
    q_cap :
        Fallback uniform queue capacity used when ``q_caps`` is ``None``.
    q_caps :
        Per-node queue capacity dict, e.g. ``{"A": 25, "B": 20, ...}``.
        When provided, this also configures the per-node safety-drop
        thresholds used by ``EdgeDecisionA.PacketEntry``.
    simulink_dir :
        Directory containing the ``.slx`` models and ``.m`` helpers. Defaults
        to ``<package_root>/../simulink``. Override via the
        ``MARL_EDGE_SIMULINK_DIR`` environment variable for non-standard
        layouts.
    """

    def __init__(
        self,
        model_name: str,
        dt: float,
        t_end: float,
        q_cap: float = 40.0,
        q_caps: Mapping[str, float] | None = None,
        simulink_dir: str | None = None,
    ) -> None:
        # Lazy import — keeps `import marl_edge` cheap and lets users explore
        # the package without a MATLAB engine on their machine.
        import matlab.engine  # type: ignore[import-not-found]

        self.model_name = model_name
        self.dt = float(dt)
        self.t_end = float(t_end)
        self.q_cap = float(q_cap)
        self.q_caps: dict[str, float] = (
            {k: float(v) for k, v in q_caps.items()}
            if q_caps is not None
            else {a: float(q_cap) for a in AGENTS}
        )

        sim_dir = (
            simulink_dir
            or os.environ.get("MARL_EDGE_SIMULINK_DIR")
            or _DEFAULT_SIMULINK_DIR
        )
        if not os.path.isdir(sim_dir):
            raise FileNotFoundError(
                f"Simulink directory not found: {sim_dir!r}. "
                "Set MARL_EDGE_SIMULINK_DIR or pass simulink_dir=..."
            )
        self.simulink_dir = sim_dir

        logger.info("Starting MATLAB engine...")
        self.eng = matlab.engine.start_matlab()
        self.eng.addpath(self.simulink_dir, nargout=0)
        self.eng.eval("rehash path", nargout=0)

        # Push per-node queue caps (Simulink reads `Q_cap_<X>`).
        for node, cap in self.q_caps.items():
            self.eng.workspace[f"Q_cap_{node}"] = float(cap)

        # Push per-node drop safety thresholds (`get_drop_threshold.m`
        # reads `T_DROP_SAFE_<id>`).
        for nid, t in _compute_drop_thresholds(self.q_caps).items():
            self.eng.workspace[f"T_DROP_SAFE_{nid}"] = float(t)

        logger.info("Per-node Q_caps: %s", self.q_caps)

        self._env = None  # MATLAB env struct (passed back each call)

    # ── core API ────────────────────────────────────────────────────

    def reset(self, seed: int = -1) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Reset Simulink to t=0.

        Parameters
        ----------
        seed :
            Per-episode RNG seed passed to ``env_reset.m``. Use ``-1`` to
            keep MATLAB's current RNG state.

        Returns
        -------
        agent_obs :
            Per-agent observation dict.
        state :
            Concatenated global state vector.
        """
        try:
            self._env, obs = self.eng.feval(
                "env_reset",
                self.model_name,
                self.dt,
                self.t_end,
                float(seed),
                nargout=2,
            )
            return (
                obs_struct_to_arrays(obs, self.q_caps),
                obs_struct_to_state(obs, self.q_caps),
            )
        except Exception:
            logger.exception("env_reset failed")
            raise

    def step(
        self, actions: Mapping[str, int] | Sequence[int]
    ) -> tuple[dict[str, np.ndarray], np.ndarray, float, bool, dict[str, float]]:
        """Advance the simulation by one ``dt`` step.

        ``actions`` may be a dict ``{"A": 1, ..., "E": 5}`` or an ordered
        sequence ``[actA, actB, actC, actD, actE]``. Actions are 1-indexed
        to match MATLAB conventions.
        """
        import matlab  # type: ignore[import-not-found]

        if isinstance(actions, Mapping):
            act_list = [int(actions[a]) for a in AGENTS]
        else:
            act_list = [int(a) for a in actions]

        try:
            result = self.eng.feval(
                "env_step",
                self._env,
                matlab.double(act_list),
                nargout=5,
            )
            if result is None:
                raise RuntimeError("env_step returned None")
            self._env, obs, r, done, info = result
            return (
                obs_struct_to_arrays(obs, self.q_caps),
                obs_struct_to_state(obs, self.q_caps),
                float(r),
                bool(done),
                _matlab_struct_to_dict(info),
            )
        except Exception:
            logger.exception("env_step failed with actions %s", act_list)
            raise

    def close(self) -> None:
        logger.info("Closing MATLAB engine.")
        try:
            self.eng.quit()
        except Exception:
            logger.exception("MATLAB engine quit() raised")
