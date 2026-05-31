"""EPyMARL `MultiAgentEnv` adapter for the Simulink edge network.

This module is installed into `epymarl/src/envs/edge_network_env.py` by
`epymarl_overlay/install_overlay.py`. It is a thin wrapper that:

1. Imports `SimulinkEnv` from the `marl_edge` package (this repo).
2. Exposes the EPyMARL `MultiAgentEnv` interface (obs, state, actions,
   episode bookkeeping).
3. Augments observations with a normalised episode-time channel.

It does NOT live under `src/marl_edge/` because it imports
`MultiAgentEnv` from EPyMARL — keeping it in the overlay folder means the
core package stays EPyMARL-free.
"""

from __future__ import annotations

import numpy as np

from envs.multiagentenv import MultiAgentEnv  # provided by EPyMARL

from marl_edge.simulink_env import (  # type: ignore[import-not-found]
    AGENTS,
    N_ACTIONS,
    N_AGENTS,
    SimulinkEnv,
)

# Observation: 7 raw MATLAB fields + 1 normalised episode timestep.
OBS_DIM = 8
STATE_DIM = OBS_DIM * N_AGENTS  # 40

# All 5 actions are always legal.
_ALL_AVAIL = [1] * N_ACTIONS


class EdgeNetworkEnv(MultiAgentEnv):
    """EPyMARL adapter for the Simulink edge-network model.

    Agents : A, B, C, D, E (5 edge nodes in ring topology).
    Actions: Discrete(5) per agent — 0=local … 4=full offload.
             EPyMARL is 0-indexed; this class converts to MATLAB 1-indexed.
    Obs    : 8 floats per agent  [w, s, l, d, drop, qNb1, qNb2, norm_t].
    State  : 40 floats — concatenation of all agent obs (mixing network only).
    Reward : single global scalar.
    """

    def __init__(
        self,
        model_name: str = "edge_network",
        dt: float = 10.0,
        t_end: float = 40.0,
        seed: int | None = None,
        q_cap: float = 20.0,
        q_caps: dict[str, float] | None = None,
        # EPyMARL reward config (forwarded but unused — env owns its reward).
        common_reward: bool = True,  # noqa: ARG002
        reward_scalarisation: str = "sum",  # noqa: ARG002
        **_: object,
    ) -> None:
        self._sim = SimulinkEnv(
            model_name=model_name,
            dt=dt,
            t_end=t_end,
            q_cap=q_cap,
            q_caps=q_caps,
        )
        self.episode_limit = int(t_end / dt)
        self.n_agents = N_AGENTS

        self._base_seed = int(seed) if seed is not None else 0
        self._episode_count = 0
        self._step = 0

        # Cache last obs so get_obs / get_state can be called any time.
        self._obs = {a: np.zeros(OBS_DIM, dtype=np.float32) for a in AGENTS}
        self._state = np.zeros(STATE_DIM, dtype=np.float32)

    # ── lifecycle ──────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        episode_seed = self._base_seed + self._episode_count
        self._episode_count += 1
        self._step = 0

        raw_obs, _ = self._sim.reset(seed=episode_seed)
        self._obs = self._augment_obs(raw_obs)
        self._state = self._build_state()
        return self.get_obs(), {}

    def step(self, actions):
        action_dict = {AGENTS[i]: int(actions[i]) + 1 for i in range(N_AGENTS)}
        raw_obs, _, reward, done, info = self._sim.step(action_dict)
        self._step += 1
        self._obs = self._augment_obs(raw_obs)
        self._state = self._build_state()
        return self.get_obs(), float(reward), bool(done), False, info

    # ── observation helpers ────────────────────────────────────────

    def _augment_obs(self, raw_obs):
        norm_t = np.float32(self._step / self.episode_limit)
        return {a: np.append(raw_obs[a], norm_t).astype(np.float32) for a in AGENTS}

    def _build_state(self):
        return np.concatenate([self._obs[a] for a in AGENTS]).astype(np.float32)

    # ── EPyMARL MultiAgentEnv interface ────────────────────────────

    def get_obs(self):
        return [self._obs[a].copy() for a in AGENTS]

    def get_obs_agent(self, agent_id):
        return self._obs[AGENTS[agent_id]].copy()

    def get_obs_size(self):
        return OBS_DIM

    def get_state(self):
        return self._state.copy()

    def get_state_size(self):
        return STATE_DIM

    def get_avail_actions(self):
        return [_ALL_AVAIL[:] for _ in range(N_AGENTS)]

    def get_avail_agent_actions(self, agent_id):
        return _ALL_AVAIL[:]

    def get_total_actions(self):
        return N_ACTIONS

    def get_stats(self):
        return {}

    def close(self):
        self._sim.close()

    def render(self):
        pass

    def seed(self, seed=None):
        pass

    def save_replay(self):
        pass
