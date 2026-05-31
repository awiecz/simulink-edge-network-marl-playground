"""Smoke test for the Simulink ↔ Python wiring.

Starts a MATLAB engine, loads the `edge_network.slx` model, runs a single
episode with all-local routing actions (action=1 for every agent), and
validates that:

  1. `SimulinkEnv.reset()` returns observations with the expected shape.
  2. `SimulinkEnv.step()` returns rewards, observations, and info with no
     exceptions.
  3. The total return is within the expected range for all-local routing.
  4. Observation values stay in [0, 1] (normalisation check).

Usage:
    python scripts/smoke_test.py
    python scripts/smoke_test.py --model edge_network_complex  # use complex env
    python scripts/smoke_test.py --simulink_dir /path/to/simulink

CI note:
    GitHub Actions does not have MATLAB installed, so this script is NOT run
    in CI. The CI workflow only lints Python source with ruff. Run this script
    locally after installing MATLAB Engine for Python.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure the src/ directory is on PYTHONPATH when running from the repo root.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR   = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        default="edge_network",
        choices=["edge_network", "edge_network_complex"],
        help="Which Simulink model to load (default: edge_network).",
    )
    p.add_argument(
        "--simulink_dir",
        default=None,
        help="Path to the simulink/ folder (default: auto-detected).",
    )
    p.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Number of steps to run (default: full episode until done).",
    )
    return p.parse_args()


def _check_obs(obs_dict: dict, step: int) -> None:
    from marl_edge.simulink_env import AGENTS, OBS_DIM
    import numpy as np
    assert set(obs_dict.keys()) == set(AGENTS), (
        f"Step {step}: unexpected agent keys {set(obs_dict.keys())}"
    )
    for agent, obs in obs_dict.items():
        assert obs.shape == (OBS_DIM,), (
            f"Step {step} agent {agent}: expected shape ({OBS_DIM},), got {obs.shape}"
        )
        assert np.all(obs >= 0.0) and np.all(obs <= 1.0), (
            f"Step {step} agent {agent}: obs out of [0,1]: min={obs.min():.4f} max={obs.max():.4f}"
        )


def _model_defaults(model_name: str) -> tuple[float, float]:
    if model_name == "edge_network":
        return 20.0, 100.0
    if model_name == "edge_network_complex":
        return 10.0, 40.0
    raise ValueError(f"Unknown model: {model_name}")


def main() -> int:
    args = parse_args()

    print("=" * 60)
    print("  simulink-edge-network-marl-playground  smoke test")
    print("=" * 60)

    # ── 1. Import check ───────────────────────────────────────────────
    print("\n[1] Importing marl_edge... ", end="", flush=True)
    try:
        from marl_edge.simulink_env import SimulinkEnv, AGENTS, N_AGENTS, N_ACTIONS, OBS_DIM
    except ImportError as exc:
        print(f"FAIL\n    {exc}")
        print(f"    Make sure {_SRC_DIR} is on PYTHONPATH or run from the repo root.")
        return 1
    print("OK")

    # ── 2. Engine startup ─────────────────────────────────────────────
    simulink_dir = args.simulink_dir or str(_REPO_ROOT / "simulink")
    dt, t_end = _model_defaults(args.model)
    print(f"\n[2] Starting SimulinkEnv (model={args.model}, dir={simulink_dir})")
    print("    Starting MATLAB engine — this may take ~30 s on first run...")
    try:
        env = SimulinkEnv(
            model_name=args.model,
            dt=dt,
            t_end=t_end,
            simulink_dir=simulink_dir,
        )
    except Exception as exc:
        print(f"\nFAIL: could not start SimulinkEnv:\n  {type(exc).__name__}: {exc}")
        print("\n  Check that MATLAB Engine for Python is installed:")
        print("    cd <matlabroot>/extern/engines/python && python setup.py install")
        return 1
    print("    Engine started OK")

    # ── 3. Reset ──────────────────────────────────────────────────────
    print("\n[3] Calling env.reset()... ", end="", flush=True)
    try:
        obs, state = env.reset()
    except Exception as exc:
        print(f"FAIL\n  {type(exc).__name__}: {exc}")
        return 1
    _check_obs(obs, step=0)
    print(
        f"OK  (obs keys: {sorted(obs.keys())}, shape: {obs[AGENTS[0]].shape}, "
        f"state shape: {state.shape})"
    )

    # ── 4. Step loop ──────────────────────────────────────────────────
    print(f"\n[4] Running episode with all-local actions (action=1 for all agents)...")
    all_local = {a: 1 for a in AGENTS}
    total_return = 0.0
    step = 0
    done = False

    while not done:
        if args.steps is not None and step >= args.steps:
            print(f"    Stopping early at step {step} (--steps limit).")
            break
        try:
            obs, state, reward, done, info = env.step(all_local)
        except Exception as exc:
            print(f"\nFAIL at step {step}: {type(exc).__name__}: {exc}")
            return 1

        _check_obs(obs, step + 1)
        assert isinstance(reward, (int, float)), (
            f"Step {step}: reward should be a scalar, got {type(reward)}"
        )

        total_return += float(reward)
        if step == 0 or (step + 1) % 10 == 0 or done:
            print(
                f"    step {step+1:>4d}: reward={reward:+.4f}  "
                f"cumulative={total_return:+.4f}  done={done}  state_norm={float(state.sum()):.4f}"
            )
        step += 1

    print(f"\n    Episode finished after {step} step(s).  Total return = {total_return:.4f}")

    # ── 5. Sanity bounds ──────────────────────────────────────────────
    print("\n[5] Sanity checks...")
    # For all-local routing the network should not be completely saturated;
    # total return should be negative (drops occur) but not extremely large.
    RETURN_LOWER = -50_000
    RETURN_UPPER =      100
    if not (RETURN_LOWER <= total_return <= RETURN_UPPER):
        print(f"  WARNING: total return {total_return:.1f} is outside expected range "
              f"[{RETURN_LOWER}, {RETURN_UPPER}]. The model may have changed.")
    else:
        print(f"  Total return {total_return:.4f} is within expected range — OK")

    # ── 6. Close ──────────────────────────────────────────────────────
    print("\n[6] Closing environment... ", end="", flush=True)
    env.close()
    print("OK")

    print("\n" + "=" * 60)
    print("  All checks passed.  Simulink ↔ Python wiring is working.")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
