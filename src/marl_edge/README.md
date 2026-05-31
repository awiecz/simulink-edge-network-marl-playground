# marl_edge — Python core

This is the importable Python package. It is intentionally kept free of
EPyMARL dependencies so the Simulink layer can be exercised standalone
(see `scripts/smoke_test.py` to run a standalone episode).

## Modules

| Module | Description |
| --- | --- |
| `simulink_env.SimulinkEnv` | Starts a MATLAB engine, addpath()s the `simulink/` folder, and exposes a small `reset`/`step`/`close` API around `env_reset.m` / `env_step.m`. Owns observation normalisation and per-node drop-threshold configuration. |
| `llm_reward_shaper.LLMRewardShaper` | Optional LLM-based per-agent reward shaper (used by the EPyMARL overlay; safe to ignore otherwise). Requires `openai>=1.0` and `OPENAI_API_KEY`. |

The EPyMARL `MultiAgentEnv` adapter that wraps `SimulinkEnv` lives in
`../epymarl_overlay/envs/edge_network_env.py` so this package stays
import-clean for users who only want to drive Simulink from Python.

## Locating the Simulink folder

`SimulinkEnv` resolves the simulink directory in this order:

1. The `simulink_dir=` constructor argument.
2. The `MARL_EDGE_SIMULINK_DIR` environment variable.
3. `<this-package>/../../simulink` (the default for a clone of this repo).
