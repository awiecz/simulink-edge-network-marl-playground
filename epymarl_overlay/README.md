# EPyMARL Overlay

This directory adds the `edge_network` environment and the optional LLM
reward-shaping feature to a stock [EPyMARL](https://github.com/uoe-agents/epymarl)
clone, **without redistributing EPyMARL itself**. You clone EPyMARL
separately, then point the installer at it.

## What gets installed

| Source (this repo)                                  | Destination (EPyMARL clone)              |
| --------------------------------------------------- | ---------------------------------------- |
| `epymarl_overlay/config/algs/edge_*.yaml`           | `src/config/algs/`                       |
| `epymarl_overlay/config/envs/edge_*.yaml`           | `src/config/envs/`                       |
| `epymarl_overlay/envs/edge_network_env.py`          | `src/envs/edge_network_env.py`           |
| `src/marl_edge/llm_reward_shaper.py`                | `src/utils/llm_reward_shaper.py`         |

In addition, the installer makes four small in-place edits to the EPyMARL
source (each guarded by `# >>> marl-edge overlay >>>` sentinel comments so
re-runs are no-ops):

| File                                | Edit                                            |
| ----------------------------------- | ----------------------------------------------- |
| `src/envs/__init__.py`              | Registers `edge_network` in `REGISTRY`          |
| `src/envs/__init__.py`              | Wraps the unconditional `SMACliteWrapper` import in `try/except` so SMAClite stays optional |
| `src/run.py`                        | Adds `llm_bonus` to the replay-buffer scheme    |
| `src/run.py`                        | Sanitises `unique_token` so model-save paths are valid on Windows |
| `src/runners/episode_runner.py`     | Imports + invokes `LLMRewardShaper`             |
| `src/learners/q_learner.py`         | Adds the per-agent bonus to Q-targets           |

The exact code blocks inserted are documented in [`patches/`](patches/).

> **Why the SMAClite edit?** Stock EPyMARL imports `smaclite` at the top of
> `envs/__init__.py`, so loading *any* environment fails with
> `ModuleNotFoundError: No module named 'smaclite'` unless you install the
> optional SMAC stack. The `edge_network` env never needs SMAClite, so the
> overlay makes that import optional. If you *do* want to run SMAClite
> environments, install it with
> `pip install git+https://github.com/uoe-agents/smaclite.git`.

## Idempotency & uninstalling

Re-running the installer is safe: every modification is gated by a sentinel
comment. To uninstall, delete the copied files and remove the blocks bracketed
by `# >>> marl-edge overlay >>>` and `# <<< marl-edge overlay <<<` from the
patched files (a small one-liner with `sed` / `Get-Content` works).

## Why an overlay, not a fork?

EPyMARL is licensed Apache-2.0; redistributing a modified copy is permitted
but adds maintenance burden and obscures attribution. Shipping just the
deltas keeps the credit boundary clean and lets you upgrade EPyMARL by
re-running the installer against a fresh clone.
