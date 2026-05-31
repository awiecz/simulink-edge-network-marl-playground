# Simulink Edge Network MARL Playground

> Multi-Agent Reinforcement Learning for packet-offload routing on a Simulink/SimEvents edge networks. Trained with [EPyMARL](https://github.com/uoe-agents/epymarl) and optionally guided by an LLM reward shaper.

## Overview

Five edge nodes (A–E) sit in a ring topology. Each node receives a stream of packets and decides per-step how much of its load to process locally vs. offload to a neighbour. Agents are rewarded for keeping queue latency low and drops at zero. The simulation runs in **MATLAB Simulink + SimEvents**; the policy is trained in Python with **EPyMARL** (QMIX, IQL, VDN, IPPO, MAPPO, plus a random baseline). An optional component invokes an **LLM** after each step to produce a per-agent auxiliary reward injected into the Q-value targets.

This repository was developed for a Winter 2026 thesis work. The related thesis is a research project detailing how Multi-Agent Reinforcement Learning (MARL) can improve the performance of edge network systems. In addition, an LLM integration was investigated to further improve performance. There are many applications in which LLMs can affect MARL systems; reward shaping was chosen here because it is a simple implementation in which the LLM's role can be immediately observed. It allows the LLM's impact to be safely controlled, preventing it from diluting the environment or the agents' learning.



## Repository layout

```
.
├── docs/                 ← setup guide, architecture notes
├── simulink/             ← Simulink models (.slx) and MATLAB env/decision functions
├── src/marl_edge/        ← Python package: MATLAB engine bridge, LLM reward shaper
├── epymarl_overlay/      ← drop-in configs + patches for a fresh EPyMARL clone
├── scripts/              ← setup, train, evaluate, plot, smoke-test helpers (Win + *nix)
├── examples/             ← curated training runs and result plots
└── .github/              ← CI workflow (Python lint)
```

## Quick start

**Windows (PowerShell):**

```powershell
# 1. clone this repo
git clone https://github.com/awiecz/simulink-edge-network-marl-playground
cd simulink-edge-network-marl-playground

# 2. one-shot setup: venv + deps + clone EPyMARL + apply overlay
.\scripts\setup.ps1

# 3. install the MATLAB Engine for Python (matches your MATLAB version)
.\.venv\Scripts\Activate.ps1
pip install matlabengine==25.2.* 

# 4. verify the Simulink <-> Python wiring, then train
python scripts\smoke_test.py
.\scripts\train.ps1 edge_qmix edge_network
```

> If a `.ps1` script is blocked, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first (session-only).

**Linux / macOS:**

```bash
git clone https://github.com/awiecz/simulink-edge-network-marl-playground
cd simulink-edge-network-marl-playground
./scripts/setup.sh                         # venv + deps + EPyMARL + overlay
source .venv/bin/activate
pip install matlabengine==24.2.*           # match your MATLAB version
python scripts/smoke_test.py
./scripts/train.sh edge_qmix edge_network
```

For a more detailed walkthrough, please see the [installation guide](docs/install.md).

## Requirements

- **MATLAB** R2023a or newer with **Simulink** and **SimEvents** toolboxes.
- **MATLAB Engine API for Python** — install steps in [docs/install.md](docs/install.md).
- **Python 3.10–3.12** from [python.org](https://www.python.org/downloads/) (the Microsoft Store build cannot host the MATLAB engine).
- **EPyMARL** (cloned separately — handled by `setup.ps1` / `setup.sh`).
- *(Optional)* **OpenAI API key** in `.env` for the LLM reward shaper (the train wrappers load `.env` automatically).

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│  EPyMARL (your clone)                                    │
│  ┌───────────────┐   step / reset   ┌─────────────────┐ │
│  │  MARL learner │ ◄──────────────► │ EdgeNetworkEnv  │ │
│  │  (QMIX / IQL) │                  │  (overlay/envs) │ │
│  └───────────────┘                  └────────┬────────┘ │
│          ▲                                   │          │
│          │ llm_bonus (optional)               │ obs/act  │
│  ┌───────┴───────┐                  ┌────────▼────────┐ │
│  │ LLMRewardShaper│                 │  SimulinkEnv    │ │
│  │ (GPT-4o-mini) │                  │  (src/marl_edge)│ │
│  └───────────────┘                  └────────┬────────┘ │
└───────────────────────────────────────────────┼─────────┘
                              MATLAB Engine API │
                         ┌─────────────────────▼──────────┐
                         │  Simulink / SimEvents model     │
                         │  edge_network[_complex].slx     │
                         └────────────────────────────────┘
```


## Acknowledgements

This project depends on but does **not** redistribute [EPyMARL](https://github.com/uoe-agents/epymarl) (Apache-2.0). All EPyMARL credit belongs to its original authors.

## License

MIT — see [LICENSE](LICENSE).
