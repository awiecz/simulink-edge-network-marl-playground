# Simulink + MATLAB layer

The MATLAB/Simulink half of the project. The Python side (under `../src/marl_edge/`) calls into these via the MATLAB Engine API.

## Files

### Simulink models

| File | Description |
| --- | --- |
| `edge_network.slx` | Simple ring of 5 edge nodes with uniform queue capacities. Good for first-time runs and sanity checks. |
| `edge_network_complex.slx` | Heterogeneous queue capacities and processing rates per node. Used for the headline results. |

### Environment API (called from Python)

| File | Description |
| --- | --- |
| `env_reset.m` | Loads the model (once per session), seeds the RNG, caches a clean `t=0` SimState, and returns the initial observation struct. |
| `env_step.m` | Injects per-node actions, advances the simulation by `dt` seconds, and returns `(env, obs, reward, done, info)`. Owns the reward function. |

### Per-packet decision logic (called from inside the SimEvents model)

| File | Description |
| --- | --- |
| `EdgeDecisionA.m` | The `matlab.DiscreteEventSystem` block that lives on every edge node. Decides per packet whether to serve locally, offload to a neighbour, or drop. |
| `agent_decision_matlab.m` | Pure-MATLAB stochastic routing: rolls offload probability for the current action, then picks the better neighbour by effective wait. |
| `get_edge_action.m` | Reads the current action for a node (`EDGE_ACT_A`..`EDGE_ACT_E`) from the base workspace. |
| `set_edge_actions.m` | Pushes `EDGE_ACT_A`..`EDGE_ACT_E` into the base workspace; called by `env_step.m` immediately before each `sim()`. |
| `get_drop_threshold.m` | Returns the per-node safety-drop threshold (`T_DROP_SAFE_<id>`) configured by the Python wrapper. |

### Diagnostics

| File | Description |
| --- | --- |
| `track_routing.m` | Increments `EDGE_ROUTE_COUNTS` (one bucket per output port) and tracks `EDGE_QLEN_MAX`. |
| `get_route_stats.m` | Reads back the diagnostic counters at the end of an episode. |

## Workspace contract

Variables that flow between Python ↔ MATLAB ↔ SimEvents (all stored in MATLAB's base workspace):

| Variable | Owner | Purpose |
| --- | --- | --- |
| `EDGE_ACT_A`..`EDGE_ACT_E` | `set_edge_actions.m` | The action chosen by each agent for the current step. |
| `T_DROP_SAFE_1`..`T_DROP_SAFE_5` | Python `SimulinkEnv` | Per-node safety-drop threshold. |
| `Q_cap_A`..`Q_cap_E` | Python `SimulinkEnv` | Per-node queue capacities (only when heterogeneous). |
| `qNb_X_last`, `lNb_X_last` | `env_step.m` | Last step's queue length / link delay for each node. |
| `marl_sim_x`, `marl_sim_x0` | `env_reset.m` / `env_step.m` | Cached SimState snapshots for fast mid-simulation resumption. |
| `EDGE_ROUTE_COUNTS`, `EDGE_QLEN_MAX` | `track_routing.m` | Per-episode routing diagnostics. |

## Running standalone (no Python)

You can open either `.slx` file directly in Simulink and run it. The decision blocks fall back to reading `actA`..`actE` from the base workspace (set in the model `InitFcn`), and `track_routing.m` self-initialises its diagnostics.
