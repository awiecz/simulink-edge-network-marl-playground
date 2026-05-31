# Patch: `epymarl/src/run.py`

This file receives **two** edits from the overlay installer.

## 1. LLM bonus scheme entry

Adds a per-agent `llm_bonus` field to the replay-buffer scheme so the learner
can read it back during target computation.

**Anchor:** the existing line that sets `scheme["reward"]` for the per-agent case.

**Inserted block** (added immediately after the `reward` scheme entry):

```python
if getattr(args, "llm_shaping", False):
    scheme["llm_bonus"] = {"vshape": (args.n_agents,)}
```

## 2. Windows-safe `unique_token`

Upstream builds `unique_token` from `datetime.datetime.now()`, e.g.
`edge_qmix_seed1_edge_network_2026-05-31 17:00:43.018009`. That string contains
a colon (`:`) and a space — **both illegal in Windows directory names**. Because
`unique_token` becomes a folder under `results/models/`, the first checkpoint
save crashes with:

```
OSError: [WinError 123] The filename, directory name, or volume label syntax is incorrect
```

**Anchor:** the line `args.unique_token = unique_token`.

**Inserted block** (added immediately *before* the anchor, so the token is
sanitised before it is assigned and used as a path):

```python
unique_token = unique_token.replace(":", "-").replace(" ", "_")
```

This is a no-op on Linux/macOS (those characters are merely replaced, the path
stays unique) and fixes the crash on Windows.

---

Both edits are guarded by `# >>> marl-edge overlay >>>` sentinels, so
re-running the installer skips any block already present.

