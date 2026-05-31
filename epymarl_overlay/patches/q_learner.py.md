# Patch: `epymarl/src/learners/q_learner.py`

Injects the per-agent LLM shaping bonus directly into the value-function
target. This preserves the per-agent differential that an averaged scalar
bonus on the shared reward would collapse.

**Anchor:** the line that ends the standard target computation, immediately
before `if self.args.standardise_returns:`.

**Inserted block:**

```python
# Per-agent LLM shaping: add bonus directly to each agent's value target.
# This preserves the per-agent differential that averaging over a shared scalar would collapse.
if getattr(self.args, "llm_shaping", False):
    llm_bonus = batch["llm_bonus"][:, :-1].float()  # (B, T, n_agents)
    if self.args.standardise_rewards:
        # Scale bonus into the same normalised space as the rewards
        llm_bonus = llm_bonus / (th.sqrt(self.rew_ms.var) + 1e-8)
    targets = targets + llm_bonus
```
