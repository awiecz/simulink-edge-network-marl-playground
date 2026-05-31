# Patch: `epymarl/src/runners/episode_runner.py`

Wires the `LLMRewardShaper` into the rollout loop so each transition stores a
per-agent shaping bonus alongside the environment reward. The bonus is **not**
added to the reward signal — it is injected only into the learner's Q-targets
(see `q_learner.py.md`). This keeps `episode_return` logs comparable across
shaped and unshaped runs.

**Inserted blocks:**

1. **Import** at the top of the file:
   ```python
   from utils.llm_reward_shaper import LLMRewardShaper
   ```

2. **In `__init__`** (after `self.episode_limit = self.env.episode_limit`):
   ```python
   # LLM reward shaper (no-op if llm_shaping is False or missing)
   self.reward_shaper = LLMRewardShaper(args)
   ```

3. **In `reset`** (after `self.t = 0`):
   ```python
   self.reward_shaper.reset_episode()
   self._cached_llm_bonus = np.zeros(self.args.n_agents)
   ```

4. **In `run`**, immediately after `_, reward, terminated, truncated, env_info = self.env.step(...)`
   and before `episode_return += reward`:
   ```python
   # LLM reward shaping bonus (training only, no-op if disabled)
   base_lambda = getattr(self.args, "llm_shaping_lambda", 0.1)
   if getattr(self.args, "llm_shaping_decay", False):
       decay_end = getattr(self.args, "llm_shaping_decay_end", 1.0)
       t_max = getattr(self.args, "t_max", 2800)
       effective_lambda = base_lambda * max(
           0.0, 1.0 - self.t_env / (decay_end * t_max)
       )
   else:
       effective_lambda = base_lambda

   per_episode = getattr(self.args, "llm_shaping_per_episode", False)
   if per_episode and self.t != 1:
       bonus = self._cached_llm_bonus
       if self.t == 0:
           self.reward_shaper.update_tracking(env_info)
   else:
       bonus = self.reward_shaper.shape(
           actions[0], env_info, self.args, self.t_env, test_mode,
           lambda_override=effective_lambda,
       )
       if per_episode:
           self._cached_llm_bonus = bonus
   ```

5. **Inside the `post_transition_data` block** (after the existing `reward` entry):
   ```python
   if getattr(self.args, "llm_shaping", False):
       post_transition_data["llm_bonus"] = [tuple(float(b) for b in bonus)]
   ```

6. **Inside `_log` epsilon-block** (logging hook):
   ```python
   if hasattr(self, "reward_shaper") and self.reward_shaper is not None:
       self.reward_shaper.log_stats_snapshot(self.args, self.t_env)
   ```

The installer applies these via anchor-based string insertion and is idempotent.
