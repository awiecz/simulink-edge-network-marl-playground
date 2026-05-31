"""Optional LLM-based reward shaper.

Calls an LLM after each environment step (or once per episode, depending on
config) to produce a per-agent auxiliary reward bonus. The bonus is added to
each agent's TD target inside `q_learner.py` — see the EPyMARL overlay
patches.

The shaper is a pure post-processor over the env `info` dict and never
touches the simulation. It is safe to disable by setting
`llm_shaping: False` in the algorithm YAML.

Requires `openai>=1.0` and an `OPENAI_API_KEY` in the environment.
"""

import csv
import os
import re
from collections import defaultdict

import numpy as np

AGENTS = ["A", "B", "C", "D", "E"]
RULES = ["BAD", "STABLE", "GOOD", "DEFAULT"]

# Ring neighbours for topology-aware prompting
NEIGHBOURS = {
    "A": ("E", "B"),
    "B": ("A", "C"),
    "C": ("B", "D"),
    "D": ("C", "E"),
    "E": ("D", "A"),
}

SYSTEM_PROMPT = (
    "# Identity\n"
    "You are a network analyst. You rate whether each node's action is appropriate "
    "for the current network state.\n\n"
    "# Network\n"
    "5 edge nodes in a ring: A-B-C-D-E-A.\n"
    "Processing capacity: A=69k, B=52k, C=43k, D=35k, E=26k bits/s.\n"
    "Actions: 1=all local, 2=25% offload, 3=50%, 4=75%, 5=100% offload.\n"
    "Offloaded packets go to one ring neighbour (auto-chosen by the system). "
    "They CANNOT be offloaded again — the receiver must process them locally.\n"
    "Drops = local queue overflow = the worst outcome.\n\n"
    "# Instructions\n"
    "Rate each node's action in [-1.0, 0.0]. Apply the FIRST matching rule:\n\n"
    "1. **BAD** — drops > 0: rate -0.4 to -1.0 (scaled by drop count).\n"
    "   More drops = worse rating. This node is losing packets and must change.\n"
    "2. **STABLE** — drops = 0: rate exactly 0.0.\n"
    "   A node with zero drops is acceptable regardless of latency.\n\n"
    "Always state the rule label (BAD or STABLE) in your sentence for each node.\n\n"
    "# Examples\n\n"
    "<example id=\"1\">\n"
    "Transition outcome (stepDeparted=472):\n"
    "  A: action=4, latency=0.0900s, drops=0, neighbour_lat(E=0.0000, B=0.1200)\n"
    "  B: action=4, latency=0.1200s, drops=0, neighbour_lat(A=0.0900, C=0.1080)\n"
    "  C: action=4, latency=0.1080s, drops=0, neighbour_lat(B=0.1200, D=0.2530)\n"
    "  D: action=1, latency=0.2530s, drops=0, neighbour_lat(C=0.1080, E=0.0000)\n"
    "  E: action=5, latency=0.0000s, drops=0, neighbour_lat(D=0.2530, A=0.0900)\n"
    "\n"
    "<correct_output>\n"
    "A: STABLE, drops=0 → 0.0\n"
    "B: STABLE, drops=0 → 0.0\n"
    "C: STABLE, drops=0 → 0.0\n"
    "D: STABLE, drops=0 → 0.0\n"
    "E: STABLE, drops=0 → 0.0\n"
    "0.0 0.0 0.0 0.0 0.0\n"
    "</correct_output>\n"
    "</example>\n\n"
    "<example id=\"2\">\n"
    "Transition outcome (stepDeparted=458):\n"
    "  A: action=2, latency=0.0700s, drops=0, neighbour_lat(E=0.3000, B=0.1600)\n"
    "  B: action=3, latency=0.1600s, drops=0, neighbour_lat(A=0.0700, C=0.2800)\n"
    "  C: action=1, latency=0.2800s, drops=8, neighbour_lat(B=0.1600, D=0.2530)\n"
    "  D: action=1, latency=0.2530s, drops=0, neighbour_lat(C=0.2800, E=0.3000)\n"
    "  E: action=1, latency=0.3000s, drops=0, neighbour_lat(D=0.2530, A=0.0700)\n"
    "\n"
    "<correct_output>\n"
    "A: STABLE, drops=0 → 0.0\n"
    "B: STABLE, drops=0 → 0.0\n"
    "C: BAD, 8 drops, queue saturated, must offload more → -0.8\n"
    "D: STABLE, drops=0 → 0.0\n"
    "E: STABLE, drops=0 → 0.0\n"
    "0.0 0.0 -0.8 0.0 0.0\n"
    "</correct_output>\n"
    "</example>\n\n"
    "<example id=\"3\">\n"
    "Transition outcome (stepDeparted=384):\n"
    "  A: action=2, latency=0.0650s, drops=3, neighbour_lat(E=0.0000, B=0.2200)\n"
    "  B: action=4, latency=0.2200s, drops=0, neighbour_lat(A=0.0650, C=0.3100)\n"
    "  C: action=1, latency=0.3100s, drops=5, neighbour_lat(B=0.2200, D=0.2530)\n"
    "  D: action=1, latency=0.2530s, drops=0, neighbour_lat(C=0.3100, E=0.0000)\n"
    "  E: action=5, latency=0.0000s, drops=0, neighbour_lat(D=0.2530, A=0.0650)\n"
    "\n"
    "<correct_output>\n"
    "A: BAD, 3 drops, needs to offload more → -0.6\n"
    "B: STABLE, drops=0 → 0.0\n"
    "C: BAD, 5 drops, queue overflowing → -0.7\n"
    "D: STABLE, drops=0 → 0.0\n"
    "E: STABLE, drops=0 → 0.0\n"
    "-0.6 0.0 -0.7 0.0 0.0\n"
    "</correct_output>\n"
    "</example>\n\n"
    "# Output format\n"
    "One sentence per node with the rule label, then the FINAL line: "
    "exactly 5 floats (A B C D E) in [-1.0, 0.0]. No text after the number line."
)

SYSTEM_PROMPT_COMPLEX = (
    "# Identity\n"
    "You are a network analyst for a complex multi-hop edge network. You rate whether "
    "each node's action is appropriate for the current network state.\n\n"
    "# Network\n"
    "5 edge nodes in a ring: A-B-C-D-E-A.\n"
    "Processing capacity: A=69k, B=52k, C=43k, D=35k, E=26k bits/s.\n"
    "Queue capacities: A=25, B=20, C=35, D=20, E=45.\n"
    "Actions: 1=all local, 2=25% offload, 3=50%, 4=75%, 5=100% offload.\n\n"
    "Multi-hop offloading (HMAX=2): A packet offloaded at hop=0 arrives at a neighbour "
    "as hop=1. That neighbour CAN offload it again — it will arrive as hop=2 and MUST be "
    "processed locally. Packets may therefore traverse up to 2 hops before being served.\n\n"
    "Topology roles:\n"
    "- B and D are SHARED BOTTLENECKS (cap=20 each). A and C both offload toward B; "
    "C and E both offload toward D. Simultaneous offloads quickly saturate these nodes — "
    "but each node is rated only on its own drops, not its neighbours'.\n"
    "- C is the BRIDGE NODE — it competes for both B and D simultaneously. "
    "It must route toward whichever bottleneck is less loaded.\n"
    "- E is the WEAK PROCESSOR (26k bits/s, cap=45). It should offload aggressively.\n"
    "- A is the STRONG PROCESSOR (69k bits/s). It handles local load well.\n"
    "Drops = queue overflow = worst outcome.\n\n"
    "# Instructions\n"
    "Rate each node's action in [-1.0, 0.0]. A node is only rated based on its OWN drops — "
    "never penalise a node for what happens at its neighbours. Apply the FIRST matching rule:\n\n"
    "1. **BAD** — the node itself has drops > 0: rate -0.4 to -1.0 (scaled by drop count). "
    "This node is losing packets locally and must change strategy.\n"
    "2. **STABLE** — drops = 0: rate exactly 0.0. "
    "A node with zero drops is acceptable regardless of what neighbours are doing.\n\n"
    "Always state the rule label (BAD or STABLE) in your sentence for each node.\n\n"
    "# Examples\n\n"
    "<example id=\"1\">\n"
    "Transition outcome (stepDeparted=412):\n"
    "  A: action=3, latency=0.0800s, drops=0, neighbour_lat(E=0.0000, B=0.2100)\n"
    "  B: action=1, latency=0.2100s, drops=6, neighbour_lat(A=0.0800, C=0.1500)\n"
    "  C: action=4, latency=0.1500s, drops=0, neighbour_lat(B=0.2100, D=0.2400)\n"
    "  D: action=1, latency=0.2400s, drops=0, neighbour_lat(C=0.1500, E=0.0000)\n"
    "  E: action=5, latency=0.0000s, drops=0, neighbour_lat(D=0.2400, A=0.0800)\n"
    "\n"
    "<correct_output>\n"
    "A: STABLE, drops=0, A itself is not losing packets → 0.0\n"
    "B: BAD, 6 drops, bottleneck B is overloaded and dropping packets → -0.8\n"
    "C: STABLE, drops=0, C itself is not losing packets → 0.0\n"
    "D: STABLE, drops=0 → 0.0\n"
    "E: STABLE, drops=0 → 0.0\n"
    "0.0 -0.8 0.0 0.0 0.0\n"
    "</correct_output>\n"
    "</example>\n\n"
    "<example id=\"2\">\n"
    "Transition outcome (stepDeparted=458):\n"
    "  A: action=2, latency=0.0700s, drops=0, neighbour_lat(E=0.3000, B=0.1600)\n"
    "  B: action=3, latency=0.1600s, drops=0, neighbour_lat(A=0.0700, C=0.2800)\n"
    "  C: action=1, latency=0.2800s, drops=8, neighbour_lat(B=0.1600, D=0.2530)\n"
    "  D: action=1, latency=0.2530s, drops=0, neighbour_lat(C=0.2800, E=0.3000)\n"
    "  E: action=1, latency=0.3000s, drops=0, neighbour_lat(D=0.2530, A=0.0700)\n"
    "\n"
    "<correct_output>\n"
    "A: STABLE, drops=0 → 0.0\n"
    "B: STABLE, drops=0 → 0.0\n"
    "C: BAD, 8 drops, bridge node queue saturated, should offload toward less-loaded neighbour → -0.8\n"
    "D: STABLE, drops=0 → 0.0\n"
    "E: STABLE, drops=0 → 0.0\n"
    "0.0 0.0 -0.8 0.0 0.0\n"
    "</correct_output>\n"
    "</example>\n\n"
    "<example id=\"3\">\n"
    "Transition outcome (stepDeparted=430):\n"
    "  A: action=1, latency=0.0600s, drops=0, neighbour_lat(E=0.0000, B=0.1800)\n"
    "  B: action=2, latency=0.1800s, drops=0, neighbour_lat(A=0.0600, C=0.1400)\n"
    "  C: action=3, latency=0.1400s, drops=0, neighbour_lat(B=0.1800, D=0.2200)\n"
    "  D: action=1, latency=0.2200s, drops=0, neighbour_lat(C=0.1400, E=0.0000)\n"
    "  E: action=5, latency=0.0000s, drops=0, neighbour_lat(D=0.2200, A=0.0600))\n"
    "\n"
    "<correct_output>\n"
    "A: STABLE, drops=0 → 0.0\n"
    "B: STABLE, drops=0 → 0.0\n"
    "C: STABLE, drops=0 → 0.0\n"
    "D: STABLE, drops=0 → 0.0\n"
    "E: STABLE, drops=0 → 0.0\n"
    "0.0 0.0 0.0 0.0 0.0\n"
    "</correct_output>\n"
    "</example>\n\n"
    "# Output format\n"
    "One sentence per node with the rule label, then the FINAL line: "
    "exactly 5 floats (A B C D E) in [-1.0, 0.0]. No text after the number line."
)


class LLMRewardShaper:
    """
    Calls an LLM after each environment step to produce per-agent reward
    shaping bonuses based on the transition outcome.
    """

    def __init__(self, args):
        self.model = getattr(args, "llm_model", "gpt-4o-mini")
        self.temperature = getattr(args, "llm_temperature", 0.0)
        self.shaping_lambda = getattr(args, "llm_shaping_lambda", 0.1)
        self.enabled = getattr(args, "llm_shaping", False)

        # Select system prompt based on environment
        _env_args = getattr(args, "env_args", {})
        _model_name = _env_args.get("model_name", "") if isinstance(_env_args, dict) else ""
        self._is_complex = (_model_name == "edge_network_complex")
        self._system_prompt = SYSTEM_PROMPT_COMPLEX if self._is_complex else SYSTEM_PROMPT

        self._client = None
        self._step_counter = 0

        # Track previous step drops and latencies for delta computation
        self._prev_drops = {a: 0.0 for a in AGENTS}
        self._prev_latency = {a: None for a in AGENTS}

        # Condensed summary log
        self._csv_file = None
        self._csv_writer = None
        self._stats_file = None

        # Rolling aggregate counters for stats snapshots
        self._snap_calls = 0          # LLM calls since last snapshot
        self._snap_suppressed = 0
        self._snap_rule_counts = {a: defaultdict(int) for a in AGENTS}
        self._snap_bonus_sums = {a: 0.0 for a in AGENTS}
        self._snap_good_counts = {a: 0 for a in AGENTS}

    def _get_client(self):
        if self._client is None:
            import httpx
            from openai import OpenAI
            # Keep the TCP/TLS connection alive for 5 minutes.
            # By default httpx expires keepalive after 5 seconds, but episode
            # simulation takes 15-120 seconds, so every call reconnects.
            # With keepalive_expiry=300 the connection persists across episodes,
            # saving a full TLS handshake (~200-300 ms) per call.
            self._client = OpenAI(
                http_client=httpx.Client(
                    timeout=httpx.Timeout(30.0, connect=10.0),
                    limits=httpx.Limits(
                        max_keepalive_connections=1,
                        max_connections=1,
                        keepalive_expiry=300.0,
                    ),
                )
            )
        return self._client

    def _get_summary_writer(self, args):
        """Lazily open the CSV summary file and write the header row."""
        if self._csv_writer is None:
            results_path = getattr(args, "local_results_path", "results")
            unique_token = getattr(args, "unique_token", "unknown_run")
            log_dir = os.path.join(results_path, "llm_logs", unique_token)
            os.makedirs(log_dir, exist_ok=True)
            csv_path = os.path.join(log_dir, "llm_shaping_summary.csv")
            self._csv_file = open(csv_path, "w", newline="", encoding="utf-8")
            self._csv_writer = csv.writer(self._csv_file)
            header = ["step", "t_env", "suppressed", "variance"]
            for a in AGENTS:
                header.append(f"act{a}")
            for a in AGENTS:
                header.append(f"rule{a}")
            for a in AGENTS:
                header.append(f"raw{a}")
            for a in AGENTS:
                header.append(f"drops{a}")
            for a in AGENTS:
                header.append(f"lat{a}")
            self._csv_writer.writerow(header)
            self._csv_file.flush()
            # Open the stats file in the same dir
            stats_path = os.path.join(log_dir, "llm_shaping_stats.txt")
            self._stats_file = open(stats_path, "w", encoding="utf-8")
            self._stats_file.write("LLM Shaping Aggregate Stats\n")
            self._stats_file.write("=" * 60 + "\n")
            self._stats_file.flush()
        return self._csv_writer

    def _extract_rules(self, text):
        """Parse the rule label (BAD/EXCELLENT/etc.) for each agent from LLM text."""
        rules = {a: "DEFAULT" for a in AGENTS}
        for line in text.strip().split("\n"):
            line = line.strip()
            for name in AGENTS:
                if line.startswith(f"{name}:"):
                    for rule in RULES:
                        if rule in line:
                            rules[name] = rule
                            break
        return rules

    def _write_csv_row(self, args, t_env, suppressed, variance, actions,
                       rules, bonuses, env_info):
        """Append one summary row to the CSV."""
        writer = self._get_summary_writer(args)
        row = [self._step_counter, t_env, int(suppressed), f"{variance:.4f}"]
        for i, a in enumerate(AGENTS):
            row.append(int(actions[i]) + 1)           # 1-indexed action
        for a in AGENTS:
            row.append(rules[a])
        for b in bonuses:
            row.append(f"{b:.3f}")
        for a in AGENTS:
            row.append(int(env_info.get(f"stepDrop{a}", 0)))
        for a in AGENTS:
            row.append(f"{env_info.get(f'L{a}', 0.0):.4f}")
        writer.writerow(row)
        # Flush is done at snapshot intervals, not per row

        # Update rolling aggregate counters
        self._snap_calls += 1
        if suppressed:
            self._snap_suppressed += 1
        else:
            for i, a in enumerate(AGENTS):
                self._snap_rule_counts[a][rules[a]] += 1
                self._snap_bonus_sums[a] += bonuses[i]

    def log_stats_snapshot(self, args, t_env):
        """Append a human-readable aggregate stats block to the stats file.

        Call this at each training log interval so you can see cumulative rule
        distributions and mean bonuses without reading the full CSV.
        """
        if not self.enabled or self._stats_file is None:
            return
        fired = self._snap_calls - self._snap_suppressed
        pct_sup = 100.0 * self._snap_suppressed / max(1, self._snap_calls)
        lines = [
            f"\n=== t_env={t_env} | calls={self._snap_calls} "
            f"| suppressed={self._snap_suppressed} ({pct_sup:.0f}%) "
            f"| fired={fired} ===",
        ]
        if fired > 0:
            lines.append("  Rule distribution (fired episodes):")
            for a in AGENTS:
                counts = self._snap_rule_counts[a]
                parts = "".join(
                    f"  {r}={counts.get(r, 0)}" for r in RULES
                )
                mean_b = self._snap_bonus_sums[a] / fired
                lines.append(f"    {a}:{parts}   mean_raw={mean_b:+.3f}")
        else:
            lines.append("  (no non-suppressed calls in this window)")
        # GOOD bonus stats (code-based, fires independently of LLM)
        total_good = sum(self._snap_good_counts.values())
        if total_good > 0:
            good_parts = " ".join(
                f"{a}={self._snap_good_counts[a]}" for a in AGENTS
            )
            lines.append(f"  GOOD bonus (code-based): {good_parts}")
        self._stats_file.write("\n".join(lines) + "\n")
        self._stats_file.flush()
        # Flush CSV at snapshot intervals instead of per-row
        if self._csv_file is not None:
            self._csv_file.flush()
        # Reset rolling counters for the next window
        self._snap_calls = 0
        self._snap_suppressed = 0
        self._snap_rule_counts = {a: defaultdict(int) for a in AGENTS}
        self._snap_bonus_sums = {a: 0.0 for a in AGENTS}
        self._snap_good_counts = {a: 0 for a in AGENTS}

    def reset_episode(self):
        """Call at episode start to reset per-episode tracking."""
        self._prev_drops = {a: 0.0 for a in AGENTS}
        self._prev_latency = {a: None for a in AGENTS}

    def _predict_all_stable(self, actions, env_info):
        """Return True if every agent has drops=0 (all would be rated STABLE).

        If so, all bonuses = 0 → variance = 0 → variance gate suppresses.
        Skipping the API call in this case is equivalent but free.
        """
        for i, a in enumerate(AGENTS):
            drops = env_info.get(f"stepDrop{a}", 0.0)
            if drops > 0:              # BAD rule would fire
                return False
        return True

    def _compute_good_bonus(self, actions, env_info):
        """Code-based GOOD bonus for agents successfully offloading.

        Rewards agents that offload (action >= 3, i.e. 0-indexed >= 2)
        with zero drops.  Bonus scales with offload level to create a
        gradient toward higher offloading:
          action 3 (+0.3), action 4 (+0.4), action 5 (+0.5).
        """
        _GOOD_SCALE = {2: 0.3, 3: 0.4, 4: 0.5}  # 0-indexed action → bonus
        bonus = np.zeros(len(AGENTS))
        for i, a in enumerate(AGENTS):
            drops = env_info.get(f"stepDrop{a}", 0.0)
            act = int(actions[i])  # 0-indexed (0=action1 .. 4=action5)
            if drops > 0 or act < 2:  # need drops=0 AND action >= 3
                continue
            bonus[i] = _GOOD_SCALE.get(act, 0.5)
        return bonus

    def _compute_good_bonus_complex(self, actions, env_info):
        """GOOD bonus for the complex network.

        Only C (bridge node) is rewarded for offloading.  A, B, D, and E are
        excluded because:
          - A offloading → directly contributes to shared bottleneck B's load.
            Giving A a GOOD bonus while the LLM may rate A's destination BAD
            creates contradictory per-episode signals and noisy Q-value targets.
          - B is already a bottleneck receiving offloads; rewarding B for
            further offloading has no benefit.
          - D is a shared bottleneck (same reasoning as B).
          - E naturally converges to high offload via env reward alone;
            adding a GOOD bonus for E introduced cascade noise (runs 4, 9)
            without improving reliability.
        """
        # GOOD bonus is capped at action 3 (75% offload, 0-indexed=3).
        # Runs 4 and 9 showed that a bonus at action 4 (100% offload) locks C
        # and E at 100%, saturating B and D and causing cascade crashes.
        # Capping at 75% lets QMIX's env reward decide whether 100% is optimal
        # without the bonus artificially forcing it.  E is excluded because it
        # naturally converges to action5 via env reward; its 100% bonus added
        # cascade noise without improving convergence reliability.
        _GOOD_SCALE = {2: 0.3, 3: 0.4}              # 0-indexed action → bonus
        _ELIGIBLE_IDX = {2}                          # C only (bridge node)
        bonus = np.zeros(len(AGENTS))
        for i, a in enumerate(AGENTS):
            if i not in _ELIGIBLE_IDX:
                continue
            drops = env_info.get(f"stepDrop{a}", 0.0)
            act = int(actions[i])
            if drops > 0 or act < 2:
                continue
            bonus[i] = _GOOD_SCALE.get(act, 0.0)
        return bonus

    def update_tracking(self, env_info):
        """Update drop/latency trackers without calling the LLM.

        Call this after env steps where shape() is skipped (e.g. t=0 in
        per-episode mode) so the next shape() call sees real deltas.
        """
        for a in AGENTS:
            self._prev_drops[a] = env_info.get(f"stepDrop{a}", 0.0)
            self._prev_latency[a] = env_info.get(f"L{a}", 0.0)

    def shape(self, actions, env_info, args, t_env, test_mode=False,
              lambda_override=None):
        """
        Compute LLM reward shaping bonus.

        Parameters:
            actions: list/array of 0-indexed action ints (length 5)
            env_info: dict from env.step() containing per-agent metrics
            args: experiment args (for logging paths)
            t_env: current environment timestep
            test_mode: if True, skip shaping (only shape during training)
            lambda_override: if provided, use this instead of self.shaping_lambda

        Returns:
            float: scalar bonus to add to the shared reward
                   (lambda * mean of per-agent bonuses)
        """
        if not self.enabled or test_mode:
            return np.zeros(len(AGENTS))

        effective_lambda = lambda_override if lambda_override is not None else self.shaping_lambda
        if effective_lambda <= 0.0:
            return np.zeros(len(AGENTS))

        self._step_counter += 1

        # Pre-filter: skip LLM call when all agents are predictably STABLE.
        # If every agent has drops=0, the LLM will rate all STABLE.
        if self._is_complex:
            good_bonus = self._compute_good_bonus_complex(actions, env_info)
            # No decay applied here: the runner-level decay was disabled after
            # empirical evidence (runs 11–14) showed C collapses to all-local
            # whenever the bonus cuts off.  The constant GOOD signal is required
            # to counteract env reward that otherwise pushes C back to local.
        else:
            good_bonus = self._compute_good_bonus(actions, env_info)

        if self._predict_all_stable(actions, env_info):
            self._snap_calls += 1
            self._snap_suppressed += 1
            for i, a in enumerate(AGENTS):
                self._prev_drops[a] = env_info.get(f"stepDrop{a}", 0.0)
                self._prev_latency[a] = env_info.get(f"L{a}", 0.0)
                if good_bonus[i] > 0:
                    self._snap_good_counts[a] += 1
            return effective_lambda * good_bonus

        # In complex mode the LLM call IS made but only C's BAD signal survives
        # the mask (see below).  Empirical finding: when the LLM call is skipped
        # entirely, C converges to all-local (action ~1.1) despite the code-based
        # GOOD bonus.  Reason: with QMIX's shared reward, the GOOD bonus is too
        # weak for per-agent credit assignment.  C needs the LLM's explicit BAD
        # signal (C's own drops → negative Q-target) to learn that it must offload.
        # Without that negative gradient C drifts back to local (confirmed runs
        # 11–12).  With it (runs 4, 8) C converges to action ≥4.  The action-4
        # bonus is now capped at 0 (see _compute_good_bonus_complex), so the GOOD
        # bonus cannot lock C at 100% offload; env reward determines whether to go
        # beyond 75%.

        try:
            prompt = self._build_prompt(actions, env_info)
            response = self._call_llm(prompt)
            bonuses = self._parse_bonuses(response)
        except Exception as e:
            print(f"[LLM Shaper] ERROR at step {self._step_counter}: {e}")
            return effective_lambda * good_bonus

        variance = float(np.var(bonuses))
        rules = self._extract_rules(response)

        # Variance gate: suppress episodes where all nodes received similar ratings.
        # Uniform bonuses (e.g. all STABLE → all +0.0) carry no differential signal
        # and only add noise to Q-value targets. Fire only when the LLM sees a
        # meaningful spread across agents (drop event or one clearly excellent node).
        if variance < 0.03:
            suppressed_rules = {a: "SUPPRESSED" for a in AGENTS}
            self._write_csv_row(args, t_env, True, variance, actions,
                                suppressed_rules, bonuses, env_info)
            # Still update tracking so deltas stay accurate
            for i, a in enumerate(AGENTS):
                self._prev_drops[a] = env_info.get(f"stepDrop{a}", 0.0)
                self._prev_latency[a] = env_info.get(f"L{a}", 0.0)
                if good_bonus[i] > 0:
                    self._snap_good_counts[a] += 1
            # LLM signal suppressed, but code-based GOOD still applies
            return effective_lambda * good_bonus

        # Bottleneck protection: clamp negative bonuses to 0 for agents
        # already at action 1 (all local) with zero drops.  These agents
        # cannot improve further — penalising them for latency increases
        # caused by neighbour offloading is counterproductive.
        for i, a in enumerate(AGENTS):
            if int(actions[i]) == 0 and env_info.get(f"stepDrop{a}", 0) == 0:
                if bonuses[i] < 0:
                    bonuses[i] = 0.0

        # Complex-network LLM mask: A (0) and C (2) benefit from the LLM's BAD
        # signal.  B, D (bottlenecks) and E (handled by GOOD bonus) are masked.
        # A is unmasked because:
        #   - A drops are self-caused (A=1 all-local, strong processor but small
        #     cap=25 — queue overflows under heavy load).
        #   - The bottleneck clamp above already suppresses false positives:
        #     when A=1 and drops=0 the negative bonus is already zeroed.
        #   - When A=1 and drops>0, BAD signal is genuine: E's queue is
        #     consistently empty in early training, giving A a viable offload
        #     target.  Penalising A here lets QMIX discover A→E partial offload.
        # B and D are still masked: their drops are caused by multi-hop traffic
        # from C/E offloading — penalising them for neighbours' decisions is a
        # false positive that destabilises convergence.
        if self._is_complex:
            for i in [1, 3, 4]:   # B, D, E — keep A (0) and C (2)
                bonuses[i] = 0.0

        # Combine LLM bonuses with code-based GOOD bonus
        combined = np.array(bonuses) + good_bonus
        bonus_array = np.array([effective_lambda * b for b in combined])

        # Mark GOOD agents in rules for logging
        for i, a in enumerate(AGENTS):
            if good_bonus[i] > 0:
                rules[a] = "GOOD"
                self._snap_good_counts[a] += 1

        # Update drop and latency tracking
        for a in AGENTS:
            self._prev_drops[a] = env_info.get(f"stepDrop{a}", 0.0)
            self._prev_latency[a] = env_info.get(f"L{a}", 0.0)

        self._write_csv_row(args, t_env, False, variance, actions,
                            rules, list(combined), env_info)

        return bonus_array

    def _build_prompt(self, actions, env_info):
        lines = []
        for i, name in enumerate(AGENTS):
            act = int(actions[i]) + 1  # 1-indexed
            lat = env_info.get(f"L{name}", 0.0)
            drops = env_info.get(f"stepDrop{name}", 0.0)
            # Neighbour latencies for topology-aware evaluation
            nb1, nb2 = NEIGHBOURS[name]
            nb1_lat = env_info.get(f"L{nb1}", 0.0)
            nb2_lat = env_info.get(f"L{nb2}", 0.0)
            lines.append(
                f"  {name}: action={act}, latency={lat:.4f}s, "
                f"drops={drops:.0f}, "
                f"neighbour_lat({nb1}={nb1_lat:.4f}, {nb2}={nb2_lat:.4f})"
            )

        departed = env_info.get("stepDeparted", 0.0)

        return (
            f"Transition outcome (stepDeparted={departed:.0f}):\n" +
            "\n".join(lines) +
            "\n\nRate each node's outcome. One sentence per node, then 5 floats on the final line."
        )

    def _call_llm(self, user_prompt):
        client = self._get_client()
        response = client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=150,
            messages=[
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content.strip()

    def _parse_bonuses(self, text):
        """Parse 5 floats from the LLM response. Clamp to [-1, 1]."""
        # Try last line first, then full text
        for candidate in [text.strip().split("\n")[-1], text]:
            nums = re.findall(r"[-+]?\d*\.?\d+", candidate)
            if len(nums) >= 5:
                return [max(-1.0, min(1.0, float(nums[i]))) for i in range(5)]
        # Fallback: neutral
        return [0.0] * 5
