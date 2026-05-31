"""Analyse EPyMARL Sacred results and print a structured summary.

Reads `metrics.json` and `run.json` from a Sacred results tree and prints:
  - mean ± std return across seeds for each algorithm × environment
  - final drop rate, latency, and per-node action summary
  - per-run learning curves (optional)

Usage:
    # summary table for all runs found under results/sacred/
    python scripts/analyse_results.py --results epymarl/results/sacred

    # include per-run learning curve printout
    python scripts/analyse_results.py --results epymarl/results/sacred --curves

    # restrict to specific envs / algorithms
    python scripts/analyse_results.py \\
        --results epymarl/results/sacred \\
        --envs edge_network_complex \\
        --algs edge_qmix edge_iql
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


# ── metric helpers ────────────────────────────────────────────────────────────

def _get_series(metrics: dict, name: str) -> tuple[list[float], list[float]]:
    """Extract (steps, values) for a named metric from a parsed metrics.json."""
    entry = metrics.get(name)
    if not entry:
        return [], []
    return list(entry.get("steps", [])), list(entry.get("values", []))


def _get_final(metrics: dict, name: str) -> float | None:
    _, vals = _get_series(metrics, name)
    return vals[-1] if vals else None


# ── Sacred tree discovery ─────────────────────────────────────────────────────

def discover_runs(results_dir: Path) -> list[dict]:
    """Walk a Sacred results directory and return a list of run records.

    Expected tree layout (EPyMARL default):
        results/sacred/<alg_config>/<env_config>/<run_id>/metrics.json
    """
    runs = []
    for metrics_path in sorted(results_dir.rglob("metrics.json")):
        run_dir  = metrics_path.parent
        run_json = run_dir / "run.json"
        parts    = run_dir.relative_to(results_dir).parts
        if len(parts) < 3:
            continue
        alg, env, run_id = parts[0], parts[1], parts[2]

        try:
            with metrics_path.open() as fh:
                metrics = json.load(fh)
        except (json.JSONDecodeError, OSError):
            print(f"  [WARN] skipping unreadable {metrics_path}", file=sys.stderr)
            continue

        run_info: dict = {}
        if run_json.exists():
            try:
                with run_json.open() as fh:
                    run_info = json.load(fh)
            except (json.JSONDecodeError, OSError):
                pass

        runs.append({
            "alg": alg,
            "env": env,
            "run_id": run_id,
            "metrics": metrics,
            "run_info": run_info,
            "path": run_dir,
        })
    return runs


# ── statistics ────────────────────────────────────────────────────────────────

def _mean_std(vals: list[float | None]) -> tuple[float | None, float | None]:
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    mu  = sum(vals) / len(vals)
    std = (sum((v - mu) ** 2 for v in vals) / len(vals)) ** 0.5
    return mu, std


# ── display ───────────────────────────────────────────────────────────────────

SEP  = "=" * 68
HSEP = "-" * 68

def _fmt(v: float | None, digits: int = 4) -> str:
    return f"{v:.{digits}f}" if v is not None else "N/A"


def print_summary(
    results_dir: Path,
    filter_envs: list[str],
    filter_algs: list[str],
    print_curves: bool,
) -> None:
    runs = discover_runs(results_dir)
    if not runs:
        print(f"No Sacred runs found under {results_dir}")
        return

    # Group: env → alg → [run records]
    tree: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in runs:
        if filter_envs and r["env"] not in filter_envs:
            continue
        if filter_algs and r["alg"] not in filter_algs:
            continue
        tree[r["env"]][r["alg"]].append(r)

    for env_key in sorted(tree):
        print(f"\n{SEP}")
        print(f"  Environment: {env_key}")
        print(SEP)

        alg_summaries: dict[str, dict] = {}

        for alg_key in sorted(tree[env_key]):
            alg_runs = tree[env_key][alg_key]
            print(f"\n  Algorithm: {alg_key}  ({len(alg_runs)} seed(s))")
            print(HSEP)

            per_run_returns: list[float | None] = []
            per_run_drops:   list[float | None] = []
            per_run_lats:    list[float | None] = []
            per_run_actions: dict[str, list[float | None]] = {n: [] for n in "ABCDE"}

            for run in alg_runs:
                m   = run["metrics"]
                ret = _get_final(m, "test_return_mean")
                drp = _get_final(m, "test_dropTot_mean")
                lat = _get_final(m, "test_stepLatency_mean")
                per_run_returns.append(ret)
                per_run_drops.append(drp)
                per_run_lats.append(lat)

                start = run["run_info"].get("start_time", "?")[:19]
                stop  = run["run_info"].get("stop_time",  "?")[:19]
                print(f"    run {run['run_id']:>4s}: return={_fmt(ret)}  "
                      f"dropTot={_fmt(drp, 1)}  lat={_fmt(lat)}  "
                      f"[{start} → {stop}]")

                for node in "ABCDE":
                    a = _get_final(m, f"test_echoAct{node}_mean")
                    per_run_actions[node].append(a)

            mu_ret, sd_ret = _mean_std(per_run_returns)
            mu_drp, _      = _mean_std(per_run_drops)
            mu_lat, _      = _mean_std(per_run_lats)

            print(f"\n    Mean return : {_fmt(mu_ret)} ± {_fmt(sd_ret)}")
            print(f"    Mean dropTot: {_fmt(mu_drp, 2)}")
            print(f"    Mean latency: {_fmt(mu_lat)}")

            action_row = "    Node actions: " + "  ".join(
                f"{n}={_fmt(_mean_std(per_run_actions[n])[0], 2)}"
                for n in "ABCDE"
            )
            print(action_row)

            alg_summaries[alg_key] = {"mu_ret": mu_ret, "sd_ret": sd_ret}

        # Cross-algorithm comparison
        if len(alg_summaries) > 1:
            print(f"\n  {HSEP}")
            print("  Cross-algorithm comparison (mean return):")
            best_alg = max(alg_summaries, key=lambda a: alg_summaries[a]["mu_ret"] or float("-inf"))
            for alg, s in sorted(alg_summaries.items(), key=lambda kv: (kv[1]["mu_ret"] or 0), reverse=True):
                marker = " ← best" if alg == best_alg else ""
                print(f"    {alg:40s} {_fmt(s['mu_ret'])} ± {_fmt(s['sd_ret'])}{marker}")

        # Learning curves
        if print_curves:
            print(f"\n  {HSEP}")
            print("  Learning curves (test_return_mean):")
            for alg_key in sorted(tree[env_key]):
                for run in tree[env_key][alg_key]:
                    steps, vals = _get_series(run["metrics"], "test_return_mean")
                    if vals:
                        pts = "  ".join(f"t={int(s)}:{v:.4f}" for s, v in zip(steps, vals))
                        print(f"    {alg_key} run {run['run_id']:>4s}: {pts}")


# ── entry point ───────────────────────────────────────────────────────────────

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--results", default="results/sacred",
        help="Path to Sacred results root (default: results/sacred).",
    )
    p.add_argument(
        "--envs", nargs="*", default=[],
        metavar="ENV",
        help="Restrict to specific env configs, e.g. edge_network_complex.",
    )
    p.add_argument(
        "--algs", nargs="*", default=[],
        metavar="ALG",
        help="Restrict to specific algorithm configs, e.g. edge_qmix edge_iql.",
    )
    p.add_argument(
        "--curves", action="store_true",
        help="Print per-run learning curves.",
    )
    args = p.parse_args()

    results_dir = Path(args.results).expanduser()
    if not results_dir.is_dir():
        sys.exit(f"ERROR: results directory not found: {results_dir}")

    print_summary(results_dir, args.envs, args.algs, args.curves)
    return 0


if __name__ == "__main__":
    sys.exit(main())
