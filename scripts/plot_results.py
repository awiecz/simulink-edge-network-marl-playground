"""Plot evaluation results as grouped bar charts.

Automatically discovers all *_eval Sacred directories, extracts single-point
metrics from each seed, and produces grouped bar charts comparing algorithms.

Usage (from the simulink-edge-network-marl-playground root, or any working directory):
    python scripts/plot_results.py --path <epymarl>/results/sacred --metric test_return_mean

    python scripts/plot_results.py \\
        --path <epymarl>/results/sacred \\
        --metric test_return_mean test_stepDropRate_mean

    python scripts/plot_results.py \\
        --path <epymarl>/results/sacred \\
        --metric test_LA_mean test_LB_mean test_LC_mean test_LD_mean test_LE_mean \\
        --save_dir results/plots

    python scripts/plot_results.py \\
        --path <epymarl>/results/sacred \\
        --metric test_echoActA_mean test_echoActB_mean test_echoActC_mean \\
        --save_dir results/plots

Notes:
  - Requires matplotlib and seaborn (pip install matplotlib seaborn).
  - If --save_dir is omitted, plots are shown interactively.
  - Node-wise latency / action metrics are auto-expanded: passing A/B/C
    automatically adds D/E so all five nodes are shown together.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections import defaultdict
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns
except ImportError as exc:
    sys.exit(f"ERROR: missing dependency — {exc}\n  pip install matplotlib seaborn numpy")

# ── friendly display names ────────────────────────────────────────────────────

ALG_DISPLAY: dict[str, str] = {
    "edge_qmix_eval":             "QMIX",
    "edge_qmix_llm_shaped_eval":  "QMIX+LLM",
    "edge_iql_eval":              "IQL",
    "edge_iql_llm_shaped_eval":   "IQL+LLM",
    "edge_vdn_eval":              "VDN",
    "edge_ippo_eval":             "IPPO",
    "edge_mappo_eval":            "MAPPO",
    "edge_random_eval":           "Random",
    # also match non-_eval variants (training runs)
    "edge_qmix":             "QMIX",
    "edge_qmix_llm_shaped":  "QMIX+LLM",
    "edge_iql":              "IQL",
    "edge_iql_llm_shaped":   "IQL+LLM",
    "edge_vdn":              "VDN",
    "edge_ippo":             "IPPO",
    "edge_mappo":            "MAPPO",
    "edge_random":           "Random",
}

METRIC_DISPLAY: dict[str, str] = {
    "test_return_mean":        "Mean Return",
    "test_stepDropRate_mean":  "Drop Rate",
    "test_stepDrops_mean":     "Drops per Step",
    "test_stepLatency_mean":   "Step Latency",
    "test_stepDeparted_mean":  "Departed per Step",
    "test_LA_mean":            "Latency A",
    "test_LB_mean":            "Latency B",
    "test_LC_mean":            "Latency C",
    "test_LD_mean":            "Latency D",
    "test_LE_mean":            "Latency E",
    "test_lA_mean":            "Link Delay A",
    "test_lB_mean":            "Link Delay B",
    "test_lC_mean":            "Link Delay C",
    "test_lD_mean":            "Link Delay D",
    "test_lE_mean":            "Link Delay E",
    "test_echoActA_mean":      "Action A",
    "test_echoActB_mean":      "Action B",
    "test_echoActC_mean":      "Action C",
    "test_echoActD_mean":      "Action D",
    "test_echoActE_mean":      "Action E",
    "test_dropTot_mean":       "Total Drops",
    "test_rewardA_mean":       "Reward A",
    "test_rewardB_mean":       "Reward B",
    "test_rewardC_mean":       "Reward C",
    "test_rewardD_mean":       "Reward D",
    "test_rewardE_mean":       "Reward E",
}

ALL_ACTION_METRICS = {
    "test_echoActA_mean", "test_echoActB_mean", "test_echoActC_mean",
    "test_echoActD_mean", "test_echoActE_mean",
}

NODE_LABEL: dict[str, str] = {
    "test_echoActA_mean": "A",
    "test_echoActB_mean": "B",
    "test_echoActC_mean": "C",
    "test_echoActD_mean": "D",
    "test_echoActE_mean": "E",
}


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--path", required=True,
        help="Root Sacred results directory, e.g. <epymarl>/results/sacred. "
             "All *_eval subdirectories are auto-discovered.",
    )
    p.add_argument(
        "--metric", nargs="+", required=True,
        help="One or more metric names to plot, e.g. test_return_mean. "
             "Passing A/B/C node metrics auto-adds D/E.",
    )
    p.add_argument(
        "--save_dir", default=None,
        help="Directory to save PNG plots. Omit to show interactively.",
    )
    p.add_argument("--y_min", type=float, default=None)
    p.add_argument("--y_max", type=float, default=None)
    p.add_argument(
        "--filter_algs", nargs="*", default=[],
        help="Only include algorithms whose directory name contains one of these strings.",
    )
    return p.parse_args()


# ── data loading ──────────────────────────────────────────────────────────────

def _expand_node_metrics(metrics: list[str]) -> list[str]:
    """Auto-complete node-wise metrics so plots always show all five nodes."""
    requested     = list(metrics)
    requested_set = set(requested)

    for prefix, suffixes in [
        ("test_L", ["A", "B", "C", "D", "E"]),
        ("test_echoAct", ["A", "B", "C", "D", "E"]),
    ]:
        partial = {prefix + s + "_mean" for s in "ABC"}
        extra   = [prefix + s + "_mean" for s in "DE"]
        if partial.issubset(requested_set):
            for m in extra:
                if m not in requested_set:
                    requested.append(m)
                    requested_set.add(m)

    return requested


def discover_eval_dirs(root: Path) -> list[Path]:
    return sorted(d for d in root.iterdir() if d.is_dir() and d.name.endswith("_eval"))


def load_eval_data(
    root: str | Path,
    metrics: list[str],
    filter_algs: list[str],
) -> dict[str, dict[str, list[float]]]:
    """Load evaluation metrics.  Returns {metric: {alg_label: [value_per_seed]}}."""
    root      = Path(root)
    eval_dirs = discover_eval_dirs(root)

    if not eval_dirs:
        raise FileNotFoundError(
            f"No *_eval directories found under {root}. "
            "Run `python scripts/evaluate.py` first."
        )

    data: dict[str, dict[str, list[float]]] = {m: defaultdict(list) for m in metrics}

    for alg_dir in eval_dirs:
        if filter_algs and not any(f in alg_dir.name for f in filter_algs):
            continue
        alg_label = ALG_DISPLAY.get(alg_dir.name, alg_dir.name)

        for metrics_file in sorted(alg_dir.rglob("metrics.json")):
            try:
                with metrics_file.open() as fh:
                    run_metrics = json.load(fh)
            except (json.JSONDecodeError, OSError):
                warnings.warn(f"Skipping unreadable {metrics_file}")
                continue

            for metric in metrics:
                entry = run_metrics.get(metric)
                if entry:
                    values = entry.get("values", [])
                    if values:
                        data[metric][alg_label].append(values[-1])
                else:
                    warnings.warn(f"Metric '{metric}' not found in {metrics_file}")

    return data


# ── plotting ──────────────────────────────────────────────────────────────────

def _save_or_show(fig: "plt.Figure", save_dir: Path | None, fname: str) -> None:
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        out = save_dir / fname
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"Saved: {out}")
    else:
        plt.show()
    plt.close(fig)


def plot_single_metric(
    data: dict[str, list[float]],
    metric: str,
    save_dir: Path | None,
    y_min: float | None,
    y_max: float | None,
) -> None:
    alg_names = list(data.keys())
    if not alg_names:
        warnings.warn(f"No data for metric '{metric}' — skipping.")
        return

    means   = [float(np.mean(data[a])) for a in alg_names]
    stds    = [float(np.std(data[a]))  for a in alg_names]
    n_seeds = [len(data[a]) for a in alg_names]
    palette = sns.color_palette("muted", len(alg_names))

    fig, ax = plt.subplots(figsize=(max(4, 1.8 * len(alg_names)), 5))
    bars = ax.bar(
        alg_names, means, yerr=stds, capsize=6,
        color=palette, edgecolor="black", linewidth=0.8, zorder=3,
    )
    for bar, m, s, n in zip(bars, means, stds, n_seeds):
        y_pos = bar.get_height() + s + abs(bar.get_height()) * 0.02 + 0.01
        ax.text(
            bar.get_x() + bar.get_width() / 2, y_pos,
            f"{m:.3f}\n±{s:.3f}\n(n={n})",
            ha="center", va="bottom", fontsize=9,
        )

    metric_label = METRIC_DISPLAY.get(metric, metric)
    ax.set_ylabel(metric_label, fontsize=12)
    ax.set_title(f"Evaluation: {metric_label}", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3, zorder=0)
    if y_min is not None or y_max is not None:
        ax.set_ylim(y_min, y_max)
    fig.tight_layout()
    _save_or_show(fig, save_dir, f"eval_{metric}.png")


def plot_multi_metric(
    all_data: dict[str, dict[str, list[float]]],
    metrics: list[str],
    save_dir: Path | None,
    y_min: float | None,
    y_max: float | None,
) -> None:
    alg_set: list[str] = []
    for metric in metrics:
        for alg in all_data[metric]:
            if alg not in alg_set:
                alg_set.append(alg)

    if not alg_set:
        warnings.warn("No data for any metric — nothing to plot.")
        return

    n_algs = len(alg_set)
    bar_width = 0.8 / n_algs
    x = np.arange(len(metrics))
    palette = sns.color_palette("muted", n_algs)

    fig, ax = plt.subplots(figsize=(max(6, 2.2 * len(metrics)), 5))
    for i, alg in enumerate(alg_set):
        means = [float(np.mean(all_data[m].get(alg, [0]))) for m in metrics]
        stds  = [float(np.std(all_data[m].get(alg, [0])))  for m in metrics]
        offset = (i - (n_algs - 1) / 2) * bar_width
        bars = ax.bar(
            x + offset, means, bar_width, yerr=stds, capsize=4,
            label=alg, color=palette[i], edgecolor="black", linewidth=0.6, zorder=3,
        )
        for bar, m, s in zip(bars, means, stds):
            y_pos = bar.get_height() + s + abs(bar.get_height()) * 0.02 + 0.01
            ax.text(bar.get_x() + bar.get_width() / 2, y_pos,
                    f"{m:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([METRIC_DISPLAY.get(m, m) for m in metrics], fontsize=10)
    ax.set_title("Evaluation Comparison", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3, zorder=0)
    if y_min is not None or y_max is not None:
        ax.set_ylim(y_min, y_max)
    fig.tight_layout()
    _save_or_show(fig, save_dir, f"eval_{'_'.join(metrics)}.png")


def plot_action_distribution(
    all_data: dict[str, dict[str, list[float]]],
    metrics: list[str],
    save_dir: Path | None,
    y_min: float | None,
    y_max: float | None,
) -> None:
    nodes   = [NODE_LABEL.get(m, m) for m in metrics]
    alg_set: list[str] = []
    for metric in metrics:
        for alg in all_data[metric]:
            if alg not in alg_set:
                alg_set.append(alg)

    if not alg_set:
        warnings.warn("No data for mean action plot — nothing to plot.")
        return

    n_algs    = len(alg_set)
    bar_width = 0.8 / n_algs
    x         = np.arange(len(nodes))
    palette   = sns.color_palette("muted", n_algs)

    fig, ax = plt.subplots(figsize=(max(10, 2.2 * len(nodes)), 5))
    for i, alg in enumerate(alg_set):
        means     = [float(np.mean(all_data[m].get(alg, [0]))) for m in metrics]
        stds      = [float(np.std(all_data[m].get(alg, [0])))  for m in metrics]
        run_counts = [len(all_data[m].get(alg, []))             for m in metrics]
        offset = (i - (n_algs - 1) / 2) * bar_width
        bars = ax.bar(
            x + offset, means, bar_width, yerr=stds,
            label=alg, color=palette[i], edgecolor="black",
            linewidth=0.6, capsize=4, zorder=3,
        )
        for bar, m, s, n in zip(bars, means, stds, run_counts):
            y_pos = bar.get_height() + s + abs(bar.get_height()) * 0.02 + 0.01
            ax.text(bar.get_x() + bar.get_width() / 2, y_pos,
                    f"{m:.3f}\n(n={n})", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Node {nd}" for nd in nodes], fontsize=10)
    ax.set_ylabel("Mean action value", fontsize=12)
    ax.set_title("Mean Action Choice per Edge Node", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3, zorder=0)
    ax.set_ylim(y_min if y_min is not None else 0, y_max)
    fig.tight_layout()
    _save_or_show(fig, save_dir, "eval_action_distribution.png")


# ── entry point ───────────────────────────────────────────────────────────────

def main() -> int:
    args    = parse_args()
    save_dir = Path(args.save_dir) if args.save_dir else None
    sns.set_style("whitegrid")

    metrics  = _expand_node_metrics(args.metric)
    all_data = load_eval_data(args.path, metrics, args.filter_algs or [])

    if all(m in ALL_ACTION_METRICS for m in metrics):
        plot_action_distribution(all_data, metrics, save_dir, args.y_min, args.y_max)
    elif len(metrics) == 1:
        plot_single_metric(all_data[metrics[0]], metrics[0], save_dir, args.y_min, args.y_max)
    else:
        plot_multi_metric(all_data, metrics, save_dir, args.y_min, args.y_max)
    return 0


if __name__ == "__main__":
    sys.exit(main())
