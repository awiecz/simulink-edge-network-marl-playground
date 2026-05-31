"""Evaluate trained EPyMARL checkpoints on the edge-network environment.

Discovers model directories matching the EPyMARL naming convention
(`<config>_seed<N>_<env_config>_<date>`) inside a models/ subdirectory,
and runs one evaluation job per checkpoint.

Usage:
    # evaluate every model found for edge_qmix on edge_network_complex
    python scripts/evaluate.py \\
        --epymarl  /path/to/epymarl \\
        --models   /path/to/epymarl/results/models \\
        --config   edge_qmix \\
        --env      edge_network_complex

    # limit to 10 test episodes, pass extra EPyMARL args
    python scripts/evaluate.py \\
        --epymarl  /path/to/epymarl \\
        --models   /path/to/epymarl/results/models \\
        --config   edge_iql_llm_shaped \\
        --env      edge_network_complex \\
        --n_episodes 10 \\
        -- render=True

Cross-platform: works on Linux, macOS, and Windows.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--epymarl", default=None,
        help="Path to your EPyMARL clone (default: $EPYMARL env var, "
             "or ../epymarl relative to this repo).",
    )
    p.add_argument(
        "--models", default=None,
        help="Directory containing model checkpoint subdirs "
             "(default: <epymarl>/results/models).",
    )
    p.add_argument(
        "--config", required=True,
        help="EPyMARL algorithm config, e.g. 'edge_qmix' or 'edge_iql_llm_shaped'.",
    )
    p.add_argument(
        "--env", required=True,
        help="EPyMARL env config, e.g. 'edge_network' or 'edge_network_complex'.",
    )
    p.add_argument(
        "--n_episodes", type=int, default=20,
        help="Number of test episodes per checkpoint (default: 20).",
    )
    p.add_argument(
        "--name", default=None,
        help="Sacred run name prefix (default: <config>_eval).",
    )
    p.add_argument(
        "extra", nargs=argparse.REMAINDER,
        help="Extra EPyMARL 'with key=val' args passed through verbatim.",
    )
    return p.parse_args()


def _find_epymarl(hint: str | None) -> Path:
    candidates = [hint] if hint else []
    candidates += [
        os.environ.get("EPYMARL"),
        str(Path(__file__).resolve().parents[1].parent / "epymarl"),
    ]
    for c in candidates:
        if c and Path(c, "src", "main.py").exists():
            return Path(c).resolve()
    sys.exit(
        "ERROR: EPyMARL not found. Pass --epymarl /path/to/epymarl or set $EPYMARL.\n"
        "Clone: git clone https://github.com/uoe-agents/epymarl.git"
    )


def discover_models(models_dir: Path, config: str, env: str) -> list[Path]:
    """Find all checkpoint dirs matching <config>_seed*_<env>_*."""
    pattern = re.compile(
        r"^" + re.escape(config) + r"_seed\d+_" + re.escape(env) + r"_"
    )
    matches = sorted(
        d for d in models_dir.iterdir()
        if d.is_dir() and pattern.match(d.name)
    )
    return matches


def run_evaluation(
    epymarl: Path,
    checkpoint: Path,
    config: str,
    env: str,
    n_episodes: int,
    name: str,
    extra: list[str],
    src_dir: Path,
) -> int:
    """Launch one EPyMARL evaluation and return its exit code."""
    env_vars = os.environ.copy()
    src_str = str(src_dir)
    existing = env_vars.get("PYTHONPATH", "")
    env_vars["PYTHONPATH"] = f"{src_str}{os.pathsep}{existing}" if existing else src_str

    # Strip a leading '--' separator if the user supplied one
    extra_clean = [a for a in extra if a != "--"]

    cmd = [
        sys.executable,
        str(epymarl / "src" / "main.py"),
        f"--config={config}",
        f"--env-config={env}",
        "with",
        f"checkpoint_path={checkpoint}",
        "evaluate=True",
        f"test_nepisode={n_episodes}",
        f"name={name}",
        *extra_clean,
    ]
    print(f"\n==> Evaluating: {checkpoint.name}")
    print(f"    Command: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=str(epymarl), env=env_vars)
    return result.returncode


def main() -> int:
    args = parse_args()

    epymarl = _find_epymarl(args.epymarl)
    models_dir = Path(args.models) if args.models else epymarl / "results" / "models"
    src_dir = Path(__file__).resolve().parents[1] / "src"

    if not models_dir.is_dir():
        sys.exit(f"ERROR: models directory not found: {models_dir}")

    checkpoints = discover_models(models_dir, args.config, args.env)
    if not checkpoints:
        sys.exit(
            f"No model checkpoints found for config='{args.config}' env='{args.env}' "
            f"in {models_dir}.\n"
            "Expected directories matching: "
            f"{args.config}_seed<N>_{args.env}_<datetime>"
        )

    name = args.name or f"{args.config}_eval"
    print(f"Found {len(checkpoints)} checkpoint(s) for {args.config} / {args.env}")

    failures = 0
    for ckpt in checkpoints:
        rc = run_evaluation(
            epymarl, ckpt, args.config, args.env,
            args.n_episodes, name, args.extra, src_dir,
        )
        if rc != 0:
            print(f"  WARNING: evaluation of {ckpt.name} exited with code {rc}")
            failures += 1

    if failures:
        print(f"\n{failures}/{len(checkpoints)} evaluation(s) failed.")
    else:
        print(f"\nAll {len(checkpoints)} evaluation(s) completed successfully.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
