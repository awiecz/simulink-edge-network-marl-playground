"""Install the marl-edge overlay onto a user-supplied EPyMARL clone.

Usage:
    python install_overlay.py /path/to/epymarl

The installer is **idempotent**: running it twice is a no-op. It copies our
edge-network configs and env adapter into the EPyMARL source tree, registers
the env, and weaves three small `llm_bonus` hooks into EPyMARL's runner /
learner / scheme setup. See `patches/*.md` for the human-readable form of
each modification.

Nothing inside the EPyMARL clone is deleted. Each in-place modification is
guarded by a sentinel comment so re-runs detect a prior install and skip.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

OVERLAY_ROOT = Path(__file__).resolve().parent
REPO_ROOT = OVERLAY_ROOT.parent

SENTINEL = "# >>> marl-edge overlay >>>"
END_SENTINEL = "# <<< marl-edge overlay <<<"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _validate_epymarl(epymarl: Path) -> None:
    required = [
        epymarl / "src" / "main.py",
        epymarl / "src" / "envs" / "__init__.py",
        epymarl / "src" / "runners" / "episode_runner.py",
        epymarl / "src" / "learners" / "q_learner.py",
        epymarl / "src" / "run.py",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        sys.exit(
            "ERROR: target does not look like an EPyMARL clone. Missing files:\n  "
            + "\n  ".join(missing)
        )


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"  copied  {src.relative_to(REPO_ROOT)}  ->  {dst}")


def _insert_block(
    file: Path,
    anchor: str,
    block: str,
    *,
    sentinel_tag: str,
    after: bool = True,
    match_index: int = 0,
) -> None:
    """Insert `block` immediately before/after the line containing `anchor`.

    `match_index` selects which occurrence to use (0 = first, 1 = second, ...).
    Idempotent — checks for `sentinel_tag` and skips if found.
    """
    text = file.read_text(encoding="utf-8")
    tag = f"{SENTINEL} {sentinel_tag}"
    if tag in text:
        print(f"  skipped {file}  (already patched: {sentinel_tag})")
        return
    if text.count(anchor) <= match_index:
        sys.exit(
            f"ERROR: anchor occurrence {match_index} not found in {file}.\n"
            f"  anchor: {anchor!r}\n"
            "Your EPyMARL version may have drifted; please file an issue."
        )

    # Wrap the inserted block with sentinel comments so re-runs are safe.
    wrapped = f"{tag}\n{block.rstrip()}\n{END_SENTINEL}\n"

    lines = text.splitlines(keepends=True)
    out = []
    inserted = False
    seen = -1
    for line in lines:
        if not inserted and anchor in line:
            seen += 1
            if seen != match_index:
                out.append(line)
                continue
            if after:
                out.append(line)
                # Match indent of anchor line for the wrapper, but keep block as-is
                indent = line[: len(line) - len(line.lstrip())]
                out.append("".join(indent + ln if ln.strip() else ln
                                   for ln in wrapped.splitlines(keepends=True)))
            else:
                indent = line[: len(line) - len(line.lstrip())]
                out.append("".join(indent + ln if ln.strip() else ln
                                   for ln in wrapped.splitlines(keepends=True)))
                out.append(line)
            inserted = True
        else:
            out.append(line)

    file.write_text("".join(out), encoding="utf-8")
    print(f"  patched {file}  ({sentinel_tag})")


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------

def install_configs(epymarl: Path) -> None:
    print("[1/5] Installing config YAMLs ...")
    src_algs = OVERLAY_ROOT / "config" / "algs"
    src_envs = OVERLAY_ROOT / "config" / "envs"
    dst_algs = epymarl / "src" / "config" / "algs"
    dst_envs = epymarl / "src" / "config" / "envs"
    for f in sorted(src_algs.glob("edge_*.yaml")):
        _copy(f, dst_algs / f.name)
    for f in sorted(src_envs.glob("edge_*.yaml")):
        _copy(f, dst_envs / f.name)


def install_env_adapter(epymarl: Path) -> None:
    print("[2/5] Installing env adapter ...")
    src = OVERLAY_ROOT / "envs" / "edge_network_env.py"
    dst = epymarl / "src" / "envs" / "edge_network_env.py"
    _copy(src, dst)


def install_llm_shaper(epymarl: Path) -> None:
    """Place the LLM shaper into EPyMARL's `utils/` tree."""
    print("[3/5] Installing LLM reward shaper ...")
    src = REPO_ROOT / "src" / "marl_edge" / "llm_reward_shaper.py"
    dst = epymarl / "src" / "utils" / "llm_reward_shaper.py"
    _copy(src, dst)


def patch_smaclite_optional(epymarl: Path) -> None:
    """Make EPyMARL's unconditional SMAClite import optional.

    Stock EPyMARL imports `smaclite_wrapper` (which does `import smaclite`) at
    the top of `envs/__init__.py`. That makes loading the env package — and
    therefore *any* env, including edge_network — fail with
    `ModuleNotFoundError: No module named 'smaclite'` unless the optional SMAC
    stack is installed. Edge-network users never need SMAClite, so we wrap the
    import in a try/except.

    Tolerant: if the exact import line isn't present (e.g. a customised clone),
    this is a no-op rather than a hard error.
    """
    print("[5/6] Making SMAClite import optional ...")
    init = epymarl / "src" / "envs" / "__init__.py"
    text = init.read_text(encoding="utf-8")
    tag = f"{SENTINEL} smaclite_optional"
    if tag in text:
        print(f"  skipped {init}  (already patched: smaclite_optional)")
        return

    target = "from .smaclite_wrapper import SMACliteWrapper"
    lines = text.splitlines(keepends=True)
    idx = next(
        (i for i, ln in enumerate(lines) if ln.rstrip("\r\n") == target),
        None,
    )
    if idx is None:
        # Either a customised clone (lazy SMAClite registration, where the
        # import is indented inside a function) or the line is absent. Match is
        # column-0 only, so indented occurrences are deliberately ignored.
        print(f"  note: top-level '{target}' not found in {init}; nothing to patch.")
        return

    newline = "\r\n" if lines[idx].endswith("\r\n") else "\n"
    block = (
        f"{tag}{newline}"
        f"try:{newline}"
        f"    {target}{newline}"
        f"except ImportError:{newline}"
        f"    # SMAClite is optional and not needed for the edge_network env.{newline}"
        f"    SMACliteWrapper = None{newline}"
        f"{END_SENTINEL}{newline}"
    )
    lines[idx] = block
    init.write_text("".join(lines), encoding="utf-8")
    print(f"  patched {init}  (smaclite_optional)")


def register_env(epymarl: Path) -> None:
    print("[4/6] Registering edge_network in envs/__init__.py ...")
    init = epymarl / "src" / "envs" / "__init__.py"
    text = init.read_text(encoding="utf-8")
    tag = f"{SENTINEL} register_edge_network"
    if tag in text:
        print(f"  skipped {init}  (already registered)")
        return
    import_line = "from .edge_network_env import EdgeNetworkEnv"
    register_line = 'REGISTRY["edge_network"] = lambda **kwargs: EdgeNetworkEnv(**kwargs)'
    block = (
        f"{tag}\n"
        f"{import_line}\n"
        f"if 'REGISTRY' in globals():\n"
        f"    {register_line}\n"
        f"{END_SENTINEL}\n"
    )
    # Append to end — registry is defined earlier in the file, our block is guarded.
    if "REGISTRY = {}" not in text:
        sys.exit("ERROR: cannot find `REGISTRY = {}` in envs/__init__.py")
    init.write_text(text.rstrip() + "\n\n" + block, encoding="utf-8")
    print(f"  patched {init}")


def patch_sources(epymarl: Path) -> None:
    print("[6/6] Patching run.py / episode_runner.py / q_learner.py ...")

    # ---- run.py: add llm_bonus to scheme ----
    _insert_block(
        epymarl / "src" / "run.py",
        anchor='scheme["reward"] = {"vshape": (args.n_agents,)}',
        block=(
            'if getattr(args, "llm_shaping", False):\n'
            '    scheme["llm_bonus"] = {"vshape": (args.n_agents,)}\n'
        ),
        sentinel_tag="run.py:scheme",
    )

    # ---- run.py: make unique_token a valid Windows path ----
    # Upstream builds unique_token from datetime.now(), which contains ':' and
    # ' ' — both illegal in Windows directory names. The token becomes a folder
    # under results/models/, so the first checkpoint save crashes with
    # WinError 123. Sanitise it before it is used as a path.
    _insert_block(
        epymarl / "src" / "run.py",
        anchor="args.unique_token = unique_token",
        block=(
            'unique_token = unique_token.replace(":", "-").replace(" ", "_")\n'
        ),
        sentinel_tag="run.py:unique_token",
        after=False,
    )

    # ---- episode_runner.py: import shaper ----
    runner = epymarl / "src" / "runners" / "episode_runner.py"
    _insert_block(
        runner,
        anchor="from envs import REGISTRY as env_REGISTRY",
        block="from utils.llm_reward_shaper import LLMRewardShaper\n",
        sentinel_tag="episode_runner.py:import",
    )
    # ---- episode_runner.py: instantiate in __init__ ----
    _insert_block(
        runner,
        anchor="self.episode_limit = self.env.episode_limit",
        block="self.reward_shaper = LLMRewardShaper(args)\n",
        sentinel_tag="episode_runner.py:init",
    )
    # ---- episode_runner.py: reset hook ----
    _insert_block(
        runner,
        anchor="self.env.reset()",
        block=(
            "self.reward_shaper.reset_episode()\n"
            "import numpy as _np_overlay\n"
            "self._cached_llm_bonus = _np_overlay.zeros(self.args.n_agents)\n"
        ),
        sentinel_tag="episode_runner.py:reset",
    )
    # ---- episode_runner.py: shape bonus + store in post_transition_data ----
    _insert_block(
        runner,
        anchor="_, reward, terminated, truncated, env_info = self.env.step(actions[0])",
        block=(
            'base_lambda = getattr(self.args, "llm_shaping_lambda", 0.1)\n'
            'if getattr(self.args, "llm_shaping_decay", False):\n'
            '    decay_end = getattr(self.args, "llm_shaping_decay_end", 1.0)\n'
            '    t_max = getattr(self.args, "t_max", 2800)\n'
            '    effective_lambda = base_lambda * max(\n'
            '        0.0, 1.0 - self.t_env / (decay_end * t_max)\n'
            '    )\n'
            'else:\n'
            '    effective_lambda = base_lambda\n'
            'per_episode = getattr(self.args, "llm_shaping_per_episode", False)\n'
            'if per_episode and self.t != 1:\n'
            '    bonus = self._cached_llm_bonus\n'
            '    if self.t == 0:\n'
            '        self.reward_shaper.update_tracking(env_info)\n'
            'else:\n'
            '    bonus = self.reward_shaper.shape(\n'
            '        actions[0], env_info, self.args, self.t_env, test_mode,\n'
            '        lambda_override=effective_lambda,\n'
            '    )\n'
            '    if per_episode:\n'
            '        self._cached_llm_bonus = bonus\n'
        ),
        sentinel_tag="episode_runner.py:shape",
    )
    # ---- episode_runner.py: store bonus in post_transition_data ----
    _insert_block(
        runner,
        anchor='self.batch.update(post_transition_data, ts=self.t)',
        block=(
            'if getattr(self.args, "llm_shaping", False):\n'
            '    post_transition_data["llm_bonus"] = [tuple(float(b) for b in bonus)]\n'
            '    self.batch.update({"llm_bonus": post_transition_data["llm_bonus"]}, ts=self.t)\n'
        ),
        sentinel_tag="episode_runner.py:store_bonus",
        after=False,
    )

    # ---- q_learner.py: inject bonus into targets ----
    qlearner = epymarl / "src" / "learners" / "q_learner.py"
    _insert_block(
        qlearner,
        anchor="if self.args.standardise_returns:",
        block=(
            'if getattr(self.args, "llm_shaping", False):\n'
            '    llm_bonus = batch["llm_bonus"][:, :-1].float()\n'
            '    if self.args.standardise_rewards:\n'
            '        llm_bonus = llm_bonus / (th.sqrt(self.rew_ms.var) + 1e-8)\n'
            '    targets = targets + llm_bonus\n'
        ),
        sentinel_tag="q_learner.py:targets",
        after=False,
        match_index=2,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("epymarl_path", help="Path to your EPyMARL clone (the directory containing src/).")
    args = p.parse_args()

    epymarl = Path(args.epymarl_path).expanduser().resolve()
    if not epymarl.is_dir():
        sys.exit(f"ERROR: not a directory: {epymarl}")

    _validate_epymarl(epymarl)
    print(f"Installing marl-edge overlay into {epymarl} ...\n")

    install_configs(epymarl)
    install_env_adapter(epymarl)
    install_llm_shaper(epymarl)
    register_env(epymarl)
    patch_smaclite_optional(epymarl)
    patch_sources(epymarl)

    print("\nDone. To verify:")
    print("  cd", epymarl)
    print("  python src/main.py --config=edge_qmix --env-config=edge_network")
    return 0


if __name__ == "__main__":
    sys.exit(main())
