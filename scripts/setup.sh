#!/usr/bin/env bash
# One-shot setup for simulink-edge-network-marl-playground (Linux / macOS).
#
# Creates a Python virtualenv, installs dependencies, clones EPyMARL next to
# this repo (if missing), and applies the edge-network overlay.
#
# It does NOT install the MATLAB Engine for Python — that step depends on your
# MATLAB version; see docs/install.md section 3.
#
# Usage:
#   ./scripts/setup.sh [epymarl_dir]
#
# Environment variables:
#   SKIP_VENV=1   Use the current Python environment instead of creating .venv

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
EPYMARL="${1:-$REPO_ROOT/../epymarl}"

echo "simulink-edge-network-marl-playground setup"
echo "  repo:    $REPO_ROOT"
echo "  epymarl: $EPYMARL"

PYTHON="python3"
if [[ "${SKIP_VENV:-0}" != "1" ]]; then
  if [[ ! -d "$REPO_ROOT/.venv" ]]; then
    echo -e "\n==> Creating virtual environment (.venv)"
    python3 -m venv "$REPO_ROOT/.venv"
  else
    echo -e "\n==> Virtual environment already exists (.venv)"
  fi
  PYTHON="$REPO_ROOT/.venv/bin/python"
else
  echo -e "\n==> Skipping venv creation (SKIP_VENV=1)"
fi

echo -e "\n==> Installing Python dependencies"
"$PYTHON" -m pip install --upgrade pip
"$PYTHON" -m pip install -r "$REPO_ROOT/requirements.txt"

if [[ ! -f "$EPYMARL/src/main.py" ]]; then
  echo -e "\n==> Cloning EPyMARL into $EPYMARL"
  git clone https://github.com/uoe-agents/epymarl.git "$EPYMARL"
else
  echo -e "\n==> EPyMARL already present at $EPYMARL"
fi

echo -e "\n==> Applying edge-network overlay to EPyMARL"
"$PYTHON" "$REPO_ROOT/epymarl_overlay/install_overlay.py" "$EPYMARL"

if [[ -f "$EPYMARL/requirements.txt" ]]; then
  echo -e "\n==> Installing EPyMARL requirements"
  "$PYTHON" -m pip install -r "$EPYMARL/requirements.txt"
fi

echo -e "\nSetup complete.\n"
echo "Next steps:"
echo "  1. Install the MATLAB Engine for Python (see docs/install.md section 3)."
if [[ "${SKIP_VENV:-0}" != "1" ]]; then
  echo "     Activate the venv first:  source .venv/bin/activate"
fi
echo "  2. (Optional) cp .env.example .env  and add your OPENAI_API_KEY."
echo "  3. Verify the wiring:     python scripts/smoke_test.py"
echo "  4. Train:                 ./scripts/train.sh edge_qmix edge_network"
