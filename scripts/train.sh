#!/usr/bin/env bash
# Train a MARL algorithm on the Simulink edge-network.
#
# Usage:
#   ./scripts/train.sh <config> <env_config> [extra EPyMARL args...]
#
# Examples:
#   ./scripts/train.sh edge_qmix edge_network_complex
#   ./scripts/train.sh edge_qmix_llm_shaped edge_network_complex with t_max=4000
#
# Environment variables:
#   EPYMARL      Path to your EPyMARL clone (default: ../epymarl)
#   MARL_EDGE_SRC  Path to the marl_edge src/ dir (default: <repo>/src)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

EPYMARL="${EPYMARL:-$REPO_ROOT/../epymarl}"
MARL_EDGE_SRC="${MARL_EDGE_SRC:-$REPO_ROOT/src}"

if [[ ! -f "$EPYMARL/src/main.py" ]]; then
  echo "ERROR: EPyMARL not found at '$EPYMARL'." >&2
  echo "Clone it with: git clone https://github.com/uoe-agents/epymarl.git $EPYMARL" >&2
  echo "Then run:       python epymarl_overlay/install_overlay.py $EPYMARL" >&2
  exit 1
fi

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <config> <env_config> [extra args...]" >&2
  echo "  config:     e.g. edge_qmix, edge_iql, edge_qmix_llm_shaped" >&2
  echo "  env_config: e.g. edge_network, edge_network_complex" >&2
  exit 1
fi

CONFIG="$1"; ENV_CONFIG="$2"; shift 2

export PYTHONPATH="$MARL_EDGE_SRC:${PYTHONPATH:-}"

# Auto-load .env so LLM-shaped runs pick up OPENAI_API_KEY.
if [[ -f "$REPO_ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$REPO_ROOT/.env"
  set +a
  echo "    Loaded environment from .env"
fi

cd "$EPYMARL"
echo "==> Training: config=$CONFIG  env=$ENV_CONFIG"
echo "    PYTHONPATH includes $MARL_EDGE_SRC"
echo "    Extra args: $*"
echo

python src/main.py \
  --config="$CONFIG" \
  --env-config="$ENV_CONFIG" \
  "$@"
