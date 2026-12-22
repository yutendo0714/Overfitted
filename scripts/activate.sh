# Project environment. Usage (from anywhere):  source /workspace/Overfitted/scripts/activate.sh
# Activates .venv, loads machine-local secrets from .env (gitignored), and sets project paths.

_OVF_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# shellcheck disable=SC1091
source "$_OVF_ROOT/.venv/bin/activate"

if [[ -f "$_OVF_ROOT/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$_OVF_ROOT/.env"
    set +a
fi

export OVF_ROOT="$_OVF_ROOT"
export OVF_DATA_ROOT="${OVF_DATA_ROOT:-/dpl}"
export OVF_OUTPUT_ROOT="${OVF_OUTPUT_ROOT:-$_OVF_ROOT/outputs}"
export WANDB_PROJECT="${WANDB_PROJECT:-overfitted}"
export WANDB_DIR="${WANDB_DIR:-$OVF_OUTPUT_ROOT}"
unset _OVF_ROOT
