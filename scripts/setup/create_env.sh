#!/usr/bin/env bash
# (Re)create the project virtualenv: Python from pyenv (.python-version), packages from pip.
#
#   scripts/setup/create_env.sh            # resolve latest allowed versions, then rewrite requirements/lock.txt
#   scripts/setup/create_env.sh --locked   # reproduce exactly from requirements/lock.txt
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

PY_VERSION="$(cat .python-version)"
pyenv install --skip-existing "$PY_VERSION"
PYTHON="$(pyenv prefix "$PY_VERSION")/bin/python"

"$PYTHON" -m venv .venv
.venv/bin/pip install --upgrade pip setuptools wheel
.venv/bin/pip install -r requirements/torch-cu130.txt

if [[ "${1:-}" == "--locked" ]]; then
    .venv/bin/pip install -r requirements/lock.txt --extra-index-url https://download.pytorch.org/whl/cu130
    .venv/bin/pip install --no-deps -e ".[dev,coolchic]"
else
    .venv/bin/pip install -e ".[dev,coolchic]"
    .venv/bin/pip freeze --exclude-editable > requirements/lock.txt
    echo "wrote requirements/lock.txt"
fi

.venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
