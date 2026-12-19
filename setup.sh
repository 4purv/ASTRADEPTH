#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
python_bin="${PYTHON:-python3.14}"
"$python_bin" -c "import sys; assert sys.version_info[:2] == (3,14), 'Use Python 3.14 for the pinned environment'"
command -v npm >/dev/null
if [[ ! -d .venv ]]; then "$python_bin" -m venv .venv; fi
.venv/bin/python -m pip install --upgrade pip
if [[ "$(uname -s)" == Darwin ]]; then
  .venv/bin/python -m pip install --force-reinstall --no-deps 'torch==2.14.1'
else
  .venv/bin/python -m pip install --force-reinstall --no-deps 'torch==2.14.1' --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cpu}"
fi
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/init_settings.py
npm ci --prefix frontend
npm run build --prefix frontend
.venv/bin/python scripts/download_model.py
echo 'Ready. Run: bash start.sh'
