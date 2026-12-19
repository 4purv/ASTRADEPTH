#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
[[ -x .venv/bin/python ]] || { echo 'Run bash setup.sh first.' >&2; exit 1; }
[[ -f frontend/dist/index.html ]] || { echo 'Run npm run build --prefix frontend first.' >&2; exit 1; }
exec .venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port "${PORT:-8000}"
