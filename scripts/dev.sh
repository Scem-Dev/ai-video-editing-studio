#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python3 "$ROOT/scripts/check_deps.py"

echo "Starting AI Video Studio Backend (http://127.0.0.1:8000) and Frontend (http://127.0.0.1:3000)..."

(cd "$ROOT/backend" && uv run uvicorn app.main:app --reload --reload-dir app --host 127.0.0.1 --port 8000) &
BACKEND_PID=$!

(cd "$ROOT/frontend" && npm run dev) &
FRONTEND_PID=$!

trap 'kill "$BACKEND_PID" "$FRONTEND_PID" 2>/dev/null || true' EXIT INT TERM
wait
