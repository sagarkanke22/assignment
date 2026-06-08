#!/bin/bash
set -e

ROOT="$(cd "$(dirname "$0")" && pwd)"
BACKEND="$ROOT/backend"
FRONTEND="$ROOT/frontend"

# ── Check .env ──────────────────────────────────────────────
if [ ! -f "$BACKEND/.env" ]; then
  echo "ERROR: $BACKEND/.env not found."
  echo "Create it with: ANTHROPIC_API_KEY=your_key"
  exit 1
fi

if ! grep -q "ANTHROPIC_API_KEY=sk-" "$BACKEND/.env" 2>/dev/null; then
  echo "ERROR: ANTHROPIC_API_KEY looks empty or invalid in $BACKEND/.env"
  exit 1
fi

echo "✓ .env found"

# ── Backend ─────────────────────────────────────────────────
echo ""
echo "Starting backend on http://localhost:8000 ..."
cd "$BACKEND"

if [ ! -d ".venv" ]; then
  echo "  Creating Python virtualenv..."
  python3 -m venv .venv
  .venv/bin/pip install --quiet -r requirements.txt
fi

.venv/bin/uvicorn main:app --reload --port 8000 &
BACKEND_PID=$!
echo "  Backend PID: $BACKEND_PID"

# ── Frontend ─────────────────────────────────────────────────
echo ""
echo "Starting frontend on http://localhost:5173 ..."
cd "$FRONTEND"

if [ ! -d "node_modules" ]; then
  echo "  Installing npm packages..."
  npm install --silent
fi

npm run dev &
FRONTEND_PID=$!
echo "  Frontend PID: $FRONTEND_PID"

# ── Cleanup on Ctrl+C ────────────────────────────────────────
cleanup() {
  echo ""
  echo "Shutting down..."
  kill $BACKEND_PID $FRONTEND_PID 2>/dev/null
  exit 0
}
trap cleanup INT TERM

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  App:     http://localhost:5173"
echo "  API:     http://localhost:8000"
echo "  API docs: http://localhost:8000/docs"
echo "  Press Ctrl+C to stop"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

wait
