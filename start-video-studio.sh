#!/bin/bash
# One-click Video Studio launcher — no sudo/system installs needed.
# Usage:  ./start-video-studio.sh
# Then open:  http://localhost:8000
set -e
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
PORT="${PORT:-8000}"

echo "🎬 Video Studio — AI video generation agents"
echo "   UI: http://0.0.0.0:$PORT"

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "❌ python3 not found — install Python 3.10+ first (https://www.python.org/downloads/)"
  exit 1
fi

# Use a local venv — no system packages, no sudo, no --break-system-packages
if [ ! -d ".venv" ]; then
  echo "📦 Creating virtual environment (first run only)..."
  "$PYTHON" -m venv .venv
fi

echo "📦 Installing dependencies (first run only)..."
.venv/bin/python -m pip install --quiet -r requirements-video.txt

echo "🚀 Starting the server..."
exec .venv/bin/python -m video_agents.cli serve --port "$PORT"
