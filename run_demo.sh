#!/usr/bin/env bash
set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

mkdir -p logs
: > logs/live.log

# Launch a second Kitty window (auto-tiled by Hyprland) to stream live logs
kitty --title "JalSanket Live Logs" -e bash -c "tail -f '$PROJECT_DIR/logs/live.log'" &
LOG_PID=$!

# Automatically close the log Kitty window when you quit main.py
trap 'kill "$LOG_PID" 2>/dev/null || true' EXIT

# Activate venv and start the interactive 3-node controller
source "$PROJECT_DIR/.venv/bin/activate"
python "$PROJECT_DIR/src/main.py" --batch-size 10 "$@"
