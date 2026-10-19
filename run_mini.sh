#!/usr/bin/env bash
# Runs mini-swe-agent with the team's shared Ollama config.
# bash run_mini.sh
# bash run_mini.sh -t "your task here"
# Extra arguments can be passed straight through to mini agent

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

command -v mini >/dev/null || { echo "mini not found. Activate the venv first (source .venv/Scripts/activate on Windows, source .venv/bin/activate on Mac/Linux)."; exit 1; }

# Keep module commands and the tool catalog relative to the project root.
cd "$SCRIPT_DIR" || exit 1
mini -c mini.yaml -c "$SCRIPT_DIR/agent/ollama.yaml" -c "$SCRIPT_DIR/agent/media.yaml" "$@"
