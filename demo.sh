#!/usr/bin/env bash
# Shortcuts for the demo. Run from Git Bash with the virtual environment active.
#   bash demo.sh setup              install packages, download the model, check TMDB
#   bash demo.sh loop ["request"]   run the agent loop
#   bash demo.sh ui ["request"]     run the terminal display with the demo profile
#   bash demo.sh web                start the web page at http://127.0.0.1:8000

cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

mode="$1"
request="${2:-a funny movie under 100 minutes}"

case "$mode" in
  setup)
    python -m pip install -r requirements.txt || exit 1
    ollama pull qwen3:8b || exit 1
    echo "Checking TMDB..."
    if result="$(python -m agent_tools.media search --title "The Matrix")"; then
      echo "TMDB check passed."
    else
      echo "TMDB check failed: $result"
      exit 1
    fi
    ;;
  loop)
    python -m agent.agent_loop "$request"
    ;;
  ui)
    python -m user_display.user_display --details \
      --profile data/local/demo_profile.json \
      --preferences data/local/demo_preferences.json \
      "$request"
    ;;
  web)
    python -m web.server
    ;;
  *)
    echo 'Usage: bash demo.sh setup | loop ["request"] | ui ["request"] | web'
    exit 1
    ;;
esac