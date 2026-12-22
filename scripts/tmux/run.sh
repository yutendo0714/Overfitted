#!/usr/bin/env bash
# Run a command in a new window of the project tmux session, with the project env activated and
# all output tee'd to logs/<YYYYmmdd-HHMMSS>_<name>.log. The window stays open after the command
# ends so its output can be inspected.
#
#   scripts/tmux/run.sh <name> <command> [args...]
#   scripts/tmux/run.sh E0000-smoke python scripts/smoke_test.py
#
# Session name: $OVF_TMUX_SESSION (default "ovf").  Watch: tmux attach -t ovf  (detach: C-b d)
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: $0 <name> <command> [args...]" >&2
    exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SESSION="${OVF_TMUX_SESSION:-ovf}"
NAME="$1"
shift
LOG="$ROOT/logs/$(date +%Y%m%d-%H%M%S)_${NAME}.log"
mkdir -p "$ROOT/logs"

CMD="$(printf '%q ' "$@")"
QROOT="$(printf '%q' "$ROOT")"
QLOG="$(printf '%q' "$LOG")"
INNER="cd $QROOT && source scripts/activate.sh && { echo \"[\$(date -Is)] START $CMD\"; \
echo \"[git] \$(git rev-parse --short HEAD 2>/dev/null) \$(git rev-parse --abbrev-ref HEAD 2>/dev/null)\"; \
$CMD; rc=\$?; echo \"[\$(date -Is)] EXIT \$rc\"; } 2>&1 | tee $QLOG"

if tmux has-session -t "=$SESSION" 2>/dev/null; then
    WINDOW="$(tmux new-window -d -P -F '#{window_id}' -t "=$SESSION:" -n "$NAME" -c "$ROOT")"
else
    WINDOW="$(tmux new-session -d -P -F '#{window_id}' -s "$SESSION" -n "$NAME" -c "$ROOT")"
fi
tmux send-keys -t "$WINDOW" "$INNER" C-m

echo "started '$NAME' in tmux session '$SESSION' (window $WINDOW)"
echo "log: ${LOG#"$ROOT"/}"
