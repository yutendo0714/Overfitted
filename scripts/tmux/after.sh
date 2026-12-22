#!/usr/bin/env bash
# Start a job in tmux once other jobs have finished. The waiting itself runs in a tmux window
# (named wait-<name>), so it survives the end of the shell or agent session that started it.
# A job counts as finished when its latest log (logs/*_<job>.log, written by run.sh) has an
# "] EXIT" line; a job without any log is waited for until its log appears and exits.
#
#   scripts/tmux/after.sh <job> [<job> ...] -- <name> <command> [args...]
#   scripts/tmux/after.sh E0013-queue E0010-finetune -- E0001-rest python scripts/... n_workers=3
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
inner=0
if [[ "${1:-}" == "--inner" ]]; then  # the waiting part, run inside the tmux window
    inner=1
    shift
fi
jobs=()
while [[ $# -gt 0 && "$1" != "--" ]]; do
    jobs+=("$1")
    shift
done
if [[ $# -lt 3 || ${#jobs[@]} -eq 0 ]]; then
    echo "usage: $0 <job> [<job> ...] -- <name> <command> [args...]" >&2
    exit 2
fi
shift  # --
NAME="$1"
shift

if [[ $inner == 0 ]]; then
    exec scripts/tmux/run.sh "wait-$NAME" scripts/tmux/after.sh --inner "${jobs[@]}" -- "$NAME" "$@"
fi
for j in "${jobs[@]}"; do
    until f=$(ls -t logs/*_"$j".log 2>/dev/null | head -1) && [[ -n "$f" ]] && grep -q "\] EXIT" "$f"; do
        sleep 60
    done
    echo "$(date -Is) $j has exited ($f)"
done
scripts/tmux/run.sh "$NAME" "$@"
