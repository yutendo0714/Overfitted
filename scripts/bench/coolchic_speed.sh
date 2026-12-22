#!/usr/bin/env bash
# Time Cool-chic 5.0.1 encodes (third_party/Cool-Chic) on this GPU, one image at a time.
# Per-phase timings, peak GPU memory and the decoded RD point are in Cool-chic's own log output.
#
#   scripts/bench/coolchic_speed.sh <out_dir> <n_itr> <image.png> [<image.png> ...]
#   DEC_CFG=cfg/dec/intra/hop.cfg LMBDA=0.001 (defaults; override via environment)
#
# P00 run (docs/environment.md):
#   scripts/tmux/run.sh P00-coolchic-bench scripts/bench/coolchic_speed.sh outputs/P00-bench 2000 \
#       /dpl/kodak/kodim01.png /dpl/clic/professional/valid/gian-reto-tarnutzer-45212.png
set -euo pipefail

if [[ $# -lt 3 ]]; then
    echo "usage: $0 <out_dir> <n_itr> <image.png>..." >&2
    exit 2
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="$(realpath -m "$1")"
N_ITR="$2"
shift 2
DEC_CFG="${DEC_CFG:-cfg/dec/intra/hop.cfg}"
LMBDA="${LMBDA:-0.001}"

cd "$ROOT/third_party/Cool-Chic"
for img in "$@"; do
    name="$(basename "$img" .png)"
    mkdir -p "$OUT/$name"
    start=$(date +%s%N)
    python cc_encode.py -i "$img" -o "$OUT/$name/bitstream.cool" --workdir="$OUT/$name/" \
        --dec_cfg_residue="$DEC_CFG" --n_itr="$N_ITR" --lmbda="$LMBDA"
    end=$(date +%s%N)
    echo "BENCH $name n_itr=$N_ITR dec_cfg=$DEC_CFG lmbda=$LMBDA wall_ms=$(( (end - start) / 1000000 ))"
done
