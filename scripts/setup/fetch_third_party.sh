#!/usr/bin/env bash
# Clone the reference implementations into third_party/ at the commits recorded in
# third_party/README.md. Existing clones are left untouched apart from checking out the commit.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT/third_party"

# directory  url  commit
REPOS=(
    "Cool-Chic https://github.com/Orange-OpenSource/Cool-Chic.git a6fe38a414dd098b39c41636bd6e423626402f7e"
    "c3_neural_compression https://github.com/google-deepmind/c3_neural_compression.git e63e7519641db3d431cff623127fb2dcb825069f"
)

for entry in "${REPOS[@]}"; do
    read -r dir url commit <<< "$entry"
    [[ -d "$dir/.git" ]] || git clone -q "$url" "$dir"
    git -C "$dir" fetch -q origin
    git -C "$dir" checkout -q "$commit"
    echo "$dir @ $(git -C "$dir" rev-parse --short HEAD)"
done
