#!/usr/bin/env python
"""Create an experiment record docs/experiments/E####_<slug>.md and add it to the index.

    python scripts/new_experiment.py coolchic-kodak-repro \
        --title "Cool-chic reproduction on Kodak" --phase P01

Prints the new experiment ID; use it as the exp_id of every run of that experiment (wandb group).
"""

import argparse
import datetime
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "docs" / "experiments"
TEMPLATE = EXP_DIR / "_template.md"
INDEX = EXP_DIR / "index.md"
ID_RE = re.compile(r"^E(\d{4})_")


def next_id() -> str:
    nums = [int(m.group(1)) for p in EXP_DIR.glob("E*_*.md") if (m := ID_RE.match(p.name))]
    return f"E{max(nums, default=0) + 1:04d}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("slug", help="short kebab-case name, e.g. coolchic-kodak-repro")
    ap.add_argument("--title", required=True, help="one-line title of the experiment")
    ap.add_argument("--phase", default="-", help="research phase, e.g. P01")
    ap.add_argument("--id", dest="exp_id", help="use this ID instead of the next free one")
    args = ap.parse_args()

    if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", args.slug):
        sys.exit(f"slug must be kebab-case: {args.slug!r}")
    exp_id = args.exp_id or next_id()
    if not re.fullmatch(r"E\d{4}", exp_id):
        sys.exit(f"ID must look like E0001: {exp_id!r}")
    if any(EXP_DIR.glob(f"{exp_id}_*.md")):
        sys.exit(f"{exp_id} already exists")

    today = datetime.date.today().isoformat()
    path = EXP_DIR / f"{exp_id}_{args.slug}.md"
    fields = {"ID": exp_id, "TITLE": args.title, "DATE": today, "PHASE": args.phase}
    text = TEMPLATE.read_text()
    for key, value in fields.items():
        text = text.replace("{{" + key + "}}", value)
    path.write_text(text)
    row = f"| [{exp_id}]({path.name}) | {today} | {args.phase} | {args.title} | planned | - |"
    with INDEX.open("a") as f:
        f.write(row + "\n")

    print(exp_id)
    print(f"record: {path.relative_to(ROOT)}", file=sys.stderr)


if __name__ == "__main__":
    main()
