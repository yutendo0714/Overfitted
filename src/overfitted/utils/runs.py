"""Experiment-run bookkeeping: output directory, provenance, and the wandb run, in one call.

Every run belongs to an experiment ID (E####) that has a record in docs/experiments/ (create it with
`python scripts/new_experiment.py`). The wandb run gets group=<exp_id>, the record's path in its
notes, and git/command provenance in config["_meta"], so a run can always be traced back to its
record and code, and the record links the wandb group (see docs/conventions.md).

    run = start_run("E0001", "kodak/kodim01/lmbda-0.001", cfg, job_type="encode")
    run.log({"loss": 0.1}, step=0)
    run.finish({"bpp": 0.5, "psnr": 33.1})
"""

import datetime
import json
import socket
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import wandb
from omegaconf import DictConfig, OmegaConf

from ..paths import DOCS_ROOT, OUTPUT_ROOT, PROJECT_ROOT
from .git import git_info

WANDB_PROJECT = "overfitted"


def find_experiment_doc(exp_id: str) -> Path | None:
    docs = sorted((DOCS_ROOT / "experiments").glob(f"{exp_id}_*.md"))
    return docs[0] if docs else None


@dataclass
class Run:
    exp_id: str
    name: str
    out_dir: Path
    wandb_run: Any

    def log(self, data: dict, step: int | None = None) -> None:
        self.wandb_run.log(data, step=step)

    def finish(self, summary: dict | None = None) -> None:
        """Store final metrics in the wandb summary and in <out_dir>/summary.json."""
        if summary:
            self.wandb_run.summary.update(summary)
            (self.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        self.wandb_run.finish()


def start_run(
    exp_id: str,
    name: str,
    cfg: DictConfig | dict | None = None,
    *,
    job_type: str = "train",
    tags: list[str] | None = None,
    mode: str | None = None,
) -> Run:
    """Create outputs/<exp_id>/<name>/, save config + provenance there, and start a wandb run.

    `mode` is passed to wandb.init ("online" / "offline" / "disabled"); None defers to WANDB_MODE.
    """
    doc = find_experiment_doc(exp_id)
    if doc is None:
        raise FileNotFoundError(
            f"no record docs/experiments/{exp_id}_*.md; create it with scripts/new_experiment.py"
        )
    out_dir = OUTPUT_ROOT / exp_id / name
    out_dir.mkdir(parents=True, exist_ok=True)

    if isinstance(cfg, DictConfig):
        cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    else:
        cfg_dict = dict(cfg or {})
    meta = {
        "exp_id": exp_id,
        "doc": str(doc.relative_to(PROJECT_ROOT)),
        "git": git_info(),
        "argv": [sys.executable, *sys.argv],
        "host": socket.gethostname(),
        "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "out_dir": str(out_dir),
    }
    (out_dir / "config.yaml").write_text(OmegaConf.to_yaml(OmegaConf.create(cfg_dict)))

    wandb_run = wandb.init(
        project=WANDB_PROJECT,
        group=exp_id,
        job_type=job_type,
        name=f"{exp_id}/{name}",
        tags=[exp_id, *(tags or [])],
        notes=meta["doc"],
        config={**cfg_dict, "_meta": meta},
        dir=OUTPUT_ROOT,
        mode=mode,
    )
    meta["wandb"] = {
        "entity": wandb_run.entity,
        "project": wandb_run.project,
        "id": wandb_run.id,
        "url": getattr(wandb_run, "url", None),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return Run(exp_id, name, out_dir, wandb_run)
