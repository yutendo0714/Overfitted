"""Fine-tuning jobs: continue a finished Cool-chic encoding with scripts/coolchic/finetune.py.

A `FinetuneJob` has the interface `run_encode` needs (workdir, log_path, command()), so the same
parallel runner drives encodes and fine-tunes. `read_finetune` flattens <workdir>/finetune.json.
"""

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from ..paths import PROJECT_ROOT

FINETUNE_ENTRY = PROJECT_ROOT / "scripts" / "coolchic" / "finetune.py"
STAGES = ("start_quantized", "start_float", "end_float", "end_quantized")


@dataclass
class FinetuneJob:
    image: Path
    lmbda: float
    state: Path  # workdir of the finished encode to start from
    workdir: Path
    dd: dict | None = None  # Dynamic Dictionary rate (src/overfitted/coolchic/dd_patch.py)
    n_soft: int = 2000
    n_hard: int = 500
    lr: float = 1e-3
    lr_hard: float = 1e-4
    sr_temp: tuple[float, float] | None = None  # None: finetune.py default
    noise: tuple[float, float] | None = None
    modules: str = "all"
    seed: int = 0
    no_compile: bool = False

    @property
    def log_path(self) -> Path:
        return self.workdir / "finetune.log"

    @property
    def result_path(self) -> Path:
        return self.workdir / "finetune.json"

    def is_done(self) -> bool:
        return self.result_path.is_file()

    def state_ready(self) -> bool:
        return (self.state / "0000-results_decoder.tsv").is_file()

    def command(self) -> list[str]:
        cmd = [
            sys.executable,
            str(FINETUNE_ENTRY),
            "--state",
            str(self.state),
            "--image",
            str(self.image),
            "--lmbda",
            str(self.lmbda),
            "--out",
            str(self.workdir),
            "--n_soft",
            str(self.n_soft),
            "--n_hard",
            str(self.n_hard),
            "--lr",
            str(self.lr),
            "--lr_hard",
            str(self.lr_hard),
            "--modules",
            self.modules,
            "--seed",
            str(self.seed),
        ]
        if self.sr_temp is not None:
            cmd += ["--sr_temp", *(str(t) for t in self.sr_temp)]
        if self.noise is not None:
            cmd += ["--noise", *(str(t) for t in self.noise)]
        if self.dd:
            cmd += ["--dd", json.dumps(self.dd, sort_keys=True)]
        if self.no_compile:
            cmd.append("--no_compile")
        return cmd


def finetune_job_to_dict(job: FinetuneJob) -> dict:
    d = asdict(job)
    for k in ("image", "state", "workdir"):
        d[k] = str(d[k])
    return d


def read_finetune(job: FinetuneJob) -> dict:
    """Flat dict of the numbers in finetune.json, plus the changes of the RD cost.

    <stage>_<key> for every stage (start_quantized ... end_quantized) and key (psnr_db, mse,
    arm_/dd_ latent_bpp, nn_bpp, rate_bpp, J). dJ_pct: end J under the trained rate model
    (DD if any, else ARM) relative to the start (plain ARM, quantized J0); dJ_arm_pct: the same
    with the plain ARM at the end (what the current bitstream format would give).
    """
    rec = json.loads(job.result_path.read_text())
    out: dict = {"lmbda": job.lmbda, "train_sec": rec.get("train_sec"), "n_trainable": None}
    out["n_trainable"] = rec.get("n_trainable")
    out["quant_sec"] = rec.get("quant_sec")
    for stage in STAGES:
        for k, v in rec.get(stage, {}).items():
            out[f"{stage}_{k}"] = v
    tag = "dd" if job.dd else "arm"
    j0 = out["start_quantized_arm_J"]
    out["dJ_pct"] = 100.0 * (out[f"end_quantized_{tag}_J"] / j0 - 1.0)
    out["dJ_arm_pct"] = 100.0 * (out["end_quantized_arm_J"] / j0 - 1.0)
    out["dR_pct"] = 100.0 * (
        out[f"end_quantized_{tag}_rate_bpp"] / out["start_quantized_arm_rate_bpp"] - 1.0
    )
    out["dPSNR_db"] = out["end_quantized_psnr_db"] - out["start_quantized_psnr_db"]
    params = rec.get("dd_params") or {}
    for key in ("alpha", "gamma", "slope"):
        for i, v in enumerate(params.get(key, [])):
            out[f"dd_{key}_g{i}"] = v
    for i, v in enumerate(params.get("head_bias", [])):  # shared head (E0023)
        out[f"dd_head_bias_{i}"] = v
    return out
