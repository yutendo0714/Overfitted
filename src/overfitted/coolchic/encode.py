"""Run the Cool-chic encoder (cc_encode.py) as a subprocess and read back what it produced.

One `EncodeJob` = one image at one lambda. Its workdir receives everything cc_encode.py writes
(0000-frame_encoder.pt, result TSVs, decoded PNG, bitstream.cool) plus our encode.log.
"""

import csv
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..paths import PROJECT_ROOT
from . import COOLCHIC_ROOT

DD_ENTRY = PROJECT_ROOT / "scripts" / "coolchic" / "cc_encode_dd.py"
DELTA_ENTRY = PROJECT_ROOT / "scripts" / "coolchic" / "cc_encode_delta.py"

FRAME_PREFIX = "0000-"  # single intra frame: display order 0


@dataclass
class EncodeJob:
    image: Path
    lmbda: float
    workdir: Path
    dec_cfg: str = "cfg/dec/intra/hop.cfg"  # relative to COOLCHIC_ROOT
    n_itr: int = 10000
    extra_args: list[str] = field(default_factory=list)
    dd: dict | None = None  # Dynamic Dictionary rate (scripts/coolchic/cc_encode_dd.py)
    shared_arm: str | None = None  # frozen shared ARM, not sent (coolchic.shared_arm_patch)
    arm_switch: dict | None = None  # switch to it after a training phase (E0047)
    delta_arm: dict | None = None  # ARM sent as a difference from a shared one (E0048)
    delta_codec: dict | None = None  # ... decodable, and the exact network rate (E0051)
    syn_l1: dict | None = None  # L1 rate proxy on the synthesis (E0052, through cc_encode_delta)
    qat: dict | None = None  # noise of the q-step on the sent networks (E0054, cc_encode_delta)

    @property
    def bitstream(self) -> Path:
        return self.workdir / "bitstream.cool"

    @property
    def log_path(self) -> Path:
        return self.workdir / "encode.log"

    @property
    def frame_encoder(self) -> Path:
        return self.workdir / f"{FRAME_PREFIX}frame_encoder.pt"

    @property
    def encoder_only(self) -> bool:
        return "--nobitstream" in self.extra_args

    def is_done(self) -> bool:
        if self.encoder_only:  # no bitstream, so no decoder results
            return (self.workdir / f"{FRAME_PREFIX}results_encoder.tsv").is_file() and (
                self.workdir / f"{FRAME_PREFIX}frame_encoder.pt"
            ).is_file()
        return (self.workdir / f"{FRAME_PREFIX}results_decoder.tsv").is_file()

    def command(self) -> list[str]:
        plain = (
            self.shared_arm is None
            and self.arm_switch is None
            and self.delta_arm is None
            and self.delta_codec is None
            and self.syn_l1 is None
            and self.qat is None
        )
        if self.dd is None and plain:
            entry = ["cc_encode.py"]
        else:
            entry = [str(DD_ENTRY), "--dd", json.dumps(self.dd or {}, sort_keys=True)]
            if self.shared_arm:
                entry += ["--shared-arm", str(self.shared_arm)]
            if self.arm_switch:
                entry += ["--arm-switch", json.dumps(self.arm_switch, sort_keys=True)]
            if self.delta_arm:
                entry += ["--delta-arm", json.dumps(self.delta_arm, sort_keys=True)]
            if self.delta_codec is not None or self.syn_l1 is not None or self.qat is not None:
                # cc_encode_delta.py hands the rest to DD_ENTRY (exact rate unless told otherwise)
                codec = json.dumps(self.delta_codec or {}, sort_keys=True)
                entry = [str(DELTA_ENTRY), "--delta-codec", codec, *entry[1:]]
                if self.syn_l1 is not None:
                    entry += ["--syn-l1", json.dumps(self.syn_l1, sort_keys=True)]
                if self.qat is not None:
                    entry += ["--qat", json.dumps(self.qat, sort_keys=True)]
        return [
            sys.executable,
            *entry,
            "-i",
            str(self.image),
            "-o",
            str(self.bitstream),
            f"--workdir={self.workdir}/",
            f"--dec_cfg_residue={self.dec_cfg}",
            f"--n_itr={self.n_itr}",
            f"--lmbda={self.lmbda}",
            *self.extra_args,
        ]


STOP = threading.Event()  # set by the caller to stop launching / kill running encodes
_RUNNING: set[subprocess.Popen] = set()
_LOCK = threading.Lock()


def stop_all() -> None:
    """Stop the batch: no new encodes start, running ones are terminated."""
    STOP.set()
    with _LOCK:
        for proc in list(_RUNNING):
            proc.terminate()


def run_encode(job: EncodeJob, threads: int | None = None) -> dict:
    """Run one encode to completion (blocking). Returns {"returncode", "wall_s"}.

    The child gets its own session so that a Ctrl-C in the terminal reaches only the batch
    driver, which then calls stop_all(); returncode is None if STOP was already set, and also
    (with "skipped": "done" or "claimed") if the job was finished or is being run by another
    driver (see `claim`).
    """
    if STOP.is_set():
        return {"returncode": None, "wall_s": 0.0}
    # another driver may have finished or taken the job since this one listed it
    if job.is_done():
        return {"returncode": None, "wall_s": 0.0, "skipped": "done"}
    if not claim(job.workdir):
        return {"returncode": None, "wall_s": 0.0, "skipped": "claimed"}
    try:
        return _run(job, threads)
    finally:
        release(job.workdir)


CLAIM = ".claim"


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def claim(workdir: Path) -> bool:
    """Take a job's workdir for this process; False if another live process holds it.

    Several batch drivers can then share one job list: each skips the jobs another one runs.
    A claim left by a dead process of this host is taken over. (Two drivers taking over the
    same stale claim at the same moment could both win; stale claims only follow a crash.)
    """
    workdir.mkdir(parents=True, exist_ok=True)
    path = workdir / CLAIM
    host = socket.gethostname()
    for _ in range(3):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                h, pid = path.read_text().split()
                stale = h == host and not _alive(int(pid))
            except (OSError, ValueError):
                return False  # being written (or removed) right now
            if not stale:
                return False
            path.unlink(missing_ok=True)
            continue
        with os.fdopen(fd, "w") as f:
            f.write(f"{host} {os.getpid()}")
        return True
    return False


def release(workdir: Path) -> None:
    """Remove this process's claim on a workdir (a claim of another process is left alone)."""
    path = workdir / CLAIM
    try:
        if path.read_text().split() == [socket.gethostname(), str(os.getpid())]:
            path.unlink()
    except (OSError, ValueError):
        pass


def _run(job, threads: int | None) -> dict:
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    if threads:
        env["OMP_NUM_THREADS"] = str(threads)
        env["MKL_NUM_THREADS"] = str(threads)
    t0 = time.perf_counter()
    with open(job.log_path, "w") as log:
        log.write("$ " + " ".join(job.command()) + "\n")
        log.flush()
        proc = subprocess.Popen(
            job.command(),
            cwd=COOLCHIC_ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        with _LOCK:
            _RUNNING.add(proc)
        try:
            rc = proc.wait()
        finally:
            with _LOCK:
                _RUNNING.discard(proc)
    return {"returncode": rc, "wall_s": time.perf_counter() - t0}


def _read_ws_table(path: str | Path) -> list[dict]:
    """Read a whitespace-separated table with a header line (Cool-chic's *.tsv files)."""
    lines = [ln.split() for ln in Path(path).read_text().splitlines() if ln.strip()]
    header, rows = lines[0], lines[1:]
    return [dict(zip(header, row, strict=False)) for row in rows]


def _num(x: str) -> float | str:
    try:
        return float(x)
    except ValueError:
        return x


def read_results(job: EncodeJob) -> dict:
    """Final numbers of a finished job: encoder-side estimate, decoded bitstream, file size."""
    enc = _read_ws_table(job.workdir / f"{FRAME_PREFIX}results_encoder.tsv")[-1]
    if job.encoder_only:  # --nobitstream: the encoder-side numbers stand in for the decoded ones
        dec, n_bytes = dict(enc), 0
    else:
        dec = _read_ws_table(job.workdir / f"{FRAME_PREFIX}results_decoder.tsv")[-1]
        n_bytes = job.bitstream.stat().st_size
    n_pixels = int(float(dec["n_pixels"]))
    out = {
        "seq_name": dec["seq_name"],
        "lmbda": float(dec["lmbda"]),
        "n_pixels": n_pixels,
        "img_size": enc.get("img_size"),
        # decoded bitstream (what counts)
        "psnr_db": float(dec["psnr_db"]),
        "rate_bpp": float(dec["rate_bpp"]),
        "loss": float(dec["loss"]),
        "bitstream_bytes": n_bytes,
        "file_bpp": 8.0 * n_bytes / n_pixels,
        # encoder-side estimate after NN quantization (no real entropy coder)
        "enc_psnr_db": float(enc["psnr_db"]),
        "enc_rate_bpp": float(enc["rate_bpp"]),
        "enc_latent_bpp": float(enc["latent_bpp"]),
        "enc_nn_bpp": float(enc["nn_bpp"]),
        "enc_time_sec": float(enc["time_sec"]),
        "enc_itr": int(float(enc["itr"])),
        "mac_per_pixel": float(enc["mac_decoded_pixel"]),
    }
    for k, v in enc.items():
        if k.startswith("residue_") and k.endswith("_rate_bpp"):
            out["enc_nn_" + k[len("residue_") : -len("_rate_bpp")] + "_bpp"] = float(v)
    return out


_BANNER_RE = re.compile(r"^-+\s+(Warm-up phase|Training phase):\s+(\d+)\s+-+$")
_CANDIDATE_RE = re.compile(r"^Candidate n° (\d+) , ID = (\d+)")
_CURVE_FIELDS = [
    "loss",
    "nn_bpp",
    "latent_bpp",
    "dist_db",
    "psnr_db",
    "rate_bpp",
    "time_sec",
    "itr",
]


def parse_training_log(log_path: Path) -> list[dict]:
    """Training-progress rows printed by cc_encode.py, tagged with their stage.

    Returns dicts with the _CURVE_FIELDS (floats) plus lr / sr_temp / noise when printed, and
    `stage` = "warmup<k>/cand<id>" or "train<k>". Rows under "Results at the end of the phase"
    and the RDOQ tables are skipped (they repeat or describe NN quantization).
    """
    rows: list[dict] = []
    stage = None
    header: list[str] | None = None
    dd: dict = {}  # learnt DD parameters printed just before the next progress row
    for raw in Path(log_path).read_text(errors="replace").splitlines():
        line = raw.strip()
        if line.startswith("[dd] {"):
            dd = _flatten_dd(json.loads(line[5:]))
            continue
        if m := _BANNER_RE.match(line):
            kind, k = m.groups()
            stage = f"warmup{k}" if kind.startswith("Warm") else f"train{k}"
            header = None
            dd = {}
            continue
        if stage and (m := _CANDIDATE_RE.match(line)):
            stage = re.sub(r"/cand\d+$", "", stage) + f"/cand{m.group(2)}"
            continue
        if line.startswith("Results at the end") or line.startswith("Time quantize_model"):
            header = None
            if line.startswith("Time quantize_model"):
                stage = None
            continue
        if line.startswith("loss ") and "itr" in line:
            fields = line.split()
            header = fields if "lr" in fields else None  # only progress tables carry lr
            continue
        if header and stage and line and line[0] in "0123456789-":
            vals = line.split()
            row = {"stage": stage}
            for name, val in zip(header, vals, strict=False):
                if name == "record":
                    break
                row[name] = _num(val)
            if all(isinstance(row.get(f), float) for f in _CURVE_FIELDS):
                rows.append(row | dd)
                dd = {}
    return rows


def _flatten_dd(d: dict) -> dict:
    """{"alpha": [..], "gamma": [..], "slope": [..]} -> {"dd_alpha_g0": .., ...}; drops w_logit."""
    out = {}
    for key in ("alpha", "gamma", "slope"):
        for i, v in enumerate(d.get(key, [])):
            out[f"dd_{key}_g{i}"] = float(v)
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def job_to_dict(job: EncodeJob) -> dict:
    d = asdict(job)
    d["image"] = str(job.image)
    d["workdir"] = str(job.workdir)
    return d
