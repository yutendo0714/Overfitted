"""More passes of Cool-chic's RDOQ, with the module steps and with steps per layer.

Cool-chic moves each quantized NN parameter by +-1..15 steps while the RD score improves, in one
pass over the parameters in random order (nnquant/rdoq.py). A later pass starts from the result
of the earlier one, so it can still move parameters whose best value changed once others moved.
For each saved state (a cc_encode.py workdir with the full-precision networks):

  saved             the state as saved (Cool-chic's module search + one RDOQ pass)
  module            Cool-chic's module search again (Cool-chic's format: no table)
  module+rdoq<p>    after RDOQ pass p (seeds seed, seed + 1, ...)
  module+rdoq1-s<s> control: one pass from the same start with another order (seed s)
  layer, layer+rdoq<p>, layer+rdoq1-s<s>
                    the same with steps per layer (layer_quant.search, the table counted)

J is the encoder-side cost (hard-rounded latents, exact exp-Golomb bits), which E0056 found within
0.01 pt of the decoded one on average. Writes outputs/<exp_id>/<name>/<stem>/lmbda-<x>.json (a
rerun skips the states with a result) and states.csv, and logs the table to wandb.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from overfitted.coolchic import import_coolchic
from overfitted.coolchic import layer_quant as lq


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("exp_id")
    ap.add_argument("--runs", type=Path, required=True, help="e.g. outputs/E0001/kodak")
    ap.add_argument("--images", nargs="+", required=True, help="stems under --runs")
    ap.add_argument("--variant", help="encode_batch variant: <runs>/<stem>/<variant>/rep<r>/")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--lmbdas", nargs="+", type=float, required=True)
    ap.add_argument("--dataset", default="kodak", help="for overfitted.data.list_images")
    ap.add_argument("--name", default="kodak", help="run name: outputs/<exp_id>/<name>/")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--radius", type=int, default=4)
    ap.add_argument("--sweeps", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0, help="order of the first RDOQ pass")
    ap.add_argument("--control-seed", type=int, default=100, help="order of the control pass")
    return ap.parse_args()


def _fmt(r: dict) -> str:
    return (
        f"J {1000 * r['loss']:.4f} nn {r['nn_bits']} table {r['table_bits']} psnr {r['psnr']:.3f}"
    )


def process_state(args, frame, state: Path, lmbda: float) -> dict:
    from coolchic.component.frame import load_frame_encoder
    from coolchic.nnquant.quantizemodel import quantize_model

    device = frame.data.data.device
    fe = load_frame_encoder(str(state / "0000-frame_encoder.pt"))
    fe.to_device(device)
    fe.set_to_eval()
    cc = fe.coolchic_enc["residue"]
    saved = lq.Plan(cc, split=())  # Cool-chic's format: no table
    saved.from_module_search()
    rows = {"saved": lq.evaluate(fe, frame, lmbda, saved)}
    seconds = {}
    print(f"  saved: {_fmt(rows['saved'])}", flush=True)
    for kind in ("module", "layer"):
        t0 = time.time()
        cc._load_full_precision_param()
        fp = {m: getattr(cc, m).get_param() for m in cc.modules_to_send}
        quantize_model(fe, frame, {"mse": 1.0}, lmbda)
        plan = lq.Plan(cc, fp, split=() if kind == "module" else lq.SPLIT)
        plan.from_module_search()
        if kind == "layer":
            lq.search(fe, frame, lmbda, plan, args.radius, args.sweeps)
            for m in plan.modules:
                plan.quantize(m)
        start = {m: {k: v.clone() for k, v in getattr(cc, m).get_param().items()}
                 for m in plan.modules}  # fmt: skip
        rows[kind] = lq.evaluate(fe, frame, lmbda, plan)
        print(f"  {kind}: {_fmt(rows[kind])}", flush=True)
        for p in range(1, args.passes + 1):
            t1 = time.time()
            n = lq.rdoq(fe, frame, lmbda, plan, args.seed + p - 1)
            plan.check_grid()
            name = f"{kind}+rdoq{p}"
            rows[name] = {**lq.evaluate(fe, frame, lmbda, plan), "scored": n}
            seconds[name] = time.time() - t1
            print(f"  {name}: {_fmt(rows[name])} scored {n} [{seconds[name]:.0f}s]", flush=True)
        for m in plan.modules:  # the control: one pass with another order, from the same start
            getattr(cc, m).set_param(start[m])
        n = lq.rdoq(fe, frame, lmbda, plan, args.control_seed)
        plan.check_grid()
        name = f"{kind}+rdoq1-s{args.control_seed}"
        rows[name] = {**lq.evaluate(fe, frame, lmbda, plan), "scored": n}
        print(f"  {name}: {_fmt(rows[name])}", flush=True)
        if kind == "layer":
            rows["layer_steps"] = {k: [q, o] for k, (q, o) in plan.as_dict().items()}
        seconds[kind] = time.time() - t0
    ref = rows["saved"]["loss"]
    for r in rows.values():
        if "loss" in r:
            r["dJ_vs_saved_pct"] = 100 * (r["loss"] / ref - 1)
    return {"state": str(state), "lmbda": lmbda, "rows": rows, "seconds": seconds}


def main() -> None:
    import pandas as pd
    import wandb

    from overfitted.data import list_images
    from overfitted.utils.runs import start_run

    args = parse_args()
    import_coolchic()
    from coolchic.component.video import frame_to_device
    from coolchic.io.io import load_frame_data_from_file
    from coolchic.utils.codingstructure import CodingStructure

    device = "cuda" if torch.cuda.is_available() else "cpu"
    paths = {p.stem: p for p in list_images(args.dataset)}
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    run = start_run(args.exp_id, args.name, cfg, job_type="analysis", tags=["nn-rate"])
    recs = []
    for lmbda in args.lmbdas:
        for stem in args.images:
            out = run.out_dir / stem / f"lmbda-{lmbda:g}.json"
            if out.exists():
                res = json.loads(out.read_text())
            else:
                print(f"{stem} lmbda={lmbda:g}", flush=True)
                cs = CodingStructure(
                    n_frames=1, intra_pos=[0], p_pos=[], seq_name=stem, frame_offset=0
                )
                frame = cs.get_frame_from_coding_order(0)
                frame.set_frame_data(load_frame_data_from_file(str(paths[stem]), 0))
                frame.set_refs_data([])
                frame = frame_to_device(frame, device)
                state = args.runs / stem
                if args.variant:
                    state = state / args.variant / f"rep{args.rep}"
                res = process_state(args, frame, state / f"lmbda-{lmbda:g}", lmbda)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(res, indent=1))
            for name, r in res["rows"].items():
                if "loss" in r:
                    recs.append({"stem": stem, "lmbda": lmbda, "row": name, **r})
    df = pd.DataFrame(recs)
    df.to_csv(run.out_dir / "states.csv", index=False)
    table = df.pivot_table(index="lmbda", columns="row", values="dJ_vs_saved_pct", aggfunc="mean")
    print(table.round(3).to_string(), flush=True)
    run.wandb_run.log({"states": wandb.Table(dataframe=df)})
    run.finish({f"lmbda_{lm:g}/{c}": float(v) for lm, r in table.iterrows() for c, v in r.items()})


if __name__ == "__main__":
    main()
