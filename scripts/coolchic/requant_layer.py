"""Re-quantize saved Cool-chic states with steps per layer and write decodable bitstreams.

For each state (a cc_encode.py workdir whose 0000-frame_encoder.pt keeps the full-precision
networks): layer_quant.quantize (Cool-chic's module search, steps per layer, RDOQ with them), a
bitstream in layer_quant's format, decoded back with layer_quant's decoder, and the decoded PSNR
and rate (every byte of the file), computed as cc_encode.py writes results_decoder.tsv. The
reference is the state's own bitstream (its results_decoder.tsv: Cool-chic's codec).

Options of E0061 (E0060's coarser steps): --shifts tries every step that many powers of 2 coarser
after the search and keeps the shift of the lowest encoder-side RD cost; --ft-itr fine-tunes the
networks at those steps first (straight-through, layer_quant.finetune; --select group keeps the
best point of the fine-tune per group, E0066); --format module keeps Cool-chic's format (no steps
per layer, Cool-chic's own writer and decoder).

Writes outputs/<exp_id>/<name>/<stem>/lmbda-<x>/{bitstream.cool, result.json} (a rerun skips the
states with a result) and states.csv, and logs the table to wandb.
"""

from __future__ import annotations

import argparse
import json
import math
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
    ap.add_argument("--radius", type=int, default=4)
    ap.add_argument("--sweeps", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0, help="RDOQ order")
    ap.add_argument("--format", choices=["layer", "module"], default="layer")
    ap.add_argument("--shifts", nargs="+", type=int, default=[0], help="see the docstring")
    ap.add_argument("--ft-itr", type=int, default=0, help="quantization-aware fine-tune (E0060)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--select", choices=["joint", "group"], default="joint", help="see finetune")
    ap.add_argument("--rdoq-passes", type=int, default=1)
    return ap.parse_args()


def read_decoder_results(workdir: Path) -> dict:
    lines = (workdir / "0000-results_decoder.tsv").read_text().split("\n")
    row = dict(zip(lines[0].split(), lines[1].split(), strict=True))
    return {"loss": float(row["loss"]) / 1000, "psnr": float(row["psnr_db"]),
            "bpp": float(row["rate_bpp"])}  # fmt: skip


def decoded_rd(bitstream: Path, image: Path, lmbda: float, n_bytes: int) -> dict:
    """As cc_encode.py: decode the file, distortion against the image, rate = every byte."""
    from coolchic.bitstream.decode import decode_video
    from coolchic.io.io import load_frame_data_from_file
    from coolchic.training.loss import loss_function

    decoded = decode_video(str(bitstream), decoded_path=None, max_decoding_order=0)["0"]
    target = load_frame_data_from_file(str(image), 0)
    with torch.no_grad():
        logs = loss_function(
            decoded_image=decoded.data,
            target_image=target.data,
            rate_latent_bit={"total_rate": torch.tensor(n_bytes * 8.0)},
            dist_weight={"mse": 1.0},
            lmbda=lmbda,
            compute_logs=True,
        )
    return {
        "loss": float(logs.loss),
        "psnr": 10 * math.log10(1 / logs.detailed_dist["mse"]),
        "bpp": float(logs.total_rate_bpp),
    }


def process_state(args, frame, cs, image: Path, state: Path, out: Path, lmbda: float) -> dict:
    from coolchic.bitstream.encode import encode_frame
    from coolchic.component.frame import load_frame_encoder

    device = frame.data.data.device
    t0 = time.time()
    fe = load_frame_encoder(str(state / "0000-frame_encoder.pt"))
    fe.to_device(device)
    fe.set_to_eval()
    cc = fe.coolchic_enc["residue"]
    saved = lq.Plan(cc)
    saved.from_module_search()
    enc_saved = lq.evaluate(fe, frame, lmbda, saved)
    cc._load_full_precision_param()
    plan = lq.quantize(
        fe, frame, lmbda, args.radius, args.sweeps, args.seed, args.rdoq_passes,
        split=() if args.format == "module" else lq.SPLIT, shifts=args.shifts,
        ft_itr=args.ft_itr, lr=args.lr, select=args.select,
    )  # fmt: skip
    enc_layer = lq.evaluate(fe, frame, lmbda, plan)
    t_quant = time.time() - t0

    if args.format == "layer":
        lq.install_encoder()  # module: Cool-chic's own writer and decoder, untouched
    out.mkdir(parents=True, exist_ok=True)
    bitstream = out / "bitstream.cool"
    n_bytes = len(encode_frame(fe, str(bitstream), cs))
    t_enc = time.time() - t0 - t_quant
    dec = decoded_rd(bitstream, image, lmbda, n_bytes)
    torch.use_deterministic_algorithms(False)  # encode_frame turns it on for the process
    t_dec = time.time() - t0 - t_quant - t_enc
    ref = read_decoder_results(state)
    res = {
        "state": str(state),
        "lmbda": lmbda,
        "ref": ref,
        "layer": {**dec, "bytes": n_bytes},
        "dJ_pct": 100 * (dec["loss"] / ref["loss"] - 1),
        "enc_saved": enc_saved,
        "enc_layer": enc_layer,
        "enc_dJ_pct": 100 * (enc_layer["loss"] / enc_saved["loss"] - 1),
        "steps": {k: [round(math.log2(q), 2), o] for k, (q, o) in plan.as_dict().items()},
        "table_symbols": plan.table_symbols(),
        "format": args.format,
        "shift": plan.shift,
        "trials": {str(k): v for k, v in plan.trials.items()},
        "seconds": {"quantize": t_quant, "encode": t_enc, "decode": t_dec},
    }
    print(
        f"  dJ {res['dJ_pct']:+.2f}% (encoder estimate {res['enc_dJ_pct']:+.2f}%) "
        f"PSNR {ref['psnr']:.3f} -> {dec['psnr']:.3f} bpp {ref['bpp']:.5f} -> {dec['bpp']:.5f} "
        f"table {plan.table_bits()} bits shift {plan.shift} "
        f"[{t_quant:.0f}+{t_enc:.0f}+{t_dec:.0f}s]",
        flush=True,
    )
    return res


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
    run = start_run(args.exp_id, args.name, cfg, job_type="encode", tags=["nn-rate"])
    rows = []
    for lmbda in args.lmbdas:  # the low rates (given first) come out early
        for stem in args.images:
            out = run.out_dir / stem / f"lmbda-{lmbda:g}"
            if (out / "result.json").exists():
                res = json.loads((out / "result.json").read_text())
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
                state = state / f"lmbda-{lmbda:g}"
                res = process_state(args, frame, cs, paths[stem], state, out, lmbda)
                (out / "result.json").write_text(json.dumps(res, indent=1))
            rows.append(
                {
                    "stem": stem,
                    "lmbda": lmbda,
                    "dJ_pct": res["dJ_pct"],
                    "enc_dJ_pct": res["enc_dJ_pct"],
                    **{f"ref_{k}": v for k, v in res["ref"].items()},
                    **{f"layer_{k}": v for k, v in res["layer"].items()},
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(run.out_dir / "states.csv", index=False)
    table = df.groupby("lmbda")[["dJ_pct", "enc_dJ_pct"]].agg(["mean", "min", "max"])
    print(table.round(2).to_string(), flush=True)
    run.wandb_run.log({"states": wandb.Table(dataframe=df)})
    run.finish(
        {f"lmbda_{lm:g}/{a}_{b}": float(v) for lm, r in table.iterrows() for (a, b), v in r.items()}
    )


if __name__ == "__main__":
    main()
