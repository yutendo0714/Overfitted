#!/usr/bin/env python
"""Fine-tune a converged Cool-chic encoding, with or without a Dynamic Dictionary in the rate.

J0+ / J2 / J3 of the DD proposal (docs/proposals, section 12.6): start from
<state>/0000-frame_encoder.pt (its full-precision parameters, stored before NN quantization),
train more iterations with a softround phase and a hardround (STE) phase like the end of
Cool-chic's intra preset, quantize the networks with quantize_model + rdoq_model as
cc_encode.py does, and write <out>/finetune.json with, before and after:

    rate under the DD rate model (ideal; only with --dd), rate of the same latents and networks
    under the plain ARM, PSNR, RD loss (MSE + lambda * rate), and the learnt DD parameters.

The softround phase does not compare its states with the starting one: Cool-chic's train()
reloads the best state of a phase at its end, the converged start would always win against the
re-heated states and the whole phase would be thrown away. The softround phase keeps its own
best state; the hardround phase is a normal Cool-chic phase. Defaults continue Cool-chic's main
phase at its end point (temperature 0.08, noise 0.15): a higher temperature or a fresh optimiser
at a large lr degrades the hardround loss for thousands of iterations (E0006 protocol scan).

The paired comparison is J2 (with --dd) against J0+ (same command without --dd): both start
from the same encoding and get the same optimisation budget, so their difference isolates the
effect of the DD rate model on the re-optimised latents (and networks with --modules all).
No bitstream is written: the DD rate is ideal (Phase 3 builds the real coder).

    cd third_party/Cool-Chic && python /path/to/scripts/coolchic/finetune.py \
        --state /abs/outputs/E0001/kodak/kodim01/lmbda-0.001 --image /dpl/kodak/kodim01.png \
        --lmbda 0.001 --out /abs/outputs/E0006/... [--dd '{...}'] [--modules latent]
"""

import argparse
import contextlib
import json
import time
from pathlib import Path

import torch

from overfitted.coolchic import dd_patch, import_coolchic


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--state", type=Path, required=True, help="workdir of a finished cc_encode")
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--lmbda", type=float, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dd", default=None, help="DD config JSON (see dd_patch.py); none = J0+")
    p.add_argument("--n_soft", type=int, default=1500, help="softround iterations")
    p.add_argument("--n_hard", type=int, default=500, help="hardround (STE) iterations")
    p.add_argument("--lr_hard", type=float, default=1e-4, help="initial lr of the hardround phase")
    p.add_argument("--lr", type=float, default=1e-3, help="initial lr of the softround phase")
    p.add_argument("--sr_temp", type=float, nargs=2, default=(0.08, 0.08))
    p.add_argument("--noise", type=float, nargs=2, default=(0.15, 0.15))
    p.add_argument(
        "--modules", choices=("all", "latent"), default="all", help="parameters to fine-tune"
    )
    p.add_argument("--no_compile", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0", help="cpu: small checks while the GPU is busy")
    return p.parse_args()


def evaluate(frame_encoder, frame, lmbda: float, test) -> dict:
    """test() with the current rate model, and with the plain ARM if a DD is enabled."""
    logs = test(frame_encoder=frame_encoder, frame=frame, dist_weight={"mse": 1.0}, lmbda=lmbda)
    out = _logs(logs, "dd" if dd_patch.CONFIG is not None else "arm", lmbda)
    if dd_patch.CONFIG is not None:
        saved, dd_patch.CONFIG = dd_patch.CONFIG, None
        try:
            logs = test(
                frame_encoder=frame_encoder, frame=frame, dist_weight={"mse": 1.0}, lmbda=lmbda
            )
        finally:
            dd_patch.CONFIG = saved
        out.update(_logs(logs, "arm", lmbda))
    return out


def _logs(logs, tag: str, lmbda: float) -> dict:
    """PSNR, rates [bpp] and RD cost J = MSE + lambda * rate (x1000, as Cool-chic prints it)."""
    mse = float(logs.detailed_dist["mse"])
    latent = float(logs.total_rate_latent_bpp)
    nn = float(logs.total_rate_nn_bpp)
    return {
        "psnr_db": float(logs.detailed_dist_db["psnr_db"]),
        "mse": mse,
        f"{tag}_latent_bpp": latent,
        f"{tag}_nn_bpp": nn,
        f"{tag}_rate_bpp": latent + nn,
        f"{tag}_J": 1000.0 * (mse + lmbda * (latent + nn)),
    }


@contextlib.contextmanager
def _start_never_best(train_mod):
    """Inside train(): the first test() (the state at the start of the phase) gets an infinite
    loss, so the best state kept at the end of the phase is one reached during the phase."""
    orig = train_mod.test
    first = [True]

    def test(*args, **kwargs):
        logs = orig(*args, **kwargs)
        if first[0]:
            first[0] = False
            logs.loss = logs.loss * float("inf")
        return logs

    train_mod.test = test
    try:
        yield
    finally:
        train_mod.test = orig


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    dd = json.loads(args.dd) if args.dd else None

    import_coolchic()
    if dd:
        dd_patch.enable(dd)
        print(f"[finetune] DD rate enabled: {dd}", flush=True)
    import coolchic.training.train as train_mod
    from coolchic.component.frame import load_frame_encoder
    from coolchic.component.video import frame_to_device
    from coolchic.io.io import load_frame_data_from_file
    from coolchic.nnquant.quantizemodel import quantize_model
    from coolchic.nnquant.rdoq import rdoq_model
    from coolchic.training.presets import TrainerPhase
    from coolchic.training.test import test
    from coolchic.training.train import train
    from coolchic.utils.codingstructure import CodingStructure

    device = args.device
    torch.set_float32_matmul_precision("high")
    cs = CodingStructure(
        n_frames=1, intra_pos=[0], p_pos=[], seq_name=args.image.stem, frame_offset=0
    )
    frame = cs.get_frame_from_coding_order(0)
    frame.set_frame_data(load_frame_data_from_file(str(args.image), 0))
    frame.set_refs_data([])
    frame = frame_to_device(frame, device)

    frame_encoder = load_frame_encoder(str(args.state / "0000-frame_encoder.pt"))
    frame_encoder.to_device(device)
    frame_encoder.set_to_eval()
    record: dict = {"args": {k: str(v) for k, v in vars(args).items()}, "dd": dd}
    record["start_quantized"] = evaluate(frame_encoder, frame, args.lmbda, test)

    for cc_enc in frame_encoder.coolchic_enc.values():
        cc_enc._load_full_precision_param()  # back to the float networks, reset q steps
        cc_enc.full_precision_param = None
    record["start_float"] = evaluate(frame_encoder, frame, args.lmbda, test)

    if args.modules == "latent":
        for name, prm in frame_encoder.named_parameters():
            prm.requires_grad_("latent" in name or ".dd." in name)
    n_train = sum(p.numel() for p in frame_encoder.parameters() if p.requires_grad)
    record["n_trainable"] = n_train

    search = bool(dd) and dd.get("rule", "window") in ("search", "random")
    model = frame_encoder
    if not (args.no_compile or search):
        torch._dynamo.reset()
        model = torch.compile(frame_encoder, dynamic=False, mode="reduce-overhead", fullgraph=True)

    phases = []
    if args.n_soft > 0:
        phases.append(
            TrainerPhase(
                lr=args.lr,
                max_itr=args.n_soft,
                patience=args.n_soft,
                schedule_lr=True,
                quantizer_type="softround",
                quantizer_noise_type="gaussian",
                softround_temperature=tuple(args.sr_temp),
                noise_parameter=tuple(args.noise),
                lmbda=args.lmbda,
                betas_latent=(0.9, 0.999),
                betas_model=(0.95, 0.95),
                precondition_frequency_model=10,
            )
        )
    if args.n_hard > 0:
        phases.append(
            TrainerPhase(
                lr=args.lr_hard,
                max_itr=args.n_hard,
                patience=args.n_hard,
                schedule_lr=True,
                quantizer_type="hardround",
                quantizer_noise_type="none",
                lmbda=args.lmbda,
                betas_latent=(0.9, 0.999),
                betas_model=(0.95, 0.95),
                precondition_frequency_model=10,
            )
        )
    t0 = time.time()
    for k, phase in enumerate(phases):
        print(f"{'-' * 30} Training phase: {k:>2} {'-' * 30}\n", flush=True)
        if phase.quantizer_type == "softround":
            with _start_never_best(train_mod):
                model = train(frame_encoder=model, frame=frame, training_phase=phase)
        else:
            model = train(frame_encoder=model, frame=frame, training_phase=phase)
    record["train_sec"] = time.time() - t0
    frame_encoder.set_to_eval()
    record["end_float"] = evaluate(frame_encoder, frame, args.lmbda, test)

    t0 = time.time()
    frame_encoder._store_full_precision_param()
    frame_encoder = quantize_model(
        frame_encoder=frame_encoder, frame=frame, dist_weight={"mse": 1.0}, lmbda=args.lmbda
    )
    frame_encoder = rdoq_model(
        frame_encoder=frame_encoder, frame=frame, dist_weight={"mse": 1.0}, lmbda=args.lmbda
    )
    record["quant_sec"] = time.time() - t0
    record["end_quantized"] = evaluate(frame_encoder, frame, args.lmbda, test)

    if dd and dd_patch.dump(args.out / "dd_params.json"):
        record["dd_params"] = json.loads((args.out / "dd_params.json").read_text())
    (args.out / "finetune.json").write_text(json.dumps(record, indent=1))
    s, e = record["start_quantized"], record["end_quantized"]
    tag = "dd" if dd else "arm"
    print(
        f"[finetune] start  {s['psnr_db']:.4f} dB  arm {s['arm_rate_bpp']:.5f} bpp  "
        f"J {s['arm_J']:.5f}\n"
        f"[finetune] end    {e['psnr_db']:.4f} dB  {tag} {e[f'{tag}_rate_bpp']:.5f} bpp  "
        f"arm {e['arm_rate_bpp']:.5f} bpp  J({tag}) {e[f'{tag}_J']:.5f}  "
        f"dJ {100 * (e[f'{tag}_J'] / s['arm_J'] - 1):+.3f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
