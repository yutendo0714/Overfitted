"""Quantization-aware training of the sent networks (E0054).

    nn_qat_patch.enable(lmbda=0.02, shift=1)

Cool-chic trains its networks in full precision and picks their q-steps after training (one per
module and weight / bias, by RD search), then RDOQ. Quantizing costs little at the step the
search picks (E0053: 0.55% of J at lambda 2e-2), but most of the network bits are the precision
term of the exp-Golomb code: k + 1 bits per parameter, zeros included, where the order k follows
q so that q 2^k stays near 2^-1..2^-3 (E0016). One step coarser saves about a bit per parameter
(about 1,900 bits for a Kodak image, some 4.5% of J at lambda 2e-2 on kodim23), which the search
does not take because the networks are not robust to it. Here every training forward (grad
enabled) adds uniform noise U(-q/2, q/2) to the weights and biases of the ARM and IFCE layers
(ArmLinear) and of the trainable synthesis layers (SynthesisConv2d), at q = HOP's median step for
the encode's lambda (E0016, interpolated in log lambda) times 2^shift, the proxy of rounding to
that step. The search, RDOQ and the bitstream are unchanged: they pick whatever step is best for
the robust networks. Evaluation (no grad: test(), the q-step search) sees the clean weights.

With mode "ste" the training forwards round the parameters to the step instead (straight-through:
the forward sees round(p / q) q, the gradient goes to p unchanged), i.e. they fit the grid the
parameters are sent on rather than the average over all roundings that the noise stands for.

With start > 0 the noise begins only once the frame encoder has run start * n_itr training
iterations (Cool-chic's counter, warm-up included; E0054: noise from the first iteration costs
0.2 dB of fit before any quantization): the networks fit first, then learn to bear the steps. The
switch is a module flag read by the forwards, so the compiled frame encoder recompiles once.

The forwards replace the ones of delta_arm_patch (ArmLinear: difference from a shared ARM, L1) and
syn_l1_patch (SynthesisConv2d: L1) with the same computation plus the noise, and mark the classes
as patched, so those modules, enabled before or after, keep their per-encoder settings (w_s / b_s,
l1_mu) and this forward. With q = 0 on a layer the forward is theirs.
"""

import math

import torch
import torch.nn.functional as F

from overfitted.coolchic.delta_arm_patch import _L1Grad, _layers

# HOP's median log2 q-step per lambda (E0016: Kodak, E0001, 7-24 states per lambda)
LAMBDAS = (1e-4, 4e-4, 1e-3, 4e-3, 2e-2)
LOG2_STEP = {
    "arm": {"weight": (-8, -7, -7, -6, -6), "bias": (-7, -6, -6, -6, -5)},
    "ifce": {"weight": (-7, -6, -6, -6, -5), "bias": (-6, -4.5, -4.5, -5, -4.5)},
    "synthesis": {"weight": (-12, -10, -9, -8, -7), "bias": (-13, -11.5, -10, -9, -7.5)},
}
MODULES = tuple(LOG2_STEP)

_CFG: dict | None = None
_NOISE_ON = True  # False until start * n_itr iterations when enabled with start > 0
_MODE = "noise"  # or "ste": round to the step, straight-through


def base_step(module: str, kind: str, lmbda: float) -> float:
    """HOP's median q-step for (module, kind) at lmbda: linear in log10(lambda) between the
    measured lambdas (clamped outside), rounded to a power of two as Cool-chic's step tables."""
    xs = [math.log10(v) for v in LAMBDAS]
    ys = LOG2_STEP[module][kind]
    x = min(max(math.log10(lmbda), xs[0]), xs[-1])
    for i in range(len(xs) - 1):
        if x <= xs[i + 1]:
            t = (x - xs[i]) / (xs[i + 1] - xs[i])
            return 2.0 ** math.floor(ys[i] + t * (ys[i + 1] - ys[i]) + 0.5)
    return 2.0 ** math.floor(ys[-1] + 0.5)


def steps(lmbda: float, shift: float, modules: tuple[str, ...] = MODULES) -> dict:
    """{module: {"weight": q, "bias": q}} of the noise for an encode at lmbda."""
    return {
        m: {k: base_step(m, k, lmbda) * 2.0**shift for k in ("weight", "bias")} for m in modules
    }


def _noisy(p: torch.Tensor, q: float) -> torch.Tensor:
    if _MODE == "ste":  # with a shared ARM this rounds the difference, not the sum
        return p + (torch.round(p / q) * q - p).detach()
    return p + (torch.rand_like(p) - 0.5) * q


def lin_forward(self, x):
    """delta_arm_patch's ArmLinear forward (L1, difference from w_s / b_s) + the noise."""
    w, b = self.weight, self.bias
    if torch.is_grad_enabled():
        mu = getattr(self, "l1_mu", 0.0)
        if mu:
            w, b = _L1Grad.apply(w, mu), _L1Grad.apply(b, mu)
        qw = getattr(self, "qat_q_w", 0.0)
        if qw and _NOISE_ON:
            w, b = _noisy(w, qw), _noisy(b, self.qat_q_b)
    w_s = getattr(self, "w_s", None)  # None: a layer built before the patch
    if w_s is None:
        y = F.linear(x, w, bias=b)
    else:
        y = F.linear(x, w + w_s, bias=b + self.b_s)
    return y + x if self.residual else y


def conv_forward(self, x):
    """syn_l1_patch's SynthesisConv2d forward (L1) + the noise."""
    padded_x = F.pad(x, (self.pad, self.pad, self.pad, self.pad), mode="replicate")
    w, b = self.weight, self.bias
    if torch.is_grad_enabled():
        mu = getattr(self, "l1_mu", 0.0)
        if mu:
            w, b = _L1Grad.apply(w, mu), _L1Grad.apply(b, mu)
        qw = getattr(self, "qat_q_w", 0.0)
        if qw and _NOISE_ON:
            w, b = _noisy(w, qw), _noisy(b, self.qat_q_b)
    y = F.conv2d(padded_x, w, b, groups=self.groups)
    return y + x if self.residual else y


def _set_steps(cc) -> None:
    from coolchic.component.core.synthesis import SynthesisConv2d

    if _CFG is None:
        return
    q = _CFG["steps"]
    if cc.arm is not None:
        for layer, name in _layers(cc):
            module = "ifce" if name.startswith("ifce.") else "arm"
            on = module in q
            layer.qat_q_w = q[module]["weight"] if on else 0.0
            layer.qat_q_b = q[module]["bias"] if on else 0.0
    if cc.synthesis is not None:
        for m in cc.synthesis.modules():
            if isinstance(m, SynthesisConv2d):
                on = "synthesis" in q and m.weight.requires_grad  # not the fixed output transform
                m.qat_q_w = q["synthesis"]["weight"] if on else 0.0
                m.qat_q_b = q["synthesis"]["bias"] if on else 0.0


def _start_noise_after(n_iterations: float) -> None:
    """Switch the noise on once a frame encoder's iteration counter reaches n_iterations."""
    from coolchic.component import frame as framemod

    mon = framemod.EncoderMonitor
    if getattr(mon, "_qat_patched", False):
        mon._qat_start = n_iterations
        return
    increment = mon.increment_iterations

    def increment_iterations(self, n: float) -> None:
        global _NOISE_ON
        increment(self, n)
        if not _NOISE_ON and self.iterations_counter >= mon._qat_start:
            _NOISE_ON = True
            print(f"[nn_qat_patch] noise on at iteration {self.iterations_counter:g}", flush=True)

    mon.increment_iterations = increment_iterations
    mon._qat_start = n_iterations
    mon._qat_patched = True


def enable(
    lmbda: float,
    shift: float = 0.0,
    modules: tuple[str, ...] = MODULES,
    start: float = 0.0,
    n_itr: int | None = None,
    mode: str = "noise",
) -> dict:
    """Noise at HOP's median step for lmbda times 2^shift on the given modules (of arm, ifce,
    synthesis), from the first training iteration or, with start in (0, 1), from start * n_itr
    iterations on; mode "noise" (uniform noise of the step) or "ste" (rounding to it,
    straight-through). Returns the steps."""
    global _CFG, _NOISE_ON, _MODE
    from coolchic.component.core import arm as armmod
    from coolchic.component.core import coolchic as ccmod
    from coolchic.component.core import synthesis as synmod

    unknown = set(modules) - set(MODULES)
    if unknown or not modules:
        raise ValueError(f"modules must be a non-empty subset of {MODULES}, got {modules}")
    if not 0.0 <= start < 1.0:
        raise ValueError(f"start must be in [0, 1), got {start}")
    if start > 0 and not n_itr:
        raise ValueError("start > 0 needs the encode's n_itr")
    if mode not in ("noise", "ste"):
        raise ValueError(f"mode must be noise or ste, got {mode}")
    _CFG = {
        "lmbda": float(lmbda),
        "shift": float(shift),
        "start": float(start),
        "mode": mode,
        "steps": steps(lmbda, shift, modules),
    }
    _NOISE_ON = start <= 0
    _MODE = mode
    if start > 0:
        _start_noise_after(start * n_itr)

    lin = armmod.ArmLinear
    if not getattr(lin, "_qat_patched", False):
        if not getattr(lin, "_delta_patched", False):
            # the buffers delta_arm_patch adds (zeros unless it sets them), so that it can still
            # be enabled after this and find its layers as it builds them
            lin_init = lin.__init__

            def lin_init_patched(self, in_channels, out_channels, residual=False):
                lin_init(self, in_channels, out_channels, residual)
                self.register_buffer(
                    "w_s", torch.zeros(out_channels, in_channels), persistent=False
                )
                self.register_buffer("b_s", torch.zeros(out_channels), persistent=False)

            lin.__init__ = lin_init_patched
            lin._delta_patched = True  # delta_arm_patch must not replace this forward
        lin.forward = lin_forward
        lin._qat_patched = True

    conv = synmod.SynthesisConv2d
    if not getattr(conv, "_qat_patched", False):
        conv.forward = conv_forward
        conv._syn_l1_patched = True  # syn_l1_patch must not replace this forward
        conv._qat_patched = True

    cls = ccmod.CoolChicEncoder
    if not getattr(cls, "_qat_patched", False):
        init, reinit = cls.__init__, cls.reinitialize_parameters

        def __init__(self, *args, **kwargs):
            init(self, *args, **kwargs)
            _set_steps(self)

        def reinitialize_parameters(self):
            reinit(self)
            _set_steps(self)

        cls.__init__ = __init__
        cls.reinitialize_parameters = reinitialize_parameters
        cls._qat_patched = True
    return _CFG["steps"]
