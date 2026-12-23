"""layer_quant: steps per layer, and the bitstream that carries them."""

import copy

import pytest
import torch

from overfitted.coolchic import layer_quant as lq
from overfitted.coolchic.nn_rate import expgolomb_bits
from overfitted.paths import PROJECT_ROOT

STATE = PROJECT_ROOT / "outputs/E0001/kodak/kodim01/lmbda-0.02"
needs_state = pytest.mark.skipif(
    not (STATE / "0000-frame_encoder.pt").exists(), reason="E0001 state not available"
)


def test_eg0_is_cool_chics_order_0_code():
    for v in range(-40, 41):
        assert lq.eg0(v) == int(expgolomb_bits(torch.tensor([v]), 0).sum())


@pytest.fixture
def cc(monkeypatch):
    from overfitted.coolchic import import_coolchic

    import_coolchic()
    from coolchic.bitstream.component import armint
    from coolchic.component.frame import load_frame_encoder

    monkeypatch.setitem(lq._ORIG, "arm_to_fixed_point_param", armint.arm_to_fixed_point_param)
    fe = load_frame_encoder(str(STATE / "0000-frame_encoder.pt"))
    fe.to_device("cpu")
    fe.set_to_eval()
    return fe.coolchic_enc["residue"]


@pytest.fixture
def fe():
    from overfitted.coolchic import import_coolchic

    import_coolchic()
    from coolchic.component.frame import load_frame_encoder

    fe = load_frame_encoder(str(STATE / "0000-frame_encoder.pt"))
    fe.to_device("cpu")
    fe.set_to_eval()
    return fe


def _overrides(cc) -> lq.Plan:
    """Coarser, finer and same-step overrides in every split module; the parameters are put on
    their new grids and the plan stored for the writer."""
    plan = lq.Plan(cc)
    plan.from_module_search()
    changes = {
        "arm.weight.mlp.0": (2.0, -1),
        "arm.weight.stabiliser_branch": (0.5, 1),
        "arm.bias.mlp.4": (1.0, 2),
        "ifce.bias.arms.1.mlp.0": (4.0, 0),
        "synthesis.weight.main_branch.0": (2.0, -1),
        "synthesis.bias.main_branch.6": (0.25, 1),
    }
    for key, (ratio, d_order) in changes.items():
        g = next(g for g in plan.groups if g.key == key)
        q0, k0 = plan.base[(g.module, g.kind)]
        plan.step[key], plan.order[key] = q0 * ratio, k0 + d_order
    plan.step["synthesis.weight.output_transform"] = 0.5
    plan.order["synthesis.weight.output_transform"] = 0
    for m in plan.modules:
        assert plan.quantize(m)
    plan.check_grid()
    lq.store(plan)
    return plan


def _decode(cc, data, desc):
    empty = {m: copy.deepcopy(getattr(cc, m)) for m in lq.MODULE_ORDER}
    return lq.decode_network(
        data, desc, empty["arm"], empty["upsampling"], empty["synthesis"], empty["ifce"]
    )[0]


@needs_state
def test_table_and_parameters_round_trip(cc):
    plan = _overrides(cc)
    syms = plan.table_symbols()
    assert syms[0] == 1 and sum(s == 1 for s in syms) >= 7  # 'any' + 'over' flags at least
    data, desc = lq.encode_network(cc)
    bits = plan.bits()
    assert 8 * len(data) == bits["table"] + bits["payload"] + desc["nn_n_bit_pad"]
    modules = {m: getattr(cc, m) for m in lq.MODULE_ORDER}
    table, n_table = lq.read_table(
        data, desc["nn_n_bit_pad"], modules, cc.nn_q_step, cc.nn_expgol_cnt
    )
    assert n_table == len(syms)
    assert table == {k: (float(q), int(o)) for k, (q, o) in plan.as_dict().items()}
    dec = _decode(cc, data, desc)
    for m in lq.MODULE_ORDER:
        sent, got = getattr(cc, m).get_param(), dec[m].get_param()
        for n, v in sent.items():
            if m in lq.FIXED_POINT:  # integers on the module's finest step
                arm = dec[m] if m == "arm" else dec[m].arms[0]
                q = float(arm._lq_fine.get_value(lq.kind_of(n)))
                assert not torch.is_floating_point(got[n])
                assert torch.equal(got[n].double() * q, v.double()), n
            else:
                assert torch.equal(got[n], v), n


@needs_state
def test_fixed_point_arm_is_cool_chics_on_the_finest_step(cc):
    """The decoder's integer ARM / IFCE parameters equal those of Cool-chic's own codec with the
    whole module on the finest step (every layer's values are on that grid)."""
    from coolchic.bitstream.component.armint import arm_to_fixed_point_param as afp
    from coolchic.bitstream.neuralnet.neuralnet import decode_network, encode_network

    _overrides(cc)
    data, desc = lq.encode_network(cc)
    dec = _decode(cc, data, desc)
    ref_cc = copy.deepcopy(cc)
    del ref_cc._layer_q
    for m in lq.FIXED_POINT:
        arm = dec[m] if m == "arm" else dec[m].arms[0]
        for kind in lq.KINDS:
            ref_cc.nn_q_step.set_value(arm._lq_fine.get_value(kind), m, kind)
            ref_cc.nn_expgol_cnt.set_value(8, m, kind)
    ref_data, ref_desc = encode_network(ref_cc)
    empty = {m: copy.deepcopy(getattr(cc, m)) for m in lq.MODULE_ORDER}
    ref = decode_network(
        ref_data, ref_desc, empty["arm"], empty["upsampling"], empty["synthesis"], empty["ifce"]
    )[0]
    n_ifce = cc.param.output_feature_ifce
    mine = lq.arm_to_fixed_point_param(
        dec["arm"], desc["nn_q_step"].arm, subtract_last_layer=True, n_inter_ft_ctx=n_ifce
    )
    theirs = afp(
        ref["arm"], ref_desc["nn_q_step"].arm, subtract_last_layer=True, n_inter_ft_ctx=n_ifce
    )
    for a, b in zip(mine, theirs, strict=True):
        for x, y in zip(
            a if isinstance(a, list) else [a], b if isinstance(b, list) else [b], strict=True
        ):
            assert torch.equal(x, y)
    for i, arm in enumerate(dec["ifce"].arms):
        kw = {"subtract_last_layer": False, "n_inter_ft_ctx": 0, "no_residual_layer": True}
        mine = lq.arm_to_fixed_point_param(arm, desc["nn_q_step"].ifce, **kw)
        theirs = afp(ref["ifce"].arms[i], ref_desc["nn_q_step"].ifce, **kw)
        for a, b in zip(mine, theirs, strict=True):
            for x, y in zip(
                a if isinstance(a, list) else [a], b if isinstance(b, list) else [b], strict=True
            ):
                assert torch.equal(x, y)


@needs_state
def test_without_a_plan_the_payload_is_cool_chics(cc):
    from coolchic.bitstream.neuralnet.neuralnet import encode_network

    data, desc = lq.encode_network(cc)
    ref_data, ref_desc = encode_network(cc)
    n_split = sum(1 for m in lq.SPLIT if getattr(cc, m) is not None) * 2
    assert (
        8 * len(data) - desc["nn_n_bit_pad"]
        == n_split + 8 * len(ref_data) - ref_desc["nn_n_bit_pad"]
    )
    dec = _decode(cc, data, desc)
    for m in ("synthesis", "upsampling"):
        for n, v in getattr(cc, m).get_param().items():
            assert torch.equal(dec[m].get_param()[n], v)


@needs_state
def test_group_select_combines_the_best_point_of_each_group(fe):
    """With the latents fixed, the entropy model (ARM, IFCE) only moves the latent rate and the
    synthesis (synthesis, upsampling) only the distortion: the pair of each group's best point
    scores exactly the sum of the two, at least as low as the best joint point."""
    from coolchic.io.io import load_frame_data_from_file
    from coolchic.utils.codingstructure import CodingStructure

    from overfitted.data import list_images

    cc = fe.coolchic_enc["residue"]
    path = next(p for p in list_images("kodak") if p.stem == "kodim01")
    cs = CodingStructure(n_frames=1, intra_pos=[0], p_pos=[], seq_name="kodim01", frame_offset=0)
    frame = cs.get_frame_from_coding_order(0)
    frame.set_frame_data(load_frame_data_from_file(str(path), 0))
    frame.set_refs_data([])
    plan = lq.Plan(cc)
    plan.from_module_search()  # the saved steps (loading full precision forgets them)
    cc._load_full_precision_param()
    plan.fp = {m: getattr(cc, m).get_param() for m in cc.modules_to_send}
    lq.shift_steps(plan, 1)
    info = lq.finetune(fe, frame, 0.02, plan, itr=4, lr=1e-3, eval_every=1, select="group")
    assert info["best"] <= info["joint_best"] + 1e-12
    rounded = {}
    for g in plan.groups:
        q = plan.step[g.key]
        for n in g.names:
            x = plan.fp[g.module][n]
            rounded[f"coolchic_enc.residue.{g.module}.{n}"] = torch.round(x / q) * q
    fe.set_to_eval()
    with torch.no_grad():
        d, r = lq._rd_without_nn(fe, frame, 0.02, rounded, parts=True)
    assert d + r == pytest.approx(info["best"], rel=1e-6)
