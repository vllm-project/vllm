# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Row split of the SM100 CuTe DSL MoE calls (PRQ and NVFP4 A16 decode rows),
the DP + EP decode marks, and the SM100 method selection. The kernels are
stand-ins: A4 rows give 2 * x, A16 rows 3 * x, a row whose IDs are all -1
gives +0 (as the FlashInfer MoE sort skips such IDs)."""

from types import SimpleNamespace

import pytest
import torch

import vllm.model_executor.layers.fused_moe.prq_cutedsl as cd
import vllm.model_executor.layers.quantization.modelopt_prq as prq
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts

ROWS, TOPK, HIDDEN = 8, 2, 4
ALL_PRQ = (frozenset(cd.PRQ_QUANT_MODES), (128, 32, 16))
FLASHINFER_PRQ_SUPPORT = cd.flashinfer_prq_support


@pytest.fixture(autouse=True)
def flashinfer_prq(monkeypatch):
    """The PRQ formats and group sizes of the FlashInfer stand-in (all of
    them unless a test sets fewer)."""
    support = {"value": ALL_PRQ}
    monkeypatch.setattr(cd, "flashinfer_prq_support", lambda: support["value"])
    return support


def _inputs(rows=ROWS):
    x = torch.arange(rows * HIDDEN, dtype=torch.float32).reshape(rows, HIDDEN) + 1
    weights = torch.ones(rows, TOPK)
    ids = torch.arange(rows * TOPK, dtype=torch.int32).reshape(rows, TOPK) % 5
    return x, weights, ids


class Kernels:
    """A4 and A16 stand-ins that record their calls."""

    def __init__(self):
        self.calls = []

    def _run(self, scale, x, ids):
        work = (ids >= 0).any(1, keepdim=True)
        return torch.where(work, scale * x, torch.zeros_like(x))

    def a4(self, x, weights, ids):
        self.calls.append(("a4", x.shape[0], ids.clone()))
        return self._run(2, x, ids)

    def a16(self, x, weights, ids):
        self.calls.append(("a16", x.shape[0], ids.clone()))
        return self._run(3, x, ids)


def _split(bound=4, dp=1):
    split = cd.RowSplit.__new__(cd.RowSplit)
    split.bound, split.capacity, split.query = bound, bound, 1
    split.single_request, split.gathered_bound = False, bound * dp
    return split


def test_split_ids_masks_decode_rows_in_a4_and_prefill_rows_in_a16():
    ids = torch.arange(6 * TOPK, dtype=torch.int32).reshape(6, TOPK)
    a4, a16 = cd.split_ids(ids, torch.tensor([3], dtype=torch.int32), 4)
    assert (a4[:3] == -1).all() and torch.equal(a4[3:], ids[3:])
    assert a16.shape == (4, TOPK)
    assert torch.equal(a16[:3], ids[:3]) and (a16[3] == -1).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (Triton)")
def test_split_ids_triton_kernel_matches_torch():
    ids = torch.randint(0, 64, (37, 6), dtype=torch.int32, device="cuda")
    strided = ids.t().contiguous().t()  # a strided router view
    count = torch.tensor([11], dtype=torch.int32, device="cuda")
    a4, a16 = cd.split_ids(strided, count, 16)
    decode = torch.arange(37, device="cuda") < 11
    assert torch.equal(a4, cd._masked(ids, decode))
    assert torch.equal(a16, cd._masked(ids[:16], ~decode[:16]))


def _count(monkeypatch, value):
    """The step's GPU decode count (None: no Model Runner V2 count), outside
    any graph capture."""
    count = None if value is None else torch.tensor([value], dtype=torch.int32)
    monkeypatch.setattr(cd, "device_decode_count", lambda: count)
    monkeypatch.setattr(cd, "full_graph", lambda: False)
    monkeypatch.setattr(cd, "capturing", lambda: False)
    monkeypatch.setattr(cd, "_count_only", lambda: False)
    return count


@pytest.mark.parametrize("rows", [ROWS, 4, 1])
@pytest.mark.parametrize("decode", ["0", "1", "half", "all"])
def test_count_split_static_shapes_for_every_count(monkeypatch, rows, decode):
    """With a GPU count every call runs A4 on all rows and A16 on the first
    min(rows, bound) rows, whatever the count: the shapes a graph captures do
    not depend on the step. Decode rows (below the count) take A16, the others
    A4; with count 0 every row is A4."""
    # A step holds at most `bound` decode rows (4 here).
    value = {"0": 0, "1": 1, "half": rows // 2, "all": min(rows, 4)}[decode]
    _count(monkeypatch, value)
    x, weights, ids = _inputs(rows)
    kernels = Kernels()
    out = _split(bound=4).run(x, weights, ids, kernels.a4, kernels.a16)
    torch.testing.assert_close(out, torch.cat([3 * x[:value], 2 * x[value:]]))
    assert [(name, n) for name, n, _ in kernels.calls] == [
        ("a4", rows),
        ("a16", min(rows, 4)),
    ]


@pytest.mark.parametrize("capturing", [False, True])
def test_count_for_other_consumers_only(monkeypatch, capturing):
    """In a step whose count is for other consumers only (decode-only and
    warm-up steps), an eager call takes the host rule (one A16 call for a
    decode-only step); a capture keeps the count split (static shapes)."""
    _count(monkeypatch, 4)
    monkeypatch.setattr(cd, "_count_only", lambda: True)
    monkeypatch.setattr(cd, "capturing", lambda: capturing)
    monkeypatch.setattr(cd, "decode_rows", lambda rows, *args: rows)
    x, weights, ids = _inputs(4)
    kernels = Kernels()
    out = _split(bound=4).run(x, weights, ids, kernels.a4, kernels.a16)
    torch.testing.assert_close(out, 3 * x)
    names = [name for name, *_ in kernels.calls]
    assert names == (["a4", "a16"] if capturing else ["a16"])


def test_spec_decode_count_holds_verify_rows(monkeypatch):
    """Speculative decoding: the count holds 1 + K verification rows per decode
    request (Model Runner V2), and the bound every request at its widest query."""
    split = _split(bound=4)
    split.query = 2  # 1 + K, K = 1; bound = 2 requests x 2 rows
    _count(monkeypatch, 4)  # two decode requests, then a prompt chunk
    x, weights, ids = _inputs()
    kernels = Kernels()
    out = split.run(x, weights, ids, kernels.a4, kernels.a16)
    torch.testing.assert_close(out, torch.cat([3 * x[:4], 2 * x[4:]]))


def test_full_graph_runs_one_a16_call(monkeypatch):
    _count(monkeypatch, 2)
    monkeypatch.setattr(cd, "full_graph", lambda: True)
    x, weights, ids = _inputs(4)
    kernels = Kernels()
    out = _split(bound=4).run(x, weights, ids, kernels.a4, kernels.a16)
    torch.testing.assert_close(out, 3 * x)
    assert [name for name, *_ in kernels.calls] == ["a16"]


def test_capture_without_a_count_is_refused(monkeypatch):
    _count(monkeypatch, None)
    monkeypatch.setattr(cd, "capturing", lambda: True)
    x, weights, ids = _inputs()
    kernels = Kernels()
    with pytest.raises(RuntimeError, match="without the GPU decode count"):
        _split().run(x, weights, ids, kernels.a4, kernels.a16)
    assert not kernels.calls


@pytest.mark.parametrize(
    "capturing,mode,full",
    [(True, "PIECEWISE", False), (True, "NONE", True), (False, "FULL", True)]
    + [(False, "PIECEWISE", False), (False, "NONE", False)],
)
def test_full_graph_from_the_capture_mode(monkeypatch, capturing, mode, full):
    """Model Runner V2 captures FULL graphs with runtime mode NONE and
    piecewise graphs with PIECEWISE."""
    import vllm.forward_context as fc
    from vllm.config import CUDAGraphMode

    context = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode[mode])
    monkeypatch.setattr(fc, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(fc, "get_forward_context", lambda: context)
    monkeypatch.setattr(cd, "capturing", lambda: capturing)
    assert cd.full_graph() is full


@pytest.mark.parametrize("decode,expected", [(0, ["a4"]), (ROWS, ["a16"])])
def test_host_rule_pure_steps_run_one_kernel(monkeypatch, decode, expected):
    _count(monkeypatch, None)
    x, weights, ids = _inputs()
    monkeypatch.setattr(cd, "decode_rows", lambda rows, *args: decode)
    kernels = Kernels()
    _split().run(x, weights, ids, kernels.a4, kernels.a16)
    assert [name for name, *_ in kernels.calls] == expected


def test_host_rule_mixed_step_runs_leading_rows_a16(monkeypatch):
    _count(monkeypatch, None)
    x, weights, ids = _inputs()
    monkeypatch.setattr(cd, "decode_rows", lambda rows, *args: 3)
    kernels = Kernels()
    a4 = kernels.a4

    def aligned_a4(x, weights, ids):
        # The FlashInfer A4 kernel reads 16-byte aligned routing tensors.
        assert weights.data_ptr() % 16 == 0 and ids.data_ptr() % 16 == 0
        return a4(x, weights, ids)

    out = _split().run(x, weights, ids, aligned_a4, kernels.a16)
    torch.testing.assert_close(out, torch.cat([3 * x[:3], 2 * x[3:]]))


def test_dp_flags_survive_the_gather_and_restore_the_ids():
    # Two DP ranks: rank 0 has 2 decode rows (GPU count), rank 1 has 1 (host).
    _, _, ids0 = _inputs(4)
    ids1 = ids0.clone()
    ids1[3] = -1  # a padded row
    marked0 = cd.mark_decode_rows(ids0, 4, torch.tensor([2], dtype=torch.int32), 4)
    marked1 = cd.mark_decode_rows(ids1, 1, None, 4)
    ids, mask = cd.unmark_decode_rows(torch.cat([marked0, marked1]))
    assert torch.equal(ids, torch.cat([ids0, ids1]))
    assert mask.tolist() == [True, True, False, False, True, False, False, False]


def test_gathered_split_sorts_decode_rows_into_the_a16_call():
    x, weights, ids = _inputs()
    mask = torch.tensor([False, True, False, True, False, False, True, False])
    kernels = Kernels()
    out = _split(bound=2, dp=2).run(
        x, weights, ids, kernels.a4, kernels.a16, gathered_mask=mask
    )
    expected = torch.where(mask.unsqueeze(1), 3 * x, 2 * x)
    torch.testing.assert_close(out, expected)
    a16 = next(c for c in kernels.calls if c[0] == "a16")
    assert a16[1] == 4  # bound x DP rows


def test_gathered_call_within_the_dp_bound_keeps_static_shapes(monkeypatch):
    """A gathered call within bound x DP rows also runs A4 + masked A16 (the
    same shapes at capture and replay); rows outside the mask run A4."""
    monkeypatch.setattr(cd, "full_graph", lambda: False)
    x, weights, ids = _inputs(4)
    kernels = Kernels()
    mask = torch.tensor([True, False, False, False])
    out = _split(bound=2, dp=2).run(x, weights, ids, kernels.a4, kernels.a16, mask)
    torch.testing.assert_close(out, torch.cat([3 * x[:1], 2 * x[1:]]))
    assert [name for name, *_ in kernels.calls] == ["a4", "a16"]


class _Group:
    """An EP group of one DP rank: dispatch and combine pass through."""

    def dispatch(self, x, weights, ids):
        self.dispatched, self.weights = ids, weights
        return x, weights, ids

    def combine(self, out):
        return out


def test_full_decode_graph_runs_a16_only_without_marks(monkeypatch):
    import vllm.distributed as distributed

    group = _Group()
    monkeypatch.setattr(distributed, "get_ep_group", lambda: group)
    monkeypatch.setattr(cd, "full_graph", lambda: True)
    kernels = Kernels()
    x, weights, ids = _inputs()
    out = cd.dp_gathered_moe(SimpleNamespace(run_a16=kernels.a16), x, weights, ids)
    torch.testing.assert_close(out, 3 * x)
    assert [name for name, *_ in kernels.calls] == ["a16"]
    assert torch.equal(group.dispatched, ids)  # no FLAG marks


def test_dp_call_marks_decode_rows_before_the_gather(monkeypatch):
    import vllm.distributed as distributed

    group = _Group()
    monkeypatch.setattr(distributed, "get_ep_group", lambda: group)
    monkeypatch.setattr(cd, "full_graph", lambda: False)
    split = _split(bound=2, dp=1)
    count = torch.tensor([2], dtype=torch.int32)
    monkeypatch.setattr(split, "local", lambda rows: (2, count))
    kernels = Kernels()
    seen = {}

    def runtime(x, weights, ids, mask):
        seen["mask"], seen["ids"] = mask, ids
        return x

    runtime.split = split
    x, weights, ids = _inputs()
    # A strided router view: the gather must receive contiguous storage.
    weights, ids = weights.t().contiguous().t(), ids.t().contiguous().t()
    cd.dp_gathered_moe(runtime, x, weights, ids)
    assert group.dispatched.is_contiguous() and group.weights.is_contiguous()
    assert (group.dispatched[:2] >= cd.FLAG // 2).all()
    assert seen["mask"].tolist() == [True, True] + [False] * (ROWS - 2)
    assert torch.equal(seen["ids"], ids)
    assert not kernels.calls


# ------------------------------------------------------------ selection
def _moe_config(use_ep=False, ep_rank=0, backend="auto"):
    return SimpleNamespace(
        moe_backend=backend,
        in_dtype=torch.bfloat16,
        activation=MoEActivation.RELU2_NO_MUL,
        has_bias=False,
        experts_per_token=2,
        tp_rank=0,
        num_experts=8,
        moe_parallel_config=SimpleNamespace(
            use_ep=use_ep,
            ep_size=2 if use_ep else 1,
            ep_rank=ep_rank,
            enable_eplb=False,
            tp_size=1,
            dp_size=1,
            is_sequence_parallel=False,
        ),
    )


G128 = prq.PrqRecipe(prq.PRQ2, 128, 128)
EXPERTS = "model.layers.0.mixer.experts"


@pytest.mark.parametrize("sm100", [True, False])
def test_prq_moe_method_selects_cutedsl_on_sm100_only(monkeypatch, sm100):
    monkeypatch.setattr(cd, "cutedsl_moe_supported", lambda prq=False: sm100)
    monkeypatch.setattr(
        prq, "get_b12x_fused_moe", lambda: SimpleNamespace(is_supported=lambda: True)
    )
    monkeypatch.setattr(prq, "_require_prq_b12x", lambda codec: None)
    method = prq.ModelOptPrqMoEMethod(_moe_config(), G128, EXPERTS)
    assert method.cutedsl is sm100
    assert method.supports_internal_mk is sm100
    if sm100:
        # EP is allowed on SM100; B12X keeps TP only.
        assert prq.ModelOptPrqMoEMethod(_moe_config(use_ep=True), G128, EXPERTS)
    else:
        with pytest.raises(ValueError, match="not EP"):
            prq.ModelOptPrqMoEMethod(_moe_config(use_ep=True), G128, EXPERTS)


@pytest.mark.parametrize(
    "recipe,match",
    [
        (prq.PrqRecipe(prq.PRQ3, 128, 128), "prq3_w3a4 and prq3_w3a16"),
        (prq.PrqRecipe(prq.PRQ2, 32, 32), "group_size 32 on SM100 needs"),
        (prq.PrqRecipe(prq.PRQ1, 16, 16, "dual32"), "group_size 16 on SM100 needs"),
        (prq.PrqRecipe(prq.PRQ1, 128, 128, "knuth64"), "codebook"),
    ],
)
def test_sm100_rejects_recipes_without_cutedsl_kernels(
    monkeypatch, flashinfer_prq, recipe, match
):
    """A FlashInfer with PRQ1/PRQ2 at G128 only: other recipes fail at load
    with the missing FlashInfer mode in the message."""
    monkeypatch.setattr(cd, "cutedsl_moe_supported", lambda prq=False: True)
    flashinfer_prq["value"] = (frozenset({"PRQ1", "PRQ2"}), (128,))
    with pytest.raises(ValueError, match=match):
        prq.ModelOptPrqMoEMethod(_moe_config(), recipe, EXPERTS)


def test_flashinfer_prq_support_reads_the_installed_api(monkeypatch):
    """Formats need the A4 quant mode (PRQ_A4_MODES; PRQ1/PRQ2 without it) and
    the W4A16 runner flag; groups other than 128 need prq_scale_group."""
    import sys
    import types

    def install(flags, groups=None, a4_modes=None, scale_group=False):
        tuner = types.ModuleType("tuner")
        params = ", ".join(f"{f}=False" for f in flags)
        exec(f"class Runner:\n    def __init__(self, {params}): pass", vars(tuner))
        tuner.CuteDslFusedMoEW4A16Runner = tuner.Runner
        utils = types.ModuleType("moe_utils")
        if groups is not None:
            utils.PRQ_GROUP_SIZES = groups
        if a4_modes is not None:
            utils.PRQ_A4_MODES = a4_modes
        if scale_group:
            utils.prq_scale_group = lambda *a: 128
        package = types.ModuleType("cute_dsl")
        package.moe_utils, package.tuner = utils, tuner
        for name, module in (
            ("flashinfer", types.ModuleType("flashinfer")),
            ("flashinfer.fused_moe", types.ModuleType("fused_moe")),
            ("flashinfer.fused_moe.cute_dsl", package),
            ("flashinfer.fused_moe.cute_dsl.moe_utils", utils),
            ("flashinfer.fused_moe.cute_dsl.tuner", tuner),
        ):
            monkeypatch.setitem(sys.modules, name, module)

    real = FLASHINFER_PRQ_SUPPORT
    all_flags = ("prq2_weights", "prq1_weights", "prq3_weights")
    install(("prq2_weights", "prq1_weights"))
    assert real() == (frozenset({"PRQ1", "PRQ2"}), (128,))
    # Listed group sizes without the shape-derived scale group: G128 only.
    install(all_flags, (128, 32, 16))
    assert real() == (frozenset({"PRQ1", "PRQ2"}), (128,))
    # A runner flag without the A4 mode does not count.
    install(all_flags, (128, 32, 16), ("prq2_w2a4", "prq1_w1a4"), True)
    assert real() == (frozenset({"PRQ1", "PRQ2"}), (128, 32, 16))
    modes = ("prq2_w2a4", "prq1_w1a4", "prq3_w3a4")
    install(all_flags, (128, 32, 16), modes, True)
    assert real() == (frozenset({"PRQ1", "PRQ2", "PRQ3"}), (128, 32, 16))


def test_sm100_moe_backend_must_be_cutedsl(monkeypatch):
    monkeypatch.setattr(cd, "cutedsl_moe_supported", lambda prq=False: True)
    with pytest.raises(ValueError, match="flashinfer_cutedsl"):
        prq.ModelOptPrqMoEMethod(_moe_config(backend="b12x"), G128, EXPERTS)


def test_ep_weight_loader_keeps_only_local_experts(monkeypatch):
    monkeypatch.setattr(cd, "cutedsl_moe_supported", lambda prq=False: True)
    method = prq.ModelOptPrqMoEMethod(
        _moe_config(use_ep=True, ep_rank=1), G128, EXPERTS
    )
    method.moe = _moe_config(use_ep=True, ep_rank=1)
    method.expert_offset = 4
    param = torch.nn.Parameter(
        torch.zeros(4, 256, 32, dtype=torch.uint8), requires_grad=False
    )
    param.prq_loaded = set()  # as create_weights leaves it
    weight = torch.full((256, 32), 7, dtype=torch.uint8)
    assert not method.weight_loader(param, weight, "w", "w1", 2, return_success=True)
    with pytest.raises(ValueError, match="invalid PRQ expert index"):
        method.weight_loader(param, weight, "w", "w1", 99, return_success=True)
    assert method.weight_loader(param, weight, "w", "w1", 5, return_success=True)
    assert (param.data[1] == 7).all() and (param.data[0] == 0).all()


@pytest.fixture
def sm100_stub(monkeypatch):
    """SM100 load-time tests: no FlashInfer kernels or engine config."""
    monkeypatch.setattr(cd, "cutedsl_moe_supported", lambda prq=False: True)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(expert_placement_strategy="linear")
    )
    monkeypatch.setattr(prq, "get_current_vllm_config", lambda: config)
    for name, value in (
        ("_check_parallel", None),
        ("_check_cutedsl_engine", None),
        ("_graph_sizes", ()),
        ("_decode_capacity", 8),
        ("_decode_query", 1),
        ("_decode_bound", 8),
        ("_enable_device_split", None),
    ):
        monkeypatch.setattr(prq, name, lambda *a, _v=value, **k: _v)
    return config


def _sm100_layer(method, experts=2, hidden=256, inter=256):
    """A routed-experts layer with the PRQ parameters of `method`, loaded
    through RoutedExperts.load_weights (checkpoint names `E.up_proj.*`)."""
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    layer = torch.nn.Module()
    layer.apply_router_weight_on_input = False
    layer.layer_name = EXPERTS
    layer.is_fused_checkpoint_transposed = False
    layer.shared_expert_online_loader = None
    layer._orient_fused_weight = RoutedExperts._orient_fused_weight
    layer.get_expert_mapping = lambda **kwargs: (
        RoutedExperts.build_expert_params_mapping(
            "up_proj",
            "down_proj",
            None,
            num_experts=method.moe.num_experts,
            routed_experts_prefix="",
            **kwargs,
        )
    )
    method.create_weights(layer, experts, hidden, inter, torch.bfloat16)

    def load(name, tensor):
        return list(RoutedExperts.load_weights(layer, [(name, tensor)]))

    return layer, load


@pytest.mark.parametrize(
    "codec,group,bytes_per_32",
    [
        (prq.PRQ1, 128, 4),
        (prq.PRQ2, 128, 8),
        (prq.PRQ3, 128, 12),
        (prq.PRQ2, 32, 8),
        (prq.PRQ1, 16, 4),
        (prq.PRQ3, 16, 12),
    ],
    ids=["PRQ1-G128", "PRQ2-G128", "PRQ3-G128", "PRQ2-G32", "PRQ1-G16", "PRQ3-G16"],
)
def test_sm100_moe_loads_modelopt_uint8_seed_bytes(
    sm100_stub, codec, group, bytes_per_32
):
    """ModelOpt seeds: uint8 [N, K/8] (PRQ1), [N, K/4] (PRQ2), [N, 3K/8]
    (PRQ3), scales [N, K/G]; the loader keeps the bytes as they are, and
    refuses uint16/int32 seed words."""
    recipe = prq.PrqRecipe(codec, group, group, "dual32" if codec is prq.PRQ1 else None)
    method = prq.ModelOptPrqMoEMethod(_moe_config(), recipe, EXPERTS)
    method.moe = _moe_config()
    hidden, inter = 256, 384
    layer, load = _sm100_layer(method, hidden=hidden, inter=inter)
    assert layer.w13_weight.dtype == layer.w2_weight.dtype == torch.uint8
    assert layer.w13_weight.shape == (2, inter, hidden * bytes_per_32 // 32)
    assert layer.w2_weight.shape == (2, hidden, inter * bytes_per_32 // 32)
    assert layer.w13_weight_scale.shape == (2, inter, hidden // group)
    assert layer.w2_weight_scale.shape == (2, hidden, inter // group)
    seeds = torch.randint(0, 256, (inter, hidden * bytes_per_32 // 32))
    seeds = seeds.to(torch.uint8)
    assert load("1.up_proj.weight", seeds) == ["w13_weight"]
    assert torch.equal(layer.w13_weight.data[1], seeds)
    scales = torch.rand(hidden, inter // group).to(torch.float8_e4m3fn)
    assert load("0.down_proj.weight_scale", scales) == ["w2_weight_scale"]
    assert torch.equal(
        layer.w2_weight_scale.data[0].view(torch.uint8), scales.view(torch.uint8)
    )
    words = seeds.view(codec.seed_dtype)
    with pytest.raises(ValueError, match="prq_repack"):
        load("1.up_proj.weight", words)
    # A scale tensor of another group size does not fit.
    with pytest.raises(ValueError, match="invalid PRQ tensor"):
        load("0.down_proj.weight_scale", scales[:, :1])


def test_kernel_tensors_pass_seed_bytes_without_a_copy():
    seeds = torch.randint(0, 256, (2, 128, 64), dtype=torch.uint8)
    scales = torch.ones(2, 128, 2).to(torch.float8_e4m3fn)
    words, sf = cd.kernel_tensors(seeds, scales)
    assert words is seeds
    assert sf.dtype == torch.uint8 and sf.data_ptr() == scales.data_ptr()
    with pytest.raises(ValueError, match="uint8 bytes"):
        cd.kernel_tensors(seeds.view(torch.uint16), scales)


@pytest.mark.parametrize("use_ep", [False, True])
def test_sm100_weight_scale_2_per_expert_projection(sm100_stub, use_ep):
    """weight_scale_2 loads per expert and projection (w13, w2); under EP
    the global expert IDs map to this rank's experts."""
    config = _moe_config(use_ep=use_ep, ep_rank=1 if use_ep else 0)
    method = prq.ModelOptPrqMoEMethod(config, G128, EXPERTS)
    method.moe = config
    layer, load = _sm100_layer(method, experts=4 if use_ep else 8)
    local = range(4, 8) if use_ep else range(8)
    for e in range(8):
        for proj, value in (("up", 0.5 + e), ("down", 0.25 * (e + 1))):
            load(f"{e}.{proj}_proj.weight_scale_2", torch.tensor(value))
    s13, s2 = method._weight_scales_2(layer)
    assert s13.tolist() == [0.5 + e for e in local]
    assert s2.tolist() == [0.25 * (e + 1) for e in local]
    assert not hasattr(layer, "w13_weight_scale_2")


def test_sm100_weight_scale_2_absent_or_one_keeps_unit_alphas(sm100_stub):
    method = prq.ModelOptPrqMoEMethod(_moe_config(), G128, EXPERTS)
    method.moe = _moe_config()
    layer, _ = _sm100_layer(method)
    assert method._weight_scales_2(layer) is None
    layer, load = _sm100_layer(method)
    for e in range(2):
        for proj in ("up", "down"):
            load(f"{e}.{proj}_proj.weight_scale_2", torch.tensor(1.0))
    assert method._weight_scales_2(layer) is None
    # FC1 without FC2 values (or the reverse) is refused.
    layer, load = _sm100_layer(method)
    for e in range(2):
        load(f"{e}.up_proj.weight_scale_2", torch.tensor(2.0))
    with pytest.raises(ValueError, match="FC1 or FC2 only"):
        method._weight_scales_2(layer)


def test_weight_scale_2_of_one_gemm_must_match():
    """The projections of one FC1 GEMM (gate and up) share one value."""
    param = torch.full((2,), float("nan"))
    param.w2s_loaded = set()
    name = f"{EXPERTS}.w13_weight_scale_2"
    prq._store_prefill_global(param, torch.tensor(2.0), "w1", 0, name)
    prq._store_prefill_global(param, torch.tensor(2.0), "w3", 0, name)
    with pytest.raises(ValueError, match="different weight_scale_2 values"):
        prq._store_prefill_global(param, torch.tensor(4.0), "w3", 0, name)
    with pytest.raises(ValueError, match="finite and positive"):
        prq._store_prefill_global(param, torch.tensor(0.0), "w1", 1, name)


def test_sm100_flashinfer_without_seed_bytes_is_named(monkeypatch):
    """SM100 with a CuTe DSL MoE that predates the PRQ seed bytes names the
    missing FlashInfer API instead of falling back to B12X."""
    monkeypatch.setattr(cd, "cutedsl_moe_supported", lambda prq=False: not prq)
    with pytest.raises(ValueError, match="prq_seed_words"):
        prq.ModelOptPrqMoEMethod(_moe_config(), G128, EXPERTS)
    with pytest.raises(ValueError, match="prq_seed_words"):
        prq.prq_linear_method(G128, "model.layers.0.mixer.shared_experts.up_proj")


def test_uniform_top_level_prq_config(monkeypatch):
    """A uniform ModelOpt export (top-level quant_algo PRQn + group_size,
    exclude_modules, no quantized_layers) gives every layer not excluded the
    one recipe."""
    from unittest.mock import MagicMock

    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.linear import (
        LinearBase,
        UnquantizedLinearMethod,
    )
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptMixedPrecisionConfig,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )

    monkeypatch.setattr(cd, "cutedsl_moe_supported", lambda prq=False: True)
    shared = "model.layers.0.mixer.shared_experts.up_proj"
    for algo in ("PRQ2", "prq2"):
        cfg = {
            "quant_method": "modelopt",
            "quant_algo": algo,
            "group_size": 128,
            "ignore": [shared, "lm_head"],
        }
        assert (
            ModelOptMixedPrecisionConfig.override_quantization_method(cfg, None)
            == "modelopt_mixed"
        )
        config = ModelOptMixedPrecisionConfig.from_config(cfg)
        assert config.uniform_recipe == {"quant_algo": "PRQ2", "group_size": 128}
        experts = MagicMock(spec=RoutedExperts)
        experts.moe_config = _moe_config()
        method = config.get_quant_method(experts, EXPERTS)
        assert isinstance(method, prq.ModelOptPrqMoEMethod)
        assert method.recipe == G128
        linear = config.get_quant_method(MagicMock(spec=LinearBase), shared)
        assert isinstance(linear, UnquantizedLinearMethod)
        # The uniform recipe covers linear layers and routed experts only.
        embed = MagicMock(spec=VocabParallelEmbedding)
        assert config.get_quant_method(embed, "model.embed_tokens") is None
        head = config.get_quant_method(MagicMock(spec=ParallelLMHead), "head")
        assert isinstance(head, UnquantizedLinearMethod)
    legacy = {"quantization": {"quant_algo": "PRQ1", "group_size": 32}}
    config = ModelOptMixedPrecisionConfig.from_config(legacy)
    assert config.uniform_recipe == {"quant_algo": "PRQ1", "group_size": 32}
    with pytest.raises(ValueError, match="unsupported PRQ2 recipe"):
        ModelOptMixedPrecisionConfig.from_config({"quant_algo": "PRQ2"})


@pytest.mark.parametrize("form", ["config.json", "config.json (nested)", "sidecar"])
def test_uniform_prq_loads_without_a_sidecar(monkeypatch, tmp_path, form):
    """A complete uniform PRQ recipe in config.json (flat or nested under
    `quantization`) loads without hf_quant_config.json; without one in
    config.json, the sidecar is read."""
    import json

    import vllm.model_executor.model_loader.weight_utils as weight_utils
    from vllm.config import LoadConfig
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptMixedPrecisionConfig,
    )

    monkeypatch.setattr(
        weight_utils,
        "get_quantization_config",
        lambda name: ModelOptMixedPrecisionConfig,
    )
    fields = {"quant_algo": "PRQ2", "group_size": 128, "exclude_modules": ["lm_head"]}
    embedded = {
        "config.json": {"quant_method": "modelopt", **fields},
        "config.json (nested)": {
            "quant_method": "modelopt",
            "producer": {"name": "modelopt"},
            "quantization": fields,
        },
        "sidecar": None,
    }[form]
    if embedded is None:
        sidecar = {"producer": {"name": "modelopt"}, "quantization": fields}
        (tmp_path / "hf_quant_config.json").write_text(json.dumps(sidecar))
    model_config = SimpleNamespace(
        quantization="modelopt_mixed",
        quantization_config=None,
        hf_config=SimpleNamespace(quantization_config=embedded),
        hf_overrides={},
        model=str(tmp_path),
        revision=None,
        model_weights=None,
    )
    config = weight_utils.get_quant_config(model_config, LoadConfig())
    assert isinstance(config, ModelOptMixedPrecisionConfig)
    assert config.uniform_recipe == {"quant_algo": "PRQ2", "group_size": 128}


def test_dp_ep_parallel_check_on_sm100(monkeypatch):
    def config(dp, backend):
        return SimpleNamespace(
            parallel_config=SimpleNamespace(
                data_parallel_size=dp,
                enable_expert_parallel=True,
                all2all_backend=backend,
            )
        )

    monkeypatch.setattr(cd, "cutedsl_moe_supported", lambda prq=False: True)
    prq._check_parallel(config(2, "allgather_reducescatter"))
    with pytest.raises(ValueError, match="allgather_reducescatter"):
        prq._check_parallel(config(2, "deepep_low_latency"))
    monkeypatch.setattr(cd, "cutedsl_moe_supported", lambda prq=False: False)
    with pytest.raises(ValueError, match="data_parallel_size=1"):
        prq._check_parallel(config(2, "allgather_reducescatter"))


@pytest.mark.parametrize(
    "prefix,ok",
    [
        ("model.layers.0.mixer.shared_experts.up_proj", True),
        ("model.layers.0.mixer.shared_experts.down_proj", True),
        ("model.layers.0.mixer.in_proj", False),
    ],
)
def test_sm100_dense_prq_is_shared_experts_only(monkeypatch, prefix, ok):
    monkeypatch.setattr(cd, "cutedsl_moe_supported", lambda prq=False: True)
    monkeypatch.setattr(prq, "get_b12x_blockscaled", lambda: None)
    if ok:
        method = prq.prq_linear_method(G128, prefix)
        assert isinstance(method, prq.PrqCuteDslSharedMethod)
    else:
        with pytest.raises(ValueError, match="shared"):
            prq.prq_linear_method(G128, prefix)


def _mlp(act="ReLUSquaredActivation", extra=None, prq_down=True, bias=False):
    mlp = torch.nn.Module()
    mlp.up_proj, mlp.down_proj = torch.nn.Module(), torch.nn.Module()
    if bias:
        mlp.down_proj.bias = torch.nn.Parameter(torch.zeros(1))
    mlp.act_fn = type(act, (torch.nn.Module,), {})()
    shared = prq.PrqCuteDslSharedMethod
    mlp.up_proj.quant_method = shared.__new__(shared)
    if prq_down:
        mlp.down_proj.quant_method = shared.__new__(shared)
    if extra:
        setattr(mlp, extra, torch.nn.Module())
    return mlp


def test_shared_experts_call_the_one_expert_runtime():
    mlp = _mlp()
    method = prq.PrqCuteDslSharedMethod.__new__(prq.PrqCuteDslSharedMethod)
    method.shared_runtime = lambda x: x + 1
    mlp.up_proj.quant_method = method
    shared = SharedExperts.__new__(SharedExperts)
    torch.nn.Module.__init__(shared)
    shared._layer, shared._fused_method = mlp, method
    torch.testing.assert_close(shared._run_layer(torch.zeros(2)), torch.ones(2))


@pytest.mark.parametrize(
    "mlp",
    [
        _mlp(act="SiluAndMul"),
        _mlp(extra="gate_proj"),
        _mlp(prq_down=False),
        _mlp(bias=True),
    ],
    ids=["silu", "gate", "one-prq-projection", "bias"],
)
def test_one_expert_call_requires_a_relu2_up_down_mlp(mlp):
    with pytest.raises(ValueError, match="ReLU2"):
        prq.PrqCuteDslSharedMethod.check_shared_mlp(mlp)
    prq.PrqCuteDslSharedMethod.check_shared_mlp(_mlp())


@pytest.mark.skipif(
    not cd.cutedsl_moe_supported(prq=True), reason="needs SM100 and FlashInfer PRQ"
)
def test_cutedsl_mixed_call_matches_separate_calls(monkeypatch):
    """Real kernels: the masked A4 + A16 call of a mixed step equals A16 on
    the decode rows and A4 on the prefill rows, run apart."""
    torch.manual_seed(0)
    experts, hidden, inter, top_k, rows, decode = 8, 256, 256, 2, 24, 5
    # PRQ2 seed bytes: K / 4 per row.
    w13 = torch.randint(0, 256, (experts, inter, hidden // 4), device="cuda")
    w2 = torch.randint(0, 256, (experts, hidden, inter // 4), device="cuda")
    scale = lambda n, k: (torch.rand(experts, n, k // 128, device="cuda") * 0.02).to(
        torch.float8_e4m3fn
    )
    split = _split(bound=8)
    runtime = cd.PrqCuteDslMoE(
        w13.to(torch.uint8),
        scale(inter, hidden),
        w2.to(torch.uint8),
        scale(hidden, inter),
        recipe=G128,
        split=split,
        top_k=top_k,
    )
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    # Distinct experts per row, as a router picks them.
    ids = torch.randn(rows, experts, device="cuda").topk(top_k).indices.int()
    weights = torch.softmax(torch.randn(rows, top_k, device="cuda"), -1)
    count = torch.tensor([decode], dtype=torch.int32, device="cuda")
    monkeypatch.setattr(cd, "device_decode_count", lambda: count)
    mixed = runtime(x, weights, ids)
    a16 = runtime.run_a16(x[:decode], weights[:decode], ids[:decode])
    # Copies: the A4 kernel needs 16-byte aligned routing tensors.
    a4 = runtime.run_a4(x[decode:], weights[decode:].clone(), ids[decode:].clone())
    torch.testing.assert_close(mixed, torch.cat([a16, a4]), atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(
    not cd.cutedsl_moe_supported(prq=True), reason="needs SM100 and FlashInfer PRQ"
)
@pytest.mark.parametrize("rows", [1, 4096])
def test_cutedsl_graph_replay_matches_eager(monkeypatch, rows):
    """Real kernels: a graph captured on a pure-prefill step (count 0) replays
    pure-prefill, mixed and decode steps of the same rows. The count lives in a
    persistent buffer written before each replay; graph output equals eager
    output for counts 0, 1, rows / 2 and rows, count 0 equals A4 alone and a
    count of all rows (within the bound) equals A16 alone."""
    torch.manual_seed(0)
    experts, hidden, inter, top_k, bound = 8, 256, 256, 2, 16
    # PRQ2 seed bytes: K / 4 per row.
    w13 = torch.randint(0, 256, (experts, inter, hidden // 4), device="cuda")
    w2 = torch.randint(0, 256, (experts, hidden, inter // 4), device="cuda")
    scale = lambda n, k: (torch.rand(experts, n, k // 128, device="cuda") * 0.02).to(
        torch.float8_e4m3fn
    )
    runtime = cd.PrqCuteDslMoE(
        w13.to(torch.uint8),
        scale(inter, hidden),
        w2.to(torch.uint8),
        scale(hidden, inter),
        recipe=G128,
        split=_split(bound=bound),
        top_k=top_k,
    )
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    # Distinct experts per row, as a router picks them.
    ids = torch.randn(rows, experts, device="cuda").topk(top_k).indices.int()
    weights = torch.softmax(torch.randn(rows, top_k, device="cuda"), -1)
    count = torch.zeros(1, dtype=torch.int32, device="cuda")
    monkeypatch.setattr(cd, "device_decode_count", lambda: count)
    monkeypatch.setattr(cd, "full_graph", lambda: False)
    counts = sorted({0, 1, rows // 2, rows})
    eager = {}
    for value in counts:  # also compiles every kernel before the capture
        count.fill_(value)
        eager[value] = runtime(x, weights, ids).clone()
    count.fill_(0)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = runtime(x, weights, ids)
    for value in counts:
        count.fill_(value)
        graph.replay()
        torch.accelerator.synchronize()
        torch.testing.assert_close(out, eager[value], atol=0, rtol=0)
    a4 = runtime.run_a4(x, weights, ids)
    torch.testing.assert_close(eager[0], a4, atol=1e-2, rtol=1e-2)
    if rows <= bound:
        a16 = runtime.run_a16(x, weights, ids)
        torch.testing.assert_close(eager[rows], a16, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(
    not cd.cutedsl_moe_supported(prq=True), reason="needs SM100 and FlashInfer PRQ"
)
def test_cutedsl_weight_scale_2_sets_the_expert_alphas():
    """Real kernels: weight_scale_2 scales each expert's GEMM output. FC2 x s
    scales the MoE output by s (A16 and A4: the FC2 input is unchanged), and
    FC1 x s scales it by s^2 (ReLU2) up to the BF16/FP4 rounding of the
    intermediate."""
    torch.manual_seed(0)
    experts, hidden, inter, top_k, rows = 8, 256, 256, 2, 16
    w13 = torch.randint(0, 256, (experts, inter, hidden // 4), device="cuda")
    w2 = torch.randint(0, 256, (experts, hidden, inter // 4), device="cuda")
    scale = lambda n, k: (torch.rand(experts, n, k // 128, device="cuda") * 0.02).to(
        torch.float8_e4m3fn
    )
    tensors = (w13.to(torch.uint8), scale(inter, hidden))
    tensors += (w2.to(torch.uint8), scale(hidden, inter))
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    ids = torch.randn(rows, experts, device="cuda").topk(top_k).indices.int()
    weights = torch.softmax(torch.randn(rows, top_k, device="cuda"), -1)
    ones, twos = torch.ones(experts), torch.full((experts,), 2.0)

    def run(scales):
        runtime = cd.PrqCuteDslMoE(
            *tensors, recipe=G128, split=_split(), top_k=top_k, weight_scales_2=scales
        )
        return (
            runtime.run_a16(x, weights, ids).float(),
            runtime.run_a4(x, weights.clone(), ids.clone()).float(),
        )

    base = run(None)
    for out, ref in zip(run((ones, ones)), base):
        torch.testing.assert_close(out, ref, atol=0, rtol=0)
    for out, ref in zip(run((ones, twos)), base):
        torch.testing.assert_close(out, 2 * ref, atol=1e-2, rtol=1e-2)
    a16, _ = run((twos, ones))
    torch.testing.assert_close(a16, 4 * base[0], atol=5e-2, rtol=5e-2)


def test_nvfp4_a16_reason(monkeypatch):
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend

    monkeypatch.setattr(cd, "cutedsl_moe_supported", lambda prq=False: True)
    moe = _moe_config()
    moe.moe_parallel_config.pcp_size = 1
    method = SimpleNamespace(
        nvfp4_backend=NvFp4MoeBackend.FLASHINFER_CUTEDSL,
        use_a16=False,
        per_token_activation=False,
        csf_scales=False,
        moe=moe,
    )
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        compilation_config=SimpleNamespace(
            cudagraph_mode=SimpleNamespace(name="FULL_AND_PIECEWISE")
        ),
        lora_config=None,
    )
    assert cd.nvfp4_a16_reason(method, config) is None
    config.speculative_config = SimpleNamespace(
        num_speculative_tokens=1, max_num_new_slots_for_drafting=0
    )
    assert "speculative" in cd.nvfp4_a16_reason(method, config)
    config.speculative_config = None
    moe.moe_parallel_config.dp_size = 2
    assert "data" in cd.nvfp4_a16_reason(method, config)
    method.nvfp4_backend = NvFp4MoeBackend.FLASHINFER_CUTLASS
    assert "backend" in cd.nvfp4_a16_reason(method, config)
    method.nvfp4_backend = object()  # an opaque backend sentinel (tests)
    assert "backend" in cd.nvfp4_a16_reason(method, config)


def test_nvfp4_a16_alphas_are_stored_and_refreshed_in_place(monkeypatch):
    layer = SimpleNamespace(
        w13_weight_scale_2=torch.tensor([2.0, 4.0]),
        w13_input_scale=torch.tensor([2.0, 2.0]),
        w2_weight_scale_2=torch.tensor([3.0, 6.0]),
        w2_input_scale=torch.tensor(3.0),
        w13_weight="w13",
        w2_weight="w2",
    )
    a16 = cd.NvFp4CuteDslA16.__new__(cd.NvFp4CuteDslA16)
    a16.layer, a16.w13_alpha, a16.w2_alpha = layer, None, None
    a16.method = SimpleNamespace(
        moe_quant_config=SimpleNamespace(w1_scale="s1", w2_scale="s2")
    )
    a16.refresh_alphas()
    w13_alpha, w2_alpha = a16.w13_alpha, a16.w2_alpha
    assert torch.equal(w13_alpha, torch.tensor([1.0, 2.0]))
    assert torch.equal(w2_alpha, torch.tensor([1.0, 2.0]))
    # A decode call reads the stored tensors: no per-call division.
    seen = []
    a16.op, a16.runner = "op", lambda inputs, tactic: seen.append(inputs)
    monkeypatch.setattr(cd, "choose_a16_tactic", lambda *args: 0)
    a16.run_a16(torch.zeros(1, 4), torch.ones(1, 1), torch.zeros(1, 1))
    assert seen[0][5] is w13_alpha and seen[0][8] is w2_alpha
    # Reload: new scales, same tensors (captured graphs read them).
    layer.w13_weight_scale_2 = torch.tensor([8.0, 8.0])
    layer.w2_input_scale = torch.tensor(1.0)
    a16.refresh_alphas()
    assert a16.w13_alpha is w13_alpha and a16.w2_alpha is w2_alpha
    assert torch.equal(w13_alpha, torch.tensor([4.0, 4.0]))
    assert torch.equal(w2_alpha, torch.tensor([3.0, 6.0]))


def _engine(pcp=1, spec_tokens=None, diffusion_canvas=None, offload_gb=0):
    """An engine config as the CuTe DSL checks read it."""
    speculative = (
        None
        if spec_tokens is None
        else SimpleNamespace(
            num_speculative_tokens=spec_tokens, max_num_new_slots_for_drafting=0
        )
    )
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp, data_parallel_size=1
        ),
        speculative_config=speculative,
        num_speculative_tokens=spec_tokens or diffusion_canvas or 0,
        offload_config=SimpleNamespace(
            uva=SimpleNamespace(cpu_offload_gb=offload_gb),
            prefetch=SimpleNamespace(offload_group_size=0),
        ),
    )


@pytest.mark.parametrize(
    "engine,reason",
    [
        (_engine(), None),
        (_engine(spec_tokens=3), None),  # verify rows fit the layers' bound
        (_engine(pcp=2), "prefill context parallelism"),
        (_engine(diffusion_canvas=8), "decode query wider"),
    ],
    ids=["plain", "spec-decode", "pcp", "diffusion"],
)
def test_engines_without_a_runner_count_are_rejected_at_init(engine, reason):
    """Model Runner V2 writes no GPU decode count in captures with PCP or with
    a decode query above the layers' bound. The in-graph split needs it, so PRQ
    layers fail at init (not at capture) and NVFP4 keeps W4A4."""
    found = cd.runner_count_reason(engine)
    if reason is None:
        assert found is None
        prq._check_cutedsl_engine(engine)
        return
    assert reason in found
    with pytest.raises(ValueError, match="does not support"):
        prq._check_cutedsl_engine(engine)


def test_nvfp4_a16_keeps_w4a4_without_a_runner_count(monkeypatch):
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend

    monkeypatch.setattr(cd, "cutedsl_moe_supported", lambda prq=False: True)
    moe = _moe_config()
    moe.moe_parallel_config.pcp_size = 1
    method = SimpleNamespace(
        nvfp4_backend=NvFp4MoeBackend.FLASHINFER_CUTEDSL,
        use_a16=False,
        per_token_activation=False,
        csf_scales=False,
        moe=moe,
    )
    config = _engine(diffusion_canvas=8)
    config.compilation_config = SimpleNamespace(
        cudagraph_mode=SimpleNamespace(name="FULL_AND_PIECEWISE")
    )
    config.lora_config = None
    config.parallel_config.decode_context_parallel_size = 1
    assert "no GPU decode count" in cd.nvfp4_a16_reason(method, config)


def test_full_decode_only_capture_needs_no_count(monkeypatch):
    """FULL_DECODE_ONLY: FULL graphs are captured with runtime mode NONE, and
    the runner may write no count for them; the call runs A16 only, without
    the capture-without-count error. Prefill steps run eagerly."""
    import vllm.forward_context as fc
    from vllm.config import CUDAGraphMode

    context = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE)
    monkeypatch.setattr(fc, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(fc, "get_forward_context", lambda: context)
    monkeypatch.setattr(cd, "capturing", lambda: True)
    monkeypatch.setattr(cd, "device_decode_count", lambda: None)
    x, weights, ids = _inputs(4)
    kernels = Kernels()
    out = _split(bound=4).run(x, weights, ids, kernels.a4, kernels.a16)
    torch.testing.assert_close(out, 3 * x)
    assert [name for name, *_ in kernels.calls] == ["a16"]


@pytest.mark.parametrize("strict", [False, True])
def test_nvfp4_selection_sm100_cutedsl_runs_in_graph(monkeypatch, strict):
    """One W4A16-decode selection: on the CuTe DSL backend the SM12x hybrid is
    off (its reason names the backend), the CuTe DSL A16 path is on unless
    VLLM_STRICT_QUANT_SCHEME is set, and the layer keeps the default MoE op
    (no PRQ splitting entry: the split runs inside the piecewise graphs)."""
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend
    from vllm.model_executor.layers.quantization import modelopt

    method = object.__new__(modelopt.ModelOptNvFp4FusedMoE)
    method.nvfp4_backend = NvFp4MoeBackend.FLASHINFER_CUTEDSL
    # A piecewise engine (the real graph-size helper runs).
    config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        compilation_config=SimpleNamespace(
            cudagraph_mode=SimpleNamespace(name="FULL_AND_PIECEWISE"),
            use_breakable_cudagraph=False,
            splitting_ops=[],
            cudagraph_capture_sizes=[1, 2],
            max_cudagraph_capture_size=2,
        ),
        speculative_config=None,
    )
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: config)
    reason = "VLLM_STRICT_QUANT_SCHEME" if strict else None
    monkeypatch.setattr(cd, "nvfp4_a16_reason", lambda m, c: reason)
    method._select_nvfp4_hybrid(SimpleNamespace(apply_router_weight_on_input=False))
    if not strict:
        assert method.cutedsl_a16_sizes == (1, 2)
    assert "backend" in method.nvfp4_hybrid_reason
    assert method.cutedsl_a16_reason == reason
    assert method.moe_forward_entry(False) is None
    assert method.moe_forward_entry(True) is None
    assert config.compilation_config.splitting_ops == []


def test_nvfp4_cutedsl_a16_refuses_weight_updates(monkeypatch):
    """W4A16 decode rows keep derived scales: weight updates keep W4A4 at load
    (weight transfer, sleep mode), and a reload of an A16 layer is refused
    before any write (also kernel-format reloads)."""
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend
    from vllm.model_executor.layers.quantization import modelopt

    monkeypatch.setattr(cd, "cutedsl_moe_supported", lambda prq=False: True)
    moe = _moe_config()
    moe.moe_parallel_config.pcp_size = 1
    method = SimpleNamespace(
        nvfp4_backend=NvFp4MoeBackend.FLASHINFER_CUTEDSL,
        use_a16=False,
        per_token_activation=False,
        csf_scales=False,
        moe=moe,
    )
    config = _engine()
    config.compilation_config = SimpleNamespace(
        cudagraph_mode=SimpleNamespace(name="FULL_AND_PIECEWISE")
    )
    config.lora_config = None
    config.parallel_config.decode_context_parallel_size = 1
    assert cd.nvfp4_a16_reason(method, config) is None
    config.weight_transfer_config = object()
    assert cd.nvfp4_a16_reason(method, config) == "weight transfer"

    layer_method = object.__new__(modelopt.ModelOptNvFp4FusedMoE)
    layer_method.nvfp4_hybrid, layer_method.cutedsl_a16 = None, object()
    with pytest.raises(RuntimeError, match="Weight reloading is not supported"):
        layer_method.check_weight_reload()
    layer_method.cutedsl_a16 = None
    layer_method.check_weight_reload()
