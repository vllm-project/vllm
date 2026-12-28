# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load plan on tiny CPU models.

Invariant, for these models (whose loaders set no module state): planning
(after `start_reload`, as the NCCL engine does at the first update) changes
no registration, attribute, address or layout, and no
bytes outside checkpoint tensors, and a direct reload that copies each
name's boxes into its `get_dest` tensors (and sends fallbacks in full through
`load_weights`) leaves every tensor byte for byte as a cold start on the same
weights, at the same addresses, on the first update and on later ones that
reuse the plan.
"""

import contextlib
from types import SimpleNamespace

import pytest
import torch

from vllm.distributed.weight_transfer.base import ParamMeta
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.model_loader.checkpoint_weight_patch import (
    CheckpointWeightPatch,
    load_checkpoint_weight_patches,
)
from vllm.model_executor.model_loader.reload import (
    finish_reload,
    lifecycle,
    load_planned,
    plan_loads,
    record_metadata_for_reloading,
    start_reload,
)
from vllm.model_executor.model_loader.reload import plan as plan_module
from vllm.model_executor.model_loader.reload.direct import track_loaded_params
from vllm.model_executor.model_loader.reload.plan import LoadPlan, Region
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.utils import (
    _BYTE_CONTAINERS,
    copy_weight_,
    replace_parameter,
)

_MODEL_CONFIG = SimpleNamespace(
    word_embeddings_untied_by_checkpoint=False, quantization=None, dtype=torch.bfloat16
)
_CPU = torch.device("cpu")
BF16 = torch.bfloat16
U8, E8M0, E4M3 = torch.uint8, torch.float8_e8m0fnu, torch.float8_e4m3fn


@pytest.fixture(autouse=True)
def _direct_mode(monkeypatch):
    monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
    # several tests start a reload they never finish; restore the flag after each
    monkeypatch.setattr(lifecycle, "_weight_update_active", False)


def _param(*shape, dtype=BF16, loader=None) -> torch.nn.Parameter:
    p = torch.nn.Parameter(torch.zeros(shape, dtype=dtype), requires_grad=False)
    if loader is not None:
        p.weight_loader = loader
    return p


class _Toy(torch.nn.Module):
    """Loads `name` through its parameter's `weight_loader` (or
    `default_weight_loader`); `stacked` maps checkpoint names to a fused
    parameter and shard id, as models' `stacked_params_mapping` does."""

    stacked: dict[str, tuple[str, object]] = {}
    skipped: frozenset[str] = frozenset()

    def load_weights(self, weights):
        params = dict(self.named_parameters(remove_duplicate=False))
        loaded = set()
        for name, weight in weights:
            if name in self.skipped:
                continue
            if name in self.stacked:
                target, shard = self.stacked[name]
                param = params[target]
                param.weight_loader(param, weight, shard)
                loaded.add(target)
                continue
            param = params[name]
            getattr(param, "weight_loader", default_weight_loader)(param, weight)
            loaded.add(name)
        return loaded


def _checkpoint(shapes: dict, seed: int) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return {
        name: torch.randint(256, shape, generator=gen, dtype=U8).view(dtype)
        if dtype in _BYTE_CONTAINERS
        else torch.randn(shape, generator=gen).to(dtype)
        for name, (shape, dtype) in shapes.items()
    }


def _metadata(shapes: dict) -> list[ParamMeta]:
    return [ParamMeta(n, dtype, tuple(shape)) for n, (shape, dtype) in shapes.items()]


def _cold_start(make, weights):
    model = make()
    model.load_weights(weights.items())
    process_weights_after_loading(model, _MODEL_CONFIG, _CPU)
    return model


def _planned_reload(model, plan: LoadPlan, weights) -> None:
    """What an engine does after `start_reload`: boxes into their
    destinations, fallbacks in full, in batches of two as a packed transfer
    hands them over."""
    items = list(weights.items())
    for i in range(0, len(items), 2):
        load_planned(model, plan, items[i : i + 2])
    finish_reload(model, _MODEL_CONFIG, _CPU)


def _state(model):
    return {
        name: (t.dtype, tuple(t.shape), t.stride(), t.detach().clone(), t.data_ptr())
        for name, t in [*model.named_parameters(), *model.named_buffers()]
    }


def _registrations(model):
    """Every registered tensor object and every module attribute."""
    return {
        name: (
            {k: id(v) for k, v in m._parameters.items()},
            {k: id(v) for k, v in m._buffers.items()},
            {k: id(v) for k, v in vars(m).items()},
        )
        for name, m in model.named_modules()
    }


def _plan(model, shapes, mirrors=()) -> LoadPlan:
    """`plan_loads` (after `start_reload`), checking that planning changed
    no registration, module attribute, address or layout, and no bytes but
    those of checkpoint tensors (the bake runs loaders' reads of their
    destination for real) and of `mirrors`: other tensors a fallback's
    loader writes from its destination."""
    state, registrations = _state(model), _registrations(model)
    plan = plan_loads(model, _metadata(shapes))
    assert _registrations(model) == registrations
    for name, t in [*model.named_parameters(), *model.named_buffers()]:
        dtype, shape, stride, data, ptr = state[name]
        assert (t.dtype, tuple(t.shape), t.stride(), t.data_ptr()) == (
            dtype,
            shape,
            stride,
            ptr,
        ), name
        if not hasattr(t, "_ckpt") and name not in mirrors:
            assert torch.equal(t.view(torch.uint8), data.view(torch.uint8)), name
    return plan


def _check_plan_equals_cold_start(make, shapes, mirrors=()):
    """Plan at the first update's start; that update and a second one reusing
    the plan, with new random weights, must each equal a cold start on them,
    byte for byte, and keep every address."""
    model = _cold_start(make, _checkpoint(shapes, seed=0))
    ptrs = {n: s[4] for n, s in _state(model).items()}
    start_reload(model)
    plan = _plan(model, shapes, mirrors)
    for seed in (1, 2):
        if seed > 1:
            start_reload(model)
        new = _checkpoint(shapes, seed=seed)
        _planned_reload(model, plan, new)
        actual, expected = _state(model), _state(_cold_start(make, new))
        assert actual.keys() == expected.keys()
        for name, (dtype, shape, stride, data, ptr) in actual.items():
            assert (dtype, shape, stride) == expected[name][:3], name
            assert torch.equal(
                data.view(torch.uint8), expected[name][3].view(torch.uint8)
            )
            assert ptr == ptrs[name], f"{name} moved"
    return model, plan


def _offset(dest: torch.Tensor, param: torch.Tensor) -> int:
    """Where `dest` starts in `param`'s storage, relative to `param`."""
    return dest.storage_offset() - param.storage_offset()


# ------------------------------------------------------------ linear under TP

_LINEAR_SHAPES = {
    "q_proj.weight": ((8, 8), BF16),  # 4 heads of 2
    "k_proj.weight": ((4, 8), BF16),  # 2 kv heads
    "v_proj.weight": ((4, 8), BF16),
    "gate_proj.weight": ((6, 8), BF16),
    "up_proj.weight": ((6, 8), BF16),
    "down_proj.weight": ((8, 6), BF16),
}


def _linear_model(padding_size=0):
    def make():
        model = _Toy()
        kw = dict(bias=False, params_dtype=BF16)
        model.qkv_proj = QKVParallelLinear(8, 2, 4, 2, **kw)
        model.gate_up_proj = MergedColumnParallelLinear(
            8, [6, 6], padding_size=padding_size, **kw
        )
        model.down_proj = RowParallelLinear(6, 8, **kw)
        model.stacked = {
            "q_proj.weight": ("qkv_proj.weight", "q"),
            "k_proj.weight": ("qkv_proj.weight", "k"),
            "v_proj.weight": ("qkv_proj.weight", "v"),
            "gate_proj.weight": ("gate_up_proj.weight", 0),
            "up_proj.weight": ("gate_up_proj.weight", 1),
        }
        return model

    return make


def test_padded_merged_reuses_load_plan_without_preserving_stale_padding(
    default_vllm_config, dist_init
):
    make = _linear_model(padding_size=3)
    model = _cold_start(make, _checkpoint(_LINEAR_SHAPES, seed=0))
    address = model.gate_up_proj.weight.data_ptr()
    plan = None
    for seed in (1, 2):
        with torch.no_grad():
            model.gate_up_proj.weight[-3:].fill_(float("nan"))
        start_reload(model)
        if plan is None:
            plan = _plan(model, _LINEAR_SHAPES)
            assert plan.get_dest("gate_proj.weight") is not None
        weights = _checkpoint(_LINEAR_SHAPES, seed=seed)
        _planned_reload(model, plan, weights)
        expected = _cold_start(make, weights)
        torch.testing.assert_close(
            model.gate_up_proj.weight, expected.gate_up_proj.weight, rtol=0, atol=0
        )
        assert model.gate_up_proj.weight.data_ptr() == address


@pytest.mark.parametrize("tp_rank", [0, 1])
def test_qkv_and_merged_column_under_tp(default_vllm_config, monkeypatch, tp_rank):
    from vllm.model_executor import parameter
    from vllm.model_executor.layers import linear

    for module in (linear, parameter):
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: tp_rank)
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 2)
    model, plan = _check_plan_equals_cold_start(_linear_model(), _LINEAR_SHAPES)
    assert all(plan.get_dest(name) for name in _LINEAR_SHAPES)
    # k rows [K/2 * rank, ...) land after this rank's q rows of qkv_proj
    ((box, k_dest),) = plan.get_dest("k_proj.weight")
    assert box == ((2 * tp_rank, 2 * tp_rank + 2), (0, 8))
    assert _offset(k_dest, model.qkv_proj.weight) == 4 * 8
    assert (tuple(k_dest.shape), k_dest.stride()) == ((2, 8), (8, 1))
    # row parallel: this rank's columns, strided over the rows
    ((box, down_dest),) = plan.get_dest("down_proj.weight")
    assert box == ((0, 8), (3 * tp_rank, 3 * tp_rank + 3))
    assert down_dest.is_contiguous()


# ------------------------------------------------------------ toy loaders


def _transposing_loader(param, loaded):
    param.copy_(loaded.t())


def _step_loader(param, loaded):
    param.copy_(loaded[::2])


def _transpose_pwal(layer):
    replace_parameter(layer, "weight", layer.weight.t().contiguous())


class _PwalMethod(QuantizeMethodBase):
    """Post-load processing given as a function of the layer."""

    def __init__(self, fn):
        self.fn = fn

    def create_weights(self, *args, **kwargs):
        pass

    def apply(self, *args, **kwargs):
        raise NotImplementedError

    def process_weights_after_loading(self, layer):
        self.fn(layer)


class _Layer(torch.nn.Module):
    def __init__(self, pwal=None):
        super().__init__()
        if pwal is not None:
            self.quant_method = _PwalMethod(pwal)


_TOY_SHAPES = {
    "embed.weight": ((10, 4), BF16),
    "lm_head.weight": ((10, 4), BF16),  # tied: the loader skips it
    "proj.weight": ((4, 6), BF16),  # transposing loader, transposing PWAL
    "router.bias": ((5,), BF16),  # FP32 parameter: a direct cast
    "strided.weight": ((8, 3), BF16),  # every other row
}


def _toy_model():
    model = _Toy()
    model.embed = _Layer()
    model.embed.weight = _param(10, 4)
    model.lm_head = _Layer()
    model.lm_head.weight = model.embed.weight
    model.proj = _Layer(_transpose_pwal)
    model.proj.weight = _param(6, 4, loader=_transposing_loader)
    model.router = _Layer()
    model.router.bias = _param(5, dtype=torch.float32)
    model.strided = _Layer()
    model.strided.weight = _param(4, 3, loader=_step_loader)
    model.skipped = frozenset({"lm_head.weight"})
    return model


def test_planned_update_is_checked_for_completeness():
    """Names the plan copies count as loaded; one left out fails at finish."""
    model = _toy_model()
    track_loaded_params(model)  # as a direct-mode cold start does
    model.load_weights(_checkpoint(_TOY_SHAPES, seed=0).items())
    process_weights_after_loading(model, _MODEL_CONFIG, _CPU)
    start_reload(model)
    plan = _plan(model, _TOY_SHAPES)
    new = _checkpoint(_TOY_SHAPES, seed=1)
    _planned_reload(model, plan, new)
    assert plan.get_dest("proj.weight")  # a direct name
    start_reload(model)
    partial = {n: t for n, t in new.items() if n != "proj.weight"}
    with pytest.raises(RuntimeError, match=r"did not load 1 .*proj\.weight"):
        _planned_reload(model, plan, partial)


def test_toy_loaders():
    """One model for transpose, tied alias, cast and step slice, so that their
    targets share a model (and, for the tied pair, a storage)."""
    _, plan = _check_plan_equals_cold_start(_toy_model, _TOY_SHAPES)
    entries = plan.entries

    # P.copy_(W.t()): the transpose lives in the destination's strides
    ((box, dest),) = plan.get_dest("proj.weight")
    assert box == ((0, 4), (0, 6))
    assert (tuple(dest.shape), dest.stride(), dest.dtype) == ((4, 6), (1, 4), BF16)

    # the tied alias needs nothing; nothing to write
    assert plan.get_boxes("lm_head.weight") is None
    assert plan.get_dest("lm_head.weight") == []

    ((box, dest),) = plan.get_dest("router.bias")
    assert box == ((0, 5),)
    assert dest.dtype == torch.float32

    assert plan.get_dest("strided.weight") is None
    assert "step" in entries["strided.weight"].reason


# ------------------------------------------------------------ fused experts

_E, _I, _H = 4, 4, 3


def _experts_model(ep_rank: int, ep_size: int, tp_rank: int, tp_size: int):
    """`experts.gate_up_proj` [E, 2I, H] and `experts.down_proj` [E, H, I]
    (transformers v5), loaded one expert at a time as RoutedExperts does."""
    local = range(ep_rank * _E // ep_size, (ep_rank + 1) * _E // ep_size)
    i_shard = _I // tp_size

    def w13_loader(param, loaded, shard_id=None):
        for j, e in enumerate(local):
            for half in (0, 1):  # gate rows, then up rows
                rows = loaded[e].narrow(0, half * _I + tp_rank * i_shard, i_shard)
                param[j].narrow(0, half * i_shard, i_shard).copy_(rows)

    def w2_loader(param, loaded, shard_id=None):
        for j, e in enumerate(local):
            param[j].copy_(loaded[e].narrow(1, tp_rank * i_shard, i_shard))

    def make():
        model = _Toy()
        model.experts = _Layer()
        model.experts.w13_weight = _param(
            len(local), 2 * i_shard, _H, loader=w13_loader
        )
        model.experts.w2_weight = _param(len(local), _H, i_shard, loader=w2_loader)
        model.stacked = {
            "experts.gate_up_proj": ("experts.w13_weight", None),
            "experts.down_proj": ("experts.w2_weight", None),
        }
        return model

    return make


_EXPERT_SHAPES = {
    "experts.gate_up_proj": ((_E, 2 * _I, _H), BF16),
    "experts.down_proj": ((_E, _H, _I), BF16),
}


@pytest.mark.parametrize("ep_rank", [0, 1])
def test_fused_experts_under_ep(ep_rank):
    _, plan = _check_plan_equals_cold_start(
        _experts_model(ep_rank, 2, 0, 1), _EXPERT_SHAPES
    )
    # the per-expert loop merges into one write per half
    experts = (2 * ep_rank, 2 * ep_rank + 2)
    assert plan.get_boxes("experts.gate_up_proj") == ((experts, (0, 8), (0, 3)),)
    ((_, dest),) = plan.get_dest("experts.gate_up_proj")
    assert dest.is_contiguous() and tuple(dest.shape) == (2, 8, 3)


@pytest.mark.parametrize("tp_rank", [0, 1])
def test_fused_experts_under_expert_tp(tp_rank):
    """Also pins the internal `Write`/`Region` form (RFC §11), which CI
    compares across ranks."""
    _, plan = _check_plan_equals_cold_start(
        _experts_model(0, 1, tp_rank, 2), _EXPERT_SHAPES
    )
    gate = ((0, _E), (2 * tp_rank, 2 * tp_rank + 2), (0, _H))
    up = ((0, _E), (_I + 2 * tp_rank, _I + 2 * tp_rank + 2), (0, _H))
    assert plan.get_boxes("experts.gate_up_proj") == (gate, up)
    writes = plan.entries["experts.gate_up_proj"].writes
    assert writes is not None
    assert {(w.module, w.tensor) for w in writes} == {("experts", "w13_weight")}
    assert [w.dst for w in writes] == [
        Region(0, (_E, 2, _H), (2 * 2 * _H, _H, 1)),
        Region(2 * _H, (_E, 2, _H), (2 * 2 * _H, _H, 1)),
    ]


# ------------------------------------------------------------ fallbacks


def _raw_copy(param, loaded):
    param.copy_(loaded)


def _single(loader, shape=(4,), dtype=BF16, param_shape=None):
    def make():
        model = _Toy()
        model.layer = _Layer()
        model.layer.weight = _param(*(param_shape or shape), dtype=dtype, loader=loader)
        return model

    return make, {"layer.weight": (shape, dtype)}


@pytest.mark.parametrize(
    "loader,reason",
    [
        (lambda p, w: p.copy_(w * 2), "applies"),
        (lambda p, w: p.copy_(w.to(torch.float32).to(BF16)), "applies"),
        (lambda p, w: p.copy_(w.view(torch.int16)), "a view of the torch.bfloat16"),
        (lambda p, w: p.copy_(w if bool(w.sum() > 0) else -w), "reads tensor values"),
        (lambda p, w: p.__setitem__([0, 2], w[:2]), "index_put_"),
        (lambda p, w: p.__setitem__(True, w), "applies view"),
        (lambda p, w: p.copy_(w).mul_(2), "reads the destination"),  # composed
        (lambda p, w: p.copy_(w.expand(2, 4)[0]), "applies"),
        (lambda p, w: torch.add(w, 0, out=p), "without Tensor.copy_ (add.out)"),
        (lambda p, w: (w.to("cpu").float().numpy(), p.copy_(w)), "reads tensor values"),
    ],
    ids=[
        "arith",
        "cast-roundtrip",
        "view-cast",
        "value-read",
        "setitem-list",
        "setitem-bool",
        "composed",
        "expand",
        "out",
        "numpy",
    ],
)
def test_fallbacks(loader, reason):
    make, shapes = _single(loader)
    _, plan = _check_plan_equals_cold_start(make, shapes)
    assert plan.get_dest("layer.weight") is None
    assert reason in (plan.entries["layer.weight"].reason or "")


def test_setitem_with_a_traced_index_falls_back():
    make, shapes = _single(
        lambda p, w: p.__setitem__(w[:2], w[2:]), shape=(4,), dtype=torch.int64
    )
    model = _cold_start(make, _checkpoint(shapes, 0))
    start_reload(model)
    plan = _plan(model, shapes)
    assert "index_put_" in (plan.entries["layer.weight"].reason or "")


def test_noop_to_and_constant_fill_stay_direct():
    """A constant write into a checkpoint tensor (padding, as
    `VocabParallelEmbedding` fills) is skipped while planning and stays out
    of the plan."""

    def loader(param, loaded):
        param[4:].fill_(1)
        param[:4].copy_(loaded.to(param.device).to(BF16))

    make, shapes = _single(loader, param_shape=(6,))
    model = _cold_start(make, _checkpoint(shapes, 0))
    start_reload(model)
    model.layer.weight.zero_()
    plan = _plan(model, shapes)
    assert plan.get_dest("layer.weight") is not None
    assert model.layer.weight.tolist() == [0] * 6  # nothing was written


@pytest.mark.parametrize(
    "loader",
    [
        lambda p, w: p.copy_(w),
        lambda p, w: p.__setitem__(slice(None), w),
        lambda p, w: p.index_put_((torch.arange(4),), w),
        lambda p, w: p.add_(w),
        lambda p, w: torch.ops.aten.copy_(p, w),
    ],
    ids=["copy_", "setitem", "index_put_", "add_", "aten-copy_"],
)
def test_trace_writes_reach_no_memory(loader):
    """The bake runs loaders on the real tensors, but an incoming tensor is a
    data-free trace: writes from it are recorded or run on meta, never on the
    destination."""
    make, shapes = _single(loader)
    model = _cold_start(make, _checkpoint(shapes, 0))
    start_reload(model)
    model.layer.weight.fill_(7)
    plan_loads(model, _metadata(shapes))
    assert model.layer.weight.tolist() == [7] * 4


@pytest.mark.parametrize(
    "loader",
    [
        lambda p, w: (p.copy_(w), p.sum()),
        lambda p, w: (p.copy_(w), p[0].item()),
        lambda p, w: (torch.equal(p, p), p.copy_(w)),
    ],
    ids=["sum", "item", "equal-before-copy"],
)
def test_reading_the_destination_falls_back(loader):
    make, shapes = _single(loader)
    _, plan = _check_plan_equals_cold_start(make, shapes)
    assert plan.get_dest("layer.weight") is None
    assert "reads the destination" in (plan.entries["layer.weight"].reason or "")


def _mirror_conv1d(mirror, param, loaded):
    param.copy_(loaded)
    if not param.is_meta:  # as Kimi-K3's kda.py guards its decode copies
        mirror.copy_(loaded.view(2, 2).t())


def _mirror_norm(mirror, param, loaded):
    default_weight_loader(param, loaded)
    if not param.is_meta:
        mirror.copy_(param.data.view(2, 2))


@pytest.mark.parametrize(
    "loader,reason",
    [
        (_mirror_conv1d, "not a checkpoint tensor"),
        (_mirror_norm, "reads the destination"),
    ],
    ids=["from-incoming", "from-destination"],
)
def test_mirror_buffer_falls_back(loader, reason):
    """Kimi-K3 KDA's decode copies: a loader that also writes a non-persistent
    buffer, behind `if not param.is_meta`, is a fallback so the buffer is
    reloaded too."""

    def make():
        model = _Toy()
        model.layer = _Layer()
        mirror = torch.zeros(2, 2, dtype=BF16)
        model.layer.register_buffer("mirror", mirror, persistent=False)
        model.layer.weight = _param(4, loader=lambda p, w: loader(mirror, p, w))
        return model

    shapes = {"layer.weight": ((4,), BF16)}
    _, plan = _check_plan_equals_cold_start(make, shapes, mirrors={"layer.mirror"})
    assert plan.get_dest("layer.weight") is None
    assert reason in (plan.entries["layer.weight"].reason or "")


@pytest.mark.parametrize(
    "loader,shape,param_shape",
    [
        (lambda p, w: p.copy_(w.unflatten(0, (2, 3))), (6, 4), (2, 3, 4)),
        (lambda p, w: p.copy_(w.split([2, 4])[1]), (6, 4), (4, 4)),
        (lambda p, w: p.copy_(w.t().contiguous()[1:3]), (4, 6), (2, 4)),
        (lambda p, w: p.__setitem__(1, w), (4,), (2, 4)),
    ],
    ids=["unflatten", "split", "contiguous", "setitem"],
)
def test_view_ops_stay_direct(loader, shape, param_shape):
    make, shapes = _single(loader, shape=shape, param_shape=param_shape)
    _, plan = _check_plan_equals_cold_start(make, shapes)
    assert plan.get_dest("layer.weight") is not None


@pytest.mark.parametrize(
    "loader,sent,held,cast",
    [
        (copy_weight_, E8M0, U8, None),  # byte containers copy as bytes
        (copy_weight_, U8, E8M0, None),
        (copy_weight_, torch.float4_e2m1fn_x2, U8, None),
        (_raw_copy, torch.int8, U8, None),  # same-width integer casts keep bits
        (_raw_copy, U8, torch.int8, None),
        (copy_weight_, BF16, E4M3, E4M3),  # value casts replay by value
        (copy_weight_, E4M3, BF16, BF16),
        (copy_weight_, torch.float8_e5m2, E4M3, E4M3),
    ],
    ids=lambda v: getattr(v, "__name__", str(v)),
)
def test_copy_time_dtype_change_stays_direct(loader, sent, held, cast):
    """`cast` is the write's dtype; `None` is a byte copy in the sent dtype."""
    make, _ = _single(loader, shape=(8,), dtype=held)
    _, plan = _check_plan_equals_cold_start(make, {"layer.weight": ((8,), sent)})
    (write,) = plan.entries["layer.weight"].writes
    assert write.dtype == cast
    ((_, dest),) = plan.get_dest("layer.weight")
    assert dest.dtype == (cast or sent)


def test_tensors_sharing_one_storage():
    """Two checkpoint tensors on one storage: each write lands in its own
    tensor, whichever tensor names the storage."""

    def make():
        model = _Toy()
        base = torch.zeros(24, dtype=BF16)
        for i, name in enumerate(("a", "b")):
            setattr(model, name, _Layer())
            view = base[12 * i : 12 * (i + 1)].view(3, 4)
            getattr(model, name).weight = torch.nn.Parameter(view, requires_grad=False)
        return model

    shapes = {"a.weight": ((3, 4), BF16), "b.weight": ((3, 4), BF16)}
    model, plan = _check_plan_equals_cold_start(make, shapes)
    for name in ("a", "b"):
        ((_, dest),) = plan.get_dest(f"{name}.weight")
        assert dest.data_ptr() == getattr(model, name).weight.data_ptr()


def _two_names(loader_a):
    """`a` through `loader_a`, `b` a plain copy."""

    def make():
        model = _Toy()
        model.a = _Layer()
        model.a.weight = _param(4, loader=lambda p, w: loader_a(model, p, w))
        model.b = _Layer()
        model.b.weight = _param(4)
        return model

    return make, {"a.weight": ((4,), BF16), "b.weight": ((4,), BF16)}


def test_value_read_falls_back_and_the_bake_continues():
    def loader(model, param, loaded):
        param.copy_(loaded if bool(loaded.sum() > 0) else -loaded)

    make, shapes = _two_names(loader)
    _, plan = _check_plan_equals_cold_start(make, shapes)
    assert "reads tensor values" in (plan.entries["a.weight"].reason or "")
    assert plan.get_dest("b.weight") is not None


def test_meta_failure_is_not_called_a_value_read():
    """An op on a trace that fails on meta stops the bake like a value read,
    but the fallback reason names the failing op, not "reads tensor
    values"."""

    def loader(model, param, loaded):
        # A shape error. On the real path the loader swallows it; under the
        # trace the op stops the loader, and the loader swallows that too: the
        # stop is still recorded and the name falls back.
        with contextlib.suppress(Exception):
            loaded + torch.ones(3)
        param.copy_(loaded)

    make, shapes = _two_names(loader)
    _, plan = _check_plan_equals_cold_start(make, shapes)
    reason = plan.entries["a.weight"].reason or ""
    assert "fails on meta" in reason and "reads tensor values" not in reason
    assert plan.get_dest("b.weight") is not None


class _Paired(_Toy):
    """Stashes `weight_a` until `weight_b` arrives: a list that ends up
    empty again, or an attribute that stays (`keep_stash`)."""

    keep_stash = False

    def __init__(self):
        super().__init__()
        self.layer = _Layer()
        self.layer.weight = _param(4)
        self.pending = []

    def load_weights(self, weights):
        for name, w in weights:
            if name == "layer.weight_a" and self.keep_stash:
                self.stash = w
            elif name == "layer.weight_a":
                self.pending.append(w)
            elif self.keep_stash:
                self.layer.weight.copy_(self.stash + w)
            else:
                self.layer.weight.copy_(self.pending.pop() + w)


@pytest.mark.parametrize("keep_stash", [False, True])
def test_paired_loader_is_refused(monkeypatch, keep_stash):
    """Whether the loader keeps its stash or not, the combined write is
    labelled `weight_a`, so `weight_b` writes nothing itself and the plan
    is refused."""
    monkeypatch.setattr(_Paired, "keep_stash", keep_stash)
    shapes = {"layer.weight_a": ((4,), BF16), "layer.weight_b": ((4,), BF16)}
    model = _cold_start(_Paired, _checkpoint(shapes, 0))
    model.__dict__.pop("stash", None)
    start_reload(model)
    with pytest.raises(RuntimeError, match=r"write nothing themselves.*weight_b"):
        plan_loads(model, _metadata(shapes))
    assert model.pending == []


class _PairedWithValueRead(_Toy):
    """`weight_a` is stashed until `weight_b` arrives, and `x`, which
    arrives between them, reads its values."""

    def __init__(self):
        super().__init__()
        self.layer = _Layer()
        self.layer.weight = _param(4)
        self.x = _Layer()
        self.x.weight = _param(4)
        self.pending = []

    def load_weights(self, weights):
        for name, w in weights:
            if name == "layer.weight_a":
                self.pending.append(w)
            elif name == "x.weight":
                self.x.weight.copy_(w if bool(w.sum() > 0) else -w)
            else:
                self.layer.weight.copy_(self.pending.pop(0) + w)


def test_a_stop_resumes_without_replaying_names():
    """A stop resumes `load_weights` after the stopped name instead of
    replaying the names before it, so the stash holds only this bake's
    `weight_a`: the pair is refused, not silently "not needed"."""
    shapes = {
        "layer.weight_a": ((4,), BF16),
        "x.weight": ((4,), BF16),
        "layer.weight_b": ((4,), BF16),
    }
    model = _cold_start(_PairedWithValueRead, _checkpoint(shapes, 0))
    start_reload(model)
    with pytest.raises(RuntimeError, match=r"write nothing themselves.*weight_b"):
        plan_loads(model, _metadata(shapes))
    assert model.pending == []


def test_a_trace_kept_past_planning_fails_loudly(monkeypatch):
    """A loader that keeps an incoming tensor on the module keeps a planning
    trace; using it in a later `load_weights` raises instead of writing
    nowhere."""
    monkeypatch.setattr(_Paired, "keep_stash", True)
    shapes = {"layer.weight_a": ((4,), BF16), "layer.weight_b": ((4,), BF16)}
    model = _cold_start(_Paired, _checkpoint(shapes, 0))
    model.__dict__.pop("stash", None)
    start_reload(model)
    with pytest.raises(RuntimeError):
        plan_loads(model, _metadata(shapes))
    weight_b = torch.ones(4, dtype=BF16)
    with pytest.raises(RuntimeError, match="used after planning"):
        model.load_weights([("layer.weight_b", weight_b)])


def test_overlapping_writes_fall_back():
    """Both tied names write the same storage: only they go through
    `load_weights`, in arrival order as at cold start."""

    def make():
        model = _toy_model()
        model.skipped = frozenset()
        return model

    _, plan = _check_plan_equals_cold_start(make, _TOY_SHAPES)
    for name, other in (
        ("embed.weight", "lm_head.weight"),
        ("lm_head.weight", "embed.weight"),
    ):
        assert plan.get_dest(name) is None
        assert plan.entries[name].reason == f"writes overlap with {other!r}"
    assert plan.get_dest("proj.weight") is not None


@pytest.mark.parametrize(
    "second,overlap",
    [(slice(2, 4), False), (slice(1, 4), True)],
    ids=["apart", "shared"],
)
def test_interleaved_column_writes(second, overlap):
    """Column blocks' byte spans intersect; only a shared column is an overlap."""
    cols = {0: slice(0, 2), 1: second}

    def make():
        model = _Toy()
        model.layer = _Layer()
        model.layer.weight = _param(
            4, 4, loader=lambda p, w, shard: p[:, cols[shard]].copy_(w)
        )
        model.stacked = {"a": ("layer.weight", 0), "b": ("layer.weight", 1)}
        return model

    shapes = {"a": ((4, 2), BF16), "b": ((4, second.stop - second.start), BF16)}
    _, plan = _check_plan_equals_cold_start(make, shapes)
    assert (plan.entries["a"].reason == "writes overlap with 'b'") == overlap
    assert (plan.get_dest("b") is None) == overlap


def _planned_params(n: int):
    shapes = {f"p{i}": ((4,), BF16) for i in range(n)}

    def make():
        model = _Toy()
        for name in shapes:
            setattr(model, name, _param(4))
        return model

    model = _cold_start(make, _checkpoint(shapes, 0))
    start_reload(model)
    return model, _plan(model, shapes), shapes


def test_load_planned_flushes_without_dropping_or_repeating(monkeypatch):
    model, plan, shapes = _planned_params(5)
    sizes: list[int] = []
    foreach = torch._foreach_copy_

    def counting(dsts, srcs):
        sizes.append(len(dsts))
        foreach(dsts, srcs)

    monkeypatch.setattr(torch, "_foreach_copy_", counting)
    monkeypatch.setattr(plan_module, "_FLUSH_BYTES", 12)  # past it every 2 names
    new = _checkpoint(shapes, 1)
    load_planned(model, plan, new.items())
    assert sizes == [2, 2, 1]
    assert all(torch.equal(getattr(model, n), w) for n, w in new.items())


def test_load_planned_last_write_of_a_name_wins():
    model, plan, shapes = _planned_params(2)
    first, second = _checkpoint(shapes, 1), _checkpoint(shapes, 2)
    load_planned(model, plan, [*first.items(), ("p0", second["p0"])])
    assert torch.equal(model.p0, second["p0"])
    assert torch.equal(model.p1, first["p1"])


def test_load_planned_retries_a_failed_batch_pair_by_pair(monkeypatch):
    model, plan, shapes = _planned_params(2)

    def fail(dsts, srcs):
        raise RuntimeError("batched copy failed")

    monkeypatch.setattr(torch, "_foreach_copy_", fail)
    new = _checkpoint(shapes, 1)
    load_planned(model, plan, new.items())
    assert all(torch.equal(getattr(model, n), w) for n, w in new.items())
    new["p1"] = torch.empty(4, dtype=BF16, device="meta")  # no data to copy
    with pytest.raises(RuntimeError, match="copying 'p1'"):
        load_planned(model, plan, new.items())


def test_layerwise_mode_is_refused(monkeypatch):
    monkeypatch.setenv("VLLM_RELOAD_MODE", "layerwise")
    make, shapes = _single(None)
    model = _cold_start(make, _checkpoint(shapes, 0))
    with pytest.raises(RuntimeError, match="reloads layerwise"):
        plan_loads(model, _metadata(shapes))


@pytest.mark.parametrize("stop", ["propagate", "caught", "early_return"])
def test_layerwise_sparse_filter_incomplete_trace(stop):
    """An interrupted loader can leave local names on either side of the stop."""

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for name in "abc":
                self.register_parameter(name, _param(2))

        def load_weights(self, weights):
            if stop == "early_return":
                name, weight = next(iter(weights))
                getattr(self, name).copy_(weight)
                return
            for name, weight in sorted(weights, key=lambda pair: pair[0] != "b"):
                if name == "b":
                    try:
                        weight[0].item()
                    except Exception:
                        if stop == "caught":
                            return
                        raise
                getattr(self, name).copy_(weight)

    native, model = Model(), Model()
    record_metadata_for_reloading(model)
    plan = plan_module.SparseFilterPlan(
        model, [ParamMeta(n, BF16, (2,)) for n in "abc"]
    )
    assert all(p.eq(0).all() for p in model.parameters())
    patches = [
        CheckpointWeightPatch(
            n, (2,), BF16, torch.tensor([v], dtype=BF16), torch.tensor([0])
        )
        for v, n in enumerate("abc", 1)
    ]
    # The early-return loader consumes a single name per native call.
    batches = [[p] for p in patches] if stop == "early_return" else [patches]
    for batch in batches:
        load_checkpoint_weight_patches(native, batch)
        plan.apply(model, batch)
    for i, name in enumerate("abc", 1):
        assert getattr(native, name).tolist() == [i, 0]
        assert torch.equal(getattr(model, name), getattr(native, name))


def test_layerwise_sparse_filter_keeps_global_indices_and_order(monkeypatch):
    """A non-local name and an empty intersection never reach the loader."""
    seen = []

    def load(param, weight):
        seen.append(weight)
        param[:2].copy_(weight[:, 1])
        param[2:].copy_(weight[:, 3])

    make, shapes = _single(load, shape=(2, 4), param_shape=(4,))
    model = make()
    model.layer.other = _param(4, loader=load)
    shapes["layer.other"] = shapes["layer.weight"]
    model.skipped = frozenset({"remote"})
    shapes["remote"] = shapes["layer.weight"]
    record_metadata_for_reloading(model)
    monkeypatch.setattr(plan_module, "_SCATTER_CHUNK", 2)
    plan = plan_module.SparseFilterPlan(model, _metadata(shapes))
    seen.clear()

    def patch(name, indices):
        index = torch.tensor(indices, dtype=torch.int32)
        return CheckpointWeightPatch(name, (2, 4), BF16, (index + 1).to(BF16), index)

    last = patch("layer.weight", [5])
    plan.apply(
        model,
        [
            patch("remote", [0]),
            patch("layer.weight", [6, 0]),
            patch("layer.weight", [7, 2, 5, 1]),
            patch("layer.other", [1, 4, 3]),
            patch("layer.weight", [2]),
            last._replace(values=torch.tensor([22], dtype=BF16)),
        ],
    )
    assert len(seen) == 3
    assert (~seen[0].isnan()).flatten().nonzero().flatten().tolist() == [1, 5, 7]
    assert model.layer.weight.tolist() == [2, 22, 0, 8]
    assert model.layer.other.tolist() == [2, 0, 4, 0]


def test_layerwise_sparse_filter_protects_weights_and_rejects_relayout():
    def load(param, weight):
        param.zero_()
        param.copy_(weight)

    make, shapes = _single(load, shape=(2, 3))
    model = make()
    model.layer.weight.fill_(7)
    with pytest.raises(RuntimeError, match="missing layerwise reload metadata"):
        plan_module.SparseFilterPlan(model, _metadata(shapes))
    record_metadata_for_reloading(model)
    with pytest.raises(RuntimeError, match="reloads layerwise"):
        plan_loads(model, _metadata(shapes), in_place=True)
    plan_module.SparseFilterPlan(model, _metadata(shapes))
    assert model.layer.weight.eq(7).all()
    model.layer.weight.data = model.layer.weight.data.t()
    with pytest.raises(RuntimeError, match="changed the layout"):
        plan_module.SparseFilterPlan(model, _metadata(shapes))


def test_layerwise_sparse_filter_requires_recorded_parameters():
    make, shapes = _single(None)
    model = make()
    record_metadata_for_reloading(model)
    model.layer.extra = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
    with pytest.raises(RuntimeError, match="missing layerwise reload metadata"):
        plan_module.SparseFilterPlan(model, _metadata(shapes))


def test_layerwise_sparse_filter_checks_persistent_buffers():
    make, shapes = _single(None)
    model = make()
    model.layer.register_buffer("scale", torch.ones(2, 3))
    record_metadata_for_reloading(model)
    model.layer.register_buffer("cache", torch.zeros(1), persistent=False)
    plan_module.SparseFilterPlan(model, _metadata(shapes))
    model.layer.register_buffer("extra", model.layer.scale)
    with pytest.raises(RuntimeError, match="missing layerwise reload metadata"):
        plan_module.SparseFilterPlan(model, _metadata(shapes))
    del model.layer.extra
    model.layer.scale = model.layer.scale.t()
    with pytest.raises(RuntimeError, match="changed the layout"):
        plan_module.SparseFilterPlan(model, _metadata(shapes))


def test_layerwise_sparse_filter_respects_reload_refusal():
    from vllm.model_executor.model_loader.reload.types import WeightReloadValidator

    class Refused(torch.nn.Module, WeightReloadValidator):
        def validate_weight_reload(self):
            raise RuntimeError("cannot refresh derived weights")

    make, shapes = _single(None)
    model = make()
    model.child = Refused()
    record_metadata_for_reloading(model)
    with pytest.raises(RuntimeError, match="cannot refresh derived weights"):
        plan_module.SparseFilterPlan(model, _metadata(shapes))


def test_layerwise_sparse_filter_preserves_untraceable_loader():
    """A transformation requires the native loader and the full source patch."""

    def transform(param, weight):
        param.copy_(weight.flip(0) * 2)

    make, shapes = _single(transform)
    model = make()
    record_metadata_for_reloading(model)
    plan = plan_module.SparseFilterPlan(model, _metadata(shapes))
    patch = CheckpointWeightPatch(
        "layer.weight", (4,), BF16, torch.tensor([5.0], dtype=BF16), torch.tensor([1])
    )
    plan.apply(model, [patch])
    assert model.layer.weight.tolist() == [0, 0, 10, 0]


def test_duplicate_names_are_refused():
    make, shapes = _single(None)
    model = _cold_start(make, _checkpoint(shapes, 0))
    start_reload(model)
    with pytest.raises(ValueError, match="declared twice"):
        plan_loads(model, _metadata(shapes) * 2)


def test_plan_outside_a_direct_reload_is_refused():
    """The plan takes its layout from what `begin_direct_reload` applied."""
    make, shapes = _single(None)
    model = _cold_start(make, _checkpoint(shapes, 0))
    with pytest.raises(RuntimeError, match="between start_reload and finish_reload"):
        plan_loads(model, _metadata(shapes))


def test_eplb_is_refused():
    make, shapes = _single(None)
    model = _cold_start(make, _checkpoint(shapes, 0))
    parallel = SimpleNamespace(enable_eplb=True)
    model.layer.moe_config = SimpleNamespace(moe_parallel_config=parallel)
    start_reload(model)
    with pytest.raises(RuntimeError, match="EPLB"):
        plan_loads(model, _metadata(shapes))


@pytest.mark.parametrize(
    ("shape", "box", "indices", "expected"),
    [
        # Box bounds, not indices, pass the int32 range.
        ((2**29, 4), ((2**29 - 2, 2**29), (0, 4)), [2**31 - 8, 2**31 - 1], [0, 7]),
        ((2**30, 8), ((2**29, 2**29 + 1), (0, 8)), [0, 3], []),
        ((2, 2**31), ((0, 2), (0, 4)), [1, 3], [1, 3]),
    ],
)
def test_sparse_plan_in_tensors_past_the_int32_range(shape, box, indices, expected):
    # A hand-made plan, since planning would allocate the whole tensor.
    dst = torch.zeros([b - a for a, b in box])
    entry = plan_module.Entry("w", shape, torch.float32, (box,), ())
    plan = plan_module.SparsePlan(LoadPlan({"w": entry}, {"w": ((box, dst),)}))
    values = torch.arange(1.0, len(indices) + 1)
    patch = CheckpointWeightPatch(
        "w", shape, torch.float32, values, torch.tensor(indices, dtype=torch.int32)
    )
    plan.apply(torch.nn.Module(), [patch])
    assert dst.flatten().nonzero().flatten().tolist() == expected


@pytest.mark.parametrize(
    ("case", "refusal"),
    [
        ("layout_changed", "changed the layout"),
        ("moe_oot", "repacks weights"),
        ("moe_tpu", None),
        ("quantized", "quant method"),
    ],
)
@pytest.mark.parametrize("layerwise", [False, True])
def test_check_sparse_plannable(case, refusal, layerwise):
    from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
        UnquantizedMoeBackend,
    )
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
        UnquantizedFusedMoEMethod,
    )
    from vllm.model_executor.model_loader.reload import check_sparse_plannable
    from vllm.model_executor.model_loader.reload.direct import (
        record_checkpoint_layout,
    )

    model = torch.nn.Module()
    model.w = torch.nn.Parameter(torch.zeros(2, 3), requires_grad=False)
    if layerwise:
        record_metadata_for_reloading(model)
    else:
        record_checkpoint_layout(model)
    if case == "layout_changed":
        model.w.data = model.w.data.t()
    elif case.startswith("moe_"):
        method = object.__new__(UnquantizedFusedMoEMethod)
        torch.nn.Module.__init__(method)
        method.unquantized_backend = UnquantizedMoeBackend[case[4:].upper()]
        model.quant_method = method
    else:
        model.quant_method = _PwalMethod(lambda layer: None)
    if refusal is None:
        check_sparse_plannable(model, allow_layerwise=layerwise)
    else:
        with pytest.raises(RuntimeError, match=refusal):
            check_sparse_plannable(model, allow_layerwise=layerwise)


@pytest.mark.parametrize("in_place", [False, True])
@pytest.mark.parametrize(
    "loader,direct",
    [
        (lambda p, w: (p.copy_(w), p.copy_(-torch.exp(p.float()))), False),
        (lambda p, w: (p.zero_(), p[:2].copy_(w[:2])), True),  # as InklingGate
    ],
    ids=["transform", "zero-then-copy"],
)
def test_planning_preserves_unpatched_parameter(loader, direct, in_place):
    """Planning writes nothing into a checkpoint tensor: a loader that
    transforms its destination falls back, and a constant fill is skipped."""
    make, shapes = _single(loader)
    model = _cold_start(make, {"layer.weight": torch.ones(4, dtype=BF16)})
    if not in_place:
        start_reload(model)
    before = model.layer.weight.clone()
    plan = plan_loads(model, _metadata(shapes), in_place=in_place)
    assert (plan.get_dest("layer.weight") is not None) == direct
    assert torch.equal(model.layer.weight, before)


def _sparse_toy():
    model = _toy_model()
    del model.proj.quant_method  # sparse plans refuse post-load relayouts
    model.scalar = _Layer()
    model.scalar.weight = _param(dtype=torch.float32)
    return model


@pytest.mark.parametrize("chunk", [1, 3, plan_module._SCATTER_CHUNK])
@pytest.mark.parametrize("tp_rank", [0, 1])
def test_sparse_plan_equals_cold_start(
    default_vllm_config, monkeypatch, tp_rank, chunk
):
    """Two rounds of random sparse patches (every name twice, unsorted, some
    empty) through one in-place plan leave every tensor as a cold start on
    the patched checkpoint."""
    from vllm.model_executor import parameter
    from vllm.model_executor.layers import linear

    for module in (linear, parameter):
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: tp_rank)
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(plan_module, "_SCATTER_CHUNK", chunk)
    gen = torch.Generator().manual_seed(tp_rank)
    toy_shapes = {**_TOY_SHAPES, "scalar.weight": ((), torch.float32)}
    for make, shapes in [
        (_linear_model(), _LINEAR_SHAPES),
        (_linear_model(padding_size=3), _LINEAR_SHAPES),  # fill_on_reload padding
        (_experts_model(tp_rank, 2, 0, 1), _EXPERT_SHAPES),  # unneeded experts
        (_experts_model(0, 1, tp_rank, 2), _EXPERT_SHAPES),
        (_sparse_toy, toy_shapes),  # transpose, cast, tied, 0-D, a fallback
    ]:
        weights = _checkpoint(shapes, seed=0)
        model = _cold_start(make, weights)
        load_plan = plan_loads(model, _metadata(shapes), in_place=True)
        assert load_plan.get_dest(next(iter(shapes)))  # patched directly
        plan = plan_module.SparsePlan(load_plan)
        for _ in range(2):  # the second round reuses the plan
            patches = []
            for i, name in enumerate([*shapes, *shapes]):
                (shape, dtype), flat = shapes[name], weights[name].view(-1)
                n = int(torch.randint(flat.numel() + 1, (), generator=gen)) if i else 0
                idx = torch.randperm(flat.numel(), generator=gen)[:n].int()
                values = torch.randn(n, generator=gen).to(dtype)
                flat[idx.long()] = values
                patches.append(CheckpointWeightPatch(name, shape, dtype, values, idx))
            plan.apply(model, patches)
            expected = _state(_cold_start(make, weights))
            for name, (*_, data, _) in _state(model).items():
                assert torch.equal(
                    data.reshape(-1).view(U8), expected[name][3].reshape(-1).view(U8)
                ), name
