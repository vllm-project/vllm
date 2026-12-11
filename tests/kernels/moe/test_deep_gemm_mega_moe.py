# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepGEMM MegaMoE experts: kernel-layout weight loading, shared-expert fusion,
input staging, and numerics against a dequantized reference for every routed
format, activation and shared-expert fusion in the feature matrix."""

import importlib
import inspect
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm.config.load import LoadConfig
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    MEGA_MOE_BF16,
    MEGA_MOE_FP8_BLOCK_SM90,
    MEGA_MOE_MXFP4,
    MEGA_MOE_MXFP4_SM90,
    MEGA_MOE_MXFP8,
    MEGA_MOE_NVFP4,
    MEGA_MOE_WEIGHT_FORMATS,
    DeepGemmMegaMoEExperts,
    MegaMoEActivation,
    MegaMoEWeightSpec,
)
from vllm.model_executor.layers.fused_moe.prepare_megamoe import (
    prepare_megamoe_inputs,
    prepare_megamoe_nvfp4_inputs,
)
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    bind_routed_experts_capturer,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp8Dynamic,
    kNvfp4DynamicToken,
)
from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader
from vllm.model_executor.model_loader.reload import (
    finalize_layerwise_reload,
    initialize_layerwise_reload,
    record_metadata_for_reloading,
)
from vllm.model_executor.model_loader.weight_utils import finalize_model_weights
from vllm.models.ergo.nvidia.mega_moe import ErgoMegaMoEExperts
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import _import_deep_gemm, is_deep_gemm_supported

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="DeepGEMM MegaMoE requires CUDA"
)
is_sm90 = current_platform.is_device_capability(90)
is_sm100 = current_platform.is_device_capability_family(100)
has_sm90_mega_moe = (
    is_sm90
    and is_deep_gemm_supported()
    and hasattr(_import_deep_gemm(), "transform_fp4_sf_for_sm90_mega_moe")
)


def _has_sm90_relu2_mega_moe() -> bool:
    if not has_sm90_mega_moe:
        return False
    dg = _import_deep_gemm()
    try:
        return (
            "post_expert_norm_scales"
            in inspect.signature(dg._C.sm90_fp8_fp4_mega_moe).parameters
        )
    except (AttributeError, TypeError, ValueError):
        return False


has_sm90_relu2_mega_moe = _has_sm90_relu2_mega_moe()
requires_sm90_mega_moe_on_sm90 = pytest.mark.skipif(
    is_sm90 and not has_sm90_mega_moe,
    reason="The installed DeepGEMM has no SM90 MegaMoE kernel",
)
requires_sm100 = pytest.mark.skipif(
    not is_sm100, reason="NVFP4 MegaMoE input staging only feeds the SM100 kernel"
)
requires_sm90_or_sm100 = pytest.mark.skipif(
    not (is_sm90 or is_sm100),
    reason="MegaMoE input staging only feeds the SM90 and SM100 kernels",
)
# Hidden-state quantizations of the SM100 and SM90 fp8_fp4_mega_moe kernels.
FP8_HIDDEN_QUANTS = pytest.mark.parametrize(
    "hidden_quant",
    [kMxfp8Dynamic, MEGA_MOE_MXFP4_SM90.hidden_quant],
    ids=["mxfp8", "fp8_128_fp32"],
)


@pytest.fixture(autouse=True)
def skip_mega_moe_support_check(monkeypatch):
    """Skip the MegaMoE support check; kernels are gated per test."""
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe."
        "check_deep_gemm_mega_moe_supported",
        lambda *args: None,
    )


def _make_experts(**kwargs) -> DeepGemmMegaMoEExperts:
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    kwargs.setdefault("activation", MegaMoEActivation())
    kwargs.setdefault("weight_format", MEGA_MOE_MXFP4)
    return DeepGemmMegaMoEExperts(vllm_config, **kwargs)


def test_deep_gemm_mega_moe_capture_precedes_eplb(monkeypatch):
    """Routed-experts capture sees logical ids; staging maps them with EPLB."""
    experts = DeepGemmMegaMoEExperts.__new__(DeepGemmMegaMoEExperts)
    torch.nn.Module.__init__(experts)
    monkeypatch.setattr(experts, "_synchronize_first_launch", lambda: None)
    experts.prefix = "model.layers.3.ffn.experts"
    experts.max_num_tokens = 4
    experts.num_shared_experts = 0
    experts.shared_spec = None
    experts.weight_format = MEGA_MOE_MXFP4
    experts._kernel_kwargs = {}
    experts._block_m_from_mean_tokens = False
    monkeypatch.setattr(
        experts,
        "get_symm_buffer",
        lambda: SimpleNamespace(
            x=torch.empty(4, 8),
            x_sf=torch.empty(4, 1),
            topk_idx=torch.empty(4, 2),
            topk_weights=torch.empty(4, 2),
        ),
    )
    experts.capture_fn = None
    experts.eplb_state = SimpleNamespace(
        logical_to_physical_map=torch.empty(1),
        expert_load_view=torch.empty(1),
        logical_replica_count=torch.empty(1),
        should_record_tensor=torch.empty(1),
        num_unpadded_tokens_tensors=None,
    )

    topk_ids = torch.tensor([[1, 2], [3, 4]])
    captured: list[tuple[int, torch.Tensor]] = []
    bind_routed_experts_capturer(
        SimpleNamespace(modules=lambda: [experts]),
        SimpleNamespace(capture=lambda layer_id, ids: captured.append((layer_id, ids))),
    )

    class StagingReached(Exception):
        pass

    def stage(hidden_states, topk_weights, ids, *args, eplb_state, **kwargs):
        assert captured == [(3, topk_ids)]
        assert ids is topk_ids
        assert eplb_state is experts.eplb_state
        raise StagingReached

    monkeypatch.setattr(
        f"{DeepGemmMegaMoEExperts.__module__}.prepare_megamoe_inputs", stage
    )

    with pytest.raises(StagingReached):
        experts(torch.empty(2, 8), torch.empty(2, 2), topk_ids)


@requires_sm90_mega_moe_on_sm90
def test_deep_gemm_mega_moe_weight_loader_uses_ep_expert_ownership():
    experts = _make_experts(
        num_experts=4,
        num_local_experts=2,
        experts_start_idx=2,
        top_k=2,
        hidden_size=128,
        intermediate_size=128,
    )

    nonlocal_weight = torch.ones(128, 64, dtype=torch.uint8)
    assert (
        experts.weight_loader(
            experts.w13_weight,
            nonlocal_weight,
            "experts.w13_weight",
            shard_id="w1",
            expert_id=1,
            return_success=True,
        )
        is False
    )

    # Bytes of two equal positive FP4 codes are the same in every kernel layout.
    w1 = torch.full((128, 64), 0x33, dtype=torch.uint8)
    w3 = torch.full((128, 64), 0x77, dtype=torch.uint8)
    w2 = torch.full((128, 64), 0x11, dtype=torch.uint8)

    assert experts.weight_loader(
        experts.w13_weight,
        w1,
        "experts.w13_weight",
        shard_id="w1",
        expert_id=2,
        return_success=True,
    )
    assert experts.weight_loader(
        experts.w13_weight,
        w3,
        "experts.w13_weight",
        shard_id="w3",
        expert_id=2,
        return_success=True,
    )
    assert experts.weight_loader(
        experts.w2_weight,
        w2,
        "experts.w2_weight",
        shard_id="w2",
        expert_id=2,
        return_success=True,
    )

    interleaved = experts.w13_weight[0].view(torch.uint8).view(16, 2, 8, 64)
    assert torch.equal(interleaved[:, 0], w1.view(16, 8, 64))
    assert torch.equal(interleaved[:, 1], w3.view(16, 8, 64))
    assert torch.equal(experts.w2_weight[0].view(torch.uint8), w2)
    assert torch.count_nonzero(experts.w13_weight[1]) == 0


def _reference_mega_moe_layout(w13, s13, w2, s2):
    """CPU copy of DeepGEMM's transform_weights_for_mega_moe on packed scales."""

    def interleave(t):
        g, n, k = t.shape
        halves = t.view(g, 2, n // 16, 8, k)
        return torch.stack([halves[:, 0], halves[:, 1]], dim=2).reshape(g, n, k)

    def utccp(sf):
        g, mn, k = sf.shape
        return sf.reshape(g, -1, 4, 32, k).transpose(2, 3).reshape(g, mn, k)

    return (
        interleave(w13),
        utccp(interleave(s13.view(torch.int32))),
        w2,
        utccp(s2.view(torch.int32)),
    )


def _make_mega_moe_experts(
    num_local_experts, num_logical_experts, weight_format=MEGA_MOE_MXFP4
):
    return _make_experts(
        num_experts=num_local_experts,
        num_local_experts=num_local_experts,
        experts_start_idx=0,
        top_k=1,
        hidden_size=256,
        intermediate_size=384,
        num_logical_experts=num_logical_experts,
        weight_format=weight_format,
    )


def _mega_moe_checkpoint(experts, num_logical_experts, seed):
    """A random checkpoint, stacked by logical expert, and its shards:
    `(param name, tensor, shard id, expert id)` as model loaders pass them."""
    hidden, inter = experts.hidden_size, experts.intermediate_size
    routed = experts.weight_format.routed
    group = routed.scale_group_k
    shapes = {
        "w13_weight": (num_logical_experts, 2 * inter, hidden // 2),
        "w13_weight_scale": (num_logical_experts, 2 * inter, hidden // group),
        "w2_weight": (num_logical_experts, hidden, inter // 2),
        "w2_weight_scale": (num_logical_experts, hidden, inter // group),
    }
    generator = torch.Generator().manual_seed(seed)
    # Scale exponents within the per-row span the SM90 kernel supports.
    ckpt = {
        name: torch.randint(
            *((118, 130) if name.endswith("scale") else (0, 256)),
            shape,
            dtype=torch.uint8,
            generator=generator,
        )
        for name, shape in shapes.items()
    }
    if routed.has_global_scale:
        for name in ("w13_weight_scale_2", "w2_weight_scale_2", "w2_input_scale"):
            ckpt[name] = torch.rand(num_logical_experts, generator=generator) + 0.5
    shards = []
    for expert_id in range(num_logical_experts):
        for name, tensor in ckpt.items():
            if name.endswith("weight_scale"):
                tensor = tensor.view(routed.scale_dtype)
            if name.startswith("w2_"):
                shards.append((name, tensor[expert_id], "w2", expert_id))
            elif tensor.dim() == 1:
                # w1 and w3 share one global scale.
                shards.append((name, tensor[expert_id], "w1", expert_id))
                shards.append((name, tensor[expert_id], "w3", expert_id))
            else:
                shards.append((name, tensor[expert_id, :inter], "w1", expert_id))
                shards.append((name, tensor[expert_id, inter:], "w3", expert_id))
    return ckpt, shards


def _load_mega_moe_checkpoint_shuffled(experts, num_logical_experts, seed):
    """Load a random checkpoint, one shard per `weight_loader` call in a
    shuffled order, then run post-load processing."""
    ckpt, shards = _mega_moe_checkpoint(experts, num_logical_experts, seed)
    generator = torch.Generator().manual_seed(seed)
    for i in torch.randperm(len(shards), generator=generator).tolist():
        name, loaded_weight, shard_id, expert_id = shards[i]
        # Through the parameter, as model loaders do (reload wraps it).
        param = getattr(experts, name)
        assert param.weight_loader(
            param,
            loaded_weight,
            f"experts.{name}",
            shard_id=shard_id,
            expert_id=expert_id,
            return_success=True,
        )
    experts.process_weights_after_loading()
    return ckpt


def _expected_mega_moe_layout(ckpt, num_local_experts, num_logical_experts):
    physical = torch.arange(num_local_experts) % num_logical_experts
    names = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
    ckpt = {name: ckpt[name][physical] for name in names}
    expected = _reference_mega_moe_layout(*ckpt.values())
    is_mxfp4 = ckpt["w13_weight_scale"].shape[-1] * 32 == ckpt["w2_weight"].shape[1]
    if is_sm90 and is_mxfp4:
        # SM90 also relays out the FP4 codes and repacks the scales per row.
        deep_gemm = _import_deep_gemm()
        w13, s13, w2, s2 = (t.cuda() for t in ckpt.values())
        transformed = deep_gemm.transform_weights_for_mega_moe(
            (w13.view(torch.int8), s13.view(torch.int32)),
            (w2.view(torch.int8), s2.view(torch.int32)),
        )
        return tuple(t.cpu() for pair in transformed for t in pair)
    if is_sm100 and is_deep_gemm_supported():
        deep_gemm = _import_deep_gemm()
        w13, s13, w2, s2 = (t.cuda() for t in ckpt.values())
        hidden, inter = w2.shape[1], w2.shape[2] * 2
        if s13.shape[-1] * 16 == hidden:
            # NVFP4: E4M3 bytes packed four per int32, MN-major.
            scales = [
                sf.view(torch.int32).transpose(1, 2).contiguous().transpose(1, 2)
                for sf in (s13, s2)
            ]
        else:
            scales = [
                deep_gemm.transform_sf_into_required_layout(
                    (sf.to(torch.int32) << 23).view(torch.float32),
                    mn,
                    k,
                    (1, 32),
                    num_local_experts,
                )
                for sf, mn, k in ((s13, 2 * inter, hidden), (s2, hidden, inter))
            ]
        (l1, l1_sf), (l2, l2_sf) = deep_gemm.transform_weights_for_mega_moe(
            (w13.view(torch.int8), scales[0]), (w2.view(torch.int8), scales[1])
        )
        for actual, reference in zip((l1, l1_sf, l2, l2_sf), expected):
            assert torch.equal(actual.cpu().view(reference.dtype), reference)
    return expected


def _assert_mega_moe_layout(experts, expected):
    actual = (*experts.l1_weights, *experts.l2_weights)
    for tensor, reference in zip(actual, expected):
        assert torch.equal(tensor.view(reference.dtype), reference)


@requires_sm90_mega_moe_on_sm90
@pytest.mark.parametrize("weight_format", [MEGA_MOE_MXFP4, MEGA_MOE_NVFP4])
def test_deep_gemm_mega_moe_loads_shards_into_kernel_layout(weight_format):
    """Shards in any order, including EPLB replicas, land in DeepGEMM's layout."""
    experts = _make_mega_moe_experts(4, 3, weight_format)
    ckpt = _load_mega_moe_checkpoint_shuffled(experts, 3, seed=0)
    _assert_mega_moe_layout(experts, _expected_mega_moe_layout(ckpt, 4, 3))
    # DeepGEMM's MN-major scale strides.
    group_k = 4 * weight_format.routed.scale_group_k
    assert experts.w13_weight_scale.stride() == (768 * 256 // group_k, 1, 768)
    assert experts.w2_weight_scale.stride() == (256 * 384 // group_k, 1, 256)
    if weight_format.routed.has_global_scale:
        physical = torch.arange(4) % 3
        l1_scale = ckpt["w13_weight_scale_2"][physical]
        assert torch.equal(experts.w13_weight_scale_2, l1_scale.expand(2, 4))
        assert torch.equal(
            experts.w2_weight_scale_2, ckpt["w2_weight_scale_2"][physical]
        )
        assert torch.equal(experts.w2_input_scale, ckpt["w2_input_scale"])
        assert experts.l2_activation_scale == ckpt["w2_input_scale"].max().item()


@requires_sm90_mega_moe_on_sm90
@pytest.mark.parametrize("weight_format", [MEGA_MOE_MXFP4, MEGA_MOE_NVFP4])
def test_deep_gemm_mega_moe_reload_overwrites_kernel_layout_in_place(weight_format):
    """A second load and post-load processing must update the live kernel
    tensors without reallocating."""
    experts = _make_mega_moe_experts(2, 2, weight_format)
    _load_mega_moe_checkpoint_shuffled(experts, 2, seed=0)
    data_ptrs = [t.data_ptr() for t in (*experts.parameters(), *experts.buffers())]
    ckpt = _load_mega_moe_checkpoint_shuffled(experts, 2, seed=1)
    assert [
        t.data_ptr() for t in (*experts.parameters(), *experts.buffers())
    ] == data_ptrs
    _assert_mega_moe_layout(experts, _expected_mega_moe_layout(ckpt, 2, 2))


@requires_sm90_mega_moe_on_sm90
def test_deep_gemm_mega_moe_layerwise_reload():
    """Layerwise reload first loads each real shard into a meta parameter."""
    experts = _make_mega_moe_experts(2, 2)
    _load_mega_moe_checkpoint_shuffled(experts, 2, seed=0)
    record_metadata_for_reloading(experts)
    initialize_layerwise_reload(experts)
    ckpt = _load_mega_moe_checkpoint_shuffled(experts, 2, seed=1)
    finalize_layerwise_reload(experts, model_config=None)
    _assert_mega_moe_layout(experts, _expected_mega_moe_layout(ckpt, 2, 2))


@pytest.mark.skipif(not has_sm90_mega_moe, reason="SM90 repacks MXFP4 scales per row")
def test_deep_gemm_mega_moe_sm90_rejects_scale_rows_beyond_kernel_range():
    """A scale row wider than the SM90 kernel range fails the load, naming the
    shard, and writes nothing."""
    experts = _make_mega_moe_experts(1, 1)
    scale = torch.full((384, 8), 120, dtype=torch.uint8)

    def load():
        experts.weight_loader(
            experts.w13_weight_scale,
            scale,
            "experts.w13_weight_scale",
            shard_id="w3",
            expert_id=0,
        )

    # 11 below the row maximum is the widest row the kernel takes.
    scale[5, 3] = 109
    load()
    loaded = experts.w13_weight_scale.clone()
    scale[5, 3] = 108
    with pytest.raises(ValueError, match=r"expert 0 w3 \(experts.w13_weight_scale\)"):
        load()
    assert torch.equal(experts.w13_weight_scale, loaded)


class _MegaMoEModel(torch.nn.Module):
    """One MegaMoE layer with per-expert checkpoint names,
    `experts.{expert}.{shard}.{param}`, as model loaders map them."""

    def __init__(self, weight_format):
        super().__init__()
        self.experts = _make_mega_moe_experts(4, 3, weight_format)

    def load_weights(self, weights):
        for name, loaded_weight in weights:
            _, expert_id, shard_id, param_name = name.split(".")
            param = getattr(self.experts, param_name)
            param.weight_loader(
                param,
                loaded_weight,
                f"experts.{param_name}",
                shard_id=shard_id,
                expert_id=int(expert_id),
            )


@requires_sm90_mega_moe_on_sm90
@pytest.mark.parametrize(
    "weight_format",
    [
        pytest.param(
            MEGA_MOE_MXFP4,
            marks=pytest.mark.skipif(
                is_sm90, reason="SM90 repacks MXFP4 shards in the loader"
            ),
        ),
        MEGA_MOE_NVFP4,
    ],
)
def test_deep_gemm_mega_moe_load_plan_is_direct_and_matches_cold_start(
    monkeypatch, weight_format
):
    """Every routed-expert name is direct in a load plan, and updates through
    the plan or through `load_weights` in another order end where a cold
    start on the new checkpoint does, at the same addresses."""
    from vllm.distributed.weight_transfer.base import ParamMeta
    from vllm.model_executor.model_loader.reload import (
        finish_reload,
        load_planned,
        plan_loads,
        start_reload,
    )
    from vllm.model_executor.model_loader.utils import process_weights_after_loading

    monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
    model_config = SimpleNamespace(
        word_embeddings_untied_by_checkpoint=False, quantization=None
    )
    device = torch.device("cpu")

    def checkpoint(model, seed):
        _, shards = _mega_moe_checkpoint(model.experts, 3, seed)
        return {f"experts.{e}.{s}.{name}": t for name, t, s, e in shards}

    def cold_start(seed):
        model = _MegaMoEModel(weight_format)
        model.load_weights(checkpoint(model, seed).items())
        process_weights_after_loading(model, model_config, device)
        return model

    def tensors(model):
        return dict((*model.named_parameters(), *model.named_buffers()))

    def assert_matches_cold_start(model, seed):
        fresh = cold_start(seed)
        actual, expected = tensors(model), tensors(fresh)
        assert actual.keys() == expected.keys()
        for name, tensor in actual.items():
            assert torch.equal(tensor, expected[name]), name
            assert tensor.data_ptr() == ptrs[name], f"{name} moved"
        assert model.experts.l2_activation_scale == fresh.experts.l2_activation_scale

    model = cold_start(seed=0)
    ptrs = {name: t.data_ptr() for name, t in tensors(model).items()}
    weights = checkpoint(model, seed=1)
    start_reload(model)
    plan = plan_loads(
        model, [ParamMeta(n, t.dtype, tuple(t.shape)) for n, t in weights.items()]
    )
    assert {n: e.reason for n, e in plan.entries.items() if e.writes is None} == {}
    load_planned(model, plan, weights.items())
    finish_reload(model, model_config, device)
    assert_matches_cold_start(model, seed=1)

    weights = list(checkpoint(model, seed=2).items())
    start_reload(model)
    order = torch.randperm(len(weights), generator=torch.Generator().manual_seed(2))
    model.load_weights(weights[i] for i in order.tolist())
    finish_reload(model, model_config, device)
    assert_matches_cold_start(model, seed=2)


@requires_sm90_mega_moe_on_sm90
@pytest.mark.parametrize("weight_format", [MEGA_MOE_MXFP4, MEGA_MOE_NVFP4])
def test_deep_gemm_mega_moe_layerwise_reload_waits_for_the_last_tensor(
    weight_format,
):
    """Layerwise reload does not process the layer before its last checkpoint
    tensor arrives; an over-count of the byte-copied block scales drops loads."""
    from vllm.model_executor.model_loader.reload import layerwise

    model = torch.nn.Module()
    model.experts = _make_mega_moe_experts(4, 3, weight_format)
    _load_mega_moe_checkpoint_shuffled(model.experts, 3, seed=0)
    layerwise.record_metadata_for_reloading(model)
    layerwise.initialize_layerwise_reload(model)
    # Processing resets the layer's info, after which it cannot load.
    info = layerwise.get_layerwise_info(model.experts)
    ckpt, shards = _mega_moe_checkpoint(model.experts, 3, seed=1)
    # Block scales last: an over-count of them would process the layer early.
    shards.sort(key=lambda shard: shard[0].endswith("weight_scale"))
    for name, loaded_weight, shard_id, expert_id in shards:
        assert info.can_load(), "processed before its last tensor"
        param = getattr(model.experts, name)
        param.weight_loader(
            param,
            loaded_weight,
            f"experts.{name}",
            shard_id=shard_id,
            expert_id=expert_id,
        )
    layerwise.finalize_layerwise_reload(model, SimpleNamespace(quantization=None))
    _assert_mega_moe_layout(model.experts, _expected_mega_moe_layout(ckpt, 4, 3))
    if weight_format.routed.has_global_scale:
        assert model.experts.l2_activation_scale == ckpt["w2_input_scale"].max().item()


def test_deep_gemm_mega_moe_nvfp4_l2_scale_covers_every_expert():
    """Every rank quantizes L2 inputs with the max input scale over all experts,
    including those it does not own, so EPLB can move experts between ranks."""
    experts = _make_experts(
        num_experts=4,
        num_local_experts=2,
        experts_start_idx=2,
        top_k=2,
        hidden_size=128,
        intermediate_size=128,
        weight_format=MEGA_MOE_NVFP4,
    )
    assert experts.l2_activation_scale == 1.0
    for expert_id, scale in enumerate((0.5, 4.0, 1.0, 2.0)):
        assert experts.weight_loader(
            experts.w2_input_scale,
            torch.tensor(scale),
            "experts.w2_input_scale",
            shard_id="w2",
            expert_id=expert_id,
            return_success=True,
        )
    experts.process_weights_after_loading()
    assert experts.l2_activation_scale == 4.0
    assert experts.w2_input_scale.tolist() == [0.5, 4.0, 1.0, 2.0]
    # A reload replaces the expert's scale rather than keeping the old max.
    experts.weight_loader(
        experts.w2_input_scale,
        torch.tensor(0.25),
        "experts.w2_input_scale",
        shard_id="w2",
        expert_id=1,
    )
    experts.process_weights_after_loading()
    assert experts.l2_activation_scale == 2.0
    # w2_input_scale is not moved; both w13_weight_scale_2 rows are.
    assert len(experts.get_expert_weights()) == 7
    # A dummy load with a fixed scale starts from it, so graphs capture it.
    fixed = _make_experts(
        num_experts=4,
        num_local_experts=2,
        experts_start_idx=0,
        top_k=2,
        hidden_size=128,
        intermediate_size=128,
        weight_format=MEGA_MOE_NVFP4,
        l2_input_scale=1 / 16,
    )
    DummyModelLoader(LoadConfig()).load_weights(fixed, None)
    fixed.process_weights_after_loading()
    assert fixed.l2_activation_scale == 1 / 16


def test_deep_gemm_mega_moe_nvfp4_eplb_views_move_whole_experts():
    """Swapping two local experts through the EPLB views swaps every expert
    tensor the kernel reads, including both w13_weight_scale_2 rows."""
    experts = _make_mega_moe_experts(2, 2, MEGA_MOE_NVFP4)
    _load_mega_moe_checkpoint_shuffled(experts, 2, seed=0)
    for row, scale in enumerate(experts.w13_weight_scale_2):
        scale.copy_(torch.tensor([1.0, 2.0]) + 10 * row)
    before = {n: p.clone() for n, p in experts.named_parameters()}
    for view in experts.get_expert_weights():
        assert view.shape[0] == 2
        view.copy_(view.flip(0))
    for name, param in experts.named_parameters():
        if name == "w2_input_scale":  # per logical expert, not moved
            assert torch.equal(param, before[name])
        elif name == "w13_weight_scale_2":
            assert torch.equal(param, before[name].flip(1))
        else:
            assert torch.equal(param, before[name].flip(0)), name


def test_deep_gemm_mega_moe_nvfp4_rejects_mismatched_l1_scales():
    """The kernel takes one L1 alpha per expert, so w1 and w3 must agree."""
    experts = _make_mega_moe_experts(1, 1, MEGA_MOE_NVFP4)

    def load(shard_id, scale):
        experts.weight_loader(
            experts.w13_weight_scale_2,
            torch.tensor(scale),
            "experts.w13_weight_scale_2",
            shard_id=shard_id,
            expert_id=0,
        )

    load("w1", 0.5)
    load("w3", 0.5)
    experts.process_weights_after_loading()
    # Checked once all tensors are loaded, so the order does not matter.
    load("w3", 2.0)
    load("w1", 2.0)
    experts.process_weights_after_loading()
    load("w1", 1.0)
    load("w3", 4.0)
    # Each lands in its own row; row 0 (w1) is the kernel's L1 alpha.
    assert experts.w13_weight_scale_2[:, 0].tolist() == [1.0, 4.0]
    with pytest.raises(ValueError, match=r"w1 weight_scale_2 1\.0 != w3 .* 4\.0"):
        experts.process_weights_after_loading()


def test_deep_gemm_mega_moe_nvfp4_skips_post_load_processing_on_meta():
    """A layer still on meta (weight cache) skips post-load processing."""
    experts = _make_mega_moe_experts(1, 1, MEGA_MOE_NVFP4).to("meta")
    experts.process_weights_after_loading()
    assert experts.l2_activation_scale == 1.0


@pytest.mark.parametrize("intermediate_size", [512, 2304])
def test_deep_gemm_mega_moe_preserves_checkpoint_dimensions(intermediate_size):
    """Keep native widths so V4.1 routed and shared experts can fuse."""
    experts = _make_experts(
        num_experts=2,
        num_local_experts=2,
        experts_start_idx=0,
        top_k=1,
        hidden_size=128,
        intermediate_size=intermediate_size,
    )

    assert experts.intermediate_size == intermediate_size
    assert experts.w13_weight.shape == (2, 2 * intermediate_size, 64)
    assert experts.w13_weight_scale.shape == (2, 2 * intermediate_size, 1)
    assert experts.w2_weight.shape == (2, 128, intermediate_size // 2)
    assert experts.w2_weight_scale.shape == (2, 128, intermediate_size // 128)
    transformed = (*experts.l1_weights, *experts.l2_weights)
    for actual, param in zip(transformed, experts.parameters()):
        assert actual.data_ptr() == param.data_ptr()


def _shared_mlp(
    hidden_size,
    shared_size,
    weight_dtype=torch.float8_e4m3fn,
    scale_dtype=torch.float8_e8m0fnu,
    scale_block=(1, 32),
):
    def linear(n, k):
        scale = None
        if scale_dtype is not None:
            scale = torch.empty(n // scale_block[0], k // scale_block[1]).to(
                scale_dtype
            )
        return SimpleNamespace(
            weight=torch.empty(n, k, dtype=weight_dtype), weight_scale_inv=scale
        )

    return SimpleNamespace(
        gate_up_proj=linear(2 * shared_size, hidden_size),
        down_proj=linear(hidden_size, shared_size),
    )


def test_deep_gemm_mega_moe_loads_shared_experts_into_kernel_layout(monkeypatch):
    """Shared expert shards land directly in the MegaMoE kernel layout."""
    monkeypatch.setattr(
        DeepGemmMegaMoEExperts, "_kernel_fuses_shared_experts", lambda self, spec: True
    )
    experts = _make_experts(
        num_experts=2,
        num_local_experts=2,
        experts_start_idx=0,
        top_k=1,
        hidden_size=256,
        intermediate_size=384,
        shared_experts=_shared_mlp(256, 384),
    )
    assert experts.has_fused_shared_experts
    hidden, inter = 256, 384
    generator = torch.Generator().manual_seed(42)

    def rand(*shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8, generator=generator)

    w1, w3, w2 = rand(inter, hidden), rand(inter, hidden), rand(hidden, inter)
    s1, s3, s2 = (
        rand(inter, hidden // 32),
        rand(inter, hidden // 32),
        rand(hidden, inter // 32),
    )
    fp8, e8m0 = torch.float8_e4m3fn, torch.float8_e8m0fnu
    # The down shard arrives as `.w2.` (MTP, DSpark) or `.down_proj.` (mapped).
    for name, data in [
        ("shared_experts.w1.weight", w1.view(fp8)),
        ("shared_experts.w3.weight", w3.view(fp8)),
        ("shared_experts.down_proj.weight", w2.view(fp8)),
        ("shared_experts.w1.weight_scale", s1.view(e8m0)),
        ("shared_experts.w3.weight_scale", s3.view(e8m0)),
        ("shared_experts.w2.weight_scale", s2.view(e8m0)),
    ]:
        loaded = experts.load_shared_expert_weight(f"ffn.{name}", data)
        # Weight tracking checks this name against the registered parameters.
        assert loaded in {f"ffn.experts.{n}" for n, _ in experts.named_parameters()}

    def l1_halves():
        return experts.shared_l1_weight.view(torch.uint8).view(-1, 2, 8, hidden)

    # Every tensor matches DeepGEMM's batched transform of the checkpoint.
    expected = _reference_mega_moe_layout(
        *(t.unsqueeze(0) for t in (torch.cat([w1, w3]), torch.cat([s1, s3]), w2, s2))
    )
    actual = (
        experts.shared_l1_weight,
        experts.shared_l1_weight_scale,
        experts.shared_l2_weight,
        experts.shared_l2_weight_scale,
    )
    for tensor, reference in zip(actual, expected):
        assert torch.equal(tensor.view(reference.dtype), reference[0])
    # A reload of one shard overwrites in place and leaves the other half alone.
    ptr = experts.shared_l1_weight.data_ptr()
    w1b = rand(inter, hidden)
    experts.load_shared_expert_weight("shared_experts.w1.weight", w1b.view(fp8))
    assert experts.shared_l1_weight.data_ptr() == ptr
    assert torch.equal(l1_halves()[:, 0], w1b.view(-1, 8, hidden))
    assert torch.equal(l1_halves()[:, 1], w3.view(-1, 8, hidden))
    with pytest.raises(ValueError):
        experts.load_shared_expert_weight("shared_experts.gate_up_proj.weight", w1)


@pytest.mark.skipif(
    not is_deep_gemm_supported()
    or not hasattr(_import_deep_gemm(), "requantize_fp8_weights_for_sm90_mega_moe"),
    reason="The installed DeepGEMM has no SM90 MegaMoE requantization",
)
def test_deep_gemm_mega_moe_sm90_requantizes_reloaded_shared_shards(monkeypatch):
    """SM90 requantizes the shared shards a load wrote and refuses a weight or a
    scale that arrived alone."""
    monkeypatch.setattr(
        DeepGemmMegaMoEExperts, "_kernel_fuses_shared_experts", lambda self, spec: True
    )
    hidden, inter = 256, 384
    experts = _make_experts(
        num_experts=2,
        num_local_experts=2,
        experts_start_idx=0,
        top_k=1,
        hidden_size=hidden,
        intermediate_size=inter,
        shared_experts=_shared_mlp(hidden, inter),
    )
    experts.weight_format = MEGA_MOE_MXFP4_SM90
    generator = torch.Generator().manual_seed(0)

    def rand(low, high, *shape):
        return torch.randint(low, high, shape, dtype=torch.uint8, generator=generator)

    def checkpoint(n, k):
        # Finite E4M3 codes of both signs; scales that differ within 128 K.
        weight = rand(0, 0x7F, n, k) | (rand(0, 2, n, k) << 7)
        scale = rand(120, 124, n, k // 32)
        return weight.view(torch.float8_e4m3fn), scale.view(torch.float8_e8m0fnu)

    shards = {
        "w1": checkpoint(inter, hidden),
        "w3": checkpoint(inter, hidden),
        "w2": checkpoint(hidden, inter),
    }

    def load(*names):
        for name in names:
            shard, _, kind = name.partition(".")
            tensor = shards[shard][kind == "weight_scale"]
            experts.load_shared_expert_weight(f"shared_experts.{name}", tensor)
        finalize_model_weights(experts)
        return [
            param.data.contiguous().view(torch.uint8).clone()
            for name, param in experts.named_parameters()
            if name.startswith("shared_")
        ]

    everything = [f"{s}.{kind}" for s in shards for kind in ("weight", "weight_scale")]
    clean = load(*everything)
    # One exponent per (row, 128 K): the four bytes of every scale word agree.
    for scale in (experts.shared_l1_weight_scale, experts.shared_l2_weight_scale):
        exponents = scale.contiguous().view(torch.uint8).view(-1, 4)
        assert torch.equal(exponents, exponents[:, :1].expand(-1, 4))

    # Reloading one shard, or everything in another order, lands on the same bytes.
    assert all(map(torch.equal, load("w1.weight", "w1.weight_scale"), clean))
    assert all(map(torch.equal, load("w2.weight_scale", "w2.weight"), clean))
    assert all(map(torch.equal, load(*reversed(everything)), clean))
    # A weight or a scale alone would stay raw under requantized partners.
    for name in ("w3.weight", "w1.weight_scale", "w2.weight"):
        with pytest.raises(ValueError, match=name.partition(".")[0]):
            load(name)
        assert all(map(torch.equal, load(*everything), clean))


def _fake_deep_gemm(with_shared: bool):
    def old_buffer(group): ...

    def old_kernel(y): ...

    def new_buffer(group, num_shared_experts=0, shared_dtype=None): ...

    def new_kernel(y, shared_l1_weights=None, shared_l2_weights=None): ...

    kernel = new_kernel if with_shared else old_kernel
    buffer = new_buffer if with_shared else old_buffer
    return SimpleNamespace(
        get_symm_buffer_for_mega_moe=buffer,
        NVFP4SymmBuffer=buffer,
        fp8_fp4_mega_moe=kernel,
        bf16_mega_moe=kernel,
        nvfp4_mega_moe=kernel,
        get_block_m_for_mega_moe=lambda *args: 0,
        get_block_m_for_nvfp4_mega_moe=lambda *args: 0,
    )


@pytest.mark.parametrize(
    "weight_format,weight_dtype,scale_dtype,scale_block,shared_size,api,fused",
    [
        (
            MEGA_MOE_MXFP4,
            torch.float8_e4m3fn,
            torch.float8_e8m0fnu,
            (128, 128),
            128,
            True,
            True,
        ),
        (MEGA_MOE_MXFP4, torch.float8_e4m3fn, torch.uint8, (1, 32), 256, True, True),
        (
            MEGA_MOE_MXFP4,
            torch.float8_e4m3fn,
            torch.float8_e8m0fnu,
            (128, 128),
            128,
            False,
            False,
        ),
        (MEGA_MOE_MXFP4, torch.bfloat16, None, None, 128, True, False),
        (
            MEGA_MOE_MXFP4,
            torch.float8_e4m3fn,
            torch.float32,
            (128, 128),
            128,
            True,
            False,
        ),
        (MEGA_MOE_MXFP4, torch.float8_e4m3fn, torch.uint8, (1, 16), 128, True, False),
        # A TP-sharded shared MLP is not a whole multiple of the routed expert.
        (MEGA_MOE_MXFP4, torch.float8_e4m3fn, torch.uint8, (1, 32), 64, True, False),
        (MEGA_MOE_BF16, torch.bfloat16, None, None, 128, True, True),
        (MEGA_MOE_BF16, torch.float8_e4m3fn, torch.uint8, (1, 32), 128, True, False),
        (MEGA_MOE_NVFP4, torch.float8_e4m3fn, torch.uint8, (1, 32), 256, True, True),
        (MEGA_MOE_NVFP4, torch.bfloat16, None, None, 128, True, True),
        (MEGA_MOE_NVFP4, torch.bfloat16, None, None, 128, False, False),
        # NVFP4-style E4M3 block scales are not MXFP8.
        (
            MEGA_MOE_NVFP4,
            torch.float8_e4m3fn,
            torch.float8_e4m3fn,
            (1, 16),
            128,
            True,
            False,
        ),
    ],
)
def test_deep_gemm_mega_moe_decides_shared_fusion_at_construction(
    monkeypatch,
    weight_format,
    weight_dtype,
    scale_dtype,
    scale_block,
    shared_size,
    api,
    fused,
):
    """Fuse only shared experts in the format's shared precision, shaped as whole
    routed experts, and only when the installed kernel takes them."""
    monkeypatch.setattr(
        "vllm.utils.deep_gemm._import_deep_gemm", lambda: _fake_deep_gemm(api)
    )
    experts = _make_experts(
        num_experts=2,
        num_local_experts=2,
        experts_start_idx=0,
        top_k=1,
        hidden_size=256,
        intermediate_size=128,
        weight_format=weight_format,
        shared_experts=_shared_mlp(
            256, shared_size, weight_dtype, scale_dtype, scale_block
        ),
    )

    assert experts.num_shared_experts == (shared_size // 128 if fused else 0)
    assert hasattr(experts, "shared_l1_weight") == fused
    if fused:
        assert experts.shared_spec in weight_format.shared
        assert experts.shared_l1_weight.dtype == weight_dtype


def test_deep_gemm_mega_moe_rejects_unsupported_activation():
    with pytest.raises(NotImplementedError, match="situ"):
        _make_experts(
            num_experts=2,
            num_local_experts=2,
            experts_start_idx=0,
            top_k=1,
            hidden_size=128,
            intermediate_size=128,
            weight_format=MEGA_MOE_BF16,
            activation=MegaMoEActivation("situ"),
        )
    with pytest.raises(ValueError, match="SiTU takes no clamp"):
        MegaMoEActivation("situ", clamp=10.0)


def test_deep_gemm_mega_moe_sm90_relu2_post_expert_norm_guards():
    """SM90 ReLU² and post-expert norm are allowed on MXFP4 only, without fused
    shared experts, and require a finite positive epsilon."""
    common = dict(
        num_experts=2,
        num_local_experts=2,
        experts_start_idx=0,
        top_k=1,
        hidden_size=256,
        intermediate_size=256,
    )
    experts = _make_experts(
        **common,
        weight_format=MEGA_MOE_MXFP4_SM90,
        activation=MegaMoEActivation("relu2"),
        post_expert_norm_eps=1e-12,
        shared_experts=_shared_mlp(256, 256),
    )
    assert not experts.has_fused_shared_experts
    assert experts.post_expert_norm_scale.shape == (2, 256)

    for bad_eps in (0.0, -1e-6, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="post_expert_norm_eps"):
            _make_experts(
                **common,
                weight_format=MEGA_MOE_MXFP4_SM90,
                activation=MegaMoEActivation("relu2"),
                post_expert_norm_eps=bad_eps,
            )

    with pytest.raises(NotImplementedError, match="relu2"):
        _make_experts(
            **common,
            weight_format=MEGA_MOE_FP8_BLOCK_SM90,
            activation=MegaMoEActivation("relu2"),
        )
    with pytest.raises(NotImplementedError, match="post-expert norm"):
        _make_experts(
            **common,
            weight_format=MEGA_MOE_FP8_BLOCK_SM90,
            post_expert_norm_eps=1e-12,
        )

    if is_sm90:
        from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
        from vllm.models.ergo.nvidia.mega_moe import trtllm_max_tokens

        sm90_tep = SimpleNamespace(
            kernel_config=SimpleNamespace(moe_backend="deep_gemm_mega_moe"),
            quant_config=Mxfp4Config(),
            parallel_config=SimpleNamespace(
                enable_eplb=False,
                tensor_parallel_size=4,
                data_parallel_size=1,
                pipeline_parallel_size=1,
            ),
        )
        assert trtllm_max_tokens(sm90_tep) == 0


@pytest.mark.parametrize(
    ("tp_size", "max_batched", "replicated_tokens"),
    [(8, 32, 7), (4, 8, 3)],
)
def test_ergo_mega_moe_sm90_replicated_buffer_sizing(
    dist_init, monkeypatch, tp_size, max_batched, replicated_tokens
):
    """Nonhybrid Ergo runs replicated for T < TP, so its symmetric buffer must
    accommodate min(max_num_batched_tokens, tp_size - 1) rows per rank."""
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
    from vllm.models.common.ops import sequence_parallel as sp_mod
    from vllm.models.ergo.configs import ErgoConfig
    from vllm.models.ergo.nvidia import mega_moe as ergo_mega_moe

    sp_mod.is_sequence_parallel_active.cache_clear()
    monkeypatch.setattr(
        ergo_mega_moe, "get_tensor_model_parallel_world_size", lambda: tp_size
    )
    monkeypatch.setattr(sp_mod, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(
        ergo_mega_moe,
        "get_ep_group",
        lambda: SimpleNamespace(world_size=1, rank_in_group=0),
    )
    monkeypatch.setattr(ergo_mega_moe, "trtllm_max_tokens", lambda vllm_config: 0)
    monkeypatch.setattr(
        ergo_mega_moe.current_platform,
        "is_device_capability",
        lambda cap, **_: cap == 90,
    )
    monkeypatch.setattr(
        ergo_mega_moe,
        "ErgoSharedExpert",
        lambda *a, **k: torch.nn.Identity(),
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe.current_platform."
        "is_device_capability",
        lambda cap, **_: cap == 90,
    )
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_batched),
        compilation_config=SimpleNamespace(static_forward_context={}),
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True,
            enable_elastic_ep=False,
            enable_eplb=False,
            expert_placement_strategy="linear",
            tensor_parallel_size=tp_size,
            data_parallel_size=1,
            pipeline_parallel_size=1,
        ),
        kernel_config=SimpleNamespace(moe_backend="deep_gemm_mega_moe"),
        quant_config=Mxfp4Config(),
    )
    config = ErgoConfig(
        hidden_size=256,
        moe_intermediate_size=256,
        shared_intermediate_size=512,
        num_experts=2,
        num_experts_per_tok=1,
        moe_expert_output_rms_norm=True,
        rms_norm_eps=1e-6,
    )
    try:
        moe = ergo_mega_moe.ErgoMegaMoE(
            vllm_config, config, prefix="model.layers.0.ffn"
        )
        assert not sp_mod.is_sequence_parallel_active(True, replicated_tokens, 1)
        assert moe.experts.max_num_tokens >= replicated_tokens
    finally:
        sp_mod.is_sequence_parallel_active.cache_clear()


class _ErgoSm90Model(torch.nn.Module):
    def __init__(self, hidden: int, inter: int, num_logical: int, num_local: int):
        super().__init__()
        vllm_config = SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_batched_tokens=4),
            compilation_config=SimpleNamespace(static_forward_context={}),
        )
        self.experts = ErgoMegaMoEExperts(
            vllm_config,
            shared_intermediate_size=2 * inter,
            shared_spec=None,
            prequantized=True,
            num_experts=num_local,
            num_local_experts=num_local,
            experts_start_idx=0,
            num_logical_experts=num_logical,
            top_k=1,
            hidden_size=hidden,
            intermediate_size=inter,
            activation=MegaMoEActivation("relu2"),
            weight_format=MEGA_MOE_MXFP4_SM90,
            post_expert_norm_eps=1e-12,
            prefix="model.layers.0.ergo_sm90_clamp",
        )

    def load_weights(self, weights):
        loaded: set[str] = set()
        for name, weight in weights:
            if name == "post_expert_norm_scale":
                param = self.experts.post_expert_norm_scale
                param.weight_loader(param, weight)
                loaded.add("experts.post_expert_norm_scale")
            else:
                loaded.update(
                    f"experts.{n}" for n in self.experts.load_weights([(name, weight)])
                )
        return loaded


def _ergo_sm90_checkpoint(
    hidden: int, inter: int, num_logical: int, seed: int
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    up_w = torch.randint(
        0, 256, (num_logical, inter, hidden // 2), dtype=torch.uint8, generator=g
    )
    up_s = torch.randint(
        118, 126, (num_logical, inter, hidden // 32), dtype=torch.uint8, generator=g
    )
    dn_w = torch.randint(
        0, 256, (num_logical, hidden, inter // 2), dtype=torch.uint8, generator=g
    )
    dn_s = torch.randint(
        118, 126, (num_logical, hidden, inter // 32), dtype=torch.uint8, generator=g
    )
    # Force exponent spans > 11 (clamped), an all-zero row, and an all-zero group.
    up_s[0, 3, 0], up_s[0, 3, 1] = 135, 110
    dn_s[1, 7, 0], dn_s[1, 7, 2] = 132, 112
    dn_w[0, 9].zero_()
    dn_s[0, 9] = 100
    up_w[1, 5, :16].zero_()
    up_s[1, 5, 0] = 80
    norm_s = 1 + 0.1 * torch.randn(num_logical, hidden, generator=g)
    return {
        "up_proj_scale": up_s,
        "up_proj": up_w,
        "down_proj": dn_w,
        "down_proj_scale": dn_s,
        "post_expert_norm_scale": norm_s,
    }


@pytest.mark.skipif(
    not has_sm90_relu2_mega_moe,
    reason="Needs SM90 DeepGEMM with ReLU² and post-expert norm support",
)
def test_ergo_mega_moe_sm90_clamps_fp4_reloads_and_guards(monkeypatch):
    """SM90 Ergo MXFP4 loads clamp out-of-span rows identically to DeepGEMM,
    support direct planned and layerwise reloads in place, tolerate meta
    parameters, and fail if a weight or scale is missing."""
    from vllm.distributed.weight_transfer.base import ParamMeta
    from vllm.model_executor.model_loader.reload import (
        finish_reload,
        load_planned,
        plan_loads,
        start_reload,
    )
    from vllm.model_executor.model_loader.reload.direct import track_loaded_params
    from vllm.model_executor.model_loader.utils import process_weights_after_loading

    hidden, inter, num_logical, num_local = 512, 256, 2, 3
    model_config = SimpleNamespace(
        word_embeddings_untied_by_checkpoint=False, quantization=None
    )
    device = torch.device("cpu")

    def cold_start(
        seed: int, ckpt: dict[str, torch.Tensor] | None = None
    ) -> _ErgoSm90Model:
        model = _ErgoSm90Model(hidden, inter, num_logical, num_local)
        track_loaded_params(model)
        ckpt = (
            _ergo_sm90_checkpoint(hidden, inter, num_logical, seed)
            if ckpt is None
            else ckpt
        )
        loaded = model.load_weights(ckpt.items())
        assert loaded == {
            "experts.w13_weight",
            "experts.w13_weight_scale",
            "experts.w2_weight",
            "experts.w2_weight_scale",
            "experts.post_expert_norm_scale",
        }
        process_weights_after_loading(model, model_config, device)
        return model

    def assert_matches(
        model: _ErgoSm90Model,
        ref: _ErgoSm90Model,
        ptrs: dict,
        names: tuple[str, ...] | None = None,
    ):
        params = dict(model.named_parameters())
        ref_params = dict(ref.named_parameters())
        for name in params if names is None else names:
            assert torch.equal(params[name], ref_params[name]), name
            assert params[name].data_ptr() == ptrs[name], f"{name} moved"

    monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
    model = cold_start(seed=0)
    assert not model.experts.has_fused_shared_experts

    ckpt0 = _ergo_sm90_checkpoint(hidden, inter, num_logical, seed=0)
    deep_gemm = _import_deep_gemm()
    phys = torch.arange(num_local) % num_logical
    (exp_w1, exp_s1), (exp_w2, exp_s2) = deep_gemm.transform_weights_for_mega_moe(
        (
            ckpt0["up_proj"][phys].cuda().view(torch.int8),
            ckpt0["up_proj_scale"][phys].cuda().view(torch.int32),
        ),
        (
            ckpt0["down_proj"][phys].cuda().view(torch.int8),
            ckpt0["down_proj_scale"][phys].cuda().view(torch.int32),
        ),
        activation="relu2",
        arch_major=9,
    )
    for actual, expected in zip(
        (*model.experts.l1_weights, *model.experts.l2_weights),
        (exp_w1, exp_s1, exp_w2, exp_s2),
    ):
        assert torch.equal(actual.cpu(), expected.cpu())

    ptrs = {n: p.data_ptr() for n, p in model.named_parameters()}

    ckpt1 = _ergo_sm90_checkpoint(hidden, inter, num_logical, seed=1)
    start_reload(model)
    plan = plan_loads(
        model, [ParamMeta(n, t.dtype, tuple(t.shape)) for n, t in ckpt1.items()]
    )
    assert {n: e.reason for n, e in plan.entries.items() if e.writes is None} == {}
    load_planned(model, plan, ckpt1.items())
    finish_reload(model, model_config, device)
    assert_matches(model, cold_start(seed=1), ptrs)

    ckpt2 = _ergo_sm90_checkpoint(hidden, inter, num_logical, seed=2)
    start_reload(model)
    model.load_weights(reversed(list(ckpt2.items())))
    finish_reload(model, model_config, device)
    assert_matches(model, cold_start(seed=2), ptrs)

    ref10 = cold_start(seed=10)
    ckpt10 = _ergo_sm90_checkpoint(hidden, inter, num_logical, seed=10)
    start_reload(model)
    load_planned(model, plan, ckpt10.items())
    finish_reload(model, model_config, device)
    assert_matches(model, ref10, ptrs)

    ckpt11 = _ergo_sm90_checkpoint(hidden, inter, num_logical, seed=11)
    ref11 = cold_start(seed=11)
    preserve_w2 = SimpleNamespace(
        **vars(model_config), sleep_preserve_parameter_names=["experts.w2_weight*"]
    )
    start_reload(model)
    load_planned(
        model,
        plan,
        [
            (k, v)
            for k, v in ckpt11.items()
            if k not in ("down_proj", "down_proj_scale")
        ],
    )
    finish_reload(model, preserve_w2, device)
    assert_matches(
        model,
        ref11,
        ptrs,
        (
            "experts.w13_weight",
            "experts.w13_weight_scale",
            "experts.post_expert_norm_scale",
        ),
    )
    assert_matches(model, ref10, ptrs, ("experts.w2_weight", "experts.w2_weight_scale"))

    preserve_half = SimpleNamespace(
        **vars(model_config), sleep_preserve_parameter_names=["experts.w2_weight"]
    )
    start_reload(model)
    load_planned(model, plan, [(k, v) for k, v in ckpt11.items() if k != "down_proj"])
    with pytest.raises(ValueError, match="down_proj"):
        finish_reload(model, preserve_half, device)

    start_reload(model)
    model.load_weights([("up_proj", ckpt1["up_proj"])])
    with pytest.raises(RuntimeError, match="did not load"):
        finish_reload(model, model_config, device)
    start_reload(model)
    load_planned(model, plan, ckpt11.items())
    finish_reload(model, model_config, device)
    assert_matches(model, ref11, ptrs)

    # Halved scale rows expand via `_expand_scale`, exercising mixed direct+fallback.
    ckpt_half = dict(
        ckpt2, up_proj_scale=ckpt2["up_proj_scale"][:, ::2, :].contiguous()
    )
    start_reload(model)
    mixed_plan = plan_loads(
        model, [ParamMeta(n, t.dtype, tuple(t.shape)) for n, t in ckpt_half.items()]
    )
    assert {n for n, e in mixed_plan.entries.items() if e.writes is None} == {
        "up_proj_scale"
    }
    load_planned(model, mixed_plan, ckpt_half.items())
    finish_reload(model, model_config, device)
    assert_matches(model, cold_start(seed=2, ckpt=ckpt_half), ptrs)

    monkeypatch.setenv("VLLM_RELOAD_MODE", "layerwise")
    lw_model = _ErgoSm90Model(hidden, inter, num_logical, num_local)
    record_metadata_for_reloading(lw_model)
    lw_model.load_weights(ckpt0.items())
    process_weights_after_loading(lw_model, model_config, device)
    lw_ptrs = {n: p.data_ptr() for n, p in lw_model.named_parameters()}
    initialize_layerwise_reload(lw_model)
    assert lw_model.experts.w13_weight.is_meta
    ckpt3 = _ergo_sm90_checkpoint(hidden, inter, num_logical, seed=3)
    lw_model.load_weights(ckpt3.items())
    finalize_layerwise_reload(lw_model, model_config=model_config)
    ref3 = cold_start(seed=3)
    assert_matches(lw_model, ref3, lw_ptrs)

    ckpt9 = _ergo_sm90_checkpoint(hidden, inter, num_logical, seed=9)
    ref9 = cold_start(seed=9)
    initialize_layerwise_reload(lw_model)
    lw_model.load_weights(
        [
            ("up_proj", ckpt9["up_proj"]),
            ("up_proj_scale", ckpt9["up_proj_scale"]),
            ("post_expert_norm_scale", ckpt9["post_expert_norm_scale"]),
        ]
    )
    finalize_layerwise_reload(lw_model, model_config=model_config)
    assert_matches(
        lw_model,
        ref9,
        lw_ptrs,
        (
            "experts.w13_weight",
            "experts.w13_weight_scale",
            "experts.post_expert_norm_scale",
        ),
    )
    assert_matches(
        lw_model, ref3, lw_ptrs, ("experts.w2_weight", "experts.w2_weight_scale")
    )

    initialize_layerwise_reload(lw_model)
    lw_model.load_weights(
        [("post_expert_norm_scale", ckpt10["post_expert_norm_scale"])]
    )
    finalize_layerwise_reload(lw_model, model_config=model_config)
    assert_matches(lw_model, ref10, lw_ptrs, ("experts.post_expert_norm_scale",))
    assert_matches(
        lw_model, ref9, lw_ptrs, ("experts.w13_weight", "experts.w13_weight_scale")
    )
    assert_matches(
        lw_model, ref3, lw_ptrs, ("experts.w2_weight", "experts.w2_weight_scale")
    )

    initialize_layerwise_reload(lw_model)
    lw_model.load_weights([("up_proj", ckpt1["up_proj"])])
    with pytest.raises(ValueError, match="up_proj"):
        finalize_layerwise_reload(lw_model, model_config=model_config)
    assert_matches(
        lw_model, ref9, lw_ptrs, ("experts.w13_weight", "experts.w13_weight_scale")
    )
    assert_matches(
        lw_model, ref3, lw_ptrs, ("experts.w2_weight", "experts.w2_weight_scale")
    )

    initialize_layerwise_reload(lw_model)
    lw_model.load_weights(
        [
            ("down_proj", ckpt9["down_proj"]),
            ("down_proj_scale", ckpt9["down_proj_scale"]),
        ]
    )
    finalize_layerwise_reload(lw_model, model_config=model_config)
    assert_matches(lw_model, ref10, lw_ptrs, ("experts.post_expert_norm_scale",))
    assert_matches(
        lw_model,
        ref9,
        lw_ptrs,
        (
            "experts.w13_weight",
            "experts.w13_weight_scale",
            "experts.w2_weight",
            "experts.w2_weight_scale",
        ),
    )

    incomplete = _ErgoSm90Model(hidden, inter, num_logical, num_local)
    list(incomplete.experts.load_weights([("up_proj", ckpt0["up_proj"])]))
    with pytest.raises(ValueError, match="up_proj"):
        incomplete.experts.process_weights_after_loading()

    missing_down = _ErgoSm90Model(hidden, inter, num_logical, num_local)
    missing_down.load_weights(
        [
            ("up_proj", ckpt0["up_proj"]),
            ("up_proj_scale", ckpt0["up_proj_scale"]),
            ("post_expert_norm_scale", ckpt0["post_expert_norm_scale"]),
        ]
    )
    with pytest.raises(ValueError, match="down_proj"):
        process_weights_after_loading(missing_down, model_config, device)

    missing_norm = _ErgoSm90Model(hidden, inter, num_logical, num_local)
    missing_norm.load_weights(
        [(k, v) for k, v in ckpt0.items() if k != "post_expert_norm_scale"]
    )
    before_missing_norm = {
        n: (p.dtype, p.clone()) for n, p in missing_norm.named_parameters()
    }
    with pytest.raises(ValueError, match="post_expert_norm_scale"):
        process_weights_after_loading(missing_norm, model_config, device)
    for n, p in missing_norm.named_parameters():
        exp_dtype, exp_data = before_missing_norm[n]
        assert p.dtype == exp_dtype and torch.equal(p, exp_data), n

    norm_only = _ErgoSm90Model(hidden, inter, num_logical, num_local)
    norm_only.load_weights(
        [("post_expert_norm_scale", ckpt0["post_expert_norm_scale"])]
    )
    with pytest.raises(ValueError, match="down_proj.*up_proj"):
        process_weights_after_loading(norm_only, model_config, device)

    monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
    dummy = _ErgoSm90Model(hidden, inter, num_logical, num_local)
    track_loaded_params(dummy)
    dummy.experts.w13_weight_scale.data.fill_(120)
    dummy.experts.w2_weight_scale.data.fill_(120)
    process_weights_after_loading(dummy, model_config, device)
    assert dummy.experts.w13_weight_scale.dtype == torch.int32
    assert dummy.experts.w2_weight_scale.dtype == torch.int32

    dummy_ptrs = {n: p.data_ptr() for n, p in dummy.named_parameters()}
    start_reload(dummy)
    dummy.load_weights([("up_proj", ckpt11["up_proj"])])
    with pytest.raises(ValueError, match="up_proj"):
        finish_reload(dummy, model_config, device)
    start_reload(dummy)
    dummy_plan = plan_loads(
        dummy, [ParamMeta(n, t.dtype, tuple(t.shape)) for n, t in ckpt11.items()]
    )
    load_planned(dummy, dummy_plan, ckpt11.items())
    finish_reload(dummy, model_config, device)
    assert_matches(dummy, ref11, dummy_ptrs)
    start_reload(dummy)
    dummy.load_weights(
        [("up_proj", ckpt2["up_proj"]), ("up_proj_scale", ckpt2["up_proj_scale"])]
    )
    with pytest.raises(RuntimeError, match="did not load"):
        finish_reload(dummy, model_config, device)

    with torch.device("meta"):
        meta_experts = _ErgoSm90Model(hidden, inter, num_logical, num_local).experts
    assert set(
        meta_experts.load_weights(
            [("up_proj", ckpt0["up_proj"]), ("up_proj_scale", ckpt0["up_proj_scale"])]
        )
    ) == {"w13_weight", "w13_weight_scale"}
    meta_experts.process_weights_after_loading()


@pytest.mark.parametrize("fused", [False, True])
def test_deep_gemm_mega_moe_adds_unfused_shared_expert_once(monkeypatch, fused):
    """The fusion decided at init fixes the launch; forward adds only an
    unfused shared expert, and refuses one the layer already fused."""
    monkeypatch.setattr(
        DeepGemmMegaMoEExperts, "_kernel_fuses_shared_experts", lambda self, spec: True
    )
    launches = []

    def kernel(y, l1, l2, symm_buffer, **kwargs):
        launches.append(kwargs)
        y.fill_(1)

    monkeypatch.setattr(
        "vllm.utils.deep_gemm._import_deep_gemm",
        lambda: SimpleNamespace(
            fp8_fp4_mega_moe=kernel, get_block_m_for_mega_moe=lambda *args: 8
        ),
    )
    module = "vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe"
    monkeypatch.setattr(f"{module}.prepare_megamoe_inputs", lambda *a, **k: None)
    monkeypatch.setattr(f"{module}.get_ep_group", lambda: SimpleNamespace(world_size=1))
    shared = _shared_mlp(128, 128 if fused else 64)
    experts = _make_experts(
        num_experts=2,
        num_local_experts=2,
        experts_start_idx=0,
        top_k=1,
        hidden_size=128,
        intermediate_size=128,
        shared_experts=shared,
    )
    assert experts.has_fused_shared_experts == fused
    symm_buffer = SimpleNamespace(
        x=torch.empty(4, 128),
        x_sf=torch.empty(4, 1),
        topk_idx=torch.empty(4, 1),
        topk_weights=torch.empty(4, 1),
        shared_l1_acts_sf=torch.empty(128, 1),
        num_max_tokens_per_rank=4,
    )
    monkeypatch.setattr(experts, "get_symm_buffer", lambda: symm_buffer)
    monkeypatch.setattr(experts, "_synchronize_first_launch", lambda: None)

    def shared_experts(x):
        return torch.full_like(x, 2)

    hidden_states = torch.zeros(2, 128, dtype=torch.bfloat16)
    topk = (torch.ones(2, 1), torch.zeros(2, 1, dtype=torch.int64))
    if fused:
        with pytest.raises(ValueError, match="pass shared_experts=None"):
            experts(hidden_states, *topk, shared_experts)
        output = experts(hidden_states, *topk)
    else:
        output = experts(hidden_states, *topk, shared_experts)

    assert torch.all(output == (1 if fused else 3))
    assert ("shared_l1_weights" in launches[-1]) == fused


@pytest.mark.parametrize("dp_num_tokens", [None, [0, 2, 4, 3]])
@pytest.mark.parametrize("build", ["new", "old", "upstream_only"])
@pytest.mark.parametrize(
    "weight_format,shared_dtype",
    [
        (MEGA_MOE_MXFP4, torch.float8_e4m3fn),
        (MEGA_MOE_NVFP4, torch.float8_e4m3fn),
        (MEGA_MOE_NVFP4, torch.bfloat16),
        (MEGA_MOE_BF16, torch.bfloat16),
    ],
)
def test_deep_gemm_mega_moe_block_m_follows_mean_tokens_per_rank(
    monkeypatch, weight_format, shared_dtype, build, dp_num_tokens
):
    """Each rank's experts receive the tokens of every rank, so with uneven DP
    ranks the kernel picks BLOCK_M from the mean tokens per EP rank
    (`num_tokens_for_block_m`), and scaled shared-expert inputs are laid out by
    the BLOCK_M of the same count. Builds whose SM100 kernels do not run the
    argument keep this rank's count: older ones, and ones with only upstream's
    `*_inference` argument, whose `fp8_fp4_mega_moe` still asserts SM90."""
    monkeypatch.setattr(
        DeepGemmMegaMoEExperts, "_kernel_fuses_shared_experts", lambda self, spec: True
    )
    launches, block_m_num_tokens, staged_block_m = [], [], []

    def with_hint(y, l1, l2, symm_buffer, num_tokens_for_block_m=None, **kwargs):
        launches.append(num_tokens_for_block_m)

    def sm90_hint(y, l1, l2, symm_buffer, num_tokens_for_block_m=None, **kwargs):
        assert is_sm90 or num_tokens_for_block_m is None, "SM90-only"
        launches.append(num_tokens_for_block_m)

    def without_hint(y, l1, l2, symm_buffer, **kwargs):
        assert "num_tokens_for_block_m" not in kwargs
        launches.append(None)

    def get_block_m(num_ranks, num_experts, num_max_tokens, num_tokens, *args):
        block_m_num_tokens.append(num_tokens)
        return 8

    def stage(*args, shared_block_m=None, **kwargs):
        staged_block_m.append(shared_block_m)

    new = build == "new"
    monkeypatch.setattr(
        "vllm.utils.deep_gemm._import_deep_gemm",
        lambda: SimpleNamespace(
            fp8_fp4_mega_moe=with_hint if new else sm90_hint,
            fp8_fp4_mega_moe_inference=without_hint if build == "old" else with_hint,
            bf16_mega_moe=with_hint if new else without_hint,
            nvfp4_mega_moe=with_hint if new else without_hint,
            get_block_m_for_mega_moe=get_block_m,
            get_block_m_for_nvfp4_mega_moe=get_block_m,
        ),
    )
    module = "vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe"
    dp_metadata = None
    if dp_num_tokens is not None:
        dp_metadata = SimpleNamespace(
            num_tokens_across_dp_cpu=torch.tensor(dp_num_tokens)
        )
    forward_context = SimpleNamespace(dp_metadata=dp_metadata, is_padding=None)
    monkeypatch.setattr(f"{module}.prepare_megamoe_inputs", stage)
    monkeypatch.setattr(f"{module}.prepare_megamoe_nvfp4_inputs", stage)
    monkeypatch.setattr(f"{module}.is_forward_context_available", lambda: True)
    monkeypatch.setattr(f"{module}.get_forward_context", lambda: forward_context)
    monkeypatch.setattr(f"{module}.get_ep_group", lambda: SimpleNamespace(world_size=4))
    scaled = shared_dtype == torch.float8_e4m3fn
    experts = _make_experts(
        num_experts=8,
        num_local_experts=2,
        experts_start_idx=0,
        top_k=1,
        hidden_size=128,
        intermediate_size=128,
        weight_format=weight_format,
        shared_experts=_shared_mlp(
            128, 128, shared_dtype, torch.float8_e8m0fnu if scaled else None
        ),
    )
    assert experts.has_fused_shared_experts
    symm_buffer = SimpleNamespace(
        x=torch.empty(4, 128),
        x_sf=torch.empty(4, 1),
        x_scales=torch.empty(4),
        topk_idx=torch.empty(4, 1),
        topk_weights=torch.empty(4, 1),
        shared_l1_acts=torch.empty(4, 128),
        shared_l1_acts_sf=torch.empty(128, 1),
        num_max_tokens_per_rank=4,
    )
    monkeypatch.setattr(experts, "get_symm_buffer", lambda: symm_buffer)
    monkeypatch.setattr(experts, "_synchronize_first_launch", lambda: None)

    hidden_states = torch.zeros(2, 128, dtype=torch.bfloat16)
    experts(hidden_states, torch.ones(2, 1), torch.zeros(2, 1, dtype=torch.int64))

    # SM90 hosts run the SM90 kernel, which always takes the hint
    takes_hint = new or experts.weight_format.sm90
    assert experts._block_m_from_mean_tokens == takes_hint
    # 2 local tokens; cdiv(0 + 2 + 4 + 3, 4 EP ranks) = 3 with DP metadata
    mean_num_tokens = 2 if dp_num_tokens is None else 3
    assert launches == [mean_num_tokens if takes_hint else None]
    expected = [mean_num_tokens if takes_hint else 2] if scaled else []
    assert block_m_num_tokens == expected
    assert staged_block_m == [8 if scaled else None]


def _deep_gemm_module(name: str):
    """`deep_gemm.<name>` of the DeepGEMM vLLM runs: loading the vendored
    copy's extension next to an external `deep_gemm` aborts the process."""
    from vllm.utils.deep_gemm import _import_deep_gemm

    return importlib.import_module(f"{_import_deep_gemm().__name__}.{name}")


def _reference_fp8_cast(x: torch.Tensor, hidden_quant):
    """DeepGEMM's cast: packed UE8M0 per 32 K, or the bits of FP32 scales per 128 K."""
    per_token_cast_to_fp8 = _deep_gemm_module("utils").per_token_cast_to_fp8

    if hidden_quant.scale.dtype == torch.float32:
        x_fp8, sf = per_token_cast_to_fp8(x, use_ue8m0=False, gran_k=128)
        return x_fp8, sf.contiguous().view(torch.int32)
    return per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)


@requires_sm90_or_sm100
@FP8_HIDDEN_QUANTS
@pytest.mark.parametrize("num_tokens", [7, 63, 64, 65, 127, 128, 135, 434, 1025, 16384])
@pytest.mark.parametrize("hidden_size", [256, 5120])
def test_prepare_megamoe_inputs_is_bitwise_exact(num_tokens, hidden_size, hidden_quant):
    device = torch.device("cuda")
    top_k = 8

    generator = torch.Generator(device=device)
    generator.manual_seed(0)
    hidden_states = (
        torch.randn(
            num_tokens,
            hidden_size,
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
        * 17.0
    ).to(torch.bfloat16)
    hidden_states[0, :32] = 0
    hidden_states[1, 32:64] = 1.0e-6
    hidden_states[2, 64:96] = -1.0e-6

    topk_ids = torch.randint(
        0,
        256,
        (num_tokens, top_k),
        device=device,
        dtype=torch.int32,
        generator=generator,
    )
    topk_weights = torch.randn(
        num_tokens,
        top_k,
        device=device,
        dtype=torch.float32,
        generator=generator,
    )

    ref_x, ref_x_sf = _reference_fp8_cast(hidden_states, hidden_quant)
    ref_topk_idx = topk_ids.to(torch.int64)
    ref_topk_weights = topk_weights.clone()

    fused_x = torch.empty_like(ref_x)
    fused_x_sf = torch.empty_like(ref_x_sf)
    fused_topk_idx = torch.empty_like(ref_topk_idx)
    fused_topk_weights = torch.empty_like(ref_topk_weights)

    prepare_megamoe_inputs(
        hidden_states,
        topk_weights,
        topk_ids,
        fused_x,
        fused_x_sf,
        fused_topk_idx,
        fused_topk_weights,
        hidden_quant=hidden_quant,
    )
    torch.accelerator.synchronize()

    assert torch.equal(fused_x.view(torch.uint8), ref_x.view(torch.uint8))
    assert torch.equal(fused_x_sf, ref_x_sf)
    assert torch.equal(fused_topk_idx, ref_topk_idx)
    assert torch.equal(
        fused_topk_weights.view(torch.uint8),
        ref_topk_weights.view(torch.uint8),
    )


@requires_sm100
@pytest.mark.parametrize("nvfp4", [False, True])
@pytest.mark.parametrize("num_tokens", [7, 100])
def test_prepare_megamoe_eplb_maps_and_records_under_graph_replay(
    monkeypatch, nvfp4, num_tokens
):
    """Fused EPLB staging maps each routed id to a replica of its logical expert
    and records unpadded load, and a replayed graph sees map and record-flag
    updates."""
    from vllm.distributed.eplb.eplb_state import EplbLayerState, compute_logical_maps

    device = torch.device("cuda")
    hidden_size, top_k = 256, 6
    hidden = torch.randn(num_tokens, hidden_size, device=device, dtype=torch.bfloat16)
    ids = torch.arange(num_tokens * top_k, device=device).reshape(-1, top_k) % 8
    ids = ids.int()
    ids[1, 0], ids[2, 0] = -1, 8
    weights = torch.rand(num_tokens, top_k, device=device)
    padding = torch.arange(num_tokens, device=device) % 11 == 0
    replicas = torch.tensor([1, 2, 3, 1, 1, 1, 1, 1])
    num_physical = int(replicas.sum())
    mapping, counts = compute_logical_maps(
        torch.arange(8).repeat_interleave(replicas), 8
    )
    # Spare slots make the map stride differ from the max replica count.
    mapping = F.pad(mapping, (0, 2), value=-1)
    num_unpadded = [
        torch.tensor(0, dtype=torch.int32, device=device),
        torch.tensor(num_tokens - 3, dtype=torch.int32, device=device),
    ]
    state = EplbLayerState(
        logical_to_physical_map=mapping.to(device),
        logical_replica_count=counts.to(device),
        expert_load_view=torch.zeros(num_physical, dtype=torch.int32, device=device),
        should_record_tensor=torch.tensor(True, device=device),
        num_unpadded_tokens_tensors=num_unpadded,
    )
    # Staging must read this ubatch's count; ubatch 0 would record nothing.
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.prepare_megamoe.dbo_current_ubatch_id",
        lambda: 1,
    )
    topk_idx = torch.empty(num_tokens, top_k, dtype=torch.int64, device=device)
    topk_weights = torch.empty_like(weights)
    if nvfp4:
        x = torch.empty(num_tokens, hidden_size // 2, dtype=torch.int8, device=device)
        x_sf = torch.empty(
            num_tokens, hidden_size // 64, dtype=torch.int32, device=device
        )
        x_scales = torch.empty(num_tokens, device=device)

        def stage():
            prepare_megamoe_nvfp4_inputs(
                hidden,
                weights,
                ids,
                x,
                x_sf,
                x_scales,
                topk_idx,
                topk_weights,
                is_padding=padding,
                eplb_state=state,
            )
    else:
        x = torch.empty(
            num_tokens, hidden_size, dtype=torch.float8_e4m3fn, device=device
        )
        x_sf = torch.empty(
            num_tokens, hidden_size // 128, dtype=torch.int32, device=device
        )

        def stage():
            prepare_megamoe_inputs(
                hidden,
                weights,
                ids,
                x,
                x_sf,
                topk_idx,
                topk_weights,
                is_padding=padding,
                eplb_state=state,
            )

    stage()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        stage()
    physical = state.logical_to_physical_map
    record_flag, load = state.should_record_tensor, state.expert_load_view
    assert physical is not None and record_flag is not None and load is not None
    logical = torch.where(padding[:, None], -1, ids).long().cpu()
    valid = (logical >= 0) & (logical < 8)
    unpadded = torch.arange(num_tokens)[:, None] < num_tokens - 3
    for record in (False, True):
        physical.copy_(
            torch.where(physical >= 0, num_physical - 1 - physical, physical)
        )
        record_flag.fill_(record)
        load.zero_()
        graph.replay()
        physical_to_logical = torch.full((num_physical,), -1, dtype=torch.long)
        for expert, slots in enumerate(physical.cpu()):
            physical_to_logical[slots[slots >= 0]] = expert
        mapped = topk_idx.cpu()
        assert (mapped[~valid] == -1).all()
        assert torch.equal(physical_to_logical[mapped[valid]], logical[valid])
        recorded = mapped[valid & unpadded] if record else mapped.new_empty(0)
        expected_load = torch.bincount(recorded, minlength=num_physical)
        assert torch.equal(load.cpu(), expected_load.to(load.dtype))
    # Tokens spread over the replicas of a replicated expert.
    assert mapped[logical == 2].unique().numel() > 1


def _shared_sf_tma_layout(sf: torch.Tensor, block_m: int) -> torch.Tensor:
    """Scatter per-token scales into DeepGEMM's padded MN-major UTCCP pages."""
    aligned_block_m = (block_m + 127) // 128 * 128
    num_rows = (sf.shape[0] + block_m - 1) // block_m * aligned_block_m
    m = torch.arange(sf.shape[0], device=sf.device)
    local = m % block_m
    rows = (
        m // block_m * aligned_block_m
        + local // 128 * 128
        + local % 32 * 4
        + local % 128 // 32
    )
    out = sf.new_zeros(num_rows, sf.shape[1])
    out[rows] = sf
    return out


@requires_sm90_or_sm100
@FP8_HIDDEN_QUANTS
@pytest.mark.parametrize("shared_block_m", [8, 16, 32, 64, 96, 128, 192])
def test_prepare_megamoe_inputs_stages_shared_scale_tma_layout(
    shared_block_m, hidden_quant
):
    device = torch.device("cuda")
    num_tokens = shared_block_m + 7
    hidden_size = 256
    top_k = 8
    generator = torch.Generator(device=device)
    generator.manual_seed(shared_block_m)
    hidden_states = torch.randn(
        num_tokens,
        hidden_size,
        device=device,
        dtype=torch.bfloat16,
        generator=generator,
    )
    topk_ids = torch.randint(
        0,
        256,
        (num_tokens, top_k),
        device=device,
        dtype=torch.int32,
        generator=generator,
    )
    topk_weights = torch.randn(
        num_tokens,
        top_k,
        device=device,
        dtype=torch.float32,
        generator=generator,
    )

    ref_x, ref_x_sf = _reference_fp8_cast(hidden_states, hidden_quant)
    ref_shared_x_sf = _shared_sf_tma_layout(ref_x_sf, shared_block_m)
    num_shared_rows = ref_shared_x_sf.shape[0]

    fused_x = torch.empty_like(ref_x)
    fused_x_sf = torch.empty_like(ref_x_sf)
    fused_shared_storage = torch.full(
        (hidden_size // 128, num_shared_rows),
        -1,
        dtype=torch.int32,
        device=device,
    )
    fused_shared_x_sf = fused_shared_storage.t()
    fused_topk_idx = torch.empty_like(topk_ids, dtype=torch.int64)
    fused_topk_weights = torch.empty_like(topk_weights)

    prepare_megamoe_inputs(
        hidden_states,
        topk_weights,
        topk_ids,
        fused_x,
        fused_x_sf,
        fused_topk_idx,
        fused_topk_weights,
        shared_x_sf=fused_shared_x_sf,
        shared_block_m=shared_block_m,
        hidden_quant=hidden_quant,
    )
    torch.accelerator.synchronize()

    populated = ref_shared_x_sf != 0
    assert torch.equal(fused_x.view(torch.uint8), ref_x.view(torch.uint8))
    assert torch.equal(fused_x_sf, ref_x_sf)
    assert torch.equal(fused_shared_x_sf[populated], ref_shared_x_sf[populated])
    assert torch.all(fused_shared_x_sf[~populated] == -1)


@requires_sm90_or_sm100
@pytest.mark.parametrize("quantize", [True, False])
@pytest.mark.parametrize("nonfinite_padding", [False, True])
@pytest.mark.parametrize("num_tokens", [7, 65, 135])
def test_prepare_megamoe_inputs_masks_padding(nonfinite_padding, num_tokens, quantize):
    """Padded tokens are unrouted; BF16 dispatch copies the hidden states."""
    per_token_cast_to_fp8 = _deep_gemm_module("utils").per_token_cast_to_fp8

    device = torch.device("cuda")
    hidden_size = 256
    top_k = 8

    generator = torch.Generator(device=device)
    generator.manual_seed(1)
    hidden_states = torch.randn(
        num_tokens,
        hidden_size,
        device=device,
        dtype=torch.bfloat16,
        generator=generator,
    )
    topk_ids = torch.randint(
        0,
        256,
        (num_tokens, top_k),
        device=device,
        dtype=torch.int32,
        generator=generator,
    )
    topk_weights = torch.randn(
        num_tokens,
        top_k,
        device=device,
        dtype=torch.float32,
        generator=generator,
    )
    is_padding = torch.zeros(num_tokens, device=device, dtype=torch.bool)
    is_padding[1::3] = True
    is_padding[-1] = True
    if nonfinite_padding:
        topk_weights[is_padding] = float("nan")

    if quantize:
        ref_x, ref_x_sf = per_token_cast_to_fp8(
            hidden_states,
            use_ue8m0=True,
            gran_k=32,
            use_packed_ue8m0=True,
        )
    else:
        ref_x, ref_x_sf = hidden_states, None
    ref_topk_idx = topk_ids.to(torch.int64)
    ref_topk_idx[is_padding] = -1
    ref_topk_weights = topk_weights.clone()
    ref_topk_weights[is_padding] = 0.0

    fused_x = torch.empty_like(ref_x)
    fused_x_sf = None if ref_x_sf is None else torch.empty_like(ref_x_sf)
    fused_topk_idx = torch.empty_like(ref_topk_idx)
    fused_topk_weights = torch.empty_like(ref_topk_weights)

    prepare_megamoe_inputs(
        hidden_states,
        topk_weights,
        topk_ids,
        fused_x,
        fused_x_sf,
        fused_topk_idx,
        fused_topk_weights,
        is_padding=is_padding,
        hidden_quant=kMxfp8Dynamic if quantize else None,
    )
    torch.accelerator.synchronize()

    assert torch.equal(fused_x.view(torch.uint8), ref_x.view(torch.uint8))
    if quantize:
        assert torch.equal(fused_x_sf, ref_x_sf)
    assert torch.equal(fused_topk_idx, ref_topk_idx)
    assert torch.equal(
        fused_topk_weights.view(torch.uint8),
        ref_topk_weights.view(torch.uint8),
    )


@requires_sm100
@pytest.mark.parametrize("shared", [None, "mxfp8", "bf16"])
@pytest.mark.parametrize("num_tokens", [0, 7, 65, 135, 600])
def test_prepare_megamoe_nvfp4_inputs_is_bitwise_exact(num_tokens, shared):
    """Per-token NVFP4 dispatch, shared-expert inputs, unrouted padding and the
    L2 alphas match DeepGEMM's reference quantizers bit for bit."""
    per_token_cast_to_fp8 = _deep_gemm_module("utils").per_token_cast_to_fp8
    per_token_cast_to_nvfp4 = _deep_gemm_module("utils.nvfp4").per_token_cast_to_nvfp4

    device = torch.device("cuda")
    hidden_size, top_k, shared_block_m = 5120, 8, 32
    generator = torch.Generator(device=device).manual_seed(num_tokens)
    # Rows span four decades, which one tensor-wide scale cannot cover.
    row_scale = torch.logspace(-3, 1, max(num_tokens, 1), device=device)
    hidden_states = (
        torch.randn(num_tokens, hidden_size, device=device, generator=generator)
        * row_scale[:num_tokens, None]
    ).bfloat16()
    if num_tokens:
        hidden_states[0] = 0
    topk_ids = torch.randint(
        0, 256, (num_tokens, top_k), device=device, generator=generator
    ).int()
    topk_weights = torch.rand(num_tokens, top_k, device=device, generator=generator)
    is_padding = torch.zeros(num_tokens, device=device, dtype=torch.bool)
    is_padding[1::3] = True
    w2_global_scale = torch.rand(6, device=device, generator=generator)

    x = torch.empty(num_tokens, hidden_size // 2, dtype=torch.int8, device=device)
    x_sf = torch.empty(num_tokens, hidden_size // 64, dtype=torch.int32, device=device)
    x_scales = torch.empty(num_tokens, device=device)
    topk_idx_out = torch.empty(num_tokens, top_k, dtype=torch.int64, device=device)
    topk_weights_out = torch.empty_like(topk_weights)
    l2_alpha = torch.empty_like(w2_global_scale)
    shared_x = shared_x_sf = None
    if shared is not None:
        dtype = torch.float8_e4m3fn if shared == "mxfp8" else torch.bfloat16
        shared_x = torch.empty(num_tokens, hidden_size, dtype=dtype, device=device)
    if shared == "mxfp8":
        ref_shared_x, ref_shared_x_sf = per_token_cast_to_fp8(
            hidden_states, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True
        )
        ref_shared_x_sf = _shared_sf_tma_layout(ref_shared_x_sf, shared_block_m)
        shared_x_sf = torch.full_like(ref_shared_x_sf.t(), -1).t()

    prepare_megamoe_nvfp4_inputs(
        hidden_states,
        topk_weights,
        topk_ids,
        x,
        x_sf,
        x_scales,
        topk_idx_out,
        topk_weights_out,
        is_padding=is_padding,
        shared_x=shared_x,
        shared_x_sf=shared_x_sf,
        shared_block_m=shared_block_m if shared == "mxfp8" else None,
        w2_global_scale=w2_global_scale,
        l2_alpha=l2_alpha,
        l2_activation_scale=0.37,
    )
    torch.accelerator.synchronize()

    # Written even without local tokens: other ranks route to these experts.
    assert torch.equal(l2_alpha, w2_global_scale * 0.37)
    ref_x_scales = hidden_states.float().abs().amax(-1).clamp_min(1e-12) * (1 / 2688)
    ref_x, ref_x_sf = per_token_cast_to_nvfp4(
        hidden_states.float() / ref_x_scales[:, None]
    )
    assert torch.equal(x_scales, ref_x_scales)
    assert torch.equal(x, ref_x)
    assert torch.equal(x_sf, ref_x_sf)
    ref_topk_idx = topk_ids.long().masked_fill(is_padding[:, None], -1)
    assert torch.equal(topk_idx_out, ref_topk_idx)
    ref_weights = topk_weights.masked_fill(is_padding[:, None], 0.0)
    assert torch.equal(topk_weights_out, ref_weights)
    if shared == "bf16":
        assert torch.equal(shared_x, hidden_states)
    elif shared == "mxfp8":
        assert shared_x is not None and shared_x_sf is not None
        assert torch.equal(shared_x.view(torch.uint8), ref_shared_x.view(torch.uint8))
        populated = ref_shared_x_sf != 0
        assert torch.equal(shared_x_sf[populated], ref_shared_x_sf[populated])
        assert torch.all(shared_x_sf[~populated] == -1)


NUM_EXPERTS, TOP_K, HIDDEN, INTER, NUM_TOKENS = 8, 2, 512, 256, 48

ACTIVATIONS = {
    "swiglu": MegaMoEActivation(),
    "swiglu_clamp": MegaMoEActivation(clamp=0.5),
    "swiglu_alpha_beta": MegaMoEActivation(alpha=1.702, beta=1.0),
    "situ": MegaMoEActivation("situ", alpha=2.0, beta=3.0),
}


def _quantize(w: torch.Tensor, spec: MegaMoEWeightSpec):
    """Return checkpoint `(weight, scale, global_scale)` and the dequantized
    weight; NVFP4 takes `global_scale` as `weight_scale_2`."""
    dg_math = _deep_gemm_module("utils.math")
    cast_back_from_fp4 = dg_math.cast_back_from_fp4
    cast_back_from_fp8 = dg_math.cast_back_from_fp8
    per_token_cast_to_fp4 = dg_math.per_token_cast_to_fp4
    per_token_cast_to_fp8 = dg_math.per_token_cast_to_fp8
    dg_nvfp4 = _deep_gemm_module("utils.nvfp4")
    cast_back_from_nvfp4 = dg_nvfp4.cast_back_from_nvfp4
    per_token_cast_to_nvfp4 = dg_nvfp4.per_token_cast_to_nvfp4

    if spec.scale_group_k is None:
        return w, None, None, w.float()
    if spec.has_global_scale:
        global_scale = w.float().abs().amax().item() / 2688
        q, sf = per_token_cast_to_nvfp4(w, global_scale)
        deq = cast_back_from_nvfp4(q, sf, global_scale)
        return q, sf.view(torch.float8_e4m3fn), torch.tensor(global_scale), deq
    if spec.values_per_element == 2:
        q, sf = per_token_cast_to_fp4(w, use_ue8m0=True, gran_k=32)
        deq = cast_back_from_fp4(q, sf, gran_k=32)
    else:
        q, sf = per_token_cast_to_fp8(w, use_ue8m0=True, gran_k=32)
        deq = cast_back_from_fp8(q, sf, gran_k=32)
    return q, (sf.view(torch.int32) >> 23).to(torch.uint8), None, deq


def _round_trip(x: torch.Tensor, quant, nvfp4_scale: float | None = None):
    """What the kernel computes on: x after `quant` (None keeps BF16)."""
    dg_math = _deep_gemm_module("utils.math")
    cast_back_from_fp8 = dg_math.cast_back_from_fp8
    per_token_cast_to_fp8 = dg_math.per_token_cast_to_fp8
    dg_nvfp4 = _deep_gemm_module("utils.nvfp4")
    cast_back_from_nvfp4 = dg_nvfp4.cast_back_from_nvfp4
    per_token_cast_to_nvfp4 = dg_nvfp4.per_token_cast_to_nvfp4

    if quant is None:
        return x.bfloat16().float()
    if quant == kNvfp4DynamicToken:
        if nvfp4_scale is not None:
            q = per_token_cast_to_nvfp4(x, nvfp4_scale)
            return cast_back_from_nvfp4(*q, nvfp4_scale)
        x = x.bfloat16().float()
        scales = x.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 2688
        return cast_back_from_nvfp4(*per_token_cast_to_nvfp4(x / scales)) * scales
    group_k = quant.scale.group_shape.col
    use_ue8m0 = quant.scale.dtype != torch.float32
    return cast_back_from_fp8(
        *per_token_cast_to_fp8(x.bfloat16(), use_ue8m0=use_ue8m0, gran_k=group_k),
        gran_k=group_k,
    )


def _activate(h: torch.Tensor, act: MegaMoEActivation) -> torch.Tensor:
    gate, up = h.bfloat16().float().chunk(2, dim=-1)
    if act.name == "situ":
        gate = act.alpha * torch.tanh(gate / act.alpha) * torch.sigmoid(gate)
        up = act.beta * torch.tanh(up / act.beta) if act.beta else up
        return gate * up
    if act.clamp is not None:
        gate, up = gate.clamp(max=act.clamp), up.clamp(-act.clamp, act.clamp)
    return gate * torch.sigmoid(act.alpha * gate) * (up + act.beta)


def _expert(x, w13, w2, weight, fmt, act, l2_scale):
    """Reference routed expert. MX and BF16 weight the activation before the
    L2 dispatch; NVFP4 quantizes the unweighted activation with the global
    `l2_scale` and weights the BF16 output."""
    a = _activate(x @ w13.t(), act)
    if fmt.hidden_quant == kNvfp4DynamicToken:
        a = _round_trip(a, fmt.hidden_quant, l2_scale)
        return (a @ w2.t()).bfloat16().float() * weight[:, None]
    return _round_trip(a * weight[:, None], fmt.hidden_quant) @ w2.t()


class _ReferenceSharedExpert(torch.nn.Module):
    def __init__(self, w13, w2, quant, act):
        super().__init__()
        self.w13, self.w2, self.quant, self.act = w13, w2, quant, act

    def forward(self, x):
        a = _activate(_round_trip(x, self.quant) @ self.w13.t(), self.act)
        return (_round_trip(a, self.quant) @ self.w2.t()).bfloat16()


def _calc_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    x, y = x.double(), y.double()
    return (1 - 2 * (x * y).sum() / (x * x + y * y).sum()).item()


KERNEL_FORMATS = {"mxfp4": MEGA_MOE_MXFP4_SM90} if is_sm90 else MEGA_MOE_WEIGHT_FORMATS


@pytest.mark.skipif(
    not (has_sm90_mega_moe or (is_sm100 and is_deep_gemm_supported())),
    reason="DeepGEMM MegaMoE kernels require SM90 or SM100 and DeepGEMM",
)
@pytest.mark.parametrize(
    "fmt_name,shared,act_name",
    [
        pytest.param(
            name,
            shared,
            act_name,
            id=f"{act_name}-{name}-{str(shared).removeprefix('torch.')}",
        )
        for act_name, act in ACTIVATIONS.items()
        for name, fmt in KERNEL_FORMATS.items()
        if act.name in fmt.activations
        for shared in (None, *(spec.dtype for spec in fmt.shared))
    ],
)
def test_deep_gemm_mega_moe_matches_reference(dist_init, fmt_name, shared, act_name):
    """`shared` is the fused shared-expert dtype; None runs it unfused."""
    fmt, act = KERNEL_FORMATS[fmt_name], ACTIVATIONS[act_name]
    shared_spec = next(
        (spec for spec in fmt.shared if spec.dtype == shared), fmt.shared[0]
    )
    fuse_shared = shared is not None
    torch.manual_seed(0)
    device = torch.device("cuda")
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=NUM_TOKENS),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )

    def randn(*shape, fan_in):
        return (torch.randn(*shape, device=device) / fan_in**0.5).bfloat16()

    shared_ckpt = [
        _quantize(randn(*shape, fan_in=k), shared_spec)
        for shape, k in (((INTER, HIDDEN), HIDDEN),) * 2 + (((HIDDEN, INTER), INTER),)
    ]
    shared_mlp = SimpleNamespace(
        gate_up_proj=SimpleNamespace(
            weight=torch.cat([shared_ckpt[0][0], shared_ckpt[1][0]]),
            weight_scale_inv=None
            if shared_ckpt[0][1] is None
            else torch.cat([shared_ckpt[0][1], shared_ckpt[1][1]]),
        ),
        down_proj=SimpleNamespace(
            weight=shared_ckpt[2][0], weight_scale_inv=shared_ckpt[2][1]
        ),
    )

    with torch.device(device):
        experts = DeepGemmMegaMoEExperts(
            vllm_config,
            num_experts=NUM_EXPERTS,
            num_local_experts=NUM_EXPERTS,
            experts_start_idx=0,
            top_k=TOP_K,
            hidden_size=HIDDEN,
            intermediate_size=INTER,
            activation=act,
            weight_format=fmt,
            shared_experts=shared_mlp if fuse_shared else None,
            prefix=f"model.layers.0.{fmt_name}.{act_name}.{shared}",
        )
    assert experts.has_fused_shared_experts == fuse_shared
    assert experts.shared_spec == (shared_spec if fuse_shared else None)

    w13 = torch.empty(NUM_EXPERTS, 2 * INTER, HIDDEN, device=device)
    w2 = torch.empty(NUM_EXPERTS, HIDDEN, INTER, device=device)
    # NVFP4 L2 input scales; the kernel uses their max.
    l2_scales = [2e-3 * (e + 1) for e in range(NUM_EXPERTS)]
    for e in range(NUM_EXPERTS):
        # w1 and w3 are quantized together: NVFP4 needs one global scale.
        w13_ckpt = _quantize(randn(2 * INTER, HIDDEN, fan_in=HIDDEN), fmt.routed)
        w2_ckpt = _quantize(randn(HIDDEN, INTER, fan_in=INTER), fmt.routed)
        w13[e], w2[e] = w13_ckpt[3], w2_ckpt[3]
        for shard_id, param, rows, (weight, scale, global_scale, _) in (
            ("w1", "w13", slice(0, INTER), w13_ckpt),
            ("w3", "w13", slice(INTER, None), w13_ckpt),
            ("w2", "w2", slice(None), w2_ckpt),
        ):
            tensors = {
                "weight": weight[rows],
                "weight_scale": None if scale is None else scale[rows],
                "weight_scale_2": global_scale,
            }
            if shard_id == "w2" and global_scale is not None:
                tensors["input_scale"] = torch.tensor(l2_scales[e])
            for suffix, tensor in tensors.items():
                if tensor is None:
                    continue
                name = f"{param}_{suffix}"
                assert experts.weight_loader(
                    getattr(experts, name),
                    tensor,
                    f"experts.{name}",
                    shard_id=shard_id,
                    expert_id=e,
                    return_success=True,
                )
    experts.process_weights_after_loading()

    shared_w13 = torch.cat([shared_ckpt[0][3], shared_ckpt[1][3]])
    # NVFP4 dispatches a scaled shared expert in MXFP8.
    shared_quant = kMxfp8Dynamic if fmt.uses_nvfp4_api else fmt.hidden_quant
    reference_shared = _ReferenceSharedExpert(
        shared_w13,
        shared_ckpt[2][3],
        shared_quant if shared_spec.scale_group_k else None,
        act,
    )
    if fuse_shared:
        for (weight, scale, _, _), shard in zip(shared_ckpt, ("w1", "w3", "w2")):
            experts.load_shared_expert_weight(f"shared_experts.{shard}.weight", weight)
            if scale is not None:
                experts.load_shared_expert_weight(
                    f"shared_experts.{shard}.weight_scale", scale
                )
        finalize_model_weights(experts)

    hidden_states = torch.randn(NUM_TOKENS, HIDDEN, device=device).bfloat16()
    scores = torch.randn(NUM_TOKENS, NUM_EXPERTS, device=device)
    topk_weights, topk_ids = torch.topk(scores.softmax(-1), TOP_K, dim=-1)

    output = experts(
        hidden_states,
        topk_weights,
        topk_ids,
        None if fuse_shared else reference_shared,
    )

    x = _round_trip(hidden_states.float(), fmt.hidden_quant)
    l2_scale = experts.l2_activation_scale
    expected = reference_shared(hidden_states).float()
    for e in range(NUM_EXPERTS):
        token, slot = (topk_ids == e).nonzero(as_tuple=True)
        expected.index_add_(
            0,
            token,
            _expert(
                x[token], w13[e], w2[e], topk_weights[token, slot], fmt, act, l2_scale
            ),
        )

    assert output.dtype == torch.bfloat16
    assert _calc_diff(output, expected) < 1e-3
    assert F.cosine_similarity(output.float(), expected, dim=-1).min() > 0.99


@pytest.mark.skipif(
    not (has_sm90_relu2_mega_moe or (is_sm100 and is_deep_gemm_supported())),
    reason="DeepGEMM MegaMoE with ReLU² needs SM100 or SM90 with ReLU² DeepGEMM",
)
@pytest.mark.parametrize("fuse_shared", [False, True])
def test_deep_gemm_mega_moe_relu2_post_expert_norm_matches_reference(
    dist_init, fuse_shared
):
    """Ergo's ReLU² experts: each route RMS-normalized with its expert's scale
    before the weighted sum; on SM100 a fused BF16 shared expert runs on the
    BF16 input with its own norm scale and weight 1."""
    if is_sm90 and fuse_shared:
        pytest.skip("SM90 ReLU² MegaMoE does not fuse shared experts")
    fmt, eps = MEGA_MOE_MXFP4_SM90 if is_sm90 else MEGA_MOE_MXFP8, 1e-6
    shared_inter = 2 * INTER
    torch.manual_seed(0)
    device = torch.device("cuda")
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=NUM_TOKENS),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    use_ergo = fuse_shared or is_sm90
    shared_kwargs = (
        {
            "shared_intermediate_size": shared_inter,
            "shared_spec": None if is_sm90 else MEGA_MOE_BF16.routed,
            "prequantized": True,
        }
        if use_ergo
        else {}
    )
    with torch.device(device):
        experts = (ErgoMegaMoEExperts if use_ergo else DeepGemmMegaMoEExperts)(
            vllm_config,
            num_experts=NUM_EXPERTS,
            num_local_experts=NUM_EXPERTS,
            experts_start_idx=0,
            top_k=TOP_K,
            hidden_size=HIDDEN,
            intermediate_size=INTER,
            activation=MegaMoEActivation("relu2"),
            weight_format=fmt,
            post_expert_norm_eps=eps,
            **shared_kwargs,
            prefix=f"model.layers.0.relu2_post_expert_norm_{fuse_shared}",
        )
    assert experts.has_fused_shared_experts == fuse_shared

    def randn(*shape, fan_in):
        return (torch.randn(*shape, device=device) / fan_in**0.5).bfloat16()

    w1 = torch.empty(NUM_EXPERTS, INTER, HIDDEN, device=device)
    w2 = torch.empty(NUM_EXPERTS, HIDDEN, INTER, device=device)
    routed_ckpts = []
    for e in range(NUM_EXPERTS):
        w1_ckpt = _quantize(randn(INTER, HIDDEN, fan_in=HIDDEN), fmt.routed)
        w2_ckpt = _quantize(randn(HIDDEN, INTER, fan_in=INTER), fmt.routed)
        w1[e], w2[e] = w1_ckpt[3], w2_ckpt[3]
        routed_ckpts.append((w1_ckpt, w2_ckpt))
    if is_sm90:
        list(
            experts.load_weights(
                [
                    ("up_proj", torch.stack([c[0][0] for c in routed_ckpts])),
                    ("up_proj_scale", torch.stack([c[0][1] for c in routed_ckpts])),
                    ("down_proj", torch.stack([c[1][0] for c in routed_ckpts])),
                    ("down_proj_scale", torch.stack([c[1][1] for c in routed_ckpts])),
                ]
            )
        )
    else:
        for e, (w1_ckpt, w2_ckpt) in enumerate(routed_ckpts):
            for shard_id, param, (weight, scale, _, _) in (
                ("w1", "w13", w1_ckpt),
                ("w2", "w2", w2_ckpt),
            ):
                for suffix, tensor in (("weight", weight), ("weight_scale", scale)):
                    name = f"{param}_{suffix}"
                    assert experts.weight_loader(
                        getattr(experts, name),
                        tensor,
                        f"experts.{name}",
                        shard_id=shard_id,
                        expert_id=e,
                        return_success=True,
                    )
    norm_scale = 1 + 0.1 * torch.randn(NUM_EXPERTS, HIDDEN, device=device)
    param = experts.post_expert_norm_scale
    param.weight_loader(param, norm_scale)
    if is_sm90:
        experts.process_weights_after_loading()
    if fuse_shared:
        shared_w1 = randn(shared_inter, HIDDEN, fan_in=HIDDEN)
        shared_w2 = randn(HIDDEN, shared_inter, fan_in=shared_inter)
        shared_scale = 1 + 0.1 * torch.randn(HIDDEN, device=device)
        experts.load_shared_expert_weight("shared_experts.w1.weight", shared_w1)
        experts.load_shared_expert_weight("shared_experts.w2.weight", shared_w2)
        experts.shared_post_expert_norm_scale.data.copy_(shared_scale)

    hidden_states = torch.randn(NUM_TOKENS, HIDDEN, device=device).bfloat16()
    scores = torch.randn(NUM_TOKENS, NUM_EXPERTS, device=device).sigmoid()
    topk_weights, topk_ids = torch.topk(scores, TOP_K, dim=-1)
    topk_weights = topk_weights / topk_weights.sum(-1, keepdim=True) * 2.828

    output = experts(hidden_states, topk_weights, topk_ids)

    x = _round_trip(hidden_states.float(), fmt.hidden_quant)
    expected = torch.zeros(NUM_TOKENS, HIDDEN, device=device)
    if fuse_shared:
        a = F.relu(hidden_states.float() @ shared_w1.float().t()).square()
        y = a.bfloat16().float() @ shared_w2.float().t()
        rstd = torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
        expected += y * rstd * shared_scale
    for e in range(NUM_EXPERTS):
        token, slot = (topk_ids == e).nonzero(as_tuple=True)
        a = _round_trip(F.relu(x[token] @ w1[e].t()).square(), fmt.hidden_quant)
        y = a @ w2[e].t()
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps) * norm_scale[e]
        expected.index_add_(0, token, y * topk_weights[token, slot, None])

    assert output.dtype == torch.bfloat16
    assert _calc_diff(output, expected) < 1e-3
    assert F.cosine_similarity(output.float(), expected, dim=-1).min() > 0.99


def _block_fp8_checkpoint(n: int, k: int, device: torch.device):
    """Block-FP8 weight, its 128x128 scales (spread so a misplaced one shows)
    and the dequantized weight."""
    weight = torch.randn(n, k, device=device).to(torch.float8_e4m3fn)
    scale = (torch.rand(n // 128, k // 128, device=device) + 0.5) / k**0.5
    full = scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
    return weight, scale, weight.float() * full


@pytest.mark.skipif(
    not (
        has_sm90_mega_moe
        and hasattr(_import_deep_gemm(), "transform_fp8_block_sf_for_sm90_mega_moe")
    ),
    reason="The SM90 block-FP8 MegaMoE kernel requires SM90 and DeepGEMM",
)
@pytest.mark.parametrize("fuse_shared", [False, True])
@pytest.mark.parametrize(
    "act_name",
    [
        name
        for name, act in ACTIVATIONS.items()
        if act.name in MEGA_MOE_FP8_BLOCK_SM90.activations
    ],
)
def test_deep_gemm_mega_moe_fp8_block_sm90_matches_reference(
    dist_init, act_name, fuse_shared
):
    """A 128x128 block-FP8 checkpoint loaded through the GLM experts matches
    the dequantized reference."""
    from vllm.models.glm5next.nvidia.mega_moe import Glm5NextMegaMoEExperts

    fmt, act = MEGA_MOE_FP8_BLOCK_SM90, ACTIVATIONS[act_name]
    torch.manual_seed(0)
    device = torch.device("cuda")
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=NUM_TOKENS),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    with torch.device(device):
        experts = Glm5NextMegaMoEExperts(
            vllm_config,  # type: ignore[arg-type]
            weight_block_size=(128, 128),
            num_shared_experts=int(fuse_shared),
            num_experts=NUM_EXPERTS,
            num_local_experts=NUM_EXPERTS,
            experts_start_idx=0,
            top_k=TOP_K,
            hidden_size=HIDDEN,
            intermediate_size=INTER,
            activation=act,
            prefix=f"model.layers.0.{fmt.name}.{act_name}.{fuse_shared}",
        )
    assert experts.weight_format == fmt
    assert experts.has_fused_shared_experts == fuse_shared

    def shards(w13_ckpt, w2_ckpt):
        """`(shard_id, param name, weight, block scale)` of one expert."""
        (w13, s13, _), (w2, s2, _) = w13_ckpt, w2_ckpt
        blocks = INTER // 128
        return (
            ("w1", "w13", w13[:INTER], s13[:blocks]),
            ("w3", "w13", w13[INTER:], s13[blocks:]),
            ("w2", "w2", w2, s2),
        )

    w13 = torch.empty(NUM_EXPERTS, 2 * INTER, HIDDEN, device=device)
    w2 = torch.empty(NUM_EXPERTS, HIDDEN, INTER, device=device)
    for e in range(NUM_EXPERTS):
        w13_ckpt = _block_fp8_checkpoint(2 * INTER, HIDDEN, device)
        w2_ckpt = _block_fp8_checkpoint(HIDDEN, INTER, device)
        w13[e], w2[e] = w13_ckpt[2], w2_ckpt[2]
        for shard_id, name, weight, scale in shards(w13_ckpt, w2_ckpt):
            for suffix, tensor in (("weight", weight), ("weight_scale_inv", scale)):
                param = getattr(experts, f"{name}_{suffix}")
                assert experts.weight_loader(
                    param,
                    tensor,
                    f"experts.{name}_{suffix}",
                    shard_id=shard_id,
                    expert_id=e,
                    return_success=True,
                )

    shared_ckpt = (
        _block_fp8_checkpoint(2 * INTER, HIDDEN, device),
        _block_fp8_checkpoint(HIDDEN, INTER, device),
    )
    reference_shared = _ReferenceSharedExpert(
        shared_ckpt[0][2], shared_ckpt[1][2], fmt.hidden_quant, act
    )
    if fuse_shared:
        projs = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}
        for shard_id, _, weight, scale in shards(*shared_ckpt):
            prefix = f"mlp.shared_experts.{projs[shard_id]}"
            experts.load_shared_expert_weight(f"{prefix}.weight", weight)
            experts.load_shared_expert_weight(f"{prefix}.weight_scale_inv", scale)
    experts.finalize_block_fp8_weights()

    hidden_states = torch.randn(NUM_TOKENS, HIDDEN, device=device).bfloat16()
    scores = torch.randn(NUM_TOKENS, NUM_EXPERTS, device=device)
    topk_weights, topk_ids = torch.topk(scores.softmax(-1), TOP_K, dim=-1)

    output = experts(
        hidden_states,
        topk_weights,
        topk_ids,
        None if fuse_shared else reference_shared,
    )

    x = _round_trip(hidden_states.float(), fmt.hidden_quant)
    expected = reference_shared(hidden_states).float()
    for e in range(NUM_EXPERTS):
        token, slot = (topk_ids == e).nonzero(as_tuple=True)
        expected.index_add_(
            0,
            token,
            _expert(x[token], w13[e], w2[e], topk_weights[token, slot], fmt, act, 1.0),
        )

    assert output.dtype == torch.bfloat16
    assert _calc_diff(output, expected) < 1e-3
    assert F.cosine_similarity(output.float(), expected, dim=-1).min() > 0.99
