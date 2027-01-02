# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm.compilation.backends import set_model_tag
from vllm.config.quantization import (
    QuantizationConfigArgs,
    QuantSpec,
    layer_target_spec_scope,
)
from vllm.model_executor.layers.fused_moe import (
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
from vllm.model_executor.layers.quantization.utils.config_utils import (
    is_shared_expert_quant_fse_compatible,
)
from vllm.models.deepseek_v4.amd import mega_moe as mega_moe_module
from vllm.models.deepseek_v4.amd import model as model_module
from vllm.models.deepseek_v4.amd.mega_moe import (
    DeepseekV4AiterMegaMoEExperts,
)
from vllm.models.deepseek_v4.amd.model import DeepseekV4MoE
from vllm.models.deepseek_v41.amd import akr_experts
from vllm.models.deepseek_v41.amd.akr_routes import ROUTES
from vllm.models.deepseek_v41.quant_config import DeepseekV4FP8Config
from vllm.platforms import current_platform
from vllm.utils.torch_utils import aux_stream

HIDDEN = 64
INTER = 64


def _make_experts(
    monkeypatch,
    *,
    ep_rank=0,
    ep_size=1,
    num_experts=2,
    hidden_size=HIDDEN,
    intermediate_size=INTER,
    max_num_batched_tokens=3000,
    swiglu_limit=None,
    fuse_shared_expert=False,
    num_logical_experts=None,
    top_k=2,
):
    monkeypatch.setattr(
        mega_moe_module,
        "get_ep_group",
        lambda: SimpleNamespace(
            rank_in_group=ep_rank, world_size=ep_size, cpu_group="ep"
        ),
    )
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens)
    )
    return DeepseekV4AiterMegaMoEExperts(
        vllm_config,
        num_experts=num_experts,
        top_k=top_k,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        swiglu_limit=swiglu_limit,
        fuse_shared_expert=fuse_shared_expert,
        num_logical_experts=num_logical_experts,
    )


@pytest.mark.cpu_test
def test_experts_load_into_local_slots(monkeypatch):
    model = torch.nn.Module()
    model.ffn = torch.nn.Module()
    model.ffn.experts = _make_experts(monkeypatch, ep_rank=1, ep_size=2, num_experts=4)
    params = dict(model.named_parameters())
    mapping = fused_moe_make_expert_params_mapping(
        model,
        ckpt_gate_proj_name="w1",
        ckpt_down_proj_name="w2",
        ckpt_up_proj_name="w3",
        num_experts=4,
        routed_experts_prefix="",
    )

    shapes = {
        ("w1", "weight"): (INTER, HIDDEN // 2),
        ("w3", "weight"): (INTER, HIDDEN // 2),
        ("w2", "weight"): (HIDDEN, INTER // 2),
        ("w1", "weight_scale"): (INTER, HIDDEN // 32),
        ("w3", "weight_scale"): (INTER, HIDDEN // 32),
        ("w2", "weight_scale"): (HIDDEN, INTER // 32),
    }
    shard_value = {"w1": 1, "w3": 2, "w2": 3}
    loaded = {}
    for expert in range(4):
        for (shard, suffix), shape in shapes.items():
            name = f"ffn.experts.{expert}.{shard}.{suffix}"
            weight = torch.full(
                shape, 10 * expert + shard_value[shard], dtype=torch.uint8
            )
            for param_name, weight_name, expert_id, shard_id in mapping:
                if weight_name not in name:
                    continue
                mapped = name.replace(weight_name, param_name)
                param = params[mapped]
                if param.weight_loader(
                    param,
                    weight,
                    mapped,
                    shard_id=shard_id,
                    expert_id=expert_id,
                    return_success=True,
                ):
                    loaded[name] = mapped
                    break

    assert sorted({n.split(".")[2] for n in loaded}) == ["2", "3"]
    assert len(loaded) == 2 * len(shapes)
    for slot, expert in enumerate((2, 3)):
        for suffix in ("weight", "weight_scale"):
            w13 = params[f"ffn.experts.w13_{suffix}"][slot]
            w2 = params[f"ffn.experts.w2_{suffix}"][slot]
            assert torch.all(w13[:INTER] == 10 * expert + 1)
            assert torch.all(w13[INTER:] == 10 * expert + 2)
            assert torch.all(w2 == 10 * expert + 3)


@pytest.mark.cpu_test
def test_eplb_redundant_slots_load_their_logical_expert(monkeypatch):
    # 4 logical + 2 redundant physical experts over 2 ranks: rank 1 holds
    # physical 3, 4, 5, i.e. logical 3, 0, 1 under EPLB's initial placement.
    experts = _make_experts(
        monkeypatch, ep_rank=1, ep_size=2, num_experts=6, num_logical_experts=4
    )
    param = experts.w2_weight
    for expert in range(4):
        weight = torch.full((HIDDEN, INTER // 2), expert, dtype=torch.uint8)
        loaded = experts.weight_loader(
            param, weight, "w2_weight", "w2", expert, return_success=True
        )
        assert loaded == (expert in (0, 1, 3))
    assert [int(param.data[slot, 0, 0]) for slot in range(3)] == [3, 0, 1]


@pytest.mark.cpu_test
@pytest.mark.parametrize("fuse_shared_expert", [False, True])
@pytest.mark.parametrize("flat_scales", [False, True])
def test_eplb_expert_weights_are_routed_expert_views(
    monkeypatch, fuse_shared_expert, flat_scales
):
    experts = _make_experts(
        monkeypatch, ep_size=2, num_experts=4, fuse_shared_expert=fuse_shared_expert
    )
    if flat_scales:
        # finalize_weights leaves the shuffled scales 2-D, expert-major.
        for name in ("w13_weight_scale", "w2_weight_scale"):
            param = getattr(experts, name)
            param.data = param.data.view(-1, param.shape[-1])
    views = experts.get_expert_weights()
    assert len(views) == 4
    for view, name in zip(
        views, ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
    ):
        param = getattr(experts, name)
        assert view.shape == (2, param.numel() // experts.num_local_experts)
        assert view.is_contiguous()
        # EPLB writes through the view into the live parameter.
        view[1].fill_(7)
        slots = param.data.view(experts.num_local_experts, -1)
        assert torch.all(slots[1] == 7)
        assert torch.all(slots[0] == 0)
        if fuse_shared_expert:
            assert torch.all(slots[2] == 0)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "tokens_across_dp, expected",
    [([4, 128], "decode"), ([4, 129], "prefill")],
)
def test_runtime_selected_by_max_tokens_across_dp(
    monkeypatch, tokens_across_dp, expected
):
    experts = _make_experts(monkeypatch)
    experts._runtimes = [(128, "decode"), (4096, "prefill")]
    monkeypatch.setattr(mega_moe_module, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        mega_moe_module,
        "get_forward_context",
        lambda: SimpleNamespace(
            dp_metadata=SimpleNamespace(
                num_tokens_across_dp_cpu=torch.tensor(tokens_across_dp)
            )
        ),
    )
    # Every rank must take the same runtime, so a small local batch still gets
    # the prefill runtime when another DP rank is over the decode capacity.
    runtime, max_tokens = experts.select_runtime(4)
    assert runtime == expected
    # The route hint is the EP-wide row count (the DP-group max), identical on
    # every rank, not this rank's own local batch of 4.
    assert max_tokens == max(tokens_across_dp)


@pytest.mark.cpu_test
def test_select_runtime_without_forward_context_passes_no_hint(monkeypatch):
    # No forward context (TBO ubatch, plugin bridge, a step without DP
    # metadata): select_runtime returns max_tokens=None, so forward keeps the
    # staged route rather than guessing a row bound from the local batch.
    experts = _make_experts(monkeypatch)
    experts._runtimes = [(128, "decode"), (4096, "prefill")]
    monkeypatch.setattr(mega_moe_module, "is_forward_context_available", lambda: False)
    runtime, max_tokens = experts.select_runtime(64)
    assert runtime == "decode"
    assert max_tokens is None


class _RouteRuntime:
    """A MegaMoEV2 whose forward() picks its route from a max_tokens hint."""

    small_m_mtpr = 512
    large_m_available = True

    def __init__(self):
        self.selected_slot = None

    def select_layer_state(self, slot):
        self.selected_slot = slot

    def forward(self, x, wts, ids, *, max_tokens=None, mask_invalid_slots=None):
        self.forward_max_tokens = max_tokens
        return x


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "max_tokens, capturing, expected",
    [
        # No row bound (no forward context): keep the staged route.
        (None, False, {}),
        # Decode-sized call, eager and captured: small-input route is captured.
        (256, False, {"max_tokens": 256}),
        (512, True, {"max_tokens": 512}),
        # Prefill-sized call: hinted eagerly, but never while capturing a graph
        # (the large-input route is not graph-captured).
        (8192, False, {"max_tokens": 8192}),
        (8192, True, {}),
    ],
)
def test_route_hint(monkeypatch, max_tokens, capturing, expected):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    hint = DeepseekV4AiterMegaMoEExperts.route_hint(_RouteRuntime(), max_tokens)
    assert hint == expected


@pytest.mark.cpu_test
def test_forward_selects_layer_slot_and_passes_hint(monkeypatch):
    # forward() must pick this layer's large-input slot and pass the DP-group
    # max row count as the route hint to the shared runtime.
    monkeypatch.setattr(mega_moe_module, "on_gfx942", lambda: False, raising=False)
    experts = _make_experts(monkeypatch)
    runtime = _RouteRuntime()
    experts._capacities = [4096]
    experts._runtimes = [(4096, runtime)]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(mega_moe_module, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        mega_moe_module,
        "get_forward_context",
        lambda: SimpleNamespace(
            dp_metadata=SimpleNamespace(num_tokens_across_dp_cpu=torch.tensor([8, 256]))
        ),
    )

    hidden = torch.zeros(8, HIDDEN)
    weights = torch.zeros(8, 2)
    ids = torch.zeros(8, 2, dtype=torch.int32)
    out = experts.forward(hidden, weights, ids)

    assert out is hidden
    assert runtime.selected_slot == experts.layer_slot
    # Hint is the DP-group max (256), not this rank's local 8 rows.
    assert runtime.forward_max_tokens == 256


def _finalize_on_cpu(monkeypatch, experts, shuffle=lambda data, *a, **k: data):
    """Run finalize_weights() on CPU: stub the AITER weight shuffles (with
    `shuffle`) and the fixed-slot config it imports."""
    monkeypatch.setattr(mega_moe_module, "on_gfx942", lambda: False, raising=False)
    monkeypatch.setattr(
        mega_moe_module.rocm_aiter_ops,
        "shuffle_weight_a16w4",
        shuffle,
        raising=False,
    )
    monkeypatch.setattr(
        mega_moe_module.rocm_aiter_ops,
        "shuffle_scale_a16w4",
        shuffle,
        raising=False,
    )
    monkeypatch.setattr(
        DeepseekV4AiterMegaMoEExperts, "_uses_fixed_slot", lambda self, cap: False
    )
    cfg = ModuleType("aiter.ops.flydsl.kernels.mega_moe.mega_moe_config")
    cfg.FIXED_SLOT_MAX_MTPR = 255  # ty: ignore[missing-attribute]
    for name in (
        "aiter",
        "aiter.ops",
        "aiter.ops.flydsl",
        "aiter.ops.flydsl.kernels",
        "aiter.ops.flydsl.kernels.mega_moe",
    ):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(
        sys.modules, "aiter.ops.flydsl.kernels.mega_moe.mega_moe_config", cfg
    )
    experts.finalize_weights()


@pytest.mark.cpu_test
def test_finalize_weights_shuffles_every_update_in_place(monkeypatch):
    """A weight update writes checkpoint-layout bytes back into the parameters,
    so each finalize_weights() must shuffle them, at the cold-start addresses
    that captured CUDA graphs read."""
    experts = _make_experts(monkeypatch)
    params = dict(experts.named_parameters())
    shapes = {name: p.shape for name, p in params.items()}
    addresses = {name: p.data_ptr() for name, p in params.items()}
    for _ in range(2):
        expected = {}
        for name, p in params.items():
            p.data = p.data.view(shapes[name]).random_(256)
            expected[name] = p.data.flip(-1).flatten()
        _finalize_on_cpu(monkeypatch, experts, lambda data, *a, **k: data.flip(-1))
        for name, p in experts.named_parameters():
            assert torch.equal(p.data.flatten(), expected[name]), name
            assert p.data_ptr() == addresses[name], name


@pytest.mark.cpu_test
def test_map_global_expert_id_follows_live_eplb_rebalance(monkeypatch):
    """After EPLB rearranges physical experts, reload must target the live
    eplb_state placement rather than the frozen cold-start phys2log."""
    experts = _make_experts(monkeypatch)
    # Attach a rebalanced EPLB map that swaps logical expert 0 and 1 on rank 0.
    num_logical = experts.num_logical_experts
    l2p = torch.full((1, num_logical, 2), -1, dtype=torch.int32)
    counts = torch.ones((1, num_logical), dtype=torch.int32)
    for e in range(num_logical):
        l2p[0, e, 0] = e
    l2p[0, 0, 0] = 1
    l2p[0, 1, 0] = 0
    experts.set_eplb_state(
        moe_layer_idx=0,
        expert_load_view=torch.zeros((1, num_logical), dtype=torch.int64),
        logical_to_physical_map=l2p,
        logical_replica_count=counts,
    )
    assert experts._map_global_expert_id(0) == [1]
    assert experts._map_global_expert_id(1) == [0]

    # finalize_weights() clears the cached map so a subsequent rebalance is seen.
    _finalize_on_cpu(monkeypatch, experts)
    l2p[0, 0, 0] = 0
    l2p[0, 1, 0] = 1
    assert experts._map_global_expert_id(0) == [0]
    assert experts._map_global_expert_id(1) == [1]


@pytest.mark.cpu_test
def test_runtime_built_lazily_accounts_for_later_layers(monkeypatch):
    """The MTP/DSpark drafter's MoE layers are constructed -- and claim their
    large-input slots -- only after the target's finalize_weights() has run,
    but before any forward(). finalize_weights() must therefore not build the
    shared runtime eagerly (which would freeze large_m_state_slots at the
    target-only slot count); it is built lazily on first use instead."""
    monkeypatch.setattr(DeepseekV4AiterMegaMoEExperts, "_layer_slot_counts", {})
    target = _make_experts(monkeypatch)
    key = target._slot_group_key()
    _finalize_on_cpu(monkeypatch, target)
    # finalize_weights() only records capacities; it must not build a runtime,
    # or the drafter's slot (claimed below) would be missed.
    assert target._capacities == [target.max_num_tokens]
    assert target._runtimes == []
    slots_at_finalize = DeepseekV4AiterMegaMoEExperts._layer_slot_counts[key]

    # Another layer of the same runtime shape is constructed, and claims a slot,
    # after the target's weights are finalized but before the runtime is used.
    drafter = _make_experts(monkeypatch)
    assert drafter.layer_slot == target.layer_slot + 1
    assert (
        DeepseekV4AiterMegaMoEExperts._layer_slot_counts[key] == slots_at_finalize + 1
    )

    recorded_slot_counts = []
    monkeypatch.setattr(
        DeepseekV4AiterMegaMoEExperts,
        "get_runtime",
        lambda self, max_tok_per_rank: (
            recorded_slot_counts.append(
                (max_tok_per_rank, self._layer_slot_counts[self._slot_group_key()])
            )
            or "runtime"
        ),
    )
    target._ensure_runtimes()
    # Built lazily, the runtime sees the later layer's slot too -- not the
    # frozen count from finalize time.
    assert recorded_slot_counts == [(target.max_num_tokens, slots_at_finalize + 1)]
    assert target._runtimes == [(target.max_num_tokens, "runtime")]

    # A second call must not rebuild.
    target._ensure_runtimes()
    assert len(recorded_slot_counts) == 1


def _record_mega_moe_v2(monkeypatch) -> list[dict]:
    """Stand in AITER's `MegaMoEV2` and return the kwargs of every instance
    `get_runtime()` builds."""
    calls: list[dict] = []

    class FakeMegaMoEV2:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    fake_mod = ModuleType("aiter.ops.flydsl.kernels.mega_moe")
    fake_mod.MegaMoEV2 = FakeMegaMoEV2  # ty: ignore[missing-attribute]
    monkeypatch.setattr(mega_moe_module, "on_gfx942", lambda: False, raising=False)
    monkeypatch.setattr(DeepseekV4AiterMegaMoEExperts, "_runtime_cache", {})
    for name in (
        "aiter",
        "aiter.ops",
        "aiter.ops.flydsl",
        "aiter.ops.flydsl.kernels",
    ):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.kernels.mega_moe", fake_mod)
    monkeypatch.setattr(
        torch.accelerator, "current_device_index", lambda: 0, raising=False
    )
    monkeypatch.setattr(DeepseekV4AiterMegaMoEExperts, "_layer_slot_counts", {})
    return calls


@pytest.mark.cpu_test
def test_get_runtime_passes_routed_and_slots(monkeypatch):
    """get_runtime() must construct MegaMoEV2 with routed=True (else the fused
    routes are never built) and large_m_state_slots sized from the shared-layer
    count."""
    calls = _record_mega_moe_v2(monkeypatch)
    # Two layers share the runtime shape, so large_m_state_slots must be 2.
    a = _make_experts(monkeypatch, max_num_batched_tokens=128)
    b = _make_experts(monkeypatch, max_num_batched_tokens=128)
    assert b.layer_slot == a.layer_slot + 1
    # A drafter with a different runtime shape must NOT inflate the target's
    # slot count (else its arena goes over budget and the route is dropped).
    drafter = _make_experts(monkeypatch, num_experts=4, max_num_batched_tokens=128)
    assert drafter.layer_slot == 0
    b.get_runtime(128)

    assert len(calls) == 1
    assert calls[0]["routed"] is True
    assert calls[0]["large_m_state_slots"] == 2
    assert "small_m_mtprs" not in calls[0]


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "activation, quant", [("default", "a8w4"), ("mxfp8", "a8w4"), ("mxfp4", "a4w4")]
)
def test_moe_activation_selects_mega_moe_quant(monkeypatch, activation, quant):
    """`quantization_config.moe.activation` picks MegaMoEV2's quant; unset
    keeps the MXFP8 (a8w4) default."""
    calls = _record_mega_moe_v2(monkeypatch)
    spec = None if activation == "default" else QuantSpec(activation=activation)
    with layer_target_spec_scope(spec):
        experts = _make_experts(monkeypatch, max_num_batched_tokens=128)
    experts.get_runtime(128)
    assert calls[0]["quant"] == quant


@pytest.mark.cpu_test
def test_draft_keeps_a8w4_under_mxfp4_activation(monkeypatch):
    """A speculative draft's MegaMoE layers (built under its speculator's model
    tag) keep the MXFP8 activations they ship with when the target runs A4W4,
    and get their own runtime."""
    calls = _record_mega_moe_v2(monkeypatch)
    with layer_target_spec_scope(QuantSpec(activation="mxfp4")):
        target = _make_experts(monkeypatch, max_num_batched_tokens=128)
        with set_model_tag("dspark_head"):
            draft = _make_experts(monkeypatch, max_num_batched_tokens=128)
    assert (target.quant, draft.quant) == ("a4w4", "a8w4")
    target.get_runtime(128)
    draft.get_runtime(128)
    assert [c["quant"] for c in calls] == ["a4w4", "a8w4"]


@pytest.mark.cpu_test
def test_cli_moe_activation_reaches_target_but_not_draft(monkeypatch):
    """`--quantization-config.moe.activation mxfp4` reaches MegaMoE through the
    global `quantization_config.moe` (no per-layer `targets` spec): under that
    config the target builds A4W4 layers, and a draft, built with the same
    config under its speculator's model tag, keeps A8W4."""
    from vllm.config import set_current_vllm_config
    from vllm.config.quantization import resolve_quantization_config
    from vllm.engine.arg_utils import EngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(["--quantization-config.moe.activation", "mxfp4"])
    # What `EngineArgs.__post_init__` stores as `ModelConfig.quantization_config`.
    quantization_config = resolve_quantization_config(
        args.quantization, args.quantization_config
    )
    assert isinstance(quantization_config, QuantizationConfigArgs)

    calls = _record_mega_moe_v2(monkeypatch)
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(quantization_config=quantization_config)
    )
    with set_current_vllm_config(vllm_config):
        target = _make_experts(monkeypatch, max_num_batched_tokens=128)
        with set_model_tag("dspark_head"):
            draft = _make_experts(monkeypatch, max_num_batched_tokens=128)
    assert (target.quant, draft.quant) == ("a4w4", "a8w4")
    target.get_runtime(128)
    draft.get_runtime(128)
    assert [c["quant"] for c in calls] == ["a4w4", "a8w4"]


@pytest.mark.cpu_test
@pytest.mark.parametrize("activation", [None, "fp8_per_token"])
def test_unsupported_moe_activation_rejected(monkeypatch, activation):
    """MegaMoE runs MXFP8 or MXFP4 activations only; BF16 (`null`) and other
    keys fail at construction instead of being ignored."""
    with (
        layer_target_spec_scope(QuantSpec(activation=activation)),
        pytest.raises(ValueError, match="moe.activation"),
    ):
        _make_experts(monkeypatch)


@pytest.mark.cpu_test
def test_a4w4_experts_keep_fused_ep8_off(monkeypatch):
    """amd_kernels `fused_ep8` runs MXFP8 activations, so A4W4 layers must not
    take it: their decode-sized steps would silently run a8w4."""
    monkeypatch.setattr(akr_experts, "on_gfx942", lambda: False, raising=False)
    with layer_target_spec_scope(QuantSpec(activation="mxfp4")):
        experts = _make_experts(monkeypatch)
    _finalize_on_cpu(monkeypatch, experts)
    ROUTES.reset()
    try:
        akr_experts.post_load(experts, draft=False)
        assert "fused_ep8" in ROUTES.failed()
        assert experts.akr is None
    finally:
        ROUTES.reset()


def _install_gfx942_protocol_stub(monkeypatch) -> None:
    """Provide `aiter.ops.flydsl.kernels.mega_moe_gfx942.protocol` when AITER
    is not installed (e.g. CPU/CUDA CI); keep the real AITER module on ROCm."""
    try:
        import aiter.ops.flydsl.kernels.mega_moe_gfx942.protocol  # noqa: F401

        return
    except ImportError:
        pass

    layers = {
        (4096, 2048): (256, (6, 8)),
        (5120, 2304): (384, (6,)),
        (4096, 4096): (256, (8,)),
    }
    proto = ModuleType("aiter.ops.flydsl.kernels.mega_moe_gfx942.protocol")
    proto.EP_SIZES = (4, 8)  # ty: ignore[missing-attribute]
    proto.layer_takes = (  # ty: ignore[missing-attribute]
        lambda model_dim, inter_dim, experts, topk: (
            0
            < (spec := layers.get((model_dim, inter_dim), (0, ())))[0]
            <= experts
            <= spec[0] + spec[0] // 2
            and topk in spec[1]
        )
    )
    for name in (
        "aiter",
        "aiter.ops",
        "aiter.ops.flydsl",
        "aiter.ops.flydsl.kernels",
        "aiter.ops.flydsl.kernels.mega_moe_gfx942",
    ):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, proto.__name__, proto)


def _gfx942_vllm_config(
    *,
    ep_size: int = 8,
    experts: int = 384,
    topk: int = 6,
    enable_eplb: bool = False,
    redundant: int = 0,
):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                expert_dtype="fp4",
                hidden_size=5120,
                moe_intermediate_size=2304,
                n_routed_experts=experts,
                num_experts_per_tok=topk,
            )
        ),
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            all2all_backend="mori",
            mori_ep_v2=False,
            enable_eplb=enable_eplb,
            expert_placement_strategy="linear",
            world_size_across_dp=ep_size,
            eplb_config=SimpleNamespace(
                num_redundant_experts=redundant, initial_placement=None
            ),
        ),
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("ep_size", "enable_eplb", "redundant"),
    [(4, False, 0), (8, False, 0), (8, True, 16)],
)
def test_mega_moe_validation_accepts_gfx942_target(
    monkeypatch, ep_size, enable_eplb, redundant
):
    _install_gfx942_protocol_stub(monkeypatch)
    monkeypatch.setattr(
        model_module.rocm_aiter_ops, "is_fused_moe_enabled", lambda: True
    )
    monkeypatch.setattr(model_module, "on_gfx950", lambda: False)
    monkeypatch.setattr(model_module, "on_gfx942", lambda: True, raising=False)
    cfg = _gfx942_vllm_config(
        ep_size=ep_size, enable_eplb=enable_eplb, redundant=redundant
    )
    model_module._validate_aiter_mega_moe_config(cfg, supports_eplb=True)


@pytest.mark.cpu_test
@pytest.mark.parametrize("ep_size", [2, 16])
def test_mega_moe_validation_rejects_gfx942_topology(monkeypatch, ep_size):
    _install_gfx942_protocol_stub(monkeypatch)
    monkeypatch.setattr(
        model_module.rocm_aiter_ops, "is_fused_moe_enabled", lambda: True
    )
    monkeypatch.setattr(model_module, "on_gfx950", lambda: False)
    monkeypatch.setattr(model_module, "on_gfx942", lambda: True, raising=False)
    cfg = _gfx942_vllm_config(ep_size=ep_size)
    with pytest.raises(NotImplementedError, match="EP4 or EP8.*auto MoE backend"):
        model_module._validate_aiter_mega_moe_config(cfg, supports_eplb=True)


@pytest.mark.cpu_test
def test_gfx942_rejects_incompatible_geometry_and_a4w4_before_shuffle(monkeypatch):
    _install_gfx942_protocol_stub(monkeypatch)
    monkeypatch.setattr(mega_moe_module, "on_gfx942", lambda: True, raising=False)

    def unexpected_shuffle(*args, **kwargs):
        raise AssertionError("weight shuffle must not run for rejected gfx942 configs")

    monkeypatch.setattr(
        mega_moe_module.rocm_aiter_ops,
        "shuffle_weight_a16w4",
        unexpected_shuffle,
        raising=False,
    )
    with torch.device("meta"):
        dspark_experts = _make_experts(
            monkeypatch,
            ep_size=4,
            num_experts=128,
            top_k=3,
            hidden_size=5120,
            intermediate_size=2304,
        )
        with layer_target_spec_scope(QuantSpec(activation="mxfp4")):
            a4w4_experts = _make_experts(
                monkeypatch,
                ep_size=8,
                num_experts=384,
                top_k=6,
                hidden_size=5120,
                intermediate_size=2304,
            )

    with pytest.raises(NotImplementedError, match="supported.*auto MoE backend"):
        dspark_experts.finalize_weights()
    with pytest.raises(NotImplementedError, match="mxfp8 activations"):
        a4w4_experts.finalize_weights()


@pytest.mark.cpu_test
def test_gfx942_finalize_runtime_and_forward_binding(monkeypatch):
    """gfx942 preshuffles w13 with gate_up=False, runs prepare_weights into a
    single runtime capacity, builds MegaMoEGfx942 with small_m_mtprs=(128,),
    and binds weights via bind_weights() on forward."""
    _install_gfx942_protocol_stub(monkeypatch)
    monkeypatch.setattr(mega_moe_module, "on_gfx942", lambda: True, raising=False)
    monkeypatch.setattr(DeepseekV4AiterMegaMoEExperts, "_runtime_cache", {})
    monkeypatch.setattr(
        torch.accelerator, "current_device_index", lambda: 0, raising=False
    )

    shuffle_gate_up_flags: list[tuple[str, bool]] = []
    monkeypatch.setattr(
        mega_moe_module.rocm_aiter_ops,
        "shuffle_weight_a16w4",
        lambda w, tile, gate_up: shuffle_gate_up_flags.append(("w", gate_up)) or w,
        raising=False,
    )
    monkeypatch.setattr(
        mega_moe_module.rocm_aiter_ops,
        "shuffle_scale_a16w4",
        lambda s, n, gate_up: shuffle_gate_up_flags.append(("s", gate_up)) or s,
        raising=False,
    )

    runtime_calls: list[dict] = []
    bound_calls: list[tuple] = []

    class FakeMegaMoEGfx942:
        small_m_mtpr = 128

        def __init__(self, **kwargs):
            runtime_calls.append(kwargs)

        @staticmethod
        def prepare_weights(w1, w1_s, w2, w2_s):
            return (
                w1,
                torch.zeros(w1_s.shape[0] * (w1_s.shape[1] + 4), dtype=torch.uint8),
                w2,
                torch.zeros(w2_s.shape[0] * (w2_s.shape[1] + 4), dtype=torch.uint8),
            )

        def bind_weights(self, w1, w1_s, w2, w2_s):
            bound_calls.append((w1, w1_s, w2, w2_s))

        def select_layer_state(self, slot):
            pass

        def forward(self, x, wts, ids, **kwargs):
            self.last_kwargs = kwargs
            return x

    gfx942_mod = sys.modules.get("aiter.ops.flydsl.kernels.mega_moe_gfx942")
    if gfx942_mod is None:
        gfx942_mod = ModuleType("aiter.ops.flydsl.kernels.mega_moe_gfx942")
        monkeypatch.setitem(sys.modules, gfx942_mod.__name__, gfx942_mod)
    monkeypatch.setattr(gfx942_mod, "MegaMoEGfx942", FakeMegaMoEGfx942, raising=False)

    mega_cfg = ModuleType("aiter.ops.flydsl.kernels.mega_moe.mega_moe_config")
    mega_cfg.FIXED_SLOT_MAX_MTPR = 255  # ty: ignore[missing-attribute]
    for name in (
        "aiter",
        "aiter.ops",
        "aiter.ops.flydsl",
        "aiter.ops.flydsl.kernels",
        "aiter.ops.flydsl.kernels.mega_moe",
    ):
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, mega_cfg.__name__, mega_cfg)

    with torch.device("meta"):
        experts = _make_experts(
            monkeypatch,
            ep_size=8,
            num_experts=384,
            top_k=6,
            hidden_size=5120,
            intermediate_size=2304,
            max_num_batched_tokens=4096,
        )
        experts.finalize_weights()

    assert shuffle_gate_up_flags == [
        ("w", False),
        ("s", False),
        ("w", False),
        ("s", False),
    ]
    assert experts._capacities == [4096]
    with pytest.raises(NotImplementedError, match="Reloading weights"):
        experts.finalize_weights()

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(mega_moe_module, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        mega_moe_module,
        "get_forward_context",
        lambda: SimpleNamespace(
            dp_metadata=SimpleNamespace(num_tokens_across_dp_cpu=torch.tensor([4, 32]))
        ),
    )
    hidden = torch.zeros((4, 5120), device="meta", dtype=torch.bfloat16)
    weights = torch.zeros((4, 6), device="meta", dtype=torch.float32)
    ids = torch.zeros((4, 6), device="meta", dtype=torch.int32)
    out = experts.forward(hidden, weights, ids)

    assert out is hidden
    assert len(runtime_calls) == 1
    assert runtime_calls[0]["small_m_mtprs"] == (128,)
    assert "routed" not in runtime_calls[0]
    assert "large_m_state_slots" not in runtime_calls[0]
    assert len(bound_calls) == 1
    assert bound_calls[0][1] is experts.w13_weight_scale
    assert experts._runtimes[0][1].last_kwargs == {"max_tokens": 32}


@pytest.mark.cpu_test
def test_gfx942_eplb_expert_weights_split_fd2_deltas_and_tail_exponents(monkeypatch):
    """MegaMoEGfx942 `prepare_weights()` stores 1-D `fd2` scales globally as
    `[all experts' delta bytes | all experts' int32 tail exponents]`. Swapping
    experts via `get_expert_weights()` must keep each expert's delta bytes and
    int32 tail exponents intact without mixing across that boundary."""
    experts = _make_experts(monkeypatch, ep_size=2, num_experts=4)
    for prefix, rows, k_dim in (
        ("w13", 2 * INTER, HIDDEN),
        ("w2", HIDDEN, INTER),
    ):
        delta_per_expert = rows * (k_dim // 32)
        deltas = torch.cat(
            [
                torch.full((delta_per_expert,), 11 + slot, dtype=torch.uint8)
                for slot in range(2)
            ]
        )
        tails = torch.cat(
            [torch.full((rows,), 1000 + slot, dtype=torch.int32) for slot in range(2)]
        )
        fd2_scale = torch.cat([deltas, tails.view(torch.uint8)])
        setattr(
            experts,
            f"{prefix}_weight_scale",
            torch.nn.Parameter(fd2_scale, requires_grad=False),
        )

    views = experts.get_expert_weights()
    assert len(views) == 6
    for view in views:
        assert view.shape[0] == 2
        assert view.is_contiguous()
        tmp = view[0].clone()
        view[0].copy_(view[1])
        view[1].copy_(tmp)

    for prefix, rows, k_dim in (
        ("w13", 2 * INTER, HIDDEN),
        ("w2", HIDDEN, INTER),
    ):
        scale = getattr(experts, f"{prefix}_weight_scale")
        delta_nbytes = 2 * rows * (k_dim // 32)
        swapped_deltas = scale[:delta_nbytes].view(2, -1)
        swapped_tails = scale[delta_nbytes:].view(torch.int32).view(2, rows)
        assert torch.all(swapped_deltas[0] == 12)
        assert torch.all(swapped_deltas[1] == 11)
        assert torch.all(swapped_tails[0] == 1001)
        assert torch.all(swapped_tails[1] == 1000)


@pytest.mark.cpu_test
def test_gfx942_disables_mega_moe_shared_expert_fusion(monkeypatch):
    """MegaMoEGfx942 supports target `top_k=6`, not `top_k=7` fused shared
    experts; `DeepseekV4MoE` must keep the shared expert unfused on gfx942."""
    from vllm.config import CompilationConfig, KernelConfig, set_current_vllm_config
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    _install_gfx942_protocol_stub(monkeypatch)
    monkeypatch.setenv("VLLM_DISABLE_SHARED_EXPERTS_STREAM", "1")
    monkeypatch.setattr(
        model_module.rocm_aiter_ops, "is_fused_moe_enabled", lambda: True
    )
    monkeypatch.setattr(
        model_module.rocm_aiter_ops,
        "is_fusion_moe_shared_experts_enabled",
        lambda: False,
    )
    monkeypatch.setattr(model_module, "on_gfx950", lambda: False)
    monkeypatch.setattr(model_module, "on_gfx942", lambda: True, raising=False)
    monkeypatch.setattr(mega_moe_module, "on_gfx942", lambda: True, raising=False)
    from vllm.distributed import parallel_state

    monkeypatch.setattr(
        parallel_state,
        "_TP",
        SimpleNamespace(rank_in_group=0, world_size=1),
    )
    monkeypatch.setattr(
        model_module,
        "get_ep_group",
        lambda: SimpleNamespace(rank_in_group=0, world_size=8, cpu_group="ep"),
    )
    monkeypatch.setattr(
        mega_moe_module,
        "get_ep_group",
        lambda: SimpleNamespace(rank_in_group=0, world_size=8, cpu_group="ep"),
    )

    monkeypatch.setattr(
        model_module,
        "resolve_layer_fused_shared_expert",
        lambda *args, **kwargs: kwargs.get("moe_backend") == "aiter_mega_moe",
    )
    cfg = _gfx942_vllm_config(ep_size=8)
    cfg.model_config.dtype = torch.bfloat16
    cfg.model_config.quantization_config = None
    cfg.quant_config = SimpleNamespace(
        online_quantization_config=None,
        get_quant_method=lambda layer, prefix: UnquantizedLinearMethod(),
    )
    cfg.kernel_config = KernelConfig(moe_backend="aiter_mega_moe")
    cfg.scheduler_config = SimpleNamespace(max_num_batched_tokens=4096)
    cfg.compilation_config = CompilationConfig(custom_ops=["none"])
    hf = cfg.model_config.hf_config
    hf.swiglu_limit = 10.0
    hf.norm_topk_prob = True
    hf.scoring_func = "sqrtsoftplus"
    hf.routed_scaling_factor = 1.0
    hf.n_shared_experts = 1
    hf.hidden_act = "silu"
    hf.num_hash_layers = 0
    hf.topk_method = "noaux_tc"

    with set_current_vllm_config(cfg), torch.device("meta"):
        moe = DeepseekV4MoE(cfg, prefix="model.layers.3.ffn")

    assert moe.experts.fuse_shared_expert is False
    assert moe.experts.top_k == 6
    assert moe.shared_experts is not None


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "moe_backend, targets, fused",
    [
        ("aiter_mega_moe", None, False),
        ("aiter_mega_moe", {"*shared_experts*": "mxfp8"}, False),
        ("aiter_mega_moe", {"*shared_experts*": "mxfp4"}, True),
        ("aiter", {"*shared_experts*": "mxfp4"}, False),
    ],
)
def test_mega_moe_shared_expert_fusion_requires_mxfp4_target(
    moe_backend, targets, fused
):
    quant_config = DeepseekV4FP8Config(
        is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128]
    )
    quant_config._resolved_expert_dtype = "fp4"
    quant_config.packed_modules_mapping = {"gate_up_proj": ["w1", "w3"]}
    if targets is not None:
        quant_config.online_quantization_config = OnlineQuantizationConfig(
            QuantizationConfigArgs(targets=targets)
        )
    compatible, _ = is_shared_expert_quant_fse_compatible(
        quant_config,
        "model.layers.3.ffn.experts",
        "model.layers.3.ffn.shared_experts",
        moe_backend=moe_backend,
    )
    assert compatible is fused


@pytest.mark.skipif(not current_platform.is_rocm(), reason="Requires ROCm")
def test_shared_expert_route_appended(monkeypatch):
    experts = _make_experts(
        monkeypatch, ep_rank=3, ep_size=8, num_experts=384, fuse_shared_expert=True
    )
    ids = torch.randint(0, 384, (37, 2), device="cuda", dtype=torch.int32)
    ids[::5, 1] = -1
    weights = torch.rand(37, 2, device="cuda")
    out_weights, out_ids = experts.append_shared_expert(weights, ids)

    shared = torch.full((37, 1), 3 * 49 + 48, device="cuda", dtype=torch.int32)
    expected_ids = torch.cat([torch.where(ids >= 0, ids + ids // 48, ids), shared], 1)
    torch.testing.assert_close(out_ids, expected_ids)
    torch.testing.assert_close(
        out_weights, torch.cat([weights, torch.ones(37, 1, device="cuda")], 1)
    )


def _eplb_reference(ids, l2p, replica_count, num_unpadded, record, num_physical):
    """Replica choice and load of `eplb_map_and_record` for one token row
    index per row."""
    rows = torch.arange(ids.shape[0], device=ids.device)[:, None].expand_as(ids)
    valid = (ids >= 0) & (ids < l2p.shape[0])
    safe = torch.where(valid, ids, 0).long()
    hashed = (rows.long() * 2654435769) & 0xFFFFFFFF
    replica = hashed % replica_count[safe].long()
    physical = torch.where(valid, l2p[safe, replica], -1)
    load = torch.zeros(num_physical, dtype=torch.int32, device=ids.device)
    if record:
        counted = physical[(rows < num_unpadded) & (physical >= 0)]
        load.index_add_(0, counted, torch.ones_like(counted, dtype=torch.int32))
    return physical, load


@pytest.mark.skipif(not current_platform.is_rocm(), reason="Requires ROCm")
# top_k 3 and 6 pad the [BLOCK_M, TOPK_P2] tile like the DSpark draft and target
# layers of DeepSeek-V4.1-Flash.
@pytest.mark.parametrize("top_k", [2, 3, 6])
@pytest.mark.parametrize("fuse_shared_expert", [False, True])
@pytest.mark.parametrize("record", [False, True])
def test_eplb_place_experts_matches_reference(
    monkeypatch, fuse_shared_expert, record, top_k
):
    # 384 logical + 16 redundant experts over 8 ranks: 50 routed slots a rank.
    num_logical, num_physical, ep_size, ep_rank = 384, 400, 8, 3
    experts = _make_experts(
        monkeypatch,
        ep_rank=ep_rank,
        ep_size=ep_size,
        num_experts=num_physical,
        num_logical_experts=num_logical,
        fuse_shared_expert=fuse_shared_expert,
        top_k=top_k,
    )
    # Logical 0..15 have a second replica in the redundant slots 384..399.
    replica_count = torch.ones(num_logical, dtype=torch.int64, device="cuda")
    replica_count[:16] = 2
    l2p = torch.full((num_logical, 2), -1, dtype=torch.int64, device="cuda")
    l2p[:, 0] = torch.arange(num_logical, device="cuda")
    l2p[:16, 1] = torch.arange(384, 400, device="cuda")
    load = torch.zeros(num_physical, dtype=torch.int32, device="cuda")
    assert experts.router_eplb_args() is None
    experts.set_eplb_state(0, load[None], l2p[None], replica_count[None])
    num_tokens, num_unpadded = 37, 30
    state = experts.eplb_state
    state.should_record_tensor = torch.tensor(record, device="cuda")
    state.num_unpadded_tokens_tensors = [
        torch.tensor(num_unpadded, dtype=torch.int32, device="cuda")
    ]
    # The router may place the routes only where `place_experts` would do
    # nothing but the mapping, with the current ubatch's unpadded count.
    args = experts.router_eplb_args()
    if fuse_shared_expert:
        assert args is None
    else:
        expected_args = (
            state.logical_to_physical_map,
            state.logical_replica_count,
            state.expert_load_view,
            state.should_record_tensor,
            state.num_unpadded_tokens_tensors[0],
        )
        assert all(a is b for a, b in zip(args, expected_args, strict=True))

    ids = torch.randint(0, 16, (num_tokens, top_k), device="cuda", dtype=torch.int32)
    ids[::5, 1] = -1
    weights = torch.rand(num_tokens, top_k, device="cuda")
    out_weights, out_ids = experts.place_experts(weights, ids)

    physical, expected_load = _eplb_reference(
        ids, l2p, replica_count, num_unpadded, record, num_physical
    )
    torch.testing.assert_close(load, expected_load)
    if not fuse_shared_expert:
        torch.testing.assert_close(out_ids, physical.to(ids.dtype))
        assert out_weights is weights
        return
    routed = 50
    shared = torch.full((num_tokens, 1), ep_rank * (routed + 1) + routed, device="cuda")
    expected_ids = torch.cat(
        [torch.where(physical >= 0, physical + physical // routed, physical), shared],
        1,
    )
    torch.testing.assert_close(out_ids, expected_ids.to(ids.dtype))
    torch.testing.assert_close(
        out_weights, torch.cat([weights, torch.ones(num_tokens, 1, device="cuda")], 1)
    )


@pytest.mark.cpu_test
def test_router_eplb_args_none_when_counting_experts(monkeypatch):
    """Expert counting reads the logical ids `place_experts` receives, so the
    router must not place the routes then."""
    monkeypatch.setenv("VLLM_DSV41_EXPERT_COUNTS", "1")
    experts = _make_experts(monkeypatch, num_experts=4, num_logical_experts=4)
    experts.set_eplb_state(
        0,
        torch.zeros(1, 4, dtype=torch.int32),
        torch.arange(4)[None, :, None],
        torch.ones(1, 4, dtype=torch.int64),
    )
    assert experts.router_eplb_args() is None


@pytest.mark.skipif(not current_platform.is_rocm(), reason="Requires ROCm")
@pytest.mark.parametrize("hash_routing", [False, True])
@pytest.mark.parametrize("num_tokens", [1, 37])
@pytest.mark.parametrize("shared_stream", [False, True])
def test_mega_moe_routing_matches_reference(
    monkeypatch, hash_routing, num_tokens, shared_stream
):
    num_experts, top_k, vocab = 16, 4, 64
    scaling = 2.5
    device = "cuda"
    torch.manual_seed(0)

    class Gate(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.randn(num_experts, HIDDEN, device=device) * 0.1
            self.e_score_correction_bias = (
                None if hash_routing else torch.randn(num_experts, device=device)
            )
            self.tid2eid = (
                torch.stack(
                    [
                        torch.randperm(num_experts, device=device)[:top_k]
                        for _ in range(vocab)
                    ]
                ).to(torch.int32)
                if hash_routing
                else None
            )
            self.bias_vl = None

        def forward(self, x):
            return x.float() @ self.weight.t(), None

    captured = {}

    def experts(x, topk_weights, topk_ids, placed):
        assert not placed
        captured["weights"], captured["ids"] = topk_weights, topk_ids
        return 2 * x

    moe = DeepseekV4MoE.__new__(DeepseekV4MoE)
    torch.nn.Module.__init__(moe)
    moe.gate = Gate()
    moe.experts = experts
    moe.shared_experts = lambda x: 3 * x
    moe.shared_experts_stream = aux_stream() if shared_stream else None
    moe.shared_experts_events = (
        (torch.cuda.Event(), torch.cuda.Event()) if shared_stream else None
    )
    moe.scoring_func = "sqrtsoftplus"
    moe.n_activated_experts = top_k
    moe.renormalize = True
    moe.routed_scaling_factor = scaling
    moe.image_sentinel_lo = 0

    x = torch.randn(num_tokens, HIDDEN, device=device, dtype=torch.bfloat16)
    input_ids = torch.randint(0, vocab, (num_tokens,), device=device)
    out = moe._forward_mega_moe(x, input_ids)

    ids, weights = captured["ids"], captured["weights"]
    assert ids.dtype == torch.int32 and ids.is_contiguous()
    assert weights.dtype == torch.float32 and weights.is_contiguous()

    scores = torch.nn.functional.softplus(x.float() @ moe.gate.weight.t()).sqrt()
    if hash_routing:
        assert moe.gate.tid2eid is not None
        expected_ids = moe.gate.tid2eid[input_ids].long()
    else:
        expected_ids = (scores + moe.gate.e_score_correction_bias).topk(top_k).indices
    expected_weights = scores.gather(1, expected_ids)
    expected_weights *= scaling / expected_weights.sum(dim=-1, keepdim=True)

    order = ids.long().sort(dim=-1).indices
    expected_order = expected_ids.sort(dim=-1).indices
    torch.testing.assert_close(
        ids.long().gather(1, order), expected_ids.gather(1, expected_order)
    )
    torch.testing.assert_close(
        weights.gather(1, order),
        expected_weights.gather(1, expected_order),
        rtol=1e-3,
        atol=1e-4,
    )
    torch.testing.assert_close(out, 5 * x)
