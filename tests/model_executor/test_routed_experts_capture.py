# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import types
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from vllm.config import (
    AuxOutputConfig,
    CUDAGraphMode,
    DeviceConfig,
    ModelConfig,
    VllmConfig,
)
from vllm.config.compilation import CompilationMode
from vllm.distributed.aux_output_connector.connector import (
    AuxOutputConnectorMetadata,
)
from vllm.distributed.eplb.eplb_state import EplbLayerState
from vllm.forward_context import (
    BatchDescriptor,
    DPMetadata,
    ForwardContext,
    get_forward_context,
    override_forward_context,
    set_forward_context,
)
from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
from vllm.model_executor.layers.fused_moe.experts.cpu_int4_moe import CPUExpertsInt4
from vllm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEKernelMonolithicImpl,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
    MoEPrepareAndFinalizeNoDPEPMonolithic,
)
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    RoutedExpertsCapturer,
    RoutedExpertsSink,
    bind_routed_experts_capturer,
)
from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheGroup,
    MLAAttentionSpec,
)
from vllm.v1.worker.gpu import pcp_manager as pcp_manager_module
from vllm.v1.worker.gpu.pcp_manager import PCPManager

pytestmark = pytest.mark.cpu_test

_REC_MODULE = "vllm.model_executor.layers.fused_moe.routed_experts_capturer"


def _forward_context(**kwargs):
    return ForwardContext(
        no_compile_layers={}, attn_metadata={}, slot_mapping={}, **kwargs
    )


def _capturer_with_buffer(
    *,
    max_tokens: int = 8,
    num_layers: int = 4,
    num_experts_per_tok: int = 2,
    dp_rank: int = 0,
    tp_size: int = 1,
    pcp_size: int = 1,
    pcp_rank: int = 0,
    use_ep: bool = True,
    dtype: torch.dtype = torch.int32,
) -> RoutedExpertsCapturer:
    # Bypass __init__ so the test can use a CPU buffer and skip the
    # VllmConfig dependency. The CUDA device-tensor allocation in the
    # real constructor is not what we are exercising here.
    c = RoutedExpertsCapturer.__new__(RoutedExpertsCapturer)
    c.dp_rank = dp_rank
    c.tp_size = tp_size
    c.restore_rows = c._restore_local_topk_ids
    c.output_dtype = torch.uint8
    c.device_buffer = torch.full(
        (max_tokens, num_layers, num_experts_per_tok),
        -1,
        dtype=dtype,
    )
    c.pcp_size = pcp_size
    c.pcp_rank = pcp_rank
    c.use_ep = use_ep
    return c


class DummyRouter(BaseRouter):
    @property
    def routing_method_type(self) -> RoutingMethodType:
        return RoutingMethodType.TopK

    def _compute_routing(
        self, hidden_states, router_logits, indices_type, *, input_ids=None
    ):
        topk_ids = torch.tensor([[1, 2], [3, 4]], dtype=torch.int64)
        topk_weights = torch.ones_like(topk_ids, dtype=torch.float32)
        return topk_weights, topk_ids

    def _apply_eplb_mapping(self, topk_ids: torch.Tensor) -> torch.Tensor:
        # Make mapping observable without requiring CUDA EPLB path.
        return topk_ids + 10


def _make_router(eplb_state: EplbLayerState | None = None) -> DummyRouter:
    return DummyRouter(
        top_k=2,
        global_num_experts=16,
        eplb_state=eplb_state,
    )


def _make_modular_routed_experts():
    return types.SimpleNamespace(
        quant_method=types.SimpleNamespace(is_monolithic=False),
    )


def _full_attention_kv_group(
    spec_type: type[AttentionSpec] = AttentionSpec,
) -> KVCacheGroup:
    full_attention = spec_type(
        block_size=16,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )
    return KVCacheGroup.from_layers(
        {"layer": FullAttentionManager.layer_config(full_attention)}
    )


class _CaptureSource(torch.nn.Module):
    def __init__(self, layer_id):
        super().__init__()
        self.layer_id = layer_id
        self.capture_fn = None

    def forward(self, ids):
        assert self.capture_fn is not None
        self.capture_fn(ids)


class _CaptureRestorer(_CaptureSource):
    def __init__(self, layer_id):
        super().__init__(layer_id)
        self.restore_calls = 0

    def restore_routed_experts_rows(self, ids, ctx):
        self.restore_calls += 1
        assert ctx.batch_descriptor is not None
        start = ctx.additional_kwargs["start"]
        return ids[start : start + ctx.batch_descriptor.num_tokens]


@pytest.mark.parametrize("eplb_enabled", [False, True])
def test_base_router_capture_pre_eplb_mapping(eplb_enabled):
    eplb_state = None
    if eplb_enabled:
        eplb_state = EplbLayerState()
        eplb_state.expert_load_view = torch.zeros(32, dtype=torch.int64)
        eplb_state.logical_to_physical_map = torch.arange(32).view(32, 1)
        eplb_state.logical_replica_count = torch.ones(32, dtype=torch.int64)
        eplb_state.should_record_tensor = torch.ones((), dtype=torch.bool)
        eplb_state.num_unpadded_tokens_tensors = [torch.tensor(0, dtype=torch.int32)]
    router = _make_router(eplb_state)

    captured = []

    def capture_fn(ids):
        captured.append(ids.clone())

    router.set_capture_fn(capture_fn)
    topk_weights, topk_ids = router.select_experts(
        hidden_states=torch.empty(1),
        router_logits=torch.empty(1),
    )

    assert topk_weights.shape == topk_ids.shape
    assert len(captured) == 1
    assert torch.equal(captured[0], torch.tensor([[1, 2], [3, 4]]))
    assert torch.equal(topk_ids, torch.tensor([[11, 12], [13, 14]]))


def test_public_binding_binds_target_model_router(monkeypatch):
    class DummyFusedMoE:
        def __init__(self, layer_id):
            self.layer_id = layer_id
            self.router = _make_router()
            self._quant_method = _make_modular_routed_experts().quant_method

    target_module = DummyFusedMoE(layer_id=7)

    import vllm.model_executor.layers.fused_moe.layer as fused_moe_layer

    monkeypatch.setattr(fused_moe_layer, "MoERunner", DummyFusedMoE)
    calls = []
    capturer = types.SimpleNamespace(capture=lambda *args: calls.append(args))

    bind_routed_experts_capturer(
        types.SimpleNamespace(modules=lambda: [target_module]), capturer
    )

    assert target_module.router.capture_fn is not None
    topk_ids = torch.tensor([[5, 6]])
    target_module.router.capture_fn(topk_ids)
    assert calls == [(7, topk_ids)]


def test_public_binding_supports_direct_capture_source():
    class DirectCaptureSource(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_id = 3
            self.capture_fn = None

    source = DirectCaptureSource()
    calls = []
    capturer = types.SimpleNamespace(capture=lambda *args: calls.append(args))

    bind_routed_experts_capturer(source, capturer)

    assert source.capture_fn is not None
    topk_ids = torch.tensor([[1, 2]])
    source.capture_fn(topk_ids)
    assert calls == [(3, topk_ids)]


def _cpu_capturer(tmp_path, monkeypatch):
    from transformers import MixtralConfig

    from vllm.platforms.cpu import CpuPlatform

    MixtralConfig(
        architectures=["MixtralForCausalLM"],
        num_hidden_layers=4,
        num_local_experts=16,
        num_experts_per_tok=2,
    ).save_pretrained(tmp_path)
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path),
            dtype="float32",
            max_model_len=32,
            enforce_eager=True,
            skip_tokenizer_init=True,
        ),
        device_config=DeviceConfig(device="cpu"),
    )
    monkeypatch.setattr(f"{_REC_MODULE}.current_platform", CpuPlatform())
    return RoutedExpertsCapturer(8, config)


def test_custom_restorer_writes_returned_rows(tmp_path, monkeypatch):
    """Capture writes the rows returned by the backend's single restorer."""
    capturer = _cpu_capturer(tmp_path, monkeypatch)
    capturer.device_buffer.fill_(-1)
    source = _CaptureRestorer(0)
    bind_routed_experts_capturer(source, capturer)

    ids = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int32)
    original = ids.clone()
    ctx = _forward_context(
        batch_descriptor=BatchDescriptor(num_tokens=2),
        additional_kwargs={"start": 1},
    )
    with override_forward_context(ctx):
        source(ids)

    expected = torch.full_like(capturer.device_buffer, -1)
    expected[:2, 0] = original[1:3]
    torch.testing.assert_close(capturer.device_buffer, expected)
    torch.testing.assert_close(ids, original)
    assert source.restore_calls == 1


def test_shared_restorer_uses_current_context_for_each_layer(tmp_path, monkeypatch):
    """The same callback handles distinct layers and reads each forward's context."""
    capturer = _cpu_capturer(tmp_path, monkeypatch)
    model = torch.nn.ModuleList([_CaptureRestorer(0), _CaptureRestorer(1)])
    bind_routed_experts_capturer(model, capturer)
    ids_by_layer = (
        torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int32),
        torch.tensor([[7, 8], [9, 10], [11, 12]], dtype=torch.int32),
    )

    for start, rows in ((0, 2), (2, 1)):
        capturer.device_buffer.fill_(-1)
        ctx = _forward_context(
            batch_descriptor=BatchDescriptor(num_tokens=rows),
            additional_kwargs={"start": start},
        )
        with override_forward_context(ctx):
            for source, ids in zip(model, ids_by_layer, strict=True):
                source(ids)

        expected = torch.full_like(capturer.device_buffer, -1)
        for layer_id, ids in enumerate(ids_by_layer):
            expected[:rows, layer_id] = ids[start : start + rows]
        torch.testing.assert_close(capturer.device_buffer, expected)

    assert model[0].restore_calls == 4
    assert model[1].restore_calls == 0


def test_compact_layers_give_each_bound_layer_a_row(tmp_path, monkeypatch):
    """Compact rows follow the bound layer ids in order; unbound layers get none."""
    capturer = _cpu_capturer(tmp_path, monkeypatch)
    model = torch.nn.ModuleList([_CaptureSource(3), _CaptureSource(1)])
    capturer.set_capture_layers(bind_routed_experts_capturer(model, capturer))

    with override_forward_context(_forward_context()):
        model[0](torch.tensor([[1, 2]], dtype=torch.int32))
        model[1](torch.tensor([[3, 4]], dtype=torch.int32))

    assert capturer.shape_per_token == (2, 2)
    assert capturer.snapshot_routing_data(1).tolist() == [[[3, 4], [1, 2]]]


def test_compact_layers_reject_a_repeated_layer_id(tmp_path, monkeypatch):
    """Two captures of one layer id would overwrite each other's compact row."""
    capturer = _cpu_capturer(tmp_path, monkeypatch)
    model = torch.nn.ModuleList([_CaptureSource(1), _CaptureSource(1)])
    layer_ids = bind_routed_experts_capturer(model, capturer)

    with pytest.raises(ValueError, match="one routed-experts capture per layer"):
        capturer.set_capture_layers(layer_ids)


_SINK_CONFIG = SimpleNamespace(
    use_ep=False,
    dp_size=1,
    pcp_size=1,
    ep_size=1,
    max_num_tokens=4,
    experts_per_token=2,
    device="cpu",
)


class _ToyMonolithicExperts(CPUExpertsInt4):
    """A monolithic kernel instance, as a weight reload rebuilds it: routes
    token t to experts (t + offset, t + offset + 1)."""

    moe_config = _SINK_CONFIG
    quant_config = None

    def __init__(self, offset: int = 0):
        self.offset = offset

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    @staticmethod
    def supports_routing_replay_capture() -> bool:
        return True

    def apply(self, hidden_states, *args, routing_replay_out=None, **kwargs):
        if routing_replay_out is not None:
            t = torch.arange(hidden_states.shape[0])
            routing_replay_out[: len(t)] = torch.stack([t, t + 1], 1) + self.offset
        return hidden_states


class _ToyMonolithicExpertsWithoutCapture(_ToyMonolithicExperts):
    @staticmethod
    def supports_routing_replay_capture() -> bool:
        return False


class _MonolithicMoE:
    """The parts of a MoE layer that capture binding reads."""

    layer_id = 5

    def __init__(self, experts: _ToyMonolithicExperts):
        self.router = _make_router()
        kernel = SimpleNamespace(impl=SimpleNamespace(fused_experts=experts))
        self._quant_method = SimpleNamespace(is_monolithic=True, moe_kernel=kernel)
        self.routed_experts = SimpleNamespace(
            quant_method=self._quant_method, routing_sink=None
        )


def _bind_monolithic(
    monkeypatch, experts: _ToyMonolithicExperts, capture
) -> _MonolithicMoE:
    import vllm.model_executor.layers.fused_moe.layer as fused_moe_layer

    monkeypatch.setattr(fused_moe_layer, "MoERunner", _MonolithicMoE)
    layer = _MonolithicMoE(experts)
    bind_routed_experts_capturer(
        SimpleNamespace(modules=lambda: [layer]),
        SimpleNamespace(capture=capture),
    )
    return layer


def test_public_binding_gives_monolithic_layers_a_sink(monkeypatch):
    """A monolithic kernel routes internally, so binding gives the layer, which
    outlives kernel rebuilds, a sink that captures under its layer id."""
    calls = []
    layer = _bind_monolithic(
        monkeypatch, _ToyMonolithicExperts(), lambda *args: calls.append(args)
    )
    ids = torch.tensor([[1, 2]])
    layer.routed_experts.routing_sink.capture_fn(ids)
    assert calls == [(_MonolithicMoE.layer_id, ids)]


def test_public_binding_rejects_monolithic_without_replay_support(monkeypatch):
    with pytest.raises(ValueError, match="monolithic MoE kernel"):
        _bind_monolithic(monkeypatch, _ToyMonolithicExpertsWithoutCapture(), Mock())


@pytest.mark.parametrize(
    ("use_ep", "dp_size", "pcp_size", "ep_size", "rows"),
    [
        (False, 1, 1, 1, 4),
        (False, 2, 1, 4, 8),
        (True, 2, 1, 4, 16),
        (False, 1, 2, 1, 8),
        (False, 2, 2, 1, 16),
        (True, 1, 2, 4, 16),
    ],
    ids=["single-rank", "dp", "ep", "pcp", "dp-pcp", "ep-pcp"],
)
def test_routed_experts_sink_holds_a_dispatched_batch(
    use_ep, dp_size, pcp_size, ep_size, rows
):
    """One int16 buffer, allocated once, large enough for the batch the kernel
    sees after a DP, PCP or EP gather."""
    config = SimpleNamespace(
        **{
            **vars(_SINK_CONFIG),
            "use_ep": use_ep,
            "dp_size": dp_size,
            "pcp_size": pcp_size,
            "ep_size": ep_size,
        }
    )
    sink = RoutedExpertsSink(config, Mock())

    assert sink.buffer.shape == (rows, 2) and sink.buffer.dtype == torch.int16


def test_monolithic_capture_survives_kernel_rebuilds():
    """The bug in #59449: a weight reload rebuilds the kernel. Through the
    production kernel path, the layer's sink captures what the current kernel
    routed, before and after a rebuild, and a rebuilt kernel that cannot
    capture is refused instead of leaving stale rows."""
    captured = []
    sink = RoutedExpertsSink(_SINK_CONFIG, lambda ids: captured.append(ids.tolist()))

    def forward(experts: _ToyMonolithicExperts) -> None:
        kernel = FusedMoEKernelMonolithicImpl(
            MoEPrepareAndFinalizeNoDPEPMonolithic(), experts
        )
        kernel.apply(
            torch.zeros(3, 8),
            w1=None,
            w2=None,
            router_logits=torch.zeros(3, 16),
            activation=None,
            global_num_experts=16,
            expert_map=None,
            apply_router_weight_on_input=False,
            routing_sink=sink,
        )

    for offset in (0, 7):  # the kernel before and after a reload
        forward(_ToyMonolithicExperts(offset))
        assert captured[-1] == [[t + offset, t + offset + 1] for t in range(3)]
    with pytest.raises(ValueError, match="not supported"):
        forward(_ToyMonolithicExpertsWithoutCapture())


def test_routed_experts_capturer_single_dp_no_metadata():
    """dp_metadata is None: capture writes the full topk_ids rows."""
    capturer = _capturer_with_buffer(dp_rank=0)
    topk = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int32)
    ctx = _forward_context()
    with patch(f"{_REC_MODULE}.get_forward_context", return_value=ctx):
        capturer.capture(layer_id=0, topk_ids=topk)
    assert torch.equal(capturer.device_buffer[:3, 0, :], topk)
    assert capturer.device_buffer[3, 0, 0].item() == -1


@pytest.mark.parametrize("tp_size, num_tokens", [(2, 6), (2, 3), (2, 1), (4, 2)])
@pytest.mark.parametrize(
    "cg_mode", [CUDAGraphMode.NONE, CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE]
)
def test_single_dp_ep_capture_restores_tp_shards(tp_size, num_tokens, cg_mode):
    """Capture all current rows after model-level SP, including buffer reuse."""
    capturer = _capturer_with_buffer(tp_size=tp_size)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            tensor_parallel_size=tp_size,
            enable_expert_parallel=True,
            use_sequence_parallel_moe=False,
            is_moe_model=True,
        ),
        compilation_config=SimpleNamespace(
            fast_moe_cold_start=False, static_forward_context={}
        ),
    )
    tp_group = Mock()
    shard_n = (num_tokens + tp_size - 1) // tp_size
    with (
        set_forward_context(
            None,
            config,
            num_tokens=num_tokens,
            cudagraph_runtime_mode=cg_mode,
        ),
        patch(f"{_REC_MODULE}.get_tp_group", return_value=tp_group),
    ):
        assert get_forward_context().dp_metadata is None
        for offset in (20, 1):
            expected = torch.arange(num_tokens * 2, dtype=torch.int32).reshape(-1, 2)
            expected += offset
            padded = torch.full((shard_n * tp_size, 2), 99, dtype=torch.int32)
            padded[:num_tokens] = expected
            tp_group.all_gather.return_value = padded
            capturer.capture(0, padded[:shard_n])
            assert torch.equal(
                capturer.snapshot_routing_data(num_tokens)[:, 0].int(), expected
            )
            assert (capturer.device_buffer[num_tokens:, 0] == -1).all()
    if num_tokens == 1:
        tp_group.all_gather.assert_not_called()
    else:
        assert tp_group.all_gather.call_count == 2


@pytest.mark.parametrize("num_tokens, num_rows", [(6, 6), (3, 4), (0, 0)])
def test_single_dp_tp_capture_does_not_regather_full_batch(num_tokens, num_rows):
    capturer = _capturer_with_buffer(tp_size=2)
    topk = torch.arange(num_rows * 2, dtype=torch.int32).reshape(-1, 2)
    ctx = _forward_context(batch_descriptor=BatchDescriptor(num_tokens=num_tokens))
    with (
        patch(f"{_REC_MODULE}.get_forward_context", return_value=ctx),
        patch(f"{_REC_MODULE}.get_tp_group") as get_tp_group,
    ):
        capturer.capture(0, topk)
    get_tp_group.assert_not_called()
    assert torch.equal(capturer.device_buffer[:num_tokens, 0], topk[:num_tokens])
    assert (capturer.device_buffer[num_tokens:, 0] == -1).all()


@pytest.mark.parametrize("num_tokens, num_rows", [(6, 2), (0, 1)])
def test_single_dp_tp_capture_rejects_unexpected_batch_without_writing(
    num_tokens, num_rows
):
    capturer = _capturer_with_buffer(tp_size=2)
    topk = torch.ones(num_rows, 2, dtype=torch.int32)
    ctx = _forward_context(batch_descriptor=BatchDescriptor(num_tokens=num_tokens))
    with (
        patch(f"{_REC_MODULE}.get_forward_context", return_value=ctx),
        pytest.raises(AssertionError, match="unexpected topk_ids batch dim"),
    ):
        capturer.capture(0, topk)
    assert (capturer.device_buffer == -1).all()


@pytest.mark.parametrize("tp_rank", [0, 1])
def test_capture_uses_pre_sp_size_after_model_shards_padding_mask(tp_rank):
    """Model-level SP shortens the mask; capture still needs all three rows."""
    from vllm.models.common.ops import sequence_parallel as sp

    capturer = _capturer_with_buffer(tp_size=2)
    expected = torch.arange(8, dtype=torch.int32).reshape(4, 2)
    ctx = _forward_context(
        is_padding=torch.zeros(3, dtype=torch.bool),
        batch_descriptor=BatchDescriptor(num_tokens=3),
    )
    with (
        patch.object(sp, "get_tensor_model_parallel_world_size", return_value=2),
        patch.object(sp, "get_tensor_model_parallel_rank", return_value=tp_rank),
    ):
        ctx.is_padding = sp.sp_padding_mask(ctx.is_padding, torch.empty(3, 1))
    assert len(ctx.is_padding) == 2
    tp_group = Mock()
    tp_group.all_gather.return_value = expected
    with (
        patch(f"{_REC_MODULE}.get_forward_context", return_value=ctx),
        patch(f"{_REC_MODULE}.get_tp_group", return_value=tp_group),
    ):
        capturer.capture(0, expected[2 * tp_rank : 2 * (tp_rank + 1)])
    tp_group.all_gather.assert_called_once()
    torch.testing.assert_close(capturer.device_buffer[:3, 0], expected[:3])
    assert (capturer.device_buffer[3:, 0] == -1).all()


@pytest.mark.parametrize(
    ("num_experts", "dtype_name", "torch_dtype"),
    [(256, "uint8", torch.uint8), (257, "uint16", torch.uint16)],
)
@pytest.mark.parametrize("pcp_size", [1, 2])
def test_routed_experts_capturer_exposes_output_profile(
    monkeypatch, num_experts, dtype_name, torch_dtype, pcp_size
):
    import vllm.model_executor.layers.fused_moe.routed_experts_capturer as module

    monkeypatch.setattr(module, "current_platform", SimpleNamespace(device_type="cpu"))
    monkeypatch.setattr(
        module, "get_pcp_group", lambda: SimpleNamespace(rank_in_group=1)
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            get_total_num_hidden_layers=lambda: 3,
            get_num_experts=lambda: num_experts,
            get_num_experts_per_tok=lambda: 2,
            hf_text_config=SimpleNamespace(model_type="test"),
        ),
        parallel_config=SimpleNamespace(
            data_parallel_rank=0,
            tensor_parallel_size=1,
            prefill_context_parallel_size=pcp_size,
            enable_expert_parallel=False,
        ),
    )

    capturer = RoutedExpertsCapturer(8, config)

    assert capturer.shape_per_token == (3, 2)
    assert capturer.output_dtype_name == dtype_name
    assert capturer.output_dtype == torch_dtype
    # PCP needs no buffer beyond this PCP rank's padded rows.
    assert capturer.device_buffer.shape == (8, 3, 2)
    assert capturer.pcp_rank == (1 if pcp_size > 1 else 0)


@pytest.mark.parametrize("output_dtype", [torch.uint8, torch.uint16])
def test_routed_experts_capturer_narrows_snapshot(output_dtype):
    capturer = _capturer_with_buffer(dtype=torch.int32)
    capturer.output_dtype = output_dtype
    topk = torch.tensor([[1, 2], [254, 255]], dtype=torch.int64)
    ctx = _forward_context()
    with patch(f"{_REC_MODULE}.get_forward_context", return_value=ctx):
        capturer.capture(layer_id=0, topk_ids=topk)

    output = capturer.snapshot_routing_data(2)
    assert capturer.device_buffer.dtype == torch.int32
    assert capturer.device_buffer[:2, 0, :].tolist() == topk.tolist()
    assert output.dtype == output_dtype
    assert output[:, 0, :].tolist() == topk.tolist()
    assert output.data_ptr() != capturer.device_buffer.data_ptr()


def test_routed_experts_capturer_dp_naive_concatenated_all_ranks():
    """N == sum(num_tokens_dp): slice this rank's segment from concatenated topk."""
    capturer = _capturer_with_buffer(dp_rank=1)
    num_tokens_dp = torch.tensor([2, 3], dtype=torch.int32)
    ctx = _forward_context(
        dp_metadata=DPMetadata(num_tokens_across_dp_cpu=num_tokens_dp)
    )
    # Concatenated order: rank0 rows then rank1 rows.
    topk = torch.tensor(
        [[0, 1], [2, 3], [10, 11], [12, 13], [14, 15]], dtype=torch.int32
    )
    with patch(f"{_REC_MODULE}.get_forward_context", return_value=ctx):
        capturer.capture(layer_id=0, topk_ids=topk)
    want = topk[2:5]
    assert torch.equal(capturer.device_buffer[:3, 0, :], want)


def test_routed_experts_capturer_dp_modular_local_tokens():
    """N == token_num_per_dp: topk is already local to this DP rank."""
    capturer = _capturer_with_buffer(dp_rank=1)
    num_tokens_dp = torch.tensor([2, 3], dtype=torch.int32)
    ctx = _forward_context(
        dp_metadata=DPMetadata(num_tokens_across_dp_cpu=num_tokens_dp)
    )
    topk = torch.tensor([[10, 11], [12, 13], [14, 15]], dtype=torch.int32)
    with patch(f"{_REC_MODULE}.get_forward_context", return_value=ctx):
        capturer.capture(layer_id=0, topk_ids=topk)
    assert torch.equal(capturer.device_buffer[:3, 0, :], topk)


def test_routed_experts_capturer_dp_ep_gathered_shards():
    capturer = _capturer_with_buffer(dp_rank=1, tp_size=2)
    num_tokens_dp = torch.tensor([3, 2], dtype=torch.int32)
    ctx = _forward_context(
        dp_metadata=DPMetadata(
            num_tokens_across_dp_cpu=num_tokens_dp,
            local_sizes=[2, 2, 1, 1],
        )
    )
    topk = torch.tensor(
        [[0, 1], [2, 3], [4, 5], [-1, -1], [10, 11], [12, 13]],
        dtype=torch.int32,
    )

    with patch(f"{_REC_MODULE}.get_forward_context", return_value=ctx):
        capturer.capture(layer_id=0, topk_ids=topk)

    assert torch.equal(capturer.device_buffer[:2, 0], topk[4:])


@pytest.mark.parametrize("single_dp", [False, True])
def test_routed_experts_capturer_sp_modular_gathers_tp_shards(single_dp):
    capturer = _capturer_with_buffer(dp_rank=0 if single_dp else 1, tp_size=2)
    num_tokens_dp = torch.tensor([2, 3], dtype=torch.int32)
    ctx = _forward_context(
        dp_metadata=(
            None if single_dp else DPMetadata(num_tokens_across_dp_cpu=num_tokens_dp)
        ),
        batch_descriptor=BatchDescriptor(num_tokens=3),
    )
    local_shard = torch.tensor([[10, 12], [11, 13]], dtype=torch.int32).t()
    gathered = torch.tensor([[10, 11], [12, 13], [14, 15], [-1, -1]], dtype=torch.int32)
    tp_group = Mock()
    tp_group.all_gather.return_value = gathered

    with (
        patch(f"{_REC_MODULE}.get_forward_context", return_value=ctx),
        patch(f"{_REC_MODULE}.get_tp_group", return_value=tp_group),
    ):
        capturer.capture(layer_id=0, topk_ids=local_shard)

    tp_group.all_gather.assert_called_once()
    gather_input = tp_group.all_gather.call_args.args[0]
    assert gather_input.is_contiguous()
    torch.testing.assert_close(gather_input, local_shard)
    assert tp_group.all_gather.call_args.kwargs == {"dim": 0}
    assert torch.equal(capturer.device_buffer[:3, 0], gathered[:3])


def test_routed_experts_capturer_rejects_incomplete_dp_shard_groups():
    """Invalid gather metadata must not silently select another rank's rows."""
    capturer = _capturer_with_buffer(dp_rank=1, tp_size=2)
    ctx = _forward_context(
        dp_metadata=DPMetadata(
            num_tokens_across_dp_cpu=torch.tensor([3, 2]),
            local_sizes=[2, 2, 2],
        )
    )
    with (
        patch(f"{_REC_MODULE}.get_forward_context", return_value=ctx),
        pytest.raises(ValueError, match="not divisible by DP rank count"),
    ):
        capturer.capture(0, torch.ones(6, 2, dtype=torch.int32))
    assert (capturer.device_buffer == -1).all()


@pytest.mark.parametrize("layer_id", [-1, 4])
def test_routed_experts_capturer_rejects_layer_before_restoring_rows(layer_id):
    capturer = _capturer_with_buffer(tp_size=2)
    ctx = _forward_context(batch_descriptor=BatchDescriptor(num_tokens=3))
    with (
        patch(f"{_REC_MODULE}.get_forward_context", return_value=ctx),
        patch(f"{_REC_MODULE}.get_tp_group") as get_tp_group,
        pytest.raises(IndexError, match="exceeds capture buffer"),
    ):
        capturer.capture(layer_id, torch.ones(2, 2, dtype=torch.int32))
    get_tp_group.assert_not_called()
    assert (capturer.device_buffer == -1).all()


@pytest.mark.parametrize(
    ("counts", "local_sizes", "start", "stop"),
    [
        ([3, 0], [2, 2, 0, 0], 3, 3),
        ([0, 3], None, 0, 3),
        ([0, 0], [0, 0, 0, 0], 0, 0),
        ([2, 2], [1, 1, 1, 1], 2, 4),
    ],
    ids=["idle-rank", "only-active-rank", "all-idle", "unpadded-gather-tie"],
)
def test_routed_experts_capturer_dp_preserves_empty_and_unpadded_spans(
    counts, local_sizes, start, stop
):
    capturer = _capturer_with_buffer(dp_rank=1, tp_size=2)
    topk = torch.arange(sum(counts) * 2, dtype=torch.int32).reshape(-1, 2)
    ctx = _forward_context(
        dp_metadata=DPMetadata(
            num_tokens_across_dp_cpu=torch.tensor(counts), local_sizes=local_sizes
        )
    )
    with (
        patch(f"{_REC_MODULE}.get_forward_context", return_value=ctx),
        patch(f"{_REC_MODULE}.get_tp_group") as get_tp_group,
    ):
        capturer.capture(0, topk)
    get_tp_group.assert_not_called()
    torch.testing.assert_close(
        capturer.device_buffer[: stop - start, 0], topk[start:stop]
    )
    assert (capturer.device_buffer[stop - start :, 0] == -1).all()


def test_routed_experts_capturer_dp_unexpected_batch_raises():
    """Mismatch between topk batch dim and DP layout: fail fast."""
    capturer = _capturer_with_buffer(dp_rank=0)
    num_tokens_dp = torch.tensor([2, 3], dtype=torch.int32)
    ctx = _forward_context(
        dp_metadata=DPMetadata(num_tokens_across_dp_cpu=num_tokens_dp)
    )
    # total=5, local=2: n=1 matches neither naive (5) nor modular (2).
    topk = torch.tensor([[1, 2]], dtype=torch.int32)
    with (
        patch(f"{_REC_MODULE}.get_forward_context", return_value=ctx),
        pytest.raises(AssertionError, match="unexpected topk_ids batch dim"),
    ):
        capturer.capture(layer_id=0, topk_ids=topk)
    assert capturer.device_buffer[0, 0, 0].item() == -1


def _pcp_manager(monkeypatch, *, pcp_rank, shard_decode_requests, **layout):
    """A real PCPManager holding one step's batch layout, on CPU."""
    monkeypatch.setattr(
        pcp_manager_module,
        "async_tensor_h2d",
        lambda value, device=None, out=None: torch.from_numpy(value),
    )
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=pcp_rank,
        device=torch.device("cpu"),
        shard_decode_requests=shard_decode_requests,
    )
    manager._build_batch_layout(**layout)
    return manager


# PCP=2 batch: an 8-token prefill, then decodes 8 and 9. The prefill splits
# into four 2-token chunks, rank 0 owning chunks 0 and 3. A replicated decode
# runs on both ranks; a sharded decode runs on one owner.
_PCP_LAYOUT = dict(
    num_scheduled_tokens=np.array([8, 1, 1], dtype=np.int32),
    num_computed_tokens=np.array([0, 16, 16], dtype=np.int32),
    is_prefilling=np.array([True, False, False]),
    query_start_loc_np=np.array([0, 8, 9, 10], dtype=np.int32),
)
# Global tokens of each rank's rows, decodes first; padding follows.
_PCP_ROWS = {
    "replicated": ([8, 9, 0, 1, 6, 7], [8, 9, 2, 3, 4, 5]),
    "sharded": ([8, 0, 1, 6, 7], [9, 2, 3, 4, 5]),
}


def _pcp_rank_rows(decodes: str, num_padded: int, layer_id: int) -> torch.Tensor:
    """Each PCP rank's padded rows; global token t routes to (t, t + 100)."""
    rows = torch.full((2, num_padded, 2), -1, dtype=torch.int32)
    for rank, tokens in enumerate(_PCP_ROWS[decodes]):
        ids = torch.tensor(tokens, dtype=torch.int32) + 1000 * layer_id
        rows[rank, : len(tokens)] = torch.stack([ids, ids + 100], dim=1)
    return rows


def _expected_pcp_rows(num_tokens: int, num_layers: int) -> torch.Tensor:
    ids = torch.arange(num_tokens, dtype=torch.int32)
    rows = torch.stack([ids, ids + 100], dim=1)
    return torch.stack([rows + 1000 * layer for layer in range(num_layers)], dim=1)


def _router_rows(rank_rows, pcp_rank, layout, dp_counts, dp_rank):
    """The rows a router sees: local (EP all2all), gathered over PCP, or
    gathered over DP and PCP, DP-major and PCP-minor."""
    if layout == "local":
        return rank_rows[pcp_rank]
    gathered = rank_rows.flatten(0, 1)
    if layout == "dp_gathered":
        before = 2 * sum(dp_counts[:dp_rank])
        after = 2 * sum(dp_counts[dp_rank + 1 :])
        gathered = torch.cat(
            (torch.full((before, 2), 77), gathered, torch.full((after, 2), 88))
        ).int()
    return gathered


class _FakePCPGroup:
    """Gathers what every PCP rank passes, in rank order."""

    def __init__(self, rank_inputs: list[torch.Tensor], pcp_rank: int):
        self.rank_inputs = rank_inputs
        self.pcp_rank = pcp_rank
        self.calls: list[torch.Size] = []

    def all_gather(self, tensor, dim=0):
        assert dim == 0
        self.calls.append(tensor.shape)
        torch.testing.assert_close(tensor, self.rank_inputs[self.pcp_rank])
        return torch.cat(self.rank_inputs, dim=0)


def _run_pcp_step(
    monkeypatch,
    *,
    decodes="replicated",
    layout="local",
    num_padded=6,
    dp_counts=None,
    dp_rank=0,
    num_layers=2,
):
    """Capture every layer on both PCP ranks, then restore on each rank as the
    model runner does after sampling. Return each rank's capturer and group."""
    ctx = _forward_context(
        dp_metadata=(
            None
            if dp_counts is None
            else DPMetadata(num_tokens_across_dp_cpu=torch.tensor(dp_counts))
        ),
        batch_descriptor=BatchDescriptor(num_tokens=num_padded),
    )
    capturers = [
        _capturer_with_buffer(
            max_tokens=16,
            num_layers=num_layers,
            pcp_size=2,
            pcp_rank=pcp_rank,
            dp_rank=dp_rank,
        )
        for pcp_rank in range(2)
    ]
    with patch(f"{_REC_MODULE}.get_forward_context", return_value=ctx):
        for pcp_rank, capturer in enumerate(capturers):
            for layer_id in range(num_layers):
                rank_rows = _pcp_rank_rows(decodes, num_padded, layer_id)
                capturer.capture(
                    layer_id,
                    _router_rows(rank_rows, pcp_rank, layout, dp_counts, dp_rank),
                )
    rank_inputs = [c.device_buffer[:num_padded].clone() for c in capturers]
    groups = []
    for pcp_rank, capturer in enumerate(capturers):
        manager = _pcp_manager(
            monkeypatch,
            pcp_rank=pcp_rank,
            shard_decode_requests=decodes == "sharded",
            padded_num_tokens=num_padded,
            **_PCP_LAYOUT,
        )
        groups.append(_FakePCPGroup(rank_inputs, pcp_rank))
        with patch.object(pcp_manager_module, "get_pcp_group", return_value=groups[-1]):
            manager.restore_buffer(capturer.device_buffer, write=pcp_rank == 0)
    return capturers, groups


@pytest.mark.parametrize("decodes", ["replicated", "sharded"])
@pytest.mark.parametrize("layout", ["local", "pcp_gathered"])
@pytest.mark.parametrize("graph_padding", [0, 2], ids=["eager", "cudagraph"])
def test_pcp_capture_restores_global_batch_rows(
    monkeypatch, decodes, layout, graph_padding
):
    """Cases A (EP all2all, local rows) and B (rows gathered over PCP), DP=1:
    each layer keeps this PCP rank's padded rows, and after one gather for
    all layers PCP rank 0 publishes every token once in global batch order,
    without padding or the replicated decodes' duplicate rows."""
    num_padded = 6 + graph_padding
    capturers, groups = _run_pcp_step(
        monkeypatch, decodes=decodes, layout=layout, num_padded=num_padded
    )

    for group in groups:
        assert group.calls == [torch.Size([num_padded, 2, 2])]
    rank0, rank1 = capturers
    torch.testing.assert_close(rank0.device_buffer[:10], _expected_pcp_rows(10, 2))
    assert (rank0.device_buffer[10:] == -1).all()
    # Other ranks publish nothing and keep their own rows.
    for layer_id in range(2):
        torch.testing.assert_close(
            rank1.device_buffer[:num_padded, layer_id],
            _pcp_rank_rows(decodes, num_padded, layer_id)[1],
        )


@pytest.mark.parametrize("layout", ["local", "dp_gathered"])
@pytest.mark.parametrize(("dp_rank", "dp_counts"), [(0, [6, 3]), (1, [4, 6])])
def test_pcp_capture_selects_this_dp_ranks_rows(
    monkeypatch, layout, dp_rank, dp_counts
):
    """Case C, DP=2: a gather over DP and PCP is DP-major, PCP-minor; this
    rank's rows start at `P * start_d + pcp_rank * N_d`."""
    capturers, _ = _run_pcp_step(
        monkeypatch,
        layout=layout,
        num_padded=dp_counts[dp_rank],
        dp_counts=dp_counts,
        dp_rank=dp_rank,
    )
    torch.testing.assert_close(
        capturers[0].device_buffer[:10], _expected_pcp_rows(10, 2)
    )


def test_pcp_capture_keeps_no_state_across_layouts(monkeypatch):
    """Steps alternate between eager and graph-padded sizes and between
    layouts; nothing carries over, so CUDA graph replays need no Python state."""
    for layout, num_padded in (("pcp_gathered", 8), ("local", 6), ("local", 8)):
        capturers, _ = _run_pcp_step(monkeypatch, layout=layout, num_padded=num_padded)
        torch.testing.assert_close(
            capturers[0].device_buffer[:10], _expected_pcp_rows(10, 2)
        )


@pytest.mark.parametrize("num_local_tokens", [0, 1, 3])
def test_pcp_sequence_parallel_capture_recovers_the_local_rows(num_local_tokens):
    """Both SP layouts restore the same rows; 0/1-token TP0 shards skip gather."""
    capturer = _capturer_with_buffer(dp_rank=1, pcp_size=2, pcp_rank=1, tp_size=2)
    metadata = DPMetadata(num_tokens_across_dp_cpu=torch.tensor([3, num_local_tokens]))
    ctx = _forward_context(dp_metadata=metadata)
    with metadata.sp_local_sizes(2, pcp_size=2, use_ep=True) as sizes:
        shard_n = (num_local_tokens + 1) // 2
        start = 8 + 2 * shard_n
        rows = torch.arange(2 * sum(sizes), dtype=torch.int32).reshape(-1, 2)
        tp_rows = rows[start : start + 2 * shard_n]
        expected = tp_rows[:num_local_tokens]
        with (
            override_forward_context(ctx),
            patch(f"{_REC_MODULE}.get_tp_group") as tp_group,
        ):
            capturer.capture(0, rows)
            tp_group.assert_not_called()
            tp_group.return_value.all_gather.return_value = tp_rows
            capturer.capture(1, tp_rows[:shard_n])
            assert tp_group.call_count == int(num_local_tokens > 1)

    torch.testing.assert_close(capturer.device_buffer[:num_local_tokens, 0], expected)
    torch.testing.assert_close(capturer.device_buffer[:num_local_tokens, 1], expected)
    assert (capturer.device_buffer[num_local_tokens:] == -1).all()


@pytest.mark.parametrize(
    ("dp_rank", "pcp_rank", "expected_slice"),
    [
        (0, 0, slice(0, 3)),
        (1, 0, slice(3, 8)),
        (0, 1, slice(8, 11)),
        (1, 1, slice(11, 16)),
    ],
)
def test_pcp_capture_handles_non_ep_dp_layouts(dp_rank, pcp_rank, expected_slice):
    """Non-EP DP+PCP gathers PCP-major (`[DP0_p0, DP1_p0, DP0_p1, DP1_p1]`)
    and sets SP `local_sizes` per DP rank (len = dp_size * sp_size)."""
    num_tokens_dp = torch.tensor([3, 5])
    n_local = int(num_tokens_dp[dp_rank].item())
    capturer = _capturer_with_buffer(
        dp_rank=dp_rank, pcp_size=2, pcp_rank=pcp_rank, tp_size=4, use_ep=False
    )
    metadata = DPMetadata(num_tokens_across_dp_cpu=num_tokens_dp)
    ctx = _forward_context(dp_metadata=metadata)
    rows = torch.arange(32, dtype=torch.int32).reshape(16, 2)
    with (
        metadata.sp_local_sizes(1, pcp_size=2, use_ep=False),
        override_forward_context(ctx),
    ):
        capturer.capture(0, rows)
    torch.testing.assert_close(
        capturer.device_buffer[:n_local, 0], rows[expected_slice]
    )
    assert (capturer.device_buffer[n_local:, 0] == -1).all()

    # Non-EP SP-MoE with TP=4: DP0 pads 6->8 ([2,2,2,2]), DP1 pads 10->12 ([3,3,3,3]).
    with (
        metadata.sp_local_sizes(4, pcp_size=2, use_ep=False) as sizes,
        override_forward_context(ctx),
    ):
        sp_rows = torch.arange(2 * sum(sizes), dtype=torch.int32).reshape(-1, 2)
        dp_base = 0 if dp_rank == 0 else 8
        sp_start = dp_base + pcp_rank * n_local
        capturer.capture(1, sp_rows)
    torch.testing.assert_close(
        capturer.device_buffer[:n_local, 1], sp_rows[sp_start : sp_start + n_local]
    )


def test_pcp_capture_single_dp_tp_layout_priority_and_sp():
    """Without DP metadata, PCP gather beats TP padding at N=1, and SP works."""
    capturer = _capturer_with_buffer(pcp_size=2, pcp_rank=1, tp_size=2)
    pcp_rows = torch.tensor([[10, 11], [20, 21]], dtype=torch.int32)
    ctx_one = _forward_context(batch_descriptor=BatchDescriptor(num_tokens=1))
    with (
        override_forward_context(ctx_one),
        patch(f"{_REC_MODULE}.get_tp_group") as tp_group,
    ):
        capturer.capture(0, pcp_rows)
        tp_group.assert_not_called()
    torch.testing.assert_close(capturer.device_buffer[:1, 0], pcp_rows[1:2])

    sp_rows = torch.arange(16, dtype=torch.int32).reshape(8, 2)
    tp_rows = sp_rows[4:8]
    ctx_three = _forward_context(batch_descriptor=BatchDescriptor(num_tokens=3))
    with (
        override_forward_context(ctx_three),
        patch(f"{_REC_MODULE}.get_tp_group") as tp_group,
    ):
        capturer.capture(1, sp_rows)
        tp_group.assert_not_called()
        tp_group.return_value.all_gather.return_value = tp_rows
        capturer.capture(2, tp_rows[:2])
        tp_group.return_value.all_gather.assert_called_once()
    torch.testing.assert_close(capturer.device_buffer[:3, 1], tp_rows[:3])
    torch.testing.assert_close(capturer.device_buffer[:3, 2], tp_rows[:3])


def test_pcp_capture_keeps_an_empty_dp_ranks_rows_empty():
    """An idle DP rank's dummy run routes zero padded rows."""
    capturer = _capturer_with_buffer(max_tokens=16, pcp_size=2, pcp_rank=1)
    ctx = _forward_context(
        dp_metadata=DPMetadata(num_tokens_across_dp_cpu=torch.tensor([0, 5])),
    )
    with patch(f"{_REC_MODULE}.get_forward_context", return_value=ctx):
        capturer.capture(0, torch.full((10, 2), 9, dtype=torch.int32))
    assert (capturer.device_buffer == -1).all()


@pytest.mark.parametrize("num_rows", [5, 7, 13])
def test_pcp_capture_rejects_unexpected_batch_without_writing(num_rows):
    capturer = _capturer_with_buffer(max_tokens=16, pcp_size=2)
    ctx = _forward_context(batch_descriptor=BatchDescriptor(num_tokens=6))
    with (
        patch(f"{_REC_MODULE}.get_forward_context", return_value=ctx),
        pytest.raises(AssertionError, match="unexpected topk_ids batch dim"),
    ):
        capturer.capture(0, torch.ones(num_rows, 2, dtype=torch.int32))
    assert (capturer.device_buffer == -1).all()


def test_pcp_binding_rejects_row_restorers(tmp_path, monkeypatch):
    capturer = _cpu_capturer(tmp_path, monkeypatch)
    capturer.pcp_size = 2
    with pytest.raises(ValueError, match="prefill context parallelism"):
        bind_routed_experts_capturer(_CaptureRestorer(0), capturer)


def test_get_aux_output_connector_passes_config(monkeypatch):
    import vllm.distributed.aux_output_connector.worker as aux_output_worker

    connector = Mock()
    constructor = Mock(return_value=connector)
    monkeypatch.setattr(
        aux_output_worker, "InlineAuxOutputWorkerConnector", constructor
    )
    config = SimpleNamespace(
        aux_output_config=SimpleNamespace(object_key_prefix=None),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=32),
    )
    model = Mock()
    pcp_manager = Mock()

    result = aux_output_worker.get_aux_output_connector(model, config, pcp_manager)

    constructor.assert_called_once_with(
        model=model, vllm_config=config, pcp_manager=pcp_manager
    )
    assert result is connector


@pytest.mark.parametrize("object_delivery", [False, True], ids=["inline", "objects"])
@pytest.mark.parametrize(
    ("tp_first", "pcp_first"),
    [(False, True), (True, False), (False, False)],
    ids=["tp-rank", "pcp-rank", "both"],
)
def test_aux_output_worker_connector_binds_capture_on_non_output_rank(
    monkeypatch, tp_first, pcp_first, object_delivery
):
    """Non-output ranks capture, and every PCP rank on TP0 joins restoration."""
    import vllm.distributed.aux_output_connector.worker as aux_output_worker

    capturer = Mock()
    constructor = Mock(return_value=capturer)
    bind = Mock()
    monkeypatch.setattr(aux_output_worker, "RoutedExpertsCapturer", constructor)
    monkeypatch.setattr(aux_output_worker, "bind_routed_experts_capturer", bind)
    monkeypatch.setattr(
        aux_output_worker,
        "get_tp_group",
        lambda: SimpleNamespace(is_first_rank=tp_first, world_size=2),
    )
    monkeypatch.setattr(
        aux_output_worker,
        "get_pcp_group",
        lambda: SimpleNamespace(is_first_rank=pcp_first, world_size=2),
    )
    monkeypatch.setattr(
        aux_output_worker,
        "get_pp_group",
        lambda: SimpleNamespace(is_last_rank=True),
    )

    config = SimpleNamespace(
        aux_output_config=AuxOutputConfig(enable_return_routed_experts=True),
        kv_transfer_config=None,
        max_concurrent_batches=2,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=32),
    )
    model = Mock()
    connector_cls = (
        aux_output_worker.ObjectAuxOutputWorkerConnector
        if object_delivery
        else aux_output_worker.InlineAuxOutputWorkerConnector
    )
    pcp_manager = Mock()
    connector = connector_cls(vllm_config=config, model=model, pcp_manager=pcp_manager)
    connector.initialize_output_storage(
        SimpleNamespace(kv_cache_groups=[_full_attention_kv_group()])
    )

    assert not connector._owns_output()
    constructor.assert_called_once_with(
        max_num_batched_tokens=32,
        vllm_config=config,
    )
    bind.assert_called_once_with(model, capturer)
    connector.begin_step(
        AuxOutputConnectorMetadata(
            generation=0, requests={}, block_hashes={}, finished_requests=()
        )
    )
    assert connector.prepare_output(Mock()) is None
    if tp_first:
        pcp_manager.restore_buffer.assert_called_once_with(
            capturer.device_buffer, write=False
        )
    else:
        pcp_manager.restore_buffer.assert_not_called()
    capturer.snapshot_routing_data.assert_not_called()


def test_aux_output_worker_connector_default_capacity(monkeypatch):
    import vllm.distributed.aux_output_connector.connector as aux_output_connector
    import vllm.distributed.aux_output_connector.worker as aux_output_worker

    tp_group = SimpleNamespace(is_first_rank=True, world_size=1)
    store_constructor = Mock()
    background_store_constructor = Mock(side_effect=lambda store, **_: store)
    capturer = SimpleNamespace(shape_per_token=(2,), output_dtype_name="int32")
    monkeypatch.setattr(aux_output_worker, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(aux_output_worker, "get_pcp_group", lambda: tp_group)
    monkeypatch.setattr(
        aux_output_worker, "RoutedExpertsCapturer", Mock(return_value=capturer)
    )
    monkeypatch.setattr(aux_output_worker, "bind_routed_experts_capturer", Mock())
    monkeypatch.setattr(
        aux_output_connector, "resolve_kv_cache_block_sizes", lambda *_: (32, 16)
    )
    monkeypatch.setattr(aux_output_worker, "BlockObjectStore", store_constructor)
    monkeypatch.setattr(
        aux_output_worker, "BackgroundBlockObjectStore", background_store_constructor
    )
    buffer_constructor = Mock()
    monkeypatch.setattr(aux_output_worker, "RoutedExpertsBuffer", buffer_constructor)

    config = SimpleNamespace(
        aux_output_config=AuxOutputConfig(enable_return_routed_experts=True),
        kv_transfer_config=None,
        cache_config=SimpleNamespace(enable_prefix_caching=True),
        scheduler_config=SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=32),
        max_concurrent_batches=2,
    )
    connector = aux_output_worker.InlineAuxOutputWorkerConnector(
        vllm_config=config, model=Mock()
    )
    store_constructor.assert_not_called()
    buffer_constructor.assert_not_called()

    connector.initialize_output_storage(
        SimpleNamespace(
            num_blocks=10,
            kv_cache_groups=[_full_attention_kv_group(MLAAttentionSpec)],
        )
    )
    assert store_constructor.call_args.kwargs["max_bytes"] == 2560
    assert store_constructor.call_args.kwargs["object_nbytes"] == 128
    assert background_store_constructor.call_args.kwargs["max_pending_batches"] == 16


def test_model_runner_accepts_routed_experts(monkeypatch):
    monkeypatch.setattr("importlib.metadata.entry_points", lambda **_: ())
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            use_mla=False,
            logits_processors=None,
            enable_prompt_embeds=False,
        ),
        aux_output_config=SimpleNamespace(enable_return_routed_experts=True),
        speculative_config=None,
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            tensor_parallel_size=1,
            distributed_executor_backend=None,
            pipeline_parallel_size=1,
            enable_dbo=False,
            use_ubatching=False,
            enable_elastic_ep=False,
        ),
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
        cache_config=SimpleNamespace(
            kv_sharing_fast_prefill=False,
            enable_prefix_caching=False,
        ),
        ec_transfer_config=None,
    )

    unsupported = VllmConfig._get_model_runner_unsupported_features(config)

    assert "routed experts capture" not in unsupported
