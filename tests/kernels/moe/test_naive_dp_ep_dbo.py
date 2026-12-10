# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep
from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
    MoEPrepareAndFinalizeNaiveDPEPModular,
    make_moe_prepare_and_finalize_naive_dp_ep,
)


class _RegionProbe(MoEPrepareAndFinalizeNaiveDPEPModular):
    def __init__(self) -> None:
        super().__init__()
        self.body_ran = False

    def run_comm(self) -> None:
        with self._comm_region():
            self.body_ran = True


@pytest.fixture
def dbo_mocks():
    yield_switch = MagicMock()
    switch_back = MagicMock()
    with (
        patch.object(
            naive_dp_ep, "dbo_yield_and_switch_from_compute_to_comm", yield_switch
        ),
        patch.object(naive_dp_ep, "dbo_switch_to_compute_sync", switch_back),
    ):
        yield {"yield_switch": yield_switch, "switch_back": switch_back}


def _dbo_state(dbo_active: bool, capturing: bool):
    return (
        patch.object(naive_dp_ep, "dbo_enabled", return_value=dbo_active),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=capturing),
    )


def test_comm_region_noop_without_dbo(dbo_mocks):
    probe = _RegionProbe()
    dbo, capturing = _dbo_state(dbo_active=False, capturing=False)
    with dbo, capturing:
        probe.run_comm()
    assert probe.body_ran
    dbo_mocks["yield_switch"].assert_not_called()
    dbo_mocks["switch_back"].assert_not_called()


def test_comm_region_handoff_when_dbo_active(dbo_mocks):
    probe = _RegionProbe()
    dbo, capturing = _dbo_state(dbo_active=True, capturing=False)
    with dbo, capturing:
        probe.run_comm()
    assert probe.body_ran
    dbo_mocks["yield_switch"].assert_called_once_with()
    dbo_mocks["switch_back"].assert_called_once_with()


def test_comm_region_skipped_during_graph_capture(dbo_mocks):
    probe = _RegionProbe()
    dbo, capturing = _dbo_state(dbo_active=True, capturing=True)
    with dbo, capturing:
        probe.run_comm()
    assert probe.body_ran
    dbo_mocks["yield_switch"].assert_not_called()
    dbo_mocks["switch_back"].assert_not_called()


def test_comm_region_restores_compute_stream_on_error(dbo_mocks):
    probe = _RegionProbe()
    dbo, capturing = _dbo_state(dbo_active=True, capturing=False)
    with (
        dbo,
        capturing,
        pytest.raises(RuntimeError, match="collective failed"),
        probe._comm_region(),
    ):
        raise RuntimeError("collective failed")
    dbo_mocks["yield_switch"].assert_called_once_with()
    dbo_mocks["switch_back"].assert_called_once_with()


@pytest.mark.parametrize("is_rocm", [True, False])
def test_supports_dbo_only_on_rocm(is_rocm):
    inst = MoEPrepareAndFinalizeNaiveDPEPModular()
    platform = SimpleNamespace(is_rocm=lambda: is_rocm)
    with patch.object(naive_dp_ep, "current_platform", platform):
        assert inst.supports_dbo() is is_rocm
        # supports_async() also drives MK-internal shared-expert overlap, so
        # it must not change with DBO support.
        assert not inst.supports_async()


@pytest.mark.parametrize("is_rocm", [True, False])
def test_factory_returns_base_classes(is_rocm):
    platform = SimpleNamespace(is_rocm=lambda: is_rocm)
    with patch.object(naive_dp_ep, "current_platform", platform):
        mono = make_moe_prepare_and_finalize_naive_dp_ep(use_monolithic=True)
        modular = make_moe_prepare_and_finalize_naive_dp_ep(use_monolithic=False)
    assert type(mono) is naive_dp_ep.MoEPrepareAndFinalizeNaiveDPEPMonolithic
    assert type(modular) is MoEPrepareAndFinalizeNaiveDPEPModular


def test_default_supports_dbo_follows_supports_async():
    # Classes that do not override supports_dbo() keep the old contract:
    # DBO only with async prepare/finalize.
    mono = naive_dp_ep.MoEPrepareAndFinalizeNaiveDPEPMonolithic()
    assert not mono.supports_async()
    assert not mono.supports_dbo()
    with patch.object(type(mono), "supports_async", return_value=True):
        assert mono.supports_dbo()


def test_monolithic_prepare_routed_dispatches_topk_not_logits():
    """DP padding skip routes locally and gathers the -1 ids of padded rows, so
    no rank's experts see them; logits must not be dispatched."""
    from vllm.model_executor.layers.fused_moe.config import (
        FUSED_MOE_UNQUANTIZED_CONFIG,
    )
    from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
        MoEPrepareAndFinalizeNaiveDPEPMonolithic,
    )

    def gather_two_ranks(hidden, weights, ids, **kwargs):
        return tuple(torch.cat([t, t]) for t in (hidden, weights, ids))

    ep_group = MagicMock()
    ep_group.dispatch.side_effect = gather_two_ranks
    pf = MoEPrepareAndFinalizeNaiveDPEPMonolithic()
    hidden = torch.randn(3, 8)
    weights = torch.rand(3, 2)
    ids = torch.tensor([[0, 1], [2, 3], [-1, -1]], dtype=torch.int32)
    with patch.object(naive_dp_ep, "get_ep_group", return_value=ep_group):
        a1q, a1q_scale, out_weights, out_ids = pf.prepare_routed(
            hidden, weights, ids, quant_config=FUSED_MOE_UNQUANTIZED_CONFIG
        )

    assert pf.supports_precomputed_routing()
    ep_group.dispatch_router_logits.assert_not_called()
    assert a1q.shape == (6, 8) and a1q_scale is None
    torch.testing.assert_close(out_ids, torch.cat([ids, ids]))
    torch.testing.assert_close(out_weights, torch.cat([weights, weights]))


def _make_triton_experts(
    *,
    dp_size: int,
    use_ep: bool,
    quant_config,
    with_lora: bool,
    pcp_size: int = 1,
    num_tokens: int = 4,
):
    from dataclasses import replace

    from vllm.config.lora import LoRAConfig
    from vllm.lora.ops.triton_ops.lora_kernel_metadata import LoRAKernelMeta
    from vllm.lora.punica_wrapper.punica_cpu import PunicaWrapperCPU
    from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.experts.lora_context import (
        MoELoRAContext,
    )
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
    from vllm.triton_utils import HAS_TRITON

    class _CPUPunicaWithMeta(PunicaWrapperCPU):
        def __init__(self, max_loras: int) -> None:
            super().__init__(num_tokens, num_tokens, "cpu")
            self.token_mapping_meta: LoRAKernelMeta = LoRAKernelMeta.make(
                max_loras, num_tokens, device="cpu"
            )

    par = replace(
        FusedMoEParallelConfig.make_no_parallel(),
        tp_size=1 if use_ep else dp_size * pcp_size,
        dp_size=dp_size,
        pcp_size=pcp_size,
        ep_size=dp_size * pcp_size if use_ep else 1,
        use_ep=use_ep,
    )
    moe_config = FusedMoEConfig(
        num_experts=4,
        experts_per_token=2,
        hidden_dim=16,
        intermediate_size=16,
        num_local_experts=4,
        num_logical_experts=4,
        activation=MoEActivation.SILU,
        device="cpu",
        routing_method=RoutingMethodType.TopK,
        moe_parallel_config=par,
        in_dtype=torch.bfloat16,
        is_lora_enabled=with_lora,
    )
    experts = TritonExperts(moe_config, quant_config)
    if not with_lora:
        return experts, None

    max_loras = 2
    punica = (
        PunicaWrapperGPU(
            max_num_batched_tokens=num_tokens,
            max_batches=num_tokens,
            device="cpu",
            lora_config=LoRAConfig(max_loras=max_loras, max_lora_rank=8),
        )
        if HAS_TRITON
        else _CPUPunicaWithMeta(max_loras)
    )
    local_mapping = torch.tensor(
        [0, 1, -1, 0][:num_tokens], dtype=torch.int32, device="cpu"
    )
    punica.token_mapping_meta.prepare_tensors(local_mapping)
    empty = torch.empty(0, device="cpu")
    lora_ctx = MoELoRAContext(
        w13_lora_a_stacked=(empty, empty),
        w13_lora_b_stacked=(empty, empty),
        w2_lora_a_stacked=(empty,),
        w2_lora_b_stacked=(empty,),
        adapter_enabled=torch.ones(max_loras + 1, dtype=torch.int32, device="cpu"),
        max_loras=max_loras,
        top_k=2,
        w13_num_slices=2,
        fully_sharded=False,
        tp_rank=0,
        tp_size=1,
        local_num_experts=4,
        punica_wrapper=punica,
        use_tuned_config=False,
    )
    experts.set_lora_context(lora_ctx)
    return experts, lora_ctx


@pytest.mark.parametrize(
    ("dp_size", "pcp_size", "use_ep", "quant_scheme", "with_lora", "expected"),
    [
        (2, 1, False, "fp8_token", True, True),
        (2, 1, False, "fp8_block", True, True),
        (2, 1, False, "fp8_static", True, True),
        (2, 1, False, "int8_token", True, True),
        (2, 1, True, "fp8_token", True, True),
        (1, 1, False, "fp8_token", True, False),
        (1, 2, False, "fp8_token", True, False),
        (2, 1, False, "fp8_token", False, False),
        (2, 1, False, "none", True, False),
    ],
    ids=[
        "dp2-no-ep-fp8-token-lora",
        "dp2-no-ep-fp8-block-lora",
        "dp2-no-ep-fp8-static-lora",
        "dp2-no-ep-int8-token-lora",
        "dp2-ep-fp8-token-lora",
        "dp1-fp8-token-lora",
        "pcp2-dp1-no-ep-fp8-token-lora",
        "dp2-fp8-token-no-lora",
        "dp2-unquantized-lora",
    ],
)
def test_triton_experts_expects_unquantized_inputs_for_dp_lora(
    dp_size: int,
    pcp_size: int,
    use_ep: bool,
    quant_scheme: str,
    with_lora: bool,
    expected: bool,
):
    """Quantized TritonExperts with LoRA must defer activation quantization
    whenever prepare() gathers tokens across ranks (EP all2all or DP without
    EP), while leaving DP=1, PCP-only, non-LoRA, and unquantized unchanged."""
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
    from vllm.platforms import current_platform

    fp8 = current_platform.fp8_dtype()
    quant_configs = {
        "fp8_token": FusedMoEQuantConfig.make(fp8, per_act_token_quant=True),
        "fp8_block": FusedMoEQuantConfig.make(fp8, block_shape=[128, 128]),
        "fp8_static": FusedMoEQuantConfig.make(
            fp8, a1_scale=torch.tensor(1.0, device="cpu")
        ),
        "int8_token": FusedMoEQuantConfig.make(torch.int8, per_act_token_quant=True),
        "none": FusedMoEQuantConfig.make(None),
    }
    experts, _ = _make_triton_experts(
        dp_size=dp_size,
        pcp_size=pcp_size,
        use_ep=use_ep,
        quant_config=quant_configs[quant_scheme],
        with_lora=with_lora,
    )
    assert experts.expects_unquantized_inputs is expected


def test_naive_dp_modular_prepare_defers_quant_for_fp8_triton_lora():
    """With DP=2 (no EP) + FP8 TritonExperts + LoRA, FusedMoEKernel._prepare
    must defer input quantization so naive DP dispatch gathers unquantized
    hidden states alongside the per-token LoRA mapping."""
    from vllm.model_executor.layers.fused_moe.all2all_utils import (
        maybe_make_prepare_finalize,
    )
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        FusedMoEKernel,
        FusedMoEKernelModularImpl,
    )
    from vllm.platforms import current_platform

    num_tokens = 3
    quant_config = FusedMoEQuantConfig.make(
        current_platform.fp8_dtype(), per_act_token_quant=True
    )
    experts, lora_ctx = _make_triton_experts(
        dp_size=2,
        use_ep=False,
        quant_config=quant_config,
        with_lora=True,
        num_tokens=num_tokens,
    )
    assert lora_ctx is not None
    pf = maybe_make_prepare_finalize(
        experts.moe_config,
        experts.quant_config,
        allow_new_interface=True,
        all2all_manager=SimpleNamespace(world_size=2),
    )
    assert isinstance(pf, MoEPrepareAndFinalizeNaiveDPEPModular)
    pf.set_lora_context(lora_ctx)
    kernel = FusedMoEKernel(pf, experts)
    assert isinstance(kernel.impl, FusedMoEKernelModularImpl)

    def gather_two_ranks(
        hidden, weights, ids, *, is_sequence_parallel=False, extra_tensors=None
    ):
        peer_hidden = hidden + 1.0
        gathered = (
            torch.cat([hidden, peer_hidden]),
            torch.cat([weights, weights]),
            torch.cat([ids, ids]),
        )
        if extra_tensors is None:
            return gathered
        return (*gathered, [torch.cat([t, t]) for t in extra_tensors])

    ep_group = MagicMock()
    ep_group.dispatch.side_effect = gather_two_ranks

    hidden = torch.randn(num_tokens, 16, dtype=torch.bfloat16, device="cpu")
    weights = torch.full((num_tokens, 2), 0.5, dtype=torch.float32, device="cpu")
    ids = torch.tensor([[0, 1], [1, 2], [2, 3]], dtype=torch.int32, device="cpu")
    with patch.object(naive_dp_ep, "get_ep_group", return_value=ep_group):
        a1q, a1q_scale, _, out_ids, out_weights = kernel.impl._prepare(
            hidden,
            weights,
            ids,
            global_num_experts=4,
            expert_map=None,
            apply_router_weight_on_input=False,
        )

    assert a1q.dtype == torch.bfloat16
    assert a1q_scale is None
    assert a1q.shape == (2 * num_tokens, 16)
    torch.testing.assert_close(a1q, torch.cat([hidden, hidden + 1.0]))
    torch.testing.assert_close(out_ids, torch.cat([ids, ids]))
    torch.testing.assert_close(out_weights, torch.cat([weights, weights]))
    local_mapping = torch.tensor([0, 1, -1], dtype=torch.int32, device="cpu")
    assert lora_ctx.local_token_lora_mapping is not None
    torch.testing.assert_close(
        lora_ctx.local_token_lora_mapping,
        torch.cat([local_mapping, local_mapping]),
    )
