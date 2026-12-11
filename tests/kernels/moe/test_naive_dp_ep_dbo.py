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
    platform = SimpleNamespace(is_rocm=lambda: is_rocm, is_cuda=lambda: not is_rocm)
    with (
        patch.object(naive_dp_ep, "current_platform", platform),
        patch.object(naive_dp_ep, "get_current_vllm_config_or_none", return_value=None),
    ):
        assert inst.supports_dbo() is is_rocm
        # supports_async() also drives MK-internal shared-expert overlap, so
        # it must not change with DBO support.
        assert not inst.supports_async()


@pytest.mark.parametrize(
    ("schedule", "expected"),
    [
        ("tp-ep-overlap", True),
        ("dispatch-combine-overlap", False),
        ("all-reduce-overlap", False),
    ],
)
def test_supports_dbo_on_cuda_only_for_tp_ep_overlap(schedule, expected):
    inst = MoEPrepareAndFinalizeNaiveDPEPModular()
    platform = SimpleNamespace(is_rocm=lambda: False, is_cuda=lambda: True)
    config = SimpleNamespace(parallel_config=SimpleNamespace(dbo_schedule=schedule))
    with (
        patch.object(naive_dp_ep, "current_platform", platform),
        patch.object(
            naive_dp_ep, "get_current_vllm_config_or_none", return_value=config
        ),
    ):
        assert inst.supports_dbo() is expected


def test_prepare_and_finalize_use_tp_ep_comm_under_tp_ep_overlap():
    from vllm.model_executor.layers.fused_moe.config import (
        FUSED_MOE_UNQUANTIZED_CONFIG,
    )
    from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
        TopKWeightAndReduceNoOP,
    )

    pf = MoEPrepareAndFinalizeNaiveDPEPModular(is_sequence_parallel=True)
    ep_group = MagicMock()
    a1 = torch.randn(4, 8)
    weights = torch.rand(4, 2)
    ids = torch.randint(0, 4, (4, 2), dtype=torch.int32)
    ep_group.dispatch.return_value = (a1, weights, ids)
    ep_group.allocate_combine_input.return_value = None

    comm_calls = []

    def fake_comm(fn, *args, **kwargs):
        comm_calls.append((fn, args))
        return fn(*args, **kwargs)

    with (
        patch.object(naive_dp_ep, "get_ep_group", return_value=ep_group),
        patch.object(
            naive_dp_ep, "dbo_enabled", side_effect=lambda s=None: s == "tp-ep-overlap"
        ),
        patch.object(naive_dp_ep, "dbo_tp_ep_comm", side_effect=fake_comm),
    ):
        out = pf.prepare(a1, weights, ids, 4, None, False, FUSED_MOE_UNQUANTIZED_CONFIG)
        assert len(out) == 5
        output = torch.empty(4, 8)
        fused = torch.randn(4, 8)
        pf.finalize(output, fused, weights, ids, False, TopKWeightAndReduceNoOP())

    assert len(comm_calls) == 2
    assert comm_calls[0][0] is ep_group.dispatch
    assert comm_calls[1][0] is ep_group.combine_into_output
    assert any(t is output for t in comm_calls[1][1])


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


def _make_two_rank_ep_group():
    def gather_two_ranks(hidden, weights, ids, *, extra_tensors=None, **kwargs):
        gathered = tuple(torch.cat([t, t]) for t in (hidden, weights, ids))
        if extra_tensors is None:
            return gathered
        return (*gathered, [torch.cat([t, t]) for t in extra_tensors])

    ep_group = MagicMock()
    ep_group.dispatch.side_effect = gather_two_ranks
    return ep_group


def test_monolithic_prepare_routed_dispatches_topk_not_logits():
    """DP padding skip routes locally and gathers the -1 ids of padded rows, so
    no rank's experts see them; logits must not be dispatched."""
    from vllm.model_executor.layers.fused_moe.config import (
        FUSED_MOE_UNQUANTIZED_CONFIG,
    )
    from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
        MoEPrepareAndFinalizeNaiveDPEPMonolithic,
    )

    ep_group = _make_two_rank_ep_group()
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


def test_naive_dp_modular_prepare_defers_quant_for_fp8_triton_lora():
    """DP without EP uses naive gather, so FP8 TritonExperts with LoRA must
    defer input quant until after dispatch while DP=1 and non-LoRA do not."""
    from dataclasses import replace

    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.fused_moe.all2all_utils import (
        maybe_make_prepare_finalize,
    )
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEParallelConfig,
        FusedMoEQuantConfig,
    )
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        FusedMoEKernel,
        FusedMoEKernelModularImpl,
    )
    from vllm.platforms import current_platform

    quant_config = FusedMoEQuantConfig.make(
        current_platform.fp8_dtype(), per_act_token_quant=True
    )
    dp_par = replace(
        FusedMoEParallelConfig.make_no_parallel(), tp_size=2, dp_size=2, use_ep=False
    )
    dp_cfg = replace(
        make_dummy_moe_config(
            num_experts=4, experts_per_token=2, hidden_dim=16, intermediate_size=16
        ),
        moe_parallel_config=dp_par,
        is_lora_enabled=True,
    )
    experts = TritonExperts(dp_cfg, quant_config)
    assert not experts.expects_unquantized_inputs

    local_mapping = torch.tensor([0, 1, -1], dtype=torch.int32, device="cpu")
    lora_ctx = MagicMock(local_token_lora_mapping=None)
    lora_ctx.punica_wrapper.token_mapping_meta.token_lora_mapping = local_mapping
    experts.set_lora_context(lora_ctx)
    assert experts.expects_unquantized_inputs

    dp1_experts = TritonExperts(
        replace(dp_cfg, moe_parallel_config=FusedMoEParallelConfig.make_no_parallel()),
        quant_config,
    )
    dp1_experts.set_lora_context(lora_ctx)
    assert not dp1_experts.expects_unquantized_inputs

    pf = maybe_make_prepare_finalize(
        dp_cfg,
        quant_config,
        allow_new_interface=True,
        all2all_manager=SimpleNamespace(world_size=2),
    )
    assert isinstance(pf, MoEPrepareAndFinalizeNaiveDPEPModular)
    pf.set_lora_context(lora_ctx)
    kernel = FusedMoEKernel(pf, experts)
    assert isinstance(kernel.impl, FusedMoEKernelModularImpl)

    hidden = torch.randn(3, 16, dtype=torch.bfloat16, device="cpu")
    weights = torch.full((3, 2), 0.5, dtype=torch.float32, device="cpu")
    ids = torch.tensor([[0, 1], [1, 2], [2, 3]], dtype=torch.int32, device="cpu")
    with patch.object(
        naive_dp_ep, "get_ep_group", return_value=_make_two_rank_ep_group()
    ):
        a1q, a1q_scale, _, out_ids, out_weights = kernel.impl._prepare(
            hidden, weights, ids, 4, None, False
        )

    assert a1q.dtype == torch.bfloat16 and a1q_scale is None
    torch.testing.assert_close(a1q, torch.cat([hidden, hidden]))
    torch.testing.assert_close(out_ids, torch.cat([ids, ids]))
    torch.testing.assert_close(out_weights, torch.cat([weights, weights]))
    torch.testing.assert_close(
        lora_ctx.local_token_lora_mapping, torch.cat([local_mapping, local_mapping])
    )
