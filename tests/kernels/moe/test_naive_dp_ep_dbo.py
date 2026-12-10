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


def _ref_scaled_fp8_quant(
    input: torch.Tensor,
    scale: torch.Tensor | None = None,
    num_token_padding: int | None = None,
    scale_ub: torch.Tensor | None = None,
    use_per_token_if_dynamic: bool = False,
    output: torch.Tensor | None = None,
    group_shape: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.platforms import current_platform

    fp8_dtype = current_platform.fp8_dtype()
    fmax = float(torch.finfo(fp8_dtype).max)
    x = input.float()
    if scale is None:
        if use_per_token_if_dynamic:
            scale = (x.abs().amax(dim=-1, keepdim=True) / fmax).clamp(min=1e-12)
        else:
            scale = (x.abs().amax().reshape(1) / fmax).clamp(min=1e-12)
    q = (x / scale).clamp(-fmax, fmax).to(fp8_dtype)
    return q, scale


def _make_peer_ep_group(
    peer_hidden: torch.Tensor,
    peer_weights: torch.Tensor,
    peer_ids: torch.Tensor,
    peer_logits: torch.Tensor,
    peer_extra_fn=None,
) -> MagicMock:
    def _all_gatherv_two(rank0_tensors: list[torch.Tensor], peer_tensors):
        sizes = [rank0_tensors[0].shape[0], peer_tensors[0].shape[0]]
        if sizes[0] != sizes[1]:
            for t in rank0_tensors:
                assert t.shape[0] == sizes[0], f"{t.shape[0]} != {sizes[0]}"
            for t in peer_tensors:
                assert t.shape[0] == sizes[1], f"{t.shape[0]} != {sizes[1]}"
        return [
            torch.cat([t0, t1], dim=0) for t0, t1 in zip(rank0_tensors, peer_tensors)
        ]

    def _peer_hidden_for(hidden: torch.Tensor) -> torch.Tensor:
        if hidden.dtype == peer_hidden.dtype:
            return peer_hidden
        return _ref_scaled_fp8_quant(peer_hidden, None)[0]

    def _dispatch(hidden, weights, ids, extra_tensors=None, **kwargs):
        r0 = [hidden, weights, ids]
        r1 = [_peer_hidden_for(hidden), peer_weights, peer_ids]
        if extra_tensors is not None:
            r0.extend(extra_tensors)
            r1.extend(peer_extra_fn())
        gathered = _all_gatherv_two(r0, r1)
        if extra_tensors is None:
            return gathered[0], gathered[1], gathered[2]
        return gathered[0], gathered[1], gathered[2], gathered[3:]

    def _dispatch_logits(hidden, logits, extra_tensors=None, **kwargs):
        r0 = [hidden, logits]
        r1 = [_peer_hidden_for(hidden), peer_logits]
        if extra_tensors is not None:
            r0.extend(extra_tensors)
            r1.extend(peer_extra_fn())
        gathered = _all_gatherv_two(r0, r1)
        if extra_tensors is None:
            return gathered[0], gathered[1]
        return gathered[0], gathered[1], gathered[2:]

    ep_group = MagicMock()
    ep_group.dispatch.side_effect = _dispatch
    ep_group.dispatch_router_logits.side_effect = _dispatch_logits
    return ep_group


@pytest.fixture
def fp8_quant_patch():
    from vllm.model_executor.layers.fused_moe import utils as moe_utils

    dbo, capturing = _dbo_state(dbo_active=False, capturing=False)
    with (
        dbo,
        capturing,
        patch.object(moe_utils.ops, "scaled_fp8_quant", _ref_scaled_fp8_quant),
    ):
        yield


def _fp8_cfg(a1_scale: torch.Tensor | None = None, per_act_token: bool = False):
    from vllm.model_executor.layers.fused_moe.config import fp8_w8a8_moe_quant_config

    return fp8_w8a8_moe_quant_config(
        w1_scale=torch.ones(4),
        w2_scale=torch.ones(4),
        a1_scale=a1_scale,
        per_act_token_quant=per_act_token,
    )


@pytest.mark.parametrize("entrypoint", ["modular", "monolithic", "monolithic_routed"])
@pytest.mark.parametrize("rank_sizes", [(3, 5), (2, 2)])
def test_dynamic_per_tensor_fp8_quantizes_after_dispatch(
    entrypoint: str, rank_sizes: tuple[int, int], fp8_quant_patch
):
    from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
        MoEPrepareAndFinalizeNaiveDPEPMonolithic,
    )
    from vllm.platforms import current_platform

    m0, m1 = rank_sizes
    torch.manual_seed(0)
    h0 = torch.randn(m0, 8, dtype=torch.bfloat16)
    h1 = (torch.randn(m1, 8, dtype=torch.bfloat16) + 2.0) * 64.0
    w0, w1 = torch.rand(m0, 2), torch.rand(m1, 2)
    ids0 = torch.zeros((m0, 2), dtype=torch.int32)
    ids1 = torch.ones((m1, 2), dtype=torch.int32)
    logits0, logits1 = torch.randn(m0, 4), torch.randn(m1, 4)
    quant_config = _fp8_cfg()

    ep_group = _make_peer_ep_group(
        h1,
        w1,
        ids1,
        logits1,
        peer_extra_fn=lambda: [_ref_scaled_fp8_quant(h1, None)[1]],
    )
    with patch.object(naive_dp_ep, "get_ep_group", return_value=ep_group):
        if entrypoint == "modular":
            pf = MoEPrepareAndFinalizeNaiveDPEPModular()
            a1q, a1q_scale, _, _, _ = pf.prepare(
                h0, w0, ids0, 4, None, False, quant_config
            )
        elif entrypoint == "monolithic":
            pf = MoEPrepareAndFinalizeNaiveDPEPMonolithic()
            a1q, a1q_scale, _ = pf.prepare(h0, logits0, quant_config)
        else:
            pf = MoEPrepareAndFinalizeNaiveDPEPMonolithic()
            a1q, a1q_scale, _, _ = pf.prepare_routed(
                h0, w0, ids0, quant_config=quant_config
            )

    assert a1q.dtype == current_platform.fp8_dtype() and a1q.shape == (m0 + m1, 8)
    assert a1q_scale is not None and a1q_scale.numel() == 1
    torch.testing.assert_close(
        a1q.float() * a1q_scale,
        torch.cat([h0, h1], dim=0).float(),
        rtol=0.15,
        atol=2.0,
    )


def test_static_per_tensor_fp8_1d_scale_skips_scale_gather(fp8_quant_patch):
    from vllm.platforms import current_platform

    torch.manual_seed(1)
    static_scale = torch.tensor([0.5], dtype=torch.float32)
    h0 = torch.randn(3, 8, dtype=torch.bfloat16)
    h1_q, _ = _ref_scaled_fp8_quant(
        torch.randn(5, 8, dtype=torch.bfloat16), static_scale
    )
    ep_group = _make_peer_ep_group(
        h1_q,
        torch.rand(5, 2),
        torch.ones((5, 2), dtype=torch.int32),
        torch.randn(5, 4),
        peer_extra_fn=lambda: [static_scale],
    )
    pf = MoEPrepareAndFinalizeNaiveDPEPModular()
    with patch.object(naive_dp_ep, "get_ep_group", return_value=ep_group):
        a1q, a1q_scale, _, _, _ = pf.prepare(
            h0,
            torch.rand(3, 2),
            torch.zeros((3, 2), dtype=torch.int32),
            4,
            None,
            False,
            _fp8_cfg(a1_scale=static_scale),
        )

    assert ep_group.dispatch.call_args.kwargs["extra_tensors"] is None
    assert a1q.dtype == current_platform.fp8_dtype() and a1q.shape == (8, 8)
    assert a1q_scale is not None and torch.equal(a1q_scale, static_scale)


def test_dynamic_per_token_fp8_gathers_scales(fp8_quant_patch):
    from vllm.platforms import current_platform

    torch.manual_seed(2)
    h0 = torch.randn(3, 8, dtype=torch.bfloat16)
    h1 = torch.randn(5, 8, dtype=torch.bfloat16) * 32.0
    h1_q, h1_s = _ref_scaled_fp8_quant(h1, None, use_per_token_if_dynamic=True)
    ep_group = _make_peer_ep_group(
        h1_q,
        torch.rand(5, 2),
        torch.ones((5, 2), dtype=torch.int32),
        torch.randn(5, 4),
        peer_extra_fn=lambda: [h1_s],
    )
    pf = MoEPrepareAndFinalizeNaiveDPEPModular()
    with patch.object(naive_dp_ep, "get_ep_group", return_value=ep_group):
        a1q, a1q_scale, _, _, _ = pf.prepare(
            h0,
            torch.rand(3, 2),
            torch.zeros((3, 2), dtype=torch.int32),
            4,
            None,
            False,
            _fp8_cfg(per_act_token=True),
        )

    assert a1q.dtype == current_platform.fp8_dtype() and a1q.shape == (8, 8)
    assert a1q_scale is not None and a1q_scale.shape == (8, 1)
    torch.testing.assert_close(
        a1q.float() * a1q_scale,
        torch.cat([h0, h1], dim=0).float(),
        rtol=0.15,
        atol=2.0,
    )


def test_dynamic_per_tensor_fp8_with_lora_and_defer_quant(fp8_quant_patch):
    from vllm.platforms import current_platform

    torch.manual_seed(3)
    h0 = torch.randn(3, 8, dtype=torch.bfloat16)
    h1 = (torch.randn(5, 8, dtype=torch.bfloat16) + 2.0) * 32.0
    w0, w1 = torch.rand(3, 2), torch.rand(5, 2)
    ids0 = torch.zeros((3, 2), dtype=torch.int32)
    ids1 = torch.ones((5, 2), dtype=torch.int32)
    lora0 = torch.tensor([0, 1, 0], dtype=torch.int32)
    lora1 = torch.tensor([1, 1, 0, 2, 0], dtype=torch.int32)
    lora_ctx = SimpleNamespace(
        punica_wrapper=SimpleNamespace(
            token_mapping_meta=SimpleNamespace(token_lora_mapping=lora0)
        ),
        local_token_lora_mapping=None,
    )
    ep_group = _make_peer_ep_group(
        h1, w1, ids1, torch.randn(5, 4), peer_extra_fn=lambda: [lora1]
    )
    pf = MoEPrepareAndFinalizeNaiveDPEPModular()
    pf.set_lora_context(lora_ctx)
    quant_config = _fp8_cfg()
    with patch.object(naive_dp_ep, "get_ep_group", return_value=ep_group):
        a1q, a1q_scale, _, _, _ = pf.prepare(h0, w0, ids0, 4, None, False, quant_config)
        deferred_a1, deferred_scale, _, _, _ = pf.prepare(
            h0, w0, ids0, 4, None, False, quant_config, defer_input_quant=True
        )

    assert a1q.dtype == current_platform.fp8_dtype()
    assert a1q_scale is not None and a1q_scale.numel() == 1
    assert torch.equal(
        lora_ctx.local_token_lora_mapping, torch.cat([lora0, lora1], dim=0)
    )
    assert deferred_a1.dtype == torch.bfloat16 and deferred_scale is None
