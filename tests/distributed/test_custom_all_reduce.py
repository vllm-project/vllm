# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import random
import types
from unittest.mock import Mock

import pytest
import ray
import torch
import torch.distributed as dist

from vllm.distributed.communication_op import tensor_model_parallel_all_reduce  # noqa
from vllm.distributed.device_communicators import custom_all_reduce as car
from vllm.distributed.device_communicators.all_reduce_utils import (
    CUSTOM_ALL_REDUCE_BATCH_INVARIANT_CONFIGS,
)
from vllm.distributed.parallel_state import get_tp_group, graph_capture
from vllm.platforms import current_platform

from ..utils import (
    cuda_communicator,
    ensure_model_parallel_initialized,
    init_test_distributed_environment,
    multi_process_parallel,
)

random.seed(42)
test_sizes = [random.randint(1024, 2048 * 1024) for _ in range(8)]
for i, v in enumerate(test_sizes):
    test_sizes[i] -= v % 8


@pytest.fixture
def custom_allreduce():
    communicator = car.CustomAllreduce.__new__(car.CustomAllreduce)
    communicator.disabled = False
    communicator.world_size = 2
    communicator.max_size = 1024
    communicator._ptr = 0
    communicator.mnnvl_only = False
    communicator.fully_connected = False
    communicator.batch_invariant = False
    return communicator


def _bf16_ulps(a: torch.Tensor, b: torch.Tensor) -> int:
    """Largest distance between two BF16 tensors in units in the last place."""

    def ordered(t: torch.Tensor) -> torch.Tensor:
        bits = t.view(torch.int16).int() & 0xFFFF
        return torch.where(bits >= 0x8000, 0x8000 - bits, bits)

    return int((ordered(a) - ordered(b)).abs().max())


def _unfused_all_reduce_mhc(peers, residual, post, comb, pre, weight, eps):
    """All-reduce, mHC post, collapse and RMSNorm in the fused kernel's FP32
    order, rounding to BF16 where the unfused path returns BF16."""
    reduced = peers[0].float()
    for peer in peers[1:]:
        reduced = reduced + peer.float()
    reduced = reduced.bfloat16().float()
    output = torch.empty_like(residual)
    collapse = torch.zeros_like(reduced)
    for target in range(4):
        mixed = reduced * post[:, target : target + 1]
        for source in range(4):
            mixed = torch.addcmul(
                mixed, residual[:, source].float(), comb[:, source, target, None]
            )
        output[:, target] = mixed.bfloat16()
        collapse = torch.addcmul(
            collapse, output[:, target].float(), pre[:, target : target + 1]
        )
    prenorm = collapse.bfloat16().float()
    inv_rms = torch.rsqrt(prenorm.square().mean(-1, keepdim=True) + eps)
    return output, (prenorm * inv_rms * weight.float()).bfloat16()


@ray.remote(num_gpus=1, max_calls=1)
def _all_reduce_mhc(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    from vllm.models.deepseek_v41.nvidia.ops.cute_dsl import AllReduceMHC

    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        op = AllReduceMHC(
            hidden_size=5120, hc_mult=4, max_num_tokens=256, top_k=6, device=device
        )

        def check_eager_and_replayed(fused, check, halved, doubled):
            check(fused())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(5):
                    fused()
                captured = fused()
            for _ in range(20):
                graph.replay()
            check(captured)
            # Replays must pick up in-place input changes.
            halved.mul_(0.5)
            doubled.mul_(2)
            graph.replay()
            check(captured)

        def mhc_inputs(n):
            torch.manual_seed(123)
            residual = torch.randn(n, 4, 5120, device=device, dtype=torch.bfloat16)
            post = torch.rand(n, 4, device=device)
            comb = torch.randn(n, 4, 4, device=device) * 0.1
            pre = torch.rand(n, 4, device=device)
            weight = torch.randn(5120, device=device, dtype=torch.bfloat16)
            return residual, post, comb, pre, weight

        def contribution(n):
            torch.manual_seed(42 + rank)
            x = torch.randn(n, 5120, device=device, dtype=torch.bfloat16)
            # Packed +0/-0 pairs collide with the Lamport sentinel.
            x[:, :16] = 0
            x[:, 9:16:2] = -0.0
            return x

        def run(n):
            x = contribution(n)
            residual, post, comb, pre, weight = mhc_inputs(n)

            def fused():
                return op(x, residual, post, comb, pre, weight, 1e-6)

            def check(outputs):
                peers = get_tp_group().all_gather(x, dim=0).view(tp_size, n, 5120)
                output, normalized = _unfused_all_reduce_mhc(
                    peers, residual, post, comb, pre, weight, 1e-6
                )
                # The mixed hc streams match bit for bit. The RMSNorm sums the
                # squares in another order and uses an approximate rsqrt.
                assert torch.equal(outputs[0], output)
                assert _bf16_ulps(outputs[1], normalized) <= 1

            check_eager_and_replayed(fused, check, x, residual)

        def run_finalize(n):
            torch.manual_seed(7 + rank)
            # A padded permuted GEMM2 buffer, like the MoE's.
            rows = n * 6 + 5
            gemm2 = torch.randn(rows, 5120, device=device, dtype=torch.bfloat16)
            permuted = torch.randperm(rows, device=device)[: n * 6].view(n, 6).int()
            # A route to an expert this rank does not hold.
            permuted[0, -1] = -1
            weights = torch.rand(n, 6, device=device)
            shared = torch.randn(n, 5120, device=device, dtype=torch.bfloat16)
            residual, post, comb, pre, weight = mhc_inputs(n)

            def fused():
                return op.finalize(
                    gemm2,
                    weights,
                    permuted,
                    shared,
                    residual,
                    post,
                    comb,
                    pre,
                    weight,
                    1e-6,
                )

            def check(outputs):
                # One FP32 FMA per route in route order, the shared add, one
                # rounding, then the plain path: only the finalize differs.
                acc = torch.zeros(n, 5120, device=device)
                for k in range(6):
                    valid = (permuted[:, k] >= 0).unsqueeze(-1)
                    rows_k = gemm2[permuted[:, k].clamp_min(0).long()].float()
                    torch.addcmul(
                        acc,
                        torch.where(valid, rows_k, 0.0),
                        torch.where(valid, weights[:, k : k + 1], 0.0),
                        out=acc,
                    )
                x = (acc + shared.float()).bfloat16()
                expected = op(x, residual, post, comb, pre, weight, 1e-6)
                assert torch.equal(outputs[0], expected[0])
                assert torch.equal(outputs[1], expected[1])

            check_eager_and_replayed(fused, check, gemm2, shared)

        # Changing shapes cover shrinking and growing batches in one mailbox:
        # LL only, BT only (200 rows take the wider owner reduce), then both
        # protocols in turn, switching at 8 rows.
        shapes = (1, 6, 12, 8, 16, 3, 5, 2, 4, 1)
        for bt_min_rows, ns in ((257, shapes), (1, (*shapes, 200)), (8, shapes)):
            op.bt_min_rows = op.bt_min_finalize_rows = bt_min_rows
            for n in ns:
                run(n)
                run_finalize(n)

        # Both protocols give the same bits.
        for n in (6, 16, 200):
            x = contribution(n)
            residual, post, comb, pre, weight = mhc_inputs(n)
            op.bt_min_rows = n + 1
            ll = op(x, residual, post, comb, pre, weight, 1e-6)
            op.bt_min_rows = n
            bt = op(x, residual, post, comb, pre, weight, 1e-6)
            assert torch.equal(ll[0], bt[0])
            assert torch.equal(ll[1], bt[1])


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100), reason="Requires SM100"
)
def test_all_reduce_mhc_matches_unfused_path(monkeypatch):
    if torch.accelerator.device_count() < 4:
        pytest.skip("Requires four GPUs with NVLink multicast")
    multi_process_parallel(monkeypatch, 4, 1, _all_reduce_mhc)


def _swizzled_scale_rows(scales: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """[rows, cols] UE8M0 scales read out of the 128x4 swizzled layout."""
    row = torch.arange(rows, device=scales.device)[:, None]
    col = torch.arange(cols, device=scales.device)[None, :]
    offset = (
        col % 4
        + col // 4 * 512
        + row % 32 * 16
        + row % 128 // 32 * 4
        + row // 128 * 128 * cols
    )
    return scales[offset]


@ray.remote(num_gpus=1, max_calls=1)
def _finalize_all_reduce_gemma_norm_mxfp8(
    monkeypatch, tp_size, pp_size, rank, distributed_init_port
):
    from vllm.model_executor.layers.fused_moe.moe_output import (
        MoEOutput,
        UnfinalizedMoEOutput,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )
    from vllm.models.minimax_m3.nvidia.ops.finalize_allreduce_norm import (
        FinalizeAllReduceGemmaRMSNormMxfp8,
    )

    hidden, top_k, eps = 6144, 4, 1e-6
    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        op = FinalizeAllReduceGemmaRMSNormMxfp8(
            hidden_size=hidden,
            max_num_tokens=32,
            top_k=top_k,
            fp32_weights=False,
            device=device,
        )

        def run(n):
            torch.manual_seed(7 + rank)
            # A padded permuted GEMM2 buffer, like the MoE's.
            rows = n * top_k + 5
            gemm2 = torch.randn(rows, hidden, device=device, dtype=torch.bfloat16)
            permuted = torch.randperm(rows, device=device)[: n * top_k]
            permuted = permuted.view(n, top_k).int()
            # A route to an expert this rank does not hold.
            permuted[0, -1] = -1
            weights = torch.rand(n, top_k, device=device).bfloat16()
            shared = torch.randn(n, hidden, device=device, dtype=torch.bfloat16)
            torch.manual_seed(123)
            residual = torch.randn(n, hidden, device=device, dtype=torch.bfloat16)
            weight = torch.randn(hidden, device=device, dtype=torch.bfloat16) * 0.1
            moe_output = MoEOutput(
                routed=UnfinalizedMoEOutput(gemm2, weights, permuted),
                shared_output=shared,
            )

            def fused():
                return op(moe_output, residual, weight, eps)

            def check(outputs):
                quantized, residual_out = outputs
                # One FP32 FMA per route in route order, the shared add, one
                # rounding: the partial each rank publishes.
                acc = torch.zeros(n, hidden, device=device)
                for k in range(top_k):
                    valid = (permuted[:, k] >= 0).unsqueeze(-1)
                    rows_k = gemm2[permuted[:, k].clamp_min(0).long()].float()
                    torch.addcmul(
                        acc,
                        torch.where(valid, rows_k, 0.0),
                        torch.where(valid, weights[:, k : k + 1].float(), 0.0),
                        out=acc,
                    )
                partial = (acc + shared.float()).bfloat16()
                peers = get_tp_group().all_gather(partial, dim=0).view(tp_size, n, -1)
                reduced = peers[0].float()
                for peer in peers[1:]:
                    reduced = reduced + peer.float()
                prenorm = (reduced + residual.float()).bfloat16()
                assert torch.equal(residual_out, prenorm)

                inv_rms = torch.rsqrt(
                    prenorm.float().square().mean(-1, keepdim=True) + eps
                )
                normed = (prenorm.float() * inv_rms * (weight.float() + 1)).bfloat16()
                ref_values, ref_scales = mxfp8_e4m3_quantize(
                    normed, is_sf_swizzled_layout=True
                )
                # The norm sums the squares in another order with an approximate
                # rsqrt, so a value can move by one BF16 ULP, and with it rarely
                # a block's scale. Padding rows' scales are zero in both.
                assert quantized.scale.shape == ref_scales.shape
                assert (quantized.scale == ref_scales).float().mean() >= 0.99
                codes = quantized.data.view(torch.uint8)
                assert (codes == ref_values.view(torch.uint8)).float().mean() >= 0.99
                cols = hidden // 32
                scales = _swizzled_scale_rows(
                    quantized.scale, quantized.scale.numel() // cols, cols
                )
                assert not scales[n:].any()
                scales = scales[:n]
                step = torch.exp2(scales.float() - 127).repeat_interleave(32, dim=1)
                dequantized = quantized.data.float() * step
                expected = normed.float()
                # E4M3 rounding (3 mantissa bits) plus one BF16 ULP, and the
                # smallest E4M3 subnormal step of the block.
                tolerance = 0.07 * expected.abs() + step * 2.0**-9
                assert torch.all((dequantized - expected).abs() <= tolerance)

            check(fused())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(5):
                    fused()
                captured = fused()
            for _ in range(20):
                graph.replay()
            check(captured)
            # Replays must pick up in-place input changes.
            gemm2.mul_(0.5)
            residual.mul_(2)
            graph.replay()
            check(captured)

        # Changing shapes cover shrinking and growing batches in one mailbox.
        for n in (1, 6, 32, 3, 17, 2, 1):
            run(n)


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100), reason="Requires SM100"
)
def test_finalize_all_reduce_gemma_norm_mxfp8_matches_unfused_path(monkeypatch):
    """MiniMax-M3's fused MoE finalize + all-reduce + Gemma RMSNorm + MXFP8."""
    if torch.accelerator.device_count() < 4:
        pytest.skip("Requires four GPUs with NVLink multicast")
    multi_process_parallel(monkeypatch, 4, 1, _finalize_all_reduce_gemma_norm_mxfp8)


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [
        (torch.float32, True),
        (torch.float16, True),
        (torch.bfloat16, True),
        (torch.int8, False),
        (torch.float8_e4m3fn, False),
    ],
)
def test_custom_allreduce_filters_dtype(
    custom_allreduce,
    dtype: torch.dtype,
    expected: bool,
) -> None:
    assert custom_allreduce.should_custom_ar(torch.empty(16, dtype=dtype)) is expected


@pytest.mark.parametrize("capturing", [False, True])
def test_cross_node_custom_allreduce_declines_without_launching_ipc(
    custom_allreduce, monkeypatch, capturing
):
    custom_allreduce.mnnvl_only = True
    custom_allreduce._IS_CAPTURING = capturing
    custom_allreduce.all_reduce = Mock()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)

    assert custom_allreduce.custom_all_reduce(torch.empty(16)) is None
    custom_allreduce.all_reduce.assert_not_called()


@pytest.mark.parametrize("mnnvl_only", [False, True])
def test_graph_capture_registers_ipc_buffers_only_on_same_node(
    custom_allreduce, monkeypatch, mnnvl_only
):
    custom_allreduce.mnnvl_only = mnnvl_only
    custom_allreduce.group = object()
    custom_allreduce.rank = 0
    get_meta = Mock(return_value=([1], [0]))
    register = Mock()

    def share_meta(data, **kwargs):
        data[:] = [[1], [0]]

    broadcast = Mock(side_effect=share_meta)
    monkeypatch.setattr(car.ops, "get_graph_buffer_ipc_meta", get_meta)
    monkeypatch.setattr(car.ops, "register_graph_buffers", register)
    monkeypatch.setattr(car.dist, "get_world_size", lambda **kwargs: 2)
    monkeypatch.setattr(car.dist, "get_process_group_ranks", lambda **kwargs: [0, 1])
    monkeypatch.setattr(car.dist, "broadcast_object_list", broadcast)

    with custom_allreduce.capture():
        assert custom_allreduce._IS_CAPTURING

    assert not custom_allreduce._IS_CAPTURING
    if mnnvl_only:
        get_meta.assert_not_called()
        broadcast.assert_not_called()
        register.assert_not_called()
    else:
        get_meta.assert_called_once_with(0)
        assert broadcast.call_count == 2
        register.assert_called_once_with(0, [[1], [1]], [[0], [0]])


def test_cross_node_mnnvl_all_gather_and_reduce_scatter_remain_eligible(
    custom_allreduce, monkeypatch
):
    custom_allreduce.mnnvl_only = True
    custom_allreduce.mnnvl_multicast_ptr = 1
    custom_allreduce.max_mnnvl_all_gather_size = 1024
    custom_allreduce.max_mnnvl_reduce_scatter_size = 1024
    monkeypatch.setattr(car.current_platform, "is_cuda", lambda: True)
    inp = torch.empty(16, 8)

    assert custom_allreduce.should_custom_all_gather(inp)
    assert custom_allreduce.should_custom_reduce_scatter(inp)


def test_cross_node_without_nvlink_skips_custom_allreduce(monkeypatch):
    process_group = object()
    mnnvl_capability_probe = Mock()
    monkeypatch.setattr(car, "custom_ar", True)
    monkeypatch.setattr(car.dist, "get_backend", lambda _group: car.dist.Backend.GLOO)
    monkeypatch.setattr(car.dist, "get_rank", lambda *, group: 0)
    monkeypatch.setattr(car.dist, "get_world_size", lambda *, group: 2)
    monkeypatch.setattr(
        car,
        "get_symmetric_memory_topology",
        lambda _group: car.SymmetricMemoryTopology.UNSUPPORTED,
    )
    monkeypatch.setattr(
        car,
        "_supports_mnnvl_multimem_reduce_scatter",
        mnnvl_capability_probe,
    )

    communicator = car.CustomAllreduce(process_group, torch.device("cuda:0"))

    assert communicator.disabled
    assert communicator.mnnvl_only
    mnnvl_capability_probe.assert_not_called()


class _FakeSymmMem:
    def __init__(self, failure: str):
        self.failure = failure
        self.rendezvous_calls = 0

    def empty(self, numel, dtype, device):
        if self.failure == "empty":
            raise torch.OutOfMemoryError("CUDA out of memory")
        return torch.ones(numel, dtype=dtype)

    def rendezvous(self, buffer, group_name):
        self.rendezvous_calls += 1
        return types.SimpleNamespace(
            multicast_ptr=1,
            get_buffer=lambda peer, shape, dtype, storage_offset: buffer,
        )


@pytest.mark.parametrize("failure", ["empty", "peer_empty", "peer_rendezvous"])
def test_symm_mem_buffers_disabled_unless_every_rank_succeeds(monkeypatch, failure):
    """A failure on any rank disables the buffers on every rank, and no rank
    enters the rendezvous after a failed allocation anywhere."""
    fake = _FakeSymmMem(failure)
    monkeypatch.setattr(car, "torch_symm_mem", fake)
    monkeypatch.setattr(car.ops, "meta_size", lambda: 128)
    monkeypatch.setattr(car.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(car.torch.accelerator, "synchronize", lambda: None)
    # The agreement step at which the other rank reports a failure.
    peer_fails_at = {"peer_empty": 0, "peer_rendezvous": 1}.get(failure)
    agreements = []

    def all_reduce_min(ok, **_kwargs):
        agreements.append(int(ok.item()))
        if len(agreements) - 1 == peer_fails_at:
            ok.zero_()

    monkeypatch.setattr(car.dist, "all_reduce", all_reduce_min)
    communicator = car.CustomAllreduce.__new__(car.CustomAllreduce)
    communicator.disabled = True
    communicator.group = types.SimpleNamespace(group_name="tp")
    communicator.symm_mem_group = communicator.group
    communicator.device = torch.device("cpu")

    assert communicator._create_symm_mem_buffers(100, 4096) is None
    assert fake.rendezvous_calls == (failure == "peer_rendezvous")
    assert (
        agreements
        == {
            "empty": [0],
            "peer_empty": [1],
            "peer_rendezvous": [1, 1],
        }[failure]
    )


@pytest.mark.parametrize("batch_invariant", [False, True])
def test_custom_allreduce_size_gate_ignored_under_batch_invariance(
    custom_allreduce,
    batch_invariant: bool,
) -> None:
    """Batch invariance must not switch backends based on the input size."""
    custom_allreduce.batch_invariant = batch_invariant

    oversized = torch.empty(1024, dtype=torch.float16)
    assert custom_allreduce.should_custom_ar(oversized) is batch_invariant


@pytest.mark.parametrize("batch_invariant", [False, True])
def test_custom_reduce_scatter_disabled_under_batch_invariance(
    monkeypatch, batch_invariant: bool
) -> None:
    """Reduce-scatter stays on one backend under batch invariance."""
    monkeypatch.setattr(car.current_platform, "is_cuda", lambda: True)
    communicator = car.CustomAllreduce.__new__(car.CustomAllreduce)
    communicator.disabled = False
    communicator.world_size = 2
    communicator.fully_connected = True
    communicator.mnnvl_only = False
    communicator.mnnvl_multicast_ptr = 0
    communicator.max_reduce_scatter_size = 1024
    communicator.max_mnnvl_reduce_scatter_size = 1024
    communicator.batch_invariant = batch_invariant

    in_range = torch.empty(64, dtype=torch.float16)
    assert communicator.should_custom_reduce_scatter(in_range) is not batch_invariant


@pytest.mark.parametrize(
    ("major", "local_multicast", "expected"),
    [
        (8, True, False),
        (9, True, False),
        (10, False, False),
        (10, True, True),
    ],
)
def test_cross_node_mnnvl_gate_checks_generation_and_multicast(
    monkeypatch,
    major,
    local_multicast,
    expected,
):
    def has_device_capability(capability, device_id):
        assert capability == 100
        assert device_id == 3
        return major >= 10

    monkeypatch.setattr(
        car.current_platform,
        "has_device_capability",
        has_device_capability,
    )
    monkeypatch.setattr(
        car,
        "_has_local_multicast_support",
        lambda _device: local_multicast,
    )
    monkeypatch.setattr(car.dist, "all_reduce", lambda *_args, **_kwargs: None)

    assert car._group_can_attempt_mnnvl(object(), torch.device("cuda:3")) is expected


def test_cross_node_mnnvl_gate_requires_support_on_every_rank(monkeypatch):
    monkeypatch.setattr(
        car.current_platform,
        "has_device_capability",
        lambda *_args: True,
    )
    monkeypatch.setattr(
        car,
        "_has_local_multicast_support",
        lambda _device: True,
    )

    def report_unsupported_peer(support, **_kwargs):
        support.zero_()

    monkeypatch.setattr(car.dist, "all_reduce", report_unsupported_peer)

    assert not car._group_can_attempt_mnnvl(object(), torch.device("cuda:0"))


def test_local_multicast_support_rejects_non_cuda(monkeypatch):
    monkeypatch.setattr(car.current_platform, "is_cuda", lambda: False)

    assert not car._has_local_multicast_support(torch.device("cuda:0"))


@pytest.mark.parametrize(
    ("world_size", "device_capability", "local_multicast", "expected"),
    [
        (2, (10, 0), True, True),
        (4, (10, 3), True, True),
        (8, (10, 0), True, True),
        (8, (10, 3), True, True),
        (2, (10, 7), True, True),
        (4, (10, 7), True, True),
        (6, (10, 7), True, False),
        (6, (10, 3), True, False),
        (8, (10, 1), True, True),
        (8, (9, 0), True, False),
        (8, (11, 0), True, False),
        (8, (10, 3), False, False),
    ],
)
def test_mnnvl_multimem_reduce_scatter_platform_gate(
    monkeypatch,
    world_size,
    device_capability,
    local_multicast,
    expected,
):
    def is_device_capability_family(capability, device_id):
        assert capability == 100
        assert device_id == 3
        return device_capability[0] == capability // 10

    monkeypatch.setattr(
        car.current_platform,
        "is_device_capability_family",
        is_device_capability_family,
    )
    monkeypatch.setattr(
        car,
        "_has_local_multicast_support",
        lambda _device: local_multicast,
    )

    supported = car._supports_mnnvl_multimem_reduce_scatter(
        torch.device("cuda:3"), world_size
    )
    assert supported is expected


@pytest.mark.parametrize(
    (
        "message_bytes",
        "multimem_ptr",
        "multimem_initialized",
        "batch_invariant",
        "expected",
    ),
    [
        (16 * 1024 * 1024, 1, True, False, "mnnvl_lamport"),
        (16 * 1024 * 1024 + 128, 1, True, False, "mnnvl_multimem"),
        (64 * 1024 * 1024, 1, True, False, "mnnvl_multimem"),
        (64 * 1024 * 1024 + 128, 1, True, False, None),
        (32 * 1024 * 1024, 0, True, False, None),
        (32 * 1024 * 1024, 0, False, False, "mnnvl_multimem"),
        (8 * 1024 * 1024, 1, True, True, "mnnvl_lamport"),
        (32 * 1024 * 1024, 1, True, True, None),
    ],
)
@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_mnnvl_reduce_scatter_backend_gate(
    monkeypatch,
    world_size,
    message_bytes,
    multimem_ptr,
    multimem_initialized,
    batch_invariant,
    expected,
):
    monkeypatch.setattr(car.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(car.envs, "VLLM_BATCH_INVARIANT", batch_invariant)
    communicator = car.CustomAllreduce.__new__(car.CustomAllreduce)
    communicator.disabled = False
    communicator._ptr = 0
    communicator.world_size = world_size
    communicator.mnnvl_only = False
    communicator.fully_connected = True
    communicator.mnnvl_multicast_ptr = 1
    communicator.mnnvl_multimem_rs_supported = True
    communicator.mnnvl_multimem_rs_initialized = multimem_initialized
    communicator.mnnvl_multimem_rs_multicast_ptr = multimem_ptr
    communicator.max_mnnvl_reduce_scatter_size = 16 * 1024 * 1024
    communicator.max_mnnvl_multimem_reduce_scatter_size = 64 * 1024 * 1024
    communicator.max_reduce_scatter_size = 16 * 1024 * 1024
    inp = torch.empty(
        (world_size, message_bytes // torch.bfloat16.itemsize // world_size),
        dtype=torch.bfloat16,
    )

    assert inp.nbytes == message_bytes
    assert communicator._select_reduce_scatter_backend(inp) == expected
    assert communicator.should_custom_reduce_scatter(inp) is (expected is not None)
    assert communicator.should_mnnvl_multimem_reduce_scatter(inp) is (
        expected == "mnnvl_multimem"
    )


def test_mnnvl_multimem_reduce_scatter_skips_rendezvous_after_peer_alloc_failure(
    monkeypatch,
):
    events = []

    class FakeSymmMem:
        @staticmethod
        def empty(*_args, **_kwargs):
            events.append("empty")
            return torch.empty(1, dtype=torch.uint8)

        @staticmethod
        def rendezvous(*_args, **_kwargs):
            events.append("rendezvous")
            return None

    def report_peer_allocation_failure(group_value, **_kwargs):
        events.append("all_reduce")
        assert group_value.item() == 1
        group_value.zero_()

    monkeypatch.setattr(car, "torch_symm_mem", FakeSymmMem)
    monkeypatch.setattr(car.ops, "meta_size", lambda: 128)
    monkeypatch.setattr(car.dist, "all_reduce", report_peer_allocation_failure)
    warnings = []
    monkeypatch.setattr(
        car.logger,
        "warning_once",
        lambda message, *_args, **_kwargs: warnings.append(message),
    )

    communicator = car.CustomAllreduce.__new__(car.CustomAllreduce)
    communicator.disabled = True
    communicator._ptr = 0
    communicator.group = object()
    communicator.device = torch.device("cuda:0")
    communicator.max_mnnvl_multimem_reduce_scatter_size = 64 * 1024 * 1024
    communicator.mnnvl_multimem_rs_supported = True
    communicator.mnnvl_multimem_rs_initialized = False
    communicator.mnnvl_multimem_rs_buffer = None
    communicator.mnnvl_multimem_rs_multicast_ptr = 0

    communicator._init_mnnvl_multimem_reduce_scatter_buffer()

    assert events == ["empty", "all_reduce"]
    assert communicator.mnnvl_multimem_rs_initialized
    assert communicator.mnnvl_multimem_rs_buffer is None
    assert communicator.mnnvl_multimem_rs_multicast_ptr == 0
    assert warnings == [
        (
            "MNNVL multimem reduce-scatter symmetric-memory allocation "
            "failed on at least one rank; falling back to NCCL."
        )
    ]


def test_mnnvl_multimem_reduce_scatter_warns_on_rendezvous_failure(monkeypatch):
    events = []

    class FakeSymmMem:
        @staticmethod
        def empty(*_args, **_kwargs):
            events.append("empty")
            return torch.empty(1, dtype=torch.uint8)

        @staticmethod
        def rendezvous(*_args, **_kwargs):
            events.append("rendezvous")
            raise RuntimeError("rendezvous failed")

    def preserve_local_result(_group_value, **_kwargs):
        events.append("all_reduce")

    warnings = []
    monkeypatch.setattr(car, "torch_symm_mem", FakeSymmMem)
    monkeypatch.setattr(car.ops, "meta_size", lambda: 128)
    monkeypatch.setattr(car.dist, "all_reduce", preserve_local_result)
    monkeypatch.setattr(
        car.logger,
        "warning_once",
        lambda message, *_args, **_kwargs: warnings.append(message),
    )

    communicator = car.CustomAllreduce.__new__(car.CustomAllreduce)
    communicator.disabled = True
    communicator._ptr = 0
    communicator.group = type("Group", (), {"group_name": "test"})()
    communicator.symm_mem_group = communicator.group
    communicator.device = torch.device("cuda:0")
    communicator.max_mnnvl_multimem_reduce_scatter_size = 64 * 1024 * 1024
    communicator.mnnvl_multimem_rs_supported = True
    communicator.mnnvl_multimem_rs_initialized = False
    communicator.mnnvl_multimem_rs_buffer = None
    communicator.mnnvl_multimem_rs_multicast_ptr = 0

    communicator._init_mnnvl_multimem_reduce_scatter_buffer()

    assert events == ["empty", "all_reduce", "rendezvous", "all_reduce"]
    assert communicator.mnnvl_multimem_rs_initialized
    assert communicator.mnnvl_multimem_rs_buffer is None
    assert communicator.mnnvl_multimem_rs_multicast_ptr == 0
    assert warnings == [
        (
            "MNNVL multimem reduce-scatter symmetric-memory rendezvous "
            "failed on at least one rank; falling back to NCCL."
        )
    ]


def test_mnnvl_multimem_reduce_scatter_initializes_signals(monkeypatch):
    events = []
    buffers = []

    class FakeHandle:
        multicast_ptr = 0x3000

    class FakeSymmMem:
        @staticmethod
        def empty(size, **_kwargs):
            events.append(("empty", size))
            buffer = torch.ones(size, dtype=torch.uint8)
            buffers.append(buffer)
            return buffer

        @staticmethod
        def rendezvous(*_args, **_kwargs):
            events.append(("rendezvous", None))
            return FakeHandle()

    def preserve_local_result(*_args, **_kwargs):
        events.append(("all_reduce", None))

    monkeypatch.setattr(car, "torch_symm_mem", FakeSymmMem)
    monkeypatch.setattr(car.ops, "meta_size", lambda: 128)
    monkeypatch.setattr(
        car.torch.accelerator,
        "synchronize",
        lambda: events.append(("synchronize", None)),
    )
    monkeypatch.setattr(car.dist, "all_reduce", preserve_local_result)

    communicator = car.CustomAllreduce.__new__(car.CustomAllreduce)
    communicator.disabled = True
    communicator._ptr = 0
    communicator.group = type("Group", (), {"group_name": "test"})()
    communicator.symm_mem_group = communicator.group
    communicator.device = torch.device("cpu")
    communicator.max_mnnvl_multimem_reduce_scatter_size = 129
    communicator.mnnvl_multimem_rs_supported = True
    communicator.mnnvl_multimem_rs_initialized = False
    communicator.mnnvl_multimem_rs_buffer = None
    communicator.mnnvl_multimem_rs_multicast_ptr = 0

    communicator._init_mnnvl_multimem_reduce_scatter_buffer()

    assert events == [
        ("empty", 257),
        ("all_reduce", None),
        ("rendezvous", None),
        ("synchronize", None),
        ("all_reduce", None),
    ]
    assert torch.all(buffers[0][:128] == 0)
    assert torch.all(buffers[0][128:] == 1)
    assert communicator.mnnvl_multimem_rs_buffer_size == 129
    assert communicator.mnnvl_multimem_rs_local_ptr == buffers[0].data_ptr() + 128
    assert communicator.mnnvl_multimem_rs_multicast_ptr == 0x3080


def _vllm_custom_allreduce(device: torch.device) -> car.CustomAllreduce:
    """The TP group's vLLM CustomAllreduce. When AITER's all-reduce serves the
    group on ROCm, the group has none, so build one on it directly."""
    comm = cuda_communicator(get_tp_group())
    if comm.ca_comm is None and comm.aiter_ar_comm is not None:
        fa = car.CustomAllreduce(get_tp_group().cpu_group, device)
    else:
        assert comm.ca_comm is not None
        fa = comm.ca_comm
    assert not fa.disabled, "custom all-reduce is disabled"
    return fa


@ray.remote(num_gpus=1, max_calls=1)
def graph_allreduce(
    monkeypatch: pytest.MonkeyPatch,
    tp_size,
    pp_size,
    rank,
    distributed_init_port,
):
    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        m.delenv("HIP_VISIBLE_DEVICES", raising=False)
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        group = get_tp_group().device_group

        # A small all_reduce for warmup.
        # this is needed because device communicators might be created lazily
        # (e.g. NCCL). This will ensure that the communicator is initialized
        # before any communication happens, so that this group can be used for
        # graph capture immediately.
        data = torch.zeros(1)
        data = data.to(device=device)
        torch.distributed.all_reduce(data, group=group)
        torch.accelerator.synchronize()
        del data

        # we use the first group to communicate once
        # and the second group to communicate twice
        # and so on
        # this is used to demonstrate that each group can
        # communicate independently
        num_communication = rank // tp_size + 1

        for sz in test_sizes:
            for dtype in [torch.float32, torch.float16, torch.bfloat16]:
                with graph_capture(device=device) as graph_capture_context:
                    # use integers so result matches NCCL exactly
                    device_idx = torch.accelerator.current_device_index()
                    inp1 = torch.randint(1, 16, (sz,), dtype=dtype, device=device_idx)
                    inp2 = torch.randint(1, 16, (sz,), dtype=dtype, device=device_idx)

                    torch.accelerator.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=graph_capture_context.stream):
                        for _ in range(num_communication):
                            out1 = tensor_model_parallel_all_reduce(inp1)
                            # the input buffer is immediately modified to test
                            # synchronization
                            dist.all_reduce(inp1, group=group)
                            out2 = tensor_model_parallel_all_reduce(inp2)
                            dist.all_reduce(inp2, group=group)
                graph.replay()
                torch.testing.assert_close(out1, inp1)
                torch.testing.assert_close(out2, inp2)


@ray.remote(num_gpus=1, max_calls=1)
def eager_allreduce(
    monkeypatch: pytest.MonkeyPatch,
    tp_size,
    pp_size,
    rank,
    distributed_init_port,
):
    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        m.delenv("HIP_VISIBLE_DEVICES", raising=False)
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)

        # we use the first group to communicate once
        # and the second group to communicate twice
        # and so on
        # this is used to demonstrate that each group can
        # communicate independently
        num_communication = rank // tp_size + 1
        sz = 1024
        fa = _vllm_custom_allreduce(device)
        inp = torch.ones(sz, dtype=torch.float32, device=device)
        out = inp
        for _ in range(num_communication):
            out = fa.all_reduce(out, registered=False)
        torch.testing.assert_close(out, inp * (tp_size**num_communication))

        inp = torch.ones(sz * 4, dtype=torch.bfloat16, device=device)
        out = inp
        for _ in range(num_communication):
            out = fa.all_reduce(out, registered=False)
        torch.testing.assert_close(out, inp * (tp_size**num_communication))


def _chunked_allreduce(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    pp_size: int,
    rank: int,
    distributed_init_port: int,
    batch_invariant: bool,
):
    """Inputs above max_size are reduced in chunks and match the fixed-order
    reference bitwise, both eagerly and inside a CUDA graph. Without batch
    invariance the chunks are pinned to 1-stage. With it, the size rule picks
    the kernel, with the launch config of CUSTOM_ALL_REDUCE_BATCH_INVARIANT_CONFIGS
    where it has an entry and the stock one elsewhere."""
    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        m.delenv("HIP_VISIBLE_DEVICES", raising=False)
        if batch_invariant:
            m.setenv("VLLM_BATCH_INVARIANT", "1")
            m.delenv("VLLM_CUSTOM_ALLREDUCE_ALGO", raising=False)
        else:
            m.setenv("VLLM_CUSTOM_ALLREDUCE_ALGO", "1stage")
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        group = get_tp_group().device_group
        fa = _vllm_custom_allreduce(device)
        capability = current_platform.get_device_capability(rank)
        entry = CUSTOM_ALL_REDUCE_BATCH_INVARIANT_CONFIGS.get(
            capability.as_version_str(), {}
        ).get(tp_size)
        if batch_invariant and current_platform.is_cuda() and entry is not None:
            block_limit, max_size, one_stage_max_bytes = entry
            num_sms = current_platform.num_compute_units(rank)
            assert fa.block_limit == min(block_limit, num_sms)
            assert fa.max_size == max_size
            assert fa.one_stage_max_bytes == one_stage_max_bytes
        else:
            assert fa.block_limit == fa.one_stage_max_bytes == -1

        # Two full chunks plus a partial one.
        dtype = torch.bfloat16
        chunk_numel = fa.max_size // dtype.itemsize
        inp = torch.randn(2 * chunk_numel + 4096, device=device).to(dtype)
        gathered = [torch.empty_like(inp) for _ in range(tp_size)]
        dist.all_gather(gathered, inp, group=group)
        ref = gathered[0].float()
        for peer in gathered[1:]:
            ref = ref + peer.float()
        ref = ref.to(torch.bfloat16)

        out = fa.all_reduce(inp, registered=False)
        assert torch.equal(out, ref)

        # Weak-contiguous but not C-contiguous: a transposed matrix.
        inp_t, ref_t = inp.view(-1, 4096).t(), ref.view(-1, 4096).t()
        assert torch.equal(fa.all_reduce(inp_t, registered=False), ref_t)

        with fa.capture():
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = fa.all_reduce(inp, registered=True)
        graph.replay()
        assert torch.equal(out, ref)


@ray.remote(num_gpus=1, max_calls=1)
def chunked_allreduce(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    pp_size: int,
    rank: int,
    distributed_init_port: int,
):
    _chunked_allreduce(
        monkeypatch, tp_size, pp_size, rank, distributed_init_port, False
    )


@ray.remote(num_gpus=1, max_calls=1)
def chunked_allreduce_batch_invariant(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    pp_size: int,
    rank: int,
    distributed_init_port: int,
):
    _chunked_allreduce(monkeypatch, tp_size, pp_size, rank, distributed_init_port, True)


@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.parametrize(
    "test_target", [chunked_allreduce, chunked_allreduce_batch_invariant]
)
def test_custom_allreduce_chunked(
    monkeypatch: pytest.MonkeyPatch, tp_size, test_target
):
    if tp_size > torch.accelerator.device_count():
        pytest.skip("Not enough GPUs to run the test.")
    multi_process_parallel(monkeypatch, tp_size, 1, test_target)


@pytest.mark.parametrize("tp_size", [2])
@pytest.mark.parametrize("pipeline_parallel_size", [1, 2])
@pytest.mark.parametrize("test_target", [eager_allreduce, graph_allreduce])
def test_custom_allreduce(
    monkeypatch: pytest.MonkeyPatch,
    tp_size,
    pipeline_parallel_size,
    test_target,
):
    world_size = tp_size * pipeline_parallel_size
    if world_size > torch.accelerator.device_count():
        pytest.skip("Not enough GPUs to run the test.")
    multi_process_parallel(monkeypatch, tp_size, pipeline_parallel_size, test_target)


def _order_sensitive_inputs(
    numel: int, dtype: torch.dtype, world_size: int, seed: int
) -> torch.Tensor:
    """Per-rank inputs, shape [numel, world_size], whose sum depends on the
    order the ranks are accumulated in.

    Each element holds +B, -B and small terms t in a random rank order, with t
    below the float32 accumulator's resolution at B: adding t to B loses it,
    cancelling +B and -B first keeps it, and the difference survives the
    downcast. Ordinary random fp16/bf16 data cannot detect a changed order,
    because its float32 partial sums are exact.
    """
    log2_big, log2_tiny = {
        torch.float16: (13, -13),
        torch.bfloat16: (20, -8),
        torch.float32: (20, -8),
    }[dtype]
    gen = torch.Generator().manual_seed(seed)
    big = (torch.rand(numel, generator=gen, dtype=torch.float64) + 1) * 2.0**log2_big
    tiny = torch.rand(numel, world_size - 2, generator=gen, dtype=torch.float64) + 1
    sign = torch.randint(0, 2, tiny.shape, generator=gen) * 2 - 1
    tiny *= sign * 2.0**log2_tiny
    terms = torch.cat([big[:, None], -big[:, None], tiny], dim=1)
    order = torch.argsort(torch.rand(numel, world_size, generator=gen), dim=1)
    return torch.gather(terms, 1, order).to(dtype)


@ray.remote(num_gpus=1, max_calls=1)
def one_and_two_stage_allreduce(
    monkeypatch: pytest.MonkeyPatch,
    tp_size,
    pp_size,
    rank,
    distributed_init_port,
):
    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        m.delenv("HIP_VISIBLE_DEVICES", raising=False)
        m.setenv("VLLM_BATCH_INVARIANT", "1")
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
        fa = _vllm_custom_allreduce(device)

        # Sizes are counts of 16-byte packed elements. They straddle the
        # 512 KiB stock and 1.5 MiB batch-invariant 1-stage/2-stage cutoffs,
        # and most leave a remainder when divided by the world size, giving the
        # last rank a larger part. The block limits are the kernel's default
        # (-1) and the one the communicator picked under batch invariance.
        cases = [
            (dtype, bits, packed, block_limit)
            for dtype, bits in [
                (torch.float16, torch.int16),
                (torch.bfloat16, torch.int16),
                (torch.float32, torch.int32),
            ]
            for packed in [1021, 32771, 65536, 98303, 98304, 98305, 262139]
            for block_limit in sorted({-1, fa.block_limit})
        ]
        for dtype, bits, packed, block_limit in cases:
            fa.block_limit = block_limit
            numel = packed * (16 // torch.empty((), dtype=dtype).element_size())
            case = f"{dtype}, {packed * 16} bytes, block limit {block_limit}"

            ints = torch.randint(
                -8, 9, (numel, tp_size), generator=torch.Generator().manual_seed(0)
            ).to(dtype)
            exact = ints.sum(dim=1).to(device)
            inputs = _order_sensitive_inputs(numel, dtype, tp_size, seed=packed)
            outs = {}
            for algo in ["1stage", "2stage"]:
                m.setenv("VLLM_CUSTOM_ALLREDUCE_ALGO", algo)
                summed = fa.all_reduce(
                    ints[:, rank].contiguous().to(device), registered=False
                )
                torch.testing.assert_close(summed, exact, rtol=0, atol=0)
                outs[algo] = fa.all_reduce(
                    inputs[:, rank].contiguous().to(device), registered=False
                )
            torch.accelerator.synchronize()

            differ = outs["1stage"].view(bits) != outs["2stage"].view(bits)
            assert not differ.any(), (
                f"{case}: 2-stage differs from 1-stage in "
                f"{int(differ.sum())}/{numel} elements"
            )


def test_one_and_two_stage_allreduce_bitwise_identical(
    monkeypatch: pytest.MonkeyPatch,
):
    """Needs 4 ranks: at 2, the 2-stage owner rotation only turns a+b into b+a,
    which is commutative, so no 2-rank run can tell the orders apart.
    """
    tp_size = 4
    if tp_size > torch.accelerator.device_count():
        pytest.skip("Not enough GPUs to run the test.")
    if not car.custom_ar:
        pytest.skip("Custom all-reduce ops are not available.")
    physical_ids = [
        current_platform.visible_device_id_to_physical_device_id(i)
        for i in range(tp_size)
    ]
    if not current_platform.is_fully_connected(physical_ids):
        pytest.skip("Custom all-reduce needs fully connected GPUs above 2 ranks.")
    multi_process_parallel(monkeypatch, tp_size, 1, one_and_two_stage_allreduce)


@ray.remote(num_gpus=1, max_calls=1)
def symm_mem_allreduce(
    monkeypatch: pytest.MonkeyPatch,
    tp_size,
    pp_size,
    rank,
    distributed_init_port,
):
    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        m.delenv("HIP_VISIBLE_DEVICES", raising=False)
        # The group reports itself as spanning nodes of one NVLink fabric, so
        # the TP group's communicator takes the cross-node setup path, as on
        # GB200 trays. Symmetric memory and multicast work the same way
        # within one node.
        topology = car.get_symmetric_memory_topology
        m.setattr(
            car,
            "get_symmetric_memory_topology",
            lambda group: car.SymmetricMemoryTopology.CROSS_NODE_NVLINK,
        )
        m.setenv("VLLM_BATCH_INVARIANT", "1")
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        group = get_tp_group().device_group
        fa = cuda_communicator(get_tp_group()).ca_comm
        assert fa is not None and not fa.disabled
        assert fa.mnnvl_only and fa.batch_invariant and fa.symm_mem_buffers
        assert fa.mnnvl_multicast_ptr and not fa._capture_registered
        dtype = torch.bfloat16

        def rank_input(nbytes: int, seed: int) -> torch.Tensor:
            numel = nbytes // dtype.itemsize
            inputs = _order_sensitive_inputs(numel, dtype, tp_size, seed=seed)
            return inputs[:, rank].contiguous().to(device)

        def fixed_order_sum(inp: torch.Tensor) -> torch.Tensor:
            gathered = [torch.empty_like(inp) for _ in range(tp_size)]
            dist.all_gather(gathered, inp, group=group)
            ref = gathered[0].float()
            for peer in gathered[1:]:
                ref = ref + peer.float()
            return ref.to(dtype)

        def assert_bitwise(out: torch.Tensor, ref: torch.Tensor, case: str):
            differ = out.view(torch.int16) != ref.view(torch.int16)
            assert not differ.any(), (
                f"{case}: {int(differ.sum())}/{ref.numel()} elements differ"
            )

        # Decode-sized, both sides of the 1-stage/2-stage threshold, and above
        # max_size (chunked).
        sizes = [12 * 1024, 256 * 1024 - 16, 256 * 1024 + 16, 4 << 20]
        sizes.append(2 * fa.max_size + 8192)
        for nbytes in sizes:
            inp = rank_input(nbytes, seed=nbytes)
            assert_bitwise(
                tensor_model_parallel_all_reduce(inp),
                fixed_order_sum(inp),
                f"symm mem, {nbytes} bytes",
            )

        # All-gathers still use the MNNVL buffer; reduce-scatters use NCCL.
        inp = rank_input(64 * 1024, seed=1)
        assert fa.should_custom_all_gather(inp)
        assert not fa.should_custom_reduce_scatter(inp)
        gathered = [torch.empty_like(inp) for _ in range(tp_size)]
        dist.all_gather(gathered, inp, group=group)
        assert_bitwise(fa.custom_all_gather(inp), torch.cat(gathered), "all-gather")

        # Graph capture copies inputs into the registered buffer; replay with
        # new inputs.
        static = [
            torch.empty(n // dtype.itemsize, dtype=dtype, device=device) for n in sizes
        ]
        with fa.capture():
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outs = [fa.custom_all_reduce(s) for s in static]
        for replay in range(3):
            for nbytes, s in zip(sizes, static):
                s.copy_(rank_input(nbytes, seed=nbytes + replay + 1))
            graph.replay()
            torch.accelerator.synchronize()
            for nbytes, s, out in zip(sizes, static, outs):
                assert out is not None
                assert_bitwise(
                    out, fixed_order_sum(s), f"replay {replay}, {nbytes} bytes"
                )

        # CUDA IPC buffers, batch invariance off, with graph capture copying
        # inputs into the registered buffer (as with the cuMem graph pool).
        m.setattr(car, "get_symmetric_memory_topology", topology)
        m.setenv("VLLM_BATCH_INVARIANT", "0")
        ipc = car.CustomAllreduce(
            get_tp_group().cpu_group,
            device,
            register_graph_buffers=False,
            symm_mem_group=fa.symm_mem_group,
        )
        assert not ipc.disabled and not ipc.mnnvl_only and not ipc.symm_mem_buffers
        ipc_sizes = [n for n in sizes if n < ipc.max_size]
        for nbytes in sizes:
            inp = rank_input(nbytes, seed=nbytes)
            assert_bitwise(
                ipc.all_reduce(inp), fixed_order_sum(inp), f"ipc, {nbytes} bytes"
            )
        static = [
            torch.empty(n // dtype.itemsize, dtype=dtype, device=device)
            for n in ipc_sizes
        ]
        with ipc.capture():
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outs = [ipc.custom_all_reduce(s) for s in static]
        for replay in range(3):
            for nbytes, s in zip(ipc_sizes, static):
                s.copy_(rank_input(nbytes, seed=nbytes + replay + 1))
            graph.replay()
            torch.accelerator.synchronize()
            for nbytes, s, out in zip(ipc_sizes, static, outs):
                assert out is not None
                assert_bitwise(
                    out, fixed_order_sum(s), f"ipc replay {replay}, {nbytes} bytes"
                )
        ipc.close()


@pytest.mark.parametrize("tp_size", [2, 4, 8])
def test_custom_allreduce_symm_mem_buffers(monkeypatch: pytest.MonkeyPatch, tp_size):
    """Under batch invariance, a TP group that spans nodes of one NVLink
    fabric runs the custom all-reduce on symmetric memory buffers, with the
    same bits as the rank-ordered sum. Runs the cross-node setup on one node.
    Also covers graph capture of registered IPC buffers."""
    if tp_size > torch.accelerator.device_count():
        pytest.skip("Not enough GPUs to run the test.")
    if not car.custom_ar or car.torch_symm_mem is None:
        pytest.skip("Custom all-reduce ops or symmetric memory are not available.")
    if not current_platform.is_cuda() or not current_platform.has_device_capability(
        100
    ):
        pytest.skip("Cross-node custom all-reduce needs Blackwell GPUs.")
    physical_ids = [
        current_platform.visible_device_id_to_physical_device_id(i)
        for i in range(tp_size)
    ]
    if not current_platform.is_fully_connected(physical_ids):
        pytest.skip("Custom all-reduce needs fully connected GPUs above 2 ranks.")
    multi_process_parallel(monkeypatch, tp_size, 1, symm_mem_allreduce)
