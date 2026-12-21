# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe import FusedMoEFactory
from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts
from vllm.model_executor.models.interfaces import MixtureOfExperts


def _make_shared_experts(
    *,
    all2all_backend: str = "allgather_reducescatter",
    enable_eplb: bool = True,
    use_fi_nvl_two_sided_kernels: bool = False,
    lora_fully_sharded: bool = False,
    shard_sequence_parallel: bool = False,
) -> SharedExperts:
    shared_experts = SharedExperts.__new__(SharedExperts)
    shared_experts._lora_fully_sharded = lora_fully_sharded
    shared_experts._layer = SimpleNamespace(
        shard_sequence_parallel=shard_sequence_parallel
    )
    shared_experts._moe_config = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(
            enable_eplb=enable_eplb,
            all2all_backend=all2all_backend,
            use_fi_nvl_two_sided_kernels=use_fi_nvl_two_sided_kernels,
        )
    )
    return shared_experts


def _bounding_byte_range(tensor: torch.Tensor) -> tuple[int, int]:
    elem_size = tensor.element_size()
    min_offset = 0
    max_offset = 0
    for size, stride in zip(tensor.shape, tensor.stride()):
        span = (size - 1) * stride
        if span < 0:
            min_offset += span
        else:
            max_offset += span
    base = tensor.data_ptr()
    return (base + min_offset * elem_size, base + (max_offset + 1) * elem_size)


def _merged_byte_ranges(tensor: torch.Tensor) -> list[tuple[int, int]]:
    base = tensor.data_ptr()
    elem_size = tensor.element_size()
    if tensor.is_contiguous():
        return [(base, base + tensor.numel() * elem_size)]

    offsets = [0]
    for size, stride in zip(tensor.shape, tensor.stride()):
        if size == 1:
            continue
        step = stride * elem_size
        offsets = [off + i * step for off in offsets for i in range(size)]
    raw = sorted((base + off, base + off + elem_size) for off in offsets)
    merged: list[tuple[int, int]] = []
    for start, end in raw:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True iff two tensors share at least one byte of live storage."""
    if a.numel() == 0 or b.numel() == 0:
        return False
    if a.device.type == "meta" or b.device.type == "meta":
        return False
    if a.device != b.device:
        return False

    a_lo, a_hi = _bounding_byte_range(a)
    b_lo, b_hi = _bounding_byte_range(b)
    if not (a_lo < b_hi and b_lo < a_hi):
        return False
    if a.is_contiguous() and b.is_contiguous():
        return True

    ranges_a = _merged_byte_ranges(a)
    ranges_b = _merged_byte_ranges(b)
    i = j = 0
    while i < len(ranges_a) and j < len(ranges_b):
        sa, ea = ranges_a[i]
        sb, eb = ranges_b[j]
        if sa < eb and sb < ea:
            return True
        if ea <= eb:
            i += 1
        else:
            j += 1
    return False


@pytest.mark.parametrize(
    "all2all_backend",
    [
        "allgather_reducescatter",
        "alltoall_batched",
        "deepep_high_throughput",
        "deepep_low_latency",
        "deepep_v2",
        "flashinfer_nvlink_one_sided",
        "moonep",
        "mooncake_ep",
        "mori",
        "mori_high_throughput",
        "mori_low_latency",
        "nixl_ep",
        "passthrough",
    ],
)
def test_eplb_allows_shared_experts_overlap_for_all_backends(all2all_backend: str):
    shared_experts = _make_shared_experts(
        all2all_backend=all2all_backend,
        enable_eplb=True,
        use_fi_nvl_two_sided_kernels=False,
    )
    assert not shared_experts._disable_shared_experts_overlap


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lora_fully_sharded": True},
        {"shard_sequence_parallel": True},
        {"use_fi_nvl_two_sided_kernels": True},
    ],
    ids=["fully_sharded_lora", "shard_sequence_parallel", "fi_nvl_two_sided"],
)
def test_shared_experts_overlap_keeps_existing_guards(kwargs: dict[str, bool]):
    shared_experts = _make_shared_experts(enable_eplb=True, **kwargs)
    assert shared_experts._disable_shared_experts_overlap


def test_tensors_overlap_exact_alias_checks():
    # Non-contiguous shared buffer with disjoint contiguous routed weight.
    x = torch.empty(3, 8)
    shared_buffer = x[:, :4]
    routed_disjoint = x[:1, 4:]
    assert not shared_buffer.is_contiguous()
    assert routed_disjoint.is_contiguous()
    assert not _tensors_overlap(shared_buffer, routed_disjoint)

    # Non-contiguous shared buffer with genuinely overlapping routed weight.
    routed_overlapping = x[:1, 2:6]
    assert routed_overlapping.is_contiguous()
    assert _tensors_overlap(shared_buffer, routed_overlapping)

    # Interleaved disjoint slices.
    interleaved = torch.empty(16)
    assert not _tensors_overlap(interleaved[::2], interleaved[1::2])

    # Separate Storage objects backed by overlapping vs disjoint byte slices.
    raw = bytearray(64)
    mv = memoryview(raw)
    t_a = torch.frombuffer(mv[0:32], dtype=torch.uint8)
    t_b = torch.frombuffer(mv[16:48], dtype=torch.uint8)
    t_c = torch.frombuffer(mv[32:64], dtype=torch.uint8)
    assert t_a.untyped_storage().data_ptr() != t_b.untyped_storage().data_ptr()
    assert t_a.untyped_storage().data_ptr() != t_c.untyped_storage().data_ptr()
    assert _tensors_overlap(t_a, t_b)
    assert not _tensors_overlap(t_a, t_c)

    # Same param, slice view, transposed view, and registered buffer.
    base = torch.zeros(4, 8)
    assert _tensors_overlap(base, base)
    assert _tensors_overlap(base, base[1:3, 2:6])
    assert _tensors_overlap(base, base.t())
    assert _tensors_overlap(base, base.view(-1)[:4])

    # Meta and empty tensors never overlap.
    meta_a = torch.empty(4, 8, device="meta")
    meta_b = torch.empty(4, 8, device="meta")
    assert not _tensors_overlap(meta_a, meta_b)
    assert not _tensors_overlap(base, torch.empty(0))
    assert not _tensors_overlap(torch.empty(0), torch.empty(0))


class _SharedMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, dtype: torch.dtype):
        super().__init__()
        self.up = nn.Linear(hidden_size, intermediate_size * 2, bias=False, dtype=dtype)
        self.down = nn.Linear(intermediate_size, hidden_size, bias=False, dtype=dtype)
        self.register_buffer("scale_buf", torch.ones(hidden_size, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.up(x).chunk(2, dim=-1)
        return self.down(nn.functional.silu(gate) * up) * self.scale_buf


@override_parallel_groups(SingleRankGroup())
def test_real_moe_runner_eplb_weights_exclude_shared_experts(monkeypatch):
    """Regression test for #28377 using a real MoERunner/RoutedExperts path.

    EPLB weight collection must never return shared-expert parameters or
    buffers, even when FusedMoEKernel or an external nn.Module holds
    references to the shared-expert module.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        import vllm.envs as envs

        # SharedExperts.__init__ allocates a CUDA aux stream unless disabled.
        monkeypatch.setattr(envs, "VLLM_DISABLE_SHARED_EXPERTS_STREAM", True)
    dtype = torch.bfloat16
    hidden_size = 64
    intermediate_size = 128

    vllm_config = VllmConfig()
    vllm_config.parallel_config.enable_eplb = True
    vllm_config.compilation_config.static_forward_context = {}

    with torch.device(device), set_current_vllm_config(vllm_config):
        shared_mlp = _SharedMLP(hidden_size, intermediate_size, dtype)
        runner = FusedMoEFactory(
            num_experts=4,
            top_k=2,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            shared_experts=shared_mlp,
            enable_eplb=True,
            params_dtype=dtype,
            prefix="model.layers.0.mlp.experts",
        )
        quant_method = runner.routed_experts.quant_method
        quant_method.process_weights_after_loading(runner.routed_experts)

        assert runner.shared_experts is not None
        assert runner.shared_experts._layer is shared_mlp
        # UnquantizedFusedMoEMethod is still a CustomOp (nn.Module), so the
        # #28377 leak is prevented because shared experts live on MoERunner
        # (outside RoutedExperts) and FusedMoEKernel is not an nn.Module.
        assert runner.shared_experts not in runner.routed_experts.modules()
        assert shared_mlp not in runner.routed_experts.modules()
        if quant_method.moe_kernel is not None:
            assert not isinstance(quant_method.moe_kernel, nn.Module)
            # Even if the kernel holds a reference to shared experts,
            # RoutedExperts.named_modules() cannot traverse through it.
            quant_method.moe_kernel._shared_ref = shared_mlp
            quant_method.moe_kernel._wrapper_ref = runner.shared_experts

        # An external nn.Module referencing both runner and shared experts
        # must also not leak shared parameters into EPLB weight collection.
        _holder = nn.ModuleList([shared_mlp, runner.shared_experts])

        shared_tensors = [
            *shared_mlp.named_parameters(),
            *shared_mlp.named_buffers(),
        ]
        assert len(shared_tensors) == 3

        expert_weights = list(runner.get_expert_weights())
        assert len(expert_weights) > 0
        for idx, ew in enumerate(expert_weights):
            for s_name, s_tensor in shared_tensors:
                assert not _tensors_overlap(ew, s_tensor), (
                    f"expert weight {idx} overlaps shared tensor '{s_name}'"
                )

        # Also exercise MixtureOfExperts.set_eplb_state() end-to-end.
        model = SimpleNamespace(moe_layers=[runner])
        expert_load = torch.zeros((1, 4), dtype=torch.int64, device=device)
        log2phy = torch.zeros((1, 4, 1), dtype=torch.int64, device=device)
        logcnt = torch.ones((1, 4), dtype=torch.int64, device=device)
        MixtureOfExperts.set_eplb_state(model, expert_load, log2phy, logcnt)
        assert len(model.expert_weights) == 1
        assert len(model.expert_weights[0]) == len(expert_weights)
        for idx, registered in enumerate(model.expert_weights[0]):
            for s_name, s_tensor in shared_tensors:
                assert not _tensors_overlap(registered, s_tensor), (
                    f"registered EPLB weight {idx} overlaps shared tensor '{s_name}'"
                )
