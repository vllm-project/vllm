# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe import FusedMoEFactory
from vllm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEKernelModularImpl,
)
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExperts,
    SharedExpertsOrder,
)
from vllm.model_executor.layers.quantization.quark.quark_moe import (
    QuarkOCP_MX_MoEMethod,
)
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
        # Note: "moonep" is intentionally excluded because VllmConfig
        # validation rejects moonep + EPLB (vllm/config/vllm.py).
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


def test_eplb_determine_shared_experts_order_modes(monkeypatch):
    """Verify _determine_shared_experts_order selects the expected mode."""
    import vllm.envs as envs

    monkeypatch.setattr(envs, "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD", 256)

    def _make_order_subject(
        *,
        all2all_backend: str,
        mk_can_overlap: bool,
        stream: object | None,
        use_fi_nvl_two_sided_kernels: bool = False,
    ) -> SharedExperts:
        se = _make_shared_experts(
            all2all_backend=all2all_backend,
            enable_eplb=True,
            use_fi_nvl_two_sided_kernels=use_fi_nvl_two_sided_kernels,
        )
        se._mk_can_overlap_shared_experts = lambda: mk_can_overlap
        se._stream = stream
        return se

    # 1. Async prepare/finalize (e.g. deepep_low_latency): MK_INTERNAL_OVERLAPPED
    #    even with no aux stream and across both sides of the token threshold.
    async_se = _make_order_subject(
        all2all_backend="deepep_low_latency",
        mk_can_overlap=True,
        stream=None,
    )
    for num_tokens in (16, 512):
        assert (
            async_se._determine_shared_experts_order(torch.empty(num_tokens, 8))
            == SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
        )

    # 2. Synchronous prepare/finalize with an aux stream:
    #    MULTI_STREAM_OVERLAPPED at/below threshold, NO_OVERLAP above it.
    sync_se = _make_order_subject(
        all2all_backend="passthrough",
        mk_can_overlap=False,
        stream=object(),
    )
    for num_tokens in (16, 256):
        assert (
            sync_se._determine_shared_experts_order(torch.empty(num_tokens, 8))
            == SharedExpertsOrder.MULTI_STREAM_OVERLAPPED
        )
    for num_tokens in (257, 512):
        assert (
            sync_se._determine_shared_experts_order(torch.empty(num_tokens, 8))
            == SharedExpertsOrder.NO_OVERLAP
        )

    # 3. Synchronous prepare/finalize without an aux stream (e.g.
    #    VLLM_DISABLE_SHARED_EXPERTS_STREAM=1): always NO_OVERLAP.
    no_stream_se = _make_order_subject(
        all2all_backend="alltoall_batched",
        mk_can_overlap=False,
        stream=None,
    )
    assert (
        no_stream_se._determine_shared_experts_order(torch.empty(16, 8))
        == SharedExpertsOrder.NO_OVERLAP
    )

    # 4. Guard active overrides async MK overlap.
    guarded_se = _make_order_subject(
        all2all_backend="deepep_low_latency",
        mk_can_overlap=True,
        stream=object(),
        use_fi_nvl_two_sided_kernels=True,
    )
    assert (
        guarded_se._determine_shared_experts_order(torch.empty(16, 8))
        == SharedExpertsOrder.NO_OVERLAP
    )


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


def test_quark_ocp_mx_forwards_shared_experts_under_mk_overlap():
    """Regression test: QuarkOCP_MX_MoEMethod.apply must forward shared_experts.

    Exercises the real FusedMoEKernelModularImpl._finalize() async combine /
    hook / receiver path when MK_INTERNAL_OVERLAPPED is active, verifying the
    shared MLP runs exactly once overlapped between finalize_async and receive.
    """
    events: list[str] = []

    class _CountingSharedMLP(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            events.append("shared_mlp")
            return x * 2.0

    shared_mlp = _CountingSharedMLP()
    moe_config = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(
            enable_eplb=True,
            all2all_backend="deepep_high_throughput",
            use_fi_nvl_two_sided_kernels=False,
        )
    )
    shared_experts = SharedExperts.__new__(SharedExperts)
    nn.Module.__init__(shared_experts)
    shared_experts.enable_dbo = False
    shared_experts._output = [None, None]
    shared_experts._layer = shared_mlp
    shared_experts._moe_config = moe_config
    shared_experts._mk_can_overlap_shared_experts = lambda: True
    shared_experts._lora_fully_sharded = False
    shared_experts._stream = None

    class _AsyncPrepareFinalize:
        def supports_async(self) -> bool:
            return True

        def finalize_async(
            self,
            output: torch.Tensor,
            fused_out: torch.Tensor,
            topk_weights: torch.Tensor,
            topk_ids: torch.Tensor,
            apply_router_weight_on_input: bool,
            weight_and_reduce_impl,
        ):
            events.append("finalize_async")

            def _hook():
                events.append("hook")

            def _receiver():
                events.append("receiver")
                output.copy_(fused_out)

            return _hook, _receiver

    class _AsyncModularKernel:
        prepare_finalize = _AsyncPrepareFinalize()
        fused_experts = SimpleNamespace(finalize_weight_and_reduce_impl=lambda: None)
        _maybe_apply_shared_experts = (
            FusedMoEKernelModularImpl._maybe_apply_shared_experts
        )

        def apply(
            self,
            *,
            hidden_states: torch.Tensor,
            topk_weights: torch.Tensor,
            topk_ids: torch.Tensor,
            apply_router_weight_on_input: bool = False,
            shared_experts: SharedExperts | None = None,
            shared_experts_input: torch.Tensor | None = None,
            **_kwargs,
        ) -> torch.Tensor:
            output = torch.empty_like(hidden_states)
            return FusedMoEKernelModularImpl._finalize(
                self,
                output,
                hidden_states,
                hidden_states,
                topk_weights,
                topk_ids,
                apply_router_weight_on_input,
                shared_experts,
                shared_experts_input,
            )

    method = QuarkOCP_MX_MoEMethod.__new__(QuarkOCP_MX_MoEMethod)
    method.moe_kernel = _AsyncModularKernel()

    layer = SimpleNamespace(
        w13_weight=torch.zeros(2, 4, 4),
        w2_weight=torch.zeros(2, 4, 4),
        activation="silu",
        global_num_experts=2,
        apply_router_weight_on_input=False,
        expert_map=None,
    )
    x = torch.ones(4, 8)
    shared_in = torch.full((4, 8), 3.0)
    topk_weights = torch.ones(4, 1)
    topk_ids = torch.zeros(4, 1, dtype=torch.int64)

    assert (
        shared_experts._determine_shared_experts_order(shared_in)
        == SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
    )
    # Runner-side NO_OVERLAP call is a no-op when MK owns the overlap.
    assert shared_experts(shared_in, SharedExpertsOrder.NO_OVERLAP) is None
    assert events == []

    routed_out = method.apply(
        layer=layer,
        x=x,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        shared_experts=shared_experts,
        shared_experts_input=shared_in,
    )
    assert torch.equal(routed_out, x)
    assert events == ["finalize_async", "shared_mlp", "hook", "receiver"]
    assert torch.equal(shared_experts.output, shared_in * 2.0)


def _build_shared_experts(
    *,
    all2all_backend: str = "passthrough",
    enable_dbo: bool = False,
    layer: nn.Module | None = None,
) -> tuple[nn.Module, SharedExperts]:
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        get_marlin_workspace,
    )

    class _MarlinSharedMLP(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            ws = get_marlin_workspace(x.device)
            assert ws.device == x.device
            return x + 1.0

    moe_config = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(
            enable_eplb=True,
            all2all_backend=all2all_backend,
            use_fi_nvl_two_sided_kernels=False,
        )
    )
    se = SharedExperts(
        layer=_MarlinSharedMLP() if layer is None else layer,
        moe_config=moe_config,
        enable_dbo=enable_dbo,
        mk_can_overlap_shared_experts=lambda: False,
    )
    return nn.Sequential(se), se


def _run_shared_experts(
    se: SharedExperts, num_tokens: int, device: torch.device
) -> torch.Tensor:
    x = torch.ones((num_tokens, 8), device=device, dtype=torch.bfloat16)
    if se.maybe_forward_async(x):
        se.wait()
    else:
        se(x, SharedExpertsOrder.NO_OVERLAP)
    return se.output


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_non_marlin_shared_experts_do_not_reserve_marlin_locks(monkeypatch):
    import vllm.envs as envs
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        get_marlin_workspace,
    )
    from vllm.v1.worker.workspace import (
        init_workspace_manager,
        lock_workspace,
        reset_workspace_manager,
    )

    monkeypatch.setattr(envs, "VLLM_DISABLE_SHARED_EXPERTS_STREAM", False)
    monkeypatch.setattr(envs, "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD", 256)
    device = torch.device("cuda", torch.accelerator.current_device_index())
    reset_workspace_manager()
    try:
        init_workspace_manager(device)
        _, se = _build_shared_experts(layer=nn.Identity())
        _run_shared_experts(se, 4096, device)
        # A routed Marlin call outside the shared MLP must stay on the main stream.
        get_marlin_workspace(device)
        lock_workspace()
        assert torch.all(_run_shared_experts(se, 16, device) == 1.0)
        with (
            torch.cuda.stream(se._stream),
            pytest.raises(AssertionError, match="Workspace is locked"),
        ):
            get_marlin_workspace(device)
    finally:
        reset_workspace_manager()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_large_batches_warm_aux_stream_marlin_workspace(monkeypatch):
    """A short eager batch can use the aux stream after large-only warmup."""
    import vllm.envs as envs
    from vllm.v1.worker.workspace import (
        init_workspace_manager,
        lock_workspace,
        reset_workspace_manager,
    )

    monkeypatch.setattr(envs, "VLLM_DISABLE_SHARED_EXPERTS_STREAM", False)
    monkeypatch.setattr(envs, "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD", 256)

    device = torch.device("cuda", torch.accelerator.current_device_index())
    reset_workspace_manager()
    try:
        init_workspace_manager(device)
        _, se = _build_shared_experts()
        _run_shared_experts(se, 4096, device)
        _run_shared_experts(se, 512, device)
        lock_workspace()
        assert torch.all(_run_shared_experts(se, 16, device) == 2.0)
    finally:
        reset_workspace_manager()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_profile_run_reserves_aux_stream_marlin_workspace_before_lock(monkeypatch):
    """Large-batch profiling prepares aux-stream Marlin locks.

    The first aux-stream lookup happens only after lock_workspace() so a
    missing reservation cannot be masked by an earlier unlocked read.
    """
    import vllm.envs as envs
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.workspace import (
        init_workspace_manager,
        lock_workspace,
        reset_workspace_manager,
    )

    monkeypatch.setattr(envs, "VLLM_DISABLE_SHARED_EXPERTS_STREAM", False)
    monkeypatch.setattr(envs, "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD", 256)

    device = torch.device("cuda", torch.accelerator.current_device_index())
    reset_workspace_manager()
    try:
        init_workspace_manager(device)
        model, se = _build_shared_experts()
        dummy_calls: list[int] = []

        def _dummy_run(num_tokens: int, **_kw):
            dummy_calls.append(num_tokens)
            return _run_shared_experts(se, num_tokens, device), None

        runner = GPUModelRunner.__new__(GPUModelRunner)
        runner.vllm_config = SimpleNamespace(
            aux_output_config=SimpleNamespace(enabled=False)
        )
        runner.aux_output_connector = None
        runner.model = model
        runner.speculator = None
        runner.supports_mm_inputs = False
        runner.is_last_pp_rank = False
        runner.max_num_tokens = 4096
        runner.encoder_cache = None
        runner.pooling_runner = None
        runner.ec_connector = SimpleNamespace(reset=lambda: None)
        runner._dummy_run = _dummy_run

        runner.profile_run()
        lock_workspace()
        assert dummy_calls == [4096]

        # First aux-stream lookup happens after locking.
        out = _run_shared_experts(se, 16, device)
        torch.accelerator.synchronize()
        assert out.shape == (16, 8)
        assert torch.all(out == 2.0)
    finally:
        reset_workspace_manager()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cold_capture_model_reserves_aux_stream_marlin_workspace_before_lock(
    monkeypatch,
):
    """Cold capture preserves locks prepared by large batches.

    No manual reservation and no aux-stream lookup occur before locking.
    """
    import vllm.envs as envs
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.workspace import (
        current_workspace_manager,
        init_workspace_manager,
        reset_workspace_manager,
    )

    monkeypatch.setattr(envs, "VLLM_DISABLE_SHARED_EXPERTS_STREAM", False)
    monkeypatch.setattr(envs, "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD", 256)

    device = torch.device("cuda", torch.accelerator.current_device_index())
    reset_workspace_manager()
    try:
        init_workspace_manager(device)
        model, se = _build_shared_experts()
        _run_shared_experts(se, 4096, device)
        _run_shared_experts(se, 512, device)

        dummy_calls: list[tuple[int, bool]] = []
        runner = GPUModelRunner.__new__(GPUModelRunner)
        runner.model = model
        runner.model_state = SimpleNamespace(
            supports_mm_inputs=False,
            capture_inner_cudagraphs=lambda *a, **kw: None,
        )
        runner.cudagraph_manager = SimpleNamespace(
            needs_capture=lambda: True,
            capture=lambda *a, **kw: None,
            capture_stream=None,
        )
        runner.lora_config = None
        runner.maybe_setup_dummy_loras = lambda _cfg: nullcontext()
        runner.input_buffers = None
        runner.pcp_manager = None
        runner.intermediate_tensors = None
        runner.block_tables = None
        runner.attn_groups = None
        runner.kv_cache_config = None
        runner.use_aux_hidden_state_outputs = False
        runner.pp_handler = None
        runner.speculator = None
        runner.adaptive_verification = None
        runner.kv_connector = SimpleNamespace(reset_capture_state=lambda: None)
        runner._dummy_run = lambda num_tokens, **kw: dummy_calls.append(
            (num_tokens, kw.get("skip_eplb", False))
        )

        runner.capture_model(profile_only=False)
        assert current_workspace_manager().is_locked()
        assert dummy_calls == []

        # First aux-stream lookup happens after locking.
        out = _run_shared_experts(se, 16, device)
        torch.accelerator.synchronize()
        assert out.shape == (16, 8)
        assert torch.all(out == 2.0)
    finally:
        reset_workspace_manager()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_pp_encoder_only_capture_issues_no_collectives(monkeypatch):
    """PP=2 dense model with encoder-only capture must not invoke PP collectives."""
    import vllm.distributed.parallel_state as parallel_state
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    device = torch.device("cuda", torch.accelerator.current_device_index())
    pp_collectives: list[str] = []

    class _FailOnPPCollective:
        world_size = 2

        def cpu_all_reduce_(self, *_a, **_kw):
            pp_collectives.append("cpu_all_reduce_")
            raise AssertionError("PP collective must not run during encoder capture")

    monkeypatch.setattr(parallel_state, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: _FailOnPPCollective())

    reset_workspace_manager()
    try:
        init_workspace_manager(device)
        dense_model = nn.Sequential(nn.Linear(8, 8, device=device))

        def _make_runner(*, has_encoder_cg: bool) -> GPUModelRunner:
            r = GPUModelRunner.__new__(GPUModelRunner)
            r.model = dense_model
            r.model_state = SimpleNamespace(
                supports_mm_inputs=True,
                encoder_runner=SimpleNamespace(
                    has_cudagraph=lambda: has_encoder_cg,
                    capture=lambda: None,
                ),
            )
            r.cudagraph_manager = SimpleNamespace(needs_capture=lambda: False)
            r.lora_config = None
            r.maybe_setup_dummy_loras = lambda _cfg: nullcontext()
            r.speculator = None
            r._dummy_run = lambda *_a, **_kw: (_ for _ in ()).throw(
                AssertionError("_dummy_run must not run in encoder-only capture")
            )
            return r

        rank0 = _make_runner(has_encoder_cg=True)
        rank1 = _make_runner(has_encoder_cg=False)

        # Rank 1 returns early; Rank 0 captures encoder-only without hanging on PP.
        assert rank1.capture_model(profile_only=True) == 0
        rank0.capture_model(profile_only=True)
        assert rank1.capture_model(profile_only=False) == 0
        rank0.capture_model(profile_only=False)
        assert pp_collectives == []
    finally:
        reset_workspace_manager()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_elastic_ep_scale_up_and_dbo_lanes_reserve_locally(monkeypatch):
    """ElasticEPScalingExecutor.warm_and_capture() reserves DBO/lane locks locally."""
    import vllm.distributed.elastic_ep.elastic_execute as elastic_exec_mod
    import vllm.envs as envs
    import vllm.model_executor.layers.fused_moe.runner.shared_experts as se_mod
    import vllm.v1.worker.gpu.warmup as warmup_mod
    import vllm.v1.worker.workspace as workspace_mod
    from vllm.distributed.elastic_ep.elastic_execute import ElasticEPScalingExecutor
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        get_marlin_workspace,
    )
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.workspace import (
        current_workspace_manager,
        init_workspace_manager,
        lock_workspace,
        reset_workspace_manager,
        use_workspace_lane,
    )

    monkeypatch.setattr(envs, "VLLM_DISABLE_SHARED_EXPERTS_STREAM", False)
    monkeypatch.setattr(envs, "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD", 256)
    monkeypatch.setattr(
        elastic_exec_mod,
        "get_ep_all2all_manager",
        lambda: SimpleNamespace(mask_remote_ranks=lambda: nullcontext()),
    )
    monkeypatch.setattr(elastic_exec_mod, "skip_dp_coordination", lambda: nullcontext())
    monkeypatch.setattr(
        warmup_mod, "preserve_serving_state", lambda _runner: nullcontext()
    )

    device = torch.device("cuda", torch.accelerator.current_device_index())

    # Simulate DBO (2 ubatches) + 2 lanes (target lane 0, draft lane 1) and
    # an elastic EP scale-up cycle via ElasticEPScalingExecutor.warm_and_capture().
    reset_workspace_manager()
    try:
        init_workspace_manager(device, num_ubatches=2, num_lanes=2)
        target_model, target_se = _build_shared_experts(
            all2all_backend="allgather_reducescatter",
            enable_dbo=True,
        )
        draft_model, draft_se = _build_shared_experts(
            all2all_backend="allgather_reducescatter",
            enable_dbo=False,
        )

        dummy_calls: list[int] = []

        def _dummy_run(num_tokens: int, **_kw):
            dummy_calls.append(num_tokens)
            with use_workspace_lane(1):
                _run_shared_experts(draft_se, num_tokens, device)
            return _run_shared_experts(target_se, num_tokens, device), None

        runner = GPUModelRunner.__new__(GPUModelRunner)
        runner.model = target_model
        runner.speculator = SimpleNamespace(model=draft_model)
        runner.draft_context = lambda: use_workspace_lane(1)
        runner.max_num_tokens = 4096
        runner._dummy_run = _dummy_run

        executor = ElasticEPScalingExecutor.__new__(ElasticEPScalingExecutor)
        executor._release_cuda_graphs = lambda: None
        executor._can_reuse_fused_moe_kernel = lambda: True
        executor._disable_flashinfer_autotune = lambda: nullcontext()
        executor._suppress_eplb = lambda: nullcontext()
        worker = SimpleNamespace(
            model_runner=runner,
            randomize_dummy_inputs=False,
            compile_or_warm_up_model=lambda: None,
        )
        executor.worker_ref = lambda: worker

        # Start from a locked workspace, then run the real scale-up entry point.
        # Only large batches run before the workspace is locked again.
        lock_workspace()
        executor.warm_and_capture()
        assert current_workspace_manager().is_locked()
        assert dummy_calls == [4096]

        # First aux-stream lookups happen after locking: verify both DBO
        # microbatches on lane 0 and microbatch 0 on lane 1 hit distinct
        # pre-reserved Marlin lock tensors.
        active_ubatch = [0]
        monkeypatch.setattr(
            workspace_mod, "dbo_current_ubatch_id", lambda: active_ubatch[0]
        )
        monkeypatch.setattr(se_mod, "dbo_current_ubatch_id", lambda: active_ubatch[0])
        seen_ptrs: list[int] = []
        for ubatch_id in (0, 1):
            active_ubatch[0] = ubatch_id
            with use_workspace_lane(0):
                out = _run_shared_experts(target_se, 16, device)
                assert torch.all(out == 2.0)
                with torch.cuda.stream(target_se._stream):
                    seen_ptrs.append(get_marlin_workspace(device).data_ptr())
        assert seen_ptrs[0] != seen_ptrs[1]

        active_ubatch[0] = 0
        with use_workspace_lane(1):
            out = _run_shared_experts(draft_se, 16, device)
            assert torch.all(out == 2.0)
            with torch.cuda.stream(draft_se._stream):
                draft_ptr = get_marlin_workspace(device).data_ptr()
        assert draft_ptr not in seen_ptrs
        torch.accelerator.synchronize()
    finally:
        reset_workspace_manager()


def test_stream_context_keeps_current_stream_in_sync(monkeypatch):
    """stream_context updates current_stream() for both CUDA and generic streams."""
    import vllm.envs as envs
    from vllm.platforms import current_platform
    from vllm.utils.torch_utils import current_stream, stream_context

    class _FakeStream:
        def __init__(self) -> None:
            self.entered = False
            self.exited = False

        def __enter__(self) -> "_FakeStream":
            self.entered = True
            return self

        def __exit__(self, *args) -> None:
            self.exited = True

    before = current_stream()
    fake = _FakeStream()
    with stream_context(fake):  # type: ignore[arg-type]
        assert fake.entered
        assert current_stream() is fake
    assert fake.exited
    assert current_stream() is before

    if torch.cuda.is_available() and current_platform.is_cuda_alike():
        monkeypatch.setattr(envs, "VLLM_DISABLE_SHARED_EXPERTS_STREAM", False)
        monkeypatch.setattr(envs, "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD", 256)

        main = current_stream()
        cuda_stream = torch.cuda.Stream()
        ext_stream = torch.cuda.ExternalStream(
            cuda_stream.cuda_stream, device=cuda_stream.device
        )
        for aux in (cuda_stream, ext_stream):
            with stream_context(aux):
                assert current_stream() == aux
            assert current_stream() == main

        observed: list[object] = []

        class _RecordStream(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                observed.append(current_stream())
                return x

        _, se = _build_shared_experts(layer=_RecordStream())
        se._stream = cuda_stream
        x = torch.zeros((4, 8), device=cuda_stream.device, dtype=torch.bfloat16)
        assert se.maybe_forward_async(x)
        se.wait()
        assert observed == [cuda_stream]
        assert current_stream() == main
