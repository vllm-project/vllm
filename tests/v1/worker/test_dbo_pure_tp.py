# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DBO under tensor parallelism on one DP rank (with or without EP), without GPUs."""

import threading
from types import SimpleNamespace

import pytest
import torch

import vllm.distributed.parallel_state as parallel_state
import vllm.v1.worker.ubatching as ubatching
import vllm.v1.worker.workspace as workspace
from vllm.config import CUDAGraphMode, ParallelConfig, VllmConfig
from vllm.config.kernel import bind_passthrough_all2all_backend
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
)
from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.ubatch_utils import adjacent_rows, merge_ubatch_outputs


def test_merge_tensors_concatenates_along_tokens():
    a, b = torch.arange(6.0).view(3, 2), torch.arange(6.0, 10.0).view(2, 2)
    assert torch.equal(merge_ubatch_outputs([a, b]), torch.cat([a, b]))


def test_merge_recurses_into_tuples_and_lists():
    # EAGLE3 returns (hidden, aux); DSpark returns (hidden, [aux, ...]).
    h = [torch.full((2, 4), float(i)) for i in range(2)]
    aux = [
        [torch.full((2, 3), 10.0 + i), torch.full((2, 5), 20.0 + i)] for i in range(2)
    ]
    merged = merge_ubatch_outputs([(h[0], aux[0]), (h[1], aux[1])])
    assert isinstance(merged, tuple) and isinstance(merged[1], list)
    assert torch.equal(merged[0], torch.cat(h))
    assert torch.equal(merged[1][0], torch.cat([aux[0][0], aux[1][0]]))
    assert torch.equal(merged[1][1], torch.cat([aux[0][1], aux[1][1]]))


def test_merge_keeps_none_and_intermediate_tensors():
    assert merge_ubatch_outputs([None, None]) is None
    parts = [
        IntermediateTensors({"hidden_states": torch.ones(2, 4) * i}) for i in range(2)
    ]
    merged = merge_ubatch_outputs(parts)
    assert merged["hidden_states"].shape == (4, 4)


def test_adjacent_rows_is_a_view_only_for_consecutive_rows():
    """A model that writes each micro-batch's rows in place into one buffer
    gets that buffer back from the merge; anything else is concatenated."""
    buf = torch.arange(24.0).reshape(6, 4)
    merged = adjacent_rows([buf[:2], buf[2:5]])
    assert merged is not None
    assert merged.data_ptr() == buf.data_ptr()
    assert torch.equal(merged, buf[:5])
    assert adjacent_rows([buf[:2], buf[3:5]]) is None  # gap
    assert adjacent_rows([buf[2:4], buf[:2]]) is None  # out of order
    assert adjacent_rows([buf[:2], torch.zeros(2, 4)]) is None  # other buffer
    split = merge_ubatch_outputs([buf[:2], buf[3:]])
    assert torch.equal(split, torch.cat([buf[:2], buf[3:]]))


def _parallel_config(tp=4, dp=1, ep=False, dbo=True, schedule=None):
    # An explicit backend skips the GPU count check: CI may run this on one GPU.
    return ParallelConfig(
        tensor_parallel_size=tp,
        data_parallel_size=dp,
        enable_expert_parallel=ep,
        enable_dbo=dbo,
        dbo_schedule=schedule,
        distributed_executor_backend="mp",
    )


@pytest.mark.parametrize(
    ("tp", "dp", "ep", "schedule"),
    [
        (4, 1, False, "all-reduce-overlap"),
        (4, 2, False, "dispatch-combine-overlap"),
        (4, 1, True, "dispatch-combine-overlap"),
        (4, 2, True, "dispatch-combine-overlap"),
        (1, 1, False, "dispatch-combine-overlap"),
    ],
)
def test_default_dbo_schedule(tp, dp, ep, schedule):
    assert _parallel_config(tp, dp, ep).dbo_schedule == schedule


@pytest.mark.parametrize("kwargs", [dict(dp=2), dict(dp=2, ep=True), dict(tp=1)])
def test_all_reduce_overlap_rejected_outside_single_dp_rank_tp(kwargs):
    with pytest.raises(ValueError, match="all-reduce-overlap"):
        _parallel_config(schedule="all-reduce-overlap", **kwargs)


@pytest.mark.parametrize(
    ("ep", "schedule"),
    [
        (False, "dispatch-combine-overlap"),
        (True, "all-reduce-overlap"),
    ],
)
def test_explicit_dbo_schedule_is_kept(ep, schedule):
    config = _parallel_config(ep=ep, schedule=schedule)
    assert config.dbo_schedule == schedule


@pytest.mark.parametrize("dbo", [False, True])
def test_dflash_draft_at_tp1_reresolves_dbo_schedule(dbo):
    """A TP-1 DFlash draft under a pure-TP target re-resolves the schedule for
    its own topology; the target keeps all-reduce-overlap."""
    from vllm.v1.worker.gpu.spec_decode.dflash.utils import draft_parallel_config

    target = _parallel_config(tp=8, dbo=dbo)
    assert target.dbo_schedule == "all-reduce-overlap"
    draft = draft_parallel_config(target, 1)
    assert draft.tensor_parallel_size == 1
    assert draft.dbo_schedule == "dispatch-combine-overlap"
    assert target.dbo_schedule == "all-reduce-overlap"
    assert draft_parallel_config(target, 8) is target


def _config(
    tp=4,
    dp=1,
    ep=False,
    spec=False,
    mm=False,
    enc_dec=False,
    hybrid=False,
    schedule=None,
    dcp=1,
    eplb=False,
    engram_config=None,
    use_replayssm=False,
    use_recoverssm=False,
):
    parallel_config = _parallel_config(tp, dp, ep, schedule=schedule)
    parallel_config.decode_context_parallel_size = dcp
    parallel_config.enable_eplb = eplb
    return SimpleNamespace(
        model_config=SimpleNamespace(
            is_multimodal_model=mm,
            is_encoder_decoder=enc_dec,
            is_hybrid=hybrid,
            architecture="ErgoForCausalLM",
            hf_text_config=SimpleNamespace(enable_ihc=False),
        ),
        kernel_config=SimpleNamespace(moe_backend="auto"),
        parallel_config=parallel_config,
        lora_config=None,
        speculative_config=object() if spec else None,
        engram_config=engram_config,
        use_replayssm_trackers=use_replayssm,
        cache_config=SimpleNamespace(use_kda_recoverssm=use_recoverssm),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL),
        is_mm_encoder_only=False,
    )


@pytest.mark.parametrize(
    ("kwargs", "rejected"),
    [
        # non-EP TP on one DP rank: the vision encoder runs outside the split
        (dict(mm=True), None),
        (dict(spec=True, mm=True), None),
        # text-only TP+EP on one DP rank opting into all-reduce-overlap
        (dict(ep=True, schedule="all-reduce-overlap"), None),
        (dict(ep=True, spec=True, schedule="all-reduce-overlap"), None),
        # multimodal + EP, DP>1, or TP=1 stay rejected
        (dict(mm=True, dp=2), "multimodal"),
        (dict(mm=True, ep=True), "multimodal"),
        (dict(mm=True, ep=True, schedule="all-reduce-overlap"), "multimodal"),
        (dict(mm=True, dp=2, ep=True), "multimodal"),
        (dict(mm=True, tp=1), "multimodal"),
        # encoder-decoder models stay out under pure TP too
        (dict(enc_dec=True), "multimodal"),
        # tp-ep-overlap supports both standard and hybrid MoE models
        (dict(ep=True, schedule="tp-ep-overlap"), None),
        (dict(ep=True, schedule="tp-ep-overlap", hybrid=True), None),
        (dict(ep=True, schedule="tp-ep-overlap", mm=True), None),
        (dict(ep=True, schedule="tp-ep-overlap", dcp=2), "decode context parallelism"),
        (dict(ep=True, schedule="tp-ep-overlap", eplb=True), "EPLB"),
        (dict(ep=True, schedule="tp-ep-overlap", use_replayssm=True), "ReplaySSM"),
        (dict(ep=True, schedule="tp-ep-overlap", use_recoverssm=True), "RecoverSSM"),
        (
            dict(
                ep=True,
                schedule="tp-ep-overlap",
                engram_config=SimpleNamespace(
                    cpu_offload=True, disk_offload=False, peer_group_size=0
                ),
            ),
            "PLE",
        ),
    ],
)
def test_dbo_unsupported_features(kwargs, rejected):
    unsupported = VllmConfig._get_dbo_unsupported_features(_config(**kwargs))
    if rejected is None:
        assert unsupported == []
    else:
        assert any(rejected in u for u in unsupported), unsupported


@pytest.mark.parametrize("backend", ["flashinfer_moe_ep_cutedsl", "deep_gemm_mega_moe"])
def test_tp_ep_dbo_rejects_backend_owned_communication(backend):
    cfg = _config(ep=True, schedule="all-reduce-overlap")
    cfg.kernel_config.moe_backend = backend
    cfg.parallel_config.all2all_backend = "allgather_reducescatter"
    bind_passthrough_all2all_backend(backend, cfg.parallel_config)
    unsupported = VllmConfig._get_dbo_unsupported_features(cfg)
    assert any("megakernels" in reason for reason in unsupported)


@pytest.mark.parametrize("ep", [False, True])
@pytest.mark.parametrize("arch", ["HYV4ForCausalLM", "HYV4VLForConditionalGeneration"])
def test_all_reduce_overlap_rejects_ihc_sequence_parallel(ep, arch):
    cfg = _config(
        ep=ep,
        mm=(arch == "HYV4VLForConditionalGeneration" and not ep),
        schedule="all-reduce-overlap" if ep else None,
    )
    cfg.model_config.architecture = arch
    assert not VllmConfig._get_dbo_unsupported_features(cfg)
    cfg.model_config.hf_text_config.enable_ihc = True
    unsupported = VllmConfig._get_dbo_unsupported_features(cfg)
    assert any("sequence parallelism" in reason for reason in unsupported)


@pytest.mark.parametrize("ep", [False, True])
@pytest.mark.parametrize("arch", ["DeepseekV32ForCausalLM", "GlmMoeDsaForCausalLM"])
def test_all_reduce_overlap_rejects_cuda_residual_sequence_parallel(
    monkeypatch, ep, arch
):
    from vllm import envs
    from vllm.platforms import current_platform

    cfg = _config(ep=ep, schedule="all-reduce-overlap" if ep else None)
    cfg.model_config.architecture = arch
    monkeypatch.setattr(type(current_platform), "is_cuda", lambda self: True)
    monkeypatch.setattr(envs, "VLLM_RESIDUAL_SP_MIN_TOKENS", 1024)
    unsupported = VllmConfig._get_dbo_unsupported_features(cfg)
    assert any("sequence parallelism" in reason for reason in unsupported)
    monkeypatch.setattr(envs, "VLLM_RESIDUAL_SP_MIN_TOKENS", 0)
    assert not VllmConfig._get_dbo_unsupported_features(cfg)


def _parallel(
    threshold_prefill=8192, threshold_decode=32768, schedule="all-reduce-overlap"
):
    return SimpleNamespace(
        use_ubatching=True,
        dbo_schedule=schedule,
        num_ubatches=2,
        dbo_prefill_token_threshold=threshold_prefill,
        dbo_decode_token_threshold=threshold_decode,
    )


@pytest.mark.parametrize(
    (
        "schedule",
        "num_tokens",
        "uniform_decode",
        "allow",
        "need_eager",
        "expected_mode",
        "expected_ubatches",
    ),
    [
        # prefill above its threshold: split
        ("all-reduce-overlap", 16384, False, True, True, CUDAGraphMode.NONE, 2),
        # below: whole
        ("all-reduce-overlap", 4096, False, True, True, CUDAGraphMode.NONE, 1),
        # a decode step uses the decode threshold
        ("all-reduce-overlap", 16384, True, True, True, CUDAGraphMode.NONE, 1),
        # the caller did not allow a split
        ("all-reduce-overlap", 16384, False, False, True, CUDAGraphMode.NONE, 1),
        # decode at/above threshold with FULL graph candidate: split eagerly
        ("all-reduce-overlap", 32768, True, True, False, CUDAGraphMode.NONE, 2),
        # decode below threshold with FULL graph candidate: keep FULL graph
        ("all-reduce-overlap", 16384, True, True, False, CUDAGraphMode.FULL, 1),
        # tp-ep-overlap: prefill above threshold splits; decode stays single-batch
        ("tp-ep-overlap", 16384, False, True, True, CUDAGraphMode.NONE, 2),
        ("tp-ep-overlap", 65536, True, True, False, CUDAGraphMode.FULL, 1),
    ],
)
def test_single_dp_rank_splits_on_its_own(
    schedule,
    num_tokens,
    uniform_decode,
    allow,
    need_eager,
    expected_mode,
    expected_ubatches,
):
    cg_manager = None
    if not need_eager:
        full_desc = BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL,
            num_tokens=num_tokens,
            num_reqs=num_tokens,
            uniform_token_count=1,
        )
        cg_manager = SimpleNamespace(dispatch=lambda *args, **kwargs: full_desc)
    desc, sync = dispatch_cg_and_sync_dp(
        cg_manager,  # type: ignore[arg-type]
        num_reqs=2 if need_eager else num_tokens,
        num_tokens=num_tokens,
        uniform_token_count=None if need_eager else 1,
        dp_size=1,
        dp_rank=0,
        need_eager=need_eager,
        parallel_config=_parallel(schedule=schedule),
        allow_ubatching=allow,
        uniform_decode=uniform_decode,
    )
    assert sync is None
    assert desc.num_ubatches == expected_ubatches
    assert desc.cg_mode == expected_mode


@pytest.mark.parametrize(
    ("schedule", "dp_size", "expect_twin"),
    [
        ("all-reduce-overlap", 1, False),
        ("all-reduce-overlap", 2, True),
        ("dispatch-combine-overlap", 1, True),
        ("dispatch-combine-overlap", 2, True),
    ],
)
def test_all_reduce_overlap_skips_ubatch_twin_only_on_single_dp_rank(
    schedule, dp_size, expect_twin
):
    full_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL,
        num_tokens=32,
        num_reqs=32,
        uniform_token_count=1,
    )
    mgr = CudaGraphManager.__new__(CudaGraphManager)
    mgr.ubatch_runner = object()  # type: ignore[assignment]
    mgr.vllm_config = SimpleNamespace(  # type: ignore[assignment]
        parallel_config=SimpleNamespace(
            use_ubatching=True,
            dbo_schedule=schedule,
            data_parallel_size=dp_size,
            num_ubatches=2,
            dbo_decode_token_threshold=32,
            dbo_prefill_token_threshold=256,
        )
    )
    twin = mgr._maybe_ubatch_twin(full_desc)
    if expect_twin:
        assert twin is not None and twin.num_ubatches == 2
    else:
        assert twin is None


@pytest.mark.parametrize(("num_ubatches", "expected"), [(1, 0), (2, 1)])
def test_workspace_id_shared_across_microbatches(monkeypatch, num_ubatches, expected):
    # TP-only DBO on the V2 runner keeps one workspace set.
    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: 1)
    manager = workspace.WorkspaceManager(
        torch.device("cpu"), num_ubatches=num_ubatches, num_lanes=1
    )
    assert manager._get_workspace_id() == expected


def _ubatch_contexts(schedule):
    return ubatching.make_ubatch_contexts(
        num_micro_batches=2,
        compute_stream=object(),
        comm_stream=object(),
        forward_contexts=[object(), object()],  # type: ignore[list-item]  # stand-ins
        ready_barrier=threading.Barrier(3),
        schedule=schedule,
    )


def test_dbo_enabled_for_a_schedule(monkeypatch):
    # Checks that belong to one schedule (the MoE all-to-all hand-off) must
    # not fire under another.
    monkeypatch.setattr(ubatching, "_SCHEDULE", None)
    _ubatch_contexts("all-reduce-overlap")
    assert not ubatching.dbo_enabled("all-reduce-overlap")
    monkeypatch.setattr(ubatching, "_THREAD_ID_TO_CONTEXT", {0: 0})
    assert ubatching.dbo_enabled()
    assert ubatching.dbo_enabled("all-reduce-overlap")
    assert not ubatching.dbo_enabled("dispatch-combine-overlap")


def test_all_reduce_hand_off_is_a_no_op_under_another_schedule(monkeypatch):
    monkeypatch.setattr(ubatching, "_SCHEDULE", None)
    ctx = _ubatch_contexts("dispatch-combine-overlap")[0]
    # The streams are stand-ins: a hand-off that ran would raise.
    ctx.switch_to_comm_sync("all-reduce-overlap")
    ctx.yield_and_switch_from_comm_to_compute("all-reduce-overlap")
    assert ctx.current_stream is ctx.compute_stream


@pytest.mark.parametrize("is_tp_group", [True, False])
def test_all_reduce_uses_device_communicator_outside_a_microbatch(
    monkeypatch, is_tp_group
):
    # A step that is not split takes the normal all-reduce.
    monkeypatch.setattr(ubatching, "_THREAD_ID_TO_CONTEXT", {})
    group = parallel_state.GroupCoordinator.__new__(parallel_state.GroupCoordinator)
    group.device_communicator = SimpleNamespace(all_reduce=lambda x: x + 1)
    monkeypatch.setattr(parallel_state, "_TP", group if is_tp_group else None)
    x = torch.ones(2)
    assert torch.equal(group._all_reduce_out_place(x), x + 1)


def test_tp_ep_overlap_parallel_config_and_sequence_parallel_moe():
    config = ParallelConfig(
        tensor_parallel_size=4,
        data_parallel_size=1,
        enable_expert_parallel=True,
        enable_dbo=True,
        dbo_schedule="tp-ep-overlap",
        distributed_executor_backend="mp",
    )
    assert config.all2all_backend == "allgather_reducescatter"
    assert config.use_sequence_parallel_moe
    assert config.use_all2all


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(tp=1, dp=1, ep=True),
        dict(tp=4, dp=2, ep=True),
        dict(tp=4, dp=1, ep=False),
    ],
)
def test_tp_ep_overlap_rejected_for_invalid_topology(kwargs):
    with pytest.raises(ValueError, match="tp-ep-overlap"):
        _parallel_config(schedule="tp-ep-overlap", **kwargs)


def test_tp_ep_overlap_rejects_unsupported_a2a_backend():
    with pytest.raises(ValueError, match="tp-ep-overlap"):
        ParallelConfig(
            tensor_parallel_size=4,
            data_parallel_size=1,
            enable_expert_parallel=True,
            enable_dbo=True,
            dbo_schedule="tp-ep-overlap",
            all2all_backend="deepep_high_throughput",
            distributed_executor_backend="mp",
        )


def test_tp_ep_overlap_collectives_handoff_via_dbo_tp_ep_comm(monkeypatch):
    calls = []

    def fake_comm(fn, *args, **kwargs):
        calls.append(fn.__name__)
        return fn(*args, **kwargs)

    monkeypatch.setattr(ubatching, "dbo_tp_ep_comm", fake_comm)
    monkeypatch.setattr(
        ubatching,
        "dbo_enabled",
        lambda schedule=None: schedule in (None, "tp-ep-overlap"),
    )
    group = parallel_state.GroupCoordinator.__new__(parallel_state.GroupCoordinator)

    def all_reduce(x):
        return x + 1

    def all_gather(x, dim):
        return torch.cat([x, x], dim=dim)

    def reduce_scatter(x, dim):
        return x[:1]

    group.device_communicator = SimpleNamespace(
        all_reduce=all_reduce,
        all_gather=all_gather,
        reduce_scatter=reduce_scatter,
    )
    monkeypatch.setattr(parallel_state, "_TP", group)
    x = torch.ones(2, 4)
    assert torch.equal(group._all_reduce_out_place(x), x + 1)
    assert group._all_gather_out_place(x, 0).shape == (4, 4)
    assert group._reduce_scatter_out_place(x, 0).shape == (1, 4)
    assert calls == ["all_reduce", "all_gather", "reduce_scatter"]


def test_sp_collectives_bypass_custom_fast_path_under_tp_ep_overlap(monkeypatch):
    from vllm.models.common.ops import sequence_parallel

    custom_called = False

    def fail_custom(name, x):
        nonlocal custom_called
        custom_called = True
        return x

    monkeypatch.setattr(sequence_parallel, "_custom_collective", fail_custom)
    monkeypatch.setattr(
        sequence_parallel,
        "dbo_enabled",
        lambda schedule=None: schedule == "tp-ep-overlap",
    )
    monkeypatch.setattr(
        sequence_parallel, "get_tensor_model_parallel_world_size", lambda: 2
    )
    monkeypatch.setattr(
        sequence_parallel, "tensor_model_parallel_all_gather", lambda x, dim: x + 2
    )
    monkeypatch.setattr(
        sequence_parallel, "tensor_model_parallel_reduce_scatter", lambda x, dim: x + 3
    )

    x = torch.zeros(2, 4)
    assert torch.equal(sequence_parallel.sp_all_gather(x), x + 2)
    assert torch.equal(sequence_parallel.sp_reduce_scatter(x), x + 3)
    assert not custom_called


def test_dbo_comm_stream_priority_high_on_cuda(monkeypatch):
    from vllm import platforms

    monkeypatch.setattr(
        platforms, "current_platform", SimpleNamespace(is_cuda_alike=lambda: True)
    )
    assert ubatching.dbo_comm_stream_priority() == -1
    monkeypatch.setattr(
        platforms, "current_platform", SimpleNamespace(is_cuda_alike=lambda: False)
    )
    assert ubatching.dbo_comm_stream_priority() == 0


def test_ag_rs_all2all_manager_caps_dbo_comm_sms():
    from vllm.distributed.device_communicators.all2all import AgRsAll2AllManager

    manager = AgRsAll2AllManager.__new__(AgRsAll2AllManager)
    assert manager.max_sms_used() == 8


def test_non_tp_all_reduce_skips_dbo_tp_ep_comm(monkeypatch):
    called = False

    def fail_comm(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("non-TP group should not use dbo_tp_ep_comm")

    monkeypatch.setattr(ubatching, "dbo_tp_ep_comm", fail_comm)
    monkeypatch.setattr(
        ubatching,
        "dbo_enabled",
        lambda schedule=None: schedule in (None, "tp-ep-overlap"),
    )
    other_group = parallel_state.GroupCoordinator.__new__(
        parallel_state.GroupCoordinator
    )
    other_group.device_communicator = SimpleNamespace(all_reduce=lambda x: x + 1)
    tp_group = parallel_state.GroupCoordinator.__new__(parallel_state.GroupCoordinator)
    monkeypatch.setattr(parallel_state, "_TP", tp_group)
    x = torch.ones(2, 4)
    assert torch.equal(other_group._all_reduce_out_place(x), x + 1)
    assert not called


def test_pynccl_bind_stream_propagates_registered_windows(monkeypatch):
    from vllm.distributed.device_communicators import pynccl

    registered: list[tuple[str, int, int]] = []

    class FakeNccl:
        def ncclCommWindowRegister(self, comm, ptr, size, flag):
            registered.append((comm, int(ptr.value), size))
            return (comm, int(ptr.value), size)

    def make_comm(name):
        comm = pynccl.PyNcclCommunicator.__new__(pynccl.PyNcclCommunicator)
        comm.disabled = False
        comm.device = torch.device("cpu")
        comm.group = object()
        comm.comm = name
        comm.nccl = FakeNccl()
        comm._stream_comms = {}
        comm._registered_windows = []
        return comm

    parent = make_comm("main")
    child = make_comm("stream")
    monkeypatch.setattr(pynccl, "PyNcclCommunicator", lambda group, device: child)
    monkeypatch.setattr(parent, "_stream_handle", lambda stream: 101)

    parent.register_comm_window_raw(0x1000, 4096)
    parent.bind_stream(object())  # type: ignore[arg-type]
    parent.register_comm_window_raw(0x2000, 8192)

    assert registered == [
        ("main", 0x1000, 4096),
        ("stream", 0x1000, 4096),
        ("main", 0x2000, 8192),
        ("stream", 0x2000, 8192),
    ]


def test_all_gather_batched_symm_mem_reuses_persistent_scratch():
    from vllm.distributed.device_communicators.cuda_communicator import (
        CudaCommunicator,
    )

    events: list[str] = []
    scratches: dict[str, torch.Tensor] = {}

    class FakePyNccl:
        def group_start(self):
            events.append("start")

        def all_gather(self, out, inp):
            events.append(f"ag:{tuple(out.shape)}")
            out.fill_(float(inp[0, 0].item()))

        def group_end(self):
            events.append("end")

    comm = CudaCommunicator.__new__(CudaCommunicator)
    comm.pynccl_comm = FakePyNccl()  # type: ignore[assignment]
    comm.world_size = 2

    def fake_scratch(role, shape, dtype, device):
        buf = scratches.setdefault(role, torch.empty(shape, dtype=dtype, device=device))
        return buf

    comm._get_symm_scratch = fake_scratch  # type: ignore[method-assign]
    outs = comm._all_gather_batched_symm_mem(
        [torch.ones(2, 3), torch.full((2, 1), 2.0)]
    )
    assert events == ["start", "ag:(4, 3)", "ag:(4, 1)", "end"]
    assert list(scratches) == ["ag_batch_out_0", "ag_batch_out_1"]
    assert outs[0].data_ptr() != scratches["ag_batch_out_0"].data_ptr()
    assert outs[1].data_ptr() != scratches["ag_batch_out_1"].data_ptr()
    assert torch.equal(outs[0], torch.ones(4, 3))
    assert torch.equal(outs[1], torch.full((4, 1), 2.0))
