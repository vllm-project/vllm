# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ctypes
from contextlib import contextmanager
from functools import cache

import torch

import vllm.envs as envs
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_dp_group, get_ep_group
from vllm.distributed.device_communicators.all2all import AgRsAll2AllManager
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
    AiterMxfp4Experts,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
    MoEPrepareAndFinalizeNaiveDPEPModular,
)
from vllm.v1.worker.ubatching import dbo_enabled
from vllm.v1.worker.workspace import WorkspaceManager, current_workspace_manager


@cache
def _make_comm_stream(device: torch.device) -> torch.cuda.Stream:
    """Keep one worker-lifetime stream per device for the slices' collectives.
    Only a compute stream restricted to part of the CUs gets a queue created
    with its CU mask: with all CUs, such a queue made the split steps slower
    than a plain stream."""
    from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

    runtime = CudaRTLibrary()
    lib = runtime.lib
    pointer = ctypes.c_void_p
    words = ctypes.POINTER(ctypes.c_uint32)
    get_mask = lib.hipExtStreamGetCUMask
    get_mask.argtypes = [pointer, ctypes.c_uint32, words]
    with torch.accelerator.device_index(device.index):
        compute = torch.cuda.current_stream(device)
        num_cus = torch.cuda.get_device_properties(device).multi_processor_count
        count = (num_cus + 31) // 32
        mask = (ctypes.c_uint32 * count)()
        runtime.CUDART_CHECK(get_mask(compute.cuda_stream, count, mask))
        if sum(bin(word).count("1") for word in mask) >= num_cus:
            return torch.cuda.Stream(device=device)
        create = lib.hipExtStreamCreateWithCUMask
        create.argtypes = [ctypes.POINTER(pointer), ctypes.c_uint32, words]
        destroy = lib.hipStreamDestroy
        destroy.argtypes = [pointer]
        handle = pointer()
        runtime.CUDART_CHECK(create(ctypes.byref(handle), count, mask))
        try:
            # The caching allocator can keep blocks associated with this handle
            # after tensors and temporary Python stream references go away.
            # Let HIP release the queue at worker exit together with the context.
            return torch.cuda.ExternalStream(handle.value, device=device)
        except BaseException:
            destroy(handle)
            raise


@contextmanager
def _piece_sizes(metadata, sizes):
    previous = metadata.local_sizes
    metadata.local_sizes = sizes
    try:
        yield
    finally:
        metadata.local_sizes = previous


def _split(
    kernel,
    hidden,
    w1,
    w2,
    ids,
    weights,
    activation,
    experts,
    expert_map,
    rank,
    sizes,
    comm_stream,
    chunks=2,
    shared=None,
):
    metadata = get_forward_context().dp_metadata
    assert min(sizes) >= chunks and sizes[rank] == hidden.shape[0]
    # Slice k of a rank with n rows holds rows [n * k // chunks, n * (k + 1) //
    # chunks), so every rank derives every slice's sizes from `sizes`.
    bounds = [[n * k // chunks for n in sizes] for k in range(chunks + 1)]
    parts = [[b - a for a, b in zip(lo, hi)] for lo, hi in zip(bounds, bounds[1:])]
    rows = [slice(lo[rank], hi[rank]) for lo, hi in zip(bounds, bounds[1:])]
    compute = torch.cuda.current_stream(hidden.device)
    comm = comm_stream
    output = hidden.new_empty(
        (hidden.shape[0], kernel.fused_experts.output_hidden_dim(hidden.shape[1]))
    )

    def gather(i):
        with torch.cuda.stream(comm), _piece_sizes(metadata, parts[i]):
            return kernel._prepare(
                hidden[rows[i]],
                weights[rows[i]],
                ids[rows[i]],
                experts,
                expert_map,
                False,
            )

    def expert(i, prepared):
        q, scale, token_meta, gathered_ids, gathered_weights = prepared
        private = (
            hidden.new_empty((sum(parts[i]), output.shape[-1]))
            if i < chunks - 1
            else None
        )
        with _piece_sizes(metadata, parts[i]):
            y = kernel._fused_experts(
                in_dtype=hidden.dtype,
                a1q=q,
                a1q_scale=scale,
                w1=w1,
                w2=w2,
                topk_weights=gathered_weights,
                topk_ids=gathered_ids,
                activation=activation,
                global_num_experts=experts,
                local_num_experts=w1.shape[0],
                expert_map=expert_map,
                apply_router_weight_on_input=False,
                expert_tokens_meta=token_meta,
                output_alias=private,
            )
            # C(i+1) may overwrite an internal workspace while R(i) still reads
            # it. The last R is joined on the compute stream before the caller
            # can reuse it.
            if private is not None and y.data_ptr() != private.data_ptr():
                return y.clone()
            return y

    def scatter(i, prepared, result):
        with torch.cuda.stream(comm), _piece_sizes(metadata, parts[i]):
            kernel._finalize(
                output[rows[i]],
                result,
                hidden[rows[i]],
                prepared[4],
                prepared[3],
                False,
                None,
                None,
            )

    comm.wait_stream(compute)
    try:
        prepared, gathered, results = [], [], []
        for i in range(chunks):
            prepared.append(gather(i))
            gathered.append(torch.cuda.Event())
            gathered[i].record(comm)
        if shared is not None:
            # Shared experts up to their down projection while G0 is in flight,
            # the down projection while the last R is.
            finish_shared = shared[0].forward_in_stages(shared[1])
        for i in range(chunks):
            # C(i) only needs G(i), not R(i-1).
            compute.wait_event(gathered[i])
            results.append(expert(i, prepared[i]))
            comm.wait_stream(compute)
            scatter(i, prepared[i], results[i])
        if shared is not None:
            finish_shared()
    except BaseException:
        # A partially submitted expert may still read comm-allocated inputs.
        comm.wait_stream(compute)
        raise
    finally:
        # A partially submitted collective may still use compute-owned storage.
        compute.wait_stream(comm)
    return output


def _reserve_unsplit_workspace(
    manager: WorkspaceManager, rows: int, width: int, dtype: torch.dtype
) -> None:
    # AITER manages its own scratch. The modular kernel reserves one output
    # of this shape even when the caller supplies an alias. Preserve that
    # high-water mark for whole calls after graph capture locks the workspace.
    if not manager.is_locked():
        manager.get_simultaneous(((rows, width), dtype))


def _supports_layout(sizes, width, element_bytes, chunks=2, min_tokens=None):
    if len(sizes) < 2 or chunks < 2 or min(sizes) < chunks:
        return False
    if min_tokens is not None:
        return sum(sizes) >= min_tokens
    # Below 320 MiB the extra expert launches have not been validated.
    return sum(sizes) * width * element_bytes >= 320 * 1024**2


def _eager_dp_context():
    """The forward context if this step may be split, else None."""
    if not is_forward_context_available():
        return None
    ctx = get_forward_context()
    if (
        ctx.cudagraph_runtime_mode != CUDAGraphMode.NONE
        or ctx.dp_metadata is None
        or torch.cuda.is_current_stream_capturing()
        or dbo_enabled()
    ):
        return None
    return ctx


def _num_chunks(kernel, sizes, width, element_bytes):
    """The slice count if a layer of `kernel` with per-rank row counts `sizes`
    is split, else None. Every input is the same on all ranks."""
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return None
    pf = kernel.prepare_finalize
    if (
        not isinstance(pf, MoEPrepareAndFinalizeNaiveDPEPModular)
        or pf.is_sequence_parallel
        or not isinstance(kernel.fused_experts, AiterMxfp4Experts)
        or pf.supports_async()
        or getattr(kernel.fused_experts, "_lora_context", None) is not None
    ):
        return None
    chunks = envs.VLLM_ROCM_MOE_SPLIT_AG_RS_CHUNKS
    if not _supports_layout(
        sizes,
        width,
        element_bytes,
        chunks,
        envs.VLLM_ROCM_MOE_SPLIT_AG_RS_MIN_TOKENS,
    ):
        return None
    ep = get_ep_group()
    if not isinstance(
        getattr(ep.device_communicator, "all2all_manager", None), AgRsAll2AllManager
    ):
        return None
    dp = get_dp_group()
    if ep.world_size != dp.world_size or dp.world_size != len(sizes):
        return None
    return chunks


def defers_shared_experts(kernel) -> bool:
    """Whether the shared experts of the current step should be left to
    `kernel` to run in the split AG/RS windows
    (VLLM_ROCM_MOE_SPLIT_AG_RS_SHARED_EXPERTS). Called before routing, when
    the per-rank sizes are not set yet, so it reads the DP token counts."""
    if not (
        envs.VLLM_ROCM_MOE_SPLIT_AG_RS
        and envs.VLLM_ROCM_MOE_SPLIT_AG_RS_SHARED_EXPERTS
        and not envs.VLLM_BATCH_INVARIANT
    ):
        return False
    ctx = _eager_dp_context()
    if ctx is None:
        return False
    metadata = ctx.dp_metadata
    sizes = metadata.local_sizes
    if sizes is None:
        sizes = metadata.num_tokens_across_dp_cpu.tolist()
    width = kernel.fused_experts.moe_config.hidden_dim
    return _num_chunks(kernel, sizes, width, torch.bfloat16.itemsize) is not None


def try_split(
    kernel,
    hidden,
    w1,
    w2,
    ids,
    weights,
    activation,
    experts,
    expert_map,
    apply_weight,
    shared_experts=None,
    shared_experts_input=None,
):
    # Shared experts left to this kernel (see `defers_shared_experts`) run in
    # the split's AG/RS windows, or here before an unsplit layer.
    pending = (
        shared_experts is not None
        and not kernel.prepare_finalize.supports_async()
        and not shared_experts.has_output
    )
    shared = (shared_experts, shared_experts_input) if pending else None
    output = _try_split(
        kernel,
        hidden,
        w1,
        w2,
        ids,
        weights,
        activation,
        experts,
        expert_map,
        apply_weight,
        shared,
    )
    if output is None and pending:
        shared_experts.forward_in_stages(shared_experts_input)()
    return output


def _try_split(
    kernel,
    hidden,
    w1,
    w2,
    ids,
    weights,
    activation,
    experts,
    expert_map,
    apply_weight,
    shared,
):
    ctx = _eager_dp_context()
    if (
        ctx is None
        or ctx.dp_metadata.local_sizes is None
        or apply_weight
        or hidden.dtype != torch.bfloat16
    ):
        return None
    sizes = ctx.dp_metadata.local_sizes
    chunks = _num_chunks(kernel, sizes, hidden.shape[-1], hidden.element_size())
    if chunks is None:
        return None
    rank = get_dp_group().rank_in_group
    # All ranks derive the same decision from this vector.
    assert hidden.shape[0] == sizes[rank]
    _reserve_unsplit_workspace(
        current_workspace_manager(),
        sum(sizes),
        kernel.fused_experts.output_hidden_dim(hidden.shape[-1]),
        kernel.fused_experts.workspace_dtype(hidden.dtype),
    )
    return _split(
        kernel,
        hidden,
        w1,
        w2,
        ids,
        weights,
        activation,
        w1.shape[0] if experts == -1 else experts,
        expert_map,
        rank,
        sizes,
        _make_comm_stream(hidden.device),
        chunks,
        shared,
    )
