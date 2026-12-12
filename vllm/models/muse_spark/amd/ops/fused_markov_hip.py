# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark Markov rounds of Muse Spark TP8 (--monokernel, one request) as
one resident 198-CTA HIP launch a rank: markov_w2 held in registers, one tagged
64-bit P2P atom a rank and round, the draft-logit cache rows pushed to the
owner rank. Same Gumbel stream as the stock sampler. Every peer wait is bounded
and stops on the fused layers' failure word. Any other step runs `fallback`."""

from __future__ import annotations

import ctypes
import functools
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.models.muse_spark.amd.mono.decoder import register_health_check
from vllm.models.muse_spark.amd.ops import fused_markov
from vllm.models.muse_spark.amd.ops.fused_decode_tail import FL_FAIL, load_hip

logger = init_logger(__name__)

_LIB: ctypes.CDLL | None = None
_STATES: dict[int, Any] = {}
_LOGGED: set[Any] = set()


class _PeerCache:
    """Every rank's draft-logit cache, mapped by every rank (the IPC handle of
    the allocation that holds it + the offset): no new memory."""

    def __init__(self, t: torch.Tensor, group: Any) -> None:
        from vllm.distributed.device_communicators.cuda_wrapper import (
            CudaRTLibrary,
            cudaIpcMemHandle_t,
        )

        lib = CudaRTLibrary()
        rank = dist.get_rank(group=group)
        base, size = ctypes.c_void_p(), ctypes.c_size_t()
        f = lib.lib.hipMemGetAddressRange
        f.restype = ctypes.c_int
        f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        err = f(ctypes.byref(base), ctypes.byref(size), ctypes.c_void_p(t.data_ptr()))
        if err != 0 or base.value is None:
            raise RuntimeError(f"hipMemGetAddressRange failed ({err})")
        off = t.data_ptr() - base.value
        assert off + t.numel() * t.element_size() <= size.value
        handle = lib.cudaIpcGetMemHandle(ctypes.c_void_p(base.value))
        items: list[Any] = [None] * dist.get_world_size(group=group)
        dist.all_gather_object(items, (bytes(handle), off), group=group)
        self.pointers = []
        for r, (raw, o) in enumerate(items):
            if r == rank:
                self.pointers.append(t.data_ptr())
                continue
            ptr = lib.cudaIpcOpenMemHandle(cudaIpcMemHandle_t.from_buffer_copy(raw))
            self.pointers.append(ptr.value + o)


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        lib = load_hip("fused_markov_hip")
        lib.fused_markov_hip_mbox_nbytes.argtypes = []
        lib.fused_markov_hip_mbox_nbytes.restype = ctypes.c_int64
        lib.fused_markov_hip_local_nbytes.argtypes = []
        lib.fused_markov_hip_local_nbytes.restype = ctypes.c_int64
        lib.fused_markov_hip_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.fused_markov_hip_launch.restype = ctypes.c_int
        _LIB = lib
    return _LIB


class _HipMarkovState:
    def __init__(
        self, spec: Any, group: Any, dev: torch.device, vocab: int, tp_size: int
    ) -> None:
        from vllm.models.muse_spark.amd.mono.peer import PeerBuffer

        lib = _get_lib()
        self.W = tp_size
        self.VS = vocab // tp_size
        self.mbox_pb = PeerBuffer(int(lib.fused_markov_hip_mbox_nbytes()), group)
        self.rank = self.mbox_pb.rank
        self.mbox_arr = (ctypes.c_uint64 * tp_size)(*self.mbox_pb.pointers)
        fp = FL_FAIL[torch.accelerator.current_device_index()]
        lib.fused_markov_hip_set_fail(
            (ctypes.c_uint64 * len(fp[0]))(*fp[0]), fp[1], len(fp[0])
        )
        self.local_state = torch.zeros(
            (int(lib.fused_markov_hip_local_nbytes()),), dtype=torch.uint8, device=dev
        )
        cache = spec.draft_logits.values if spec.draft_logits is not None else None
        self.pcache = _PeerCache(cache, group) if cache is not None else None
        self.cache_arr = (
            (ctypes.c_uint64 * tp_size)(*self.pcache.pointers)
            if self.pcache is not None
            else (ctypes.c_uint64 * tp_size)(*([0] * tp_size))
        )
        self.health_view = self.local_state[8:12].view(torch.int32)
        self.steps = 0
        self.host_h = torch.zeros((1,), dtype=torch.int32, pin_memory=True)
        self.event: torch.cuda.Event | None = None

    def poll_health(self) -> None:
        if torch.cuda.is_current_stream_capturing():
            return
        self.steps += 1
        if self.event is not None and self.event.query():
            self.event = None
            h = int(self.host_h[0])
            if h != 0:
                raise RuntimeError(
                    f"fl: fused_markov_hip timed out (rank {self.rank}, health={h:#x})"
                )
        if self.event is None and self.steps % 64 == 0:
            self.host_h.copy_(self.health_view, non_blocking=True)
            self.event = torch.cuda.Event()
            self.event.record()


def _can_use_hip(spec: Any, num_reqs: int, tp_size: int) -> str | None:
    if FL_FAIL.get(torch.accelerator.current_device_index()) is None:
        return "no fused-layer health words"
    why = fused_markov._why_not(spec, num_reqs)
    if why is not None:
        return why
    if bool(spec.use_fp64_gumbel):
        return "fp64 Gumbel noise"
    if getattr(spec.model.lm_head, "tp_size", tp_size) != tp_size:
        return "an lm_head that is not vocab-sharded over the TP group"
    if num_reqs != 1:
        return f"num_reqs={num_reqs} != 1"
    if tp_size <= 1 or tp_size > 8:
        return f"tp_size={tp_size}"
    if spec.num_speculative_steps <= 0 or spec.num_speculative_steps > 16:
        return f"n_spec={spec.num_speculative_steps}"
    head = spec.model.model.markov_head
    w1, w2 = head.markov_w1.weight, head.markov_w2.weight
    if w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        return "markov weights not bf16"
    if w1.shape[1] != 512 or w2.shape[1] != 512:
        return f"rank={w1.shape[1]} != 512"
    vocab = w2.shape[0]
    if vocab > 262144 or (vocab % tp_size) != 0:
        return f"vocab={vocab}"
    vs = vocab // tp_size
    if (vs % 8) != 0 or ((vs + 127) // 128) > 256:
        return f"vs={vs}"
    if spec.draft_logits is not None:
        c = spec.draft_logits.values
        if (
            c.dtype != torch.bfloat16
            or c.stride(-1) != 1
            or (c.stride(0) % 8) != 0
            or (c.stride(1) % 8) != 0
        ):
            return "cache layout"
        if spec.draft_logits.row_mapping is not None:
            return "sharded cache row_mapping"
    return None


def wrap(fallback: Callable[[Any, int, torch.Tensor], bool]) -> Callable:
    """The DSpark model's `sample_sequential`: the HIP launch where it applies,
    else `fallback`."""
    return functools.partial(_sample_sequential, fallback)


def _sample_sequential(
    fallback: Callable[[Any, int, torch.Tensor], bool],
    spec: Any,
    num_reqs: int,
    head_hidden: torch.Tensor,
) -> bool:
    tp = get_tp_group()
    why = _can_use_hip(spec, num_reqs, tp.world_size)
    capturing = torch.cuda.is_current_stream_capturing()
    key = id(spec)
    st = _STATES.get(key)
    if why is None and st is None and capturing:
        why = "set-up during CUDA-graph capture"
    if why is not None:
        return fallback(spec, num_reqs, head_hidden)

    model = spec.model
    n_spec = spec.num_speculative_steps
    head = model.model.markov_head
    w1, w2 = head.markov_w1.weight, head.markov_w2.weight
    if st is None:
        st = _STATES[key] = _HipMarkovState(
            spec, tp.cpu_group, w1.device, w2.shape[0], tp.world_size
        )
        register_health_check(id(st), st.poll_health)
        logger.info(
            "Muse Spark decode tail: HIP Markov attached: rank %d/%d, VS=%d "
            "(198 CTAs x 512t), cache=%s",
            st.rank,
            st.W,
            st.VS,
            "IPC-mapped" if st.pcache is not None else "none",
        )

    sample_hidden = head_hidden[spec.sample_indices[:n_spec]]
    # compute_draft_logits, this rank's vocabulary shard, not gathered
    base_local = model.logits_processor(
        model.lm_head, sample_hidden.to(model.lm_head.weight.dtype), skip_gather=True
    )
    assert (
        base_local.dtype == torch.bfloat16
        and base_local.stride(-1) == 1
        and base_local.shape[-1] == st.VS
    )

    has_cache = spec.draft_logits is not None
    cache: Any = spec.draft_logits.values if has_cache else None
    push_cache = 1 if has_cache else 0
    tokens = spec.draft_tokens
    idx_map = spec.sample_idx_mapping[:n_spec]
    sample_pos = spec.sample_pos[:n_spec]
    soft_cap = model.output_soft_cap_temp

    if ("engaged", push_cache) not in _LOGGED:
        _LOGGED.add(("engaged", push_cache))
        logger.info(
            "Muse Spark decode tail: HIP Markov engaged: rank %d, n_spec=%d, "
            "has_cache=%s, push_cache=%s, capturing=%s",
            st.rank,
            n_spec,
            has_cache,
            bool(push_cache),
            capturing,
        )

    rc = _get_lib().fused_markov_hip_launch(
        st.mbox_arr,
        st.cache_arr,
        st.local_state.data_ptr(),
        st.rank,
        st.W,
        spec.input_buffers.input_ids.data_ptr(),
        spec._anchor_idx.data_ptr(),
        tokens.data_ptr(),
        1 if tokens.dtype == torch.int64 else 0,
        w1.data_ptr(),
        w2.data_ptr(),
        base_local.data_ptr(),
        base_local.stride(0),
        cache.stride(0) if has_cache else 0,
        cache.stride(1) if has_cache else 0,
        idx_map.data_ptr(),
        1 if idx_map.dtype == torch.int64 else 0,
        sample_pos.data_ptr(),
        1 if sample_pos.dtype == torch.int64 else 0,
        spec.temperature.data_ptr(),
        spec.seeds.data_ptr(),
        st.VS,
        n_spec,
        float(np.float32(model.output_multiplier)),
        float(np.float32(soft_cap or 1.0)),
        float(np.float32(1.0) / np.float32(soft_cap or 1.0)),
        1 if has_cache else 0,
        push_cache,
        1 if soft_cap is not None else 0,
        torch.cuda.current_stream(w1.device).cuda_stream,
    )
    if rc != 0:
        raise RuntimeError(f"fused_markov_hip_launch failed with hipError {rc}")
    return True
