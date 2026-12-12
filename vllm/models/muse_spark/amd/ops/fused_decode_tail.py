# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused decode tail of Muse Spark under --monokernel (TP8, MI355X): HIP
kernels for the verify step (top-k <= 64 exact block verification, vocabulary
sharded over the TP group with P2P reads) and the step glue (kernel block
tables, target decode inputs) in one launch each.

Engaged only through `MuseSparkFusedTailModelState`, the model runner state of
the Muse Spark fused layers (`enable` at attach). Every peer wait is bounded and
stops on the fused layers' failure word.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.v1.worker.gpu.sample.output import SamplerOutput

logger = init_logger("vllm.models.muse_spark.amd.ops.fused_decode_tail")

# device index -> (the fused layers' peer failure words, rank)
FL_FAIL: dict[int, tuple[list[int], int]] = {}


def load_hip(name: str) -> ctypes.CDLL:
    """Build hip/<name>.hip for gfx950 with hipcc into torch's extension cache
    and load it. The TP ranks share one build: torch's loader makes the other
    ranks wait for the rank that builds it."""
    from torch.utils.cpp_extension import load

    src = Path(__file__).parent / "hip"
    # The cache tracks the .hip file only, so the shared header's hash is in
    # the name.
    tag = hashlib.sha256((src / "fl_fail.h").read_bytes()).hexdigest()[:8]
    arch = os.environ.get("PYTORCH_ROCM_ARCH")
    os.environ["PYTORCH_ROCM_ARCH"] = "gfx950"
    try:
        so = load(
            name=f"muse_spark_{name}_{tag}",
            sources=[str(src / f"{name}.hip")],
            extra_cuda_cflags=["-O3"],
            is_python_module=False,
        )
    finally:
        if arch is None:
            del os.environ["PYTORCH_ROCM_ARCH"]
        else:
            os.environ["PYTORCH_ROCM_ARCH"] = arch
    return ctypes.CDLL(so)


def enable(dev: int, fail_ptrs: list[int], rank: int) -> None:
    """Called by the Muse Spark fused layers at attach; builds the libraries
    before the first step (a rank that compiles mid-step trips the peers'
    bounded waits)."""
    FL_FAIL[dev] = (list(fail_ptrs), rank)
    for name in ("fused_markov_hip", "fused_bnd_p2p"):
        load_hip(name)
    _get_lib()


_LIB: ctypes.CDLL | None = None
_WS_BY_DEV: dict[int, _FusedVerifyWS] = {}
_PEER_STATE: dict[int, Any] = {}
_TPREP_WS_BY_DEV: dict[int, Any] = {}
_LOGGED_VERIFY = False
_LOGGED_VERIFY_SHARDED = False
_LOGGED_MAP = False
_LOGGED_TPREP = False
_S_DEFAULT = 128


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        lib = load_hip("fused_verify")
        lib.fused_verify_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.fused_verify_launch.restype = ctypes.c_int

        lib.fused_map_block_tables_launch.argtypes = [
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.fused_map_block_tables_launch.restype = ctypes.c_int

        lib.fused_verify_sharded_peer_nbytes.argtypes = []
        lib.fused_verify_sharded_peer_nbytes.restype = ctypes.c_int64

        lib.fused_verify_sharded_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.fused_verify_sharded_launch.restype = ctypes.c_int

        lib.fused_prepare_target_decode_launch.argtypes = (
            [ctypes.c_void_p] * 3
            + [ctypes.c_int32] * 13
            + [ctypes.c_int64] * 4
            + [ctypes.c_void_p] * 22
            + [ctypes.c_void_p]
        )
        lib.fused_prepare_target_decode_launch.restype = ctypes.c_int
        _LIB = lib
    return _LIB


class _FusedVerifyWS:
    def __init__(self, device: torch.device, max_logits: int = 64, S: int = _S_DEFAULT):
        self.S = S
        self.max_logits = max_logits
        self.cand_pk = torch.empty(
            (max_logits, S, 64), dtype=torch.int64, device=device
        )
        self.row_top_pk = torch.empty(
            (max_logits, 64), dtype=torch.int64, device=device
        )
        self.row_tlse = torch.empty((max_logits,), dtype=torch.float32, device=device)
        self.row_dlse = torch.empty((max_logits,), dtype=torch.float32, device=device)
        self.row_acc = torch.empty((max_logits,), dtype=torch.int32, device=device)
        self.dmax = torch.empty((max_logits, S), dtype=torch.float32, device=device)
        self.dsum = torch.empty((max_logits, S), dtype=torch.float32, device=device)
        self.draft_sampled = torch.empty(
            (max_logits,), dtype=torch.int32, device=device
        )
        self.pos_buf = torch.empty((max_logits,), dtype=torch.int64, device=device)


def _get_ws(device: torch.device, num_logits: int) -> _FusedVerifyWS:
    idx = (
        device.index
        if device.index is not None
        else torch.accelerator.current_device_index()
    )
    ws = _WS_BY_DEV.get(idx)
    if ws is None or ws.max_logits < num_logits:
        ws = _FusedVerifyWS(device, max(64, num_logits), _S_DEFAULT)
        _WS_BY_DEV[idx] = ws
    return ws


def can_use_fused_verify(
    model: Any,
    rejection_sampler: Any,
    input_batch: Any,
    draft_logits_cache: Any,
) -> bool:
    if rejection_sampler is None:
        return False
    if (
        rejection_sampler.enable_adaptive_verification
        or rejection_sampler.fly_window_size != 0
        or rejection_sampler.watermark_key is not None
    ):
        return False
    sampler = rejection_sampler.sampler
    if (
        sampler.compute_nans
        or sampler.use_fp64_gumbel
        or sampler.return_sampling_mask
        or sampler.trace_replay_state is not None
    ):
        return False
    num_reqs = input_batch.num_reqs
    if num_reqs <= 0 or num_reqs > 8:
        return False
    num_logits = int(input_batch.cu_num_logits_np[num_reqs])
    if num_logits <= 0 or num_logits > 64:
        return False
    idx = input_batch.idx_mapping_np
    if sampler.get_logprobs_dims(idx) is not None:
        return False
    # Check logits processors & thinking budget are inactive for this batch
    if len(sampler.logits_processors) != 3:
        return False
    bias_st, pen_st, bw_st = sampler.logits_processors
    if (
        np.any(bias_st.use_logit_bias[idx])
        or np.any(pen_st.use_penalty[idx])
        or int(bw_st.num_bad_words.np[idx].max()) > 0
    ):
        return False
    tb = sampler.thinking_budget_state
    if tb.enabled and np.any(tb.use_thinking_budget[idx]):
        return False

    ss = sampler.sampling_states
    if not np.all(ss.top_p.np[idx] == 1.0):
        return False
    if not np.all(ss.min_p.np[idx] == 0.0):
        return False
    temps = ss.temperature.np[idx]
    tks = ss.top_k.np[idx]
    if not np.all((temps == 0.0) | ((tks >= 1) & (tks <= 64))):
        return False

    # Require MuseSparkForCausalLM raw-logits capability
    if not (hasattr(model, "lm_head") and hasattr(model, "logits_processor")):
        return False
    if getattr(model, "mul_tanh_soft_cap", None) is None and (
        getattr(model, "metap_output_multiplier", 1.0) != 1.0
        or getattr(model, "output_soft_cap_temp", None) is not None
    ):
        return False

    # Draft logits cache must be bf16 if present
    if draft_logits_cache is not None:
        dl = draft_logits_cache.values
        if dl is not None and (
            dl.dtype != torch.bfloat16 or dl.ndim != 3 or dl.stride(-1) != 1
        ):
            return False

    return True


def _fl_fail_ptrs() -> Any:
    """(peer failure words, rank) of the fused layers, or None."""
    return FL_FAIL.get(torch.accelerator.current_device_index())


def _can_use_sharded(model: Any) -> bool:
    if _fl_fail_ptrs() is None:  # no fail-stop words: stock path
        return False
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        return False
    tp_size = getattr(lm_head, "tp_size", 1)
    if tp_size <= 1 or tp_size > 8:
        return False
    if getattr(lm_head, "num_added_embeddings", 0) != 0:
        return False
    si = getattr(lm_head, "shard_indices", None)
    return si is not None and si.org_vocab_start_index % 8 == 0


def _get_peer_state(group: Any, device: torch.device) -> list[Any]:
    idx = (
        device.index
        if device.index is not None
        else torch.accelerator.current_device_index()
    )
    st = _PEER_STATE.get(idx)
    if st is None:
        from vllm.models.muse_spark.amd.mono.peer import PeerBuffer

        nbytes = int(_get_lib().fused_verify_sharded_peer_nbytes())
        peer_buf = PeerBuffer(nbytes, group)
        tp_size = len(peer_buf.pointers)
        ptr_arr = (ctypes.c_uint64 * tp_size)(*peer_buf.pointers)
        fp = _fl_fail_ptrs()
        _get_lib().fused_verify_set_fail(
            (ctypes.c_uint64 * len(fp[0]))(*fp[0]), fp[1], len(fp[0])
        )
        st = [peer_buf, ptr_arr, peer_buf.rank, tp_size, 0]
        _PEER_STATE[idx] = st
    return st


def try_fused_verify(
    runner: Any,
    sample_hidden_states: torch.Tensor,
    input_batch: Any,
    grammar_output: Any,
) -> Any:
    """The model runner's verify hook: the sampler output, or None (stock)."""
    rs, spec = runner.rejection_sampler, runner.speculator
    if (
        grammar_output is not None
        or runner.masked_token_ids is not None
        or input_batch.num_reqs <= 0
        or input_batch.num_draft_tokens <= 0
        or rs is None
        or spec is None
        or not can_use_fused_verify(runner.model, rs, input_batch, spec.draft_logits)
    ):
        return None
    one = runner.model_state.num_new_sampled_tokens_per_step == 1
    return run_fused_verify(
        runner.model,
        rs,
        sample_hidden_states,
        input_batch,
        spec.draft_logits,
        req_draft_tokens=runner.req_states.draft_tokens if one else None,
    )


def run_fused_verify(
    model: Any,
    rejection_sampler: Any,
    sample_hidden_states: torch.Tensor,
    input_batch: Any,
    draft_logits_cache: Any,
    req_draft_tokens: torch.Tensor | None = None,
) -> SamplerOutput:
    if (
        getattr(model, "model", None) is not None
        and getattr(model.model, "mono", None) is not None
    ):
        model.model.mono.poll_health()

    h = sample_hidden_states.to(model.lm_head.weight.dtype)
    vocab_shard = None
    if _can_use_sharded(model):
        from vllm.distributed import get_tp_group

        logits_raw = model.logits_processor(model.lm_head, h, skip_gather=True)
        si = model.lm_head.shard_indices
        pg_coord = getattr(model.lm_head, "parallel_group", None) or get_tp_group()
        vocab_shard = (
            pg_coord.device_group,
            int(si.org_vocab_start_index),
            int(si.org_vocab_end_index),
        )
    else:
        logits_raw = model.logits_processor(model.lm_head, h)
    ss = rejection_sampler.sampler.sampling_states
    return fused_rejection_sample(
        logits_raw,
        getattr(model, "mul_tanh_soft_cap", None),
        draft_logits_cache,
        input_batch.input_ids,
        input_batch.cu_num_logits,
        input_batch.positions,
        input_batch.idx_mapping,
        input_batch.expanded_idx_mapping,
        input_batch.expanded_local_pos,
        input_batch.logits_indices,
        input_batch.seq_lens,
        rejection_sampler.sampler.req_states.prefill_len.gpu,
        ss.temperature.gpu,
        ss.draft_temperature.gpu,
        ss.seeds.gpu,
        ss.top_k.gpu,
        rejection_sampler.num_speculative_steps,
        rejection_sampler.synthetic_conditional_rates,
        rejection_sampler.use_block_verification,
        vocab_shard,
        req_draft_tokens if input_batch.num_draft_tokens_per_req is not None else None,
    )


def fused_rejection_sample(
    logits_raw: torch.Tensor,
    soft_cap: Any,
    draft_logits_cache: Any,
    input_ids: torch.Tensor,
    cu_num_logits: torch.Tensor,
    positions: torch.Tensor,
    idx_mapping: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    logits_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    prefill_len: torch.Tensor,
    temperature: torch.Tensor,
    draft_temperature: torch.Tensor,
    seeds: torch.Tensor,
    top_k: torch.Tensor,
    num_spec: int,
    synth_rates: torch.Tensor | None,
    use_block_verification: bool,
    vocab_shard: tuple[Any, int, int] | None = None,
    req_draft_tokens: torch.Tensor | None = None,
) -> SamplerOutput:
    """The stock sampler's soft cap (`soft_cap`: `MulTanhSoftCap` or None),
    temperature, top-k, `rejection_sample` and `get_num_sampled_and_rejected`
    as one launch, on the raw lm_head rows `logits_raw`. With `vocab_shard`
    (TP device group, this rank's first and end vocabulary ids), the rows are
    this rank's vocabulary shard and the peers' are read over P2P."""
    global _LOGGED_VERIFY, _LOGGED_VERIFY_SHARDED
    assert (
        logits_raw is not None and logits_raw.ndim == 2 and logits_raw.stride(-1) == 1
    )
    assert logits_raw.dtype in (torch.bfloat16, torch.float32)

    do_softcap = soft_cap is not None
    mult = float(soft_cap.multiplier) if do_softcap else 1.0
    cap = float(soft_cap.soft_cap_temp) if do_softcap else 30.0

    device = logits_raw.device
    num_logits = logits_raw.shape[0]
    num_reqs = idx_mapping.shape[0]

    draft_logits: Any = None
    draft_row_map = None
    if draft_logits_cache is not None:
        draft_logits = draft_logits_cache.values
        draft_row_map = draft_logits_cache.row_mapping

    ws = _get_ws(device, num_logits)
    sampled = torch.empty((num_reqs, num_spec + 1), dtype=torch.int64, device=device)
    num_sampled = torch.empty((num_reqs,), dtype=torch.int32, device=device)
    num_rejected = torch.empty((num_reqs,), dtype=torch.int32, device=device)
    compute_counts = (
        req_draft_tokens is not None
        and req_draft_tokens.ndim == 2
        and req_draft_tokens.stride(1) == 1
        and req_draft_tokens.dtype in (torch.int32, torch.int64)
    )
    if compute_counts:
        assert req_draft_tokens is not None
        num_drafted = torch.empty((num_reqs,), dtype=torch.int64, device=device)
        num_verified = torch.empty((num_reqs,), dtype=torch.int64, device=device)
        rd_ptr = req_draft_tokens.data_ptr()
        rd_stride = req_draft_tokens.stride(0)
        rd_cols = req_draft_tokens.shape[1]
        rd_is64 = 1 if req_draft_tokens.dtype == torch.int64 else 0
        nd_ptr = num_drafted.data_ptr()
        nv_ptr = num_verified.data_ptr()
    else:
        num_drafted = None
        num_verified = None
        rd_ptr = 0
        rd_stride = 0
        rd_cols = 0
        rd_is64 = 0
        nd_ptr = 0
        nv_ptr = 0

    assert input_ids.dtype == torch.int32
    assert cu_num_logits.dtype == torch.int32
    assert expanded_local_pos.dtype == torch.int32
    assert seq_lens.dtype == torch.int32
    assert prefill_len.dtype == torch.int32
    assert idx_mapping.dtype == expanded_idx_mapping.dtype
    assert positions.dtype in (torch.int32, torch.int64)
    assert logits_indices.dtype in (torch.int32, torch.int64)
    assert idx_mapping.dtype in (torch.int32, torch.int64)

    has_draft = draft_logits is not None
    if draft_row_map is not None:
        assert draft_row_map.dtype == torch.int32

    stream = torch.cuda.current_stream(device).cuda_stream
    lib = _get_lib()

    if vocab_shard is not None:
        group, vocab_start, vocab_end = vocab_shard
        st = _get_peer_state(group, device)
        st[4] += 1
        step_tag = st[4]
        if draft_logits is not None:
            vocab_end = min(vocab_end, int(draft_logits.size(-1)))
        local_valid_v = max(0, min(int(logits_raw.shape[1]), vocab_end - vocab_start))
        rc = lib.fused_verify_sharded_launch(
            sampled.data_ptr(),
            sampled.stride(0),
            num_sampled.data_ptr(),
            num_rejected.data_ptr(),
            ws.row_top_pk.data_ptr(),
            ws.row_tlse.data_ptr(),
            ws.row_dlse.data_ptr(),
            ws.row_acc.data_ptr(),
            ws.draft_sampled.data_ptr(),
            ws.pos_buf.data_ptr(),
            st[1],
            st[2],
            st[3],
            step_tag,
            logits_raw.data_ptr(),
            logits_raw.stride(0),
            vocab_start,
            local_valid_v,
            1 if logits_raw.dtype == torch.bfloat16 else 0,
            1 if do_softcap else 0,
            mult,
            cap,
            draft_logits.data_ptr() if has_draft else 0,
            draft_logits.stride(0) if has_draft else 0,
            draft_logits.stride(1) if has_draft else 0,
            draft_row_map.data_ptr() if draft_row_map is not None else 0,
            1 if has_draft else 0,
            input_ids.data_ptr(),
            positions.data_ptr(),
            logits_indices.data_ptr(),
            cu_num_logits.data_ptr(),
            idx_mapping.data_ptr(),
            expanded_idx_mapping.data_ptr(),
            expanded_local_pos.data_ptr(),
            seq_lens.data_ptr(),
            prefill_len.data_ptr(),
            temperature.data_ptr(),
            draft_temperature.data_ptr(),
            seeds.data_ptr(),
            top_k.data_ptr(),
            synth_rates.data_ptr() if synth_rates is not None else 0,
            1 if synth_rates is not None else 0,
            1 if use_block_verification else 0,
            num_logits,
            num_reqs,
            rd_ptr,
            rd_stride,
            rd_cols,
            rd_is64,
            nd_ptr,
            nv_ptr,
            1 if positions.dtype == torch.int64 else 0,
            1 if logits_indices.dtype == torch.int64 else 0,
            1 if idx_mapping.dtype == torch.int64 else 0,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"fused_verify_sharded_launch failed with hipError {rc}")
        if not _LOGGED_VERIFY_SHARDED:
            _LOGGED_VERIFY_SHARDED = True
            logger.info(
                "Muse Spark decode tail: sharded P2P verify engaged (tp=%d, "
                "rank=%d, V_shard=%d, num_logits=%d, dtype=%s, softcap=%s, "
                "synth=%s, block=%s)",
                st[3],
                st[2],
                local_valid_v,
                num_logits,
                logits_raw.dtype,
                do_softcap,
                synth_rates is not None,
                use_block_verification,
            )
    else:
        vocab_size = logits_raw.shape[1]
        if draft_logits is not None:
            vocab_size = min(vocab_size, draft_logits.size(-1))
        rc = lib.fused_verify_launch(
            sampled.data_ptr(),
            sampled.stride(0),
            num_sampled.data_ptr(),
            num_rejected.data_ptr(),
            ws.cand_pk.data_ptr(),
            ws.row_top_pk.data_ptr(),
            ws.row_tlse.data_ptr(),
            ws.row_dlse.data_ptr(),
            ws.row_acc.data_ptr(),
            ws.dmax.data_ptr(),
            ws.dsum.data_ptr(),
            ws.draft_sampled.data_ptr(),
            ws.pos_buf.data_ptr(),
            logits_raw.data_ptr(),
            logits_raw.stride(0),
            1 if logits_raw.dtype == torch.bfloat16 else 0,
            1 if do_softcap else 0,
            mult,
            cap,
            draft_logits.data_ptr() if has_draft else 0,
            draft_logits.stride(0) if has_draft else 0,
            draft_logits.stride(1) if has_draft else 0,
            draft_row_map.data_ptr() if draft_row_map is not None else 0,
            1 if has_draft else 0,
            input_ids.data_ptr(),
            positions.data_ptr(),
            logits_indices.data_ptr(),
            cu_num_logits.data_ptr(),
            idx_mapping.data_ptr(),
            expanded_idx_mapping.data_ptr(),
            expanded_local_pos.data_ptr(),
            seq_lens.data_ptr(),
            prefill_len.data_ptr(),
            temperature.data_ptr(),
            draft_temperature.data_ptr(),
            seeds.data_ptr(),
            top_k.data_ptr(),
            synth_rates.data_ptr() if synth_rates is not None else 0,
            1 if synth_rates is not None else 0,
            1 if use_block_verification else 0,
            vocab_size,
            num_logits,
            num_reqs,
            ws.S,
            rd_ptr,
            rd_stride,
            rd_cols,
            rd_is64,
            nd_ptr,
            nv_ptr,
            1 if positions.dtype == torch.int64 else 0,
            1 if logits_indices.dtype == torch.int64 else 0,
            1 if idx_mapping.dtype == torch.int64 else 0,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"fused_verify_launch failed with hipError {rc}")
        if not _LOGGED_VERIFY:
            _LOGGED_VERIFY = True
            logger.info(
                "Muse Spark decode tail: verify engaged (S=%d, num_logits=%d, "
                "V=%d, dtype=%s, softcap=%s, synth=%s, block=%s)",
                ws.S,
                num_logits,
                vocab_size,
                logits_raw.dtype,
                do_softcap,
                synth_rates is not None,
                use_block_verification,
            )

    return SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
        sampling_mask_tensors=None,
        num_drafted_and_verified=(
            (num_drafted, num_verified)
            if num_drafted is not None and num_verified is not None
            else None
        ),
    )


def _launch_map_groups(
    items: list[tuple[Any, torch.Tensor]], ubatch_idx: int = 0
) -> list[torch.Tensor]:
    global _LOGGED_MAP
    G = len(items)
    in_ptrs = (ctypes.c_uint64 * G)()
    out_ptrs = (ctypes.c_uint64 * G)()
    rows_a = (ctypes.c_int32 * G)()
    cols_a = (ctypes.c_int32 * G)()
    is0_a = (ctypes.c_int32 * G)()
    os0_a = (ctypes.c_int32 * G)()
    bpk_a = (ctypes.c_int32 * G)()
    alp_a = (ctypes.c_int32 * G)()
    outs: list[torch.Tensor] = []
    dev = items[0][1].device
    for i, (group, bt) in enumerate(items):
        bpk = group.kv_cache_spec.block_size // group.kernel_block_size
        rows, cols = bt.shape
        out = group.kernel_block_table[ubatch_idx, :rows, : cols * bpk]
        in_ptrs[i] = bt.data_ptr()
        out_ptrs[i] = out.data_ptr()
        rows_a[i] = rows
        cols_a[i] = cols
        is0_a[i] = bt.stride(0)
        os0_a[i] = out.stride(0)
        bpk_a[i] = bpk
        alp_a[i] = group.kernel_block_stride or bpk
        outs.append(out)
    stream = torch.cuda.current_stream(dev).cuda_stream
    rc = _get_lib().fused_map_block_tables_launch(
        G, in_ptrs, out_ptrs, rows_a, cols_a, is0_a, os0_a, bpk_a, alp_a, stream
    )
    if rc != 0:
        raise RuntimeError(f"fused_map_block_tables_launch failed with hipError {rc}")
    if not _LOGGED_MAP:
        _LOGGED_MAP = True
        logger.info("Muse Spark decode tail: glue map_block_tables engaged (G=%d)", G)
    return outs


def fused_map_kernel_block_tables(
    attn_groups: list[list[Any]],
    input_block_tables: list[torch.Tensor],
    ubatch_idx: int = 0,
) -> bool:
    """Fused draft _map_kernel_block_tables replacement (all groups in 1 HIP launch)."""
    items: list[tuple[Any, torch.Tensor]] = []
    for groups in attn_groups:
        for group in groups:
            if group.kernel_block_size is None:
                continue
            bt = input_block_tables[group.kv_cache_group_id]
            if (
                bt.dtype != torch.int32
                or bt.stride(-1) != 1
                or group.kernel_block_table.stride(-1) != 1
            ):
                return False
            items.append((group, bt))
    if len(items) <= 1 or len(items) > 8:
        return False
    _launch_map_groups(items, ubatch_idx)
    return True


def fused_premap_kernel_block_tables(
    attn_groups: list[list[Any]],
    block_tables: Any,
    ubatch_idx: int = 0,
    num_kv_cache_groups: int | None = None,
) -> list[Any]:
    """Map the kernel block tables of all attention groups of a metadata build
    in 1 HIP launch, ahead of it: each group's `premapped_kernel_block_table`.
    Returns the groups (the caller clears the field after the build)."""
    n_kv = (
        min(len(attn_groups), len(block_tables))
        if num_kv_cache_groups is None
        else min(num_kv_cache_groups, len(attn_groups), len(block_tables))
    )
    items: list[tuple[Any, torch.Tensor]] = []
    for kv_gid in range(n_kv):
        groups = [
            g for g in attn_groups[kv_gid] if getattr(g, "metadata_builders", None)
        ]
        if not groups:
            continue
        bt = block_tables[kv_gid]
        if bt.dtype != torch.int32 or bt.stride(-1) != 1:
            return []
        for group in groups:
            if group.kernel_block_size is None:
                continue
            if (
                group.kernel_block_table is None
                or group.kernel_block_table.stride(-1) != 1
            ):
                return []
            items.append((group, bt))
    if len(items) <= 1 or len(items) > 8:
        return []
    outs = _launch_map_groups(items, ubatch_idx)
    for (group, _), out in zip(items, outs):
        group.premapped_kernel_block_table = out
    return [group for group, _ in items]


class _TargetPrepWS:
    def __init__(self, device: torch.device):
        self.idx_mapping = torch.empty((8,), dtype=torch.int64, device=device)
        self.cu_num_logits = torch.empty((9,), dtype=torch.int32, device=device)
        self.expanded_idx_mapping = torch.empty((64,), dtype=torch.int64, device=device)
        self.expanded_local_pos = torch.empty((64,), dtype=torch.int32, device=device)
        self.logits_indices = torch.empty((64,), dtype=torch.int64, device=device)


def _get_tprep_ws(device: torch.device) -> _TargetPrepWS:
    idx = (
        device.index
        if device.index is not None
        else torch.accelerator.current_device_index()
    )
    ws = _TPREP_WS_BY_DEV.get(idx)
    if ws is None:
        ws = _TargetPrepWS(device)
        _TPREP_WS_BY_DEV[idx] = ws
    return ws


def try_fused_prepare_target_decode(
    runner: Any,
    scheduler_output: Any,
    batch_req_state: Any,
    batch_desc: Any,
) -> Any | None:
    """Fuse prepare_inputs (3 H2D copies + fill + expand + pos/seq_lens + combine)
    and prepare_attn (gather_block_tables + compute_slot_mappings) in ONE launch:
    (input batch, (block tables, slot mappings)), or None (stock)."""
    global _LOGGED_TPREP
    from vllm.v1.attention.backends.utils import PAD_SLOT_ID

    if batch_req_state.has_prefill:
        return None
    if runner.pcp_manager is not None or runner.fast_prefill is not None:
        return None
    if runner.model_config.rswa_window is not None:
        return None
    if runner.model_state.num_new_sampled_tokens_per_step != 1:
        return None
    draft_tokens_sched = scheduler_output.scheduled_spec_decode_tokens
    if not draft_tokens_sched:
        return None
    if runner.adaptive_verification is not None:
        return None
    bt = runner.block_tables
    if bt.cp_size != 1:
        return None

    req_ids = batch_req_state.req_ids
    num_reqs = len(req_ids)
    if num_reqs <= 0 or num_reqs > 8:
        return None

    num_tokens = batch_req_state.num_tokens
    num_tokens_padded = max(num_tokens, batch_desc.num_tokens)
    num_reqs_padded = batch_desc.num_reqs or num_reqs
    if num_tokens_padded > 64 or num_reqs_padded > runner.max_num_reqs:
        return None

    num_draft_tokens_per_req = batch_req_state.num_draft_tokens_np
    if num_draft_tokens_per_req is None:
        num_draft_tokens_per_req = np.zeros(num_reqs, dtype=np.int32)
    total_num_draft_tokens = int(num_draft_tokens_per_req.sum())
    total_num_logits = num_reqs + total_num_draft_tokens
    if total_num_logits <= 0 or total_num_logits > 64:
        return None

    num_scheduled_tokens_np = batch_req_state.num_scheduled_tokens
    num_logits_arr = num_draft_tokens_per_req + 1
    if not (num_scheduled_tokens_np >= num_logits_arr).all():
        return None

    idx_mapping_np = batch_req_state.idx_mapping_np
    cu_num_logits_np = np.empty(num_reqs + 1, dtype=np.int32)
    cu_num_logits_np[0] = 0
    np.cumsum(num_logits_arr, out=cu_num_logits_np[1:])

    query_start_loc_np = np.empty(runner.max_num_reqs + 1, dtype=np.int32)
    query_start_loc_np[0] = 0
    np.cumsum(num_scheduled_tokens_np, out=query_start_loc_np[1 : num_reqs + 1])
    query_start_loc_np[num_reqs + 1 :] = num_tokens

    idx_host = (ctypes.c_int64 * num_reqs)(*[int(x) for x in idx_mapping_np])
    cu_host = (ctypes.c_int32 * (num_reqs + 1))(*[int(x) for x in cu_num_logits_np])
    qsl_host = (ctypes.c_int32 * (num_reqs + 1))(
        *[int(x) for x in query_start_loc_np[: num_reqs + 1]]
    )

    dev = runner.device
    ws = _get_tprep_ws(dev)
    ib = runner.input_buffers
    rs = runner.req_states

    num_groups = bt.num_kv_cache_groups
    num_bt_rows = max(num_reqs_padded, bt._num_dirty_rows) if num_groups > 0 else 0
    if num_groups > 0:
        bt._num_dirty_rows = num_reqs
    mask_sw = 1 if (num_groups > 0 and bt.has_sliding_window_groups) else 0

    stream = torch.cuda.current_stream(dev).cuda_stream
    rc = _get_lib().fused_prepare_target_decode_launch(
        idx_host,
        cu_host,
        qsl_host,
        num_reqs,
        num_reqs_padded,
        runner.max_num_reqs,
        num_tokens,
        num_tokens_padded,
        bt.slot_mappings.shape[1] if num_groups > 0 else 0,
        total_num_logits,
        1 if envs.VLLM_MOE_SKIP_PADDING else 0,
        num_groups,
        num_bt_rows,
        mask_sw,
        1 if rs.last_sampled_tokens.dtype == torch.int64 else 0,
        1 if rs.draft_tokens.dtype == torch.int64 else 0,
        rs.draft_tokens.stride(0),
        bt.num_blocks.gpu.stride(0) if num_groups > 0 else 0,
        bt.slot_mappings.stride(0) if num_groups > 0 else 0,
        int(PAD_SLOT_ID),
        ws.idx_mapping.data_ptr(),
        ws.cu_num_logits.data_ptr(),
        ib.query_start_loc.data_ptr(),
        ib.is_padding.data_ptr(),
        ws.expanded_idx_mapping.data_ptr(),
        ws.expanded_local_pos.data_ptr(),
        ib.positions.data_ptr(),
        ib.seq_lens.data_ptr(),
        ib.input_ids.data_ptr(),
        ws.logits_indices.data_ptr(),
        rs.num_computed_tokens.gpu.data_ptr(),
        rs.prefill_len.gpu.data_ptr(),
        rs.last_sampled_tokens.data_ptr(),
        rs.draft_tokens.data_ptr(),
        bt.block_table_ptrs.data_ptr() if num_groups > 0 else 0,
        bt.input_block_table_ptrs.data_ptr() if num_groups > 0 else 0,
        bt.block_table_strides.data_ptr() if num_groups > 0 else 0,
        bt.num_blocks.gpu.data_ptr() if num_groups > 0 else 0,
        bt.sliding_window_reach.data_ptr() if num_groups > 0 else 0,
        bt.block_sizes_tensor.data_ptr() if num_groups > 0 else 0,
        bt.slot_mapping_enabled.data_ptr() if num_groups > 0 else 0,
        bt.slot_mappings.data_ptr() if num_groups > 0 else 0,
        stream,
    )
    if rc != 0:
        raise RuntimeError(
            f"fused_prepare_target_decode_launch failed with hipError {rc}"
        )

    if not _LOGGED_TPREP:
        _LOGGED_TPREP = True
        logger.info(
            "Muse Spark decode tail: glue prepare_target_decode engaged "
            "(num_reqs=%d, num_tokens=%d, G=%d)",
            num_reqs,
            num_tokens,
            num_groups,
        )

    from vllm.v1.worker.gpu.input_batch import InputBatch

    num_computed_tokens_np = rs.num_computed_tokens_np[idx_mapping_np]
    seq_lens_cpu_upper_bound_np = np.zeros(num_reqs_padded, dtype=np.int32)
    np.add(
        num_computed_tokens_np,
        num_scheduled_tokens_np,
        out=seq_lens_cpu_upper_bound_np[:num_reqs],
    )
    seq_lens_cpu_upper_bound = torch.from_numpy(seq_lens_cpu_upper_bound_np)

    input_batch = InputBatch(
        req_ids=req_ids,
        num_reqs=num_reqs,
        num_reqs_after_padding=num_reqs_padded,
        idx_mapping=ws.idx_mapping[:num_reqs],
        idx_mapping_np=idx_mapping_np,
        expanded_idx_mapping=ws.expanded_idx_mapping[:total_num_logits],
        expanded_local_pos=ws.expanded_local_pos[:total_num_logits],
        num_scheduled_tokens=num_scheduled_tokens_np,
        num_tokens=num_tokens,
        num_tokens_after_padding=num_tokens_padded,
        num_draft_tokens=total_num_draft_tokens,
        num_draft_tokens_per_req=num_draft_tokens_per_req,
        num_admitted_draft_tokens=None,
        query_start_loc=ib.query_start_loc[: num_reqs_padded + 1],
        query_start_loc_np=query_start_loc_np[: num_reqs_padded + 1],
        seq_lens=ib.seq_lens[:num_reqs_padded],
        seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
        dcp_local_seq_lens=None,
        num_computed_tokens_np=num_computed_tokens_np,
        prefill_len_np=batch_req_state.prefill_len_np,
        num_computed_prefill_tokens_np=batch_req_state.num_computed_prefill_tokens_np,
        is_prefilling_np=batch_req_state.is_prefilling_np,
        has_prefill=False,
        prefill_runs_as_decode_np=batch_req_state.prefill_runs_as_decode_np,
        decode_graph_eligible=batch_req_state.decode_graph_eligible,
        max_seq_len_np=batch_req_state.max_seq_len_np,
        input_ids=ib.input_ids[:num_tokens_padded],
        positions=ib.positions[:num_tokens_padded],
        is_padding=ib.is_padding[:num_tokens_padded],
        logits_indices=ws.logits_indices[:total_num_logits],
        cu_num_logits=ws.cu_num_logits[: num_reqs + 1],
        cu_num_logits_np=cu_num_logits_np,
        has_structured_output_reqs=scheduler_output.has_structured_output_requests,
        prompt_lens=None,
        fast_prefill=None,
        max_query_len=None,
    )
    pre_bt = (
        tuple(t[:num_reqs_padded] for t in bt.input_block_tables)
        if num_groups > 0
        else ()
    )
    pre_sm = bt.slot_mappings[:, :num_tokens_padded]
    return input_batch, (pre_bt, pre_sm)
