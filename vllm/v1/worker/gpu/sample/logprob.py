# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from vllm.config import VllmConfig
from vllm.config.model import PROCESSED_LOGPROBS_MODES
from vllm.logger import init_logger
from vllm.model_executor.determinism.batch_invariant import (
    FLASHINFER_SAMPLING_DTYPES,
    flashinfer_sampling_enabled,
)
from vllm.model_executor.warmup.jit_warmup import (
    VllmJitKernel,
    WarmupChoices,
    WarmupIntRange,
)
from vllm.sampling_params import MAX_LOGPROB_TOKEN_IDS, SamplingParams
from vllm.triton_utils import tl, triton
from vllm.v1.outputs import LogprobsTensors
from vllm.v1.worker.gpu.buffer_utils import StagedWriteTensor, UvaBackedTensor

logger = init_logger(__name__)

# Upper bound on the topk kernel's per-iteration gather width.
_MAX_TOPK_BLOCK = 1024

# FlashInfer's batch-invariant token kernel is compiled per bucket of 32 id
# slots; a request for more ids per row than one bucket reads them from the
# log-softmax row instead, in chunks of rows bounding the fp32 row buffer.
_FLASHINFER_MAX_IDS = 32
_FLASHINFER_ROW_CHUNK_BYTES = 64 << 20
_FLASHINFER_DTYPE_STR = {
    torch.bfloat16: "bf16",
    torch.float16: "f16",
    torch.float32: "f32",
}


@triton.jit
def _topk_log_softmax_kernel(
    output_ptr,
    logits_ptr,
    logits_stride,
    topk_ids_ptr,
    topk_ids_stride,
    topk,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    TOPK_BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + req_idx * logits_stride

    max_val = float("-inf")
    for i in range(0, vocab_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        logits = tl.load(row_ptr + block, mask=block < vocab_size, other=float("-inf"))
        max_val = tl.max(tl.maximum(logits, max_val))
    max_val = max_val.to(tl.float32)  # type: ignore

    se = 0.0
    for i in range(0, vocab_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        logits = tl.load(row_ptr + block, mask=block < vocab_size, other=0.0)
        # NOTE(woosuk): Make sure that logits and all following operations use FP32.
        logits = logits.to(tl.float32)
        e = tl.exp(logits - max_val)
        e = tl.where(block < vocab_size, e, 0.0)
        se += tl.sum(e)
    lse = tl.log(se)

    for j in range(0, topk, TOPK_BLOCK_SIZE):
        k_offset = j + tl.arange(0, TOPK_BLOCK_SIZE)
        k_mask = k_offset < topk
        topk_ids = tl.load(
            topk_ids_ptr + req_idx * topk_ids_stride + k_offset, mask=k_mask, other=0
        )
        logits = tl.load(row_ptr + topk_ids, mask=k_mask)
        logits = logits.to(tl.float32)
        o = logits - max_val - lse
        tl.store(output_ptr + req_idx * topk + k_offset, o, mask=k_mask)


@triton.jit
def _ranks_kernel(
    output_ptr,
    logits_ptr,
    logits_stride,
    token_ids_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + req_idx * logits_stride

    token_id = tl.load(token_ids_ptr + req_idx)
    x = tl.load(row_ptr + token_id)

    n = 0
    for i in range(0, vocab_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        logits = tl.load(row_ptr + block, mask=block < vocab_size, other=float("-inf"))
        n += tl.sum((logits >= x).to(tl.int32))
    tl.store(output_ptr + req_idx, n)


def compute_token_logprobs(
    logits: torch.Tensor, token_ids: torch.Tensor
) -> torch.Tensor:
    # NOTE(woosuk): To save GPU memory, we do not materialize the full
    # [batch_size, vocab_size] logprobs tensor. The kernel computes
    # max + logsumexp per row and only emits logprobs at `token_ids`.
    batch_size, vocab_size = logits.shape
    token_ids = token_ids.to(torch.int64)
    num_logprobs = token_ids.shape[1]
    if flashinfer_sampling_enabled() and logits.dtype in FLASHINFER_SAMPLING_DTYPES:
        return _flashinfer_token_logprobs(logits, token_ids)
    logprobs = logits.new_empty((batch_size, num_logprobs), dtype=torch.float32)
    # Cap the kernel's per-iteration width so very large num_logprobs requests
    # stream the gather in bounded-size chunks, avoiding excessive mem use.
    topk_block_size = min(triton.next_power_of_2(num_logprobs), _MAX_TOPK_BLOCK)
    _topk_log_softmax_kernel[(batch_size,)](
        logprobs,
        logits,
        logits.stride(0),
        token_ids,
        token_ids.stride(0),
        num_logprobs,
        vocab_size,
        BLOCK_SIZE=1024,  # type: ignore
        TOPK_BLOCK_SIZE=topk_block_size,
    )
    return logprobs


def _flashinfer_token_logprobs(
    logits: torch.Tensor, token_ids: torch.Tensor
) -> torch.Tensor:
    """The token log-probabilities from FlashInfer's batch-invariant kernels:
    `log_probs` gathers up to one bucket of ids per row in one launch; wider
    requests read them from the `log_softmax` row, the same values bit for bit.
    """
    import flashinfer.sampling

    if token_ids.shape[1] <= _FLASHINFER_MAX_IDS:
        return flashinfer.sampling.log_probs(logits, token_ids, batch_invariant=True)
    logprobs = logits.new_empty(token_ids.shape, dtype=torch.float32)
    rows = max(1, _FLASHINFER_ROW_CHUNK_BYTES // (logits.shape[1] * 4))
    for start in range(0, logits.shape[0], rows):
        chunk = slice(start, start + rows)
        row_logprobs = flashinfer.sampling.log_softmax(
            logits[chunk], batch_invariant=True
        )
        torch.gather(row_logprobs, 1, token_ids[chunk], out=logprobs[chunk])
    return logprobs


def _flashinfer_row_config(
    vocab_size: int, num_rows: int, dtype: torch.dtype, sm_count: int, mode: Any
) -> Any:
    """The configuration FlashInfer's dispatcher picks for `num_rows` rows."""
    from flashinfer.batch_invariant.sampling.schedule import default_config

    return default_config(
        vocab_size, num_rows, dtype.itemsize, sm_count, row_output=mode.row_output
    )


def _flashinfer_id_slots(num_ids: int) -> int:
    from flashinfer.batch_invariant.sampling.kernel import k_slots_for

    return k_slots_for(num_ids)


class _FlashInferSamplingWarmup(VllmJitKernel["_FlashInferSamplingWarmup.CompileKey"]):
    """Compile-only warm-up of the FlashInfer batch-invariant row kernels the
    sampler runs under VLLM_BATCH_INVARIANT: the token log-probabilities for one
    and for a bucket of ids per row, the fp32 softmax of the FlashInfer-sample
    path and the log-softmax rows of the logits dtype and of fp32. FlashInfer
    compiles one kernel per
    (dtype, vocabulary bucket, output set, id slots, configuration) and its
    dispatcher picks the configuration from the row count, so `dispatch` asks
    that dispatcher and `compile` builds the kernel through FlashInfer's cached
    entry, without a launch."""

    @dataclass(frozen=True)
    class CompileKey:
        dtype: torch.dtype
        vocab_size: int
        mode: Any
        config: Any
        id_slots: int

    def dispatch(
        self,
        num_rows: int,
        vocab_size: int,
        dtype: torch.dtype,
        mode: Any,
        num_ids: int,
        sm_count: int,
    ) -> CompileKey:
        return self.CompileKey(
            dtype=dtype,
            vocab_size=vocab_size,
            mode=mode,
            config=_flashinfer_row_config(vocab_size, num_rows, dtype, sm_count, mode),
            id_slots=_flashinfer_id_slots(num_ids),
        )

    def get_warmup_keys(
        self,
        vocab_size: int,
        logits_dtype: torch.dtype,
        max_num_rows: int,
        device: torch.device,
    ) -> list[CompileKey]:
        from flashinfer.batch_invariant.sampling import spec
        from flashinfer.batch_invariant.sampling.schedule import device_sm_count

        sm_count = device_sm_count(device)
        # The dispatcher changes configuration with the row count below the
        # SM count only.
        num_rows = WarmupIntRange(1, min(max_num_rows, sm_count) + 2)
        trace = self._trace_dispatch(self.dispatch)
        keys = trace(
            num_rows=num_rows,
            vocab_size=vocab_size,
            dtype=logits_dtype,
            mode=spec.LOGP,
            num_ids=WarmupChoices(1, _FLASHINFER_MAX_IDS),
            sm_count=sm_count,
        )
        keys += trace(
            num_rows=num_rows,
            vocab_size=vocab_size,
            dtype=torch.float32,
            mode=spec.SOFTMAX,
            num_ids=1,
            sm_count=sm_count,
        )
        # The row path of wide id requests forms the log-softmax row of the
        # logits dtype; the fp32 override forms the fp32 row.
        keys += trace(
            num_rows=num_rows,
            vocab_size=vocab_size,
            dtype=WarmupChoices(logits_dtype, torch.float32),
            mode=spec.LOG_SOFTMAX,
            num_ids=1,
            sm_count=sm_count,
        )
        return list(dict.fromkeys(keys))

    def compile(self, compile_key: CompileKey) -> None:
        from flashinfer.batch_invariant.sampling.kernel import get_compiled_kernel

        if compile_key in self._compiled_cache:
            return
        try:
            # The argument pattern of FlashInfer's own call site, so the runtime
            # finds the cached entry.
            kernel = get_compiled_kernel(
                _FLASHINFER_DTYPE_STR[compile_key.dtype],
                compile_key.vocab_size,
                compile_key.config,
                compile_key.mode,
                False,
                False,
                compile_key.id_slots,
            )
        except Exception as exc:
            logger.warning_once(
                "Skipping the compile-only warm-up of FlashInfer's batch-invariant "
                "sampling kernels (%s: %s); they compile on first use instead.",
                type(exc).__name__,
                str(exc),
            )
            return
        self._compiled_cache[compile_key] = kernel


_FLASHINFER_SAMPLING_WARMUP = _FlashInferSamplingWarmup()


def register_flashinfer_sampling_warmups(
    vllm_config: VllmConfig, vocab_size: int, device: torch.device
) -> None:
    """Under the mode, register the FlashInfer batch-invariant row kernels the
    sampler runs with the JIT warm-up registry, which compiles them before CUDA
    graph capture."""
    if not flashinfer_sampling_enabled():
        return
    model_config = vllm_config.model_config
    logits_dtype = (
        torch.float32
        if model_config.logprobs_mode in PROCESSED_LOGPROBS_MODES
        else model_config.head_dtype
    )
    _FLASHINFER_SAMPLING_WARMUP.register_warmup(
        vocab_size,
        logits_dtype,
        vllm_config.scheduler_config.max_num_batched_tokens,
        device,
    )


def compute_topk_scores(
    logits: torch.Tensor,
    num_logprobs: int,
    sampled_token_ids: torch.Tensor,
    cu_num_logits: list[int] | torch.Tensor | None = None,
    logprob_token_ids_state: "LogprobTokenIdsState | None" = None,
    expanded_idx_mapping: torch.Tensor | None = None,
    max_per_req_token_ids: int = 0,
    logits_mode: bool = False,
) -> LogprobsTensors:
    assert num_logprobs >= 0
    batch_size, vocab_size = logits.shape

    if max_per_req_token_ids == 0:
        # Fast path: no request asked for custom logprob_token_ids.
        logprob_token_ids = sampled_token_ids.unsqueeze(-1)
        if num_logprobs > 0:
            topk_indices = torch.topk(logits, num_logprobs, dim=-1).indices
            logprob_token_ids = torch.cat((logprob_token_ids, topk_indices), dim=1)
        if logits_mode:
            scores = logits.gather(-1, logprob_token_ids).to(torch.float32)
        else:
            scores = compute_token_logprobs(logits, logprob_token_ids)
    else:
        # Some requests specified logprob_token_ids. Build the [batch_size,
        # 1 + max_cols] token_ids matrix and validity mask on the GPU via a
        # single triton kernel, overriding the topk columns with per-request
        # tokens where applicable.
        assert logprob_token_ids_state is not None
        assert expanded_idx_mapping is not None

        if num_logprobs > 0:
            topk_token_ids = torch.topk(logits, num_logprobs, dim=-1).indices
            topk_token_ids = topk_token_ids.to(torch.int32)
        else:
            # This tensor just used as an int32 pointer, data not accessed.
            topk_token_ids = logprob_token_ids_state.token_ids.gpu

        num_cols = max(num_logprobs, max_per_req_token_ids)
        logprob_token_ids = sampled_token_ids.new_zeros((batch_size, 1 + num_cols))
        valid_mask = torch.zeros_like(logprob_token_ids, dtype=torch.bool)
        _fill_logprob_token_ids_kernel[(batch_size,)](
            logprob_token_ids,
            logprob_token_ids.stride(0),
            valid_mask,
            valid_mask.stride(0),
            sampled_token_ids,
            topk_token_ids,
            topk_token_ids.stride(0),
            expanded_idx_mapping,
            logprob_token_ids_state.num_token_ids.gpu,
            logprob_token_ids_state.token_ids.gpu,
            logprob_token_ids_state.token_ids.gpu.stride(0),
            NUM_TOPK=num_logprobs,
            PADDED_COLS=triton.next_power_of_2(num_cols),
        )
        if logits_mode:
            scores = logits.gather(-1, logprob_token_ids).to(torch.float32)
        else:
            scores = compute_token_logprobs(logits, logprob_token_ids)
        scores = scores.masked_fill(~valid_mask, float("-inf"))

    token_ranks = torch.empty(batch_size, dtype=torch.int64, device=logits.device)
    _ranks_kernel[(batch_size,)](
        token_ranks,
        logits,
        logits.stride(0),
        sampled_token_ids,
        vocab_size,
        BLOCK_SIZE=8192,  # type: ignore
    )
    is_tensor = isinstance(cu_num_logits, torch.Tensor)
    return LogprobsTensors(
        logprob_token_ids=logprob_token_ids,
        logprobs=scores,
        selected_token_ranks=token_ranks,
        cu_num_generated_tokens=None if is_tensor else cu_num_logits,
        cu_num_generated_tokens_tensor=cu_num_logits if is_tensor else None,
    )


@triton.jit
def _fill_logprob_token_ids_kernel(
    # [batch_size, 1 + num_cols]
    out_token_ids_ptr,
    out_token_ids_stride,
    # [batch_size, 1 + num_cols]
    out_valid_mask_ptr,
    out_valid_mask_stride,
    sampled_token_ids_ptr,  # [batch_size]
    topk_indices_ptr,  # [batch_size, NUM_TOPK] (unused when NUM_TOPK == 0)
    topk_indices_stride,
    expanded_idx_mapping_ptr,  # [batch_size] -> req_state_idx
    num_per_req_token_ids_ptr,  # [max_num_reqs]
    per_req_token_ids_ptr,  # [max_num_reqs, MAX_LOGPROB_TOKEN_IDS]
    per_req_token_ids_stride,
    NUM_TOPK: tl.constexpr,
    PADDED_COLS: tl.constexpr,
):
    batch_idx = tl.program_id(0)

    # Column 0: always the sampled token, always valid.
    sampled = tl.load(sampled_token_ids_ptr + batch_idx)
    tl.store(out_token_ids_ptr + batch_idx * out_token_ids_stride, sampled)
    tl.store(out_valid_mask_ptr + batch_idx * out_valid_mask_stride, 1)

    req_state_idx = tl.load(expanded_idx_mapping_ptr + batch_idx)
    num_custom = tl.load(num_per_req_token_ids_ptr + req_state_idx)

    col = tl.arange(0, PADDED_COLS)
    tid_base = out_token_ids_ptr + batch_idx * out_token_ids_stride + 1
    mask_base = out_valid_mask_ptr + batch_idx * out_valid_mask_stride + 1

    if num_custom > 0:
        # Override topk with per-request custom tokens.
        src = per_req_token_ids_ptr + req_state_idx * per_req_token_ids_stride
        valid = col < num_custom
    else:
        # Fill with topk indices (no-op when NUM_TOPK == 0).
        src = topk_indices_ptr + batch_idx * topk_indices_stride
        valid = col < NUM_TOPK

    tokens = tl.load(src + col, mask=valid, other=0).to(tl.int64)
    tl.store(tid_base + col, tokens, mask=valid)
    tl.store(mask_base + col, tl.full([PADDED_COLS], 1, tl.int1), mask=valid)


class LogprobTokenIdsState:
    """Per-request override of which token ids' logprobs to return.

    See `SamplingParams.logprob_token_ids`.
    """

    def __init__(self, max_num_reqs: int, device: torch.device):
        self.max_num_reqs = max_num_reqs
        self.num_token_ids = UvaBackedTensor(max_num_reqs, dtype=torch.int32)
        self.token_ids = StagedWriteTensor(
            (max_num_reqs, MAX_LOGPROB_TOKEN_IDS),
            dtype=torch.int32,
            device=device,
        )

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> None:
        token_ids = sampling_params.logprob_token_ids
        if not token_ids:
            self.num_token_ids.np[req_idx] = 0
            return
        n = len(token_ids)
        if n > MAX_LOGPROB_TOKEN_IDS:
            raise ValueError(
                f"Too many logprob_token_ids: {n}. The max is {MAX_LOGPROB_TOKEN_IDS}."
            )
        self.num_token_ids.np[req_idx] = n
        self.token_ids.stage_write(req_idx, 0, token_ids)

    def apply_staged_writes(self) -> None:
        self.num_token_ids.copy_to_uva()
        self.token_ids.apply_write()

    def max_num_token_ids(self, idx_mapping_np: np.ndarray) -> int:
        return int(self.num_token_ids.np[idx_mapping_np].max(initial=0))


def concat_logprob_stashes(
    parts: list[LogprobsTensors], cu_num_generated_tokens: list[int]
) -> LogprobsTensors:
    """Join the logprobs stashed for the requests committing this step.

    Each stash is as wide as the widest logprobs request in the batch at the
    step that request converged, so stashes from different steps can differ
    in width. Pad the narrow ones the way compute_topk_scores pads a mixed
    batch: token id 0 at -inf, which the output processor never reports.
    """
    width = max(p.logprob_token_ids.shape[1] for p in parts)

    def pad(t: torch.Tensor, value: float) -> torch.Tensor:
        return F.pad(t, (0, width - t.shape[1]), value=value)

    return LogprobsTensors(
        logprob_token_ids=torch.cat([pad(p.logprob_token_ids, 0) for p in parts]),
        logprobs=torch.cat([pad(p.logprobs, float("-inf")) for p in parts]),
        selected_token_ranks=torch.cat([p.selected_token_ranks for p in parts]),
        cu_num_generated_tokens=cu_num_generated_tokens,
    )


def masked_stash_write(
    stash: LogprobsTensors,
    slots: torch.Tensor,
    keep: torch.Tensor,
    new: LogprobsTensors,
) -> None:
    """Write `new` ([n * W] rows) into the per-slot stash where `keep`.

    The PyTorch counterpart of DiffusionGemma's `stash_converged_logprobs`.
    """
    n = slots.shape[0]
    pad = stash.logprobs.shape[-1] - new.logprobs.shape[1]
    ids = F.pad(new.logprob_token_ids.to(torch.int64), (0, pad))
    lps = F.pad(new.logprobs, (0, pad), value=float("-inf"))
    ranks = new.selected_token_ranks.to(torch.int64).view(n, -1)
    W = ranks.shape[1]
    for buf, rows in (
        (stash.logprob_token_ids, ids.view(n, W, -1)),
        (stash.logprobs, lps.view(n, W, -1)),
        (stash.selected_token_ranks, ranks),
    ):
        mask = keep.view(n, *[1] * (rows.dim() - 1))
        buf[slots, :W] = torch.where(mask, rows, buf[slots, :W])
