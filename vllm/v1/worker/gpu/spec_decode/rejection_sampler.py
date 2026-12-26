# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import numpy as np
import torch

from vllm.config import SpeculativeConfig
from vllm.config.model import PROCESSED_LOGPROBS_MODES
from vllm.triton_utils import tl, triton
from vllm.v1.outputs import LogprobsTensors
from vllm.v1.watermarking.gpu_sampler import GPUWatermarkSampler
from vllm.v1.worker.gpu.input_batch import (
    InputBatch,
    get_num_sampled_and_rejected,
)
from vllm.v1.worker.gpu.metrics.logits import get_num_nans
from vllm.v1.worker.gpu.sample.logprob import compute_topk_scores
from vllm.v1.worker.gpu.sample.output import SamplerOutput, SamplingMaskTensors
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    rejection_sample,
)

# Cap on the FP32 target-logits buffer materialized by apply_sampling_params.
# TODO(mgoin): Chunking is a workaround. The rejection kernels already upcast
# per vocab block on load and apply ops like temperature and gumbel, so folding
# sampling-param application into those kernels would remove this buffer and
# its traffic entirely.
MAX_CHUNK_BYTES = 2**30  # 1GB
_FP32_BYTES = 4


def unconditional_to_conditional_rates(rates: list[float]) -> list[float]:
    """Convert per-position unconditional rates to per-position conditional
    rates for the early-terminating rejection loop (c_i = p_i / p_{i-1})."""
    return [p / q if q > 0.0 else 0.0 for p, q in zip(rates, [1.0, *rates[:-1]])]


def get_max_chunk_logits(vocab_size: int) -> int:
    """Largest number of logits rows one verification chunk may hold."""
    if vocab_size == 0:
        # Pooling-only models (e.g. Terratorch) have no vocabulary;
        # adaptive verification is never enabled for them so this value
        # is never used, but we must not divide by zero.
        return 1
    return max(1, MAX_CHUNK_BYTES // (vocab_size * _FP32_BYTES))


def _iter_request_chunks(
    cu_num_logits: np.ndarray, max_chunk_logits: int
) -> Iterator[tuple[int, int]]:
    """Yield maximally packed request ranges without splitting requests."""
    assert max_chunk_logits > 0
    num_reqs = cu_num_logits.size - 1
    start = 0
    while start < num_reqs:
        max_logit = int(cu_num_logits[start]) + max_chunk_logits
        end = int(np.searchsorted(cu_num_logits, max_logit, side="right") - 1)
        end = min(num_reqs, max(start + 1, end))
        yield start, end
        start = end


@triton.jit
def _flatten_sampled_kernel(
    # [num_logits]
    flat_sampled_ptr,
    # [num_reqs, num_speculative_steps + 1]
    sampled_ptr,
    sampled_stride,
    # [num_reqs]
    num_sampled_ptr,
    # [num_reqs + 1]
    cu_num_logits_ptr,
):
    req_idx = tl.program_id(0)
    start_idx = tl.load(cu_num_logits_ptr + req_idx)
    num_sampled = tl.load(num_sampled_ptr + req_idx)
    for i in range(num_sampled):
        token_id = tl.load(sampled_ptr + req_idx * sampled_stride + i)
        tl.store(flat_sampled_ptr + start_idx + i, token_id)


@triton.jit(do_not_specialize=["num_logits"])
def _gather_draft_sampled_kernel(
    # [num_logits]
    draft_sampled_ptr,
    # [num_logits]
    pos_ptr,
    # [num_tokens]
    input_ids_ptr,
    # [num_tokens]
    positions_ptr,
    # [num_logits]
    logits_indices_ptr,
    # [num_logits]
    expanded_idx_mapping_ptr,
    # [num_logits]
    expanded_local_pos_ptr,
    # [max_num_reqs]
    prefill_len_ptr,
    # [max_num_reqs]
    num_drafts_ptr,
    num_logits,
    HAS_NUM_DRAFTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    block = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < num_logits
    token_idx = tl.load(logits_indices_ptr + block, mask=mask)
    token_id = tl.load(input_ids_ptr + token_idx, mask=mask)
    pos = tl.load(positions_ptr + token_idx, mask=mask)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + block, mask=mask)
    local_pos = tl.load(expanded_local_pos_ptr + block, mask=mask)
    prefill_len = tl.load(prefill_len_ptr + req_state_idx, mask=mask)
    # Drafts are only proposed after sampling past the prefill, so any draft
    # slots in a step starting within the prefill are placeholders (e.g. the
    # padded first step after a P/D remote KV load).
    is_placeholder = (local_pos > 0) & (pos - local_pos < prefill_len)
    if HAS_NUM_DRAFTS:
        # So are the slots past the drafts a drafter that stopped early made:
        # draft i sits at local position i + 1.
        num_drafts = tl.load(num_drafts_ptr + req_state_idx, mask=mask)
        is_placeholder |= local_pos > num_drafts
    token_id = tl.where(is_placeholder, -1, token_id)
    tl.store(draft_sampled_ptr + block, token_id, mask=mask)
    tl.store(pos_ptr + block, pos, mask=mask)


def gather_draft_sampled(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    logits_indices: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    prefill_len: torch.Tensor,
    num_drafts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather the input token and position of each logits row.

    Draft rows of requests that have not yet sampled past their prefill are
    set to -1 so that the rejection kernels reject them, and with `num_drafts`
    (per request state), so are the draft rows past each request's count.
    """
    num_logits = logits_indices.shape[0]
    draft_sampled = input_ids.new_empty(num_logits)
    pos = positions.new_empty(num_logits)
    BLOCK_SIZE = 1024
    _gather_draft_sampled_kernel[(triton.cdiv(num_logits, BLOCK_SIZE),)](
        draft_sampled,
        pos,
        input_ids,
        positions,
        logits_indices,
        expanded_idx_mapping,
        expanded_local_pos,
        prefill_len,
        num_drafts if num_drafts is not None else prefill_len,
        num_logits,
        HAS_NUM_DRAFTS=num_drafts is not None,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return draft_sampled, pos


class RejectionSampler:
    def __init__(
        self,
        sampler: Sampler,
        spec_config: SpeculativeConfig,
        device: torch.device,
        *,
        watermark_key: int | None = None,
    ):
        self.sampler = sampler
        self.watermark_key = watermark_key
        if watermark_key is not None:
            assert isinstance(sampler, GPUWatermarkSampler)
        self.num_speculative_steps = spec_config.num_speculative_tokens
        self.enable_adaptive_verification = spec_config.enable_adaptive_verification
        rejection_sample_method = spec_config.rejection_sample_method
        self.use_block_verification: bool = False
        self.fly_window_size = 0
        self.fly_entropy_threshold = spec_config.fly_entropy_threshold
        self.fly_entropy_top_k = spec_config.fly_entropy_top_k
        self.synthetic_conditional_rates: torch.Tensor | None = None
        if rejection_sample_method == "synthetic":
            assert spec_config.synthetic_acceptance_rates is not None
            self.synthetic_conditional_rates = torch.tensor(
                unconditional_to_conditional_rates(
                    spec_config.synthetic_acceptance_rates
                ),
                dtype=torch.float32,
                device=device,
            )
            # Optional FLy cost overlay: entropy is computed but never defers.
            if spec_config.fly_window_size is not None:
                self.fly_window_size = spec_config.fly_window_size
        elif rejection_sample_method == "block":
            self.use_block_verification = True
        elif rejection_sample_method == "fly":
            assert spec_config.fly_window_size is not None
            self.fly_window_size = spec_config.fly_window_size
        # K31_ACCEPT_SWITCH (vllm/v1/engine/k31_accept_switch.py): the boot verifier,
        # restored by set_accept_mode("synthetic") without rates / ("real").
        self._boot_method = rejection_sample_method
        self._boot_rates = self.synthetic_conditional_rates
        self._boot_fly_window_size = self.fly_window_size
        self.accept_mode = (
            "synthetic" if rejection_sample_method == "synthetic" else "real"
        )
        self.real_method = (
            rejection_sample_method
            if rejection_sample_method in ("standard", "block")
            else None
        )

    def set_accept_mode(
        self,
        mode: str,
        rates: list[float] | None = None,
        real_method: str | None = None,
    ) -> dict:
        """K31_ACCEPT_SWITCH: flip verification between forced (synthetic)
        acceptance and real verification without a restart.

        Only the per-call inputs of rejection_sample change (the rates tensor
        and the block-verification flag), so the next eager verify launches the
        other kernel variant. Callers flip between steps on an idle engine and
        drop every captured graph that contains this sampler (K31_DRS).
        mode "synthetic": `rates` are unconditional per-position rates (None =
        the boot rates). mode "real": `real_method` is "standard" or "block"
        (None = the boot method, if the server booted with real verification).
        """
        if self._boot_method == "fly":
            raise ValueError("accept switch: refused on a FLy (lossy) verifier")
        if mode == "synthetic":
            if self.watermark_key is not None:
                raise ValueError("accept switch: synthetic refused with watermarking")
            if rates is None:
                if self._boot_rates is None:
                    raise ValueError(
                        "accept switch: synthetic needs an AL (booted without one)"
                    )
                cond = self._boot_rates
            else:
                if len(rates) != self.num_speculative_steps:
                    raise ValueError(
                        f"accept switch: {len(rates)} rates for "
                        f"{self.num_speculative_steps} draft tokens"
                    )
                cond = torch.tensor(
                    unconditional_to_conditional_rates(list(rates)),
                    dtype=torch.float32,
                    device=self.sampler.sampling_states.temperature.gpu.device,
                )
            self.synthetic_conditional_rates = cond
            self.use_block_verification = False
            # The FLy cost overlay only rides on the synthetic boot (it never
            # defers there); never enable it on a flip.
            self.fly_window_size = (
                self._boot_fly_window_size if self._boot_method == "synthetic" else 0
            )
        elif mode == "real":
            method = real_method or self.real_method
            if method not in ("standard", "block"):
                raise ValueError(
                    "accept switch: real needs a method (standard|block); "
                    f"boot method {self._boot_method!r}"
                )
            self.synthetic_conditional_rates = None
            self.use_block_verification = method == "block"
            # FLy is lossy: real verification never carries the overlay.
            self.fly_window_size = 0
            self.real_method = method
        else:
            raise ValueError(f"accept switch: unknown mode {mode!r}")
        self.accept_mode = mode
        rates_now = (
            None
            if self.synthetic_conditional_rates is None
            else [round(float(x), 6) for x in self.synthetic_conditional_rates.tolist()]
        )
        return {
            "mode": mode,
            "conditional_rates": rates_now,
            "block": self.use_block_verification,
            "fly_window_size": self.fly_window_size,
        }

    def _get_logprobs_tensors(
        self,
        sampled: torch.Tensor,
        num_sampled: torch.Tensor,
        logits: torch.Tensor,
        cu_num_logits: torch.Tensor,
        cu_num_logits_np: np.ndarray,
        expanded_idx_mapping: torch.Tensor,
        logprobs_dims: tuple[int, int] | None,
    ) -> LogprobsTensors | None:
        if logprobs_dims is None:
            return None
        num_logprobs, max_token_ids = logprobs_dims

        num_reqs = cu_num_logits.shape[0] - 1
        num_logits = logits.shape[0]
        flat_sampled = torch.zeros(
            num_logits, dtype=sampled.dtype, device=sampled.device
        )
        _flatten_sampled_kernel[(num_reqs,)](
            flat_sampled,
            sampled,
            sampled.stride(0),
            num_sampled,
            cu_num_logits,
            num_warps=1,
        )
        expanded_logits = num_logits != num_reqs
        cu_num_generated_tokens: list[int] | torch.Tensor | None = None
        if expanded_logits:
            if self.enable_adaptive_verification:
                # Adaptive verification keeps the true per-request boundaries
                # on device only; cu_num_logits_np holds the pre-compacted layout.
                cu_num_generated_tokens = cu_num_logits.clone()
            else:
                cu_num_generated_tokens = cu_num_logits_np.tolist()
        return compute_topk_scores(
            logits,
            num_logprobs,
            flat_sampled,
            cu_num_generated_tokens,
            logprob_token_ids_state=self.sampler.logprob_token_ids_state,
            expanded_idx_mapping=expanded_idx_mapping,
            max_per_req_token_ids=max_token_ids,
            logits_mode=self.sampler.logprobs_mode
            in ("raw_logits", "processed_logits"),
        )

    def _watermarking_kwargs(
        self,
        draft_sampled: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        expanded_local_pos: torch.Tensor,
    ) -> dict[str, Any]:
        if self.watermark_key is None:
            return {}
        assert isinstance(self.sampler, GPUWatermarkSampler)
        contexts = self.sampler._get_contexts(
            expanded_idx_mapping, expanded_local_pos, draft_sampled
        )
        watermarking_skip_mask = (contexts < 0).any(dim=-1)
        if self.sampler.deduplicate_contexts != "none":
            watermarking_skip_mask |= self.sampler._get_repeated_contexts(
                expanded_idx_mapping, contexts, expanded_local_pos
            )
        return {
            "contexts": contexts,
            "watermarking": self.sampler.watermarking.gpu,
            "watermarking_skip_mask": watermarking_skip_mask,
            "watermark_key": self.watermark_key,
        }

    def _verify(
        self,
        logits: torch.Tensor,
        draft_logits: DraftLogitsCache | None,
        draft_sampled: torch.Tensor,
        pos: torch.Tensor,
        cu_num_logits: torch.Tensor,
        idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
        expanded_idx_mapping: torch.Tensor,
        expanded_local_pos: torch.Tensor,
        seq_lens_upper_bound_np: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        processed_logits = self.sampler.apply_sampling_params(
            logits,
            expanded_idx_mapping,
            idx_mapping,
            idx_mapping_np,
            pos,
            draft_sampled,
            expanded_local_pos,
            seq_lens_upper_bound_np,
        )
        temperature = self.sampler.sampling_states.temperature.gpu
        restore_logits: Callable[[], None] | None = None
        watermarking_kwargs: dict[str, Any] = {}
        if draft_logits is not None:
            watermarking_kwargs = self._watermarking_kwargs(
                draft_sampled, expanded_idx_mapping, expanded_local_pos
            )
        elif self.watermark_key is not None:
            assert isinstance(self.sampler, GPUWatermarkSampler)
            temperature, restore_logits = self.sampler.set_watermarked_sample_as_argmax(
                processed_logits,
                expanded_idx_mapping,
                idx_mapping_np,
                pos,
                draft_sampled,
                expanded_local_pos,
            )
        try:
            sampled, num_sampled = rejection_sample(
                processed_logits,
                draft_logits,
                draft_sampled,
                cu_num_logits,
                pos,
                idx_mapping,
                expanded_idx_mapping,
                expanded_local_pos,
                temperature,
                self.sampler.sampling_states.seeds.gpu,
                self.num_speculative_steps,
                self.synthetic_conditional_rates,
                draft_temperature=self.sampler.sampling_states.draft_temperature.gpu,
                use_fp64=self.sampler.use_fp64_gumbel,
                use_block_verification=self.use_block_verification,
                fly_window_size=self.fly_window_size,
                fly_entropy_threshold=self.fly_entropy_threshold,
                fly_entropy_top_k=self.fly_entropy_top_k,
                skip_masked_vocab_blocks=bool(
                    np.any(self.sampler.may_mask_logits[idx_mapping_np])
                ),
                **watermarking_kwargs,
            )
        finally:
            if restore_logits is not None:
                restore_logits()
        if self.sampler.trace_replay_state is not None:
            self.sampler.trace_replay_state.apply_trace_to_verified(
                sampled, num_sampled, draft_sampled, cu_num_logits, idx_mapping
            )
        return processed_logits, sampled, num_sampled

    def _verify_in_chunks(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
        draft_logits: DraftLogitsCache | None,
        draft_sampled: torch.Tensor,
        pos: torch.Tensor,
        max_chunk_logits: int,
        logprobs_dims: tuple[int, int] | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        LogprobsTensors | None,
        SamplingMaskTensors | None,
    ]:
        cu_num_logits_np = input_batch.cu_num_logits_np
        use_processed_logits = self.sampler.logprobs_mode in PROCESSED_LOGPROBS_MODES
        num_reqs = input_batch.num_reqs

        if logits.shape[0] <= max_chunk_logits:
            # One chunk covers the batch. Adaptive verification compacts the logits
            # without updating cu_num_logits_np (it keeps the pre-compacted layout),
            # so the stale sums must not pick chunk boundaries; its budget cap
            # guarantees the compacted batch always lands here.
            request_chunks: Iterable[tuple[int, int]] = ((0, num_reqs),)
        else:
            assert not self.enable_adaptive_verification
            request_chunks = _iter_request_chunks(cu_num_logits_np, max_chunk_logits)

        sampled_chunks: list[torch.Tensor] = []
        num_sampled_chunks: list[torch.Tensor] = []
        logprobs_chunks: list[LogprobsTensors] = []
        sampling_mask_chunks: list[SamplingMaskTensors] = []
        max_num_kept = None
        if self.sampler.return_sampling_mask:
            max_num_kept = int(
                np.max(
                    self.sampler.sampling_states.top_k.np[input_batch.idx_mapping_np]
                )
            )

        for start, end in request_chunks:
            lo = int(cu_num_logits_np[start])
            hi = int(cu_num_logits_np[end])
            chunk_cu_num_logits_np = cu_num_logits_np[start : end + 1] - lo
            chunk_cu_num_logits = input_batch.cu_num_logits[start : end + 1] - lo
            # draft_logits uses persistent request-state indices, not batch rows.
            processed_logits, sampled, num_sampled = self._verify(
                logits[lo:hi],
                draft_logits,
                draft_sampled[lo:hi],
                pos[lo:hi],
                chunk_cu_num_logits,
                input_batch.idx_mapping[start:end],
                input_batch.idx_mapping_np[start:end],
                input_batch.expanded_idx_mapping[lo:hi],
                input_batch.expanded_local_pos[lo:hi],
                input_batch.seq_lens_cpu_upper_bound.numpy()[start:end],
            )
            chunk_logprobs = self._get_logprobs_tensors(
                sampled,
                num_sampled,
                processed_logits if use_processed_logits else logits[lo:hi],
                chunk_cu_num_logits,
                chunk_cu_num_logits_np,
                input_batch.expanded_idx_mapping[lo:hi],
                logprobs_dims,
            )
            if chunk_logprobs is not None:
                logprobs_chunks.append(chunk_logprobs)
            if max_num_kept is not None:
                sampling_mask_chunks.append(
                    SamplingMaskTensors.from_logits(
                        processed_logits,
                        chunk_cu_num_logits,
                        num_sampled,
                        max_num_kept,
                        self.num_speculative_steps + 1,
                    )
                )
            del processed_logits
            sampled_chunks.append(sampled)
            num_sampled_chunks.append(num_sampled)

        if len(sampled_chunks) == 1:
            logprobs_tensors = logprobs_chunks[0] if logprobs_chunks else None
            sampling_mask_tensors = (
                sampling_mask_chunks[0] if sampling_mask_chunks else None
            )
            return (
                sampled_chunks[0],
                num_sampled_chunks[0],
                logprobs_tensors,
                sampling_mask_tensors,
            )

        logprobs_tensors = None
        if logprobs_chunks:
            expanded_logits = logits.shape[0] != input_batch.num_reqs
            logprobs_tensors = LogprobsTensors.cat(
                logprobs_chunks,
                cu_num_generated_tokens=(
                    cu_num_logits_np.tolist() if expanded_logits else None
                ),
            )

        sampled = torch.cat(sampled_chunks)
        num_sampled = torch.cat(num_sampled_chunks)
        sampling_mask_tensors = (
            SamplingMaskTensors.cat(sampling_mask_chunks)
            if sampling_mask_chunks
            else None
        )
        return sampled, num_sampled, logprobs_tensors, sampling_mask_tensors

    def __call__(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
        draft_logits: DraftLogitsCache | None = None,
        num_drafts: torch.Tensor | None = None,
        *,
        count_bank: torch.Tensor | None = None,
    ) -> SamplerOutput:
        """`num_drafts`: per request state, the drafts its drafter made, if it
        can stop before filling every draft slot. Verification treats the slots
        past it as placeholders and samples the first from the target."""
        # NOTE(woosuk): We intentionally compute num_nans before sampling to make clear
        # that num_nans is computed before applying penalties and temperature.
        num_nans = get_num_nans(logits) if self.sampler.compute_nans else None

        draft_sampled, pos = gather_draft_sampled(
            input_batch.input_ids,
            input_batch.positions,
            input_batch.logits_indices,
            input_batch.expanded_idx_mapping,
            input_batch.expanded_local_pos,
            self.sampler.req_states.prefill_len.gpu,
            num_drafts,
        )

        from vllm.v1.worker.gpu import drs as _drs

        if _drs.DUMP is not None:  # K31_DRS_DUMP diagnostic (default off)
            _drs.DUMP.put("raw_logits", logits, True)
            _drs.DUMP.put("input_ids", input_batch.input_ids)
            _drs.DUMP.put("positions", input_batch.positions)
            _drs.DUMP.put("logits_indices", input_batch.logits_indices)
        logprobs_dims = self.sampler.get_logprobs_dims(input_batch.idx_mapping_np)
        chunk_logit_limit = get_max_chunk_logits(logits.shape[1])
        (
            sampled,
            num_sampled,
            logprobs_tensors,
            sampling_mask_tensors,
        ) = self._verify_in_chunks(
            logits,
            input_batch,
            draft_logits,
            draft_sampled,
            pos,
            chunk_logit_limit,
            logprobs_dims,
        )

        counts = (
            count_bank.new_empty((2, input_batch.num_reqs))
            if count_bank is not None
            else None
        )
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            num_sampled,
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self.sampler.req_states.prefill_len.gpu,
            count_bank,
            counts,
        )

        return SamplerOutput(
            draft_counts=counts,
            sampled_token_ids=sampled,
            logprobs_tensors=logprobs_tensors,
            num_nans=num_nans,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
            sampling_mask_tensors=sampling_mask_tensors,
        )
