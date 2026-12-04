# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm.config import VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.input_batch import InputBatch, get_num_sampled_and_rejected
from vllm.v1.worker.gpu.metrics.logits import get_num_nans
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.penalties import use_penalty
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
    _iter_request_chunks,
    get_max_chunk_logits,
)


def check_tree_verify_support(
    vllm_config: VllmConfig,
    *,
    model_sampler: bool,
    custom_logits_processors: bool,
    batch_sharded_sampling: bool,
) -> None:
    spec_config = vllm_config.speculative_config
    model_config = vllm_config.model_config
    assert spec_config is not None
    unsupported = {
        "a model-specific sampler": model_sampler,
        "watermarking": vllm_config.watermark_config is not None,
        "adaptive verification": spec_config.enable_adaptive_verification,
        f"rejection_sample_method={spec_config.rejection_sample_method!r}": (
            spec_config.rejection_sample_method != "standard"
        ),
        "trace replay": model_config.enable_trace_replay,
        "sampling masks": model_config.return_sampling_mask,
        "custom logits processors": custom_logits_processors,
        "batch-sharded sampling": batch_sharded_sampling,
    }
    if names := [name for name, used in unsupported.items() if used]:
        raise ValueError(
            f"Tree speculative decoding does not support {', '.join(names)}."
        )


def requires_chain_verify(sampling_params: SamplingParams | None) -> bool:
    """Whether a request's logits depend on the tokens before them in the
    batch, which a tree's rows don't share: penalties, bad words, thinking
    budgets and grammars read the verify rows as a chain."""
    sp = sampling_params
    return sp is None or (
        use_penalty(sp)
        or bool(sp.bad_words_token_ids)
        or sp.thinking_token_budget is not None
        or sp.structured_outputs is not None
    )


@triton.jit
def _tree_accept_kernel(
    # [max_num_reqs, ROWS]
    path_ptr,
    path_stride,
    # [max_num_reqs]
    path_len_ptr,
    # [num_reqs, ROWS]
    sampled_ptr,
    sampled_stride,
    # [num_logits]
    target_ptr,
    # [num_tokens]
    input_ids_ptr,
    # [num_tokens]
    positions_ptr,
    # [num_logits]
    logits_indices_ptr,
    # [num_reqs + 1]
    cu_num_logits_ptr,
    # [num_reqs, ROWS]
    parents_ptr,
    parents_stride,
    # [num_reqs]
    idx_mapping_ptr,
    # [max_num_reqs]
    prefill_len_ptr,
    ROWS: tl.constexpr,
    ROWS_P: tl.constexpr,
):
    b = tl.program_id(0)
    start = tl.load(cu_num_logits_ptr + b)
    n = tl.load(cu_num_logits_ptr + b + 1) - start
    r = tl.arange(0, ROWS_P)
    target = tl.load(target_ptr + start).to(tl.int64)
    sampled = tl.where(r == 0, target, 0)
    path = r
    cur = 0
    depth = 0
    # Draft rows of a step that starts within the prefill are placeholders.
    req = tl.load(idx_mapping_ptr + b)
    root_pos = tl.load(positions_ptr + tl.load(logits_indices_ptr + start))
    if root_pos >= tl.load(prefill_len_ptr + req):
        # Parents precede their children, so one scan meets every child of
        # the accepted row after it.
        for j in range(1, ROWS):
            if j < n:
                parent = tl.load(parents_ptr + b * parents_stride + j)
                token_idx = tl.load(logits_indices_ptr + start + j)
                draft = tl.load(input_ids_ptr + token_idx).to(tl.int64)
                if (parent == cur) & (draft == target):
                    cur = j
                    depth += 1
                    target = tl.load(target_ptr + start + j).to(tl.int64)
                    sampled = tl.where(r == depth, target, sampled)
                    path = tl.where(r == depth, j, path)
    tl.store(path_len_ptr + b, depth + 1)
    tl.store(path_ptr + b * path_stride + r, path, mask=r < ROWS)
    tl.store(sampled_ptr + b * sampled_stride + r, sampled, mask=r < ROWS)


class TreeRejectionSampler:
    """Verifies tree drafts (`InputBatch.spec_tree_parents`) by sample and
    match. The target samples every verify row as the sampler would, seeded by
    the row's (depth) position. From the root, the child whose draft is its
    parent's sample is accepted, down to a row with no such child. Every output
    token is then the target's own sample, so this is lossless for any drafts,
    and seeded requests reproduce non-speculative output.

    Outputs the accepted path as a chain, and leaves its rows in
    `InputBatch.spec_tree_path` for the speculator. Draft logits are not used,
    and logprobs are not computed."""

    enable_adaptive_verification = False

    def __init__(
        self,
        sampler: Sampler,
        max_num_reqs: int,
        num_rows: int,
        device: torch.device,
    ):
        self.sampler = sampler
        self.path = torch.zeros(
            max_num_reqs, num_rows, dtype=torch.int32, device=device
        )
        self.path_len = torch.ones(max_num_reqs, dtype=torch.int32, device=device)

    def _sample_target(
        self, logits: torch.Tensor, input_batch: InputBatch
    ) -> torch.Tensor:
        pos = input_batch.positions[input_batch.logits_indices]
        input_ids = input_batch.input_ids[input_batch.logits_indices]
        cu_num_logits_np = input_batch.cu_num_logits_np
        seq_lens_np = input_batch.seq_lens_cpu_upper_bound.numpy()
        chunks = []
        for start, end in _iter_request_chunks(
            cu_num_logits_np, get_max_chunk_logits(logits.shape[-1])
        ):
            lo = int(cu_num_logits_np[start])
            hi = int(cu_num_logits_np[end])
            sampled, _ = self.sampler.sample(
                logits[lo:hi],
                input_batch.expanded_idx_mapping[lo:hi],
                input_batch.idx_mapping[start:end],
                input_batch.idx_mapping_np[start:end],
                pos[lo:hi],
                input_ids[lo:hi],
                input_batch.expanded_local_pos[lo:hi],
                seq_lens_np[start:end],
            )
            chunks.append(sampled)
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks)

    def __call__(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
        draft_logits: object = None,
    ) -> SamplerOutput:
        parents = input_batch.spec_tree_parents
        assert parents is not None
        num_nans = get_num_nans(logits) if self.sampler.compute_nans else None
        target = self._sample_target(logits, input_batch)

        num_reqs = input_batch.num_reqs
        rows = self.path.shape[1]
        sampled = target.new_empty(num_reqs, rows)
        _tree_accept_kernel[(num_reqs,)](
            self.path,
            self.path.stride(0),
            self.path_len,
            sampled,
            sampled.stride(0),
            target,
            input_batch.input_ids,
            input_batch.positions,
            input_batch.logits_indices,
            input_batch.cu_num_logits,
            parents,
            parents.stride(0),
            input_batch.idx_mapping,
            self.sampler.req_states.prefill_len.gpu,
            ROWS=rows,
            ROWS_P=triton.next_power_of_2(rows),
            num_warps=1,
        )
        input_batch.spec_tree_path = self.path[:num_reqs]
        input_batch.spec_tree_path_len = self.path_len[:num_reqs]
        # A copy: the next step's verify overwrites path_len before the runner
        # reads this step's num_sampled.
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            self.path_len[:num_reqs].clone(),
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self.sampler.req_states.prefill_len.gpu,
        )
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=num_nans,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )
