# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Generalized fused probabilistic Markov sampling for DSpark speculators.

Replaces the stock per-step bias add + Gumbel-max sampling loop with two
Triton kernels per draft position:
  1. `_markov_sample_kernel`: computes `base_logits + bias`, writes the
     rounded logits to `DraftLogitsCache` (supporting both replicated and
     batch-sharded `row_mapping`), and accumulates per-block softmax/argmax
     statistics using one `exp2` per logit instead of Gumbel-max's Murmur3
     hash and two logarithms.
  2. `_markov_select_kernel`: draws a token via inverse CDF of
     `softmax(cached_logits / temperature)` (or leftmost argmax when
     `temperature == 0`), writes `out_tokens[:, step]`, and optionally
     gathers the next step's `markov_w1` embedding directly into a
     pre-allocated scratch buffer (including per-step embeddings for
     `DSparkConfidenceHead`).
"""

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, LOG2E, tl, triton
from vllm.v1.worker.gpu.sample.gumbel import (
    _DRAFT_NOISE_SALT,
    murmur3_uniform32,
    spec_step_seed,
)
from vllm.v1.worker.gpu.spec_decode.draft_logits import draft_logits_row

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

_BLOCK_SIZE = 2048
_LOG2E = tl.constexpr(LOG2E)
# Temperature-0 stores the block argmax index in float32 partial_sum, which is
# exact for all integers strictly below 2**24.
_MAX_EXACT_FP32_VOCAB = 1 << 24


@triton.jit(do_not_specialize=["step"])
def _markov_sample_kernel(
    base_logits_ptr,
    base_stride_req,
    base_stride_step,
    bias_ptr,
    bias_stride,
    step,
    idx_map_ptr,
    idx_map_stride_req,
    idx_map_stride_step,
    row_mapping_ptr,
    temp_ptr,
    cache_ptr,
    cache_stride_row,
    cache_stride_step,
    partial_max_ptr,
    partial_sum_ptr,
    VOCAB: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    block_idx = tl.program_id(1)
    step_i64 = tl.cast(step, tl.int64)
    block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < VOCAB

    base = tl.load(
        base_logits_ptr
        + req * base_stride_req
        + step_i64 * base_stride_step
        + block,
        mask=mask,
        other=-float("inf"),
    )
    bias = tl.load(bias_ptr + req * bias_stride + block, mask=mask, other=0.0)
    # Round once to the draft logits cache dtype so the sampled distribution
    # matches the cached logits used during target verification.
    logits = (base.to(tl.float32) + bias.to(tl.float32)).to(cache_ptr.dtype.element_ty)

    req_state_idx = tl.load(
        idx_map_ptr + req * idx_map_stride_req + step_i64 * idx_map_stride_step
    ).to(tl.int64)
    is_valid_req = req_state_idx >= 0
    cache_row_idx = draft_logits_row(req_state_idx, row_mapping_ptr)
    write_cache = cache_row_idx >= 0
    cache_row = (
        cache_ptr + cache_row_idx * cache_stride_row + step_i64 * cache_stride_step
    )
    tl.store(cache_row + block, logits, mask=mask & write_cache)

    temp = tl.load(temp_ptr + req_state_idx, mask=is_valid_req, other=0.0).to(
        tl.float32
    )
    logits_f32 = logits.to(tl.float32)
    out = req * BLOCK_P + block_idx
    if temp != 0.0:
        scaled = tl.where(mask, logits_f32 * (_LOG2E / temp), -float("inf"))
        block_max = tl.max(scaled, axis=0)
        shifted = tl.where(
            mask & (scaled > -float("inf")), scaled - block_max, -float("inf")
        )
        tl.store(partial_max_ptr + out, block_max)
        tl.store(partial_sum_ptr + out, tl.sum(tl.exp2(shifted), axis=0))
    else:
        logits_masked = tl.where(mask, logits_f32, -float("inf"))
        value, idx = tl.max(logits_masked, axis=0, return_indices=True)
        tl.store(partial_max_ptr + out, value)
        tl.store(partial_sum_ptr + out, (block_idx * BLOCK_SIZE + idx).to(tl.float32))


@triton.jit(do_not_specialize=["step"])
def _markov_select_kernel(
    base_logits_ptr,
    base_stride_req,
    base_stride_step,
    bias_ptr,
    bias_stride,
    step,
    idx_map_ptr,
    idx_map_stride_req,
    idx_map_stride_step,
    sample_pos_ptr,
    sample_pos_stride_req,
    sample_pos_stride_step,
    temp_ptr,
    seeds_ptr,
    cache_dtype_ptr,
    out_tokens_ptr,
    out_tokens_stride_req,
    out_tokens_stride_step,
    embed_weight_ptr,
    embed_weight_stride,
    embed_out_ptr,
    embed_out_stride,
    partial_max_ptr,
    partial_sum_ptr,
    VOCAB: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_P: tl.constexpr,
    GATHER_NEXT_EMBED: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    step_i64 = tl.cast(step, tl.int64)
    req_state_idx = tl.load(
        idx_map_ptr + req * idx_map_stride_req + step_i64 * idx_map_stride_step
    ).to(tl.int64)
    is_valid_req = req_state_idx >= 0
    temp = tl.load(temp_ptr + req_state_idx, mask=is_valid_req, other=0.0).to(
        tl.float32
    )

    p = tl.arange(0, BLOCK_P)
    p_mask = p < tl.cdiv(VOCAB, BLOCK_SIZE)
    values = tl.load(
        partial_max_ptr + req * BLOCK_P + p, mask=p_mask, other=-float("inf")
    )
    sums = tl.load(partial_sum_ptr + req * BLOCK_P + p, mask=p_mask, other=0.0)

    if temp != 0.0:
        seed = spec_step_seed(
            tl.load(seeds_ptr + req_state_idx, mask=is_valid_req, other=0), step
        )
        # Keyed by the position before the predicted token, matching gumbel_sample.
        pos = (
            tl.load(
                sample_pos_ptr
                + req * sample_pos_stride_req
                + step_i64 * sample_pos_stride_step
            )
            - 1
            + _DRAFT_NOISE_SALT
        )
        top = tl.max(values, axis=0)
        mass = tl.where(
            (sums > 0.0) & (values > -float("inf")),
            sums * tl.exp2(values - top),
            0.0,
        )
        cum = tl.cumsum(mass, axis=0)
        target = murmur3_uniform32(seed, pos, tl.full((), VOCAB, tl.int32)) * tl.sum(
            mass, axis=0
        )
        # A rounding overshoot past the last block takes the last nonzero block.
        last = tl.max(tl.where(mass > 0.0, p, 0), axis=0)
        blk = tl.minimum(tl.sum((cum <= target).to(tl.int32)), last)
        at_blk = p == blk
        blk_max = tl.sum(tl.where(at_blk, values, 0.0))
        target = (target - tl.sum(tl.where(at_blk, cum - mass, 0.0))) * tl.exp2(
            top - blk_max
        )

        # Recompute the single winning block from L2-hot base + bias so this
        # works identically even when DraftLogitsCache is batch-sharded.
        i = tl.arange(0, BLOCK_SIZE)
        offs = blk * BLOCK_SIZE + i
        v_mask = offs < VOCAB
        base = tl.load(
            base_logits_ptr
            + req * base_stride_req
            + step_i64 * base_stride_step
            + offs,
            mask=v_mask,
            other=-float("inf"),
        )
        bias = tl.load(bias_ptr + req * bias_stride + offs, mask=v_mask, other=0.0)
        cached = (base.to(tl.float32) + bias.to(tl.float32)).to(
            cache_dtype_ptr.dtype.element_ty
        )
        scaled = cached.to(tl.float32) * (_LOG2E / temp)
        weights = tl.where(
            v_mask & (scaled > -float("inf")),
            tl.exp2(scaled - blk_max),
            0.0,
        )
        last_tok = tl.max(tl.where(weights > 0.0, i, 0), axis=0)
        idx = tl.sum((tl.cumsum(weights, axis=0) <= target).to(tl.int32))
        token = (blk * BLOCK_SIZE + tl.minimum(idx, last_tok)).to(tl.int64)
    else:
        winner = tl.argmax(values, axis=0, tie_break_left=True)
        token = tl.sum(tl.where(p == winner, sums, 0.0)).to(tl.int64)

    token = tl.minimum(tl.maximum(token, 0), VOCAB - 1)
    tl.store(
        out_tokens_ptr
        + req * out_tokens_stride_req
        + step_i64 * out_tokens_stride_step,
        token,
    )

    if GATHER_NEXT_EMBED:
        r = tl.arange(0, BLOCK_R)
        r_mask = r < RANK
        emb = tl.load(
            embed_weight_ptr + token * embed_weight_stride + r,
            mask=r_mask,
            other=0.0,
        )
        tl.store(
            embed_out_ptr + req * embed_out_stride + r,
            emb.to(embed_out_ptr.dtype.element_ty),
            mask=r_mask,
        )


def _get_markov_w1_weight(model: nn.Module) -> torch.Tensor | None:
    """Return contiguous 2-D `markov_w1.weight` for non-recurrent Markov heads."""
    if getattr(model, "has_recurrent_markov_head", False):
        return None
    inner = getattr(model, "model", None)
    markov_head = getattr(inner, "markov_head", None)
    markov_w1 = getattr(markov_head, "markov_w1", None)
    if not isinstance(markov_w1, nn.Embedding):
        return None
    weight = markov_w1.weight
    if weight.ndim != 2 or weight.stride(-1) != 1:
        return None
    return weight


class FusedMarkovChainSampler:
    """Fused sequential Markov chain sampler for `DSparkSpeculator`.

    Pre-allocates its scratch buffers once at `load_model` so CUDA graphs see
    fixed addresses across replays. Supports probabilistic (`temperature > 0`)
    and greedy (`temperature == 0`) requests in the same batch, replicated and
    batch-sharded `DraftLogitsCache`, `DSparkConfidenceHead`, arbitrary
    `markov_rank`, and recurrent Markov heads.
    """

    def __init__(
        self,
        max_num_reqs: int,
        num_steps: int,
        vocab_size: int,
        device: torch.device,
        *,
        markov_rank: int | None = None,
        embed_dtype: torch.dtype | None = None,
        record_markov_embeds: bool = False,
    ) -> None:
        self.max_num_reqs = max_num_reqs
        self.num_steps = num_steps
        self.vocab_size = vocab_size
        self.num_blocks = triton.cdiv(vocab_size, _BLOCK_SIZE)
        self.block_p = triton.next_power_of_2(self.num_blocks)
        self.record_markov_embeds = record_markov_embeds
        self.rank = markov_rank
        self.block_r = triton.next_power_of_2(markov_rank) if markov_rank else 1

        self.partial_max = torch.empty(
            (max_num_reqs, self.block_p), dtype=torch.float32, device=device
        )
        self.partial_sum = torch.empty_like(self.partial_max)

        self.markov_embeds: torch.Tensor | None = None
        self.markov_embed: torch.Tensor | None = None
        if markov_rank is not None and embed_dtype is not None:
            if record_markov_embeds:
                # Layout [num_steps, max_num_reqs, rank] keeps each step slice
                # contiguous for quantized (FP8/FP4) markov_bias GEMMs.
                self.markov_embeds = torch.empty(
                    (num_steps, max_num_reqs, markov_rank),
                    dtype=embed_dtype,
                    device=device,
                )
            else:
                self.markov_embed = torch.empty(
                    (max_num_reqs, markov_rank),
                    dtype=embed_dtype,
                    device=device,
                )

    @classmethod
    def maybe_create(cls, spec: "DSparkSpeculator") -> "FusedMarkovChainSampler | None":
        if (
            not HAS_TRITON
            or spec.device.type == "cpu"
            or not current_platform.is_cuda_alike()
        ):
            return None
        if (
            spec.draft_logits is None
            or spec._d2t_scatter_index is not None
            or spec.draft_watermarker is not None
            or spec.acceptance_estimator is not None
            or spec.use_fp64_gumbel
            or spec._draft_topk is not None
            or hasattr(spec.model, "apply_output_logit_transform")
        ):
            return None

        vocab_size = spec.draft_logits.values.shape[-1]
        if vocab_size <= 0 or vocab_size >= _MAX_EXACT_FP32_VOCAB:
            return None

        w1_weight = _get_markov_w1_weight(spec.model)
        markov_rank: int | None = None
        embed_dtype: torch.dtype | None = None
        if w1_weight is not None:
            if w1_weight.shape[0] < vocab_size:
                return None
            markov_rank = int(w1_weight.shape[1])
            embed_dtype = w1_weight.dtype
        elif spec.use_confidence_head:
            # Recurrent heads compute markov_embed via model.markov_step; infer
            # rank lazily via Python list stacking when markov_w1 is absent.
            markov_rank = None

        return cls(
            max_num_reqs=spec.max_num_reqs,
            num_steps=spec.num_speculative_steps,
            vocab_size=vocab_size,
            device=spec.device,
            markov_rank=markov_rank,
            embed_dtype=embed_dtype,
            record_markov_embeds=spec.use_confidence_head,
        )

    def run(
        self,
        spec: "DSparkSpeculator",
        base_logits: torch.Tensor,
        hidden: torch.Tensor,
        prev: torch.Tensor,
        idx_map: torch.Tensor,
        sample_pos: torch.Tensor,
        out_tokens: torch.Tensor,
        *,
        prev_indices: torch.Tensor | None = None,
    ) -> tuple[bool, torch.Tensor | None]:
        """Run the fused Markov chain, writing drafts into `out_tokens`.

        Returns:
            `(ran_fused, markov_embeds)`. When `ran_fused` is False, nothing
            was modified and the caller must run the stock loop. When True,
            `markov_embeds` is `[num_rows, num_steps, rank]` if
            `spec.use_confidence_head` is True, otherwise `None`.
        """
        assert spec.draft_logits is not None
        num_rows, n_spec, vocab_size = base_logits.shape
        if (
            num_rows == 0
            or num_rows > self.max_num_reqs
            or n_spec != self.num_steps
            or vocab_size != self.vocab_size
            or base_logits.stride(-1) != 1
        ):
            return False, None

        cache = spec.draft_logits.values
        if cache.stride(-1) != 1:
            return False, None
        row_mapping = spec.draft_logits.row_mapping

        prev_tokens = prev[prev_indices] if prev_indices is not None else prev
        hidden_by_step = hidden.view(num_rows, n_spec, -1)
        w1_weight = _get_markov_w1_weight(spec.model)
        can_fuse_w1 = (
            w1_weight is not None
            and self.rank is not None
            and w1_weight.shape[1] == self.rank
        )

        state: torch.Tensor | None = None
        markov_embed, state = spec._markov_step(prev_tokens, hidden_by_step[:, 0], state)
        collected_embeds: list[torch.Tensor] | None = None
        if spec.use_confidence_head:
            if self.markov_embeds is not None and markov_embed.shape[-1] == self.rank:
                self.markov_embeds[0, :num_rows].copy_(markov_embed)
            else:
                collected_embeds = [markov_embed]

        dummy_embed = markov_embed
        for step in range(n_spec):
            bias = spec.model.markov_bias(markov_embed)
            if bias.stride(-1) != 1:
                bias = bias.contiguous()

            _markov_sample_kernel[(num_rows, self.num_blocks)](
                base_logits,
                base_logits.stride(0),
                base_logits.stride(1),
                bias,
                bias.stride(0),
                step,
                idx_map,
                idx_map.stride(0),
                idx_map.stride(1),
                row_mapping,
                spec.temperature,
                cache,
                cache.stride(0),
                cache.stride(1),
                self.partial_max,
                self.partial_sum,
                VOCAB=self.vocab_size,
                BLOCK_SIZE=_BLOCK_SIZE,
                BLOCK_P=self.block_p,
                num_warps=2,
            )

            gather_next = (step + 1 < n_spec) and can_fuse_w1
            if gather_next:
                assert w1_weight is not None
                if self.markov_embeds is not None:
                    next_embed = self.markov_embeds[step + 1, :num_rows]
                else:
                    assert self.markov_embed is not None
                    next_embed = self.markov_embed[:num_rows]
                embed_weight_ptr = w1_weight
                embed_weight_stride = w1_weight.stride(0)
                embed_out_ptr = next_embed
                embed_out_stride = next_embed.stride(0)
            else:
                next_embed = dummy_embed
                embed_weight_ptr = dummy_embed
                embed_weight_stride = 0
                embed_out_ptr = dummy_embed
                embed_out_stride = 0

            _markov_select_kernel[(num_rows,)](
                base_logits,
                base_logits.stride(0),
                base_logits.stride(1),
                bias,
                bias.stride(0),
                step,
                idx_map,
                idx_map.stride(0),
                idx_map.stride(1),
                sample_pos,
                sample_pos.stride(0),
                sample_pos.stride(1),
                spec.temperature,
                spec.seeds,
                cache,
                out_tokens,
                out_tokens.stride(0),
                out_tokens.stride(1),
                embed_weight_ptr,
                embed_weight_stride,
                embed_out_ptr,
                embed_out_stride,
                self.partial_max,
                self.partial_sum,
                VOCAB=self.vocab_size,
                RANK=self.rank or 1,
                BLOCK_R=self.block_r,
                BLOCK_SIZE=_BLOCK_SIZE,
                BLOCK_P=self.block_p,
                GATHER_NEXT_EMBED=gather_next,
            )

            if step + 1 < n_spec:
                if gather_next:
                    markov_embed = next_embed
                else:
                    markov_embed, state = spec._markov_step(
                        out_tokens[:, step], hidden_by_step[:, step + 1], state
                    )
                    if spec.use_confidence_head:
                        if collected_embeds is not None:
                            collected_embeds.append(markov_embed)
                        elif self.markov_embeds is not None:
                            self.markov_embeds[step + 1, :num_rows].copy_(markov_embed)

        if not spec.use_confidence_head:
            return True, None
        if collected_embeds is not None:
            return True, torch.stack(collected_embeds, dim=1)
        assert self.markov_embeds is not None
        return True, self.markov_embeds[:, :num_rows].transpose(0, 1)
