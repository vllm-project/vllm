# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import contextlib
import math
import typing

import torch

from vllm.multimodal.inputs import PlaceholderRange
from vllm.triton_utils import HAS_TRITON, tl, triton

_COSINE_EPS = 1e-8

if HAS_TRITON:
    from triton.language import math as tl_math

    _HAS_TRITON_EVS_OPS = hasattr(tl_math, "sqrt_rn") and hasattr(tl_math, "div_rn")
else:
    tl_math = None
    _HAS_TRITON_EVS_OPS = False

if _HAS_TRITON_EVS_OPS:

    @triton.jit
    def _evs_temporal_dissimilarity_kernel(
        embeds_ptr,
        dissim_ptr,
        tokens_per_frame,
        hidden_size,
        stride_t,
        stride_n,
        EPS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Compute `1 - cosine_similarity(x[t, n], x[t - 1, n])` in one FP32 pass."""
        pid = tl.program_id(0).to(tl.int64)
        t = 1 + pid // tokens_per_frame
        n = pid % tokens_per_frame

        p_cur = embeds_ptr + t * stride_t + n * stride_n
        p_prev = embeds_ptr + (t - 1) * stride_t + n * stride_n

        # Use scalar accumulators to keep live register pressure O(1) for large D.
        dot = tl.zeros((), dtype=tl.float32)
        norm_cur_sq = tl.zeros((), dtype=tl.float32)
        norm_prev_sq = tl.zeros((), dtype=tl.float32)

        for d in range(0, hidden_size, BLOCK_D):
            offs = d + tl.arange(0, BLOCK_D)
            mask = offs < hidden_size
            x = tl.load(p_cur + offs, mask=mask, other=0.0).to(tl.float32)
            y = tl.load(p_prev + offs, mask=mask, other=0.0).to(tl.float32)
            dot += tl.sum(x * y, axis=0)
            norm_cur_sq += tl.sum(x * x, axis=0)
            norm_prev_sq += tl.sum(y * y, axis=0)

        # Match torch.nn.functional.cosine_similarity(eps=1e-8) per-vector norm clamp.
        norm_cur = tl.maximum(tl_math.sqrt_rn(norm_cur_sq), EPS)
        norm_prev = tl.maximum(tl_math.sqrt_rn(norm_prev_sq), EPS)
        denom = norm_cur * norm_prev
        tl.store(dissim_ptr + pid, 1.0 - tl_math.div_rn(dot, denom))


def _compute_temporal_dissimilarity(
    video_embeds_3d: torch.Tensor,
) -> torch.Tensor:
    """Compute flattened temporal dissimilarity for frames `1..T - 1`."""
    num_frames, tokens_per_frame, hidden_size = video_embeds_3d.shape
    num_pairs = (num_frames - 1) * tokens_per_frame
    if hidden_size == 0:
        return torch.ones(num_pairs, dtype=torch.float32, device=video_embeds_3d.device)

    if (
        _HAS_TRITON_EVS_OPS
        and (video_embeds_3d.is_cuda or video_embeds_3d.is_xpu)
        and video_embeds_3d.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        x = (
            video_embeds_3d
            if video_embeds_3d.stride(-1) == 1
            else video_embeds_3d.contiguous()
        )
        dissimilarity = torch.empty(
            num_pairs, dtype=torch.float32, device=video_embeds_3d.device
        )
        block_d = min(1024, triton.next_power_of_2(max(hidden_size, 16)))
        # Ensure eager Triton launches target x's device/stream in multi-GPU setups;
        # under torch.compile, Inductor handles device binding for traced kernels.
        device_ctx = (
            contextlib.nullcontext()
            if torch.compiler.is_compiling()
            else torch.accelerator.device_index(x.device.index)
        )
        with device_ctx:
            _evs_temporal_dissimilarity_kernel[(num_pairs,)](
                x,
                dissimilarity,
                tokens_per_frame,
                hidden_size,
                x.stride(0),
                x.stride(1),
                EPS=_COSINE_EPS,
                BLOCK_D=block_d,
            )
        return dissimilarity

    # Portable PyTorch fallback: avoids explicitly constructing the
    # (T - 1, tokens_per_frame, hidden_size) elementwise product tensor while
    # matching F.cosine_similarity's per-vector eps=1e-8 norm clamp.
    # Disable autocast so torch.bmm cannot silently downcast FP32 inputs.
    with torch.autocast(device_type=video_embeds_3d.device.type, enabled=False):
        x_f = (
            video_embeds_3d
            if video_embeds_3d.dtype == torch.float64
            else video_embeds_3d.float()
        )
        norms = torch.linalg.vector_norm(x_f, dim=-1).clamp_min(_COSINE_EPS)
        dot = torch.bmm(
            x_f[1:].reshape(-1, 1, hidden_size),
            x_f[:-1].reshape(-1, hidden_size, 1),
        ).reshape(-1)
        denom = norms[1:].reshape(-1) * norms[:-1].reshape(-1)
        return 1.0 - dot / denom


def compute_retained_tokens_count(
    tokens_per_frame: int, num_frames: int, q: float
) -> int:
    """Compute the number of retained tokens for a given video.
    Method ensures that we retain all the tokens from the first frame
    regardless of the pruning rate.

    Args:
        tokens_per_frame: The number of tokens per frame.
        num_frames: The total number of frames.
        q: The pruning rate in `[0.0, 1.0]`.

    Returns:
        The number of retained tokens.

    """
    if not math.isfinite(q) or q < 0.0 or q > 1.0:
        raise ValueError(f"Expected pruning rate q in [0.0, 1.0], got {q}.")
    total_tokens = tokens_per_frame * num_frames
    evs_num_tokens = int(total_tokens * (1 - q))
    min_num_tokens = tokens_per_frame
    return max(min_num_tokens, evs_num_tokens)


def compute_retention_mask(
    video_embeds: torch.Tensor,
    video_size_thw: torch.LongTensor | tuple[int, int, int],
    spatial_merge_size: int,
    q: float,
) -> torch.Tensor:
    """Computes the retention mask for input video embeddings.

    Assumes finite, normally scaled vision encoder features whose intermediate
    dot products and squared norms are representable in FP32. Dissimilarity is
    accumulated and ranked in FP32 (FP64 for FP64 inputs), eliminating BF16/FP16
    cosine quantization drift; the first frame is unconditionally retained per
    the EVS specification. Pass a Python tuple or CPU tensor for
    `video_size_thw` to avoid host-device synchronization on GPU.

    Args:
        video_embeds (`torch.Tensor`): The input video embeddings
            of shape `(T * H * W // spatial_merge_size ^ 2, hidden_size)`
        video_size_thw (`torch.LongTensor` of shape `(3)`):
            The temporal, height and width of video.
        spatial_merge_size: Size reduction for rows & cols dimensions.
        q: (`float`): Pruning rate factor in `[0.0, 1.0]`.

    Returns:
        `torch.Tensor`: The retention mask for the video embeddings of
            `(T * H * W // spatial_merge_size ^ 2)` shape.

    """
    if video_embeds.ndim != 2:
        raise ValueError(
            f"Expected 2D video_embeds (total_tokens, hidden_size), "
            f"got shape {tuple(video_embeds.shape)}."
        )
    if spatial_merge_size <= 0:
        raise ValueError(f"Expected spatial_merge_size > 0, got {spatial_merge_size}.")
    T, H, W = map(int, video_size_thw)
    if T < 0 or H < 0 or W < 0:
        raise ValueError(f"Expected non-negative video_size_thw, got ({T}, {H}, {W}).")
    tokens_per_frame = (H // spatial_merge_size) * (W // spatial_merge_size)
    total_tokens = T * tokens_per_frame
    retain_num_tokens = compute_retained_tokens_count(
        tokens_per_frame=tokens_per_frame, num_frames=T, q=q
    )
    if video_embeds.size(0) != total_tokens:
        raise ValueError(
            f"Expected video_embeds.size(0) == {total_tokens}, "
            f"got {video_embeds.size(0)}."
        )
    if total_tokens == 0:
        return torch.empty(0, dtype=torch.bool, device=video_embeds.device)

    if retain_num_tokens >= total_tokens:
        return torch.ones(total_tokens, dtype=torch.bool, device=video_embeds.device)

    retain_after_first = retain_num_tokens - tokens_per_frame
    mask = torch.zeros(total_tokens, dtype=torch.bool, device=video_embeds.device)
    mask[:tokens_per_frame] = True
    if retain_after_first <= 0:
        return mask

    video_embeds_3d = video_embeds.reshape(T, tokens_per_frame, video_embeds.size(-1))
    dissimilarity_flat = _compute_temporal_dissimilarity(video_embeds_3d)
    order = torch.argsort(dissimilarity_flat, dim=-1, descending=True, stable=True)
    mask[tokens_per_frame:].index_fill_(0, order[:retain_after_first], True)
    return mask


def compute_mrope_for_media(
    video_size_thw: torch.LongTensor,
    spatial_merge_size: int,
    tokens_per_second: float = 1.0,
    video_second_per_grid: float = 1.0,
) -> torch.Tensor:
    """Computes the mrope for video embeddings based on the grid dimensions.
    Computed mrope positions match original qwen 2.5 implementation,
    but positions are built for media being the first element in sequence.

    Args:
        video_size_thw: Media size (num frames, rows, cols)
        spatial_merge_size: Size reduction for rows & cols dimensions.
        tokens_per_second: Number of tokens per second.
        video_second_per_grid: Number of seconds per video.

    Returns:
        Tensor of shape `(T * H * W, 4)` where last dimension
        represents mrope positions [0:3), while the last channel
        contains value of llm_grid_w repeated for all positions.

    """
    llm_grid_t = video_size_thw[0]
    llm_grid_h = video_size_thw[1] // spatial_merge_size
    llm_grid_w = video_size_thw[2] // spatial_merge_size

    t_index = (
        (
            torch.arange(llm_grid_t)
            .view(-1, 1)
            .expand(-1, llm_grid_h * llm_grid_w)
            .mul(tokens_per_second * video_second_per_grid)
        )
        .long()
        .flatten()
    )
    h_index = (
        torch.arange(llm_grid_h)
        .view(1, -1, 1)
        .expand(llm_grid_t, -1, llm_grid_w)
        .flatten()
    )
    w_index = (
        torch.arange(llm_grid_w)
        .view(1, 1, -1)
        .expand(llm_grid_t, llm_grid_h, -1)
        .flatten()
    )
    llm_grid_w = (
        torch.tensor([llm_grid_w])
        .view(1, 1, 1)
        .expand(llm_grid_t, llm_grid_h, llm_grid_w)
        .flatten()
    )

    positions = torch.stack([t_index, h_index, w_index, llm_grid_w], dim=1)
    return positions


def recompute_mrope_positions(
    input_ids: torch.LongTensor,
    multimodal_positions: list[torch.Tensor],
    mrope_positions: torch.LongTensor,
    num_computed_tokens: int,
    vision_start_token_id: int,
    image_token_id: int,
    video_token_id: int,
    *,
    multimodal_ranges: list[PlaceholderRange] | None = None,
) -> tuple[torch.LongTensor, int]:
    """Update part of input mrope positions.
    Original mrope_positions are computed incorrectly, so once we prune media
    tokens we should reflect this in the mrope positions for the LLM.

    This method supports chunked prefill approach where
    multimodal_embeddings are passed to LLM in chunks, so input
    multimodal_embeddings may contain zero, some or even some part of all
    multimodal_embeddings for a given prompt.

    Each multimodal_positions has 4 or 5 extra channels
    (first 3 channels correspond to the original 3 mrope positions;
    remaining channels vary by model — see below). Provided multimodal_positions
    do not reflect location of media position in sequence - they are computed
    like the media is in the 0-th position in the sequence.

    With placeholder ranges, only the gathered slices need updating. Otherwise
    infer media boundaries from the prompt and shift the following text.

    Args:
        input_ids: (N,) All input tokens of the prompt (entire sequence).
        multimodal_positions: List of mrope positions for each media.
            If a given element is of shape (4, N), it is assumed to only describe
            positions for video / image embeddings. This is the case of e.g. Qwen2.5 VL,
            where each multimodal input is a contiguous chunk of embeddings.
            The expected channels are [t, h, w, max_width].
            If it is of shape (5, N), it is assumed to possibly describe positions for
            both video / image embeddings, as well as text embeddings. This is the case
            of e.g. Qwen3 VL, where each video inputs are comprised of individual
            frames' embeddings, interleaved with embeddings for timestamp tokens,
            and vision start / end tokens. The expected channels are
            [t, h, w, is_vision_start, is_vision].
        mrope_positions: Existing mrope positions (3, N) for entire sequence.
        num_computed_tokens: A number of computed tokens so far.
        vision_start_token_id: Token indicating start of vision media.
        image_token_id: Image token id
        video_token_id: Video token id
        multimodal_ranges: Full placeholder ranges in the request for Qwen3-VL
            slices, including any timestamps before the first vision token.

    Returns:
        Tuple of (mrope_positions, mrope_position_delta).

    """
    # Tensors
    positions: torch.LongTensor = typing.cast(
        torch.LongTensor, mrope_positions.clone()
    )  # (3, N)
    N = input_ids.numel()

    if multimodal_ranges is not None:
        # Qwen3-VL packs all retained video IDs into the first frame, but the
        # embeddings keep their original frame order. The initial positions
        # already account for each full grid, including frames with no tokens.
        for span, mm_pos in zip(multimodal_ranges, multimodal_positions, strict=True):
            start = max(span.offset, num_computed_tokens)
            # Keep the exact grid endpoint (vision_end or the last image
            # patch). The embedding may have rounded its position in BF16.
            end = min(start + mm_pos.shape[1], span.offset + span.length - 1)
            if start < end:
                positions[:, start:end] = (
                    mm_pos[:3, : end - start] + mrope_positions[0, span.offset]
                )

        # Earlier rows can round past the final position.
        delta = int(positions[:, -1].max().item()) + 1 - N if N else 0
        return positions, delta

    if not multimodal_positions:
        delta = int((positions.max().item() + 1) - N) if positions.numel() else -N
        return positions, delta

    image_mask = input_ids.eq(image_token_id)
    video_mask = input_ids.eq(video_token_id)
    media_mask = image_mask | video_mask
    text_mask = ~media_mask

    total_mm_tokens = torch.count_nonzero(media_mask)
    seen_mm_tokens = torch.count_nonzero(media_mask[:num_computed_tokens])

    # Early exit: we've updated positions for all media tokens
    # (and consequently - for all remaining text tokens)
    if seen_mm_tokens == total_mm_tokens:
        delta = int((positions.max().item() + 1) - N) if positions.numel() else -N
        return positions, delta

    vision_start_indices = (input_ids == vision_start_token_id).nonzero(as_tuple=True)[
        0
    ]

    for mm_pos in multimodal_positions:
        # Each mm_pos can be a complete embedding for single media
        # or it can be a part of a single media (due to chunked prefill)

        # Cases to cover
        # - Current prefill chunk has no vision start indexes at all
        # - Vision start token appeared in previous prefill round
        # - Regular case
        has_video_tokens = False
        num_timestamp_tokens = 0
        if mm_pos.shape[0] == 5 and mm_pos.shape[1] > 0:
            # mm_pos[4, :] indicates which positions are for video embeddings.
            # If there are no video embeddings, skip timestamp adjustment.
            has_video_tokens = torch.any(mm_pos[4, :]).item()
            if has_video_tokens:
                # Channel 3 flags VISION_START tokens.  Timestamp tokens
                # precede the first VISION_START, so its index gives us the
                # exact timestamp count.  This is robust even when early
                # frames have all their video tokens pruned (which would
                # push argmax(channel 4) far into a later frame).
                first_vs = (mm_pos[3, :] == 1).nonzero(as_tuple=True)[0]
                num_timestamp_tokens = first_vs[0].item() if len(first_vs) > 0 else 0

        seen_vision_start_indices = vision_start_indices[
            vision_start_indices < num_computed_tokens
        ]

        if len(seen_vision_start_indices):
            # If we have encountered some vision start indexes,
            # then we should check the condition:
            # | --- prefill 1 ------| ---- prefill 2 ----- |
            # | TTTTTTTTTSVVVVVVVVVV|VVVVVVTTTTTTTTTTTTTTTT|
            last_vision_start_token = seen_vision_start_indices[-1]
            seem_mm_tokens_before_last_vision_start = torch.count_nonzero(
                media_mask[:last_vision_start_token]
            )
            in_the_middle_of_media = (
                seen_mm_tokens > seem_mm_tokens_before_last_vision_start
            )
            # For Qwen3 VL, we can be inside a media segment even before any
            # video tokens appear (timestamp tokens are text). If we've passed
            # the last vision_start token but haven't reached the first video
            # embedding, treat this as "in the middle of media".
            if (
                not in_the_middle_of_media
                and has_video_tokens
                and num_computed_tokens > last_vision_start_token
                and num_computed_tokens
                <= last_vision_start_token + num_timestamp_tokens + 1
            ):
                in_the_middle_of_media = True

            if in_the_middle_of_media:
                mm_embeddings_seen = (
                    seen_mm_tokens - seem_mm_tokens_before_last_vision_start
                )
                global_mm_start = last_vision_start_token
            else:
                # We have completed previous mm_embedding part and
                # ready to start a new one
                next_vision_start_token = vision_start_indices[
                    vision_start_indices >= num_computed_tokens
                ][0]
                mm_embeddings_seen = 0
                global_mm_start = next_vision_start_token

        else:
            # If there were no vision start indexes so far,
            # let's find first vision start index
            next_vision_start_token = vision_start_indices[
                vision_start_indices >= num_computed_tokens
            ][0]

            mm_embeddings_seen = 0
            global_mm_start = next_vision_start_token

        # For Qwen3 VL, mm_pos includes timestamp tokens before vision_start
        # when starting a new media. Adjust global_mm_start to point to where
        # the sequence actually begins (before timestamp tokens).
        adjusted_for_timestamps = False
        if mm_pos.shape[0] == 5 and mm_embeddings_seen == 0 and has_video_tokens:
            # NOTE: -1 is because there is a vision start token right after
            # timestamp tokens before any video embeddings appear.

            # Adjust global_mm_start to point to the first timestamp token
            # instead of the vision_start token.
            global_mm_start -= num_timestamp_tokens
            adjusted_for_timestamps = True

        # Offset calculation depends on whether we adjusted for timestamp tokens
        if adjusted_for_timestamps:
            # Start from position before the first timestamp token
            base = positions[-1, global_mm_start - 1] + 1
            local_start = global_mm_start + mm_embeddings_seen
        else:
            # Original logic: start after vision_start_token
            base = positions[-1, global_mm_start] + 1
            local_start = global_mm_start + 1 + mm_embeddings_seen

        local_end = local_start + mm_pos.shape[1]
        positions[:, local_start:local_end] = mm_pos[0:3] + base

        # For Qwen3 VL (5-channel), use the maximum position reached across
        # all tokens (both video and text) in all dimensions (t, h, w).
        # For Qwen2.5 VL (4-channel), mm_pos[3, 0] is the max width.
        if mm_pos.shape[0] == 5:
            offset = mm_pos[0:3, :].max() + base + 1
        else:
            offset = mm_pos[3, 0] + base

        text_pos_sum = torch.cumsum(text_mask[local_end:].long(), dim=0)

        positions[:, local_end:N] = text_pos_sum + offset - 1

        # Include distance to the next vision start token
        num_computed_tokens += mm_pos.shape[1]

    mrope_positions_delta = (positions.max() + 1 - N).item()
    return positions, mrope_positions_delta
