# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import cast

import torch
import torch.nn as nn

from vllm.config import ModelConfig
from vllm.model_executor.models.interfaces import SupportsMRoPE
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.buffer_utils import StagedWriteTensor, UvaBackedTensor


class RopeState:
    """State for multi-dimensional (M-RoPE) positions.

    `num_dims` is the number of position channels the model consumes, which
    the model config derives from its M-RoPE sections.

    NOTE: `positions` is implemented with one additional dummy position on
    purpose to make it non-contiguous so that it can work with torch compile.
    See detailed explanation in
    https://github.com/vllm-project/vllm/pull/12128#discussion_r1926431923

    NOTE: For text-only inputs, each dimension has identical position IDs,
    making M-RoPE functionally equivalent to 1D-RoPE.
    See page 5 of https://arxiv.org/abs/2409.12191
    """

    def __init__(
        self,
        num_dims: int,
        max_num_reqs: int,
        max_num_tokens: int,
        max_model_len: int,
        device: torch.device,
        *,
        linear_prefill_positions: bool = False,
        text_only_requests: bool = False,
    ):
        self.num_dims = num_dims
        self.max_num_reqs = max_num_reqs
        self.max_num_tokens = max_num_tokens
        self.max_model_len = max_model_len
        self.device = device
        self.linear_prefill_positions = linear_prefill_positions

        self.prefill_positions: StagedWriteTensor | None
        if linear_prefill_positions:
            self.prefill_positions = None
        else:
            # NOTE(woosuk): This tensor can be extremely large (e.g., several GBs)
            # wasting a lot of CPU memory.
            self.prefill_positions = StagedWriteTensor(
                (max_num_reqs * num_dims, max_model_len),
                dtype=torch.int32,
                device=device,
                uva_instead_of_gpu=True,
            )
        self.text_only: UvaBackedTensor | None = (
            UvaBackedTensor(max_num_reqs, dtype=torch.bool)
            if text_only_requests and not linear_prefill_positions
            else None
        )
        self.positions = torch.zeros(
            (num_dims, max_num_tokens + 1), dtype=torch.int64, device=device
        )

        self.prefill_delta = UvaBackedTensor(max_num_reqs, dtype=torch.int32)

    def init_prefill_positions(
        self,
        req_idx: int,
        model: nn.Module,
        prefill_token_ids: list[int],
        mm_features: list,
        position_delta: int | None = None,
    ) -> None:
        """Stage the request's prefill positions and decode delta.

        `position_delta` is the delta a P/D prefill instance reported for a
        prompt whose multimodal inputs never reached this instance. It is only
        applied when `mm_features` is empty.
        """
        if self.linear_prefill_positions:
            if mm_features:
                raise ValueError(
                    "Multimodal features require staged M-RoPE prefill positions."
                )
            self.prefill_delta.np[req_idx] = (
                position_delta if position_delta is not None else 0
            )
            return

        if self.text_only is not None:
            if not mm_features:
                self.text_only.np[req_idx] = True
                self.prefill_delta.np[req_idx] = (
                    position_delta if position_delta is not None else 0
                )
                return
            self.text_only.np[req_idx] = False

        assert self.prefill_positions is not None
        mrope_model = cast(SupportsMRoPE, model)
        prefill_positions, delta = mrope_model.get_mrope_input_positions(
            prefill_token_ids, mm_features
        )
        if position_delta is not None and not mm_features:
            # Past the last media item, text positions advance by one per token
            # from `index + delta`, so shifting the text-only positions gives
            # the positions prefill computed for every token this instance
            # will compute. Tokens before it arrive as KV and are never read;
            # clamp so none index below 0.
            prefill_positions = (prefill_positions + position_delta).clamp_(min=0)
            delta = position_delta
        self.prefill_delta.np[req_idx] = delta

        for i in range(self.num_dims):
            pos = prefill_positions[i].numpy()
            self.prefill_positions.stage_write(self.num_dims * req_idx + i, 0, pos)

    def apply_staged_writes(self) -> None:
        if self.prefill_positions is not None:
            self.prefill_positions.apply_write()
        if self.text_only is not None:
            self.text_only.copy_to_uva()
        self.prefill_delta.copy_to_uva()

    def get_prefill_delta(self, req_idx: int) -> int:
        return int(self.prefill_delta.np[req_idx])

    def get_positions(self, num_tokens: int) -> torch.Tensor:
        return self.positions[:, :num_tokens]

    def read_prefill_positions(self, req_idx: int, length: int) -> torch.Tensor:
        """Return staged per-request prefill positions as [num_dims, length]."""
        if self.prefill_positions is None:
            raise RuntimeError(
                "Staged M-RoPE prefill positions are not allocated in linear mode."
            )
        base = self.num_dims * req_idx
        return self.prefill_positions.gpu[base : base + self.num_dims, :length]

    def update_prefill_positions(
        self, req_idx: int, positions: torch.Tensor, delta: int
    ) -> None:
        """Overwrite a request's staged prefill positions with recomputed values."""
        if self.prefill_positions is None:
            raise RuntimeError(
                "Staged M-RoPE prefill positions are not allocated in linear mode."
            )
        base = self.num_dims * req_idx
        length = positions.shape[1]
        self.prefill_positions.gpu[base : base + self.num_dims, :length].copy_(
            positions
        )
        self.prefill_delta.np[req_idx] = delta

    def prepare_positions(
        self,
        idx_mapping: torch.Tensor,
        query_start_loc: torch.Tensor,
        prefill_lens: torch.Tensor,
        input_positions: torch.Tensor,
    ) -> None:
        """Prepare M-RoPE positions from global token indices in batch order."""
        num_reqs = idx_mapping.shape[0]
        prefill_positions_gpu = (
            None if self.prefill_positions is None else self.prefill_positions.gpu
        )
        text_only_gpu = None if self.text_only is None else self.text_only.gpu
        _prepare_rope_positions_kernel[(num_reqs,)](
            self.positions,
            self.positions.stride(0),
            prefill_positions_gpu,
            self.num_dims * self.max_model_len,
            self.max_model_len,
            self.prefill_delta.gpu,
            text_only_gpu,
            idx_mapping,
            query_start_loc,
            prefill_lens,
            input_positions,
            BLOCK_SIZE=1024,
            NUM_DIMS=self.num_dims,
            LINEAR_PREFILL=self.linear_prefill_positions,
            HAS_TEXT_ONLY=text_only_gpu is not None,
        )


def get_rope_state(
    model_config: ModelConfig,
    model: nn.Module,
    max_num_reqs: int,
    max_num_tokens: int,
    max_model_len: int,
    device: torch.device,
) -> RopeState | None:
    """Create a RopeState if the model uses multi-dimensional RoPE."""
    if not model_config.uses_mrope:
        return None

    assert isinstance(model, SupportsMRoPE)
    supports_linear_text = getattr(model, "supports_linear_text_mrope", False)
    linear_prefill = (
        supports_linear_text and not model_config.supports_multimodal_inputs
    )
    return RopeState(
        num_dims=model_config.mrope_num_dims,
        max_num_reqs=max_num_reqs,
        max_num_tokens=max_num_tokens,
        max_model_len=max_model_len,
        device=device,
        linear_prefill_positions=linear_prefill,
        text_only_requests=supports_linear_text and not linear_prefill,
    )


@triton.jit
def _prepare_rope_positions_kernel(
    positions_ptr,
    positions_stride,
    prefill_positions_ptr,
    prefill_positions_stride0,
    prefill_positions_stride1,
    prefill_delta_ptr,
    text_only_ptr,
    idx_mapping_ptr,
    query_start_loc_ptr,
    prefill_lens_ptr,
    input_positions_ptr,
    BLOCK_SIZE: tl.constexpr,
    NUM_DIMS: tl.constexpr,
    LINEAR_PREFILL: tl.constexpr,
    HAS_TEXT_ONLY: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + batch_idx)

    prefill_len = tl.load(prefill_lens_ptr + req_state_idx)

    query_start = tl.load(query_start_loc_ptr + batch_idx)
    query_end = tl.load(query_start_loc_ptr + batch_idx + 1)
    query_len = query_end - query_start
    start = tl.load(input_positions_ptr + query_start, mask=query_len > 0, other=0)
    is_prefill = start < prefill_len

    delta = tl.load(prefill_delta_ptr + req_state_idx)
    if LINEAR_PREFILL:
        use_staged = False
    elif HAS_TEXT_ONLY:
        is_text_only = tl.load(text_only_ptr + req_state_idx)
        use_staged = is_prefill and not is_text_only
    else:
        use_staged = is_prefill

    for i in range(0, query_len, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < query_len
        orig_pos = tl.load(
            input_positions_ptr + query_start + block, mask=mask, other=0
        )

        for j in tl.static_range(NUM_DIMS):
            if not LINEAR_PREFILL and use_staged:
                pos = tl.load(
                    prefill_positions_ptr
                    + req_state_idx * prefill_positions_stride0
                    + j * prefill_positions_stride1
                    + orig_pos,
                    mask=mask,
                ).to(tl.int64)
            elif is_prefill:
                # Matches `(arange + position_delta).clamp_(min=0)` for P/D
                # transferred negative deltas on text-only prefills.
                pos = tl.maximum(orig_pos + delta, 0)
            else:
                pos = orig_pos + delta
            tl.store(
                positions_ptr + j * positions_stride + query_start + block,
                pos,
                mask=mask,
            )
