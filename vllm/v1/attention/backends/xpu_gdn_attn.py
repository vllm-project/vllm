# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""XPU GDN metadata: adds DeepKLOX spec-decode and checkpoint planning."""

from dataclasses import dataclass, fields

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointMetadata
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.gdn_attn import (
    GDNAttentionMetadata,
    GDNAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.kv_cache_interface import MambaSpec


@dataclass
class DeepKloXGDNSpecMetadata:
    """Per-request slots for the DeepKLOX spec-decode conv/recurrence kernels.

    vLLM reserves slot zero; DeepKLOX uses negative slots for padding rows.
    """

    num_tokens: int
    # None when spec tokens are 0..num_tokens-1 (spec-only or spec-prefix mixed).
    token_indices: torch.Tensor | None
    slots: torch.Tensor
    read_slots: torch.Tensor
    conv_state_indices: torch.Tensor
    num_accepted_tokens: torch.Tensor
    query_start_loc: torch.Tensor
    # Replay-log verify (DeepKLOX gated_delta_rule_verify): each request's
    # first slot holds the state after its first verified token, and its draft
    # slots log the later tokens, which the next step replays. ``state_slots``
    # are the first slot plus, near align-mode block boundaries, every draft
    # slot; ``log_slots`` the draft slots; ``num_replay`` is accepted - 1.
    state_slots: torch.Tensor | None = None
    log_slots: torch.Tensor | None = None
    num_replay: torch.Tensor | None = None


@dataclass
class DeepKloXGDNCheckpointPlan:
    """Two-pass DeepKLOX prefill around the step's internal checkpoints.

    DeepKLOX's chunk_gated_delta_rule emits only end-of-sequence states, so
    pass 1 ends every checkpoint row at its checkpoint and pass 2 runs the
    rows' tails from those states. Token indices are local to the prefill
    rows; the plan holds no slots, so every GDN group shares it.
    """

    # Pass 1 covers the prefill tokens [0, num_pass1_tokens).
    num_pass1_tokens: int
    pass1_cu_seqlens: torch.Tensor
    # Prefill row each pass-1 sequence starts from, -1 (zeros) for a tail that
    # pass 2 reruns; None when the pass-1 sequences are the prefill rows.
    pass1_initial_rows: torch.Tensor | None
    pass2_cu_seqlens: torch.Tensor
    # The pass-1 sequence that ends at each tail's checkpoint.
    pass2_initial_rows: torch.Tensor
    # The tails' prefill tokens; None when they are [num_pass1_tokens, end).
    pass2_token_indices: torch.Tensor | None
    # Per final state (pass-1 sequences, then pass-2 ones), its slot's index
    # into cat(prefill state slots, prefill checkpoint slots, null_slot).
    final_slot_sources: torch.Tensor
    null_slot: torch.Tensor
    # The checkpoint metadata row of prefill row 0.
    checkpoint_row_offset: int


def build_deepklox_gdn_checkpoint_plan(
    checkpoint: MambaPrefillCheckpointMetadata,
    num_prefill_rows: int,
    device: torch.device,
) -> DeepKloXGDNCheckpointPlan | None:
    """Lay out the two DeepKLOX passes; None if no prefill row checkpoints."""
    assert checkpoint.offsets is not None and checkpoint.query_lens is not None
    # The prefill rows are the trailing checkpoint rows.
    row_offset = len(checkpoint.offsets) - num_prefill_rows
    offsets = checkpoint.offsets[row_offset:]
    starts = [0, *np.cumsum(checkpoint.query_lens[row_offset:]).tolist()]
    checkpoint_rows = [row for row, offset in enumerate(offsets) if offset > 0]
    if not checkpoint_rows:
        return None
    last = checkpoint_rows[-1]
    # A tail that ends the prefill tokens runs in pass 2 only.
    trailing = starts[last + 1] == starts[-1]
    num_pass1_tokens = starts[last] + offsets[last] if trailing else starts[-1]
    null_source = 2 * num_prefill_rows
    pass1_cu = [0]
    pass1_rows: list[int] = []
    slot_sources: list[int] = []
    head_seqs: list[int] = []
    for row, offset in enumerate(offsets):
        end = min(starts[row + 1], num_pass1_tokens)
        if offset == 0:
            pass1_cu.append(end)
            pass1_rows.append(row)
            slot_sources.append(row)
            continue
        head_seqs.append(len(pass1_rows))
        pass1_cu.append(starts[row] + offset)
        pass1_rows.append(row)
        slot_sources.append(num_prefill_rows + row)
        if row != last or not trailing:
            pass1_cu.append(end)
            pass1_rows.append(-1)
            slot_sources.append(null_source)
    tails = [(starts[row] + offsets[row], starts[row + 1]) for row in checkpoint_rows]
    slot_sources.extend(checkpoint_rows)
    parts: list[list[int] | np.ndarray] = [
        pass1_cu,
        [0, *np.cumsum([end - start for start, end in tails]).tolist()],
        head_seqs,
        slot_sources,
        [NULL_BLOCK_ID],
    ]
    has_extra_seqs = len(pass1_rows) != num_prefill_rows
    if has_extra_seqs:
        parts.append(pass1_rows)
    contiguous_tails = trailing and len(checkpoint_rows) == 1
    if not contiguous_tails:
        parts.append(np.concatenate([np.arange(start, end) for start, end in tails]))
    packed = async_tensor_h2d(
        np.concatenate([np.asarray(part, dtype=np.int64) for part in parts]),
        device,
        torch.int64,
    )
    views = list(packed.split([len(part) for part in parts]))
    pass1_cu_seqlens, pass2_cu_seqlens, pass2_initial_rows, slots, null_slot = views[:5]
    rest = iter(views[5:])
    return DeepKloXGDNCheckpointPlan(
        num_pass1_tokens=num_pass1_tokens,
        pass1_cu_seqlens=pass1_cu_seqlens,
        pass1_initial_rows=next(rest) if has_extra_seqs else None,
        pass2_cu_seqlens=pass2_cu_seqlens,
        pass2_initial_rows=pass2_initial_rows,
        pass2_token_indices=None if contiguous_tails else next(rest),
        final_slot_sources=slots,
        null_slot=null_slot,
        checkpoint_row_offset=row_offset,
    )


@dataclass
class XPUGDNAttentionMetadata(GDNAttentionMetadata):
    deepklox_spec: DeepKloXGDNSpecMetadata | None = None
    # Set instead of deepklox_spec when a group reused another group's build:
    # the slots are derived on first eager use.
    deepklox_spec_pending: bool = False
    # Replay-log verify slots: None (off), 0 (no block-boundary checkpoints) or
    # the align-mode mamba block size.
    deepklox_replay: int | None = None
    deepklox_checkpoint_plan: DeepKloXGDNCheckpointPlan | None = None
    seq_lens: torch.Tensor | None = None


def build_deepklox_gdn_spec_metadata(
    metadata: GDNAttentionMetadata,
    num_rows: int,
    out: DeepKloXGDNSpecMetadata | None = None,
    replay: int | None = None,
    seq_lens: torch.Tensor | None = None,
) -> DeepKloXGDNSpecMetadata:
    """Build the DeepKLOX slot metadata from the first `num_rows` requests.

    Args:
        metadata: GDN metadata with spec decodes.
        num_rows: Requests to cover, including FULL-graph padding rows.
        out: Persistent buffers with at least `num_rows` rows. The result
            then views them, so captured graphs see the new values.
        replay: Also build the replay-log verify slots: 0 without block
            boundaries, else the align-mode mamba block size, where the steps
            within `2 * width` tokens of a block boundary also checkpoint
            every token, because vLLM's prefix-cache copies read those states
            (and reset the accepted count, so nothing is replayed after them).
        seq_lens: Per-request sequence lengths for align-mode boundary checks.

    """
    assert metadata.spec_state_indices_tensor is not None
    assert metadata.num_accepted_tokens is not None
    assert metadata.spec_query_start_loc is not None
    assert metadata.spec_token_indx is not None
    state_indices = metadata.spec_state_indices_tensor[:num_rows]
    accepted = metadata.num_accepted_tokens[:num_rows].to(torch.int64)
    slots = torch.where(state_indices > 0, state_indices, -1).to(torch.int32)
    num_slots = slots.size(1)
    read_slots = slots.gather(
        1, (accepted - 1).clamp(0, num_slots - 1).unsqueeze(1)
    ).squeeze(1)
    read_slots = torch.where(
        (accepted >= 1) & (accepted <= num_slots) & (slots[:, 0] > 0),
        read_slots,
        -1,
    )
    spec_only = metadata.num_prefills == 0 and metadata.num_decodes == 0
    query_start_loc = metadata.spec_query_start_loc[: num_rows + 1].to(torch.int32)
    # The DeepKLOX speculative conv rewrites the window of every listed slot:
    # it does not skip negative slots (it writes the slot before the pool) or
    # zero-length rows. Rows without a live state convolve into the reserved
    # null slot instead, whose contents nothing reads.
    has_tokens = query_start_loc[1:] > query_start_loc[:-1]
    active = slots[:, 0] > 0
    replay_slots: dict[str, torch.Tensor] = {}
    if replay is None:
        conv_live = read_slots > 0
    else:
        # The verify resumes from the first slot, whatever was accepted.
        conv_live = active
        drafts = slots[:, 1:]
        state_drafts = torch.full_like(drafts, -1)
        if replay:
            resolved_seq_lens = (
                seq_lens
                if seq_lens is not None
                else getattr(metadata, "seq_lens", None)
            )
            assert resolved_seq_lens is not None
            if not spec_only and not metadata.is_spec_prefix_contiguous:
                assert metadata.spec_sequence_masks_cpu is not None
                rows = metadata.spec_sequence_masks_cpu.nonzero().squeeze(1)
                resolved_seq_lens = resolved_seq_lens.index_select(
                    0, rows.to(resolved_seq_lens.device, non_blocking=True)
                )
            # FULL-graph padding rows hold no state and checkpoint nothing.
            lens = torch.zeros(
                num_rows, dtype=resolved_seq_lens.dtype, device=slots.device
            )
            lens[: min(num_rows, resolved_seq_lens.numel())] = resolved_seq_lens[
                :num_rows
            ]
            computed = lens - (query_start_loc[1:] - query_start_loc[:-1])
            boundary = (computed // replay + 1) * replay
            checkpoint = (boundary <= computed + 2 * num_slots) & active
            state_drafts = torch.where(checkpoint.unsqueeze(1), drafts, -1)
        replay_slots = {
            "state_slots": torch.cat(
                (torch.where(active, slots[:, 0], -1).unsqueeze(1), state_drafts),
                dim=1,
            ),
            "log_slots": torch.where(active.unsqueeze(1), drafts, -1),
            "num_replay": (accepted - 1).clamp(0, num_slots - 1).to(torch.int32),
        }
    conv_state_indices = torch.where(conv_live & has_tokens, slots[:, 0], NULL_BLOCK_ID)

    def place(name: str, src: torch.Tensor) -> torch.Tensor:
        if out is None:
            return src.contiguous()
        view = getattr(out, name)[: src.size(0)]
        view.copy_(src, non_blocking=True)
        return view

    return DeepKloXGDNSpecMetadata(
        num_tokens=metadata.spec_token_indx.numel(),
        token_indices=(
            None
            if spec_only or metadata.is_spec_prefix_contiguous
            else place("token_indices", metadata.spec_token_indx.to(torch.int64))
        ),
        slots=place("slots", slots),
        read_slots=place("read_slots", read_slots),
        conv_state_indices=place("conv_state_indices", conv_state_indices),
        num_accepted_tokens=place("num_accepted_tokens", accepted.to(torch.int32)),
        query_start_loc=place("query_start_loc", query_start_loc),
        **{name: place(name, value) for name, value in replay_slots.items()},
    )


def deepklox_spec_metadata(metadata) -> DeepKloXGDNSpecMetadata | None:
    """Return the step's DeepKLOX slot metadata, building it if deferred."""
    spec = getattr(metadata, "deepklox_spec", None)
    if spec is None and getattr(metadata, "deepklox_spec_pending", False):
        spec = build_deepklox_gdn_spec_metadata(
            metadata,
            metadata.num_spec_decodes,
            replay=getattr(metadata, "deepklox_replay", None),
        )
        metadata.deepklox_spec = spec
        metadata.deepklox_spec_pending = False
    return spec


class XPUGDNAttentionMetadataBuilder(GDNAttentionMetadataBuilder):
    """Build DeepKLOX spec-decode and checkpoint metadata once per step."""

    def __init__(
        self,
        kv_cache_spec: MambaSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        from vllm._xpu_ops import (
            _DEEPKLOX_AVAILABLE,
            _DEEPKLOX_GDN_CHECKPOINT_ALIGNMENT,
        )

        self._deepklox_available = (
            _DEEPKLOX_AVAILABLE and self.gdn_prefill_backend == "sycl"
        )
        self.use_deepklox_spec = self._deepklox_available and self.use_spec_decode
        self.supports_update_block_table = (
            type(self) is XPUGDNAttentionMetadataBuilder and not self.use_deepklox_spec
        )
        if self.supports_update_block_table:
            # Opts into MRV2's aligned-index precompute.
            self.mamba_aligned_state_indices: torch.Tensor | None = None

        # DeepKLOX's GDN prefill writes checkpoints in FlashInfer's layout.
        checkpoint_alignment = self.checkpoint_alignment
        if (
            self._deepklox_available
            and _DEEPKLOX_GDN_CHECKPOINT_ALIGNMENT is not None
            and checkpoint_alignment is not None
            and checkpoint_alignment % _DEEPKLOX_GDN_CHECKPOINT_ALIGNMENT == 0
        ):
            self.plan_flashinfer_checkpoints = True
        self.deepklox_replay: int | None = None
        if not self.use_deepklox_spec:
            return
        cache_config = vllm_config.cache_config
        self.deepklox_replay = (
            kv_cache_spec.block_size if cache_config.enable_prefix_caching else 0
        )
        max_bs = self.decode_cudagraph_max_bs

        def buffer(*shape: int, dtype: torch.dtype = torch.int32) -> torch.Tensor:
            return torch.empty(shape, dtype=dtype, device=device)

        self.deepklox_spec_buffers = DeepKloXGDNSpecMetadata(
            num_tokens=0,
            token_indices=buffer(max_bs * (self.num_spec + 1), dtype=torch.int64),
            slots=buffer(max_bs, self.num_spec + 1),
            read_slots=buffer(max_bs),
            conv_state_indices=buffer(max_bs),
            num_accepted_tokens=buffer(max_bs),
            query_start_loc=buffer(max_bs + 1),
        )
        if self.deepklox_replay is not None:
            buffers = self.deepklox_spec_buffers
            buffers.state_slots = buffer(max_bs, self.num_spec + 1)
            buffers.log_slots = buffer(max_bs, self.num_spec)
            buffers.num_replay = buffer(max_bs)

    def build(  # type: ignore[override]
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        fast_build: bool = False,
    ) -> GDNAttentionMetadata:
        metadata = super().build(
            common_prefix_len,
            common_attn_metadata,
            num_accepted_tokens,
            num_decode_draft_tokens_cpu,
            fast_build,
        )
        checkpoint_plan = None
        # The two passes stand in when DeepKLOX cannot store checkpoints in
        # FlashInfer's layout or when skipped slots require checkpoint_state_indices.
        if (
            self._deepklox_available
            and metadata.checkpoint is not None
            and (
                metadata.flashinfer_checkpoint_plan is None
                or metadata.flashinfer_checkpoint_plan.slots is not None
            )
        ):
            assert metadata.prefill_query_start_loc is not None
            checkpoint_plan = build_deepklox_gdn_checkpoint_plan(
                metadata.checkpoint,
                metadata.prefill_query_start_loc.numel() - 1,
                metadata.prefill_query_start_loc.device,
            )
        if not self.use_deepklox_spec or metadata.num_spec_decodes == 0:
            if checkpoint_plan is None:
                return metadata
            return XPUGDNAttentionMetadata(
                **{f.name: getattr(metadata, f.name) for f in fields(metadata)},
                deepklox_checkpoint_plan=checkpoint_plan,
            )
        uses_graph_buffers = self._stage_spec_decode(
            metadata.num_prefills,
            metadata.num_decodes,
            metadata.num_spec_decodes,
            metadata.num_spec_decode_tokens,
        )
        assert metadata.spec_state_indices_tensor is not None
        num_rows = (
            metadata.spec_state_indices_tensor.size(0)
            if uses_graph_buffers
            else metadata.num_spec_decodes
        )
        deepklox_spec = build_deepklox_gdn_spec_metadata(
            metadata,
            num_rows,
            out=self.deepklox_spec_buffers if uses_graph_buffers else None,
            replay=self.deepklox_replay,
            seq_lens=common_attn_metadata.seq_lens,
        )
        return XPUGDNAttentionMetadata(
            **{f.name: getattr(metadata, f.name) for f in fields(metadata)},
            deepklox_spec=deepklox_spec,
            deepklox_replay=self.deepklox_replay,
            deepklox_checkpoint_plan=checkpoint_plan,
            seq_lens=common_attn_metadata.seq_lens,
        )
