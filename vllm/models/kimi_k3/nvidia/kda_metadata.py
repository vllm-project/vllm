# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3 specialization of GDN attention metadata.

The request classification and cudagraph staging intentionally mirror
`GDNAttentionMetadataBuilder`. Kimi-K3 builds the metadata required by its
prefill KDA kernel internally, so this builder omits the shared FLA chunk
metadata construction.

For Kimi-K3 speculative decoding, `--use-replayssm` selects the simplified
RecoverSSM path implemented here instead of the Mamba2 ReplaySSM kernel.
"""

from dataclasses import dataclass, field
from functools import cache
from typing import TYPE_CHECKING

import numpy as np
import torch

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import AttentionCGSupport, CommonAttentionMetadata
from vllm.v1.attention.backends.gdn_attn import (
    GDNAttentionBackend,
    GDNAttentionMetadata,
    GDNAttentionMetadataBuilder,
    build_flashinfer_kda_checkpoint_plan,
)
from vllm.v1.attention.backends.recoverssm_metadata import (
    RecoverSSMMetadata,
    RecoverSSMPostprocessMetadata,
)
from vllm.v1.attention.backends.utils import (
    NULL_BLOCK_ID,
    compute_causal_conv1d_metadata,
    split_decodes_and_prefills,
)
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.worker.gpu.input_batch import np1_claim

if TYPE_CHECKING:
    from vllm.models.kimi_k3.nvidia.ops.recoverssm import (
        KDARecoverSSMCommitContext,
    )

logger = init_logger(__name__)


@cache
def _metadata_launch_pdl() -> bool:
    return current_platform.is_arch_support_pdl()


@cache
def flashinfer_persistent_kda_available() -> bool:
    """Whether FlashInfer's persistent KDA prefill kernel can be imported."""
    try:
        from flashinfer.cute_dsl.availability import is_cute_dsl_experimental_available
        from flashinfer.kda_kernels.persistent import forward  # noqa: F401
    except (ImportError, RuntimeError):
        return False
    return is_cute_dsl_experimental_available()


def build_flashinfer_kda_persistent_plan(
    query_start_loc_cpu: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_heads: int,
    device: torch.device,
) -> tuple | None:
    """Launch schedule for FlashInfer's persistent KDA prefill kernel.

    FlashInfer's own entry point copies the offsets to the host on every call
    and then searches for a schedule that splits chains across CTAs. Here
    every (sequence, head) chain runs whole. Longest sequences first, a
    sequence's chains go to the least loaded of at most SM-count CTAs; the
    schedule is built from host offsets once per step and sent to the device
    in one non-blocking copy. Returns None when the batch does not have more
    tokens than sequences.
    """
    from flashinfer.kda_kernels.persistent import forward as fi_persistent

    lens = np.diff(query_start_loc_cpu.numpy()).astype(np.int64)
    num_seqs = len(lens)
    if num_seqs == 0 or lens.min() < 1 or lens.sum() <= num_seqs:
        return None
    chunk = fi_persistent.C_TOK
    num_chains = num_seqs * num_heads
    num_ctas = min(num_chains, fi_persistent._sm_count(device))
    cost = (lens + chunk - 1) // chunk + fi_persistent.PIECE_OVERHEAD
    loads = np.zeros(num_ctas, dtype=np.int64)
    cta_of = np.empty(num_chains, dtype=np.int64)
    rank = np.empty(num_chains, dtype=np.int64)
    assigned = 0
    for seq in np.argsort(-lens, kind="stable"):
        for head0 in range(0, num_heads, num_ctas):
            heads = np.arange(head0, min(head0 + num_ctas, num_heads))
            if len(heads) < num_ctas:
                ctas = np.argpartition(loads, len(heads) - 1)[: len(heads)]
            else:
                ctas = np.arange(num_ctas)
            chains = seq * num_heads + heads
            cta_of[chains] = ctas
            rank[chains] = np.arange(assigned, assigned + len(heads))
            assigned += len(heads)
            loads[ctas] += cost[seq]
    chains = np.lexsort((rank, cta_of))
    slot_offsets = np.searchsorted(cta_of[chains], np.arange(num_ctas + 1))
    n = num_chains
    host = np.empty(num_ctas + 1 + 5 * n, dtype=np.int32)
    host[: num_ctas + 1] = slot_offsets
    body = host[num_ctas + 1 :].reshape(5, n)
    body[0] = chains
    body[1] = 0
    body[2] = lens[chains // num_heads]
    body[3:] = -1
    sched = torch.from_numpy(host).pin_memory().to(device, non_blocking=True)
    soff = sched[: num_ctas + 1]
    schain, spt0, sptn, ssrc, sdst = sched[num_ctas + 1 :].view(5, n).unbind(0)
    # No chain is split, so the handoff buffers are never read.
    mid = torch.empty(1, 128, 128, dtype=torch.float32, device=device)
    flags = torch.zeros(1, dtype=torch.int32, device=device)
    return (
        query_start_loc,
        soff,
        schain,
        spt0,
        sptn,
        ssrc,
        sdst,
        num_ctas,
        mid,
        flags,
        False,
        bool((lens % chunk == 0).all()),
    )


@triton.jit(do_not_specialize=["num_spec_decodes", "batch_size"])
def _stage_spec_decode_metadata_kernel(
    state_indices_ptr,
    query_start_loc_ptr,
    num_accepted_tokens_ptr,
    staged_state_indices_ptr,
    staged_query_start_loc_ptr,
    staged_num_accepted_tokens_ptr,
    state_indices_stride_0: tl.constexpr,
    state_indices_stride_1: tl.constexpr,
    staged_state_indices_stride_0: tl.constexpr,
    staged_state_indices_stride_1: tl.constexpr,
    num_spec_decodes,
    batch_size,
    NUM_STATE_SLOTS: tl.constexpr,
    BLOCK_STATE_SLOTS: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    real_request = rows < num_spec_decodes

    state_slots = tl.arange(0, BLOCK_STATE_SLOTS)
    valid_state_slot = state_slots < NUM_STATE_SLOTS
    state_indices = tl.load(
        state_indices_ptr
        + rows[:, None] * state_indices_stride_0
        + state_slots[None, :] * state_indices_stride_1,
        mask=real_request[:, None] & valid_state_slot[None, :],
        other=NULL_STATE_ID,
    )
    tl.store(
        staged_state_indices_ptr
        + rows[:, None] * staged_state_indices_stride_0
        + state_slots[None, :] * staged_state_indices_stride_1,
        state_indices,
        mask=(rows < batch_size)[:, None] & valid_state_slot[None, :],
    )

    query_row = tl.minimum(rows, num_spec_decodes)
    query_start_loc = tl.load(
        query_start_loc_ptr + query_row,
        mask=rows <= batch_size,
    )
    tl.store(
        staged_query_start_loc_ptr + rows,
        query_start_loc,
        mask=rows <= batch_size,
    )

    num_accepted_tokens = tl.load(
        num_accepted_tokens_ptr + rows,
        mask=real_request,
        other=1,
    )
    tl.store(
        staged_num_accepted_tokens_ptr + rows,
        num_accepted_tokens,
        mask=rows < batch_size,
    )


def stage_spec_decode_metadata(
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    staged_state_indices: torch.Tensor,
    staged_query_start_loc: torch.Tensor,
    staged_num_accepted_tokens: torch.Tensor,
    *,
    num_spec_decodes: int,
) -> None:
    """Stage speculative-decode metadata into CUDA-graph buffers."""
    assert state_indices.device.type == current_platform.device_type
    assert state_indices.ndim == 2
    batch_size, num_state_slots = staged_state_indices.shape
    if np1_claim(
        ("stage", staged_state_indices.data_ptr()),
        num_spec_decodes,
        batch_size,
        state_indices.data_ptr(),
        state_indices.stride(0),
        state_indices.stride(1),
        query_start_loc.data_ptr(),
        num_accepted_tokens.data_ptr(),
        staged_query_start_loc.data_ptr(),
        staged_num_accepted_tokens.data_ptr(),
        num_state_slots,
    ):
        return  # K31_NP1 staged them.
    BLOCK_ROWS = 32
    grid = (triton.cdiv(batch_size + 1, BLOCK_ROWS),)
    _stage_spec_decode_metadata_kernel[grid](
        state_indices,
        query_start_loc,
        num_accepted_tokens,
        staged_state_indices,
        staged_query_start_loc,
        staged_num_accepted_tokens,
        state_indices.stride(0),
        state_indices.stride(1),
        staged_state_indices.stride(0),
        staged_state_indices.stride(1),
        num_spec_decodes,
        batch_size,
        NUM_STATE_SLOTS=num_state_slots,
        BLOCK_STATE_SLOTS=triton.next_power_of_2(num_state_slots),
        NULL_STATE_ID=NULL_BLOCK_ID,
        BLOCK_ROWS=BLOCK_ROWS,
        num_warps=1,
        launch_pdl=_metadata_launch_pdl(),
    )


@dataclass(slots=True)
class KDARecoverSSMAlignMetadata:
    block_table: torch.Tensor
    num_computed_tokens: torch.Tensor
    block_size: int


@dataclass(slots=True)
class KDARecoverSSMCommitMetadata:
    state_indices: torch.Tensor
    query_start_loc: torch.Tensor
    request_indices: torch.Tensor | None
    align: KDARecoverSSMAlignMetadata | None


@dataclass
class KimiK3KDAMetadata(GDNAttentionMetadata, RecoverSSMMetadata):
    spec_token_start: int | None = None
    non_spec_token_start: int | None = None
    flashinfer_prefill_query_start_loc: torch.Tensor | None = None
    flashinfer_prefill_seq_order: torch.Tensor | None = None
    # FlashInfer persistent KDA prefill schedule, see
    # build_flashinfer_kda_persistent_plan.
    flashinfer_persistent_plan: tuple | None = None
    # (FIXUP rows, their sequence index) when the step runs the prefill conv in
    # the in_proj GEMM epilogue (VLLM_KIMI_K3_PREFILL_KDA_CONV_IN_PROJ).
    conv_in_proj_fixup: tuple | None = None
    recoverssm_commit: KDARecoverSSMCommitMetadata | None = None
    recoverssm_context: "KDARecoverSSMCommitContext | None" = field(
        default=None, repr=False, compare=False
    )

    def commit_recoverssm_state(
        self, num_accepted_tokens: torch.Tensor
    ) -> RecoverSSMPostprocessMetadata | None:
        commit = self.recoverssm_commit
        if commit is None:
            return None
        context = self.recoverssm_context
        assert context is not None
        align = commit.align
        context.commit(
            num_accepted_tokens,
            commit.state_indices[: self.num_spec_decodes, 0],
            commit.query_start_loc[: self.num_spec_decodes + 1],
            request_indices=commit.request_indices,
            block_table=align.block_table if align is not None else None,
            num_computed_tokens=(
                align.num_computed_tokens if align is not None else None
            ),
            mamba_block_size=align.block_size if align is not None else None,
        )
        if align is None:
            return None
        return RecoverSSMPostprocessMetadata(
            num_spec_decodes=self.num_spec_decodes,
            request_indices=commit.request_indices,
            block_table=align.block_table,
            num_computed_tokens=align.num_computed_tokens,
            block_size=align.block_size,
        )


class KimiK3KDAMetadataBuilder(GDNAttentionMetadataBuilder):
    # Overrides GDN's UNIFORM_BATCH: adaptive verification requires ALWAYS from every
    # builder, and KDA reads per-request offsets off device within a fixed k+1 window,
    # so one k+1 graph replays any 1..k+1 mix.
    _cudagraph_support = AttentionCGSupport.ALWAYS
    mamba_aligned_state_indices: torch.Tensor | None = None
    # Set by the specialized decode's deferred RecoverSSM (recoverssm/state.py).
    recoverssm_pending: torch.Tensor | None
    recoverssm_request_slots: torch.Tensor | None
    recoverssm_record_rows: torch.Tensor

    def __init__(
        self,
        kv_cache_spec: MambaSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        additional_config = vllm_config.additional_config
        self.use_flashinfer_prefill = (
            isinstance(additional_config, dict)
            and additional_config.get("kda_prefill_backend") == "flashinfer"
        )
        # FlashInfer's FP32-state KDA prefill (opt-in under FlashKDA) also takes
        # int64 offsets; build them once per step rather than per layer.
        self.build_int64_prefill_offsets = (
            self.use_flashinfer_prefill or envs.VLLM_KIMI_K3_FLASHINFER_FP32_KDA_PREFILL
        )
        self.kda_num_heads = kv_cache_spec.shapes[1][0]
        self.build_persistent_plan = (
            envs.VLLM_KIMI_K3_FLASHINFER_FP32_KDA_PREFILL
            and current_platform.is_device_capability_family(100)
            and self.kda_num_heads % 8 == 0
            and flashinfer_persistent_kda_available()
        )
        self.conv_in_proj = (
            envs.VLLM_KIMI_K3_PREFILL_KDA_CONV_IN_PROJ and self.build_persistent_plan
        )
        if self.conv_in_proj:
            from vllm.models.kimi_k3.nvidia.ops import k31_r2

            # The step-flag buffer must exist before any graph capture.
            k31_r2.flags_buffer(
                device, vllm_config.scheduler_config.max_num_batched_tokens + 1024
            )
        self.use_recoverssm = vllm_config.cache_config.use_kda_recoverssm
        self.spec_state_slots = 1 if self.use_recoverssm else self.num_spec + 1
        # DUMMY-FIX (K31_KDA_SPEC_SLOT_PAD, default 1; the reference tree
        # f696ff3aa6): with prefix caching the state indices are the precomputed
        # aligned table, one row per request with 1 + num_speculative_blocks
        # contiguous slots. With fewer slots than the spec-decode path addresses
        # (VLLM_K31_P_SPEC0 drops the per-draft scratch blocks: 1 slot vs
        # num_spec + 1), slot j of row r would alias row r + j: the staging kernel
        # and fused_recurrent_kda address slot j at row * stride(0) + j. A
        # spec-shaped step (on a P_SPEC0 pool only the DP-lockstep dummy, uniform
        # 1 + num_spec rows) would then read and write the KDA state blocks of
        # other requests. Pad the spec view to num_spec + 1 slots with the null
        # block instead; real rows (one token) only address slot 0, so this is
        # bitwise-neutral. Inert unless the pool has fewer slots.
        self._k31_spec_pad_buf: torch.Tensor | None = None
        if (
            __import__("os").environ.get("K31_KDA_SPEC_SLOT_PAD", "1") != "0"
            and self.use_spec_decode
            and vllm_config.cache_config.enable_prefix_caching
            and 1 + self.num_speculative_blocks < self.spec_state_slots
        ):
            self._k31_spec_pad_buf = torch.full(
                (vllm_config.scheduler_config.max_num_seqs, self.spec_state_slots),
                NULL_BLOCK_ID,
                dtype=torch.int32,
                device=device,
            )
            logger.info_once(
                "K31_KDA_SPEC_SLOT_PAD: aligned KDA state rows carry %d slot(s), "
                "the spec-decode path addresses %d: padding the spec view with "
                "the null block",
                1 + self.num_speculative_blocks,
                self.spec_state_slots,
            )
        self.recoverssm_num_accepted_tokens: torch.Tensor | None = None
        self.recoverssm_context: KDARecoverSSMCommitContext | None = None
        if self.use_recoverssm:
            max_num_reqs = vllm_config.scheduler_config.max_num_seqs
            self.spec_state_indices_tensor = torch.empty(
                (max_num_reqs, 1),
                dtype=torch.int32,
                device=device,
            )
            self.recoverssm_num_accepted_tokens = torch.ones(
                max_num_reqs,
                dtype=torch.int32,
                device=device,
            )

    def _get_recoverssm_context(self) -> "KDARecoverSSMCommitContext":
        context = self.recoverssm_context
        if context is not None:
            return context

        from vllm.models.kimi_k3.nvidia.ops.recoverssm import (
            KDARecoverSSMCommitContext,
        )

        forward_context = self.vllm_config.compilation_config.static_forward_context
        layers = [forward_context[layer_name] for layer_name in self.layer_names]
        context = KDARecoverSSMCommitContext.create(
            layers,
            spec_query_len=1 + self.vllm_config.num_speculative_tokens,
            max_num_reqs=self.vllm_config.scheduler_config.max_num_seqs,
            backend=layers[0].recoverssm_backend,
        )
        self.recoverssm_context = context
        return context

    def build(  # type: ignore[override]
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        fast_build: bool = False,
    ) -> KimiK3KDAMetadata:
        m = common_attn_metadata
        query_start_loc = m.query_start_loc
        query_start_loc_cpu = m.query_start_loc_cpu
        assert isinstance(self.kv_cache_spec, MambaSpec)
        # Equivalent PyTorch path with prefix caching:
        #   start = ((seq_lens - 1) // block_size).clamp_(min=0)
        #   offsets = torch.arange(1 + num_speculative_blocks, dtype=torch.int32)
        #   indices = (start[:, None] + offsets).to(torch.int64)
        #   block_table_tensor = torch.gather(block_table, 1, indices)
        if self.vllm_config.cache_config.enable_prefix_caching:
            assert self.mamba_aligned_state_indices is not None, (
                "Aligned Mamba state indices must be precomputed"
            )
            block_table_tensor = self.mamba_aligned_state_indices[: m.num_reqs]
        else:
            block_table_tensor = m.block_table_tensor

        if not self.use_spec_decode or num_decode_draft_tokens_cpu is None:
            spec_sequence_masks_cpu = None
            num_spec_decodes = 0
            active_non_spec_mask_cpu = None
        else:
            spec_sequence_masks_cpu = num_decode_draft_tokens_cpu >= 0
            active_non_spec_mask_cpu = None
            if self.use_recoverssm:
                assert m.is_prefilling is not None
                assert m.is_prefilling.device.type == "cpu"
                active_decode_mask_cpu = (~m.is_prefilling) & (
                    query_start_loc_cpu.diff() > 0
                )
                spec_sequence_masks_cpu |= active_decode_mask_cpu
                # A row wider than RecoverSSM's num_spec+1 activation capacity is
                # not a verify; route it to the non-spec path instead of tripping
                # the capacity check below. Real rows never are (V2 marks them
                # draft -1), but PIECEWISE capture dummies past
                # max_num_seqs * (num_spec+1) tokens and adaptive's cost-table
                # profiler rows are, and neither is prefilling.
                spec_sequence_masks_cpu &= (
                    query_start_loc_cpu.diff() <= self.num_spec + 1
                )
            # A batch whose rows all drafted nothing still has to run the
            # speculative path: that is the only path that applies each row's
            # accepted-token offset to the recurrent state.
            num_spec_decodes = spec_sequence_masks_cpu.sum().item()
            if num_spec_decodes == 0:
                spec_sequence_masks_cpu = None

        spec_request_indices = None
        spec_token_start = None
        non_spec_token_start = None
        if num_spec_decodes == 0:
            # V2 already excludes prefills from full decode graphs via has_prefill.
            # Classify first chunks as prefills to mask recycled state;
            # resumed one-token chunks can still use the decode kernels.
            assert m.seq_lens_cpu_upper_bound is not None
            query_lens_cpu = query_start_loc_cpu.diff()
            no_prior_state = (query_lens_cpu > 0) & (
                m.seq_lens_cpu_upper_bound <= query_lens_cpu
            )
            # Capture batches also have seq_len == query_len, but are not prefills.
            if m.is_prefilling is not None:
                no_prior_state &= m.is_prefilling
            else:
                no_prior_state = torch.zeros_like(no_prior_state)
            num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
                split_decodes_and_prefills(
                    m.replace(is_prefilling=no_prior_state),
                    decode_threshold=1,
                    treat_short_extends_as_decodes=False,
                )
            )
            # Exclude trailing padding from both prefill counts.
            if num_prefills:
                num_prefills -= int((query_lens_cpu[num_decodes:] == 0).sum())
                num_prefill_tokens = (
                    int(query_start_loc_cpu[num_decodes + num_prefills])
                    - num_decode_tokens
                )
            num_spec_decode_tokens = 0
            spec_token_indx = None
            non_spec_token_indx = None
            spec_state_indices_tensor = None
            non_spec_state_indices_tensor = block_table_tensor[:, 0]
            spec_query_start_loc = None
            non_spec_query_start_loc = query_start_loc
            non_spec_query_start_loc_cpu = query_start_loc_cpu
            num_accepted_tokens = None
        else:
            assert spec_sequence_masks_cpu is not None
            assert num_accepted_tokens is not None
            if self._k31_spec_pad_buf is not None:
                # DUMMY-FIX: no aliasing spec slots (see __init__).
                # Only this branch reads slots past 0; its non-spec rows read
                # column 0, which keeps the same values.
                n_rows, n_slots = block_table_tensor.shape
                pad = self._k31_spec_pad_buf
                assert n_rows <= pad.shape[0] and n_slots < pad.shape[1]
                pad[:n_rows, :n_slots].copy_(block_table_tensor, non_blocking=True)
                block_table_tensor = pad[:n_rows]
            num_query_tokens = query_start_loc_cpu[-1].item()
            if (
                self.use_recoverssm
                and num_spec_decodes == m.num_reqs
                and spec_sequence_masks_cpu.shape == (num_spec_decodes,)
                and query_start_loc_cpu.shape == (num_spec_decodes + 1,)
            ):
                # The RecoverSSM mask already excludes over-capacity rows.
                # Every row passed, so there are no non-spec rows to gather.
                num_prefills = num_prefill_tokens = 0
                num_decodes = num_decode_tokens = 0
                num_non_spec_tokens = 0
            else:
                query_lens_cpu = query_start_loc_cpu.diff()
                if (
                    self.use_recoverssm
                    and torch.any(
                        query_lens_cpu[spec_sequence_masks_cpu] > self.num_spec + 1
                    ).item()
                ):
                    raise ValueError(
                        "KDA RecoverSSM speculative decode query length exceeds "
                        f"its activation capacity ({self.num_spec + 1})"
                    )

                # Exclude zero-length cudagraph padding from request-indexed
                # non-spec metadata.
                active_non_spec_mask_cpu = (~spec_sequence_masks_cpu) & (
                    query_lens_cpu > 0
                )
                non_spec_query_lens_cpu = query_lens_cpu[active_non_spec_mask_cpu]
                num_non_spec_requests = non_spec_query_lens_cpu.numel()
                num_non_spec_tokens = non_spec_query_lens_cpu.sum().item()

                # Query length alone cannot distinguish a true decode from a
                # one-token prefill chunk. Packed decode is safe only when every
                # active non-spec request is a true, one-token decode.
                assert m.is_prefilling is not None
                assert m.is_prefilling.device.type == "cpu"
                non_spec_is_prefilling = m.is_prefilling[active_non_spec_mask_cpu]
                use_prefill = torch.any(
                    non_spec_is_prefilling | (non_spec_query_lens_cpu != 1)
                ).item()
                if use_prefill:
                    num_prefills = num_non_spec_requests
                    num_prefill_tokens = num_non_spec_tokens
                    num_decodes = 0
                    num_decode_tokens = 0
                else:
                    num_prefills = 0
                    num_prefill_tokens = 0
                    num_decodes = num_non_spec_requests
                    num_decode_tokens = num_non_spec_tokens

            num_spec_decode_tokens = num_query_tokens - num_non_spec_tokens

            if num_prefills == 0 and num_decodes == 0:
                spec_token_indx = None
                non_spec_token_indx = None
                # Real requests precede trailing cudagraph padding.
                spec_state_indices_tensor = block_table_tensor[
                    :num_spec_decodes, : self.spec_state_slots
                ]
                non_spec_state_indices_tensor = None
                # Padding trails real requests, so this prefix already contains
                # the correct cumulative token counts.
                spec_query_start_loc = query_start_loc[: num_spec_decodes + 1]
                non_spec_query_start_loc = None
                non_spec_query_start_loc_cpu = None
                num_accepted_tokens = num_accepted_tokens[:num_spec_decodes]
            else:
                query_lens = query_start_loc.diff()
                spec_sequence_masks_gpu = async_tensor_h2d(
                    spec_sequence_masks_cpu, device=query_start_loc.device
                )
                if self.use_recoverssm:
                    spec_request_indices = async_tensor_h2d(
                        spec_sequence_masks_cpu.nonzero(as_tuple=True)[0],
                        dtype=torch.int32,
                        device=query_start_loc.device,
                    )
                spec_token_masks = torch.repeat_interleave(
                    spec_sequence_masks_gpu,
                    query_lens,
                    output_size=num_query_tokens,
                )
                # Stable partitioning preserves request-local token order in
                # both subgroup tensors.
                index = torch.argsort(spec_token_masks, stable=True)
                num_non_spec_tokens = num_prefill_tokens + num_decode_tokens
                non_spec_token_indx = index[:num_non_spec_tokens]
                spec_token_indx = index[num_non_spec_tokens:]

                active_spec_mask = spec_sequence_masks_cpu[query_lens_cpu > 0]
                # check if spec / non spec tokens are continuous
                if (active_spec_mask[1:] != active_spec_mask[:-1]).sum().item() == 1:
                    spec_first = active_spec_mask[0].item()
                    spec_token_start = 0 if spec_first else num_non_spec_tokens
                    non_spec_token_start = num_spec_decode_tokens if spec_first else 0

                # Native spec uses one state slot per step. RecoverSSM keeps
                # only the current checkpoint slot.
                spec_state_indices_tensor = block_table_tensor[
                    spec_sequence_masks_cpu, : self.spec_state_slots
                ]
                non_spec_state_indices_tensor = block_table_tensor[
                    active_non_spec_mask_cpu, 0
                ]

                spec_query_lens = query_lens[spec_sequence_masks_cpu]
                spec_query_start_loc = torch.zeros(
                    num_spec_decodes + 1,
                    dtype=torch.int32,
                    device=query_start_loc.device,
                )
                torch.cumsum(
                    spec_query_lens,
                    dim=0,
                    out=spec_query_start_loc[1:],
                )
                if num_prefills > 0:
                    non_spec_query_lens = query_lens[active_non_spec_mask_cpu]
                    non_spec_query_start_loc = torch.zeros(
                        non_spec_query_lens.size(0) + 1,
                        dtype=torch.int32,
                        device=query_start_loc.device,
                    )
                    torch.cumsum(
                        non_spec_query_lens,
                        dim=0,
                        out=non_spec_query_start_loc[1:],
                    )
                    non_spec_query_start_loc_cpu = torch.zeros(
                        non_spec_query_lens_cpu.size(0) + 1,
                        dtype=torch.int32,
                    )
                    torch.cumsum(
                        non_spec_query_lens_cpu,
                        dim=0,
                        out=non_spec_query_start_loc_cpu[1:],
                    )
                else:
                    # Packed decode consumes one row per request and does not
                    # use cumulative sequence lengths.
                    non_spec_query_start_loc = None
                    non_spec_query_start_loc_cpu = None

                num_accepted_tokens = num_accepted_tokens[spec_sequence_masks_cpu]

            if self.use_recoverssm:
                assert self.recoverssm_num_accepted_tokens is not None
                num_accepted_tokens = self.recoverssm_num_accepted_tokens[
                    :num_spec_decodes
                ]

        # Unlike the shared GDN layer, Kimi-K3's prefill KDA wrapper prepares
        # its own chunk indices. Only causal-convolution metadata is needed here.
        nums_dict, batch_ptr, token_chunk_offset_ptr = None, None, None
        if num_prefills > 0:
            has_initial_state = m.compute_num_computed_tokens() > 0
            if num_spec_decodes > 0:
                has_initial_state = has_initial_state[active_non_spec_mask_cpu]
                assert non_spec_query_start_loc_cpu is not None
            nums_dict, batch_ptr, token_chunk_offset_ptr = (
                compute_causal_conv1d_metadata(
                    non_spec_query_start_loc_cpu,
                    device=query_start_loc.device,
                )
            )
        else:
            has_initial_state = None

        # Prepare per-request tensors for cudagraph replay. num_actual_tokens
        # may be token-padded, while state/query/acceptance metadata is indexed
        # by request.
        batch_size = m.num_reqs
        if (
            self.use_full_cuda_graph
            and num_spec_decodes > 0
            and num_prefills == 0
            and num_decodes == 0
            and batch_size <= self.spec_state_indices_tensor.shape[0]
            and num_spec_decode_tokens <= self.decode_cudagraph_max_bs
        ):
            # Equivalent PyTorch staging:
            #   state[:N].copy_(state_src); state[N:].fill_(NULL_BLOCK_ID)
            #   qsl[:N + 1].copy_(qsl_src); qsl[N + 1:].fill_(qsl_src[-1])
            #   accepted[:N].copy_(accepted_src); accepted[N:].fill_(1)
            stage_spec_decode_metadata(
                state_indices=spec_state_indices_tensor,
                query_start_loc=spec_query_start_loc,
                num_accepted_tokens=num_accepted_tokens,
                staged_state_indices=self.spec_state_indices_tensor[:batch_size],
                staged_query_start_loc=self.spec_query_start_loc[: batch_size + 1],
                staged_num_accepted_tokens=self.num_accepted_tokens[:batch_size],
                num_spec_decodes=num_spec_decodes,
            )

            spec_state_indices_tensor = self.spec_state_indices_tensor[:batch_size]
            spec_query_start_loc = self.spec_query_start_loc[: batch_size + 1]
            num_accepted_tokens = self.num_accepted_tokens[:batch_size]

        if (
            self.use_full_cuda_graph
            and num_prefills == 0
            and num_spec_decodes == 0
            and num_decodes <= self.decode_cudagraph_max_bs
        ):
            self.non_spec_state_indices_tensor[:num_decodes].copy_(
                non_spec_state_indices_tensor, non_blocking=True
            )
            self.non_spec_state_indices_tensor[num_decodes:batch_size].fill_(
                NULL_BLOCK_ID
            )
            non_spec_state_indices_tensor = self.non_spec_state_indices_tensor[
                :batch_size
            ]

        recoverssm_commit = None
        if self.use_recoverssm and num_spec_decodes > 0:
            assert spec_state_indices_tensor is not None
            assert spec_query_start_loc is not None
            align = None
            if self.vllm_config.cache_config.enable_prefix_caching:
                align = KDARecoverSSMAlignMetadata(
                    block_table=m.block_table_tensor,
                    num_computed_tokens=m.compute_num_computed_tokens(),
                    block_size=self.kv_cache_spec.block_size,
                )
            recoverssm_commit = KDARecoverSSMCommitMetadata(
                state_indices=spec_state_indices_tensor,
                query_start_loc=spec_query_start_loc,
                request_indices=spec_request_indices,
                align=align,
            )

        flashinfer_prefill_query_start_loc = None
        flashinfer_prefill_seq_order = None
        if self.build_int64_prefill_offsets and num_prefills > 0:
            assert non_spec_query_start_loc is not None
            flashinfer_prefill_query_start_loc = non_spec_query_start_loc.to(
                torch.int64
            )
            num_non_spec_requests = non_spec_query_start_loc.shape[0] - 1
            num_non_spec_tokens = num_prefill_tokens + num_decode_tokens
            if (
                self.use_flashinfer_prefill
                and num_non_spec_tokens > num_non_spec_requests
            ):
                flashinfer_prefill_seq_order = torch.argsort(
                    flashinfer_prefill_query_start_loc.diff(), descending=True
                ).to(torch.int32)

        checkpoint = None
        if num_prefills > 0:
            request_rows = list(range(m.num_reqs))
            if active_non_spec_mask_cpu is not None:
                request_rows = active_non_spec_mask_cpu.nonzero().flatten().tolist()
            checkpoint = self.checkpoint_builder.build(m, request_rows)

        flashinfer_checkpoint_plan = (
            build_flashinfer_kda_checkpoint_plan(checkpoint, query_start_loc.device)
            if checkpoint is not None and self.plan_flashinfer_kda_checkpoints
            else None
        )

        flashinfer_persistent_plan = None
        if (
            self.build_persistent_plan
            and num_prefills > 0
            and checkpoint is None
            and non_spec_query_start_loc_cpu is not None
            and non_spec_query_start_loc is not None
        ):
            flashinfer_persistent_plan = build_flashinfer_kda_persistent_plan(
                non_spec_query_start_loc_cpu,
                non_spec_query_start_loc,
                self.kda_num_heads,
                self.device,
            )

        # Pure-prefill steps on the persistent route run the conv in the in_proj
        # GEMM epilogue; the gate lives in one device buffer read by every
        # layer's in_proj, so every other step clears it.
        conv_in_proj_fixup = None
        if self.conv_in_proj:
            from vllm.models.kimi_k3.nvidia.ops import k31_r2

            if (
                flashinfer_persistent_plan is not None
                and num_decodes == 0
                and num_spec_decodes == 0
                and non_spec_query_start_loc_cpu is not None
                and int(non_spec_query_start_loc_cpu[-1]) >= k31_r2.MIN_ROWS
            ):
                conv_in_proj_fixup = k31_r2.set_step(
                    non_spec_query_start_loc_cpu, self.device
                )
            else:
                k31_r2.clear_step(self.device)

        return KimiK3KDAMetadata(
            num_prefills=num_prefills,
            num_prefill_tokens=num_prefill_tokens,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            num_spec_decodes=num_spec_decodes,
            num_spec_decode_tokens=num_spec_decode_tokens,
            num_actual_tokens=m.num_actual_tokens,
            has_initial_state=has_initial_state,
            spec_query_start_loc=spec_query_start_loc,
            non_spec_query_start_loc=non_spec_query_start_loc,
            spec_state_indices_tensor=spec_state_indices_tensor,
            non_spec_state_indices_tensor=non_spec_state_indices_tensor,
            spec_sequence_masks=None,
            spec_token_indx=spec_token_indx,
            non_spec_token_indx=non_spec_token_indx,
            num_accepted_tokens=num_accepted_tokens,
            spec_token_start=spec_token_start,
            non_spec_token_start=non_spec_token_start,
            flashinfer_prefill_query_start_loc=flashinfer_prefill_query_start_loc,
            flashinfer_prefill_seq_order=flashinfer_prefill_seq_order,
            flashinfer_persistent_plan=flashinfer_persistent_plan,
            conv_in_proj_fixup=conv_in_proj_fixup,
            recoverssm_commit=recoverssm_commit,
            recoverssm_context=(
                self._get_recoverssm_context()
                if recoverssm_commit is not None
                else None
            ),
            nums_dict=nums_dict,
            batch_ptr=batch_ptr,
            token_chunk_offset_ptr=token_chunk_offset_ptr,
            checkpoint=checkpoint,
            flashinfer_checkpoint_plan=flashinfer_checkpoint_plan,
        )


class KimiK3KDAAttentionBackend(GDNAttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "KIMI_K3_KDA"

    @staticmethod
    def get_builder_cls() -> type[KimiK3KDAMetadataBuilder]:
        return KimiK3KDAMetadataBuilder

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        # Pure spec-decode reads its plan from DEVICE offsets, so CPU/device
        # mismatch is fine; the mixed branch still assumes CPU totals match.
        return True
