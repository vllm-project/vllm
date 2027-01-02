# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm Kimi-K3 specialization of GDN attention metadata.

The request classification and cudagraph staging intentionally mirror
`GDNAttentionMetadataBuilder`. Only the FLA chunk metadata is built
differently on device rather than on the host.
"""

from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING

import torch

from vllm.config import VllmConfig
from vllm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointMetadata,
)
from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import next_power_of_2
from vllm.utils.torch_utils import PIN_MEMORY, async_tensor_h2d
from vllm.v1.attention.backend import max_decode_query_len
from vllm.v1.attention.backends.gdn_attn import (
    GDNAttentionBackend,
    GDNAttentionMetadata,
    GDNAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.recoverssm_metadata import (
    RecoverSSMMetadata,
    RecoverSSMPostprocessMetadata,
)
from vllm.v1.attention.backends.utils import CommonAttentionMetadata
from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec

if TYPE_CHECKING:
    from vllm.models.kimi_k3.common.kda_recoverssm import (
        KDARecoverSSMCommitContext,
    )

_BLOCK_T = 256
_MIN_BLOCK_N = 128

# block_m of the fused prefill conv1d in kda.py; shared GDN builder prebuilds only 8
PREFILL_CONV_BLOCK_M = 128


@triton.jit(do_not_specialize=["N"])
def _chunk_metadata_kernel(
    cu_seqlens,
    chunk_indices,
    chunk_offsets,
    N,
    BT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    i_n = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    is_seq = offs_n < N
    bos = tl.load(cu_seqlens + offs_n, mask=is_seq, other=0).to(tl.int32)
    eos = tl.load(cu_seqlens + offs_n + 1, mask=is_seq, other=0).to(tl.int32)
    nt = tl.where(is_seq, tl.cdiv(eos - bos, BT), 0)

    base = tl.sum(tl.where(offs_n < i_n, nt, 0))
    num_chunks = tl.sum(tl.where(offs_n == i_n, nt, 0))

    tl.store(chunk_offsets + i_n, base)
    if i_n == 0:
        tl.store(chunk_offsets + N, tl.sum(nt))

    for t0 in range(0, num_chunks, BLOCK_T):
        offs_t = t0 + tl.arange(0, BLOCK_T)
        mask_t = offs_t < num_chunks
        row = (base + offs_t) * 2
        tl.store(chunk_indices + row, tl.full([BLOCK_T], i_n, tl.int32), mask=mask_t)
        tl.store(chunk_indices + row + 1, offs_t.to(tl.int32), mask=mask_t)


def prepare_chunk_metadata_device(
    cu_seqlens: torch.Tensor,
    cu_seqlens_cpu: torch.Tensor,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build FLA chunk metadata on device, with no host<->device transfer."""
    num_seqs = cu_seqlens_cpu.numel() - 1
    seq_lens = cu_seqlens_cpu[1:] - cu_seqlens_cpu[:-1]
    num_chunks = int(((seq_lens + chunk_size - 1) // chunk_size).sum())

    chunk_indices = torch.empty(
        num_chunks, 2, dtype=cu_seqlens.dtype, device=cu_seqlens.device
    )
    chunk_offsets = torch.empty(
        num_seqs + 1, dtype=torch.int64, device=cu_seqlens.device
    )
    _chunk_metadata_kernel[(num_seqs,)](
        cu_seqlens,
        chunk_indices,
        chunk_offsets,
        num_seqs,
        BT=chunk_size,
        BLOCK_N=max(_MIN_BLOCK_N, next_power_of_2(num_seqs + 1)),
        BLOCK_T=_BLOCK_T,
        num_warps=4,
    )
    return chunk_indices, chunk_offsets


def _to_device(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    if PIN_MEMORY:
        t = t.pin_memory()
    return t.to(device, non_blocking=True)


def build_conv1d_chunk_schedule(
    query_start_loc_cpu: torch.Tensor, block_m: int, device: torch.device
) -> dict[str, int | torch.Tensor]:
    """Host-built AITER conv1d chunk schedule: no D2H sync, own buffers."""
    assert query_start_loc_cpu.device.type == "cpu"
    nums = (-(-query_start_loc_cpu.diff() // block_m)).to(torch.int64)
    tot = int(nums.sum())
    batch_ptr = torch.repeat_interleave(
        torch.arange(nums.numel(), dtype=torch.int32), nums
    )
    starts = torch.repeat_interleave(nums.cumsum(0) - nums, nums)
    token_chunk_offset_ptr = (torch.arange(tot, dtype=torch.int64) - starts).to(
        torch.int32
    )
    return {
        "tot": tot,
        "batch_ptr": _to_device(batch_ptr, device),
        "token_chunk_offset_ptr": _to_device(token_chunk_offset_ptr, device),
    }


def _adaptive_verification_enabled(vllm_config: VllmConfig) -> bool:
    speculative_config = vllm_config.speculative_config
    return speculative_config is not None and bool(
        getattr(speculative_config, "enable_adaptive_verification", False)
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
class KimiK3ROCmKDAMetadata(GDNAttentionMetadata, RecoverSSMMetadata):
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


class KimiK3ROCmKDAMetadataBuilder(GDNAttentionMetadataBuilder):
    # Opts into MRV2's aligned state-index precompute with prefix caching.
    mamba_aligned_state_indices: torch.Tensor | None = None

    def __init__(
        self,
        kv_cache_spec: MambaSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.use_recoverssm = vllm_config.cache_config.use_kda_recoverssm
        self.recoverssm_context: KDARecoverSSMCommitContext | None = None
        self.recoverssm_num_accepted_tokens: torch.Tensor | None = None
        if self.use_recoverssm:
            # RecoverSSM keeps one checkpoint state slot per request.
            self.spec_state_slots = 1
            # Cover normal batches and FULL-graph staged buffers alike.
            max_num_reqs = max(
                vllm_config.scheduler_config.max_num_seqs,
                self.decode_cudagraph_max_bs,
            )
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

        from vllm.models.kimi_k3.common.kda_recoverssm import (
            KDARecoverSSMCommitContext,
        )

        forward_context = self.vllm_config.compilation_config.static_forward_context
        layers = [forward_context[layer_name] for layer_name in self.layer_names]
        context = KDARecoverSSMCommitContext.create(
            layers,
            spec_query_len=1 + self.vllm_config.num_speculative_tokens,
            max_num_reqs=self.vllm_config.scheduler_config.max_num_seqs,
            backend="triton",
        )
        # Keep the stacked gate weights current on in-place layer reloads.
        for i, layer in enumerate(layers):
            layer.recoverssm_gate_weights = (context.A_log[i], context.dt_bias[i])
        self.recoverssm_context = context
        return context

    def _effective_draft_tokens(
        self,
        m: CommonAttentionMetadata,
        num_decode_draft_tokens_cpu: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Route every active decode row through RecoverSSM verify."""
        if not self.use_recoverssm or num_decode_draft_tokens_cpu is None:
            return num_decode_draft_tokens_cpu
        assert m.is_prefilling is not None
        assert m.is_prefilling.device.type == "cpu"
        query_lens_cpu = m.query_start_loc_cpu.diff()
        spec_mask = num_decode_draft_tokens_cpu >= 0
        spec_mask = spec_mask | (~m.is_prefilling & (query_lens_cpu > 0))
        # A row wider than the verify window is not a speculative step (e.g.
        # capture padding); leave it to the non-spec path.
        spec_mask = spec_mask & (query_lens_cpu <= self.num_spec + 1)
        return torch.where(
            spec_mask,
            num_decode_draft_tokens_cpu.clamp_min(0),
            torch.full_like(num_decode_draft_tokens_cpu, -1),
        )

    def _attach_recoverssm_metadata(
        self,
        attn_metadata: GDNAttentionMetadata,
        m: CommonAttentionMetadata,
        effective_draft_tokens_cpu: torch.Tensor | None,
    ) -> KimiK3ROCmKDAMetadata:
        recoverssm_commit = None
        if self.use_recoverssm and attn_metadata.num_spec_decodes > 0:
            assert attn_metadata.spec_state_indices_tensor is not None
            assert attn_metadata.spec_query_start_loc is not None
            spec_mask_cpu = (
                None
                if effective_draft_tokens_cpu is None
                else effective_draft_tokens_cpu >= 0
            )
            request_indices = None
            pure_spec_batch = (
                attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0
            )
            if spec_mask_cpu is not None and not pure_spec_batch:
                request_indices = async_tensor_h2d(
                    spec_mask_cpu.nonzero(as_tuple=True)[0],
                    dtype=torch.int32,
                    device=attn_metadata.spec_query_start_loc.device,
                )
            align = None
            if self.vllm_config.cache_config.enable_prefix_caching:
                align = KDARecoverSSMAlignMetadata(
                    block_table=m.block_table_tensor,
                    num_computed_tokens=m.compute_num_computed_tokens(),
                    block_size=self.kv_cache_spec.block_size,
                )
            recoverssm_commit = KDARecoverSSMCommitMetadata(
                state_indices=attn_metadata.spec_state_indices_tensor,
                query_start_loc=attn_metadata.spec_query_start_loc,
                request_indices=request_indices,
                align=align,
            )
        recoverssm_context = (
            self._get_recoverssm_context() if recoverssm_commit is not None else None
        )
        metadata_fields = {
            field_.name: getattr(attn_metadata, field_.name)
            for field_ in fields(GDNAttentionMetadata)
        }
        return KimiK3ROCmKDAMetadata(
            **metadata_fields,
            recoverssm_commit=recoverssm_commit,
            recoverssm_context=recoverssm_context,
        )

    @classmethod
    def get_varlen_cudagraph_max_query_len(
        cls: type["KimiK3ROCmKDAMetadataBuilder"],
        vllm_config: VllmConfig,
        kv_cache_spec: KVCacheSpec,
    ) -> int | None:
        if not _adaptive_verification_enabled(vllm_config):
            return None
        return max_decode_query_len(vllm_config)

    def build(  # type: ignore[override]
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        fast_build: bool = False,
    ) -> GDNAttentionMetadata:
        effective_draft_tokens_cpu = self._effective_draft_tokens(
            common_attn_metadata, num_decode_draft_tokens_cpu
        )
        if self.use_recoverssm and num_accepted_tokens is not None:
            # The verify's convolution update starts from the compacted
            # checkpoint, so every speculative row uses the neutral count.
            assert self.recoverssm_num_accepted_tokens is not None
            num_accepted_tokens = self.recoverssm_num_accepted_tokens[
                : num_accepted_tokens.shape[0]
            ]
        attn_metadata = super().build(
            common_prefix_len,
            common_attn_metadata,
            num_accepted_tokens,
            effective_draft_tokens_cpu,
            fast_build,
        )
        if attn_metadata.nums_dict is not None:
            # Same non-spec query_start_loc the base builder schedules over.
            query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu
            if attn_metadata.spec_sequence_masks_cpu is not None:
                query_lens_cpu = query_start_loc_cpu.diff()[
                    ~attn_metadata.spec_sequence_masks_cpu
                ]
                query_start_loc_cpu = torch.zeros(
                    query_lens_cpu.numel() + 1, dtype=torch.int32
                )
                torch.cumsum(query_lens_cpu, dim=0, out=query_start_loc_cpu[1:])
            attn_metadata.nums_dict[PREFILL_CONV_BLOCK_M] = build_conv1d_chunk_schedule(
                query_start_loc_cpu,
                PREFILL_CONV_BLOCK_M,
                common_attn_metadata.query_start_loc.device,
            )
        if (
            attn_metadata.uniform_spec_sequence_length is not None
            and _adaptive_verification_enabled(self.vllm_config)
        ):
            attn_metadata = replace(attn_metadata, uniform_spec_sequence_length=None)
        if attn_metadata.checkpoint is not None:
            # The shared builder keys checkpoint rows on every request; the ROCm
            # prefill path indexes them by prefill_query_start_loc, so rebuild
            # with those rows.
            attn_metadata = replace(
                attn_metadata,
                checkpoint=self._build_checkpoint_metadata(
                    common_attn_metadata, attn_metadata, effective_draft_tokens_cpu
                ),
            )
        if self.use_recoverssm:
            return self._attach_recoverssm_metadata(
                attn_metadata, common_attn_metadata, effective_draft_tokens_cpu
            )
        return attn_metadata

    def _build_checkpoint_metadata(
        self,
        m: CommonAttentionMetadata,
        attn_metadata: GDNAttentionMetadata,
        num_decode_draft_tokens_cpu: torch.Tensor | None,
    ) -> MambaPrefillCheckpointMetadata | None:
        if attn_metadata.num_prefills == 0:
            return None
        # request_rows must line up with prefill_query_start_loc, either the
        # prefill tail of a decode-first batch, or every non-spec row
        # including padding
        num_decodes = attn_metadata.num_decodes
        request_rows = list(
            range(num_decodes, num_decodes + attn_metadata.num_prefills)
        )
        if attn_metadata.spec_sequence_masks is not None:
            assert num_decode_draft_tokens_cpu is not None
            request_rows = (
                (num_decode_draft_tokens_cpu < 0).nonzero().flatten().tolist()
            )
        return self.checkpoint_builder.build(m, request_rows)

    def _build_chunk_metadata(
        self,
        prefill_query_start_loc: torch.Tensor,
        prefill_query_start_loc_cpu: torch.Tensor,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return prepare_chunk_metadata_device(
            prefill_query_start_loc,
            prefill_query_start_loc_cpu,
            FLA_CHUNK_SIZE,
        )


class KimiK3ROCmKDABackend(GDNAttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "KIMI_K3_KDA_ROCM"

    @staticmethod
    def get_builder_cls() -> type[KimiK3ROCmKDAMetadataBuilder]:
        return KimiK3ROCmKDAMetadataBuilder

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        return True
