# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash KDA layer with separate convolutions and a bounded safe gate."""

import itertools
from dataclasses import dataclass

import torch
from torch import nn
from transformers import Glm5NextTextConfig

from vllm._aiter_ops import rocm_aiter_ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed import divide
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointMetadata,
)
from vllm.model_executor.layers.mamba.gdn.base import GatedDeltaNetAttention
from vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn import (
    _make_fused_conv1d_weight_loader,
)
from vllm.model_executor.layers.mamba.kda_checkpoint import (
    FLASHINFER_KDA_PREFILL_KERNEL,
    FlashKDAPrefillCheckpointExporter,
    TritonKDACheckpointSpec,
    get_triton_kda_checkpoint_buffer,
    kda_prefill_checkpoint_alignment,
    reserve_triton_kda_checkpoint_buffer,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.model_executor.layers.mamba.ops.gather_initial_states import (
    gather_initial_states,
)
from vllm.model_executor.layers.mamba.ops.scatter_states import scatter_states
from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader
from vllm.model_executor.utils import (
    maybe_disable_graph_partition,
    refill_derived,
    set_weight_attrs,
)
from vllm.models.glm5next.nvidia.ops.kda_prefill_conv import (
    causal_conv1d_planar,
    planar_conv_pays_off,
    planar_conv_warmup_plan,
)
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated
from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd_block
from vllm.utils.flashinfer import (
    flashinfer_fused_kda_decode,
    flashinfer_packed_fused_kda_decode,
    flashinfer_recurrent_kda,
    has_flashinfer_fused_kda_decode,
    has_flashinfer_packed_fused_kda_decode,
    has_flashinfer_recurrent_kda,
)
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.worker.workspace import current_workspace_manager

logger = init_logger(__name__)

if current_platform.is_rocm():
    from vllm.models.glm5next.amd.ops.third_party.kda import (
        chunk_kda_with_fused_gate,
        fused_recurrent_kda,
    )
else:
    from vllm.models.glm5next.nvidia.ops.third_party.kda import (
        chunk_kda_with_fused_gate,
        fused_recurrent_kda,
    )

# AITER's HIP prefill conv (`kda_prefill_conv` "aiter") takes only steps of at
# least this many tokens; shorter steps keep vLLM's kernel. It reads the
# AITER_CONV1D_BLOCK_M-token chunk schedule that the metadata builder
# prebuilds for such steps (`Glm5NextROCmKDAMetadataBuilder`).
AITER_CONV1D_MIN_TOKENS = 4096
AITER_CONV1D_BLOCK_M = 32


class _Glm5NextMergedColumnParallelLinear(MergedColumnParallelLinear):
    """Merged projection with multiple replicated output shards.

    Extends K3's `_KimiGDNMergedColumnParallelLinear` to support two
    replicated shards (f_a, g_a) instead of one. Pre-multiplies each
    replicated entry's output_size by tp_size so the per-rank shard
    divides back to the full size, and forces tp_rank=0 during weight
    loading for replicated shards.
    """

    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        replicated_shard_ids: tuple[int, ...],
        tp_size: int,
        **kwargs,
    ) -> None:
        self.replicated_shard_ids = set(replicated_shard_ids)
        output_sizes = output_sizes.copy()
        for sid in self.replicated_shard_ids:
            output_sizes[sid] *= tp_size
        super().__init__(input_size, output_sizes, **kwargs)

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: tuple[int, ...] | int | None = None,
    ) -> None:
        tp_rank = self.tp_rank
        param_tp_rank = getattr(param, "tp_rank", None)
        if loaded_shard_id in self.replicated_shard_ids:
            self.tp_rank = 0
            if param_tp_rank is not None:
                param.tp_rank = 0
        try:
            super().weight_loader(param, loaded_weight, loaded_shard_id)
        finally:
            self.tp_rank = tp_rank
            if param_tp_rank is not None:
                param.tp_rank = param_tp_rank

    def weight_loader_v2(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: tuple[int, ...] | int | None = None,
    ) -> None:
        tp_rank = self.tp_rank
        param_tp_rank = getattr(param, "tp_rank", None)
        if loaded_shard_id in self.replicated_shard_ids:
            self.tp_rank = 0
            if param_tp_rank is not None:
                param.tp_rank = 0
        try:
            super().weight_loader_v2(param, loaded_weight, loaded_shard_id)
        finally:
            self.tp_rank = tp_rank
            if param_tp_rank is not None:
                param.tp_rank = param_tp_rank


@torch.compile(
    dynamic=True,
    backend=current_platform.simple_compile_backend,
    options=maybe_disable_graph_partition(current_platform.simple_compile_backend),
)
def _cast_sigmoid(x: torch.Tensor) -> torch.Tensor:
    """Fuse the fp32 cast + sigmoid into one Inductor kernel."""
    return x.float().sigmoid()


def _resolve_kda_prefill_backend(
    backend: str,
    head_dim: int,
    dtype: torch.dtype,
    lower_bound: float | None,
    state_dtype: torch.dtype = torch.float32,
) -> str:
    """Pick the chunked-prefill kernel: FlashKDA (fused CUDA, ~2-4x faster on
    SM90/SM10x/SM12x for bf16, head_dim 128 and a bounded gate), FlashInfer's
    CuTe DSL kernel (opt-in; updates the state pool in place) or the Triton
    `chunk_kda_with_fused_gate` path. `backend` comes from
    `additional_config.kda_prefill_backend` (auto / triton / flashkda /
    flashinfer).

    On ROCm, `flashkda` runs AITER's FlashKDA kernels and resolves to
    `aiter_flashkda`, which reserves no prefix-cache checkpoint blocks on
    gfx950 (on gfx942 it splits checkpointed prefills); `auto` keeps Triton there."""
    if backend not in ("auto", "triton", "flashkda", "flashinfer"):
        raise ValueError(f"Unsupported KDA prefill backend: {backend}")
    if backend == "flashinfer":
        if not _is_flashinfer_kda_prefill_supported(
            head_dim, dtype, state_dtype, lower_bound
        ):
            raise RuntimeError(
                "FlashInfer KDA prefill requires CUDA SM100/SM103/SM107, "
                "bfloat16 activations, a float32 or bfloat16 recurrent state, "
                "head_dim=128 and a bounded KDA gate."
            )
        logger.info_once("Using FlashInfer KDA prefill.")
        return "flashinfer"
    if backend == "flashkda" and current_platform.is_rocm():
        reasons = []
        if not rocm_aiter_ops.is_kda_flashkda_prefill_available():
            reasons.append(
                "AITER FlashKDA with paged state is unavailable (needs "
                "VLLM_ROCM_USE_AITER=1, gfx942 or gfx950, and AITER >= v0.1.31)"
            )
        if head_dim != 128:
            reasons.append(f"head_dim is {head_dim}, not 128")
        if dtype != torch.bfloat16:
            reasons.append(f"model dtype is {dtype}, not bfloat16")
        if lower_bound is None or not -5 <= lower_bound < 0:
            reasons.append(f"KDA lower_bound {lower_bound} is outside [-5, 0)")
        if state_dtype != torch.float32:
            reasons.append(
                f"recurrent state dtype is {state_dtype}, not float32 "
                "(see --mamba-ssm-cache-dtype)"
            )
        if reasons:
            raise RuntimeError(
                "KDA prefill backend 'flashkda' on ROCm: " + "; ".join(reasons)
            )
        return "aiter_flashkda"
    capability = current_platform.get_device_capability()
    supported = (
        current_platform.is_cuda()
        and capability is not None
        and capability.major in (9, 10, 12)
        and head_dim == 128
        and dtype == torch.bfloat16
        and lower_bound is not None
    )
    if backend == "flashkda" and not supported:
        raise RuntimeError(
            "FlashKDA requires CUDA SM90/SM10x/SM12x, bfloat16, head_dim=128 "
            "and a bounded KDA gate."
        )
    return "flashkda" if supported and backend != "triton" else "triton"


def _kda_checkpoint_backend(backend: str) -> str:
    """The backend whose checkpoint alignment applies: where AITER FlashKDA
    cannot snapshot mid-sequence (gfx942), Triton's, and its prefill is split."""
    if (
        backend == "aiter_flashkda"
        and not rocm_aiter_ops.kda_flashkda_prefill_writes_checkpoints()
    ):
        return "triton"
    return backend


def _aiter_flashkda_runs_prefill(backend: str, metadata: GDNAttentionMetadata) -> bool:
    """Whether AITER FlashKDA runs this step's chunked prefill. It runs every
    prefill of its backend; decode and spec-decode tokens keep their kernels."""
    return backend == "aiter_flashkda" and metadata.num_prefills > 0


@dataclass(frozen=True)
class _AiterFlashKDASplit:
    """A prefill with each row cut at its checkpoint: heads, then tails."""

    head_lens: list[int]
    head_cu_seqlens: torch.Tensor
    # A slice when the token range is contiguous, else each token's index.
    head_index: torch.Tensor | slice
    tail_lens: list[int]
    tail_cu_seqlens: torch.Tensor
    tail_index: torch.Tensor | slice
    tail_rows: torch.Tensor
    tail_has_initial_state: torch.Tensor


def _packed_segments(
    starts: list[int], lens: list[int], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """`cu_seqlens` of the segments `[start, start + len)` packed in order,
    and each packed token's source index."""
    total = sum(lens)
    cu = [0, *itertools.accumulate(lens)]
    shifts = async_tensor_h2d([s - c for s, c in zip(starts, cu)], device, torch.int64)
    index = torch.arange(total, device=device) + torch.repeat_interleave(
        shifts, async_tensor_h2d(lens, device, torch.int64), output_size=total
    )
    return async_tensor_h2d(cu, device, torch.int32), index


_aiter_flashkda_splits: dict[
    int, tuple[MambaPrefillCheckpointMetadata, _AiterFlashKDASplit | None]
] = {}


def _aiter_flashkda_split(
    checkpoint: MambaPrefillCheckpointMetadata, device: torch.device
) -> _AiterFlashKDASplit | None:
    """The split of a step whose checkpoints AITER can't snapshot, or None if
    every checkpoint ends its row. Built once per step and checkpoint group."""
    cached = _aiter_flashkda_splits.get(id(checkpoint))
    if cached is not None and cached[0] is checkpoint:
        return cached[1]
    offsets, lens = checkpoint.offsets, checkpoint.query_lens
    assert offsets is not None and lens is not None
    heads = [off if 0 < off < n else n for off, n in zip(offsets, lens)]
    tail_rows = [row for row, (h, n) in enumerate(zip(heads, lens)) if h < n]
    split = None
    if tail_rows:
        starts = [0, *itertools.accumulate(lens)]
        tail_lens = [lens[row] - heads[row] for row in tail_rows]
        if tail_rows == [len(lens) - 1]:
            head_total = sum(heads)
            head = (
                async_tensor_h2d(
                    [0, *itertools.accumulate(heads)], device, torch.int32
                ),
                slice(0, head_total),
            )
            tail = (
                async_tensor_h2d([0, tail_lens[0]], device, torch.int32),
                slice(head_total, starts[-1]),
            )
        else:
            head = _packed_segments(starts[:-1], heads, device)
            tail = _packed_segments(
                [starts[row] + heads[row] for row in tail_rows], tail_lens, device
            )
        split = _AiterFlashKDASplit(
            heads,
            *head,
            tail_lens,
            *tail,
            tail_rows=async_tensor_h2d(tail_rows, device, torch.int64),
            tail_has_initial_state=torch.ones(
                len(tail_rows), dtype=torch.bool, device=device
            ),
        )
    if len(_aiter_flashkda_splits) >= 8:
        _aiter_flashkda_splits.clear()
    _aiter_flashkda_splits[id(checkpoint)] = (checkpoint, split)
    return split


def _resolve_kda_prefill_conv(
    conv: str,
    conv_size: int,
    dtype: torch.dtype,
    conv_state_dtype: torch.dtype,
    weight_dtype: torch.dtype = torch.float32,
) -> str:
    """The kernel of the q|k|v short conv in chunked prefill: "causal_conv1d"
    (`causal_conv1d_fn`), "planar" (`causal_conv1d_planar`: dense
    q/k/v planes, width 4, CUDA only, bf16 activations with conv states in
    bf16 or, under fp32 conv weights (`weight_dtype`, the layer's), in fp32:
    the two pairings whose conv states match `causal_conv1d_fn` exactly and
    whose outputs are within one bf16 ulp of it, see there;
    the stock kernel casts its input to the conv-state dtype before
    multiplying and the planar kernel does not, so other pairings can round
    differently) or "aiter" (AITER's HIP conv, gfx950 only, width 4, bf16
    activations and conv states). "auto" (the
    default) takes the planar kernel on SM10x devices, where its dispatch
    guard was calibrated, when that pairing holds, AITER's conv on ROCm
    where it can run, and `causal_conv1d_fn` otherwise; "planar" and "aiter"
    force their kernel and raise if it cannot run. Both run only where they
    pay off (`planar_conv_pays_off`, `AITER_CONV1D_MIN_TOKENS`) and, for
    "aiter", while the bf16 weight copy is exact; `causal_conv1d_fn` takes the
    other steps. `conv` comes from `additional_config.kda_prefill_conv`."""
    if conv not in ("auto", "causal_conv1d", "planar", "aiter"):
        raise ValueError(
            f"Unsupported KDA prefill conv {conv!r}: "
            "'auto', 'causal_conv1d', 'planar' or 'aiter'"
        )
    if conv == "causal_conv1d":
        return conv
    # The wrapper's rule (see `causal_conv1d_planar`): states in the
    # activation dtype, or fp32 states under fp32 weights.
    pairing_ok = dtype == torch.bfloat16 and (
        conv_state_dtype == dtype
        or (conv_state_dtype == torch.float32 and weight_dtype == torch.float32)
    )
    aiter_ok = (
        conv_size == 4
        and dtype == torch.bfloat16
        and conv_state_dtype == torch.bfloat16
        and bool(rocm_aiter_ops.is_causal_conv1d_prefill_available())
    )
    if conv == "auto":
        if (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(100)
            and conv_size == 4
            and pairing_ok
        ):
            return "planar"
        return "aiter" if aiter_ok else "causal_conv1d"
    if conv == "aiter":
        if not aiter_ok:
            raise ValueError(
                "kda_prefill_conv=aiter needs AITER's HIP causal conv1d (gfx950), "
                f"width 4 and bfloat16 activations and conv states; got width "
                f"{conv_size}, {dtype} activations, {conv_state_dtype} states"
            )
        return conv
    if not current_platform.is_cuda():
        raise ValueError("kda_prefill_conv=planar is only available on CUDA")
    if conv_size != 4:
        raise ValueError(f"kda_prefill_conv=planar needs width 4, got {conv_size}")
    if not pairing_ok:
        raise ValueError(
            "kda_prefill_conv=planar needs bfloat16 activations and conv states in "
            "bfloat16, or float32 conv states under float32 conv weights; got "
            f"{dtype} activations, {conv_state_dtype} states, {weight_dtype} weights"
        )
    return conv


def _fused_qkv_conv1d(
    conv_size: int, projection_size: int, tp_size: int, tp_rank: int, prefix: str
) -> ColumnParallelLinear:
    """The q|k|v short convs as one `[3 * C_local, 1, K]` parameter.

    Checkpoint `q/k/v_conv1d` weights load as shards 0/1/2 (see
    `stacked_params_mapping`). The conv kernels read this parameter directly,
    so every weight write (load, refit, offload, IPC cache) lands in it and its
    address stays fixed for cudagraphs (#55087).
    """
    conv1d = ColumnParallelLinear(
        input_size=conv_size,
        output_size=3 * projection_size,
        bias=False,
        params_dtype=torch.float32,
        prefix=prefix,
    )
    conv1d.weight.data = conv1d.weight.data.unsqueeze(1)
    delattr(conv1d.weight, "weight_loader")
    set_weight_attrs(
        conv1d.weight,
        {
            "weight_loader": _make_fused_conv1d_weight_loader(
                [projection_size] * 3, tp_size, tp_rank
            )
        },
    )
    return conv1d


def _is_flashinfer_kda_prefill_supported(
    head_dim: int,
    dtype: torch.dtype,
    state_dtype: torch.dtype,
    lower_bound: float | None,
) -> bool:
    """Whether FlashInfer's CuTe DSL chunked KDA prefill runs this layer."""
    if not current_platform.is_cuda() or not has_flashinfer_recurrent_kda():
        return False
    capability = current_platform.get_device_capability()
    if capability is None:
        return False
    return (
        (capability.major, capability.minor) in ((10, 0), (10, 3), (10, 7))
        and head_dim == 128
        and dtype == torch.bfloat16
        and state_dtype in (torch.float32, torch.bfloat16)
        and lower_bound is not None
        and lower_bound < 0
    )


def _int64_cu_seqlens(
    metadata: GDNAttentionMetadata, cu_seqlens: torch.Tensor
) -> torch.Tensor:
    """`cu_seqlens` as int64, converted once per step and shared by every KDA
    layer of the step (cached on the step's metadata). FlashInfer's CuTe DSL
    prefill would otherwise convert int32 offsets to a new tensor in each
    layer, and its few-sequence route reads the offsets to the host, memoized
    by tensor identity: a shared tensor makes that one blocking read per step
    instead of one per layer."""
    cached = getattr(metadata, "_kda_int64_cu_seqlens", None)
    if cached is None or cached[0] is not cu_seqlens:
        cached = (cu_seqlens, cu_seqlens.to(torch.int64))
        metadata._kda_int64_cu_seqlens = cached  # type: ignore[attr-defined]
    return cached[1]


def _is_flashinfer_kda_decode_supported(
    num_heads: int,
    head_dim: int,
    conv_size: int,
    query_len: int,
    dtype: torch.dtype,
    conv_state_dtype: torch.dtype,
    state_dtype: torch.dtype,
    lower_bound: float | None,
) -> bool:
    """Whether FlashInfer's fused KDA decode (`query_len` 1) or its packed
    draft-verify decode (`query_len` 1 + num_spec) runs this layer."""
    heads: tuple[int, ...]
    if query_len == 1:
        has_kernel = has_flashinfer_fused_kda_decode()
        heads = (8, 12, 16, 24, 32, 48, 64, 96)
    else:
        # The packed kernel supports only the SD conv-state layout.
        has_kernel = (
            has_flashinfer_packed_fused_kda_decode() and not is_conv_state_dim_first()
        )
        heads = (12, 16, 24, 32, 48, 64, 96)
    return (
        has_kernel
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(100)
        and num_heads in heads
        and head_dim == 128
        and conv_size == 4
        and 1 <= query_len <= 8
        and dtype == torch.bfloat16
        and conv_state_dtype == torch.bfloat16
        and state_dtype in (torch.float32, torch.bfloat16)
        and lower_bound is not None
        and lower_bound < 0
    )


def _resolve_kda_decode_backend(
    backend: str,
    num_heads: int,
    head_dim: int,
    conv_size: int,
    query_len: int,
    dtype: torch.dtype,
    conv_state_dtype: torch.dtype,
    state_dtype: torch.dtype,
    lower_bound: float | None,
) -> str:
    """Pick the decode kernels: FlashInfer's fused KDA decode (conv + SiLU, the
    recurrence and the gated RMSNorm in one launch per layer) or the Triton
    conv, recurrence and norm kernels. `backend` comes from
    `additional_config.kda_decode_backend` (`--kda-decode-backend`: auto /
    flashinfer / triton) and covers plain and draft-verify rows; `auto` picks
    FlashInfer when it supports the layer. `query_len` is 1 for plain decode
    rows and 1 + num_speculative_tokens for draft-verify rows."""
    if backend not in ("auto", "flashinfer", "triton"):
        raise ValueError(f"Unsupported GLM-5.3 KDA decode backend: {backend}")
    if backend == "triton":
        return "triton"
    if _is_flashinfer_kda_decode_supported(
        num_heads,
        head_dim,
        conv_size,
        query_len,
        dtype,
        conv_state_dtype,
        state_dtype,
        lower_bound,
    ):
        logger.info_once(
            "Using FlashInfer fused KDA decode (%d tokens per row).", query_len
        )
        return "flashinfer"
    if backend == "flashinfer":
        raise RuntimeError(
            "FlashInfer fused KDA decode requires CUDA SM10x, 8/12/16/24/32/48/"
            "64/96 local heads (12-96 and the SD conv-state layout for "
            "draft-verify rows, at most 7 speculative tokens), head_dim 128, "
            "conv width 4, bfloat16 activations and conv state, a float32 or "
            "bfloat16 recurrent state and a bounded gate."
        )
    return "triton"


class Glm5NextLinearAttention(GatedDeltaNetAttention):
    head_dim: int
    num_heads: int
    conv_size: int
    kda_prefill_conv: str

    def get_cache_checkpoint_alignment(self) -> int | None:
        return kda_prefill_checkpoint_alignment(
            _kda_checkpoint_backend(self.kda_prefill_backend)
        )

    def get_attn_backend(self) -> type[AttentionBackend]:
        if self.kda_prefill_conv == "aiter":
            # Its metadata builder prebuilds the conv's chunk schedule.
            from vllm.models.glm5next.amd.kda_metadata import (
                Glm5NextROCmKDABackend,
            )

            return Glm5NextROCmKDABackend
        return super().get_attn_backend()

    def get_state_dtype(
        self,
    ) -> tuple[torch.dtype, torch.dtype]:
        if self.model_config is None or self.cache_config is None:
            raise ValueError("model_config and cache_config must be set")
        return MambaStateDtypeCalculator.kda_state_dtype(
            self.model_config.dtype,
            self.cache_config.mamba_cache_dtype,
            self.cache_config.mamba_ssm_cache_dtype,
        )

    def get_state_shape(
        self,
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        # conv_state width must include num_spec so the spec-decode conv update
        # (causal_conv1d_update with num_accepted_tokens + max_query_len) can
        # slide the window across the draft-verify tokens without reading past
        # the allocated width. Matches qwen_gdn_linear_attn.get_state_shape.
        return MambaStateShapeCalculator.kda_state_shape(
            self.tp_size,
            self.num_heads,
            self.head_dim,
            conv_kernel_size=self.conv_size,
            num_spec=self.num_spec,
        )

    def __init__(
        self,
        config: Glm5NextTextConfig,
        vllm_config: VllmConfig,
        prefix: str = "",
    ) -> None:
        super().__init__(config, vllm_config, prefix)

        self.head_dim = config.linear_head_dim
        self.num_heads = config.linear_num_heads
        self.conv_size = config.linear_conv_kernel_dim
        assert self.num_heads % self.tp_size == 0
        self.local_num_heads = divide(self.num_heads, self.tp_size)

        projection_size = self.head_dim * self.num_heads
        self.local_projection_size = divide(projection_size, self.tp_size)

        _, recurrent_state_shape = self.get_state_shape()
        _, recurrent_state_dtype = self.get_state_dtype()
        scatter_states.register_warmup(
            state_shape=recurrent_state_shape,
            state_dtype=recurrent_state_dtype,
            indices_dtype=torch.int32,
            max_num_tokens=vllm_config.scheduler_config.max_num_seqs,
        )

        # Merge q, k, v, b, f_a, g_a projections into one GEMM (6→1 launches).
        # Order matches checkpoint's fused_qkvbfg_a_proj convention.
        # Shards 4 (f_a) and 5 (g_a) are replicated across TP ranks.
        self.in_proj_qkvbfg_a = _Glm5NextMergedColumnParallelLinear(
            self.hidden_size,
            [
                projection_size,  # q (shard 0)
                projection_size,  # k (shard 1)
                projection_size,  # v (shard 2)
                self.num_heads,  # b (shard 3)
                self.head_dim,  # f_a (shard 4, replicated)
                self.head_dim,  # g_a (shard 5, replicated)
            ],
            replicated_shard_ids=(4, 5),
            tp_size=self.tp_size,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.in_proj_qkvbfg_a",
        )

        self.f_b_proj = ColumnParallelLinear(
            self.head_dim,
            projection_size,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.f_b_proj",
        )
        self.dt_bias = nn.Parameter(
            torch.empty(divide(projection_size, self.tp_size), dtype=torch.float32)
        )

        set_weight_attrs(self.dt_bias, {"weight_loader": sharded_weight_loader(0)})

        self.conv1d = _fused_qkv_conv1d(
            self.conv_size,
            projection_size,
            self.tp_size,
            self.tp_rank,
            prefix=f"{prefix}.conv1d",
        )
        additional_config = vllm_config.additional_config
        decode_backend = (
            additional_config.get("kda_decode_backend", "auto")
            if isinstance(additional_config, dict)
            else "auto"
        )
        if decode_backend not in ("auto", "native", "flashinfer", "triton"):
            raise ValueError(f"Unsupported KDA decode backend: {decode_backend}")
        # AITER's single-launch decode is chosen in the configuration AITER tests:
        # bf16 activations and conv state, an fp32 recurrent state, head_dim 128
        # and a width-4 conv. Without a lower bound the stock kernel falls back to
        # -5.0 while AITER switches to the unbounded gate, so that config keeps the
        # stock chain, as do spec decode and any explicit --kda-decode-backend.
        conv_state_dtype, _ = self.get_state_dtype()
        self._use_aiter_decode = (
            decode_backend == "auto"
            and vllm_config.model_config.dtype == torch.bfloat16
            and conv_state_dtype == torch.bfloat16
            and recurrent_state_dtype == torch.float32
            and self.head_dim == 128
            and self.conv_size == 4
            and config.linear_lower_bound is not None
            and self.num_spec == 0
            and bool(rocm_aiter_ops.is_kda_gluon_decode_available())
        )
        if self._use_aiter_decode:
            logger.info_once("GLM-5.3-Flash KDA decode: AITER single-launch kernel.")
        self._register_decode_conv1d_weight()

        self.A_log = nn.Parameter(
            torch.empty(1, 1, self.local_num_heads, 1, dtype=torch.float32)
        )
        set_weight_attrs(self.A_log, {"weight_loader": sharded_weight_loader(2)})

        self.g_b_proj = ColumnParallelLinear(
            self.head_dim,
            projection_size,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.g_b_proj",
        )
        # On gfx950 with AITER's GEMM, forward runs f_b and g_b as one batched GEMM
        # over their [2, N, K] weights, stacked in process_weights_after_loading.
        # LoRA wraps f_b_proj and g_b_proj, so it keeps the two calls.
        self._batch_gate_b = (
            rocm_aiter_ops.is_tgemm_enabled()
            and vllm_config.lora_config is None
            and all(
                isinstance(proj.quant_method, UnquantizedLinearMethod)
                for proj in (self.f_b_proj, self.g_b_proj)
            )
        )
        self._gate_b_weight: torch.Tensor | None = None
        self.o_norm = FusedRMSNormGated(
            self.head_dim,
            activation="sigmoid",
            enforce_enable=current_platform.is_rocm(),
        )
        self.o_proj = RowParallelLinear(
            projection_size,
            self.hidden_size,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.o_proj",
        )

        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

        # Checkpoints store A_log as 1-D; the model parameter is 4-D.
        def _a_log_weight_loader(param, loaded_weight):
            if loaded_weight.dim() == 1:
                loaded_weight = loaded_weight.view([1, 1, -1, 1])
            return sharded_weight_loader(2)(param, loaded_weight)

        self.A_log.weight_loader = _a_log_weight_loader

        # GLM-5.3-Flash uses a bounded sigmoid gate instead of the default
        # unbounded softplus gate.
        self.kda_safe_gate = True
        self.kda_lower_bound = config.linear_lower_bound
        # Process-global conv-state layout, resolved once here instead of on
        # every _forward call (it reads an env-derived flag each time).
        self._conv_state_dim_first = is_conv_state_dim_first()

        conv_state_dtype, recurrent_state_dtype = self.get_state_dtype()
        self.kda_prefill_backend = _resolve_kda_prefill_backend(
            additional_config.get("kda_prefill_backend", "auto")
            if isinstance(additional_config, dict)
            else "auto",
            self.head_dim,
            vllm_config.model_config.dtype,
            self.kda_lower_bound,
            recurrent_state_dtype,
        )
        if self.kda_prefill_backend in ("triton", "aiter_flashkda"):
            l2norm_fwd_block.register_warmup(
                dtype=vllm_config.model_config.dtype,
                dim=self.head_dim,
            )

        # One option (`--kda-decode-backend`) for every decode row: with
        # speculative decoding they are draft-verify rows of 1 + num_spec
        # tokens, otherwise single-token rows.
        self.kda_decode_backend = _resolve_kda_decode_backend(
            additional_config.get("kda_decode_backend", "auto")
            if isinstance(additional_config, dict)
            else "auto",
            self.local_num_heads,
            self.head_dim,
            self.conv_size,
            1 + self.num_spec,
            vllm_config.model_config.dtype,
            conv_state_dtype,
            recurrent_state_dtype,
            self.kda_lower_bound,
        )
        # FlashInfer's [3, width, P] fp32 conv weight and fp32 norm weight,
        # built in process_weights_after_loading.
        self._fi_conv_weight: torch.Tensor | None = None
        self._fi_norm_weight: torch.Tensor | None = None

        self.kda_prefill_conv = _resolve_kda_prefill_conv(
            additional_config.get("kda_prefill_conv", "auto")
            if isinstance(additional_config, dict)
            else "auto",
            self.conv_size,
            vllm_config.model_config.dtype,
            self.get_state_dtype()[0],
            self.conv1d.weight.dtype,
        )
        # AITER's conv takes a bf16 copy of the conv weight (no bias).
        self._use_aiter_conv1d = self.kda_prefill_conv == "aiter"
        self._register_aiter_conv1d_weight()
        if self.kda_prefill_conv == "planar":
            # Startup JIT warmup of the stencil kernel this shard's rows select,
            # the fixup and the state update (docs/contributing/jit_kernel_warmup.md).
            plan = planar_conv_warmup_plan(
                dtype=vllm_config.model_config.dtype,
                weight_dtype=self.conv1d.weight.dtype,
                bias_dtype=None if self.conv1d.bias is None else self.conv1d.bias.dtype,
                dim=3 * self.local_projection_size,
                num_planes=3,
                row_strides=(
                    # q|k|v is the leading slice of the fused projection's row;
                    # spec-decode steps gather the non-spec rows densely.
                    self.in_proj_qkvbfg_a.output_size_per_partition,
                    3 * self.local_projection_size,
                ),
                conv_state_dim_first=self._conv_state_dim_first,
                conv_state_dtype=self.get_state_dtype()[0],
                # width - 1 history positions plus the speculative tokens.
                state_len=self.conv_size - 1 + self.num_spec,
            )
            for dispatcher, kwargs in plan:
                dispatcher.register_warmup(**kwargs)
        self._flashkda_buffer_specs: (
            tuple[tuple[tuple[int, ...], torch.dtype], ...] | None
        ) = None
        self._triton_checkpoint_spec: TritonKDACheckpointSpec | None = None
        self._flashinfer_checkpoint_spec: TritonKDACheckpointSpec | None = None
        self._checkpoint_exporter: FlashKDAPrefillCheckpointExporter | None = None
        checkpoint_backend = _kda_checkpoint_backend(self.kda_prefill_backend)
        if kda_prefill_checkpoint_alignment(checkpoint_backend) is not None:
            self._checkpoint_exporter = FlashKDAPrefillCheckpointExporter(
                state_len=self.conv_size - 1
            )
        if self.kda_prefill_backend == "triton":
            self._triton_checkpoint_spec = reserve_triton_kda_checkpoint_buffer(
                vllm_config,
                self.local_num_heads,
                self.head_dim,
                self.get_state_dtype()[1],
            )
        elif self.kda_prefill_backend == "flashinfer":
            assert self.kda_lower_bound is not None
            state_dtype = self.get_state_dtype()[1]
            enable_prefix_caching = vllm_config.cache_config.enable_prefix_caching
            if enable_prefix_caching:
                self._flashinfer_checkpoint_spec = reserve_triton_kda_checkpoint_buffer(
                    vllm_config,
                    self.local_num_heads,
                    self.head_dim,
                    state_dtype,
                )
            FLASHINFER_KDA_PREFILL_KERNEL.register_warmup(
                lower_bound=self.kda_lower_bound,
                state_dtype=state_dtype,
                has_state_indices=True,
                enable_prefix_caching=enable_prefix_caching,
            )
        if self.kda_prefill_backend == "flashkda":
            import vllm._flashkda_C  # noqa: F401

            max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
            max_seqs = vllm_config.scheduler_config.max_num_seqs
            workspace_size = torch.ops._flashkda_C.get_workspace_size(
                max_tokens, self.local_num_heads, max_seqs
            )
            self._flashkda_buffer_specs = (
                (
                    (max_seqs, self.local_num_heads, self.head_dim, self.head_dim),
                    self.get_state_dtype()[1],
                ),
                (
                    (max_seqs, self.local_num_heads, self.head_dim, self.head_dim),
                    self.get_state_dtype()[1],
                ),
                ((workspace_size,), torch.uint8),
                # Output buffer for steps that also carry spec-decode tokens:
                # the non-spec tokens are then scattered by non_spec_token_indx.
                (
                    (1, max_tokens, self.local_num_heads, self.head_dim),
                    vllm_config.model_config.dtype,
                ),
            )

    def _register_decode_conv1d_weight(self) -> None:
        """Register `decode_conv1d_weight`, the q|k|v conv weight in the
        `[3, conv_size, dim]` layout AITER's decode kernel reads (None when
        that kernel is not used).

        It is allocated once, so cudagraphs keep its address, and refreshed
        from `conv1d.weight` by `process_weights_after_loading` (after a load,
        a layerwise reload or a kernel-format in-place reload) and after every
        `conv1d.weight` shard load, which covers refits through `load_weights`
        outside the reload lifecycle.
        """
        decode_conv1d_weight = None
        if self._use_aiter_decode:
            weight = self.conv1d.weight
            decode_conv1d_weight = torch.empty(
                3,
                self.conv_size,
                self.local_projection_size,
                dtype=weight.dtype,
                device=weight.device,
            )
            load_shard = weight.weight_loader

            def weight_loader(
                param: torch.Tensor,
                loaded_weight: torch.Tensor,
                loaded_shard_id: int,
            ) -> None:
                load_shard(param, loaded_weight, loaded_shard_id)
                self._copy_decode_conv1d_weight()

            delattr(weight, "weight_loader")
            set_weight_attrs(weight, {"weight_loader": weight_loader})
        self.register_buffer(
            "decode_conv1d_weight", decode_conv1d_weight, persistent=False
        )

    @torch.no_grad()
    def _copy_decode_conv1d_weight(self) -> None:
        decode_weight, weight = self.decode_conv1d_weight, self.conv1d.weight
        # Meta while a layerwise reload counts and buffers the loads (a copy
        # here would be counted as loaded elements); its finalize calls
        # process_weights_after_loading.
        if decode_weight is None or decode_weight.is_meta or weight.is_meta:
            return
        decode_weight.copy_(
            weight.view(3, self.local_projection_size, self.conv_size).transpose(1, 2)
        )

    def _register_aiter_conv1d_weight(self) -> None:
        """Register `aiter_conv1d_weight`, a bf16 copy of the q|k|v conv weight
        for AITER's HIP prefill conv (None when that conv is not used).

        Like `decode_conv1d_weight`, it is allocated once and refreshed by
        `process_weights_after_loading` and after every `conv1d.weight` shard
        load. The conv
        parameter is fp32, so the layer takes AITER's conv only while the copy
        is exact, as it is when the checkpoint stores bf16.
        """
        aiter_conv1d_weight = None
        self._aiter_conv1d_exact = False
        if self._use_aiter_conv1d:
            weight = self.conv1d.weight
            aiter_conv1d_weight = torch.empty(
                weight.size(0),
                weight.size(-1),
                dtype=torch.bfloat16,
                device=weight.device,
            )
            load_shard = weight.weight_loader

            def weight_loader(
                param: torch.Tensor,
                loaded_weight: torch.Tensor,
                loaded_shard_id: int,
            ) -> None:
                load_shard(param, loaded_weight, loaded_shard_id)
                self._copy_aiter_conv1d_weight()

            delattr(weight, "weight_loader")
            set_weight_attrs(weight, {"weight_loader": weight_loader})
        self.register_buffer(
            "aiter_conv1d_weight", aiter_conv1d_weight, persistent=False
        )

    @torch.no_grad()
    def _copy_aiter_conv1d_weight(self) -> None:
        """Refresh `aiter_conv1d_weight` and whether it holds the conv weight
        exactly."""
        aiter_weight, weight = self.aiter_conv1d_weight, self.conv1d.weight
        # Meta during a layerwise reload, as in _copy_decode_conv1d_weight.
        if aiter_weight is None or aiter_weight.is_meta or weight.is_meta:
            return
        weight = weight.view(weight.size(0), weight.size(-1))
        aiter_weight.copy_(weight)
        with gpu_sync_allowed():
            self._aiter_conv1d_exact = torch.equal(aiter_weight.float(), weight)
        if self._aiter_conv1d_exact:
            logger.info_once("GLM-5.3-Flash KDA prefill conv: AITER HIP.")

    def _flashkda_prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor,
        cu_seqlens: torch.Tensor,
        out: torch.Tensor | None,
        checkpoint: MambaPrefillCheckpointMetadata | None = None,
        raw_qkv: torch.Tensor | None = None,
        conv_state: torch.Tensor | None = None,
        recurrent_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused KDA chunked prefill (FlashKDA). Takes the raw gate logits `g`
        and raw `beta` logits, l2-normalizes q/k in-kernel and applies the
        bounded gate `lower_bound * sigmoid(exp(A_log) * (g + dt_bias))`,
        matching `chunk_kda_with_fused_gate(..., safe_gate=True)`. Writes the
        attention output into `out` (a workspace buffer when `None`) and
        returns `(out, final_state)`."""
        assert self._flashkda_buffer_specs is not None
        final_state, checkpoint_state, workspace, workspace_out = (
            current_workspace_manager().get_simultaneous(*self._flashkda_buffer_specs)
        )
        final_state = final_state[: initial_state.shape[0]]
        checkpoint_state = (
            checkpoint_state[: initial_state.shape[0]]
            if checkpoint is not None
            else None
        )
        if out is None:
            out = workspace_out[:, : q.shape[1]]
        # FlashKDA accepts row-strided q/k/v (contiguous H/D rows, aligned
        # token stride), so the packed q|k|v views are passed without a copy.
        torch.ops._flashkda_C.fwd(
            q,
            k,
            v,
            g.contiguous(),
            beta,
            self.head_dim**-0.5,
            out,
            workspace,
            self.A_log.view(-1),
            self.dt_bias.view(-1, self.head_dim),
            self.kda_lower_bound,
            cu_seqlens=cu_seqlens.contiguous(),
            initial_state=initial_state.contiguous(),
            final_state=final_state,
            checkpoint_state=checkpoint_state,
            checkpoint_offsets=(
                checkpoint.checkpoint_offsets.contiguous()
                if checkpoint is not None
                else None
            ),
        )
        if checkpoint is not None:
            assert self._checkpoint_exporter is not None
            assert raw_qkv is not None and conv_state is not None
            assert recurrent_state is not None
            self._checkpoint_exporter.export(
                checkpoint,
                raw_qkv=raw_qkv,
                conv_state=conv_state,
                recurrent_checkpoint=checkpoint_state,
                recurrent_state=recurrent_state,
                cu_seqlens=cu_seqlens,
            )
        return out, final_state

    def _aiter_flashkda_prefill(
        self,
        *,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        cu_seqlens: torch.Tensor,
        state_indices: torch.Tensor,
        has_initial_state: torch.Tensor,
        out: torch.Tensor,
        query_lens_cpu: list[int] | None,
        checkpoint: MambaPrefillCheckpointMetadata | None,
        raw_qkv: torch.Tensor,
        conv_state: torch.Tensor,
        recurrent_state: torch.Tensor,
    ) -> torch.Tensor:
        """AITER FlashKDA prefill in place on the state pool and `out`. Without
        native checkpoints, each row runs to its checkpoint, the pool row is
        exported, then the rest of the row runs."""

        def run(index, cu, lens, rows, has_initial):
            parts = (q, k, v, g, beta)
            part_out = out
            if isinstance(index, slice):
                parts = tuple(t[:, index] for t in parts)
                part_out = out[:, index]
            elif index is not None:
                parts = tuple(t.index_select(1, index) for t in parts)
                part_out = torch.empty_like(parts[2])
            rocm_aiter_ops.kda_flashkda_prefill(
                q=parts[0],
                k=parts[1],
                v=parts[2],
                g=parts[3],
                beta=parts[4],
                A_log=self.A_log.view(-1),
                dt_bias=self.dt_bias,
                lower_bound=self.kda_lower_bound,
                cu_seqlens=cu,
                state_cache=recurrent_state,
                state_indices=rows,
                has_initial_state=has_initial,
                out=part_out,
                query_lens_cpu=lens,
            )
            if isinstance(index, torch.Tensor):
                out.index_copy_(1, index, part_out)

        split = (
            None if checkpoint is None else _aiter_flashkda_split(checkpoint, q.device)
        )
        if split is None:
            run(None, cu_seqlens, query_lens_cpu, state_indices, has_initial_state)
        else:
            run(
                split.head_index,
                split.head_cu_seqlens,
                split.head_lens,
                state_indices,
                has_initial_state,
            )
        if checkpoint is not None:
            assert self._checkpoint_exporter is not None
            self._checkpoint_exporter.export(
                checkpoint,
                raw_qkv=raw_qkv,
                conv_state=conv_state,
                recurrent_checkpoint=recurrent_state,
                recurrent_state=recurrent_state,
                recurrent_rows=state_indices,
                cu_seqlens=cu_seqlens,
            )
        if split is not None:
            run(
                split.tail_index,
                split.tail_cu_seqlens,
                split.tail_lens,
                state_indices.index_select(0, split.tail_rows),
                split.tail_has_initial_state,
            )
        return out

    def _prefill_conv(
        self,
        qkv: torch.Tensor,
        conv_weights: torch.Tensor,
        conv_bias: torch.Tensor | None,
        conv_state: torch.Tensor,
        cache_indices: torch.Tensor,
        attn_metadata: GDNAttentionMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The q|k|v short conv (+ SiLU) of a chunked-prefill step, with the
        conv-state update, as (q, k, v).

        Both kernels compute the same values and update `conv_state` in
        place for every sequence with a real slot: `cache_indices` holds the
        slot per sequence (the step's non-spec state indices; a caller that
        has already advanced some rows' conv state passes those rows as null
        slots, for which neither kernel reads or writes state), the sequence
        bounds and the history flags come from the metadata. `causal_conv1d_fn`
        works channel-major and, transposed back, yields the merged `[T, 3P]`
        tensor, so q, k and v are column slices of it;
        `causal_conv1d_planar` (`kda_prefill_conv` planar, the default on
        SM10x) returns
        `[3, T, P]`, so each is dense and a consumer that needs contiguous
        inputs (the Triton chunk path) copies nothing.

        The planar kernel runs only where it pays off (`planar_conv_pays_off`:
        enough prefill tokens for the decode rows that share the step) and
        AITER's only on steps of `AITER_CONV1D_MIN_TOKENS` tokens (with an
        exact bf16 weight copy); the stock kernel is the fallback. In steps
        with speculative rows the metadata builder folds plain decode rows
        into the prefill counts, so they weigh as one prefill token each here
        instead of six; such steps carry few of them.
        """
        assert attn_metadata.non_spec_query_start_loc is not None
        assert attn_metadata.has_initial_state is not None
        if (
            self._aiter_conv1d_exact
            and qkv.shape[0] >= AITER_CONV1D_MIN_TOKENS
            and qkv.dtype == torch.bfloat16
            and AITER_CONV1D_BLOCK_M in (attn_metadata.nums_dict or {})
        ):
            return rocm_aiter_ops.causal_conv1d_prefill_split_qkv(
                qkv.transpose(0, 1),
                self.aiter_conv1d_weight,
                None,
                conv_state,
                attn_metadata.non_spec_query_start_loc,
                self.local_projection_size,
                self.local_projection_size,
                cache_indices=cache_indices,
                has_initial_state=attn_metadata.has_initial_state,
                metadata=attn_metadata,
            )
        if self.kda_prefill_conv == "planar" and planar_conv_pays_off(
            attn_metadata.num_prefill_tokens,
            attn_metadata.num_decodes,
            self.local_num_heads,
        ):
            planes = causal_conv1d_planar(
                qkv,
                conv_weights,
                conv_bias,
                conv_state,
                query_start_loc=attn_metadata.non_spec_query_start_loc,
                cache_indices=cache_indices,
                has_initial_state=attn_metadata.has_initial_state,
                activation="silu",
            )
            return planes[0], planes[1], planes[2]
        qkv = causal_conv1d_fn(
            qkv.transpose(0, 1),
            conv_weights,
            conv_bias,
            activation="silu",
            conv_states=conv_state,
            has_initial_state=attn_metadata.has_initial_state,
            cache_indices=cache_indices,
            query_start_loc=attn_metadata.non_spec_query_start_loc,
            metadata=attn_metadata,
        ).transpose(0, 1)
        q, k, v = qkv.split(self.local_projection_size, dim=-1)
        return q, k, v

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens = hidden_states.size(0)
        # One merged GEMM for q, k, v, b, f_a, g_a (replaces 6 separate GEMMs).
        projected = self.in_proj_qkvbfg_a(hidden_states)[0]
        qkv, beta_raw, f_a, g_a = projected.split(
            [
                3 * self.local_projection_size,
                self.local_num_heads,
                self.head_dim,
                self.head_dim,
            ],
            dim=-1,
        )

        # Beta stays raw (bf16) here: the recurrent kernel sigmoids it in fp32
        # at load (SIGMOID_BETA), and only the chunked prefill path needs the
        # pre-computed fp32 sigmoid — computed lazily in _forward. Pure decode
        # / spec-verify steps then skip the _cast_sigmoid kernel and its fp32
        # intermediate entirely.
        beta = beta_raw.unsqueeze(0)
        if self._gate_b_weight is None:
            g1 = self.f_b_proj(f_a)[0]
            g_proj_states = self.g_b_proj(g_a)[0]
        else:
            gate_a = projected[:, -2 * self.head_dim :].unflatten(1, (2, self.head_dim))
            g1, g_proj_states = torch.bmm(
                gate_a.transpose(0, 1), self._gate_b_weight.transpose(1, 2)
            )
        g1 = g1.reshape(1, -1, self.local_num_heads, self.head_dim)

        # Must stay 3D: rms_norm_gated reads H from g.shape[-2].
        g2 = g_proj_states.reshape(-1, self.local_num_heads, self.head_dim)

        core_attn_out = torch.empty(
            (1, num_tokens, self.local_num_heads, self.head_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        # Call the decorated eager break directly so host-side prefill branches
        # are not captured by PIECEWISE CUDA graphs.
        self._forward(
            qkv_proj_states=qkv,
            g1=g1,
            beta=beta,
            core_attn_out=core_attn_out,
            g2=g2,
        )
        if not self._norm_in_forward:
            core_attn_out = self.o_norm(core_attn_out, g2)
        core_attn_out = core_attn_out.reshape(core_attn_out.size(1), -1)
        return self.o_proj(core_attn_out)[0]

    @property
    def _norm_in_forward(self) -> bool:
        """FlashInfer's and AITER's fused decode apply o_norm themselves, so with
        either `_forward` returns normed output for every step type: a breakable
        CUDA graph replays the code after `_forward` as captured, whatever the
        live step."""
        return self.kda_decode_backend == "flashinfer" or self._use_aiter_decode

    def process_weights_after_loading(self) -> None:
        """Refill AITER's decode and prefill conv weights, stack the f_b and g_b
        weights and build FlashInfer's conv and norm weights from the loaded
        weights; reloads refill them in place."""
        # Copy even where the weights are already processed: a kernel-format
        # in-place reload writes the parameters directly and runs this hook.
        self._copy_decode_conv1d_weight()
        self._copy_aiter_conv1d_weight()
        if self._batch_gate_b:
            refill_derived(
                self,
                "_gate_b_weight",
                torch.stack((self.f_b_proj.weight, self.g_b_proj.weight)),
            )
        if self.kda_decode_backend != "flashinfer":
            return
        conv_weight = self.conv1d.weight.view(
            3, self.local_projection_size, self.conv_size
        )
        refill_derived(
            self, "_fi_conv_weight", conv_weight.transpose(1, 2).contiguous()
        )
        refill_derived(self, "_fi_norm_weight", self.o_norm.weight.float().contiguous())

    def _flashinfer_decode_rows(
        self,
        metadata: GDNAttentionMetadata,
        qkv: torch.Tensor,
        g1: torch.Tensor,
        beta: torch.Tensor,
        g2: torch.Tensor,
        out: torch.Tensor,
        conv_state: torch.Tensor,
        state: torch.Tensor,
    ) -> int:
        """Runs the step's leading decode rows through FlashInfer's fused
        decode and returns their token count (0 if it runs none). Without
        speculative decoding these are the decode rows of decode and mixed
        steps (vLLM orders decodes first); with it, every row of a step of
        draft-verify rows only."""
        if self.kda_decode_backend != "flashinfer":
            return 0
        if self.num_spec:
            if (
                metadata.spec_sequence_masks is None
                or metadata.num_spec_decodes == 0
                or metadata.num_decodes
                or metadata.num_prefills
            ):
                return 0
            assert metadata.spec_state_indices_tensor is not None
            assert metadata.spec_query_start_loc is not None
            n = metadata.num_actual_tokens
            self._flashinfer_decode(
                x=qkv,
                conv_state=conv_state,
                raw_gate=g1,
                raw_beta=beta,
                state_indices=metadata.spec_state_indices_tensor,
                state=state,
                output_gate=g2[:n],
                output=out[:, :n],
                query_start_loc=metadata.spec_query_start_loc,
                num_accepted_tokens=metadata.num_accepted_tokens,
            )
            return n
        n = metadata.num_decode_tokens
        # A mixed step with prefix-cache checkpoints runs on the chunked path.
        if n == 0 or (metadata.num_prefills and metadata.checkpoint is not None):
            return 0
        assert metadata.non_spec_state_indices_tensor is not None
        self._flashinfer_decode(
            x=qkv[:n],
            conv_state=conv_state,
            raw_gate=g1[:, :n],
            raw_beta=beta[:, :n],
            state_indices=metadata.non_spec_state_indices_tensor[:n],
            state=state,
            output_gate=g2[:n],
            output=out[:, :n],
        )
        return n

    def _flashinfer_decode(
        self,
        x: torch.Tensor,
        conv_state: torch.Tensor,
        raw_gate: torch.Tensor,
        raw_beta: torch.Tensor,
        state_indices: torch.Tensor,
        state: torch.Tensor,
        output_gate: torch.Tensor,
        output: torch.Tensor,
        query_start_loc: torch.Tensor | None = None,
        num_accepted_tokens: torch.Tensor | None = None,
    ) -> None:
        """FlashInfer fused KDA decode: conv + SiLU with the conv-state update,
        the recurrence and the gated RMSNorm, written into `output`. Rows
        with a non-positive slot are null rows. With `query_start_loc` the
        rows are draft-verify rows (`state_indices` [N, 1 + num_spec])."""
        assert self._fi_conv_weight is not None
        assert self._fi_norm_weight is not None
        kwargs = dict(
            x=x,
            weight=self._fi_conv_weight,
            conv_state=conv_state,
            raw_gate=raw_gate,
            raw_beta=raw_beta,
            A_log=self.A_log.view(-1),
            dt_bias=self.dt_bias,
            state=state,
            output_gate=output_gate,
            norm_weight=self._fi_norm_weight,
            lower_bound=self.kda_lower_bound,
            norm_eps=self.o_norm.eps,
            output=output,
        )
        if query_start_loc is None:
            flashinfer_fused_kda_decode(state_indices=state_indices, **kwargs)
        else:
            flashinfer_packed_fused_kda_decode(
                state_indices=state_indices.contiguous(),
                query_start_loc=query_start_loc,
                num_accepted_tokens=num_accepted_tokens,
                **kwargs,
            )

    def _flashinfer_prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        state: torch.Tensor,
        state_indices: torch.Tensor,
        has_initial_state: torch.Tensor,
        cu_seqlens: torch.Tensor,
        metadata: GDNAttentionMetadata,
        out: torch.Tensor | None,
        checkpoint: MambaPrefillCheckpointMetadata | None = None,
        raw_qkv: torch.Tensor | None = None,
        conv_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """FlashInfer's CuTe DSL chunked prefill from the raw gate and beta
        logits, reading and writing the recurrent states in place at
        `state_indices`. Writes `out` (a new buffer when `None`) and returns
        it."""
        # FlashInfer has no has-initial-state flag: zero the slots of fresh
        # sequences first (the others zero the unused null slot).
        state.index_fill_(
            0, torch.where(has_initial_state, NULL_BLOCK_ID, state_indices).long(), 0
        )
        if out is None:
            out = torch.empty_like(q)
        # With speculative decoding the slots are column 0 of the
        # [N, 1 + num_spec] block table, which FlashInfer rejects.
        state_indices = state_indices.contiguous()
        if q.size(1) == 1:
            assert checkpoint is None
            # FlashInfer's prefill needs two tokens; one is a decode step.
            fused_recurrent_kda(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=state,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu_seqlens,
                ssm_state_indices=state_indices,
                out=out,
                sigmoid_beta=True,
                a_log=self.A_log,
                g_bias=self.dt_bias,
                compute_gate=True,
                lower_bound=self.kda_lower_bound,
            )
            return out
        assert self.kda_lower_bound is not None
        plan = metadata.flashinfer_checkpoint_plan if checkpoint is not None else None
        state_checkpoints: torch.Tensor | None = None
        if checkpoint is not None:
            assert plan is not None and plan.slots is not None
            assert self._flashinfer_checkpoint_spec is not None
            (state_checkpoints,) = current_workspace_manager().get_simultaneous(
                self._flashinfer_checkpoint_spec
            )
            state_checkpoints = state_checkpoints[: plan.num_checkpoints]
        flashinfer_recurrent_kda(
            q=q.contiguous(),
            k=k.contiguous(),
            v=v.contiguous(),
            g=g.contiguous(),
            beta=beta.contiguous(),
            A_log=self.A_log.view(-1),
            dt_bias=self.dt_bias,
            scale=q.shape[-1] ** -0.5,
            initial_state=state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            lower_bound=self.kda_lower_bound,
            cu_seqlens=_int64_cu_seqlens(metadata, cu_seqlens),
            ssm_state_indices=state_indices,
            output=out,
            beta_is_logit=True,
            state_checkpoints=state_checkpoints,
            checkpoint_cu_starts=plan.cu_starts if plan is not None else None,
            checkpoint_every_n_tokens=plan.every_n_tokens if plan is not None else 0,
            checkpoint_state_indices=plan.slots if plan is not None else None,
            backend="cute-dsl",
        )
        if checkpoint is not None:
            assert self._checkpoint_exporter is not None
            assert raw_qkv is not None and conv_state is not None and plan is not None
            self._checkpoint_exporter.export(
                checkpoint,
                raw_qkv=raw_qkv,
                conv_state=conv_state,
                recurrent_checkpoint=state_checkpoints,
                recurrent_state=state,
                cu_seqlens=cu_seqlens,
                recurrent_rows=plan.rows,
            )
        return out

    @eager_break_during_capture
    def _forward(
        self,
        qkv_proj_states: torch.Tensor,
        g1: torch.Tensor,
        beta: torch.Tensor,
        core_attn_out: torch.Tensor,
        g2: torch.Tensor,
    ) -> None:
        """With `_norm_in_forward`, also applies the gated RMSNorm `forward` skips."""
        forward_context = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata

        attn_metadata_narrowed = None
        if attn_metadata_raw is not None:
            assert isinstance(attn_metadata_raw, dict)
            attn_metadata_narrowed = attn_metadata_raw.get(self.prefix)
        if attn_metadata_narrowed is None:
            # Profile/warmup dummy runs may omit mamba-family metadata. They
            # still norm, as forward does for other layers, so the profiled
            # memory matches a real step.
            if self._use_aiter_decode:
                core_attn_out.copy_(self.o_norm(core_attn_out, g2))
            return
        assert isinstance(attn_metadata_narrowed, GDNAttentionMetadata)
        has_initial_state = attn_metadata_narrowed.has_initial_state
        non_spec_query_start_loc = attn_metadata_narrowed.non_spec_query_start_loc
        non_spec_state_indices_tensor = (
            attn_metadata_narrowed.non_spec_state_indices_tensor
        )  # noqa: E501
        num_actual_tokens = attn_metadata_narrowed.num_actual_tokens
        # Spec-decode metadata (all None when speculative decoding is disabled).
        spec_sequence_masks = attn_metadata_narrowed.spec_sequence_masks
        spec_query_start_loc = attn_metadata_narrowed.spec_query_start_loc
        spec_state_indices_tensor = attn_metadata_narrowed.spec_state_indices_tensor
        spec_token_indx = attn_metadata_narrowed.spec_token_indx
        non_spec_token_indx = attn_metadata_narrowed.non_spec_token_indx
        num_accepted_tokens = attn_metadata_narrowed.num_accepted_tokens
        num_spec_decodes = attn_metadata_narrowed.num_spec_decodes
        use_spec = spec_sequence_masks is not None and num_spec_decodes > 0
        # Safe-gate checkpoints use the bounded sigmoid variant.
        safe_gate = self.kda_safe_gate
        lower_bound = self.kda_lower_bound
        constant_caches = self.kv_cache

        qkv_proj_states = qkv_proj_states[:num_actual_tokens]
        g1 = g1[:, :num_actual_tokens]
        beta = beta[:, :num_actual_tokens]

        (conv_state, recurrent_state) = constant_caches
        # conv_state must be (..., dim, width-1) for the conv kernels.
        # DS layout stores it that way directly; SD layout needs a transpose.
        # Layout is process-global and resolved once at init (see __init__).
        if not self._conv_state_dim_first:
            conv_state = conv_state.transpose(-1, -2)

        # One merged short-conv over q|k|v instead of three separate calls. The
        # 1D conv is independent per channel, so concatenating q/k/v along the
        # channel dim and running a single causal_conv1d is bit-identical to
        # three calls. conv_state is already stored as the merged q|k|v state.
        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(-1)
        )
        conv_bias = self.conv1d.bias

        num_fused_decodes = self._flashinfer_decode_rows(
            attn_metadata_narrowed,
            qkv_proj_states,
            g1,
            beta,
            g2,
            core_attn_out,
            conv_state,
            recurrent_state,
        )
        if num_fused_decodes and attn_metadata_narrowed.num_prefills == 0:
            return

        num_decodes = attn_metadata_narrowed.num_decodes
        if (
            self._use_aiter_decode
            and attn_metadata_narrowed.num_prefills == 0
            and num_decodes > 0
        ):
            # One launch for the conv update, recurrence and gated RMSNorm
            # (_use_aiter_decode implies no spec decode). The [N, 1] indices: the
            # block-table column can be strided, which the flat form rejects.
            assert non_spec_state_indices_tensor is not None
            assert self.decode_conv1d_weight is not None
            state_indices = non_spec_state_indices_tensor[:num_decodes].unsqueeze(1)
            rocm_aiter_ops.kda_fused_recurrent_packed_decode(
                mixed_qkv=qkv_proj_states[:num_decodes],
                g=g1[0, :num_decodes],
                beta=beta[0, :num_decodes],
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                lower_bound=lower_bound,
                initial_state=recurrent_state,
                ssm_state_indices=state_indices,
                conv_state=conv_state,
                conv_weight=self.decode_conv1d_weight,
                out_gate=g2[:num_decodes],
                norm_weight=self.o_norm.weight,
                norm_eps=self.o_norm.eps,
                out=core_attn_out[0, :num_decodes],
            )
            return

        # Split projections / gating into spec (draft-verify) and non-spec token
        # groups when speculative decoding is active. Spec tokens carry
        # num_spec+1 recurrent-state columns each and are advanced with
        # num_accepted_tokens for rejection-sampling rollback; non-spec tokens
        # are one-per-request. Mirrors olmo_gdn_linear_attn.py. Projections are
        # [n, *] (token dim 0); g1/beta are [1, n, h, d] (token dim 1).
        if use_spec:
            # In a pure spec-verify step (no non-spec tokens) the metadata
            # builder sets spec_token_indx = arange(num_actual_tokens), making
            # the index_select calls below identity copies. Skip them on this
            # steady-state decode hot path. The outputs alias the inputs here;
            # the downstream conv/recurrent kernels read them without mutating
            # in place, so the aliasing is safe.
            if non_spec_token_indx is None or non_spec_token_indx.numel() == 0:
                qkv_spec = qkv_proj_states
                g1_spec = g1
                beta_spec = beta
            else:
                qkv_spec = qkv_proj_states.index_select(0, spec_token_indx)
                g1_spec = g1.index_select(1, spec_token_indx)
                beta_spec = beta.index_select(1, spec_token_indx)
            if non_spec_token_indx is not None and non_spec_token_indx.numel() > 0:
                qkv_ns = qkv_proj_states.index_select(0, non_spec_token_indx)
                g1_ns = g1.index_select(1, non_spec_token_indx)
                beta_ns = beta.index_select(1, non_spec_token_indx)
            else:
                qkv_ns = g1_ns = beta_ns = None
        else:
            qkv_spec = g1_spec = beta_spec = None
            qkv_ns, g1_ns, beta_ns = qkv_proj_states, g1, beta

        # --- causal conv1d: spec (draft-verify) path ---
        if use_spec:
            assert spec_state_indices_tensor is not None
            assert num_accepted_tokens is not None
            conv_idx = spec_state_indices_tensor[:, 0][:num_spec_decodes]
            conv_mql = spec_state_indices_tensor.size(-1)
            qkv_spec = causal_conv1d_update(
                qkv_spec,
                conv_state,
                conv_weights,
                conv_bias,
                activation="silu",
                conv_state_indices=conv_idx,
                num_accepted_tokens=num_accepted_tokens,
                query_start_loc=spec_query_start_loc,
                max_query_len=conv_mql,
            )
            q_spec, k_spec, v_spec = qkv_spec.split(self.local_projection_size, dim=-1)

        # --- causal conv1d: non-spec path (prefill or plain decode) ---
        raw_qkv_ns = qkv_ns
        q_ns = k_ns = v_ns = None
        conv_cache_indices = non_spec_state_indices_tensor
        prefill_query_start_loc = non_spec_query_start_loc
        prefill_state_indices = non_spec_state_indices_tensor
        prefill_has_initial_state = has_initial_state
        if num_fused_decodes:
            # Mixed step: the conv skips the decode rows FlashInfer ran (null
            # slots) and the prefill kernel sees the builder's prefill tail.
            assert non_spec_state_indices_tensor is not None
            conv_cache_indices = non_spec_state_indices_tensor.clone()
            conv_cache_indices[:num_fused_decodes] = NULL_BLOCK_ID
            prefill_query_start_loc = attn_metadata_narrowed.prefill_query_start_loc
            prefill_state_indices = attn_metadata_narrowed.prefill_state_indices
            prefill_has_initial_state = attn_metadata_narrowed.prefill_has_initial_state
        if attn_metadata_narrowed.num_prefills > 0:
            assert qkv_ns is not None
            assert conv_cache_indices is not None
            q_ns, k_ns, v_ns = self._prefill_conv(
                qkv_ns,
                conv_weights,
                conv_bias,
                conv_state,
                conv_cache_indices,
                attn_metadata_narrowed,
            )
        elif attn_metadata_narrowed.num_decodes > 0:
            assert non_spec_state_indices_tensor is not None
            decode_conv_indices = non_spec_state_indices_tensor[
                : attn_metadata_narrowed.num_decodes
            ]
            qkv_ns = causal_conv1d_update(
                qkv_ns,
                conv_state,
                conv_weights,
                conv_bias,
                activation="silu",
                conv_state_indices=decode_conv_indices,
            )
            q_ns, k_ns, v_ns = qkv_ns.split(self.local_projection_size, dim=-1)

        def _rearr(x):
            return x.reshape(1, -1, self.local_num_heads, self.head_dim)

        # --- core attention: spec (draft-verify) path ---
        core_attn_out_spec = None
        # In a pure spec-verify step (no non-spec tokens) the recurrent kernel
        # can write straight into the layer output buffer, skipping the
        # fresh allocation + copy below. Mixed steps must scatter via
        # spec_token_indx, so they keep the kernel-managed output.
        spec_out = (
            core_attn_out[0, :num_actual_tokens].unsqueeze(0)
            if non_spec_token_indx is None or non_spec_token_indx.numel() == 0
            else None
        )
        if use_spec:
            assert spec_state_indices_tensor is not None
            assert num_accepted_tokens is not None
            assert spec_query_start_loc is not None
            # Gate computed inside the recurrent kernel (COMPUTE_GATE) from
            # raw g1 — replicates fused_kda_gate's arithmetic bit-for-bit and
            # skips its launch + fp32 [n, H, D] intermediate per layer.
            core_attn_out_spec, _ = fused_recurrent_kda(
                q=_rearr(q_spec),
                k=_rearr(k_spec),
                v=_rearr(v_spec),
                g=g1_spec,
                beta=beta_spec,
                initial_state=recurrent_state,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=spec_query_start_loc[: num_spec_decodes + 1],
                ssm_state_indices=spec_state_indices_tensor,
                num_accepted_tokens=num_accepted_tokens,
                out=spec_out,
                sigmoid_beta=True,
                a_log=self.A_log,
                g_bias=self.dt_bias,
                compute_gate=True,
                lower_bound=lower_bound,
            )

        # --- core attention: non-spec path (prefill or plain decode) ---
        core_attn_out_non_spec = None
        # The plain-decode recurrent kernel and the FlashKDA prefill kernels (steps
        # without spec tokens) write straight into the layer output buffer; the
        # Triton chunk path cannot, so this stays None there and the merge copy
        # below runs as before.
        ns_out = None
        if attn_metadata_narrowed.num_prefills > 0:
            assert q_ns is not None and k_ns is not None and v_ns is not None
            assert g1_ns is not None and beta_ns is not None
            assert prefill_query_start_loc is not None
            assert prefill_state_indices is not None
            assert prefill_has_initial_state is not None
            # Without the decode rows FlashInfer ran (none outside mixed steps).
            q_ns, k_ns, v_ns = (t[num_fused_decodes:] for t in (q_ns, k_ns, v_ns))
            g1_ns = g1_ns[:, num_fused_decodes:]
            beta_ns = beta_ns[:, num_fused_decodes:]
            q_p, k_p, v_p = _rearr(q_ns), _rearr(k_ns), _rearr(v_ns)
            if self.kda_prefill_backend != "triton" and not use_spec:
                # FlashInfer / FlashKDA write a non-spec step straight into the
                # layer output (dense token order, no merge copy); a step with
                # spec-decode tokens gets its own buffer, scattered below.
                ns_out = core_attn_out[:, num_fused_decodes:num_actual_tokens]
            if _aiter_flashkda_runs_prefill(
                self.kda_prefill_backend, attn_metadata_narrowed
            ):
                # AITER reads and updates the paged recurrent state in place, so
                # there is no gather or scatter. It writes straight into the
                # layer output (ns_out above), or into its own buffer in a step
                # with spec tokens.
                aiter_cu_seqlens = prefill_query_start_loc
                aiter_state_indices = prefill_state_indices
                aiter_has_initial_state = prefill_has_initial_state
                aiter_query_lens = attn_metadata_narrowed.non_spec_query_lens_cpu
                nd_tok = 0
                if (
                    attn_metadata_narrowed.num_decodes > 0
                    and num_fused_decodes == 0
                    and attn_metadata_narrowed.checkpoint is None
                ):
                    # Decodes lead the batch. FlashKDA counts each one as a
                    # sequence when it sizes its segments, so they take the
                    # recurrent kernel and only the prefill rows go to AITER. A
                    # checkpoint's rows cover every request, so a step with one
                    # keeps its decodes in the prefill.
                    num_decodes = attn_metadata_narrowed.num_decodes
                    nd_tok = attn_metadata_narrowed.num_decode_tokens
                    assert ns_out is not None
                    assert non_spec_query_start_loc is not None
                    assert non_spec_state_indices_tensor is not None
                    aiter_cu_seqlens = attn_metadata_narrowed.prefill_query_start_loc
                    aiter_state_indices = attn_metadata_narrowed.prefill_state_indices
                    aiter_has_initial_state = (
                        attn_metadata_narrowed.prefill_has_initial_state
                    )
                    assert aiter_cu_seqlens is not None
                    assert aiter_state_indices is not None
                    assert aiter_has_initial_state is not None
                    if aiter_query_lens is not None:
                        # One entry per row of aiter_cu_seqlens.
                        aiter_query_lens = aiter_query_lens[num_decodes:]
                    fused_recurrent_kda(
                        q=q_p[:, :nd_tok],
                        k=k_p[:, :nd_tok],
                        v=v_p[:, :nd_tok],
                        g=g1_ns[:, :nd_tok],
                        beta=beta_ns[:, :nd_tok],
                        initial_state=recurrent_state,
                        use_qk_l2norm_in_kernel=True,
                        cu_seqlens=non_spec_query_start_loc[: num_decodes + 1],
                        ssm_state_indices=non_spec_state_indices_tensor[:num_decodes],
                        out=ns_out[:, :nd_tok],
                        sigmoid_beta=True,
                        a_log=self.A_log,
                        g_bias=self.dt_bias,
                        compute_gate=True,
                        lower_bound=lower_bound,
                    )
                aiter_out = self._aiter_flashkda_prefill(
                    q=q_p[:, nd_tok:],
                    k=k_p[:, nd_tok:],
                    v=v_p[:, nd_tok:],
                    g=g1_ns[:, nd_tok:],
                    beta=beta_ns[:, nd_tok:],
                    cu_seqlens=aiter_cu_seqlens,
                    state_indices=aiter_state_indices,
                    has_initial_state=aiter_has_initial_state,
                    out=(
                        ns_out[:, nd_tok:]
                        if ns_out is not None
                        else v_p.new_empty(v_p.shape)
                    ),
                    query_lens_cpu=aiter_query_lens,
                    checkpoint=attn_metadata_narrowed.checkpoint,
                    raw_qkv=raw_qkv_ns,
                    conv_state=conv_state,
                    recurrent_state=recurrent_state,
                )
                # With the decodes, ns_out holds the whole non-spec output.
                core_attn_out_non_spec = aiter_out if ns_out is None else ns_out
            elif self.kda_prefill_backend == "flashinfer":
                # In place on the state pool: no gather / scatter.
                core_attn_out_non_spec = self._flashinfer_prefill(
                    q=q_p,
                    k=k_p,
                    v=v_p,
                    g=g1_ns,
                    beta=beta_ns,
                    state=recurrent_state,
                    state_indices=prefill_state_indices,
                    has_initial_state=prefill_has_initial_state,
                    cu_seqlens=prefill_query_start_loc,
                    metadata=attn_metadata_narrowed,
                    out=ns_out,
                    checkpoint=attn_metadata_narrowed.checkpoint,
                    raw_qkv=raw_qkv_ns,
                    conv_state=conv_state,
                )
            else:
                initial_state = gather_initial_states(
                    recurrent_state, prefill_state_indices, prefill_has_initial_state
                )
                if self.kda_prefill_backend == "flashkda":
                    core_attn_out_non_spec, last_recurrent_state = (
                        self._flashkda_prefill(
                            q=q_p,
                            k=k_p,
                            v=v_p,
                            g=g1_ns,
                            beta=beta_ns,
                            initial_state=initial_state,
                            cu_seqlens=prefill_query_start_loc,
                            out=ns_out,
                            checkpoint=attn_metadata_narrowed.checkpoint,
                            raw_qkv=raw_qkv_ns,
                            conv_state=conv_state,
                            recurrent_state=recurrent_state,
                        )
                    )
                else:
                    checkpoint = attn_metadata_narrowed.checkpoint
                    checkpoint_state, checkpoint_offsets = (
                        get_triton_kda_checkpoint_buffer(
                            checkpoint,
                            self._triton_checkpoint_spec,
                            initial_state.shape[0],
                        )
                    )
                    core_attn_out_non_spec, last_recurrent_state = (
                        chunk_kda_with_fused_gate(
                            q=q_p,
                            k=k_p,
                            v=v_p,
                            raw_g=g1_ns,
                            # Chunk path wants the pre-sigmoided fp32 beta (its
                            # kernels don't sigmoid); beta_ns is raw bf16.
                            beta=_cast_sigmoid(beta_ns.squeeze(0)).unsqueeze(0),
                            A_log=self.A_log,
                            g_bias=self.dt_bias,
                            initial_state=initial_state,
                            output_final_state=True,
                            use_qk_l2norm_in_kernel=True,
                            cu_seqlens=prefill_query_start_loc,
                            safe_gate=safe_gate,
                            lower_bound=lower_bound,
                            checkpoint_state=checkpoint_state,
                            checkpoint_offsets=checkpoint_offsets,
                        )
                    )
                    if checkpoint is not None:
                        assert self._checkpoint_exporter is not None
                        self._checkpoint_exporter.export(
                            checkpoint,
                            raw_qkv=raw_qkv_ns,
                            conv_state=conv_state,
                            recurrent_checkpoint=checkpoint_state,
                            recurrent_state=recurrent_state,
                            cu_seqlens=prefill_query_start_loc,
                        )
                # Init cache
                scatter_states(
                    recurrent_state, last_recurrent_state, prefill_state_indices
                )
        elif attn_metadata_narrowed.num_decodes > 0:
            assert non_spec_query_start_loc is not None
            assert non_spec_state_indices_tensor is not None
            # Plain decode step (no spec tokens): token order is dense, so the
            # kernel can write straight into the layer output buffer. A mixed
            # step scatters non-spec output via non_spec_token_indx instead.
            # Gate computed in-kernel (COMPUTE_GATE), beta sigmoided in-kernel.
            if not use_spec:
                ns_out = spec_out
            core_attn_out_non_spec, _ = fused_recurrent_kda(
                q=_rearr(q_ns),
                k=_rearr(k_ns),
                v=_rearr(v_ns),
                g=g1_ns,
                beta=beta_ns,
                initial_state=recurrent_state,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=non_spec_query_start_loc[
                    : attn_metadata_narrowed.num_decodes + 1
                ],
                ssm_state_indices=non_spec_state_indices_tensor,
                out=ns_out,
                sigmoid_beta=True,
                a_log=self.A_log,
                g_bias=self.dt_bias,
                compute_gate=True,
                lower_bound=lower_bound,
            )

        # --- merge spec / non-spec outputs back into token order ---
        if use_spec and core_attn_out_non_spec is not None:
            assert core_attn_out_spec is not None
            core_attn_out.index_copy_(1, spec_token_indx, core_attn_out_spec)
            core_attn_out.index_copy_(1, non_spec_token_indx, core_attn_out_non_spec)
        elif use_spec:
            assert core_attn_out_spec is not None
            if spec_out is None:
                core_attn_out[0, :num_actual_tokens] = core_attn_out_spec.squeeze(0)
        else:
            assert core_attn_out_non_spec is not None
            if ns_out is None:
                core_attn_out[0, num_fused_decodes:num_actual_tokens] = (
                    core_attn_out_non_spec[0, : num_actual_tokens - num_fused_decodes]
                )
        if self._norm_in_forward:
            # Rows from the fused decode kernel are normed already.
            live_out = core_attn_out[:, num_fused_decodes:num_actual_tokens]
            normed = self.o_norm(live_out, g2[num_fused_decodes:num_actual_tokens])
            if normed.data_ptr() != live_out.data_ptr():
                live_out.copy_(normed)
