# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gated DeltaProduct (GDP) linear-attention mixer for Nemotron Shortcut.

GDP is a gated delta rule that takes `gdp_num_householder` delta steps per
token. It reuses the GDN attention backend for its metadata and FlashInfer's
GDP kernels: `gdp_prefill.chunk_gated_delta_product` for prefill and
`cake_gdp.cake_gated_delta_product_mtp` for decode and speculative verify.
Where it serves the layer's shapes, the MTP verify runs the CUDA recurrence of
gdp_recur.py instead.
With `--use-replayssm`, cuDNN prefill updates the replay checkpoint in place.
Decode and speculative verify run on
`gdp_conv_replay_decode.gdp_conv_replay` instead (see `gdp_replay.py`), which
also applies the layer's gated norm; prefill rows take the same norm from
`gdp_conv_replay_decode.gdp_gated_rmsnorm`.
"""

import bisect
import functools
import importlib
import inspect
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from itertools import accumulate
from typing import Any, Self, cast

import torch
from torch import nn
from torch.fx.node import has_side_effect
from transformers import PreTrainedConfig
from typing_extensions import override

from vllm.config import CacheConfig, ModelConfig, VllmConfig, get_current_vllm_config
from vllm.config.cache import MambaDType, MambaSSMDType
from vllm.config.model import ModelDType
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.distributed.utils import divide
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNormGated
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mamba.abstract import (
    MambaBase,
    ReplaySSMPlan,
    get_mamba_prefill_checkpoint_alignment,
)
from vllm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointExporter,
    MambaPrefillCheckpointMetadata,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    create_conv_temporal_state_spec,
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader
from vllm.model_executor.utils import refill_derived, set_weight_attrs
from vllm.model_executor.warmup.jit_warmup import VllmJitKernel
from vllm.models.nemotron_shortcut.nvidia import (
    gdp_conv_l2norm,
    gdp_front,
    gdp_pdl,
    gdp_prefill_fast,
    gdp_recur,
    gdp_series,
    gdp_splitgather,
    mixfork,
    resid_quant,
)
from vllm.models.nemotron_shortcut.nvidia.gdp_splitnorm import split_heads_l2norm
from vllm.models.nemotron_shortcut.nvidia.mixed_fast import (
    CakeMtpLauncher,
    gdp_gates,
    gdp_spec_first_split,
    metadata_cached,
)
from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd
from vllm.utils.math_utils import round_down
from vllm.utils.torch_utils import (
    STR_DTYPE_TO_TORCH_DTYPE,
    async_tensor_h2d,
    direct_register_custom_op,
    get_kv_cache_torch_dtype,
)
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import (
    KVCacheGroup,
    KVCacheLayerConfig,
    get_reusable_prefix_length,
    is_mamba_prefill_checkpoint_valid,
)
from vllm.v1.request import Request, RequestStatus
from vllm.v1.worker.gpu.spec_decode.speculator_config import DraftModelSpeculatorConfig

from .gdp_replay import (
    FLUSH_MIN,
    GDP_REPLAY_ROUNDING,
    GdpReplayPage,
    GdpReplayPlanner,
    GdpReplayStep,
    make_gdp_materializer,
    prefill_gates,
)

logger = init_logger(__name__)


def gdp_state_dtype(
    model_dtype: ModelDType | torch.dtype,
    mamba_cache_dtype: MambaDType,
    mamba_ssm_cache_dtype: MambaSSMDType = "auto",
) -> tuple[torch.dtype, torch.dtype]:
    """Without replay the GDP decode kernels require FP32 state."""
    conv_state_dtype = get_kv_cache_torch_dtype(mamba_cache_dtype, model_dtype)
    if mamba_ssm_cache_dtype in ("float16", "bfloat16"):
        raise ValueError(
            f"GDP state dtype {mamba_ssm_cache_dtype} requires replay decode. "
            "Enable --use-replayssm or use --mamba-ssm-cache-dtype float32."
        )
    if mamba_ssm_cache_dtype not in ("auto", "float32"):
        raise ValueError(
            "Gated DeltaProduct recurrent state supports only auto and "
            f"float32; got {mamba_ssm_cache_dtype}"
        )
    return (conv_state_dtype, torch.float32)


def gdp_state_shape(
    tp_world_size: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    conv_kernel_size: int,
    num_householder: int,
    num_spec: int = 0,
) -> tuple[tuple[int, int], tuple[int, int, int]]:
    """GDP takes `num_householder` delta steps per token.

    Keys and values are projected per householder, so the conv widens; the
    recurrent state is a rank-`num_householder` transition of the same matrix
    and keeps the gated delta net shape.
    """
    conv_dim = divide(
        head_k_dim * num_k_heads * (1 + num_householder)
        + head_v_dim * num_v_heads * num_householder,
        tp_world_size,
    )
    state_len = conv_kernel_size - 1 + num_spec
    conv_state_shape = (
        (conv_dim, state_len) if is_conv_state_dim_first() else (state_len, conv_dim)
    )
    temporal_state_shape = (
        divide(num_v_heads, tp_world_size),
        head_v_dim,
        head_k_dim,
    )
    return conv_state_shape, temporal_state_shape


# Conv rows FlashInfer's gdp_conv_replay was tuned with, per tokens per step T.
_GDP_REPLAY_CONV_ROWS = {1: 4, 2: 4, 3: 8, 4: 8, 5: 8, 6: 8, 7: 12, 8: 12}


def gdp_replay_conv_rows(tokens: int) -> int:
    """Conv ring rows for steps of up to `tokens` tokens (FlashInfer's
    `gdp_conv_replay_decode.conv_state_rows`)."""
    if tokens not in _GDP_REPLAY_CONV_ROWS:
        raise ValueError(f"GDP replay runs 1..8 tokens per step; got {tokens}")
    return _GDP_REPLAY_CONV_ROWS[tokens]


def gdp_replay_ring_slots(tokens: int) -> int:
    """K / U / g ring slots per bank for steps of up to `tokens` tokens: 8 + T
    (FlashInfer's `gdp_conv_replay_decode.hist_slots`)."""
    if tokens not in _GDP_REPLAY_CONV_ROWS:
        raise ValueError(f"GDP replay runs 1..8 tokens per step; got {tokens}")
    return 8 + tokens


def gdp_replay_state_dtype(
    model_dtype: ModelDType | torch.dtype,
    mamba_cache_dtype: MambaDType,
    mamba_ssm_cache_dtype: MambaSSMDType = "auto",
) -> GdpReplayPage[torch.dtype]:
    """Dtypes of the replay page, in `gdp_replay_state_shape` order: conv ring,
    checkpoint, K ring, U ring, g ring and aligned trackers. Auto selects FP16."""
    conv_state_dtype = get_kv_cache_torch_dtype(mamba_cache_dtype, model_dtype)
    if mamba_ssm_cache_dtype == "auto":
        checkpoint_dtype = torch.float16
    elif mamba_ssm_cache_dtype in ("float16", "bfloat16", "float32"):
        checkpoint_dtype = STR_DTYPE_TO_TORCH_DTYPE[mamba_ssm_cache_dtype]
    else:
        raise ValueError(
            "GDP replay checkpoint supports only auto, float16, bfloat16 and "
            f"float32; got {mamba_ssm_cache_dtype}"
        )
    return GdpReplayPage(
        conv=conv_state_dtype,
        checkpoint=checkpoint_dtype,
        k_ring=torch.float16,
        u_ring=torch.float16,
        g_ring=torch.float32,
        trackers=torch.int32,
    )


def gdp_replay_state_shape(
    tp_world_size: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    conv_kernel_size: int,
    num_householder: int,
    num_spec: int = 0,
) -> GdpReplayPage[tuple[int, ...]]:
    """One block per request, with token-major conv and two history banks."""
    if is_conv_state_dim_first():
        raise ValueError(
            "GDP replay needs the token-major (SD) conv state; unset "
            "VLLM_SSM_CONV_STATE_LAYOUT=DS"
        )
    conv_shape, temporal_shape = gdp_state_shape(
        tp_world_size,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        conv_kernel_size,
        num_householder,
    )
    tokens = 1 + num_spec
    ring = gdp_replay_ring_slots(tokens)
    heads = temporal_shape[0]
    return GdpReplayPage(
        conv=(gdp_replay_conv_rows(tokens), conv_shape[1]),
        checkpoint=temporal_shape,
        k_ring=(heads, 2, ring, num_householder, head_k_dim),
        u_ring=(heads, 2, ring, num_householder, head_v_dim),
        g_ring=(heads, 2, ring),
        trackers=(4,),
    )


def gdp_conv_parts(
    tp_world_size: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    num_householder: int,
) -> dict[str, int]:
    """This rank's channels of each part of the conv state, in memory order:
    `num_householder` values, `num_householder` keys, then the query. Each part
    is sharded across TP by heads."""
    value = divide(num_v_heads, tp_world_size) * head_v_dim
    key = divide(num_k_heads, tp_world_size) * head_k_dim
    return {
        **{f"v{i}": value for i in range(num_householder)},
        **{f"k{i}": key for i in range(num_householder)},
        "q": key,
    }


# FlashInfer's GDP kernels: the module, the function the mixer calls, and the
# keywords it passes that older builds lack (until vLLM pins a FlashInfer with
# flashinfer-ai/flashinfer#10771). Replay uses cuDNN directly for prefill.
_GDP_KERNELS = (
    ("flashinfer.gdp_prefill", "chunk_gated_delta_product", ()),
    ("flashinfer.cake_gdp", "cake_gated_delta_product_mtp", ()),
)
_GDP_REPLAY_KERNELS = (
    (
        "flashinfer.gdp_conv_replay_decode",
        "gdp_conv_replay",
        ("lower_bound", "stochastic_rounding"),
    ),
    ("flashinfer.gdp_conv_replay_decode", "gdp_gated_rmsnorm", ()),
    ("flashinfer.gdp_conv_replay_decode", "gdp_conv_replay_materialize_tables", ()),
    (
        "flashinfer.gdp_conv_replay_decode",
        "gdp_conv_replay_materialize",
        ("stochastic_rounding",),
    ),
)


@functools.cache
def missing_gdp_kernels(replay: bool = False) -> tuple[str, ...]:
    """The FlashInfer GDP kernels for the selected path that this
    FlashInfer does not have: a module it cannot import, or one without the
    function or its keywords. Any other error while a module loads raises."""
    missing = []
    for module_name, name, keywords in _GDP_REPLAY_KERNELS if replay else _GDP_KERNELS:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            module = None
        kernel = getattr(module, name, None)
        if kernel is None:
            missing.append(f"{module_name}.{name}")
        elif not set(keywords) <= inspect.signature(kernel).parameters.keys():
            missing.append(f"{module_name}.{name}({', '.join(keywords)})")
    return tuple(missing)


def gdp_prefill(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    out: torch.Tensor | None = None,
    gates: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked GDP prefill over packed sequences: the outputs and each
    sequence's final state. `key`, `value` and `beta` hold each token's
    Householder steps on dim 1 ([tokens, steps, heads, ...]); q/k are already
    L2-normalized; `decay` is the log-space decay. `gates`, if given, are the
    kernel's (g, beta) already computed (mixed_fast.gdp_gates); `decay` and
    `beta` are then unused."""
    # FlashInfer takes a token's steps as consecutive sub-token rows and the
    # decay in linear space, whose neutral value is 1.
    return gdp_prefill_fast.gdp_prefill(
        query,
        key.flatten(0, 1),
        value.flatten(0, 1),
        decay.exp() if gates is None else gates[0],
        beta.flatten(0, 1).float() if gates is None else gates[1].flatten(0, 1),
        key.size(1),
        initial_state,
        cu_seqlens,
        out,
    )


# The most sequences a warm-up prefill step holds. Past it a step of the largest
# token count averages under max_num_batched_tokens / 64 tokens per sequence,
# where cuDNN neither chains nor splits off a tail.
_WARMUP_MAX_SEQS = 64


class GdpPrefillPlans(VllmJitKernel["GdpPrefillPlans.CompileKey"]):
    """Builds the cuDNN GDP prefill kernels of every plan a prefill step can take.

    cuDNN picks a prefill plan's scheme (chained pieces, a tail launch or
    neither) from the step's sequences and tokens, and compiles it on the first
    step that takes it. Compiling mid-serving stalls that step, and under DP
    every other rank with it. The warm-up runs one prefill per sequence count
    up to `_WARMUP_MAX_SEQS`, at the largest step's tokens, so each scheme
    compiles at startup.
    """

    @dataclass(frozen=True)
    class CompileKey:
        num_seqs: int
        num_tokens: int
        heads: int
        head_dim: int
        key_head_dim: int
        num_householder: int
        dtype: torch.dtype
        replay_dtype: torch.dtype | None = None

    def get_warmup_keys(
        self,
        *,
        heads: int,
        head_dim: int,
        key_head_dim: int,
        num_householder: int,
        dtype: torch.dtype,
        max_num_seqs: int,
        max_num_tokens: int,
        replay_dtype: torch.dtype | None = None,
    ) -> list[CompileKey]:
        """One key per sequence count a step of `max_num_tokens` can hold."""
        max_seqs = min(max_num_seqs, max_num_tokens, _WARMUP_MAX_SEQS)
        return [
            self.CompileKey(
                num_seqs,
                max_num_tokens,
                heads,
                head_dim,
                key_head_dim,
                num_householder,
                dtype,
                replay_dtype,
            )
            for num_seqs in range(1, max_seqs + 1)
        ]

    def compile(self, compile_key: CompileKey) -> None:
        tokens = compile_key.num_tokens
        seqs = compile_key.num_seqs
        heads = compile_key.heads
        steps = compile_key.num_householder
        options = dict(dtype=compile_key.dtype, device="cuda")
        # The mixer's operands, zero: unit decays and empty updates keep the
        # state, and so the outputs, finite.
        query = torch.zeros(tokens, heads, compile_key.key_head_dim, **options)
        key = torch.zeros(tokens, steps, heads, compile_key.key_head_dim, **options)
        value = torch.zeros(tokens, steps, heads, compile_key.head_dim, **options)
        beta = torch.zeros(tokens, steps, heads, **options)
        decay = torch.zeros(tokens, heads, dtype=torch.float32, device="cuda")
        state = torch.zeros(
            seqs,
            heads,
            compile_key.head_dim,
            compile_key.key_head_dim,
            dtype=compile_key.replay_dtype or torch.float32,
            device="cuda",
        )
        # Even sequences; the plan depends on their count and total only.
        cu_seqlens = torch.div(
            torch.arange(seqs + 1, device="cuda") * tokens, seqs, rounding_mode="floor"
        ).to(torch.int32)
        if compile_key.replay_dtype is None:
            gdp_prefill(query, key, value, decay, beta, state, cu_seqlens)
        else:
            gdp_series.gdp_prefill_indexed(
                query,
                key.flatten(0, 1),
                value.flatten(0, 1),
                decay.exp(),
                beta.flatten(0, 1).float(),
                steps,
                state,
                cu_seqlens,
                torch.empty(tokens, heads, compile_key.head_dim, **options),
                torch.arange(seqs, device="cuda", dtype=torch.int32),
            )


GDP_PREFILL_PLANS = GdpPrefillPlans()


def _pad_spec_window(t: torch.Tensor, dst: torch.Tensor, size: int) -> torch.Tensor:
    """Scatter ragged spec-decode tokens into a rectangular per-request block."""
    return t.new_zeros((size, *t.shape[1:])).index_copy_(0, dst, t)


def _spec_window_rows(
    query_start_loc: torch.Tensor, n_rows: int, batch: int, width: int
) -> torch.Tensor:
    """Each spec-decode token's row in the rectangular [batch, width] block."""
    starts = query_start_loc[:batch].long()
    lens = query_start_loc[1 : batch + 1].long() - starts
    # Without output_size, repeat_interleave reads lens.sum() back from the GPU,
    # which syncs and fails under graph capture; the windows hold n_rows tokens.
    rows = torch.repeat_interleave(
        torch.arange(batch, device=lens.device), lens, output_size=n_rows
    )
    offsets = torch.arange(n_rows, device=lens.device) - torch.repeat_interleave(
        starts, lens, output_size=n_rows
    )
    return rows * width + offsets


def _make_gdp_sharded_weight_loader(
    blocks: list[tuple[int, int]], tp_size: int, tp_rank: int
):
    """Shard a fused GDP projection by head rather than by flat column.

    `blocks` describes the checkpoint packing as `(rows, num_householder)` per
    block. Keys, values and betas are laid out householder-major, so a
    contiguous column shard would hand a rank a mixture of householder slots
    instead of a head subset; slice each householder separately so every rank
    gets the same heads from all of them.
    """
    for rows, householder in blocks:
        assert (rows // householder) % tp_size == 0, (
            "every GDP projection block must shard evenly across heads"
        )

    def weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        shards = []
        offset = 0
        for rows, householder in blocks:
            per_householder = rows // householder
            shard = per_householder // tp_size
            for j in range(householder):
                start = offset + j * per_householder + tp_rank * shard
                shards.append(loaded_weight[start : start + shard])
            offset += rows
        param.data.copy_(torch.cat(shards, dim=0).reshape(param.shape))

    return weight_loader


def gdp_in_proj_output_sizes(blocks: list[tuple[int, int]]) -> list[int]:
    """The fused GDP projection's slices: one per block, and one per
    householder for the householder-major blocks.

    A `MergedColumnParallelLinear` shards each slice contiguously, so every
    rank gets the same heads from every householder.
    """
    return [
        rows // householder for rows, householder in blocks for _ in range(householder)
    ]


@dataclass
class GdpCheckpointSplit:
    """A prefill's GDP recurrence cut at its rows' internal prefill checkpoints.

    Phase 1 runs every non-spec row, a checkpointed row only up to its
    checkpoint; phase 2 runs the checkpointed rows' tails from the state at the
    checkpoint. These are the GDP kernel calls of the two forward passes the
    scheduler runs without internal checkpoints (pass A ends at the
    checkpoint, pass B resumes there), so the recurrence matches them bit for
    bit while everything outside the GDP kernels runs once.
    """

    # Cumulative token counts of the phase-1 rows (one per non-spec row) and
    # of the phase-2 tails (one per checkpointed row), int32 like
    # query_start_loc.
    cu_seqlens_1: torch.Tensor
    cu_seqlens_2: torch.Tensor
    # [R2] int64: the non-spec row of each tail.
    rows_2: torch.Tensor
    num_tokens_1: int
    # int64 token gathers of the two phases; None when phase 1 is the prefix
    # [0, num_tokens_1) and phase 2 the rest (one checkpointed row, last).
    tokens_1: torch.Tensor | None
    tokens_2: torch.Tensor | None
    # [R] int64: each non-spec row's checkpoint row in the after-block series
    # of one whole-row call (gdp_series.py), and the series capacity; None
    # when an offset is off the series cadence.
    series_rows: torch.Tensor | None = None
    series_cap: int = 0
    # tokens_1 then tokens_2 as one tensor (they are its two slices); None
    # when they are None. The split gather's row map (gdp_splitgather.py).
    tokens: torch.Tensor | None = None
    # Inverse of tokens, with phase 2 starting at padded_n1(num_tokens_1).
    phase_rows: torch.Tensor | None = None
    num_phase_rows: int = 0


def plan_gdp_checkpoint_split(
    offsets: list[int], query_lens: list[int], device: torch.device
) -> GdpCheckpointSplit | None:
    """Lay out the two GDP phases from the per-row checkpoint offsets.

    Args:
        offsets: Each non-spec row's checkpoint offset into its query, 0 for
            none (`MambaPrefillCheckpointMetadata.offsets`).
        query_lens: Each non-spec row's query length.
        device: Device of the returned index tensors.

    """
    assert len(offsets) == len(query_lens)
    rows_2 = [i for i, offset in enumerate(offsets) if offset > 0]
    if not rows_2:
        return None
    starts = list(accumulate(query_lens, initial=0))
    lens_1 = [o if o > 0 else q for o, q in zip(offsets, query_lens)]
    lens_2 = [query_lens[i] - offsets[i] for i in rows_2]
    assert all(n > 0 for n in lens_2), "a checkpoint must lie inside its query"
    cu_1 = list(accumulate(lens_1, initial=0))
    cu_2 = list(accumulate(lens_2, initial=0))
    last = rows_2[0]
    contiguous = len(rows_2) == 1 and starts[last + 1] == starts[-1]
    tokens: list[int] = []
    phase_rows: list[int] = []
    num_tokens_1 = cu_1[-1]
    num_phase_rows = 0
    if not contiguous:
        phase_rows = [0] * starts[-1]
        for i, n in enumerate(lens_1):
            start = starts[i]
            tokens.extend(range(start, start + n))
            phase_rows[start : start + n] = range(cu_1[i], cu_1[i + 1])
        base = gdp_splitgather.padded_n1(num_tokens_1)
        for j, i in enumerate(rows_2):
            start, end = starts[i] + offsets[i], starts[i + 1]
            tokens.extend(range(start, end))
            phase_rows[start:end] = range(base + cu_2[j], base + cu_2[j + 1])
        num_phase_rows = base + cu_2[-1]
    cu = async_tensor_h2d(cu_1 + cu_2 + phase_rows, device=device, dtype=torch.int32)
    idx = async_tensor_h2d(rows_2 + tokens, device=device, dtype=torch.int64)
    tok = idx[len(rows_2) :]
    series = gdp_series.series_rows(offsets, query_lens)
    num_cu = len(cu_1) + len(cu_2)
    return GdpCheckpointSplit(
        cu_seqlens_1=cu[: len(cu_1)],
        cu_seqlens_2=cu[len(cu_1) : num_cu],
        rows_2=idx[: len(rows_2)],
        num_tokens_1=num_tokens_1,
        tokens_1=None if contiguous else tok[:num_tokens_1],
        tokens_2=None if contiguous else tok[num_tokens_1:],
        series_rows=None
        if series is None
        else async_tensor_h2d(series[0], device=device, dtype=torch.int64),
        series_cap=0 if series is None else series[1],
        tokens=None if contiguous else tok,
        phase_rows=None if contiguous else cu[num_cu:],
        num_phase_rows=num_phase_rows,
    )


# The chunked prefill gives bit-identical outputs and final states for
# operands at any 16-byte aligned address and rejects less aligned ones, so
# views at 16-byte alignment are passed as they are instead of copied. So do
# FlashInfer's decode kernel and its gate rows.
_GDP_IN_ALIGN = 16
# The process's CAKE launcher (mixed_fast.CakeMtpLauncher).
_CAKE_LAUNCHER: list = [None]


def _fresh_aligned(t: torch.Tensor) -> torch.Tensor:
    return t if t.data_ptr() % _GDP_IN_ALIGN == 0 else t.clone()


# Interleaved KV cache groups build separate lists for the same step. Match
# by identity within a group and by value across groups on the same device.
_GDP_SPLIT_CACHE: deque[
    tuple[list[int], list[int], torch.device, GdpCheckpointSplit | None]
] = deque(maxlen=8)


def _gdp_checkpoint_split(
    checkpoint: MambaPrefillCheckpointMetadata, device: torch.device
) -> GdpCheckpointSplit | None:
    offsets, query_lens = checkpoint.offsets, checkpoint.query_lens
    assert offsets is not None and query_lens is not None
    for cached_offsets, lengths, dev, split in reversed(_GDP_SPLIT_CACHE):
        if cached_offsets is offsets and lengths is query_lens and dev == device:
            return split
    for cached_offsets, lengths, dev, cached in reversed(_GDP_SPLIT_CACHE):
        if dev == device and cached_offsets == offsets and lengths == query_lens:
            split = cached
            break
    else:
        split = plan_gdp_checkpoint_split(offsets, query_lens, device)
    _GDP_SPLIT_CACHE.append((offsets, query_lens, device, split))
    return split


DEFAULT_GDP_PROMPT_REFRESH_INTERVAL = 16
DEFAULT_GDP_TAIL_LOOKBACK_TOKENS = 128


def use_prompt_cache(config: VllmConfig) -> bool:
    cache = config.cache_config
    return (
        cache.enable_prefix_caching
        and cache.prefix_cache_retention_interval == 0
        and not cache.enable_mamba_shared_prefix_checkpoint
        and config.kv_transfer_config is None
    )


def prompt_lookback(config: VllmConfig) -> int:
    extra = config.additional_config
    key = "gdp_tail_lookback_tokens"
    spec = config.speculative_config
    # A separate drafter's attention layers do not save our earlier prefix key.
    separate_draft = (
        spec is not None
        and spec.method != "mtp"
        and isinstance(spec.speculator_config, DraftModelSpeculatorConfig)
    )
    if not isinstance(extra, dict) or key not in extra:
        if separate_draft or not use_prompt_cache(config):
            return 0
        return DEFAULT_GDP_TAIL_LOOKBACK_TOKENS
    tokens = extra[key]
    if type(tokens) is not int or tokens < 0:
        raise ValueError(f"{key} must be a non-negative integer")
    if tokens and separate_draft:
        raise ValueError(f"{key} must be 0 with a separate draft model")
    if not use_prompt_cache(config):
        logger.warning_once(
            "Ignoring gdp_tail_lookback_tokens. It requires local prefix caching "
            "with retention interval 0 and shared-prefix checkpoints disabled."
        )
        return 0
    return tokens


def tail_checkpoint(exact: int, page_size: int, unit: int, lookback: int) -> int:
    """Leave room for edits without replaying past the last full page."""
    full = round_down(exact, page_size)
    return max(full, round_down(exact - lookback, unit))


class GDPStateManager(MambaManager):
    """Keep evictable GDP prompt states recent while attention retains its KV."""

    @dataclass(frozen=True, slots=True)
    class Params(MambaManager.Params):
        prompt_refresh_interval: int = DEFAULT_GDP_PROMPT_REFRESH_INTERVAL
        tail_lookback_tokens: int = DEFAULT_GDP_TAIL_LOOKBACK_TOKENS

        def __post_init__(self) -> None:
            interval = self.prompt_refresh_interval
            if type(interval) is not int or interval not in (8, 16, 32):
                raise ValueError("gdp_prompt_refresh_interval must be 8, 16 or 32")

    _steps_since_refresh = 0

    @override
    def _select_prefill_checkpoint(
        self,
        query_start: int,
        query_end: int,
        prefill_end: int,
        num_prompt_tokens: int | None,
        retention_interval: int | None,
    ) -> int:
        exact = super()._select_prefill_checkpoint(
            query_start, query_end, prefill_end, num_prompt_tokens, retention_interval
        )
        if (
            not exact
            or query_start <= 0
            or num_prompt_tokens is None
            or query_end < num_prompt_tokens
            or self.block_size != self.scheduler_block_size
        ):
            return exact
        params = cast(GDPStateManager.Params, self.manager_config.params)
        unit = self.block_pool.hash_block_size
        position = tail_checkpoint(
            exact, self.block_size, unit, params.tail_lookback_tokens
        )
        if is_mamba_prefill_checkpoint_valid(
            query_start, query_end, position, unit, self.prefill_checkpoint_alignment
        ):
            return position
        return exact

    @override
    def new_step_starts(self) -> None:
        super().new_step_starts()
        params = cast(GDPStateManager.Params, self.manager_config.params)
        interval = params.prompt_refresh_interval
        self._steps_since_refresh = (self._steps_since_refresh + 1) % interval

    @override
    def prepare_prefill_checkpoint(
        self,
        request: Request | None,
        total_computed_tokens: int,
        num_tokens_main_model: int,
        prefill_end: int = 0,
        num_prompt_tokens: int | None = None,
        retention_interval: int | None = None,
    ) -> tuple[int, KVCacheBlock] | None:
        # Allocation runs on decode steps even when no block is ready to cache.
        if request is not None and self._steps_since_refresh == 0:
            self._refresh_prompt(request)
        return super().prepare_prefill_checkpoint(
            request,
            total_computed_tokens,
            num_tokens_main_model,
            prefill_end,
            num_prompt_tokens,
            retention_interval,
        )

    @override
    def cache_blocks_on_free(self, request: Request) -> None:
        if request.status in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_REPETITION,
        ):
            self._refresh_prompt(request)
        super().cache_blocks_on_free(request)

    def _refresh_prompt(self, request: Request) -> None:
        computed = request.num_computed_tokens - request.num_in_flight_tokens
        if (
            computed < request.num_prompt_tokens
            or not self.has_prefill_checkpoint_blocks
            or self.cache_hit_alignment_tokens >= self.block_size
            or self.block_size != self.scheduler_block_size
        ):
            return
        pool = self.block_pool
        unit = pool.hash_block_size
        replay = get_reusable_prefix_length(
            request.num_prompt_tokens, pool.num_hash_lookahead_tokens, unit
        )
        # The next turn can reuse our new checkpoint, a full page, or the
        # prefix we resumed from if the edit invalidates both newer states.
        full = round_down(replay, self.block_size)
        params = cast(GDPStateManager.Params, self.manager_config.params)
        tail = tail_checkpoint(
            replay, self.block_size, unit, params.tail_lookback_tokens
        )
        hit = self._req_hit.get(request.request_id)
        keys = [hit] if hit is not None else []
        for boundary in (full, tail, replay):
            idx = boundary // unit - 1
            if 0 <= idx < len(request.block_hashes):
                keys.append(request.block_hashes[idx])
        for key in dict.fromkeys(keys):
            blocks = pool.get_cached_block(key, [self.kv_cache_group_id])
            if blocks and blocks[0].ref_cnt == 0:
                pool.touch(blocks)
                pool.free_blocks(blocks)


class ShortcutAttentionManager(FullAttentionManager):
    """Keep attention KV reachable at the same positions as the GDP states."""

    @dataclass(frozen=True, slots=True)
    class Params(FullAttentionManager.Params):
        tail_lookback_tokens: int

    def __init__(self, kv_cache_group: KVCacheGroup, **kwargs) -> None:
        super().__init__(kv_cache_group, **kwargs)
        params = cast(ShortcutAttentionManager.Params, self.manager_config.params)
        self.lookback = params.tail_lookback_tokens
        self._resume_tokens: dict[str, int] = {}

    @override
    def add_local_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: Sequence[KVCacheBlock],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        super().add_local_computed_blocks(
            request_id,
            new_computed_blocks,
            num_local_computed_tokens,
            num_external_computed_tokens,
        )
        # The accepted hit can be shorter than the source block's primary key.
        if num_local_computed_tokens % self.block_size:
            self._resume_tokens[request_id] = num_local_computed_tokens

    @override
    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        self._resume_tokens.pop(request_id, None)
        return super().pop_blocks_for_free(request_id)

    @override
    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        req_id = request.request_id
        before = self.num_cached_block.get(req_id, 0)
        super().cache_blocks(
            request, num_tokens, retention_interval, replay_boundaries=replay_boundaries
        )
        # Copy-on-write and promotion to a full page both drop partial keys.
        promoted = self.num_cached_block.get(req_id, 0) > before
        if not promoted and request.num_computed_tokens >= request.num_prompt_tokens:
            return
        if self.block_size != self.scheduler_block_size:
            return
        pool = self.block_pool
        unit = pool.hash_block_size
        exact = get_reusable_prefix_length(
            request.num_prompt_tokens, pool.num_hash_lookahead_tokens, unit
        )
        # A preempted request can resume past the prompt. Extending a partial
        # block drops its shorter keys, so restore those after the resume key.
        resume = self._resume_tokens.get(req_id, 0)
        positions = [resume]
        if resume > exact:
            positions.append(exact)
        if self.lookback and num_tokens >= exact:
            positions.append(
                tail_checkpoint(exact, self.block_size, unit, self.lookback)
            )
        blocks = self.req_to_blocks[req_id]
        for position in positions:
            page, offset = divmod(position, self.block_size)
            if offset and position <= num_tokens:
                block = blocks[page]
                pool.cache_partial_block(
                    request, block, position, self.kv_cache_group_id, self.block_size
                )


def attention_config(
    layer: KVCacheLayerConfig, config: VllmConfig
) -> KVCacheLayerConfig:
    lookback = prompt_lookback(config)
    if not use_prompt_cache(config):
        return layer
    if layer.manager_cls is not FullAttentionManager:
        raise ValueError("Shortcut prompt caching requires FullAttentionManager")
    manager = ShortcutAttentionManager.config(
        **asdict(layer.manager_config.params), tail_lookback_tokens=lookback
    )
    return replace(layer, manager_config=manager)


class ShortcutAttention(Attention):
    @override
    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig | None:
        layer = super().get_kv_cache_config(vllm_config)
        return attention_config(layer, vllm_config) if layer is not None else None


class NemotronShortcutGDPMixer(nn.Module, MambaBase):
    """Gated DeltaProduct linear attention.

    Every token takes `gdp_num_householder` delta-rule steps instead of one,
    which raises the rank of the state transition without widening the state:
    keys, values and betas are projected per householder, while the query, the
    decay and the output gate stay per token.
    """

    def __init__(
        self,
        config: PreTrainedConfig,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        gdp_replay_planner: GdpReplayPlanner | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.model_config = model_config
        self.cache_config = cache_config
        self.prefix = prefix
        self.activation = "silu"

        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        if config.gdp_num_groups != config.gdp_num_heads:
            raise NotImplementedError(
                "Nemotron Shortcut GDP expects gdp_num_groups == gdp_num_heads"
            )
        self.use_replayssm = cache_config is not None and cache_config.use_replayssm
        if missing := missing_gdp_kernels(self.use_replayssm):
            hint = (
                " Install a FlashInfer build with flashinfer-ai/flashinfer#10771."
                if self.use_replayssm
                else ""
            )
            raise RuntimeError(
                f"Missing FlashInfer GDP kernels: {', '.join(missing)}.{hint}"
            )

        self.num_heads = divide(config.gdp_num_heads, tp_size)
        self.num_groups = divide(config.gdp_num_groups, tp_size)
        self.head_dim = config.gdp_head_dim
        self.key_head_dim = config.gdp_key_head_dim
        self.num_householder = config.gdp_num_householder
        self.conv_kernel_size = config.gdp_conv_kernel
        # Every dimension below is this rank's share.
        self.value_dim = self.num_heads * self.head_dim
        self.key_dim = self.num_groups * self.key_head_dim
        self.conv_dim = (
            self.num_householder * self.value_dim
            + (self.num_householder + 1) * self.key_dim
        )

        n = self.num_householder
        value_dim = config.gdp_num_heads * self.head_dim
        key_dim = config.gdp_num_groups * self.key_head_dim
        # The checkpoint packs [gate, conv inputs, per-householder beta, decay],
        # with the conv inputs in turn packed [value, key, query].
        in_proj_blocks = [
            (value_dim, 1),
            (n * value_dim, n),
            (n * key_dim, n),
            (key_dim, 1),
            (n * config.gdp_num_heads, n),
            (config.gdp_num_heads, 1),
        ]
        conv_blocks = in_proj_blocks[1:4]

        self.in_proj = MergedColumnParallelLinear(
            config.hidden_size,
            gdp_in_proj_output_sizes(in_proj_blocks),
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.in_proj",
        )
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
        )
        set_weight_attrs(
            self.conv1d.weight,
            {
                "weight_loader": _make_gdp_sharded_weight_loader(
                    conv_blocks, tp_size, tp_rank
                )
            },
        )
        # fp32 like Mamba2's A: the GDP kernels read them in fp32, and a model-dtype
        # parameter would cost two cast kernels per layer on every decode step.
        # requires_grad=False: `.float()` now returns the parameter itself, and the
        # CuTe-DSL decode kernel cannot DLPack-export a tensor that requires grad.
        # The replay op reads them as one [A_log; dt_bias] tensor, so under replay
        # both are views of it and loading them fills it in place.
        self.gate_params: torch.Tensor | None = None
        if self.use_replayssm:
            self.gate_params = torch.empty(2, self.num_heads, dtype=torch.float32)
            a_log, dt_bias = self.gate_params[0], self.gate_params[1]
        else:
            a_log = torch.empty(self.num_heads, dtype=torch.float32)
            dt_bias = torch.empty(self.num_heads, dtype=torch.float32)
        self.A_log = nn.Parameter(a_log, requires_grad=False)
        self.dt_bias = nn.Parameter(dt_bias, requires_grad=False)
        # Every layer reads the same step plan before its projection.
        self.gdp_replay_planner: GdpReplayPlanner | None = None
        # This layer's index into the step's stochastic-rounding seeds.
        self.gdp_replay_layer = 0
        if self.use_replayssm:
            self.gdp_replay_planner = gdp_replay_planner or GdpReplayPlanner()
            self.gdp_replay_layer = self.gdp_replay_planner.register(prefix)
            self.use_flashinfer_replayssm = True
            self.use_replayssm_trackers = True
            self.replayssm_banked = True
            self.replayssm_prefill_writes_prefixes = True
            self.replayssm_buffer_len = FLUSH_MIN - 1
        set_weight_attrs(self.A_log, {"weight_loader": sharded_weight_loader(0)})
        set_weight_attrs(self.dt_bias, {"weight_loader": sharded_weight_loader(0)})
        self.g_clamp_value = getattr(config, "gdp_g_clamp_value", None)
        # -exp(A_log) for the prefill gates, set after every load.
        self.neg_exp_a: torch.Tensor | None = None
        self.decay_limit: torch.Tensor | None = None
        self.norm = RMSNormGated(
            self.value_dim,
            eps=config.gdp_norm_eps,
            group_size=self.value_dim // self.num_groups,
            norm_before_gate=False,
        )
        set_weight_attrs(self.norm.weight, {"weight_loader": sharded_weight_loader(0)})
        if self.use_replayssm:
            # FlashInfer applies the norm; like A_log, its weight goes to a
            # CuTe-DSL kernel, which cannot DLPack-export a tensor that
            # requires grad.
            self.norm.weight.requires_grad_(False)
        self.out_proj = RowParallelLinear(
            value_dim,
            config.hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=f"{prefix}.out_proj",
        )
        # Where out_proj takes a pre-quantized NVFP4 input, the gated RMSNorm
        # and that quant run as one kernel (bit-identical; resid_quant.py).
        self._rq_gnorm = resid_quant.gated_norm_quant_ok(self.norm, self.out_proj)

        vllm_config = get_current_vllm_config()
        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self
        self.kv_cache = (torch.tensor([]), torch.tensor([]))
        self.num_spec = vllm_config.num_speculative_tokens
        # The replay op compiles once per batch size, in warmup's FULL decode
        # graphs; eager steps pad up to one of those (`_replay_batches`).
        self.replay_capture_sizes = sorted(
            compilation_config.cudagraph_capture_sizes or []
        )
        self.replay_decode_requests = (
            compilation_config.decode_cudagraph_capture_request_sizes
        )
        self._replay_batch_cache: dict[int, list[int]] = {}
        self.vllm_config = vllm_config
        # The MTP verify's kernel: the CUDA recurrence where it serves this
        # layer's shapes (gdp_recur.supported), else FlashInfer's. The verify
        # stores a state per window token.
        self._recurrence = (
            not self.use_replayssm
            and self.num_spec > 0
            and gdp_recur.supported(
                self.num_householder, self.key_head_dim, self.head_dim
            )
        )
        if self._recurrence:
            # NVRTC builds the kernels now: module loading is not allowed during
            # a CUDA graph capture. A build error raises.
            device = torch.device("cuda", torch.accelerator.current_device_index())
            gdp_recur.precompile(self.num_spec + 1, device)
        # The prefill conv, head split and q/k L2 norm as one kernel where it is
        # built for this layer (gdp_conv_l2norm.py); built and loaded now.
        self._conv_l2norm = gdp_conv_l2norm.supported(
            heads=(n * self.num_heads, n * self.num_groups, self.num_groups),
            head_dim=self.head_dim,
            key_head_dim=self.key_head_dim,
            kernel_size=self.conv_kernel_size,
            row_width=self.value_dim + self.conv_dim + (n + 1) * self.num_heads,
            dtype=self.conv1d.weight.dtype,
            state_dtype=get_kv_cache_torch_dtype(
                vllm_config.cache_config.mamba_cache_dtype, self.conv1d.weight.dtype
            ),
        )
        if self._conv_l2norm:
            gdp_conv_l2norm.prepare(torch.accelerator.current_device_index())
        # With prefix caching, the prefill checkpoint is exported from inside
        # the chunk that reaches it by running the recurrence in two calls cut
        # there (GdpCheckpointSplit), so the scheduler need not stop the
        # prefill at the block boundary.
        self._single_pass = vllm_config.cache_config.enable_prefix_caching
        if self._single_pass:
            # Checkpoint offsets on the prefix-cache grid: whole blocks.
            self.requires_grid_checkpoint_alignment = True
        self._checkpoint_exporter = MambaPrefillCheckpointExporter(
            state_len=self.conv_kernel_size - 1
        )
        scheduler_config = vllm_config.scheduler_config
        if vllm_config.model_config is not None:  # None in mixer unit tests
            replay_dtype = None
            if self.use_replayssm:
                assert cache_config is not None
                replay_dtype = gdp_replay_state_dtype(
                    vllm_config.model_config.dtype,
                    cache_config.mamba_cache_dtype,
                    cache_config.mamba_ssm_cache_dtype,
                ).checkpoint
            logger.info_once(
                "Nemotron Shortcut GDP prefill=cuDNN decode=%s checkpoint=%s "
                "decode_rounding=%s",
                "FlashInfer ReplaySSM"
                if self.use_replayssm
                else ("CUDA recurrence" if self._recurrence else "FlashInfer"),
                replay_dtype or torch.float32,
                GDP_REPLAY_ROUNDING
                if replay_dtype in (torch.float16, torch.bfloat16)
                else "none",
                scope="global",
            )
            GDP_PREFILL_PLANS.register_warmup(
                heads=self.num_heads,
                head_dim=self.head_dim,
                key_head_dim=self.key_head_dim,
                num_householder=self.num_householder,
                dtype=vllm_config.model_config.dtype,
                max_num_seqs=scheduler_config.max_num_seqs,
                max_num_tokens=scheduler_config.max_num_batched_tokens,
                replay_dtype=replay_dtype,
            )

    def get_cache_checkpoint_alignment(self) -> int | None:
        # The recurrence is cut on the host, so any offset works.
        return 1 if self._single_pass else None

    @functools.cached_property
    def _exports_checkpoints(self) -> bool:
        # Known only once every layer is built: the scheduler takes internal
        # checkpoints only if every Mamba layer can export them.
        return (
            self._single_pass
            and get_mamba_prefill_checkpoint_alignment(self.vllm_config) is not None
        )

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.GDN_ATTN

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        super().bind_kv_cache(kv_cache)
        if self.gdp_replay_planner is None:
            return
        self.kv_cache = GdpReplayPage._make(self.kv_cache)
        if self.gdp_replay_layer == 0:
            self.gdp_replay_planner.bind(self.kv_cache[-1])

    def make_replayssm_materializer(
        self, layers: Sequence[Self], plan: ReplaySSMPlan
    ) -> Callable[[int], None]:
        assert self.gdp_replay_planner is not None
        return make_gdp_materializer(
            [cast(GdpReplayPage[torch.Tensor], layer.kv_cache) for layer in layers],
            plan,
            self.gdp_replay_planner.seed(0),
        )

    def replayssm_prefilling_rows(
        self, attn_metadata: object, num_reqs: int
    ) -> torch.Tensor:
        assert isinstance(attn_metadata, GDNAttentionMetadata)
        return attn_metadata.replayssm_prefilling_rows(num_reqs, replay_decodes=True)

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        assert self.model_config is not None and self.cache_config is not None
        calculator = gdp_replay_state_dtype if self.use_replayssm else gdp_state_dtype
        return calculator(
            self.model_config.dtype,
            self.cache_config.mamba_cache_dtype,
            self.cache_config.mamba_ssm_cache_dtype,
        )

    @override
    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig | None:
        config = super().get_kv_cache_config(vllm_config)
        lookback = prompt_lookback(vllm_config)
        if config is None or not use_prompt_cache(vllm_config):
            return config
        if config.manager_cls is not MambaManager:
            raise RuntimeError(
                f"Expected MambaManager, got {config.manager_cls.__name__}. "
                "Revisit the Nemotron Shortcut checkpoint workaround for #61281."
            )
        params = asdict(config.manager_config.params)
        params["tail_lookback_tokens"] = lookback
        extra = vllm_config.additional_config
        key = "gdp_prompt_refresh_interval"
        if isinstance(extra, dict) and key in extra:
            params["prompt_refresh_interval"] = extra[key]
        return replace(config, manager_config=GDPStateManager.config(**params))

    def get_kv_cache_spec(self, vllm_config):
        spec = super().get_kv_cache_spec(vllm_config)
        if len(spec.shapes) != 2:
            return spec
        return create_conv_temporal_state_spec(
            spec,
            gdp_conv_parts(
                get_tensor_model_parallel_world_size(),
                self.config.gdp_num_groups,
                self.config.gdp_num_heads,
                self.key_head_dim,
                self.head_dim,
                self.num_householder,
            ),
        )

    def get_state_shape(self) -> tuple[tuple[int, ...], ...]:
        # The helper shards internally, so feed it the unsharded counts.
        calculator = gdp_replay_state_shape if self.use_replayssm else gdp_state_shape
        return calculator(
            get_tensor_model_parallel_world_size(),
            self.config.gdp_num_groups,
            self.config.gdp_num_heads,
            self.key_head_dim,
            self.head_dim,
            self.conv_kernel_size,
            self.num_householder,
            self.num_spec,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.forward_projected(*self.project(hidden_states))

    def project(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor]:
        """The input projection, which precedes the GDP op."""
        projected, _ = self.in_proj(hidden_states)
        return (projected,)

    def forward_projected(self, projected: torch.Tensor) -> torch.Tensor:
        # Only the conv and the recurrence need the mamba metadata, so only they
        # sit in the opaque op; inductor fuses the projections' glue and, off
        # the replay path, the norm.
        num_tokens = projected.size(0)
        gate, mixed_vkq, b, a = projected.split(
            [
                self.value_dim,
                self.conv_dim,
                self.num_householder * self.num_heads,
                self.num_heads,
            ],
            dim=-1,
        )
        # Empty: the op zeroes the rows it leaves unwritten (padded rows, and all
        # rows of profile runs), so every row holds what a zero fill gives it.
        core_out = torch.empty(
            (num_tokens, self.num_heads, self.head_dim),
            dtype=projected.dtype,
            device=projected.device,
        )
        if self.use_replayssm:
            # The replay op reads the decay logits and the gate from the
            # projection itself, clamps the decay itself, and its output is
            # already the gated norm's.
            torch.ops.vllm.nemotron_shortcut_gdp(
                projected, None, None, core_out, self.prefix
            )
            output, _ = self.out_proj(core_out.reshape(num_tokens, self.value_dim))
            return output
        if self.g_clamp_value is not None:
            a = self.clamp_decay_input(a)
        # The GDP op splits the graph and `gate` crosses it into the next piece; a
        # copy gives it the stride that piece was compiled for, since inductor may
        # pad the projection's rows when their width is not a multiple of 8.
        # b and a reach the op as strided views: the kernels that read them in
        # place take row strides, and the decode kernel gets aligned copies.
        gate = gate.clone()
        torch.ops.vllm.nemotron_shortcut_gdp(mixed_vkq, b, a, core_out, self.prefix)
        core_out = core_out.reshape(num_tokens, self.value_dim)
        if self._rq_gnorm:
            q, sf = torch.ops.vllm.nemotron_shortcut_rq_gated_norm_quant(
                core_out,
                gate,
                self.norm.weight,
                self.out_proj.input_global_scale_inv,
                self.norm.eps,
            )
            core_out = resid_quant.quantized(q, sf)
        else:
            core_out = self.norm(core_out, gate)
        output, _ = self.out_proj(core_out)
        return output

    def clamp_decay_input(self, a: torch.Tensor) -> torch.Tensor:
        """Apply `g.clamp_min(-gdp_g_clamp_value)` through the decay logits `a`.

        Pretraining lower-bounds the GDP log decay `g` for numerical stability at
        scale. The non-replay kernels (prefill, decode, spec-verify) compute
        `g = -exp(A_log) * softplus(a + dt_bias)` from `a` itself, so that path
        clamps `a` and the kernels stay unchanged. The replay path instead
        clamps `g` in FP32: the replay op takes `-c` as its `lower_bound`.

        `g` only falls as `a` rises, so with `c = gdp_g_clamp_value`, `g >= -c`
        is exactly the per-head bound `a <= softplus^-1(c * exp(-A_log)) - dt_bias
        = log(exp(c * exp(-A_log)) - 1) - dt_bias`, up to rounding the bound to
        the dtype of `a`. Example: c = 5, A_log = 0, dt_bias = 0 gives
        `a <= 4.993` and `g = -softplus(4.993) = -5`.
        """
        limit = self._decay_limit() if self.decay_limit is None else self.decay_limit
        return torch.minimum(a.float(), limit).to(a.dtype)

    def _decay_limit(self) -> torch.Tensor:
        assert self.g_clamp_value is not None
        softplus_bound = torch.expm1(self.g_clamp_value * torch.exp(-self.A_log))
        upper = torch.log(softplus_bound.clamp_min(torch.finfo(torch.float32).tiny))
        return upper - self.dt_bias

    def _gdn_metadata(self) -> GDNAttentionMetadata | None:
        """This layer's metadata; None in profile and warmup runs, which carry
        no mamba metadata."""
        context_metadata = get_forward_context().attn_metadata
        metadata = (
            context_metadata.get(self.prefix)
            if isinstance(context_metadata, dict)
            else context_metadata
        )
        return metadata if isinstance(metadata, GDNAttentionMetadata) else None

    def _forward_replay(self, projected: torch.Tensor, core_out: torch.Tensor) -> None:
        """GDP and the gated norm, with FlashInfer's `gdp_conv_replay` for
        decode and spec-verify rows.

        Replay rows take the op on whole in_proj rows (it slices the conv
        channels, gate logits and norm gate itself); the other rows take the
        regular prefill and FlashInfer's `gdp_gated_rmsnorm`. A row with replay
        history must not reach the prefill path, which starts from the
        checkpoint alone.

        The batch reorder puts decoding requests first, so both parts usually
        read their rows and write their outputs in place; a step whose replay
        rows do not lead uses GDN's token indices to gather and scatter
        them. The model plans the step before its first in_proj
        (`plan_replay_step`).
        """
        md = self._gdn_metadata()
        if md is None:
            core_out.zero_()
            return
        assert self.gate_params is not None and self.gdp_replay_planner is not None
        if (
            self.A_log.data_ptr() != self.gate_params[0].data_ptr()
            or self.dt_bias.data_ptr() != self.gate_params[1].data_ptr()
        ):
            raise RuntimeError(
                f"{self.prefix}: A_log / dt_bias no longer alias the replay gate params"
            )
        num_tokens = md.num_actual_tokens
        # Rows past the step's tokens pad a captured graph; nothing below writes
        # them.
        core_out[num_tokens:].zero_()
        step = self.gdp_replay_planner.step_of(md)
        num_replay = 0 if step is None else step.num_rows
        if (
            step is None
            or num_replay == num_tokens
            or md.spec_sequence_masks is None
            or md.is_spec_prefix_contiguous
        ):
            # The prefill runs after the replay, so it overwrites the +0 the op
            # stores for padding requests on rows that are the prefill's.
            if step is not None:
                self._replay_rows(projected, step, core_out)
            if num_replay < num_tokens:
                rows = slice(num_replay, num_tokens)
                self._replay_prefill(
                    projected[rows],
                    *self._prefill_inputs(md),
                    out=core_out[rows],
                    checkpoint=self._prefill_checkpoint(md),
                )
            return
        spec_idx, prefill_idx = md.spec_token_indx, md.non_spec_token_indx
        assert spec_idx is not None and prefill_idx is not None
        spec_out = self._replay_rows(projected.index_select(0, spec_idx), step)
        core_out.index_copy_(0, spec_idx, spec_out)
        prefill_rows = projected.index_select(0, prefill_idx)
        prefill_out = self._replay_prefill(
            prefill_rows,
            *self._prefill_inputs(md),
            checkpoint=self._prefill_checkpoint(md),
        )
        core_out.index_copy_(0, prefill_idx, prefill_out)

    @staticmethod
    def _prefill_checkpoint(
        md: GDNAttentionMetadata,
    ) -> MambaPrefillCheckpointMetadata | None:
        # GDN describes all non-spec rows. Match _prefill_inputs, excluding
        # ordinary decode rows at the front and graph padding at the end.
        ckpt = md.checkpoint
        if ckpt is None or ckpt.state_indices.numel() == md.num_prefills:
            return ckpt
        assert ckpt.offsets is not None and ckpt.query_lens is not None
        start = md.num_decodes if md.spec_sequence_masks is None else 0
        rows = slice(start, start + md.num_prefills)
        return MambaPrefillCheckpointMetadata(
            ckpt.checkpoint_offsets[rows],
            ckpt.state_indices[rows],
            ckpt.offsets[rows],
            ckpt.query_lens[rows],
        )

    @staticmethod
    def _prefill_inputs(
        md: GDNAttentionMetadata,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor | None, GDNAttentionMetadata | None
    ]:
        """The prefill rows' query starts, blocks, initial-state flags and
        conv launch metadata. In a step without drafts that also decodes, the
        conv's launch metadata covers the decode rows, so the conv derives its
        own from the prefill rows."""
        if md.spec_sequence_masks is None and md.num_decodes > 0:
            starts = md.prefill_query_start_loc
            slots = md.prefill_state_indices
            initial = md.prefill_has_initial_state
            conv_metadata = None
        else:
            starts = md.non_spec_query_start_loc
            slots = md.non_spec_state_indices_tensor
            initial = md.has_initial_state
            conv_metadata = md
        assert starts is not None and slots is not None
        # Zero-length padding rows share the null block. In-place cuDNN
        # prefill requires a distinct destination for every sequence.
        n = md.num_prefills
        if slots.numel() > n:
            starts = starts[: n + 1]
            slots = slots[:n]
            if initial is not None:
                initial = initial[:n]
        return starts, slots, initial, conv_metadata

    def _replay_rows(
        self,
        rows: torch.Tensor,
        step: GdpReplayStep,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The replay op on the step's first `step.num_rows` rows of `rows`.
        The op wants windows rectangular, so ragged ones are padded and the
        padding is dropped from the output. With `out`, full windows write
        their output there (rows of padding requests get +0); `rows` and `out`
        past the replay rows may serve as the padding requests' rows, which
        the op does not read."""
        if step.dst is None:
            return self._replay(rows, step, out)
        num_rows = step.num_rows
        rows = _pad_spec_window(rows[:num_rows], step.dst, step.batch * step.tokens)
        result = self._replay(rows, step).index_select(0, step.dst)
        if out is not None:
            out[:num_rows].copy_(result)
        return result

    def plan_replay_step(self) -> None:
        """Plan every group before in_proj to preserve the replay op's PDL overlap."""
        planner = self.gdp_replay_planner
        assert planner is not None
        planner.begin_step()
        md = self._gdn_metadata()
        if md is not None:
            self._plan_replay(md)

    def _plan_replay(self, md: GDNAttentionMetadata) -> None:
        """Plan this step for every KV-cache group, in one launch: spec-verify
        windows of up to 1 + num_spec tokens per request, or one-token decodes
        in a step in which no request drafts (warmup, or one-token chunks)."""
        planner = self.gdp_replay_planner
        assert planner is not None
        if md.spec_sequence_masks is not None:
            assert md.spec_query_start_loc is not None
            batch, tokens = md.num_spec_decodes, self.num_spec + 1
            loc, num_rows = md.spec_query_start_loc, md.num_spec_decode_tokens

            def slots_of(group: Any) -> torch.Tensor:
                assert group.spec_state_indices_tensor is not None
                return group.spec_state_indices_tensor[:batch, 0]

        elif md.num_decodes > 0:
            assert md.non_spec_state_indices_tensor is not None
            batch, tokens, num_rows = md.num_decodes, 1, md.num_decode_tokens
            device = md.non_spec_state_indices_tensor.device
            loc = torch.arange(batch + 1, dtype=torch.int32, device=device)

            def slots_of(group: Any) -> torch.Tensor:
                assert group.non_spec_state_indices_tensor is not None
                return group.non_spec_state_indices_tensor[:batch]

        else:
            return
        groups = planner.group_metadata(md)
        batches = self._replay_batches(tokens)
        i = bisect.bisect_left(batches, batch)
        # Past the captured sizes, a power of two: the op compiles a few more
        # batch sizes, not one per batch.
        padded = batches[i] if i < len(batches) else 1 << (batch - 1).bit_length()
        planner.plan_step(
            groups,
            [slots_of(group) for group in groups],
            loc,
            tokens,
            padded,
            num_rows,
        )

    def _replay_batches(self, tokens: int) -> list[int]:
        """The batch sizes warmup compiled the op for at `tokens` tokens per
        request, ascending: the request counts of the FULL decode graphs. An
        eager step pads up to one, so the op does not compile mid-serving for
        batches up to the largest."""
        batches = self._replay_batch_cache.get(tokens)
        if batches is None:
            sizes = set(self.replay_capture_sizes)
            if self.replay_decode_requests:
                # Each decode graph runs n requests as n * tokens tokens; the
                # other captured token counts are prefill graphs, which run the
                # op outside the graph.
                found = {n for n in self.replay_decode_requests if n * tokens in sizes}
            else:
                found = {size // tokens for size in sizes if size % tokens == 0}
            batches = self._replay_batch_cache[tokens] = sorted(found)
        return batches

    def _replay(
        self,
        rows: torch.Tensor,
        step: GdpReplayStep,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run `gdp_conv_replay` on whole in_proj rows, `step.tokens` per
        request, with the step's planned inputs; returns the live requests'
        output rows, after the gated norm.

        The padding requests take the rows of `rows` past the live ones, which
        the op does not read, or zero rows if `rows` ends first. When `out` has
        room for every request's rows, the op writes there (+0 on padding
        requests); otherwise the live rows are copied into it."""
        from flashinfer.gdp_conv_replay_decode import gdp_conv_replay

        planner = self.gdp_replay_planner
        assert planner is not None and self.gate_params is not None
        live = step.batch * step.tokens
        size = step.padded * step.tokens
        if rows.size(0) < size:
            rows = torch.cat([rows[:live], rows.new_zeros(size - live, rows.size(1))])
        rows = rows[:size]
        op_out = None
        if out is not None and out.size(0) >= size:
            op_out = out[:size].view(
                step.padded, step.tokens, self.num_heads, self.head_dim
            )
        conv_start = self.value_dim
        gates_start = conv_start + self.conv_dim
        conv_state, state, k_ring, u_ring, g_ring, _ = self.kv_cache
        result = gdp_conv_replay(
            rows[:, conv_start:gates_start],
            rows[:, gates_start:],
            self.conv1d.weight.view(self.conv_dim, self.conv_kernel_size),
            conv_state,
            step.slots,
            self.gate_params,
            state,
            k_ring,
            u_ring,
            g_ring,
            step.slots,
            step.base,
            step.hist_len,
            step.valid_len,
            planner.seed(self.gdp_replay_layer),
            scale=self.key_head_dim**-0.5,
            # Named, not left to follow the seed: a missing seed raises instead
            # of rounding to nearest.
            stochastic_rounding=GDP_REPLAY_ROUNDING,
            # Keep the worker's bank transition in sync with the kernel.
            flush_min=FLUSH_MIN,
            # The op's tuned default, within about 1 FP16 ulp of exact SiLU.
            silu="tanh",
            hist_bank=step.ring_bank,
            null_block_id=NULL_BLOCK_ID,
            # out_proj reads every row, padding included.
            zero_inactive_out=True,
            out=op_out,
            # The gate is the leading columns of the rows the op reads.
            gated_norm=(rows[:, : self.value_dim], self.norm.weight, self.norm.eps),
            # g = max(g, -c) in FP32, the model's clamp as it defines it.
            lower_bound=None if self.g_clamp_value is None else -self.g_clamp_value,
            # The op's last kernel triggers its PDL dependents early, so out_proj
            # (cuBLAS launches with PDL) runs its prologue while the op finishes;
            # out_proj still waits for the op's output. No effect on a kernel
            # launched without PDL.
            launch_dependents=True,
            # The op may start under in_proj's tail and reads its block ids,
            # trackers and seed before its PDL wait: the model writes them
            # ahead of the first in_proj (`plan_replay_step`).
            enable_pdl=True,
        )
        result = result.view(-1, self.num_heads, self.head_dim)[:live]
        if out is not None and op_out is None:
            out[:live].copy_(result)
        return result

    def _replay_prefill(
        self,
        rows: torch.Tensor,
        query_start_loc: torch.Tensor,
        state_indices: torch.Tensor,
        has_initial_state: torch.Tensor | None,
        conv_metadata: GDNAttentionMetadata | None,
        out: torch.Tensor | None = None,
        checkpoint: MambaPrefillCheckpointMetadata | None = None,
    ) -> torch.Tensor:
        """The regular prefill on whole in_proj rows and the gated norm, into
        `out` if given.

        The norm is FlashInfer's `gdp_gated_rmsnorm`, the kernel and arithmetic of
        the replay op's own norm, so prefill and decode rows take the same
        norm."""
        from flashinfer.gdp_conv_replay_decode import gdp_gated_rmsnorm

        gate, mixed_vkq, b, a = rows.split(
            [
                self.value_dim,
                self.conv_dim,
                self.num_householder * self.num_heads,
                self.num_heads,
            ],
            dim=-1,
        )
        assert has_initial_state is not None and self.gdp_replay_planner is not None
        out = self._prefill(
            mixed_vkq,
            b,
            a,
            self.conv1d.weight.view(self.conv_dim, self.conv_kernel_size),
            cast(GdpReplayPage[torch.Tensor], self.kv_cache),
            query_start_loc,
            state_indices,
            has_initial_state,
            conv_metadata,
            out,
            g_clamp=self.g_clamp_value,
            checkpoint=checkpoint,
        )
        gdp_gated_rmsnorm(
            out, gate, self.norm.weight, self.norm.eps, out=out, enable_pdl=True
        )
        return out

    def _prefill(
        self,
        mixed_vkq: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        conv_weights: torch.Tensor,
        page: GdpReplayPage[torch.Tensor],
        query_start_loc: torch.Tensor,
        state_indices: torch.Tensor,
        has_initial_state: torch.Tensor,
        conv_metadata: GDNAttentionMetadata | None,
        out: torch.Tensor | None = None,
        g_clamp: float | None = None,
        checkpoint: MambaPrefillCheckpointMetadata | None = None,
    ) -> torch.Tensor:
        """Conv and chunked GDP over prefill rows; writes each request's last
        three conv inputs and its post-prompt state. With `g_clamp`, the decay
        is clamped after softplus, as in replay decode."""
        raw_vkq = mixed_vkq
        num_tokens = mixed_vkq.size(0)
        split = None
        front = None
        if checkpoint is not None:
            split = _gdp_checkpoint_split(checkpoint, mixed_vkq.device)
            if conv_metadata is not None and split is not None:
                front = self._front_fused(
                    conv_metadata,
                    mixed_vkq,
                    b,
                    a,
                    conv_weights,
                    page.conv.transpose(1, 2),
                    state_indices,
                    query_start_loc,
                    conv_metadata.nums_dict,
                    pdl=False,
                    phase=split,
                    g_clamp=g_clamp,
                )
        if front is not None:
            value, key, query, gates = front
        else:
            gates = None
            mixed_vkq = causal_conv1d_fn(
                mixed_vkq.transpose(0, 1),
                conv_weights,
                None,
                activation=self.activation,
                conv_states=page.conv.transpose(-1, -2),
                has_initial_state=has_initial_state,
                cache_indices=state_indices,
                query_start_loc=query_start_loc,
                metadata=conv_metadata,
            ).transpose(0, 1)
            value, key, query = self._split_heads(mixed_vkq)
        g, beta, slots = prefill_gates(
            a,
            b,
            self.dt_bias,
            self._neg_exp_a(),
            g_clamp,
            page.checkpoint,
            state_indices,
            has_initial_state,
            gates,
        )
        if out is None:
            out = query.new_empty((num_tokens, self.num_heads, self.head_dim))
        if split is None:
            gdp_prefill_fast.gdp_prefill(
                query,
                key.flatten(0, 1),
                value.flatten(0, 1),
                g,
                beta,
                self.num_householder,
                page.checkpoint,
                query_start_loc,
                out,
                slots=slots,
            )
            return out

        # Both phases advance the same native cuDNN slots in place. Save
        # the prefix before the tail overwrites it, without copying the rings.
        assert checkpoint is not None
        n1 = split.num_tokens_1
        parts = (
            query,
            key,
            value,
            g,
            beta.view(query.size(0), self.num_householder, -1),
        )
        ordered = out
        tail = n1
        packed = None
        if split.tokens is not None:
            packed = (
                parts
                if front is not None
                else gdp_splitgather.gather(split.tokens, n1, parts)
            )
            if packed is None:
                parts = tuple(t.index_select(0, split.tokens) for t in parts)
            else:
                parts = packed
                tail = gdp_splitgather.padded_n1(n1)
            ordered = out.new_empty((tail + num_tokens - n1, *out.shape[1:]))

        def run(rows: slice, cu: torch.Tensor, indices: torch.Tensor) -> None:
            q, k, v, decay, b_part = (t[rows] for t in parts)
            gdp_prefill_fast.gdp_prefill(
                q,
                k.flatten(0, 1),
                v.flatten(0, 1),
                decay,
                b_part.flatten(0, 1),
                self.num_householder,
                page.checkpoint,
                cu,
                ordered[rows],
                slots=indices,
            )

        run(slice(None, n1), split.cu_seqlens_1, slots)
        self._export_checkpoints(
            checkpoint,
            raw_vkq=raw_vkq,
            conv_state=page.conv.transpose(1, 2),
            query_start_loc=query_start_loc,
            last_1=page.checkpoint,
            ssm_state=page.checkpoint,
            rows=slots,
        )
        tail_slots = (
            slots
            if slots.numel() == split.rows_2.numel()
            else slots.index_select(0, split.rows_2)
        )
        run(slice(tail, None), split.cu_seqlens_2, tail_slots)
        if split.tokens is not None and not (
            packed is not None
            and gdp_splitgather.scatter(split.tokens, n1, ordered, out)
        ):
            out.index_copy_(0, split.tokens[:n1], ordered[:n1])
            out.index_copy_(0, split.tokens[n1:], ordered[tail:])
        return out

    def process_weights_after_loading(self) -> None:
        # Every load path ends here, kernel-format reloads included. The refill
        # keeps the tensor's address, so CUDA graphs read the new values.
        refill_derived(self, "neg_exp_a", -self.A_log.float().exp())
        if self.g_clamp_value is not None:
            refill_derived(self, "decay_limit", self._decay_limit())

    def _neg_exp_a(self) -> torch.Tensor:
        """-exp(A_log), computed once per load instead of once per step; a mixer
        that was never loaded computes it each call."""
        if self.neg_exp_a is None:
            return -self.A_log.float().exp()
        return self.neg_exp_a

    def _forward(
        self,
        mixed_vkq: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_out: torch.Tensor,
    ) -> None:
        attn_metadata = self._gdn_metadata()
        if attn_metadata is None:
            # Profile and warmup runs carry no mamba metadata.
            core_out.zero_()
            return

        num_actual_tokens = attn_metadata.num_actual_tokens
        if core_out.size(0) > num_actual_tokens:
            core_out[num_actual_tokens:].zero_()
        spec_masks = attn_metadata.spec_sequence_masks
        conv_state = (
            self.kv_cache[0]
            if is_conv_state_dim_first()
            else self.kv_cache[0].transpose(-1, -2)
        )
        ssm_state = self.kv_cache[1]

        mixed_vkq = mixed_vkq[:num_actual_tokens]
        b = b[:num_actual_tokens]
        a = a[:num_actual_tokens]
        core_out = core_out[:num_actual_tokens]

        # Speculative rows are interleaved with ordinary ones, so peel them out
        # and run the two through their own conv and recurrence.
        only_spec = (
            spec_masks is not None
            and attn_metadata.num_prefills == 0
            and attn_metadata.num_decodes == 0
        )
        # Rows [0, n_spec) speculative and the rest prefill rows (decodes come
        # first): the parts are row slices instead of gathers, and both
        # recurrences write into their row range of core_out.
        n_spec = None
        if spec_masks is not None and not only_spec:
            n_spec = gdp_spec_first_split(attn_metadata)
            if n_spec is not None and not (
                core_out.is_contiguous()
                and attn_metadata.spec_token_indx is not None
                and attn_metadata.non_spec_token_indx is not None
                and attn_metadata.spec_token_indx.size(0) == n_spec
                and n_spec + attn_metadata.non_spec_token_indx.size(0)
                == mixed_vkq.size(0)
            ):
                n_spec = None
        out_spec = out_non = None
        parts: list[
            tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor]
        ]
        if spec_masks is None:
            parts = [(None, mixed_vkq, b, a)]
        elif only_spec:
            parts = [(attn_metadata.spec_token_indx, mixed_vkq, b, a)]
        elif n_spec is not None:
            spec_idx = attn_metadata.spec_token_indx
            assert spec_idx is not None
            # The spec conv updates its rows in place through their strides;
            # the prefill branch reads its rows through their strides.
            parts = [
                (spec_idx, mixed_vkq[:n_spec], b[:n_spec], a[:n_spec]),
                (None, mixed_vkq[n_spec:], b[n_spec:], a[n_spec:]),
            ]
            out_spec = core_out[:n_spec]
            # The prefill outputs keep the allocator's alignment.
            if core_out[n_spec:].data_ptr() % _GDP_IN_ALIGN == 0:
                out_non = core_out[n_spec:]
        else:
            spec_idx = attn_metadata.spec_token_indx
            non_idx = attn_metadata.non_spec_token_indx
            assert spec_idx is not None and non_idx is not None
            spec_vkq, spec_b, spec_a = (
                t.index_select(0, spec_idx) for t in (mixed_vkq, b, a)
            )
            non_vkq, non_b, non_a = (
                t.index_select(0, non_idx) for t in (mixed_vkq, b, a)
            )
            parts = [
                (spec_idx, spec_vkq, spec_b, spec_a),
                (None, non_vkq, non_b, non_a),
            ]

        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )

        def run(part) -> tuple[torch.Tensor | None, torch.Tensor] | None:
            token_idx, vkq, b_part, a_part = part
            if spec_masks is not None and (only_spec or token_idx is not None):
                core = self._spec_branch(
                    attn_metadata,
                    vkq,
                    b_part,
                    a_part,
                    conv_weights,
                    conv_state,
                    ssm_state,
                    out=core_out if only_spec else out_spec,
                )
            else:
                if attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
                    return None
                core = self._non_spec_branch(
                    attn_metadata,
                    vkq,
                    b_part,
                    a_part,
                    conv_weights,
                    conv_state,
                    ssm_state,
                    out=core_out if spec_masks is None else out_non,
                    pdl=attn_metadata.num_prefills > 0 and gdp_pdl.supported(),
                )
            return (token_idx if not only_spec else None, core)

        if (
            spec_masks is not None
            and not only_spec
            and attn_metadata.num_prefills > 0
            and len(parts) == 2
            and parts[0][0] is not None
            and parts[1][0] is None
        ):
            # A mixed step: the verify (decode rows) and the chunk scan (prefill
            # rows) touch disjoint rows and state slots; run them concurrently.
            pair = mixfork.run_pair(
                lambda: run(parts[0]), lambda: run(parts[1]), core_out.device
            )
            results = [r for r in pair if r is not None]
        else:
            results = [r for r in map(run, parts) if r is not None]

        if not results or spec_masks is None:
            return
        if only_spec:
            if results[0][1].data_ptr() != core_out.data_ptr():  # ragged windows
                core_out.copy_(results[0][1])
            return
        if n_spec is not None:
            # Row ranges: an index_copy_ of arange(lo, hi) is a copy into
            # core_out[lo:hi], and needs none when the kernel wrote there.
            for (lo, hi), part in zip(
                ((0, n_spec), (n_spec, core_out.size(0))), (r[1] for r in results)
            ):
                dst = core_out[lo:hi]
                if part.data_ptr() != dst.data_ptr():
                    dst.copy_(part.view_as(dst))
            return
        spec_idx = attn_metadata.spec_token_indx
        non_idx = attn_metadata.non_spec_token_indx
        for idx, part in zip((spec_idx, non_idx), (r[1] for r in results)):
            core_out.index_copy_(0, idx, part)

    def _gdp_decode_kernel(self):
        """FlashInfer's decode / verify kernel, launched with a prebuilt
        argument list (mixed_fast.CakeMtpLauncher; calls outside its rules take
        FlashInfer's call)."""
        if _CAKE_LAUNCHER[0] is None:
            _CAKE_LAUNCHER[0] = CakeMtpLauncher()
        return _CAKE_LAUNCHER[0]

    def _split_heads(
        self, mixed_vkq: torch.Tensor, l2norm_qk: bool = True, pdl: bool = False
    ):
        """Split the conv output into value, key and query, L2-normalizing q/k.

        With `l2norm_qk=False` the consumer is the MTP kernel, which normalizes
        q/k itself and reads the strided views as they are. `pdl`: the
        split-norm kernel launches with PDL (gdp_pdl.py).
        """
        num_tokens = mixed_vkq.size(0)
        value, key, query = mixed_vkq.split(
            [
                self.num_householder * self.value_dim,
                self.num_householder * self.key_dim,
                self.key_dim,
            ],
            dim=-1,
        )
        value = value.reshape(
            num_tokens, self.num_householder, self.num_heads, self.head_dim
        )
        key = key.reshape(
            num_tokens, self.num_householder, self.num_groups, self.key_head_dim
        )
        query = query.reshape(num_tokens, self.num_groups, self.key_head_dim)
        if not l2norm_qk or num_tokens == 0:
            return value, key, query
        if self.head_dim == 64 and self.key_head_dim == 128:
            # The three contiguous tensors below from one launch
            # (gdp_splitnorm.py; bit-identical per row).
            fused = split_heads_l2norm(
                mixed_vkq,
                self.num_householder * self.num_heads,
                self.num_householder * self.num_groups,
                self.num_groups,
                pdl=pdl,
            )
            if fused is not None:
                v, k, q = fused
                return v.view(value.shape), k.view(key.shape), q.view(query.shape)
        # The key and query head rows copied into one buffer (key rows, then
        # query rows, each block laid out as .contiguous() lays it out) and
        # normalized by one l2norm_fwd launch: it normalizes every row of
        # key_head_dim values on its own with the same kernel and constants,
        # so each row's result is that of a launch per tensor.
        key_numel = key.numel()
        packed = mixed_vkq.new_empty(key_numel + query.numel())
        packed[:key_numel].view(key.shape).copy_(key)
        packed[key_numel:].view(query.shape).copy_(query)
        normed = l2norm_fwd(packed.view(-1, self.key_head_dim)).view(-1)
        return (
            value.contiguous(),
            normed[:key_numel].view(key.shape),
            normed[key_numel:].view(query.shape),
        )

    def _spec_conv(
        self,
        attn_metadata: GDNAttentionMetadata,
        mixed_vkq: torch.Tensor,
        conv_weights: torch.Tensor,
        conv_state: torch.Tensor,
        batch: int,
        width: int,
    ) -> torch.Tensor:
        """The verify's conv update over the spec rows (window `width` = 1 + K
        tokens per request): reads and writes each request's conv state slot."""
        spec_indices = attn_metadata.spec_state_indices_tensor
        num_accepted = attn_metadata.num_accepted_tokens
        query_start_loc = attn_metadata.spec_query_start_loc
        assert spec_indices is not None and num_accepted is not None
        assert query_start_loc is not None
        return causal_conv1d_update(
            mixed_vkq,
            conv_state,
            conv_weights,
            None,
            self.activation,
            conv_state_indices=spec_indices[:, 0][:batch],
            num_accepted_tokens=num_accepted,
            query_start_loc=query_start_loc,
            max_query_len=width,
            validate_data=False,
        )

    def _spec_branch(
        self,
        attn_metadata: GDNAttentionMetadata,
        mixed_vkq: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        conv_weights: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Verify a drafted window; the MTP kernel takes it as T tokens per row."""
        spec_indices = attn_metadata.spec_state_indices_tensor
        assert spec_indices is not None
        batch = attn_metadata.num_spec_decodes
        width = spec_indices.size(-1)
        mixed_vkq = self._spec_conv(
            attn_metadata, mixed_vkq, conv_weights, conv_state, batch, width
        )
        dst, slots, read = self._spec_slot_tables(
            attn_metadata, mixed_vkq.size(0), batch, width
        )
        if dst is not None:
            mixed_vkq, b, a = (
                _pad_spec_window(t, dst, batch * width) for t in (mixed_vkq, b, a)
            )
        value, key, query = self._split_heads(mixed_vkq, l2norm_qk=False)
        if self._recurrence:
            logger.info_once(
                "GDP MTP verify: CUDA recurrence kernel, a state per window token"
            )
            gated_delta_product_mtp = gdp_recur.gdp_recur_mtp_cuda
        else:
            gated_delta_product_mtp = self._gdp_decode_kernel()
            # FlashInfer's kernel takes dense, aligned gate rows.
            b, a = (_fresh_aligned(t.contiguous()) for t in (b, a))
        core_out, _ = gated_delta_product_mtp(
            q=query.reshape(batch, width, self.num_groups, self.key_head_dim),
            k=key.reshape(
                batch, width, self.num_householder, self.num_groups, self.key_head_dim
            ),
            v=value.reshape(
                batch, width, self.num_householder, self.num_heads, self.head_dim
            ),
            initial_state=ssm_state,
            initial_state_indices=read.squeeze(1).contiguous(),
            A_log=self.A_log.float(),
            a=a.reshape(batch, width, self.num_heads),
            dt_bias=self.dt_bias.float(),
            b=b.reshape(batch, width, self.num_householder, self.num_heads),
            ssm_state_indices=slots,
            disable_state_update=False,
            use_qk_l2norm=True,
            output=None
            if out is None or dst is not None
            else out.view(batch, width, self.num_heads, self.head_dim),
        )
        core_out = core_out.reshape(batch * width, self.num_heads, self.head_dim)
        return core_out if dst is None else core_out.index_select(0, dst)

    def _spec_slot_tables(
        self,
        attn_metadata: GDNAttentionMetadata,
        n_rows: int,
        batch: int,
        width: int,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """(dst, slots, read) of the spec window: the padding scatter of ragged
        windows (None when every row is a full window), the per-token state
        write slots and the read slot of each row."""
        spec_indices = attn_metadata.spec_state_indices_tensor
        num_accepted = attn_metadata.num_accepted_tokens
        query_start_loc = attn_metadata.spec_query_start_loc
        assert spec_indices is not None and num_accepted is not None
        assert query_start_loc is not None
        # These depend only on the step's metadata, so the first GDP layer builds
        # them and the layers sharing the metadata reuse them. A graph capture
        # builds them again, so that its replays do too.
        cache_key = (n_rows, torch.cuda.is_current_stream_capturing())
        cached = getattr(attn_metadata, "_gdp_spec_slots", None)
        if cached is not None and cached[0] == cache_key:
            dst, slots, read = cached[1]
        else:
            # A proposer may draft fewer than num_spec tokens, leaving the
            # windows ragged, while the MTP kernel wants a rectangular
            # [batch, width] block.
            dst = None
            if n_rows != batch * width:
                dst = _spec_window_rows(query_start_loc, n_rows, batch, width)

            # Resume from the snapshot taken after the last accepted token; that
            # is what makes a rejected draft roll back rather than corrupt the
            # state. vLLM marks unallocated slots with NULL_BLOCK_ID (0); the
            # kernel skips on -1, so without this it writes state into slot 0,
            # which belongs to another request.
            slots = (
                spec_indices[:batch]
                .to(torch.int32)
                .masked_fill(spec_indices[:batch] == NULL_BLOCK_ID, -1)
            )
            # Gather before masking: num_accepted counts the *previous* window,
            # which may be longer than this one, and a masked slot would read as
            # -1 and silently restart the recurrence from a zero state.
            read = slots.gather(1, (num_accepted[:batch].long() - 1).unsqueeze(1))
            if dst is not None:
                # Padded steps must neither snapshot nor write the end state; -1
                # also lands in slots[:, -1] for short rows, skipping that write.
                padded = torch.ones(batch * width, dtype=torch.bool, device=dst.device)
                # index_fill_ takes the value as a kernel argument; assigning
                # through padded[dst] copies it from host memory and syncs.
                padded.index_fill_(0, dst, False)
                slots = slots.masked_fill(padded.view(batch, width), -1)
            spec_slots = (cache_key, (dst, slots, read))
            attn_metadata._gdp_spec_slots = spec_slots  # type: ignore[attr-defined]
        return dst, slots, read

    def _front_fused(
        self,
        attn_metadata: GDNAttentionMetadata,
        mixed_vkq: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        conv_weights: torch.Tensor,
        conv_state: torch.Tensor,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        nums_dict: dict | None,
        pdl: bool,
        phase: GdpCheckpointSplit | None = None,
        g_clamp: float | None = None,
    ):
        """(value, key, query, (g, beta)) of the GDP prefill front end from one
        fused launch (gdp_front.py), or None: the caller runs the conv,
        split-norm and gates kernels. With `phase`, the operands come in its
        split gather's phase order (`phase.num_phase_rows` rows)."""
        if (
            not nums_dict
            or 8 not in nums_dict
            or self.activation != "silu"
            or self.head_dim != 64
            or self.key_head_dim != 128
            or conv_weights.size(-1) != 4
        ):
            return None
        got = gdp_front.front(
            mixed_vkq,
            conv_weights,
            conv_state,
            state_indices,
            attn_metadata.has_initial_state,
            query_start_loc,
            nums_dict[8]["nums"],
            a,
            b,
            self.dt_bias.float(),
            self._neg_exp_a(),
            self.num_householder * self.num_heads,
            self.num_householder * self.num_groups,
            self.num_groups,
            self.num_householder,
            # the conv kernel launches with PDL wherever the platform has it
            pdl=pdl or gdp_front.platform_pdl(),
            phase_rows=None if phase is None else phase.phase_rows,
            num_phase_rows=0 if phase is None else phase.num_phase_rows,
            g_clamp=g_clamp,
        )
        if got is None:
            return None
        v, k, q, g, beta = got
        n = v.size(0)
        return (
            v.view(n, self.num_householder, self.num_heads, self.head_dim),
            k.view(n, self.num_householder, self.num_groups, self.key_head_dim),
            q.view(n, self.num_groups, self.key_head_dim),
            (g, beta),
        )

    def _phase_ordered_split(
        self,
        split: GdpCheckpointSplit | None,
        num_rows: int,
        num_tokens: int,
        num_heads: int,
    ) -> GdpCheckpointSplit | None:
        """Write phase-ordered rows only for a noncontiguous two-call prefill."""
        if split is None or split.phase_rows is None:
            return None
        if split.series_rows is not None and gdp_series.chains(
            num_rows,
            num_tokens,
            num_heads,
            self.num_householder,
            split.phase_rows.device,
        ):
            return None
        return split

    def _prefill_conv(
        self,
        attn_metadata: GDNAttentionMetadata,
        mixed_vkq: torch.Tensor,
        conv_weights: torch.Tensor,
        conv_state: torch.Tensor,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
    ) -> torch.Tensor:
        """The prefill conv over the rows."""
        return causal_conv1d_fn(
            mixed_vkq.transpose(0, 1),
            conv_weights,
            None,
            activation=self.activation,
            conv_states=conv_state,
            has_initial_state=attn_metadata.has_initial_state,
            cache_indices=state_indices,
            query_start_loc=query_start_loc,
            metadata=attn_metadata,
        ).transpose(0, 1)

    def _non_spec_branch(
        self,
        attn_metadata: GDNAttentionMetadata,
        mixed_vkq: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        conv_weights: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        out: torch.Tensor | None = None,
        pdl: bool = False,
    ) -> torch.Tensor:
        # pdl: the prefill's launches as PDL launches (gdp_pdl.py; prefill only).
        state_indices = attn_metadata.non_spec_state_indices_tensor
        query_start_loc = attn_metadata.non_spec_query_start_loc
        assert state_indices is not None and query_start_loc is not None
        prefill = attn_metadata.num_prefills > 0
        if not prefill:
            # Decode rows of the projection: the conv update and the decode
            # kernel take dense rows.
            mixed_vkq = mixed_vkq.contiguous()
        # The conv inputs, kept for the checkpoint's conv window. The prefill
        # reads the projection's rows through their token stride.
        raw_vkq = mixed_vkq

        num_tokens = raw_vkq.size(0)
        heads = gates = None
        checkpoint = None
        split = phase = None
        if prefill:
            checkpoint = attn_metadata.checkpoint if self._exports_checkpoints else None
            split = (
                _gdp_checkpoint_split(checkpoint, mixed_vkq.device)
                if checkpoint is not None
                else None
            )
            phase = self._phase_ordered_split(
                split, state_indices.size(0), num_tokens, ssm_state.size(1)
            )
            if (
                self._conv_l2norm
                and phase is None
                and mixed_vkq.stride(0) == gdp_conv_l2norm.ROW_STRIDE
            ):
                # Conv, split and q/k L2 norm in one launch on the in_proj rows
                # (a gathered step's rows are a dense copy). A phase-ordered
                # split takes the front kernel, which writes that order.
                value, key, query = gdp_conv_l2norm.conv_l2norm(
                    mixed_vkq,
                    conv_weights,
                    conv_state,
                    state_indices,
                    attn_metadata.has_initial_state,
                    query_start_loc,
                )
                n = self.num_householder
                heads = (
                    value.view(num_tokens, n, self.num_heads, self.head_dim),
                    key.view(num_tokens, n, self.num_groups, self.key_head_dim),
                    query,
                )
            else:
                # Conv, split-norm and gates in one launch; None keeps the three.
                front = self._front_fused(
                    attn_metadata,
                    mixed_vkq,
                    b,
                    a,
                    conv_weights,
                    conv_state,
                    state_indices,
                    query_start_loc,
                    getattr(attn_metadata, "nums_dict", None),
                    pdl,
                    phase=phase,
                )
                if front is None:
                    phase = None
                    mixed_vkq = self._prefill_conv(
                        attn_metadata,
                        mixed_vkq,
                        conv_weights,
                        conv_state,
                        state_indices,
                        query_start_loc,
                    )
                else:
                    heads, gates = front[:3], front[3]
        else:
            mixed_vkq = causal_conv1d_update(
                mixed_vkq,
                conv_state,
                conv_weights,
                None,
                self.activation,
                conv_state_indices=state_indices[: attn_metadata.num_decodes],
                validate_data=True,
            )
        # The decode kernel L2-normalizes q/k itself (same rsqrt(sum + 1e-6) as
        # l2norm_fwd, in fp32), saving two kernels per layer and step.
        if heads is None:
            heads = self._split_heads(mixed_vkq, l2norm_qk=prefill, pdl=pdl)
        value, key, query = heads

        if prefill:
            neg_exp_a = self._neg_exp_a()
            dt_bias = self.dt_bias.float()
            if gates is None:
                # g and beta in one kernel (mixed_fast.gdp_gates).
                gates = gdp_gates(
                    a, b, dt_bias, neg_exp_a, self.num_householder, pdl=pdl
                )
            decay = beta = None
            if gates is None:
                # One mixed-dtype add: bf16 -> fp32 (exact), then the same
                # fp32 add as a.float() + dt_bias, in one kernel.
                decay = neg_exp_a * nn.functional.softplus(a + dt_bias)
                beta = b.reshape(
                    num_tokens, self.num_householder, self.num_heads
                ).sigmoid()
            has_initial_state = attn_metadata.has_initial_state
            assert has_initial_state is not None
            # The gather and the zero fill in one PDL launch.
            initial_state = (
                gdp_pdl.gather_rows(ssm_state, state_indices, has_initial_state)
                if pdl
                else None
            )
            if initial_state is None:
                initial_state = ssm_state[state_indices].contiguous()
                # `x[bool_mask] = 0` is x.masked_fill_(mask with trailing unit
                # dims, 0); the mask is a step constant of the layer group.
                fill_mask = metadata_cached(
                    attn_metadata,
                    "_gdp_no_initial_state_fill",
                    has_initial_state,
                    lambda: (~has_initial_state).view(
                        (-1,) + (1,) * (initial_state.dim() - 1)
                    ),
                )
                initial_state.masked_fill_(fill_mask, 0)
            if split is not None:
                assert checkpoint is not None
                if gates is None:
                    assert decay is not None and beta is not None
                    split_g, split_beta = decay.exp(), beta.float()
                else:
                    split_g, split_beta = gates[0], gates[1]
                return self._split_prefill(
                    split,
                    checkpoint,
                    attn_metadata=attn_metadata,
                    raw_vkq=raw_vkq,
                    query=query,
                    key=key,
                    value=value,
                    g=split_g,
                    beta=split_beta,
                    initial_state=initial_state,
                    conv_state=conv_state,
                    ssm_state=ssm_state,
                    state_indices=state_indices,
                    query_start_loc=query_start_loc,
                    out=out,
                    pdl=pdl,
                    phase_ordered=phase is not None,
                )
            core_out, last_state = gdp_prefill(
                query,
                key,
                value,
                decay,  # type: ignore[arg-type]
                beta,  # type: ignore[arg-type]
                initial_state,
                query_start_loc,
                out,
                gates=gates,
            )
            # The final-state scatter in one PDL launch, else index_put_.
            if not (pdl and gdp_pdl.scatter_rows(ssm_state, state_indices, last_state)):
                ssm_state.index_put_((state_indices,), last_state.to(ssm_state.dtype))
            return core_out

        # Decode applies the gating itself, so it takes the raw logits in the
        # model dtype -- unlike prefill, which consumes fp32 gates directly.
        num_decodes = attn_metadata.num_decodes
        # FlashInfer's kernel takes dense, aligned gate rows.
        b, a = (_fresh_aligned(t.contiguous()) for t in (b, a))
        decode_indices = state_indices[:num_decodes].to(torch.int32)
        core_out, _ = self._gdp_decode_kernel()(
            q=query.reshape(num_decodes, 1, self.num_groups, self.key_head_dim),
            k=key.reshape(
                num_decodes, 1, self.num_householder, self.num_groups, self.key_head_dim
            ),
            v=value.reshape(
                num_decodes, 1, self.num_householder, self.num_heads, self.head_dim
            ),
            initial_state=ssm_state,
            initial_state_indices=decode_indices,
            A_log=self.A_log.float(),
            a=a.reshape(num_decodes, 1, self.num_heads),
            dt_bias=self.dt_bias.float(),
            b=b.reshape(num_decodes, 1, self.num_householder, self.num_heads),
            ssm_state_indices=decode_indices.unsqueeze(1),
            disable_state_update=False,
            use_qk_l2norm=True,  # q/k are not normalized above for decode
            output=None
            if out is None
            else out.view(num_decodes, 1, self.num_heads, self.head_dim),
        )
        return core_out.reshape(num_tokens, self.num_heads, self.head_dim)

    def _export_checkpoints(
        self,
        checkpoint: MambaPrefillCheckpointMetadata,
        *,
        raw_vkq: torch.Tensor,
        conv_state: torch.Tensor,
        query_start_loc: torch.Tensor,
        last_1: torch.Tensor,
        ssm_state: torch.Tensor,
        rows: torch.Tensor | None = None,
    ) -> None:
        """Publish each checkpoint: the state there (`last_1`, one row per
        non-spec row, or row `rows[i]` for row i) and the conv window before
        it."""
        self._checkpoint_exporter.export(
            checkpoint,
            raw_qkv=raw_vkq,
            conv_state=conv_state,
            cu_seqlens=query_start_loc,
            recurrent_checkpoint=last_1,
            recurrent_state=ssm_state,
            recurrent_rows=rows,
            trackers=self.kv_cache[-1] if self.use_replayssm else None,
        )

    def _series_prefill(
        self,
        split: GdpCheckpointSplit,
        checkpoint: MambaPrefillCheckpointMetadata,
        *,
        raw_vkq: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        out: torch.Tensor,
        pdl: bool = False,
    ) -> torch.Tensor | None:
        """The checkpoint split as one whole-row FROST call whose after-block
        series holds each row's checkpoint state (gdp_series.py). None, with
        nothing written, when the series does not apply: an offset off the
        64-token cadence or a call FROST does not chain (the two calls are then
        as fast). `pdl`: gdp_pdl.py."""
        if split.series_rows is None:
            gdp_series.count("off_cadence")
            return None
        if not gdp_series.chains(
            initial_state.size(0),
            query.size(0),
            initial_state.size(1),
            self.num_householder,
            query.device,
        ):
            gdp_series.count("no_chain")
            return None
        series = torch.empty(
            (split.series_cap,) + tuple(initial_state.shape[1:]),
            dtype=initial_state.dtype,
            device=query.device,
        )
        res = gdp_series.gdp_prefill_series(
            query,
            key.flatten(0, 1),
            value.flatten(0, 1),
            g,
            beta.flatten(0, 1),
            self.num_householder,
            initial_state,
            query_start_loc,
            out,
            series,
        )
        gdp_series.count("series")
        # Export first, then the final states: a checkpoint slot that is also
        # the running slot ends with the final state, as in the split.
        self._export_checkpoints(
            checkpoint,
            raw_vkq=raw_vkq,
            conv_state=conv_state,
            query_start_loc=query_start_loc,
            last_1=series if pdl else series.index_select(0, split.series_rows),
            ssm_state=ssm_state,
            rows=split.series_rows if pdl else None,
        )
        if not (pdl and gdp_pdl.scatter_rows(ssm_state, state_indices, res[1])):
            ssm_state[state_indices] = res[1].to(ssm_state.dtype)
        return out

    def _split_prefill(
        self,
        split: GdpCheckpointSplit,
        checkpoint: MambaPrefillCheckpointMetadata,
        *,
        attn_metadata: GDNAttentionMetadata | None = None,
        raw_vkq: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        out: torch.Tensor | None,
        pdl: bool = False,
        phase_ordered: bool = False,
    ) -> torch.Tensor:
        """Prefill with internal checkpoints: the recurrence in two calls.

        Everything before the recurrence (conv, l2norm, gates) is per token and
        runs once over the whole query: a token's conv reads the same three
        inputs whether they come from the conv state or the query. Phase 1 is
        pass A's call, its returned states are the checkpoints; phase 2 is pass
        B's, started from them as stored in the cache. `pdl`: gdp_pdl.py.
        With `phase_ordered` the fused front end already gathered the operands.
        """
        # The front end can pad the operands between phases.
        num_tokens = raw_vkq.size(0)
        if out is None:
            out = query.new_empty((num_tokens, self.num_heads, self.head_dim))
        if phase_ordered:
            # `_phase_ordered_split` found the series call does not take it.
            assert split.tokens is not None
            gdp_series.count(
                "no_chain" if split.series_rows is not None else "off_cadence"
            )
        else:
            res = self._series_prefill(
                split,
                checkpoint,
                raw_vkq=raw_vkq,
                query=query,
                key=key,
                value=value,
                g=g,
                beta=beta,
                initial_state=initial_state,
                conv_state=conv_state,
                ssm_state=ssm_state,
                state_indices=state_indices,
                query_start_loc=query_start_loc,
                out=out,
                pdl=pdl,
            )
            if res is not None:
                return res
        tensors = (query, key, value, g, beta)

        def run(
            parts: tuple[torch.Tensor, ...],
            init: torch.Tensor,
            cu_seqlens: torch.Tensor,
            output: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            q, k, v, g_part, b = parts
            # q/k are normalized above
            return gdp_prefill_fast.gdp_prefill(
                q,
                k.flatten(0, 1),
                v.flatten(0, 1),
                g_part,
                b.flatten(0, 1),
                self.num_householder,
                init,
                cu_seqlens,
                output,
            )

        n1 = split.num_tokens_1
        # Both phases share one output, scattered back to token order at the end.
        fused = tensors if phase_ordered else None
        if not phase_ordered and split.tokens is not None:
            fused = gdp_splitgather.gather(split.tokens, n1, tensors, pdl=pdl)
        n1p = gdp_splitgather.padded_n1(n1)
        if fused is not None:
            out_p = out.new_empty((n1p + num_tokens - n1, *out.shape[1:]))
            core_1, last_1 = run(
                tuple(t[:n1] for t in fused),
                initial_state,
                split.cu_seqlens_1,
                out_p[:n1],
            )
            if core_1.data_ptr() != out_p.data_ptr():
                out_p[:n1].copy_(core_1)
        elif split.tokens_1 is None:
            core_1, last_1 = run(
                tuple(t[:n1] for t in tensors),
                initial_state,
                split.cu_seqlens_1,
                out[:n1],
            )
        else:
            core_1, last_1 = run(
                tuple(t.index_select(0, split.tokens_1) for t in tensors),
                initial_state,
                split.cu_seqlens_1,
                None,
            )
            out.index_copy_(0, split.tokens_1, core_1)
        last_1 = last_1.contiguous()
        # If all rows continue in order, phase 2 can consume phase 1 directly.
        all_rows = split.rows_2.numel() == state_indices.numel()
        if not all_rows and not (
            pdl and gdp_pdl.scatter_rows(ssm_state, state_indices, last_1)
        ):
            ssm_state[state_indices] = last_1.to(ssm_state.dtype)
        # Publish each checkpoint: phase 1's state there and the conv window
        # before it. Skips rows without one and null slots.
        self._export_checkpoints(
            checkpoint,
            raw_vkq=raw_vkq,
            conv_state=conv_state,
            query_start_loc=query_start_loc,
            last_1=last_1,
            ssm_state=ssm_state,
        )
        # Pass B would read the checkpoint back from the cache, i.e. in the
        # cache dtype.
        init_2 = None
        if all_rows:
            init_2 = last_1.to(ssm_state.dtype)
        elif pdl and last_1.dtype == ssm_state.dtype:
            init_2 = gdp_pdl.gather_rows(last_1, split.rows_2)
        if init_2 is None:
            init_2 = last_1.index_select(0, split.rows_2).to(ssm_state.dtype)
        if fused is not None:
            assert split.tokens is not None
            out_2 = out_p[n1p:]
            core_2, last_2 = run(
                tuple(t[n1p:] for t in fused),
                init_2,
                split.cu_seqlens_2,
                out_2,
            )
            if core_2.data_ptr() != out_2.data_ptr():
                out_2.copy_(core_2)
            if not gdp_splitgather.scatter(split.tokens, n1, out_p, out, pdl=pdl):
                out.index_copy_(0, split.tokens_1, out_p[:n1])
                out.index_copy_(0, split.tokens_2, out_2)
        elif split.tokens_2 is None:
            # Pass B's inputs were fresh (512-byte aligned) allocations; a tail
            # slice keeps that alignment when n1 is a multiple of the block
            # (one prefill row). Otherwise copy, so the kernel sees the same
            # alignment as pass B did (16-byte align: copy only below 16
            # bytes, the kernel's results do not depend on more).
            out_2 = out[n1:]
            core_2, last_2 = run(
                tuple(_fresh_aligned(t[n1:]) for t in tensors),
                init_2,
                split.cu_seqlens_2,
                out_2 if out_2.data_ptr() % _GDP_IN_ALIGN == 0 else None,
            )
            if core_2.data_ptr() != out_2.data_ptr():
                out_2.copy_(core_2)
        else:
            core_2, last_2 = run(
                tuple(t.index_select(0, split.tokens_2) for t in tensors),
                init_2,
                split.cu_seqlens_2,
                None,
            )
            out.index_copy_(0, split.tokens_2, core_2)
        if all_rows:
            rows_2_slots = state_indices
        elif attn_metadata is not None:
            # The checkpointed rows' slots: a step constant of the layer group.
            rows_2_slots = metadata_cached(
                attn_metadata,
                "_gdp_rows_2_slots",
                split,
                lambda: state_indices.index_select(0, split.rows_2),
            )
        else:
            rows_2_slots = state_indices.index_select(0, split.rows_2)
        if not (pdl and gdp_pdl.scatter_rows(ssm_state, rows_2_slots, last_2)):
            ssm_state[rows_2_slots] = last_2.to(ssm_state.dtype)
        return out


def nemotron_shortcut_gdp(
    x: torch.Tensor,
    b: torch.Tensor | None,
    a: torch.Tensor | None,
    core_out: torch.Tensor,
    layer_name: str,
) -> None:
    """The GDP conv and recurrence. `x` is the conv input (`mixed_vkq`) with
    its `b` and `a`, or, under `--use-replayssm`, the whole in_proj output
    with no `b` and `a`: the replay op slices them itself, and `core_out`
    then holds the gated norm's output."""
    self = get_forward_context().no_compile_layers[layer_name]
    if b is None or a is None:
        self._forward_replay(x, core_out)
    else:
        self._forward(x, b, a, core_out)


direct_register_custom_op(
    op_name="nemotron_shortcut_gdp",
    op_func=nemotron_shortcut_gdp,
    mutates_args=["core_out"],
)


def nemotron_shortcut_gdp_plan(x: torch.Tensor, layer_name: str) -> None:
    """The step's GDP replay bookkeeping for every KV-cache group, at the start
    of the forward (`NemotronShortcutGDPMixer.plan_replay_step`); `layer_name`
    is the forward's first GDP layer. `x` only places the op in the graph."""
    get_forward_context().no_compile_layers[layer_name].plan_replay_step()


def nemotron_shortcut_gdp_plan_fake(x: torch.Tensor, layer_name: str) -> None:
    return None


direct_register_custom_op(
    op_name="nemotron_shortcut_gdp_plan",
    op_func=nemotron_shortcut_gdp_plan,
    fake_impl=nemotron_shortcut_gdp_plan_fake,
)
# It returns nothing and mutates no argument: keep the graph from dropping it.
has_side_effect(torch.ops.vllm.nemotron_shortcut_gdp_plan.default)
