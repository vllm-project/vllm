# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import enum
import math
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from typing import Annotated

import numpy as np
import torch
from torch import nn
from transformers import (
    BatchFeature,
    WhisperConfig,
    WhisperFeatureExtractor,
)
from transformers.models.whisper.modeling_whisper import sinusoids

from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, ModelConfig, SpeechToTextConfig, VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.config.speech_to_text import SpeechToTextParams
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.inputs import (
    ExplicitEncoderDecoderPrompt,
    MultiModalDataDict,
    PromptType,
    TextPrompt,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import get_act_fn
from vllm.model_executor.layers.attention import (
    Attention,
    CrossAttention,
    MMEncoderAttention,
)
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.whisper_utils import (
    ISO639_1_SUPPORTED_LANGS,
)
from vllm.model_executor.offloader import get_offloader
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    MultiModalFieldConfig,
    MultiModalKwargsItems,
)
from vllm.multimodal.parse import MultiModalDataItems, MultiModalDataParser
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseProcessingInfo,
    EncDecMultiModalProcessor,
    PromptReplacement,
    PromptUpdate,
)
from vllm.multimodal.processing.processor import HFMultiModalInputs
from vllm.renderers import TokenizeParams
from vllm.tokenizers import TokenizerLike
from vllm.transformers_utils.processor import cached_processor_from_config
from vllm.utils.jsontree import json_map_leaves
from vllm.utils.tensor_schema import TensorSchema, TensorShape
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backend import (
    AttentionType,
)

from .interfaces import (
    MultiModalEmbeddings,
    SupportsLoRA,
    SupportsMultiModal,
    SupportsTranscription,
)
from .utils import (
    AutoWeightsLoader,
    WeightsMapper,
    cast_overflow_tensors,
    make_layers,
    maybe_prefix,
)

logger = init_logger(__name__)


# Word-timestamp capture (opt-in): record cross-attention Q/K before the fused
# kernel and recompute softmax(Q.K^T) + DTW on ``alignment_heads`` post-forward,
# so the fused backends need not expose attention weights. State is module-level
# so the compiled forward reads the enable flag as a compile-time constant.
_WORD_ALIGN_ENABLED = False
# Per-slot capture buffers, keyed by a stable request slot the runner assigns.
_WORD_ALIGN_QBUF: torch.Tensor | None = None  # [layers, slots, max_tgt, d_model]
_WORD_ALIGN_KBUF: torch.Tensor | None = None  # [layers, slots, max_src, d_model]
# Destination row per captured token/frame (slot * max_positions + pos), which
# the runner uploads before each forward. Layer-major buffers make it the same
# row in every layer, so one index serves them all.
_WORD_ALIGN_QIDX: torch.Tensor | None = None  # [max_q_tokens]
_WORD_ALIGN_KIDX: torch.Tensor | None = None  # [max_k_frames]
# Actual (pre-padding) encoder-frame count per slot, for DTW cropping. Whisper
# pads audio to 30s so the encoder always emits 1500 frames; without cropping to
# the real length the DTW degenerates on short clips.
_WORD_ALIGN_NFRAMES: torch.Tensor | None = None  # [max_slots]
_WORD_ALIGN_POOL: ThreadPoolExecutor | None = None  # parallel per-request DTW


@torch.library.custom_op("whisper_align::capture", mutates_args={"qbuf", "kbuf"})
def _word_align_capture(
    q: torch.Tensor,
    k: torch.Tensor | None,
    qbuf: torch.Tensor,
    kbuf: torch.Tensor,
    qidx: torch.Tensor,
    kidx: torch.Tensor,
    layer: int,
) -> None:
    # Stateless scatter into per-slot buffers using runner-provided row
    # indices; CUDA-graph safe (index_copy_ + static buffers).
    nq = q.shape[0]
    if nq > qidx.shape[0]:  # skip oversized profiling/warmup batch
        return
    ql, _, _, qd = qbuf.shape
    qbuf.view(ql, -1, qd)[layer].index_copy_(0, qidx[:nq], q.to(qbuf.dtype))
    if k is not None:
        nk = k.shape[0]
        if nk <= kidx.shape[0]:
            kl, _, _, kd = kbuf.shape
            kbuf.view(kl, -1, kd)[layer].index_copy_(0, kidx[:nk], k.to(kbuf.dtype))


@_word_align_capture.register_fake
def _(q, k, qbuf, kbuf, qidx, kidx, layer):
    return None


def _word_align_median_filter(x: torch.Tensor, width: int) -> torch.Tensor:
    pad = width // 2
    if x.shape[-1] <= pad:  # too few frames for reflect-pad (near-silent clip)
        return x
    xp = nn.functional.pad(x, (pad, pad), mode="reflect")
    return xp.unfold(-1, width, 1).median(dim=-1).values


def _word_align_neg_weights(
    qbuf: torch.Tensor,
    kbuf: torch.Tensor,
    n_positions: int,
    alignment_heads: list[tuple[int, int]],
    num_heads: int,
    head_dim: int,
    num_audio_frames: int,
    median_filter_width: int,
) -> torch.Tensor:
    """GPU part: recompute cross-attention on ``alignment_heads``, standardize +
    median-filter, and return the negated weight matrix (float32) still on the
    device. The caller fetches it, so one step's finishing requests can queue all
    their device work before anything waits on it."""
    scaling = head_dim**-0.5
    frames = num_audio_frames // 2  # encoder downsamples audio frames by 2
    # Cast once per *layer*, not once per head: several alignment heads share a
    # layer (turbo: 6 heads over 2 layers), and re-casting the whole encoder K
    # per head rewrote max_source_positions x d_model floats each time.
    qc: dict[int, torch.Tensor] = {}
    kc: dict[int, torch.Tensor] = {}
    for layer, _ in alignment_heads:
        if layer in qc:
            continue
        qc[layer] = (
            qbuf[layer, :n_positions].float().view(n_positions, num_heads, head_dim)
        )
        kc[layer] = kbuf[layer].float().view(-1, num_heads, head_dim)
    per_head = []
    for layer, head in alignment_heads:
        q, k = qc[layer], kc[layer]
        # The softmax still normalizes over every encoder frame (transformers
        # parity); cropping to the real frames before the stack only shrinks the
        # copy, from n_heads x n_positions x max_frames down to the real length.
        per_head.append(
            torch.softmax(scaling * (q[:, head] @ k[:, head].T), dim=-1)[..., :frames]
        )
    weights = torch.stack(per_head)
    weights = (weights - weights.mean(-2, keepdim=True)) / weights.std(
        -2, keepdim=True, unbiased=False
    )
    weights = _word_align_median_filter(weights, median_filter_width).mean(dim=0)
    return (-weights).float()


def _word_align_fetch(weights: list[torch.Tensor]) -> list[np.ndarray]:
    """Bring a step's weight matrices to the host in a single copy.

    The per-request matrices differ in shape (decoder positions x real encoder
    frames), so they are flattened into one transfer and viewed back out. Copying
    them one at a time would make each request's recompute a separate blocking
    wait; one copy lets them queue and pays a single synchronization.
    """
    if len(weights) == 1:
        return [weights[0].cpu().numpy()]
    flat = torch.cat([w.reshape(-1) for w in weights]).cpu().numpy()
    out: list[np.ndarray] = []
    offset = 0
    for w in weights:
        end = offset + w.numel()
        out.append(flat[offset:end].reshape(w.shape))
        offset = end
    return out


def _word_align_finishing(
    req_ids: list[str],
    sampled_token_ids: list[list[int]],
    req_slots: dict[str, int],
    req_npos: dict[str, int],
    req_final_npos: dict[str, int],
    eos_token_id: int,
) -> list[tuple[str, int, int]]:
    """Pick the ``(req_id, slot, n_positions)`` triples to align this step.

    The readout runs in the worker, where finish reasons are not known yet -- the
    scheduler decides those a step later, by which time the capture slot may have
    been handed to another request. So "is this the last decode step?" is inferred
    from what the worker does know: the request emitted eos, or it just used the
    last decoder position its token budget allows.
    """
    finishing: list[tuple[str, int, int]] = []
    for i, req_id in enumerate(req_ids):
        toks = sampled_token_ids[i] if i < len(sampled_token_ids) else None
        if not toks:
            continue
        slot = req_slots.get(req_id)
        n = req_npos.get(req_id, 0)
        if slot is None or n <= 0:
            continue
        # No budget recorded -> a bound that no request can reach, so only eos
        # triggers the readout (the pre-existing behaviour).
        if toks[-1] != eos_token_id and n < req_final_npos.get(req_id, 1 << 62):
            continue
        finishing.append((req_id, slot, n))
    return finishing


def _word_align_dtw_core(neg_weights: np.ndarray, time_precision: float) -> np.ndarray:
    """Scalar DTW over the cost matrix, written for numba (see
    ``_word_align_dtw_kernel``); do not call this uncompiled.

    Bit-identical to transformers' ``_dynamic_time_warping``: same float32
    arithmetic, same tie-breaking, and row-major cell order resolves the same
    dependencies (``[i-1,j-1]``, ``[i-1,j]``, ``[i,j-1]`` are all already final).
    """
    n, m = neg_weights.shape
    cost = np.full((n + 1, m + 1), np.inf, dtype=np.float32)
    cost[0, 0] = np.float32(0.0)
    trace = np.zeros((n + 1, m + 1), dtype=np.int8)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c0 = cost[i - 1, j - 1]
            c1 = cost[i - 1, j]
            c2 = cost[i, j - 1]
            if c0 < c1 and c0 < c2:
                t = 0
            elif c1 < c0 and c1 < c2:
                t = 1
            else:
                t = 2
            mn = c0 if c0 < c1 else c1
            if c2 < mn:
                mn = c2
            # ``np.minimum`` propagates NaN but a bare ``<`` chain does not, and
            # NaN does reach here (a one-position request standardizes by a zero
            # std). c1 is already covered by the else-branch above.
            if c0 != c0:
                mn = c0
            if c2 != c2:
                mn = c2
            cost[i, j] = neg_weights[i - 1, j - 1] + mn
            trace[i, j] = t
    # Backtrace. Outside the grid the trace is fixed: row 0 walks left, column 0
    # walks up (transformers seeds trace[0, :] = 2 and trace[:, 0] = 1).
    cap = n + m + 2
    bt_text = np.empty(cap, dtype=np.int64)
    bt_time = np.empty(cap, dtype=np.int64)
    i = n
    j = m
    cnt = 0
    while i > 0 or j > 0:
        bt_text[cnt] = i - 1
        bt_time[cnt] = j - 1
        cnt += 1
        if i == 0:
            t = 2
        elif j == 0:
            t = 1
        else:
            t = trace[i, j]
        if t == 0:
            i -= 1
            j -= 1
        elif t == 1:
            i -= 1
        else:
            j -= 1
    # Walk the backtrace in forward order and keep the first frame of each
    # decoder position (the "jumps" mask in the transformers reference).
    out = np.empty(cnt, dtype=np.float64)
    k = 0
    prev_text = np.int64(-1)
    for p in range(cnt - 1, -1, -1):
        if p == cnt - 1 or bt_text[p] != prev_text:
            out[k] = np.float64(bt_time[p]) * time_precision
            k += 1
        prev_text = bt_text[p]
    return out[:k]


def _word_align_dtw_numpy(neg_weights: np.ndarray, time_precision: float) -> np.ndarray:
    """Fallback for builds without numba: same DTW, vectorized over
    anti-diagonals. An order of magnitude slower than the compiled kernel, so it
    is a portability path; it is also the bit-exact reference that kernel is
    tested against."""
    n, m = neg_weights.shape
    cost = np.full((n + 1, m + 1), np.inf, dtype=np.float32)
    cost[0, 0] = 0.0
    trace = np.zeros((n + 1, m + 1), dtype=np.int8)
    for d in range(2, n + m + 1):
        i = np.arange(max(1, d - m), min(n, d - 1) + 1)
        if not i.size:
            continue
        j = d - i
        c0, c1, c2 = cost[i - 1, j - 1], cost[i - 1, j], cost[i, j - 1]
        t = np.full(i.shape, 2, dtype=np.int8)
        t[(c0 < c1) & (c0 < c2)] = 0
        t[(c1 < c0) & (c1 < c2)] = 1
        cost[i, j] = neg_weights[i - 1, j - 1] + np.minimum(np.minimum(c0, c1), c2)
        trace[i, j] = t
    trace[0, :] = 2
    trace[:, 0] = 1
    i, j, path = n, m, []
    while i > 0 or j > 0:
        path.append((i - 1, j - 1))
        t = trace[i, j]
        if t == 0:
            i -= 1
            j -= 1
        elif t == 1:
            i -= 1
        else:
            j -= 1
    text_idx = np.array([p[0] for p in path[::-1]])
    time_idx = np.array([p[1] for p in path[::-1]])
    jumps = np.pad(np.diff(text_idx), (1, 0), constant_values=1).astype(bool)
    return time_idx[jumps] * time_precision


_WORD_ALIGN_DTW_KERNEL: Callable[[np.ndarray, float], np.ndarray] | None = None


def _word_align_dtw_kernel() -> Callable[[np.ndarray, float], np.ndarray]:
    """Resolve (once) the DTW kernel: numba-compiled if numba is installed.

    The DTW is the host-side bottleneck: an n x m cost matrix (m = 750 encoder
    frames for a 30s window) whose cells are strictly sequential, since each
    depends on its three predecessors. That defeats vectorization -- the numpy
    form is dispatch-bound on tiny arrays, and a GPU version needs n+m-1
    sequential launches -- so a compiled scalar loop wins by an order of
    magnitude. numba is already a vLLM requirement and is used the same way in
    ``ngram_proposer``, so this adds no dependency; ``_word_align_dtw_numpy``
    keeps numba-less builds working.
    """
    global _WORD_ALIGN_DTW_KERNEL
    if _WORD_ALIGN_DTW_KERNEL is None:
        try:
            from numba import njit
        except ImportError:
            logger.warning_once(
                "numba is not installed; Whisper word timestamps will use the "
                "numpy DTW fallback, which is ~30x slower per request."
            )
            _WORD_ALIGN_DTW_KERNEL = _word_align_dtw_numpy
        else:
            # nogil matters as much as the speed: it lets the per-request DTWs
            # of one step actually run in parallel on the thread pool.
            _WORD_ALIGN_DTW_KERNEL = njit(cache=True, nogil=True)(_word_align_dtw_core)
    return _WORD_ALIGN_DTW_KERNEL


def _word_align_dtw(
    neg_weights: np.ndarray, time_precision: float = 0.02
) -> list[float]:
    """CPU part: DTW-align decoder positions to audio frames, one onset time (s)
    per position. Bit-identical to transformers' ``_dynamic_time_warping``
    (same tie-breaking)."""
    kernel = _word_align_dtw_kernel()
    return kernel(np.ascontiguousarray(neg_weights), time_precision).tolist()


class WhisperPosEmbedType(enum.Enum):
    SINUSOIDAL = "sinusoidal"
    ROPE = "rope"
    LEARNED = "learned"


class WhisperAudioInputs(TensorSchema):
    """Dimensions:
    - b: Batch size
    - nmb: Number of mel bins
    - t: Time frames (M)
    """

    input_features: Annotated[
        list[torch.Tensor] | None,
        TensorShape("b", "nmb", "t"),
    ]


class WhisperEncoderAttention(MMEncoderAttention):
    """Multi-headed attention for Whisper encoder with 2D tensor support."""

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: torch.Tensor | None = None,  # Only used for Flash Attention
        # Only used for FlashInfer CuDNN backend.
        sequence_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Input shape: batch_size x seq_len x hidden_size
        or seq_len x hidden_size
        """
        is_2d = query.dim() == 2
        if is_2d:
            query = query.unsqueeze(0)
            key = key.unsqueeze(0)
            value = value.unsqueeze(0)

        # Call the parent forward method
        out = super().forward(
            query,
            key,
            value,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )

        if is_2d:
            out = out.squeeze(0)

        return out


class WhisperPositionalEmbedding(nn.Embedding):
    def __init__(self, num_positions: int, embedding_dim: int):
        super().__init__(num_positions, embedding_dim)

    def forward(self, position_ids):
        return self.weight[position_ids]


class WhisperAttention(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        bias: bool = True,
        attn_type: AttentionType = AttentionType.DECODER,
        per_layer_sliding_window: int | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.embed_dim = embed_dim
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        if self.total_num_heads >= tp_size:
            # Number of heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            assert self.total_num_heads % tp_size == 0
        else:
            # Number of heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            assert tp_size % self.total_num_heads == 0
        self.num_kv_heads = max(1, self.total_num_heads // tp_size)
        self.head_dim = self.embed_dim // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.attn_type = attn_type

        if (self.head_dim * num_heads) != self.embed_dim:
            raise ValueError(
                f"embed_dim must be divisible by num_heads (got `embed_dim`: "
                f"{self.embed_dim} and `num_heads`: {num_heads})."
            )
        self.scaling = self.head_dim**-0.5

        self._init_qkv(embed_dim, bias, quant_config, prefix=prefix)
        self.out_proj = RowParallelLinear(
            input_size=embed_dim,
            output_size=embed_dim,
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.out_proj",
        )
        if attn_type == AttentionType.ENCODER:
            self.attn = WhisperEncoderAttention(
                self.num_heads,
                self.head_dim,
                self.scaling,
                num_kv_heads=self.num_kv_heads,
            )
        elif self.attn_type == AttentionType.ENCODER_DECODER:
            self.attn = CrossAttention(
                self.num_heads,
                self.head_dim,
                self.scaling,
                num_kv_heads=self.num_kv_heads,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=f"{prefix}.attn",
                attn_type=self.attn_type,
            )
        else:  # AttentionType.DECODER (regular decoder self-attention)
            self.attn = Attention(
                self.num_heads,
                self.head_dim,
                self.scaling,
                num_kv_heads=self.num_kv_heads,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=f"{prefix}.attn",
                attn_type=self.attn_type,
                per_layer_sliding_window=per_layer_sliding_window,
            )

    def _init_qkv(
        self,
        embed_dim: int,
        bias: bool = True,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        self.qkv_proj = QKVParallelLinear(
            hidden_size=embed_dim,
            head_size=self.head_dim,
            total_num_heads=self.total_num_heads,
            total_num_kv_heads=self.total_num_heads,
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: torch.Tensor | None = None,  # Only used for Flash Attention
        # Only used for FlashInfer CuDNN backend.
        sequence_lengths: torch.Tensor | None = None,
    ):
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        if cu_seqlens is None:
            attn_output = self.attn(q, k, v)
        else:
            assert self.attn_type == AttentionType.ENCODER, (
                "Variable-length attention metadata is only supported for "
                "encoder self-attention."
            )
            attn_output = self.attn(
                q,
                k,
                v,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                sequence_lengths=sequence_lengths,
            )

        output, _ = self.out_proj(attn_output)

        return output


class WhisperCrossAttention(WhisperAttention):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        bias: bool = True,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__(
            embed_dim=embed_dim,
            num_heads=num_heads,
            bias=bias,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=prefix,
            attn_type=AttentionType.ENCODER_DECODER,
        )
        # Decoder-layer index for word-timestamp capture (-1 if not a decoder).
        try:
            self._align_layer = int(prefix.split("layers.")[1].split(".")[0])
        except (IndexError, ValueError):
            self._align_layer = -1

    def _init_qkv(
        self,
        embed_dim: int,
        bias: bool = True,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        self.q_proj = ColumnParallelLinear(
            input_size=embed_dim,
            output_size=embed_dim,
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.q_proj",
        )
        # Use MergedColumnParallelLinear for K and V projections.
        # This enables LoRA support via MergedColumnParallelLinearWithLoRA
        # which handles 2-slice configurations.
        self.kv_proj = MergedColumnParallelLinear(
            input_size=embed_dim,
            output_sizes=[embed_dim, embed_dim],
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_proj",
        )

    def forward(  # type: ignore[override]
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None,
    ):
        q, _ = self.q_proj(hidden_states)

        # Encoder hidden states are only computed once during prefill phase.
        # Afterwards, the keys and values should be available in the kv-cache.
        if encoder_hidden_states is not None:
            kv, _ = self.kv_proj(encoder_hidden_states)
            k, v = kv.split([self.kv_size, self.kv_size], dim=-1)
        else:
            k = v = None

        # Capture Q (and encoder K at prefill) before the fused kernel.
        if _WORD_ALIGN_ENABLED and self._align_layer >= 0:
            torch.ops.whisper_align.capture(
                q,
                k,
                _WORD_ALIGN_QBUF,
                _WORD_ALIGN_KBUF,
                _WORD_ALIGN_QIDX,
                _WORD_ALIGN_KIDX,
                self._align_layer,
            )

        attn_output = self.attn(q, k, v)

        output, _ = self.out_proj(attn_output)

        return output


class WhisperMLP(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        ffn_dim: int,
        act_fn: str,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()

        self.activation_fn = get_act_fn(act_fn)
        self.fc1 = ColumnParallelLinear(
            input_size=embed_dim,
            output_size=ffn_dim,
            quant_config=quant_config,
            prefix=f"{prefix}.fc1",
        )
        self.fc2 = RowParallelLinear(
            input_size=ffn_dim,
            output_size=embed_dim,
            quant_config=quant_config,
            prefix=f"{prefix}.fc2",
        )

    def forward(self, hidden_states: torch.Tensor):
        hidden_states, _ = self.fc1(hidden_states)
        hidden_states = self.activation_fn(hidden_states)
        hidden_states, _ = self.fc2(hidden_states)
        return hidden_states


class WhisperEncoderLayer(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        sliding_window = getattr(config, "sliding_window", None)
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config

        self.embed_dim = config.d_model
        self.self_attn = WhisperAttention(
            embed_dim=self.embed_dim,
            num_heads=config.encoder_attention_heads,
            attn_type=AttentionType.ENCODER,
            per_layer_sliding_window=sliding_window,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
        )
        self.self_attn_layer_norm = nn.LayerNorm(self.embed_dim)
        self.mlp = WhisperMLP(
            embed_dim=config.d_model,
            ffn_dim=config.encoder_ffn_dim,
            act_fn=config.activation_function,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.final_layer_norm = nn.LayerNorm(self.embed_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: torch.Tensor | None = None,  # Only used for Flash Attention
        # Only used for FlashInfer CuDNN backend.
        sequence_lengths: torch.Tensor | None = None,
    ):
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        hidden_states = cast_overflow_tensors(hidden_states)

        return hidden_states


class WhisperDecoderLayer(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config

        self.self_attn = WhisperAttention(
            embed_dim=config.d_model,
            num_heads=config.decoder_attention_heads,
            attn_type=AttentionType.DECODER,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
        )
        self.self_attn_layer_norm = nn.LayerNorm(config.d_model)
        self.encoder_attn = WhisperCrossAttention(
            embed_dim=config.d_model,
            num_heads=config.decoder_attention_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.encoder_attn",
        )
        self.encoder_attn_layer_norm = nn.LayerNorm(config.d_model)
        self.mlp = WhisperMLP(
            embed_dim=config.d_model,
            ffn_dim=config.decoder_ffn_dim,
            act_fn=config.activation_function,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.final_layer_norm = nn.LayerNorm(config.d_model)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None,
    ):
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states = self.self_attn(hidden_states=hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.encoder_attn_layer_norm(hidden_states)
        hidden_states = self.encoder_attn(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class WhisperEncoder(nn.Module):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        init_in_fp32: bool = False,
        enable_pp: bool = True,
    ):
        super().__init__()
        config = vllm_config.model_config.hf_config
        embed_dim = config.d_model

        self.pos_embed_type = WhisperPosEmbedType(
            getattr(config, "pos_embed", "sinusoidal")
        )
        self.num_mel_bins = config.num_mel_bins
        self.max_source_positions = config.max_source_positions
        self.embed_scale = math.sqrt(embed_dim) if config.scale_embedding else 1.0

        self.conv1 = nn.Conv1d(self.num_mel_bins, embed_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(embed_dim, embed_dim, stride=2, kernel_size=3, padding=1)

        self.total_stride = self.conv1.stride[0] * self.conv2.stride[0]

        def create_layer(prefix: str) -> nn.Module:
            return WhisperEncoderLayer(
                vllm_config=vllm_config, prefix=f"{prefix}.layers"
            )

        if enable_pp:
            self.start_layer, self.end_layer, self.layers = make_layers(
                config.encoder_layers,
                create_layer,
                prefix=f"{prefix}.layers",
            )
        else:
            self.start_layer = 0
            self.end_layer = config.encoder_layers
            self.layers = nn.ModuleList(
                get_offloader().wrap_modules(
                    create_layer(prefix=f"{prefix}.layers.{idx}")
                    for idx in range(config.encoder_layers)
                )
            )
        self.layer_norm = nn.LayerNorm(config.d_model)

        if self.pos_embed_type not in (
            WhisperPosEmbedType.SINUSOIDAL,
            WhisperPosEmbedType.LEARNED,
        ):
            raise ValueError(
                "Only sinusoidal or learned position embeddings are supported "
                f"for non-causal models, but got {self.pos_embed_type}"
            )

        maybe_fp32_init_ctx = (
            set_default_torch_dtype(torch.float32) if init_in_fp32 else nullcontext()
        )

        with (
            torch.no_grad(),
            maybe_fp32_init_ctx,
        ):
            self.embed_positions = nn.Embedding(self.max_source_positions, embed_dim)
            self.embed_positions.weight.copy_(
                sinusoids(*self.embed_positions.weight.shape)
            )

    def forward(
        self, input_features: torch.Tensor | list[torch.Tensor]
    ) -> torch.Tensor:
        hidden_states = []
        input_is_batched = False
        for features in input_features:
            embeds = nn.functional.gelu(self.conv1(features))
            embeds = nn.functional.gelu(self.conv2(embeds))

            embeds = embeds.transpose(-1, -2)
            embeds = (embeds + self.embed_positions.weight[: embeds.size(-2), :]).to(
                embeds.dtype
            )

            hidden_states.append(embeds)
            input_is_batched = embeds.ndim > 2
        # Input to MHA must be B x T x D
        if input_is_batched:
            # Models using WhisperEncoder may handle batching internally.
            hidden_states = torch.cat(hidden_states)
        else:
            hidden_states = torch.stack(hidden_states, dim=0)

        for encoder_layer in self.layers:
            hidden_states = encoder_layer(hidden_states)

        hidden_states = self.layer_norm(hidden_states)
        return hidden_states


@support_torch_compile(dynamic_arg_dims={"input_ids": 0, "positions": -1})
class WhisperDecoder(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.layerdrop = config.decoder_layerdrop
        self.padding_idx = config.pad_token_id
        self.max_target_positions = config.max_target_positions
        self.max_source_positions = config.max_source_positions
        self.embed_scale = math.sqrt(config.d_model) if config.scale_embedding else 1.0

        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.d_model, self.padding_idx
        )
        self.embed_positions = WhisperPositionalEmbedding(
            self.max_target_positions, config.d_model
        )
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.decoder_layers,
            lambda prefix: WhisperDecoderLayer(
                vllm_config=vllm_config, prefix=f"{prefix}.layers"
            ),
            prefix=f"{prefix}.layers",
        )
        self.layer_norm = nn.LayerNorm(config.d_model)

    def forward(
        self,
        input_ids,
        positions: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None,
    ):
        inputs_embeds = self.embed_input_ids(input_ids)
        positions = self.embed_positions(positions)
        hidden_states = inputs_embeds + positions

        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                encoder_hidden_states=encoder_hidden_states,
            )

        hidden_states = self.layer_norm(hidden_states)
        return hidden_states

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)


class WhisperModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.encoder = WhisperEncoder(
            vllm_config=vllm_config, prefix=f"{prefix}.encoder"
        )
        self.decoder = WhisperDecoder(
            vllm_config=vllm_config, prefix=f"{prefix}.decoder"
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        encoder_outputs: list[torch.Tensor],
    ) -> torch.Tensor:
        enc_states = torch.cat(encoder_outputs, dim=0) if len(encoder_outputs) else None
        decoder_outputs = self.decoder(
            input_ids=input_ids,
            positions=positions,
            encoder_hidden_states=enc_states,
        )
        return decoder_outputs

    def get_encoder_outputs(
        self,
        input_features: torch.Tensor | list[torch.Tensor] | None,
    ) -> torch.Tensor | None:
        if input_features is None:
            return None
        return self.encoder(input_features)


class WhisperProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self) -> WhisperConfig:
        return self.ctx.get_hf_config(WhisperConfig)

    def get_default_tok_params(self) -> TokenizeParams:
        # Special tokens should be provided by the user based on the
        # task and language of their request. Also needed to avoid
        # appending an EOS token to the prompt which disrupts generation.
        return super().get_default_tok_params().with_kwargs(add_special_tokens=False)

    def get_data_parser(self):
        feature_extractor = self.get_feature_extractor()

        return MultiModalDataParser(
            target_sr=feature_extractor.sampling_rate,
            target_channels=self.get_target_channels(),
            expected_hidden_size=self._get_expected_hidden_size(),
        )

    @property
    def skip_prompt_length_check(self) -> bool:
        return True  # Because the encoder prompt is padded

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"audio": 1}

    def get_feature_extractor(self, **kwargs: object) -> WhisperFeatureExtractor:
        hf_processor = self.get_hf_processor(**kwargs)
        feature_extractor = hf_processor.feature_extractor  # type: ignore
        assert isinstance(feature_extractor, WhisperFeatureExtractor)
        return feature_extractor

    def get_target_channels(self) -> int:
        """Return target audio channels for Whisper models (mono)."""
        return 1

    def get_num_audio_tokens(self) -> int:
        return self.get_hf_config().max_source_positions


class WhisperDummyInputsBuilder(BaseDummyInputsBuilder[WhisperProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        num_audios = mm_counts.get("audio", 0)

        return "<|startoftranscript|>" * num_audios

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> MultiModalDataDict:
        feature_extractor = self.info.get_feature_extractor()

        sampling_rate = feature_extractor.sampling_rate
        audio_len = feature_extractor.chunk_length * sampling_rate

        return {
            "audio": self._get_dummy_audios(
                length=audio_len,
                num_audios=mm_counts.get("audio", 0),
                overrides=mm_options.get("audio"),
            )
        }


class WhisperMultiModalProcessor(EncDecMultiModalProcessor[WhisperProcessingInfo]):
    def should_skip_decoder_start_token(
        self,
        decoder_prompt_token_ids: list[int],
    ) -> bool:
        # A prompted decoder input opens with `<|startofprev|>`, ahead of the
        # SOT sequence (reference layout), so nothing may be prepended to it.
        tokenizer = self.info.ctx.tokenizer
        if tokenizer is None or not decoder_prompt_token_ids:
            return False

        startofprev_id = tokenizer.convert_tokens_to_ids("<|startofprev|>")
        return decoder_prompt_token_ids[0] == startofprev_id

    def _get_hf_mm_text(self, mm_counts: Mapping[str, int]) -> str:
        return self.dummy_inputs.get_dummy_text(mm_counts)

    def create_encoder_prompt(
        self,
        prompt: list[int],
        mm_items: MultiModalDataItems,
    ) -> list[int]:
        # Strictly speaking, whisper encoder only accept audio features.
        # We create a dummy encoder prompt here which will be padded to
        # num_audio_tokens. So that we can create dummy data from this
        # for encoder profiling.
        return [0]

    def _get_hf_mm_inputs(
        self,
        mm_items: MultiModalDataItems,
        hf_kwargs: Mapping[str, object],
    ) -> HFMultiModalInputs:
        hf_inputs = super()._get_hf_mm_inputs(mm_items, hf_kwargs)

        feature_extractor = self.info.get_feature_extractor(**hf_kwargs)
        return hf_inputs._replace(
            hf_kwargs=dict(
                hf_inputs.hf_kwargs,
                sampling_rate=feature_extractor.sampling_rate,
                truncation=True,
            )
        )

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        return dict(input_features=MultiModalFieldConfig.batched("audio"))

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        num_tokens = self.info.get_num_audio_tokens()
        return [
            PromptReplacement(
                modality="audio",
                target=[0],
                replacement=[0] * num_tokens,
            )
        ]


@MULTIMODAL_REGISTRY.register_processor(
    WhisperMultiModalProcessor,
    info=WhisperProcessingInfo,
    dummy_inputs=WhisperDummyInputsBuilder,
)
class WhisperForConditionalGeneration(
    nn.Module,
    SupportsTranscription,
    SupportsMultiModal,
    SupportsLoRA,
):
    # LoRA-specific attributes
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "kv_proj": ["k_proj", "v_proj"],
    }

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_substr={".fc1.": ".mlp.fc1.", ".fc2.": ".mlp.fc2."},
        orig_to_new_stacked={
            # weight_name: (param_name, shard_id)
            ".self_attn.q_proj": (".self_attn.qkv_proj", "q"),
            ".self_attn.k_proj": (".self_attn.qkv_proj", "k"),
            ".self_attn.v_proj": (".self_attn.qkv_proj", "v"),
            ".encoder_attn.k_proj": (".encoder_attn.kv_proj", 0),
            ".encoder_attn.v_proj": (".encoder_attn.kv_proj", 1),
        },
        orig_to_new_prefix={"proj_out.": None},
        # Add fake zeros bias to k_proj for qkv packed
        weights_transforms=[
            lambda weights: _create_fake_bias_for_k_proj(weights, ".k_proj.weight"),
            lambda weights: _create_fake_bias_for_k_proj(
                weights, ".k_proj.weight_packed"
            ),
        ],
    )

    # Whisper only supports audio-conditioned generation.
    supports_transcription_only = True
    supports_segment_timestamp = True
    supports_word_timestamp = True
    supports_explicit_language_detection = True
    supported_languages = ISO639_1_SUPPORTED_LANGS

    def enable_word_align(
        self,
        alignment_heads: list[list[int]],
        eos_token_id: int,
        median_filter_width: int,
        device: torch.device,
        dtype: torch.dtype,
        max_slots: int,
        positions: torch.Tensor,
        max_k_frames: int,
    ) -> None:
        """Allocate per-slot capture buffers and turn on cross-attention capture.

        Called once by the model runner (before compilation) when word
        timestamps are enabled. ``max_slots`` bounds the number of concurrent
        word-timestamp requests; ``max_k_frames`` bounds the per-forward
        encoder-frame count. ``positions`` is the runner's own per-token
        position buffer, which sizes the row-index buffer the runner fills.
        """
        global _WORD_ALIGN_ENABLED, _WORD_ALIGN_QBUF, _WORD_ALIGN_KBUF
        global _WORD_ALIGN_QIDX, _WORD_ALIGN_KIDX
        global _WORD_ALIGN_NFRAMES, _WORD_ALIGN_POOL
        cfg = self.config
        n_heads = cfg.decoder_attention_heads
        self._word_align_heads = [(layer, head) for layer, head in alignment_heads]
        # Only the decoder layers that carry alignment heads need capturing;
        # disable the rest so their capture op compiles out, and index the
        # buffers by alignment-layer rank rather than by decoder layer so no
        # memory is reserved for layers that never write (turbo: 2 of 32).
        align_layers = sorted({h[0] for h in self._word_align_heads})
        layer_slot = {layer: i for i, layer in enumerate(align_layers)}
        for m in self.modules():
            if isinstance(m, WhisperCrossAttention):
                m._align_layer = layer_slot.get(getattr(m, "_align_layer", -1), -1)
        self._word_align_heads = [
            (layer_slot[layer], head) for layer, head in self._word_align_heads
        ]
        n_layers = len(align_layers)
        _WORD_ALIGN_QBUF = torch.zeros(
            n_layers,
            max_slots,
            cfg.max_target_positions,
            cfg.d_model,
            device=device,
            dtype=dtype,
        )
        _WORD_ALIGN_KBUF = torch.zeros(
            n_layers,
            max_slots,
            cfg.max_source_positions,
            cfg.d_model,
            device=device,
            dtype=dtype,
        )
        z = lambda n: torch.zeros(n, device=device, dtype=torch.long)  # noqa: E731
        _WORD_ALIGN_QIDX = z(positions.shape[0])
        _WORD_ALIGN_KIDX = z(max_k_frames)
        _WORD_ALIGN_NFRAMES = torch.full(
            (max_slots,), cfg.max_source_positions, device=device, dtype=torch.long
        )
        _WORD_ALIGN_POOL = ThreadPoolExecutor(max_workers=min(8, (os.cpu_count() or 4)))
        # Compile the DTW now (~0.9s cold, ~0.2s from the numba cache) so the
        # first finishing request does not pay it on the engine's critical path.
        _word_align_dtw(np.zeros((2, 2), dtype=np.float32))
        self._word_align_eos = eos_token_id
        self._word_align_mfw = median_filter_width
        self._word_align_nheads = n_heads
        self._word_align_hdim = cfg.d_model // n_heads
        _WORD_ALIGN_ENABLED = True

    @staticmethod
    def word_align_index_tensors() -> tuple[torch.Tensor, ...]:
        """Return the (qidx, kidx) device buffers the runner fills each step to
        route capture rows to per-request slots."""
        return (_WORD_ALIGN_QIDX, _WORD_ALIGN_KIDX)

    def compute_word_align(
        self,
        req_ids: list[str],
        sampled_token_ids: list[list[int]],
        req_slots: dict[str, int],
        req_npos: dict[str, int],
        req_final_npos: dict[str, int] | None = None,
    ) -> dict[str, list[float]] | None:
        """DTW-align each request that finishes this step; return per-token times.

        Reads each finishing request's own capture slot (``req_slots``) over its
        ``req_npos`` decoder positions, so concurrent requests don't collide.
        ``req_final_npos`` gives the last position a request's token budget
        allows, so one stopping there rather than on eos is still read out.
        """
        finishing = _word_align_finishing(
            req_ids,
            sampled_token_ids,
            req_slots,
            req_npos,
            req_final_npos or {},
            self._word_align_eos,
        )
        if not finishing:
            return None
        assert _WORD_ALIGN_NFRAMES is not None
        assert _WORD_ALIGN_QBUF is not None and _WORD_ALIGN_KBUF is not None
        # Crop each DTW to the request's real audio length (not the 30s pad).
        # Read in one batched copy: indexing per request costs a host sync each,
        # on the engine's critical path.
        slots_t = torch.tensor(
            [s for _, s, _ in finishing],
            device=_WORD_ALIGN_NFRAMES.device,
            dtype=torch.long,
        )
        nframes_np = _WORD_ALIGN_NFRAMES[slots_t].cpu().numpy()
        # Phase 1 (GPU): queue every finishing request's recompute, then fetch
        # them in one transfer. Fetching inside the loop would make each
        # request's kernel chain a separate blocking wait.
        weights = [
            _word_align_neg_weights(
                _WORD_ALIGN_QBUF[:, slot],
                _WORD_ALIGN_KBUF[:, slot],
                n,
                self._word_align_heads,
                self._word_align_nheads,
                self._word_align_hdim,
                int(nframes) * 2,
                self._word_align_mfw,
            )
            for (_, slot, n), nframes in zip(finishing, nframes_np)
        ]
        jobs: list[tuple[str, np.ndarray]] = list(
            zip((r for r, _, _ in finishing), _word_align_fetch(weights))
        )
        # Phase 2 (CPU): the compiled DTW holds no GIL, so a batch of finishing
        # requests runs in parallel across the pool.
        if len(jobs) == 1 or _WORD_ALIGN_POOL is None:
            return {r: _word_align_dtw(w) for r, w in jobs}
        times = _WORD_ALIGN_POOL.map(_word_align_dtw, [w for _, w in jobs])
        return {r: t for (r, _), t in zip(jobs, times)}

    @classmethod
    def validate_language(cls, language: str | None) -> str | None:
        if language is None:
            logger.debug(
                "No language specified. Language will be auto-detected "
                "from audio. To skip detection, pass the `language` field "
                "in the TranscriptionRequest."
            )
            return None
        return super().validate_language(language)

    @classmethod
    def get_generation_prompt(
        cls,
        stt_params: SpeechToTextParams,
    ) -> PromptType:
        audio = stt_params.audio
        stt_config = stt_params.stt_config
        language = stt_params.language
        task_type = stt_params.task_type
        request_prompt = stt_params.request_prompt.strip()

        if language is None:
            raise ValueError(
                "Language must be specified when creating the Whisper prompt"
            )

        decoder_text = (
            f"<|startofprev|> {request_prompt}" if request_prompt else ""
        ) + f"<|startoftranscript|><|{language}|><|{task_type}|><|notimestamps|>"

        return ExplicitEncoderDecoderPrompt(
            encoder_prompt=TextPrompt(
                prompt="",  # Whisper does not support encoder prompt.
                multi_modal_data={"audio": (audio, stt_config.sample_rate)},
            ),
            decoder_prompt=TextPrompt(prompt=decoder_text),
        )

    @classmethod
    def get_language_token_ids(
        cls,
        tokenizer: TokenizerLike,
    ) -> list[int]:
        """Return token IDs for all supported language tokens.

        Used with `SamplingParams.allowed_token_ids` to constrain
        language detection to only produce valid language tokens.
        """
        token_ids = [
            tokenizer.convert_tokens_to_ids(f"<|{lang_code}|>")
            for lang_code in cls.supported_languages
        ]
        return token_ids

    @classmethod
    def get_language_detection_prompt(
        cls,
        audio: np.ndarray,
        stt_config: SpeechToTextConfig,
    ) -> PromptType:
        """Return a prompt that elicits a single language token from Whisper.

        Feed only `<|startoftranscript|>` as the decoder input so the model
        predicts the most likely language token (e.g. `<|de|>`).
        """
        return ExplicitEncoderDecoderPrompt(
            encoder_prompt=TextPrompt(
                prompt="",
                multi_modal_data={"audio": (audio, stt_config.sample_rate)},
            ),
            decoder_prompt=TextPrompt(prompt="<|startoftranscript|>"),
        )

    @classmethod
    def parse_language_detection_output(
        cls,
        token_ids: list[int],
        tokenizer: TokenizerLike,
    ) -> str:
        """Parse the language token predicted by Whisper.

        Decodes the first token ID and extracts the language code from the
        `<|xx|>` format. Expects a valid language token from constrained generation.
        """
        decoded = tokenizer.decode(
            [token_ids[0]],
            skip_special_tokens=False,
        )
        # Whisper language tokens have the form <|xx|>
        assert decoded.startswith("<|") and decoded.endswith("|>")
        lang_code = decoded[2:-2]
        assert lang_code in cls.supported_languages
        return lang_code

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("audio"):
            return None

        raise ValueError("Only audio modality is supported")

    @classmethod
    def get_speech_to_text_config(
        cls, model_config: ModelConfig, task_type: str
    ) -> SpeechToTextConfig:
        processor = cached_processor_from_config(model_config)

        return SpeechToTextConfig(
            max_audio_clip_s=processor.feature_extractor.chunk_length,
            sample_rate=processor.feature_extractor.sampling_rate,
        )

    @classmethod
    def get_num_audio_tokens(
        cls,
        audio_duration_s: float,
        stt_config: SpeechToTextConfig,
        model_config: ModelConfig,
    ) -> int | None:
        processor = cached_processor_from_config(model_config)
        hop_length = processor.feature_extractor.hop_length
        assert hop_length is not None
        # NOTE(NickLucche) user can't pass encoder
        # prompts directly at least not to Whisper.
        # One indicator of the encoder amount of processing
        # is the log-mel spectogram length.
        return math.ceil(audio_duration_s * stt_config.sample_rate / hop_length)

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.dtype = vllm_config.model_config.dtype

        with self._mark_composite_model(
            vllm_config,
            language_targets=WhisperDecoder,
            tower_targets={"audio": WhisperEncoder},
        ):
            self.model = WhisperModel(vllm_config=vllm_config, prefix=prefix)

        self.proj_out = ParallelLMHead(
            config.vocab_size,
            config.d_model,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "proj_out"),
        )
        self.proj_out = self.proj_out.tie_weights(self.model.decoder.embed_tokens)
        logit_scale = getattr(config, "logit_scale", 1.0)
        self.logits_processor = LogitsProcessor(config.vocab_size, scale=logit_scale)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        encoder_outputs: list[torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if encoder_outputs is None:
            encoder_outputs = []
        decoder_outputs = self.model(
            input_ids=input_ids,
            positions=positions,
            encoder_outputs=encoder_outputs,
        )
        return decoder_outputs

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        # Required as part of SupportsMultiModal interface.
        audio_input = self._parse_and_validate_audio_input(**kwargs)
        feats = audio_input["input_features"]
        # Split concatenated encoder outputs into one tensor per audio input
        enc_output = self.model.get_encoder_outputs(feats)
        assert enc_output is not None
        if _WORD_ALIGN_ENABLED and _WORD_ALIGN_NFRAMES is not None:
            self._word_align_record_nframes(feats)
        # The assumption is we can only process whole mm items (audios)
        return enc_output.unbind(dim=0)

    def _word_align_record_nframes(self, feats) -> None:
        """Record each audio's real (pre-padding) encoder-frame count per slot,
        so ``compute_word_align`` can crop the DTW to actual content. Whisper
        pads audio to 30s with zeros, so the trailing mel columns are a constant
        floor; the last column that differs from it marks the content boundary.
        Runs at prefill (eager), matching the encoder-K slot order in KIDX."""
        assert _WORD_ALIGN_KIDX is not None and _WORD_ALIGN_NFRAMES is not None
        src = int(self.config.max_source_positions)
        fs = feats if isinstance(feats, torch.Tensor) else torch.stack(list(feats))
        # fs: [N, n_mel, n_frames]; trailing zero-pad columns equal the last one.
        differs = (fs != fs[:, :, -1:]).any(dim=1)  # [N, n_frames]
        ar = torch.arange(differs.shape[1], device=fs.device)
        n_mel = torch.where(differs, ar, ar.new_zeros(())).amax(dim=1) + 1  # [N]
        nframes = (n_mel // 2).clamp_(1, src)
        n = fs.shape[0]
        # More audio items than the slot buffer holds: the runner skipped the
        # slot routing for this batch, so KIDX holds nothing to read here.
        if n * src > _WORD_ALIGN_KIDX.shape[0]:
            return
        # Each audio's first frame sits at row slot * src, so dividing recovers it.
        slots = _WORD_ALIGN_KIDX[torch.arange(n, device=fs.device) * src] // src
        _WORD_ALIGN_NFRAMES[slots] = nframes  # GPU scatter — no host sync

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # This method just returns the decoder sequence embeddings since
        # Whisper does not have encoder text tokens.
        return self.model.decoder.embed_input_ids(input_ids)

    def _parse_and_validate_audio_input(self, **kwargs: object) -> WhisperAudioInputs:
        input_features = kwargs.pop("input_features", None)

        def to_dtype(value: object) -> torch.Tensor:
            assert isinstance(value, torch.Tensor)
            return value.to(self.dtype)

        if input_features is not None:
            input_features = json_map_leaves(to_dtype, input_features)

        return WhisperAudioInputs(input_features=input_features)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.logits_processor(self.proj_out, hidden_states)
        return logits

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


def _create_fake_bias_for_k_proj(
    weights: Iterable[tuple[str, torch.Tensor]],
    fake_bias_key_name: str,
    out_features: int | None = None,
) -> Iterable[tuple[str, torch.Tensor]]:
    """Create full zeros bias for k_proj weight in self-attn and x-attn layers.
    So that the bias for k_proj in qkv_proj or kv_proj can be initialized with
    zeros.

    If the checkpoint already provides a real `.bias` entry for the given
    weight, it is forwarded as-is and no fake bias is injected for that layer.
    """
    # Map the weight-name suffix to the corresponding bias-name suffix, e.g.
    # ".k_proj.weight_packed" / ".k_proj.weight" -> ".k_proj.bias",
    # ".wk.weight" -> ".wk.bias". ``.weight_packed`` is stripped first so the
    # longer suffix wins.
    bias_key_name = (
        fake_bias_key_name.removesuffix(".weight_packed").removesuffix(".weight")
        + ".bias"
    )

    real_bias_names: set[str] = set()
    pending: dict[str, torch.Tensor] = {}
    for name, weight in weights:
        yield name, weight

        if name.endswith(bias_key_name):
            real_bias_names.add(name)
            pending.pop(name, None)
            continue

        if name.endswith(fake_bias_key_name):
            bias_name = name[: -len(fake_bias_key_name)] + bias_key_name
            if bias_name not in real_bias_names:
                pending[bias_name] = torch.zeros(
                    out_features if out_features is not None else weight.size(0)
                )

    for bias_name, bias in pending.items():
        yield bias_name, bias
