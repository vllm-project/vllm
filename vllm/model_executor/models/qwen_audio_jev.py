# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from Qwen-Audio-Jev (https://github.com/QwenAudio/Qwen-Audio-Jev, MIT),
# whose audio encoder and adaptor are adapted from Megatron-LM
# (Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.)
"""Qwen-Audio-Jev: audio decisions read by heads at a `<decide>` token.

A Qwen3.5 backbone (MoE for the base variant, dense for tiny) reads the
request, then the audio's embeddings, then `<decide>`. Three linear heads score
the final hidden state of `<decide>`: `choice` (up to 64 options), `noul` (one
logit) and `score` (up to 10 levels). They are stacked into one `score`
classifier of 75 rows, read with the `classify` task at the last token; the
structured decisions endpoint slices out a question's rows. Only whole audios
are read; the reference's streaming decisions are not supported.
"""

from collections.abc import Iterable, Mapping, Sequence
from functools import cached_property
from io import BytesIO
from typing import Annotated, Any, Literal, cast

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import BatchFeature

from vllm.config import VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.inputs import MultiModalDataDict
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention.mm_encoder_attention import (
    MMEncoderAttention,
)
from vllm.model_executor.layers.layernorm import LayerNorm, RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.layers.pooler import DispatchPooler
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.offloader import get_offloader
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    MultiModalFieldConfig,
    MultiModalKwargsItems,
)
from vllm.multimodal.parse import (
    AudioProcessorItems,
    MultiModalDataItems,
    MultiModalDataParser,
)
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs.qwen_audio_jev import QwenAudioJevConfig
from vllm.transformers_utils.repo_utils import get_hf_file_bytes
from vllm.utils.tensor_schema import TensorSchema, TensorShape
from vllm.utils.torch_utils import async_tensor_h2d

from .funasr import Transformer as FunASRAdaptor
from .interfaces import (
    HasInnerState,
    IsHybrid,
    MultiModalEmbeddings,
    SupportsMultiModal,
    _require_is_multimodal,
)
from .interfaces_base import VllmModelForPooling, default_pooling_type
from .qwen3_5 import Qwen3_5ForCausalLMBase, Qwen3_5Model
from .utils import (
    AutoWeightsLoader,
    WeightsMapper,
    _merge_multimodal_embeddings,
    maybe_prefix,
)

SAMPLING_RATE = 16_000
N_FFT = 400
HOP_LENGTH = 160
N_MELS = 128
AUDIO_START = "<|audio_start|>"
AUDIO_PAD = "<|audio_pad|>"
AUDIO_END = "<|audio_end|>"
#: The longest audio one request may attach, in seconds.
MAX_AUDIO_SECONDS = 600
#: The reference SDK attaches one or two audios to a question.
MAX_AUDIOS = 2


def jev_audio_token_count(frames: int, downsample: int, window_size: int) -> int:
    """The embeddings the encoder and adaptor make of `frames` mel frames. The
    audio is encoded in windows of `window_size` frames."""
    windows, tail = divmod(frames, window_size)
    per_window = (window_size + downsample - 1) // downsample
    return windows * per_window + (tail + downsample - 1) // downsample


def jev_log_mel(waveform: torch.Tensor, filters: torch.Tensor) -> torch.Tensor:
    """Whisper log-mel features `[frames, 128]` of a 16 kHz mono waveform, with
    the dynamic-range floor taken over the whole clip."""
    window = torch.hann_window(N_FFT)
    stft = torch.stft(
        waveform.float(), N_FFT, HOP_LENGTH, window=window, return_complex=True
    )
    # Whisper drops the last frame.
    magnitudes = stft[..., :-1].abs() ** 2
    log_spec = torch.clamp(filters @ magnitudes, min=1e-10).log10()
    log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0).transpose(0, 1).contiguous()


class JevAudioInputs(TensorSchema):
    """Dimensions:
    - b: Number of audio clips
    - t: Number of mel frames
    """

    type: Literal["audio_features"] = "audio_features"
    input_features: Annotated[
        torch.Tensor | list[torch.Tensor],
        TensorShape("b", "t", N_MELS, dynamic_dims={"t"}),
    ]


# ---------------------------------------------------------------- processing


class JevProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self) -> QwenAudioJevConfig:
        return self.ctx.get_hf_config(QwenAudioJevConfig)

    def get_data_parser(self) -> MultiModalDataParser:
        return MultiModalDataParser(
            target_sr=SAMPLING_RATE,
            target_channels=1,
            # The reference decodes with FFmpeg, whose resampler PyAV wraps.
            audio_resample_method="pyav",
            expected_hidden_size=self._get_expected_hidden_size(),
        )

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"audio": MAX_AUDIOS}

    @cached_property
    def mel_filters(self) -> torch.Tensor:
        model_config = self.ctx.model_config
        data = get_hf_file_bytes(
            "mel_filters.npz", model_config.model, model_config.revision
        )
        if data is None:
            raise ValueError("Qwen-Audio-Jev checkpoints need mel_filters.npz")
        with np.load(BytesIO(data), allow_pickle=False) as f:
            return torch.from_numpy(f[f"mel_{N_MELS}"]).float()

    @property
    def downsample(self) -> int:
        # Two stride-2 convolutions, then the adaptor's frame stacking.
        return 4 * self.get_hf_config().audio_config["adaptor_downsample_rate"]

    def num_audio_tokens(self, frames: int) -> int:
        window = self.get_hf_config().audio_config["window_size"]
        return jev_audio_token_count(frames, self.downsample, window)

    def get_mm_max_tokens_per_item(
        self, seq_len: int, mm_counts: Mapping[str, int]
    ) -> Mapping[str, int]:
        frames = MAX_AUDIO_SECONDS * SAMPLING_RATE // HOP_LENGTH
        return {"audio": self.num_audio_tokens(frames)}


class JevDummyInputsBuilder(BaseDummyInputsBuilder[JevProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return (AUDIO_START + AUDIO_PAD + AUDIO_END) * mm_counts.get("audio", 0)

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> MultiModalDataDict:
        return {
            "audio": self._get_dummy_audios(
                length=MAX_AUDIO_SECONDS * SAMPLING_RATE,
                num_audios=mm_counts.get("audio", 0),
                overrides=mm_options.get("audio"),
            )
        }


class JevMultiModalProcessor(BaseMultiModalProcessor[JevProcessingInfo]):
    def _call_hf_processor(
        self,
        hf_data: Mapping[str, object],
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        audios = cast(Sequence[Any], hf_data.get("audio") or [])
        filters = self.info.mel_filters
        features = []
        for audio in audios:
            waveform = torch.as_tensor(np.asarray(audio, dtype=np.float32))
            if waveform.ndim != 1 or waveform.numel() < N_FFT:
                raise ValueError(
                    f"an audio must be mono and at least {N_FFT} samples long"
                )
            if waveform.numel() > MAX_AUDIO_SECONDS * SAMPLING_RATE:
                raise ValueError(f"an audio is longer than {MAX_AUDIO_SECONDS} seconds")
            mel = jev_log_mel(waveform, filters)
            if not torch.isfinite(mel).all():
                raise ValueError("an audio has non-finite features")
            features.append(mel)
        return BatchFeature({"input_features": features}, tensor_type=None)

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        return {"input_features": MultiModalFieldConfig.batched("audio")}

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        pad_id = self.info.get_tokenizer().get_vocab()[AUDIO_PAD]
        features = out_mm_kwargs.get_data().get("input_features")

        def replacement(item_idx: int):
            value = features[item_idx] if features is not None else None
            if isinstance(value, torch.Tensor):
                frames = value.shape[0]
            else:
                audios = mm_items.get_items("audio", AudioProcessorItems)
                frames = audios.get_audio_length(item_idx) // HOP_LENGTH
            tokens = [pad_id] * self.info.num_audio_tokens(frames)
            return PromptUpdateDetails.select_token_id(tokens, embed_token_id=pad_id)

        return [
            PromptReplacement(
                modality="audio", target=[pad_id], replacement=replacement
            )
        ]


# ------------------------------------------------------------ audio encoders


def _add_zero_key_bias(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterable[tuple[str, torch.Tensor]]:
    """Provide a zero K bias for `.attn.key.weight` when packing into QKV."""
    for name, weight in weights:
        yield name, weight
        if name.endswith(".attn.key.weight"):
            yield (
                name.removesuffix(".weight") + ".bias",
                weight.new_zeros(weight.size(0)),
            )


def _packed_positions(lengths: Sequence[int], device: torch.device) -> torch.Tensor:
    pos_np = np.concatenate([np.arange(n, dtype=np.int64) for n in lengths])
    return async_tensor_h2d(torch.from_numpy(pos_np), device=device)


def _build_fsmn_separator(
    lengths: Sequence[int], pad: int, device: torch.device
) -> tuple[int, torch.Tensor] | None:
    """For variable-length batches, separate clips by `pad` zero-frames in 1D so
    one Conv1d matches independent per-clip convs without batch padding."""
    if pad <= 0 or len(lengths) <= 1 or all(n == lengths[0] for n in lengths):
        return None
    offsets: list[np.ndarray] = []
    cursor = 0
    for n in lengths:
        offsets.append(np.arange(cursor, cursor + n, dtype=np.int64))
        cursor += n + pad
    index = async_tensor_h2d(torch.from_numpy(np.concatenate(offsets)), device=device)
    return cursor - pad, index


class JevConv1d(nn.Module):
    def __init__(self, input_size: int, output_size: int):
        super().__init__()
        self.conv = nn.Conv1d(input_size, output_size, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


def _subsample(
    conv1: JevConv1d, conv2: JevConv1d, chunks: Sequence[torch.Tensor]
) -> tuple[torch.Tensor, list[int]]:
    """Subsample unpadded `[frames_i, mels]` chunks 4x into packed `[n_valid, D]`."""
    lengths = [((c.shape[0] + 1) // 2 + 1) // 2 for c in chunks]
    if len(chunks) == 1 or all(c.shape[0] == chunks[0].shape[0] for c in chunks):
        x = torch.stack(list(chunks)).transpose(1, 2)
        x = F.gelu(conv2(F.gelu(conv1(x)))).transpose(1, 2)
        return x.reshape(-1, x.shape[-1]).contiguous(), lengths
    parts = [
        F.gelu(conv2(F.gelu(conv1(c.transpose(0, 1).unsqueeze(0)))))[0].transpose(0, 1)
        for c in chunks
    ]
    return torch.cat(parts, dim=0).contiguous(), lengths


class JevFsmnAttention(nn.Module):
    """Self-attention with rotary positions plus an FSMN memory of the values."""

    def __init__(
        self,
        size: int,
        heads: int,
        kernel_size: int,
        rope_theta: float,
        max_position: int,
        prefix: str = "",
    ):
        super().__init__()
        self.size = size
        self.heads = heads
        self.head_dim = size // heads
        self.qkv = QKVParallelLinear(
            hidden_size=size,
            head_size=self.head_dim,
            total_num_heads=heads,
            total_num_kv_heads=heads,
            bias=True,
            return_bias=False,
            disable_tp=True,
            prefix=maybe_prefix(prefix, "qkv"),
        )
        self.out = nn.Linear(size, size)
        self.fsmn_block = nn.Conv1d(
            size,
            size,
            kernel_size,
            padding=(kernel_size - 1) // 2,
            groups=size,
            bias=False,
        )
        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            max_position=max_position,
            is_neox_style=True,
            rope_parameters={"rope_theta": rope_theta},
        )
        self.attn = MMEncoderAttention(
            num_heads=heads,
            head_size=self.head_dim,
            scale=self.head_dim**-0.5,
            prefix=maybe_prefix(prefix, "attn"),
        )

    def _forward_fsmn(
        self,
        v: torch.Tensor,
        lengths: Sequence[int],
        fsmn_sep: tuple[int, torch.Tensor] | None,
    ) -> torch.Tensor:
        if fsmn_sep is not None:
            total_len, index = fsmn_sep
            buf = v.new_zeros(total_len, self.size)
            buf.index_copy_(0, index, v)
            conv_out = self.fsmn_block(buf.transpose(0, 1).unsqueeze(0))[0].transpose(
                0, 1
            )
            return conv_out.index_select(0, index) + v
        if self.fsmn_block.padding == (0,):
            memory = self.fsmn_block(v.transpose(0, 1).unsqueeze(0))[0].transpose(0, 1)
            return memory + v
        v_3d = v.view(len(lengths), lengths[0], self.size)
        memory = self.fsmn_block(v_3d.transpose(1, 2)).transpose(1, 2)
        return memory.reshape(v.shape) + v

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        lengths: Sequence[int],
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
        sequence_lengths: torch.Tensor | None,
        fsmn_sep: tuple[int, torch.Tensor] | None,
    ) -> torch.Tensor:
        n_valid = x.shape[0]
        qkv = self.qkv(x)
        q, k, v = qkv.split([self.size, self.size, self.size], dim=-1)
        memory = self._forward_fsmn(v, lengths, fsmn_sep)

        q, k = self.rotary_emb(positions, q, k)
        result = self.attn(
            query=q.view(1, n_valid, self.heads, self.head_dim),
            key=k.view(1, n_valid, self.heads, self.head_dim),
            value=v.view(1, n_valid, self.heads, self.head_dim),
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )
        return self.out(result.reshape(n_valid, self.size)) + memory


class JevFsmnEncoderLayer(nn.Module):
    def __init__(self, config: Mapping[str, Any], prefix: str = ""):
        super().__init__()
        size = config["encoder_dim"]
        max_position = ((config.get("window_size", 6000) + 1) // 2 + 1) // 2
        self.attn = JevFsmnAttention(
            size,
            config["attention_heads"],
            config["kernel_size"],
            config["rope_theta"],
            max_position,
            prefix=maybe_prefix(prefix, "attn"),
        )
        self.attn_ln = LayerNorm(size, enforce_enable=True)
        self.mlp = nn.Sequential(
            nn.Linear(size, size * 4), nn.GELU(), nn.Linear(size * 4, size)
        )
        self.mlp_ln = LayerNorm(size, enforce_enable=True)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        lengths: Sequence[int],
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
        sequence_lengths: torch.Tensor | None,
        fsmn_sep: tuple[int, torch.Tensor] | None,
        residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = x
            x = self.attn_ln(x)
        else:
            x, residual = self.attn_ln(x, residual=residual)
        x = self.attn(
            x, positions, lengths, cu_seqlens, max_seqlen, sequence_lengths, fsmn_sep
        )
        x, residual = self.mlp_ln(x, residual=residual)
        x = self.mlp(x)
        return x, residual


class JevAudioEncoder(nn.Module):
    """The base variant's encoder: bidirectional FSMN-attention blocks."""

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            ".attn.query.": (".attn.qkv.", "q"),
            ".attn.key.": (".attn.qkv.", "k"),
            ".attn.value.": (".attn.qkv.", "v"),
        },
        weights_transforms=[_add_zero_key_bias],
    )

    def __init__(self, config: Mapping[str, Any], prefix: str = ""):
        super().__init__()
        self.size = config["encoder_dim"]
        self.head_dim = self.size // config["attention_heads"]
        self.fsmn_pad = (config["kernel_size"] - 1) // 2
        self.conv1 = JevConv1d(config["input_size"], self.size)
        self.conv2 = JevConv1d(self.size, self.size)
        self.blocks = nn.ModuleList(
            [
                JevFsmnEncoderLayer(config, prefix=maybe_prefix(prefix, f"blocks.{i}"))
                for i in range(config["num_blocks"])
            ]
        )
        self.ln_post = LayerNorm(self.size, enforce_enable=True)

    def forward(
        self,
        chunks: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, list[int]]:
        hidden, lengths = _subsample(self.conv1, self.conv2, chunks)
        positions = _packed_positions(lengths, hidden.device)
        attn_backend = self.blocks[0].attn.attn.attn_backend
        cu_seqlens_np = np.cumsum([0, *lengths], dtype=np.int32)
        sequence_lengths = MMEncoderAttention.maybe_compute_seq_lens(
            attn_backend, cu_seqlens_np, hidden.device
        )
        max_seqlen = torch.tensor(
            MMEncoderAttention.compute_max_seqlen(attn_backend, cu_seqlens_np),
            dtype=torch.int32,
        )
        cu_seqlens = MMEncoderAttention.maybe_recompute_cu_seqlens(
            attn_backend, cu_seqlens_np, self.size, 1, hidden.device
        )
        fsmn_sep = _build_fsmn_separator(lengths, self.fsmn_pad, hidden.device)
        residual: torch.Tensor | None = None
        for block in self.blocks:
            hidden, residual = block(
                hidden,
                positions,
                lengths,
                cu_seqlens,
                max_seqlen,
                sequence_lengths,
                fsmn_sep,
                residual,
            )
        assert residual is not None
        hidden, _ = self.ln_post(hidden, residual=residual)
        return hidden, lengths

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


class JevQwen3Attention(nn.Module):
    def __init__(self, config: Mapping[str, Any], prefix: str = ""):
        super().__init__()
        size, self.head_dim = config["encoder_dim"], config["head_dim"]
        self.heads, self.kv_heads = config["attention_heads"], config["kv_heads"]
        self.q_size = self.heads * self.head_dim
        self.kv_size = self.kv_heads * self.head_dim
        eps = config["rms_norm_eps"]
        max_position = ((config.get("window_size", 6000) + 1) // 2 + 1) // 2
        self.qkv_proj = QKVParallelLinear(
            hidden_size=size,
            head_size=self.head_dim,
            total_num_heads=self.heads,
            total_num_kv_heads=self.kv_heads,
            bias=False,
            return_bias=False,
            disable_tp=True,
            prefix=maybe_prefix(prefix, "qkv_proj"),
        )
        self.o_proj = nn.Linear(self.q_size, size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=eps, enforce_enable=True)
        self.k_norm = RMSNorm(self.head_dim, eps=eps, enforce_enable=True)
        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            max_position=max_position,
            is_neox_style=True,
            rope_parameters={"rope_theta": config["rope_theta"]},
        )

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        lengths: Sequence[int],
        mask: torch.Tensor,
    ) -> torch.Tensor:
        n_valid = x.shape[0]
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = self.q_norm(q.view(n_valid, self.heads, self.head_dim)).view(
            n_valid, self.q_size
        )
        k = self.k_norm(k.view(n_valid, self.kv_heads, self.head_dim)).view(
            n_valid, self.kv_size
        )
        q, k = self.rotary_emb(positions, q, k)
        q = q.view(n_valid, self.heads, self.head_dim)
        k = k.view(n_valid, self.kv_heads, self.head_dim)
        v = v.view(n_valid, self.kv_heads, self.head_dim)
        enable_gqa = self.heads != self.kv_heads
        if len(lengths) == 1 or all(n == lengths[0] for n in lengths):
            t = lengths[0]
            out = F.scaled_dot_product_attention(
                q.view(len(lengths), t, self.heads, self.head_dim).transpose(1, 2),
                k.view(len(lengths), t, self.kv_heads, self.head_dim).transpose(1, 2),
                v.view(len(lengths), t, self.kv_heads, self.head_dim).transpose(1, 2),
                attn_mask=mask,
                enable_gqa=enable_gqa,
            ).transpose(1, 2)
            return self.o_proj(out.reshape(n_valid, self.q_size))
        parts = [
            F.scaled_dot_product_attention(
                qi.transpose(0, 1).unsqueeze(0),
                ki.transpose(0, 1).unsqueeze(0),
                vi.transpose(0, 1).unsqueeze(0),
                attn_mask=mask[:n, :n],
                enable_gqa=enable_gqa,
            )[0]
            .transpose(0, 1)
            .reshape(n, self.q_size)
            for qi, ki, vi, n in zip(
                q.split(lengths),
                k.split(lengths),
                v.split(lengths),
                lengths,
            )
        ]
        return self.o_proj(torch.cat(parts, dim=0))


class JevQwen3MLP(nn.Module):
    def __init__(self, size: int, intermediate: int, prefix: str = ""):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            size,
            [intermediate] * 2,
            bias=False,
            return_bias=False,
            disable_tp=True,
            prefix=maybe_prefix(prefix, "gate_up_proj"),
        )
        self.act_fn = SiluAndMul(enforce_enable=True)
        self.down_proj = nn.Linear(intermediate, size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_up_proj(x)))


class JevQwen3EncoderLayer(nn.Module):
    def __init__(self, config: Mapping[str, Any], prefix: str = ""):
        super().__init__()
        size, eps = config["encoder_dim"], config["rms_norm_eps"]
        self.self_attn = JevQwen3Attention(
            config, prefix=maybe_prefix(prefix, "self_attn")
        )
        self.mlp = JevQwen3MLP(
            size, config["intermediate_size"], prefix=maybe_prefix(prefix, "mlp")
        )
        self.input_layernorm = RMSNorm(size, eps=eps, enforce_enable=True)
        self.post_attention_layernorm = RMSNorm(size, eps=eps, enforce_enable=True)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        lengths: Sequence[int],
        mask: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = x
            x = self.input_layernorm(x)
        else:
            x, residual = self.input_layernorm(x, residual)
        x = self.self_attn(x, positions, lengths, mask)
        x, residual = self.post_attention_layernorm(x, residual)
        x = self.mlp(x)
        return x, residual


class JevTinyAudioEncoder(nn.Module):
    """The tiny variant's encoder: Qwen3 blocks, bidirectional within each
    block of `block_causal_size` frames and causal across blocks."""

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            ".self_attn.q_proj.": (".self_attn.qkv_proj.", "q"),
            ".self_attn.k_proj.": (".self_attn.qkv_proj.", "k"),
            ".self_attn.v_proj.": (".self_attn.qkv_proj.", "v"),
            ".mlp.gate_proj.": (".mlp.gate_up_proj.", 0),
            ".mlp.up_proj.": (".mlp.gate_up_proj.", 1),
        }
    )

    def __init__(self, config: Mapping[str, Any], prefix: str = ""):
        super().__init__()
        self.size = config["encoder_dim"]
        self.block_size = config["block_causal_size"]
        self.conv1 = JevConv1d(config["input_size"], config["conv_dim"])
        self.conv2 = JevConv1d(config["conv_dim"], self.size)
        self.layers = nn.ModuleList(
            [
                JevQwen3EncoderLayer(config, prefix=maybe_prefix(prefix, f"layers.{i}"))
                for i in range(config["num_blocks"])
            ]
        )
        self.norm = RMSNorm(self.size, eps=config["rms_norm_eps"], enforce_enable=True)

    def forward(
        self,
        chunks: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, list[int]]:
        hidden, lengths = _subsample(self.conv1, self.conv2, chunks)
        positions = _packed_positions(lengths, hidden.device)
        blocks = torch.arange(max(lengths), device=hidden.device) // self.block_size
        mask = blocks[None, :] <= blocks[:, None]
        residual: torch.Tensor | None = None
        for layer in self.layers:
            hidden, residual = layer(hidden, positions, lengths, mask, residual)
        assert residual is not None
        hidden, _ = self.norm(hidden, residual)
        return hidden, lengths

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


class JevAudioAdaptor(FunASRAdaptor):
    """FunASR's adaptor, operating directly on packed varlen encoder frames."""

    def __init__(self, config: Mapping[str, Any], hidden_size: int, prefix: str = ""):
        super().__init__(
            downsample_rate=config["adaptor_downsample_rate"],
            encoder_dim=config["encoder_dim"],
            llm_dim=hidden_size,
            ffn_dim=config["adaptor_ffn_dim"],
            prefix=prefix,
            n_layer=config["adaptor_num_layers"],
            attention_heads=config["adaptor_attention_heads"],
        )

    def adapt(self, x: torch.Tensor, lengths: list[int]) -> list[torch.Tensor]:
        """Each window's embeddings, given packed `[n_valid, D]` encoder frames."""
        dim = x.shape[-1]
        stacked_parts: list[torch.Tensor] = []
        out_lengths: list[int] = []
        for seg, n in zip(x.split(lengths), lengths):
            chunks = (n - 1) // self.k + 1
            pad = chunks * self.k - n
            if pad:
                seg = F.pad(seg, (0, 0, 0, pad), value=0.0)
            stacked_parts.append(seg.reshape(chunks, dim * self.k))
            out_lengths.append(chunks)
        packed = torch.cat(stacked_parts, dim=0)
        packed, _ = self.linear1(packed)
        packed = self.relu(packed)
        packed, _ = self.linear2(packed)
        if self.blocks is None:
            return list(packed.split(out_lengths))
        packed = packed.unsqueeze(0)
        attn_backend = self.blocks[0].self_attn.attn.attn_backend
        tp_size = get_tensor_model_parallel_world_size()
        cu_seqlens_np = np.cumsum([0, *out_lengths], dtype=np.int32)
        sequence_lengths = MMEncoderAttention.maybe_compute_seq_lens(
            attn_backend, cu_seqlens_np, packed.device
        )
        max_seqlen = torch.tensor(
            MMEncoderAttention.compute_max_seqlen(attn_backend, cu_seqlens_np),
            dtype=torch.int32,
        )
        cu_seqlens = MMEncoderAttention.maybe_recompute_cu_seqlens(
            attn_backend, cu_seqlens_np, self.llm_dim, tp_size, packed.device
        )
        residual: torch.Tensor | None = None
        for block in self.blocks:
            packed, residual = block(
                packed, cu_seqlens, max_seqlen, sequence_lengths, residual
            )
        assert residual is not None
        packed = packed + residual
        return list(packed[0].split(out_lengths))


# --------------------------------------------------------------------- model


@default_pooling_type(seq_pooling_type="LAST")
@MULTIMODAL_REGISTRY.register_processor(
    JevMultiModalProcessor,
    info=JevProcessingInfo,
    dummy_inputs=JevDummyInputsBuilder,
)
class JevForAudioDecision(
    nn.Module,
    SupportsMultiModal,
    HasInnerState,
    IsHybrid,
    VllmModelForPooling,
):
    is_pooling_model = True

    packed_modules_mapping = Qwen3_5ForCausalLMBase.packed_modules_mapping

    # The base variant keeps a `Qwen3_5MoeForCausalLM` (`language_model.model`),
    # the tiny one a bare `Qwen3_5TextModel` (`language_model`).
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={"language_model.model.": "language_model."},
        orig_to_new_substr={".self_attn.linear.": ".self_attn.out_proj."},
        orig_to_new_stacked={
            ".self_attn.w_qs.": (".self_attn.qkv.", "q"),
            ".self_attn.w_ks.": (".self_attn.qkv.", "k"),
            ".self_attn.w_vs.": (".self_attn.qkv.", "v"),
        },
    )

    #: The heads, in the order they are stacked into `score`.
    HEADS = ("choice", "noul", "score")

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("audio"):
            return AUDIO_START + AUDIO_PAD + AUDIO_END
        raise ValueError("Only audio modality is supported")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)
        config: QwenAudioJevConfig = vllm_config.model_config.hf_config
        model_config = vllm_config.model_config
        self.config = config
        self.vllm_config = vllm_config
        audio_config = config.audio_config
        self.window_size = audio_config["window_size"]
        self.max_windows_per_batch = audio_config["max_windows_per_batch"]

        with self._mark_tower_model(vllm_config, "audio"):
            encoder_cls = (
                JevTinyAudioEncoder if config.variant == "tiny" else JevAudioEncoder
            )
            self.audio_encoder = encoder_cls(
                audio_config,
                prefix=maybe_prefix(prefix, "audio_encoder"),
            )
            self.audio_adaptor = JevAudioAdaptor(
                audio_config,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "audio_adaptor"),
            )

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen3_5Model(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )

        self.head_sizes = {
            "choice": config.max_choice_options,
            "noul": 1,
            "score": config.max_score_levels,
        }
        self.score = ReplicatedLinear(
            config.hidden_size,
            config.num_decision_logits,
            bias=True,
            params_dtype=model_config.head_dtype,
            quant_config=None,
            return_bias=False,
            prefix=maybe_prefix(prefix, "score"),
        )
        pooler_config = model_config.pooler_config
        assert pooler_config is not None
        self.pooler = DispatchPooler.for_seq_cls(pooler_config, classifier=self.score)
        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    # ------------------------------------------------------------- audio

    def _parse_audio_input(self, **kwargs: object) -> JevAudioInputs | None:
        features = kwargs.pop("input_features", None)
        if features is None:
            return None
        return JevAudioInputs(type="audio_features", input_features=features)

    def _encode_audio(self, speech: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        """Each audio's embeddings. Long audios are encoded in independent
        windows, batched as unpadded varlen sequences."""
        dtype = self.audio_encoder.conv1.conv.weight.dtype
        window_counts: list[int] = []
        chunks: list[torch.Tensor] = []
        for value in speech:
            starts = range(0, len(value), self.window_size)
            window_counts.append(len(starts))
            for start in starts:
                chunks.append(value[start : start + self.window_size].to(dtype))

        adapted_chunks: list[torch.Tensor] = []
        offloader = get_offloader()
        with offloader.onload(self.audio_encoder), offloader.onload(self.audio_adaptor):
            for start in range(0, len(chunks), self.max_windows_per_batch):
                group = chunks[start : start + self.max_windows_per_batch]
                encoded, encoded_lengths = self.audio_encoder(group)
                adapted_chunks.extend(
                    self.audio_adaptor.adapt(encoded, encoded_lengths)
                )

        result: list[torch.Tensor] = []
        cursor = 0
        for count in window_counts:
            result.append(torch.cat(adapted_chunks[cursor : cursor + count]))
            cursor += count
        return result

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        audio_input = self._parse_audio_input(**kwargs)
        if audio_input is None:
            return []
        features = audio_input["input_features"]
        speech = list(features) if isinstance(features, torch.Tensor) else features
        return tuple(self._encode_audio(speech))

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self._embed_text_input_ids(
            input_ids,
            self.language_model.embed_input_ids,
            is_multimodal=is_multimodal,
        )
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds
        return _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=_require_is_multimodal(is_multimodal),
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        if intermediate_tensors is not None:
            inputs_embeds = None
        return self.language_model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )

    # ------------------------------------------------------------ hybrid

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, ...]:
        return Qwen3_5ForCausalLMBase.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        return Qwen3_5ForCausalLMBase.get_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(cls):
        return Qwen3_5ForCausalLMBase.get_mamba_state_copy_func()

    # ----------------------------------------------------------- weights

    def _load_head(self, name: str, tensor: torch.Tensor) -> str:
        """Copy one decision head's weight or bias into its rows of `score`."""
        _, head, kind = name.rsplit(".", 2)
        start = 0
        for other in self.HEADS:
            if other == head:
                break
            start += self.head_sizes[other]
        rows = self.head_sizes[head]
        param = getattr(self.score, kind)
        if tensor.shape[0] != rows:
            raise ValueError(
                f"decision head {head} has {tensor.shape[0]} rows, expected {rows}"
            )
        with torch.no_grad():
            param[start : start + rows].copy_(tensor.to(param.dtype))
        return f"score.{kind}"

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        head_parts: set[str] = set()

        def rest():
            for name, tensor in weights:
                if name.startswith("jev_decision_head."):
                    head_parts.add(name)
                    loaded.add(self._load_head(name, tensor))
                else:
                    yield name, tensor

        loader = AutoWeightsLoader(self)
        loaded |= loader.load_weights(rest(), mapper=self.hf_to_vllm_mapper)
        expected = {
            f"jev_decision_head.{head}.{kind}"
            for head in self.HEADS
            for kind in ("weight", "bias")
        }
        if head_parts != expected:
            raise ValueError(
                f"missing decision head weights: {sorted(expected - head_parts)}"
            )
        return loaded
