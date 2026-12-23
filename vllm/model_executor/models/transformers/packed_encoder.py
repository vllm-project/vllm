# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in support for HF text encoders that operate on packed full prompts."""

from collections.abc import Callable
from contextvars import ContextVar
from functools import partial

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from vllm.config import VllmConfig
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.config.utils import getattr_iter
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.models.transformers.base import Base
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

PACKED_ENCODER_TYPES = {"deberta", "deberta-v2"}


def configure_packed_encoder(vllm_config: VllmConfig) -> None:
    model = vllm_config.model_config
    if (
        model.is_multimodal_model
        or model.hf_text_config.model_type not in PACKED_ENCODER_TYPES
    ):
        return
    parallel = vllm_config.parallel_config
    if parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1:
        raise NotImplementedError(
            "Packed encoders require tensor_parallel_size=1 and "
            "pipeline_parallel_size=1."
        )
    # Grouping depends on full prompt boundaries, not just the token count.
    vllm_config.compilation_config.mode = CompilationMode.NONE
    vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    vllm_config.cache_config.enable_prefix_caching = False
    vllm_config.scheduler_config.enable_chunked_prefill = False


class PackedSequences:
    """Apply a sequence-local operation to adjacent equal-length prompts in order."""

    def __init__(self, lengths: Tensor):
        assert lengths.is_cpu
        widths, counts = lengths.unique_consecutive(return_counts=True)
        self.counts = counts.tolist()
        self.split_sizes = (widths * counts).tolist()
        self.max_length = int(widths.max())

    def map(self, op: Callable[..., Tensor], *packed: Tensor) -> Tensor:
        def apply(count: int, tensors: tuple[Tensor, ...]) -> Tensor:
            if count == 1:
                return op(*tensors)
            rows = (x.reshape(count, -1, *x.shape[2:]) for x in tensors)
            return op(*rows).flatten(0, 1).unsqueeze(0)

        if len(self.counts) == 1:
            return apply(self.counts[0], packed)
        groups = zip(*(x.split(self.split_sizes, dim=1) for x in packed))
        return torch.cat([apply(n, xs) for n, xs in zip(self.counts, groups)], dim=1)


# Some HF layers do not receive extra kwargs from the encoder forward.
PACKED_SEQUENCES = ContextVar[PackedSequences]("vllm_packed_sequences")


def _grouped_attention(
    forward, hidden_states, attention_mask, *args, relative_pos, **kwargs
):
    def attend(group):
        n = group.shape[1]
        pos = relative_pos[:n, :n] if relative_pos is not None else None
        return forward(group, attention_mask, *args, relative_pos=pos, **kwargs)[0]

    return PACKED_SEQUENCES.get().map(attend, hidden_states), None


def _position_projections(attn: nn.Module):
    """Return the key/query projections for both directions of relative bias."""
    modes = getattr(attn, "pos_att_type", None) or ()
    if sorted(modes) != ["c2p", "p2c"] or getattr(attn, "talking_head", False):
        return None
    if getattr(attn, "share_att_key", False):
        return attn.key_proj, attn.query_proj
    key = getattr_iter(attn, ("pos_key_proj", "pos_proj"))
    query = getattr_iter(attn, ("pos_query_proj", "pos_q_proj"))
    return (key, query) if key is not None and query is not None else None


def _packed_sdpa(
    attn, projections, hidden_states, *args, relative_pos, rel_embeddings, **kwargs
):
    """Project tokens and relative positions once before splitting by request."""
    indices, rows = relative_pos
    heads = (attn.num_attention_heads, -1)
    if hasattr(attn, "in_proj"):
        q, k, v = attn.in_proj(hidden_states).unflatten(-1, heads).chunk(3, -1)
        q = q + attn.q_bias.view(heads)
        v = v + attn.v_bias.view(heads)
    else:
        q = attn.query_proj(hidden_states).unflatten(-1, heads)
        k = attn.key_proj(hidden_states).unflatten(-1, heads)
        v = attn.value_proj(hidden_states).unflatten(-1, heads)
    key, query = projections
    pos = rel_embeddings[rows]
    pk = key(pos).unflatten(-1, heads).transpose(0, 1)
    pq = query(pos).unflatten(-1, heads).transpose(0, 1) * attn.scaling

    def attend(q, k, v):
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))
        n = q.shape[-2]
        idx = indices[:n, :n].expand(*q.shape[:-1], n)
        bias = (q @ pk.mT).gather(-1, idx)
        bias.add_((pq @ k.mT).gather(-2, idx))
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias, scale=1.0
        ).transpose(1, 2)

    return PACKED_SEQUENCES.get().map(attend, q * attn.scaling, k, v).flatten(-2), None


def _pack_relative_positions(encoder, max_length, device, direct):
    # One column of HF's bucketed query-key distances covers all offsets.
    with torch.device("cpu"):
        dummy = torch.empty(1, max_length, 0)
        dist = encoder.get_rel_pos(dummy[:, :1], query_states=dummy).flatten()
        offsets = torch.cat((-dist[1:].flip([0]), dist))
        if direct:
            span = encoder.rel_embeddings.num_embeddings // 2
            radii = dist.abs().cummax(0).values.clamp_max_(span).tolist()
            offsets = (offsets + span).clamp_(0, 2 * span - 1)
    encoder.register_buffer("relative_offsets", offsets.to(device), persistent=False)

    def get_rel_pos(hidden_states, query_states=None, relative_pos=None):
        n = PACKED_SEQUENCES.get().max_length
        offsets = encoder.relative_offsets[max_length - n : max_length + n - 1]
        if not direct:
            return offsets.unfold(0, n, 1).flip(-1)
        r = radii[n - 1]
        rows = slice(span - r, min(span + r + 1, 2 * span))
        return (offsets - rows.start).unfold(0, n, 1).flip(-1), rows

    encoder.get_rel_pos = get_rel_pos


def _pack_disentangled_attention(encoder, model_config, device):
    required = ("get_rel_pos", "get_attention_mask", "relative_attention", "layer")
    if not all(hasattr(encoder, attr) for attr in required):
        raise ValueError(f"Unsupported packed encoder: {type(encoder).__name__}")
    attention = [layer.attention.self for layer in encoder.layer]
    projections = [_position_projections(attn) for attn in attention]
    direct = encoder.relative_attention and all(projections)
    if encoder.relative_attention:
        _pack_relative_positions(encoder, model_config.max_model_len, device, direct)
    # SDPA receives relative bias directly; grouped HF attention needs only a scalar.
    encoder.get_attention_mask = lambda mask: None if direct else mask[:, :1].bool()
    for attn, proj in zip(attention, projections):
        if hasattr(attn, "in_proj"):
            for bias in (attn.q_bias, attn.v_bias):
                bias.data = bias.data.to(dtype=model_config.dtype)
        if getattr(attn, "talking_head", False):
            for head in (attn.head_logits_proj, attn.head_weights_proj):
                head.register_forward_pre_hook(lambda _, xs: xs[0].contiguous())
        if direct:
            attn.scaling = (3 * attn.attention_head_size) ** -0.5
            attn.forward = partial(_packed_sdpa, attn, proj)
        else:
            attn.forward = partial(_grouped_attention, attn.forward)
    if (conv := getattr(encoder, "conv", None)) is not None:
        forward = conv.forward
        conv.forward = lambda *xs: PACKED_SEQUENCES.get().map(forward, *xs)


def _packed_model_state_cls():
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    class PackedEncoderModelState(DefaultModelState):
        def prepare_inputs(self, input_batch, req_states) -> dict[str, Tensor]:
            lengths = torch.from_numpy(input_batch.num_scheduled_tokens)
            return {"sequence_lengths_cpu": lengths}

    return PackedEncoderModelState


class PackedEncoderMixin(Base):
    """Run one HF forward per packed batch with sequence-local attention."""

    def _patch_config(self) -> None:
        self._packed_encoder = self.text_config.model_type in PACKED_ENCODER_TYPES
        if not self._packed_encoder:
            return super()._patch_config()
        if self.model_config.is_submodel_config:
            raise ValueError("Packed encoder adapters cannot be used as submodels")
        self.config.dtype = torch.get_default_dtype()
        # Construct the HF layers before installing their packed adapters.
        self.config._attn_implementation = "eager"

    def _create_hf_to_vllm_mapper(self) -> None:
        super()._create_hf_to_vllm_mapper()
        if not self._packed_encoder or self.config is not self.text_config:
            return
        # Exclude sibling .bin files such as a tokenizer or pretraining generator.
        pt = ["pytorch_model.bin", "pytorch_model-[0-9]*.bin", "*.pt"]
        load_format = self.vllm_config.load_config.load_format
        if load_format in ("auto", "hf"):
            safe = ["model.safetensors", "model-*.safetensors", "*.safetensors"]
            self.allow_patterns_overrides = safe + pt
        elif load_format == "npcache":
            self.allow_patterns_overrides = pt
        self.ignore_unexpected_prefixes.extend(("lm_predictions.", "mask_predictions."))
        self.ignore_unexpected_suffixes.append("embeddings.word_embeddings._weight")

    def _decorate_for_torch_compile(self) -> None:
        if not self._packed_encoder:
            super()._decorate_for_torch_compile()

    def _create_attention_instances(self, prefix: str = "") -> None:
        if not self._packed_encoder:
            return super()._create_attention_instances(prefix)
        _pack_disentangled_attention(
            self.model.encoder, self.model_config, self.device_config.device
        )
        if not current_platform.uses_standalone_cpu_model_runner():
            self.get_model_state_cls = _packed_model_state_cls

    def _cpu_sequence_lengths(self, positions: Tensor) -> Tensor:
        assert positions.is_cpu
        n = len(positions)
        (starts,) = torch.where(positions == 0)
        num_reqs = self.vllm_config.scheduler_config.max_num_seqs
        if (
            len(starts) == n > num_reqs
            and is_forward_context_available()
            and get_forward_context().attn_metadata is None
        ):
            # The standalone CPU runner zeros all positions during memory profiling.
            length, extra = divmod(n, num_reqs)
            return length + (torch.arange(num_reqs, device="cpu") >= num_reqs - extra)
        return starts.diff(append=starts.new_tensor([n]))

    def forward(
        self,
        input_ids: Tensor | None,
        positions: Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: Tensor | None = None,
        *,
        sequence_lengths_cpu: Tensor | None = None,
        **kwargs,
    ) -> Tensor | IntermediateTensors:
        if not self._packed_encoder:
            return super().forward(
                input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
            )
        if sequence_lengths_cpu is None:
            sequence_lengths_cpu = self._cpu_sequence_lengths(positions)
        layout = PackedSequences(sequence_lengths_cpu)
        n = sum(layout.split_sizes)
        token = PACKED_SEQUENCES.set(layout)
        try:
            hidden = super().forward(
                input_ids[:n] if input_ids is not None else None,
                positions[:n],
                intermediate_tensors,
                inputs_embeds[:n] if inputs_embeds is not None else None,
                attention_mask=positions.new_ones((1, n)),
                **kwargs,
            )
        finally:
            PACKED_SEQUENCES.reset(token)
        assert isinstance(hidden, Tensor)
        padding = len(positions) - n
        return F.pad(hidden, (0, 0, 0, padding)) if padding else hidden
