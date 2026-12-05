# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-owned mono plan, cache binding, and fail-stop lifecycle."""

from collections import Counter

import torch

from vllm.config import CUDAGraphMode
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger

from .config import native_rotary_cache_version, native_rows, serves
from .guards import FailStop
from .peer import agree, region
from .weights import (
    cache_tensor,
    check_finite_fp8,
    layer_weights,
    tiled_qkv_supported,
    tiled_qkv_weight,
)

logger = init_logger(__name__)


class MonoLayer:
    def __init__(self, layer, index, config, scratch, mailboxes, ops):
        self.layer, self.index, self.config = layer, index, config
        self.weights = layer_weights(layer)
        check_finite_fp8(self.weights)
        if tiled_qkv_supported(ops, config.tp):
            self.weights.append(tiled_qkv_weight(self.weights[2]))
        self.scratch, self.region, self.ops = scratch, mailboxes, ops
        self.dense = not hasattr(layer.mlp, "experts")
        self.split = None
        self.split_rows = (4, 8) if config.tp == 1 else (1, 4, 8)
        self.split_hits: Counter[int] = Counter()
        if not self.dense and not config.speculative_tokens:
            name = "decode_tail" if config.tp == 1 else "decode_pre_o"
            self.split = getattr(ops, name, None)
        self.prefix = layer.self_attn.attn.layer_name
        self.control = torch.zeros(
            ops.control_words(), dtype=torch.int32, device=self.weights[0].device
        )
        self.rope_cache = None
        self.verify = None
        self.key = None
        self.hits: Counter[int] = Counter()
        padding_tps = getattr(ops, "padding_mask_supported_tps", lambda: (2,))()
        self.padding_rows = (
            frozenset(ops.padding_mask_rows())
            if config.tp in padding_tps
            and hasattr(ops, "padding_mask_version")
            and ops.padding_mask_version() == 1
            and hasattr(ops, "padding_mask_rows")
            else frozenset()
        )

    def bind(self):
        cache = cache_tensor(self.layer)
        self.ops.validate(self.weights, cache, self.scratch, self.config.tp, self.dense)
        limit = getattr(self.config, "max_context_len", 32768)
        if native_rotary_cache_version(self.ops) != 1:
            raise RuntimeError("MiniCPM5 mono requires canonical RoPE cache support")
        rope = self.layer.self_attn.rotary_emb._match_cos_sin_cache_dtype(
            self.weights[0]
        )
        if (
            rope.device != self.weights[0].device
            or rope.dtype != self.weights[0].dtype
            or rope.ndim != 2
            or rope.shape[0] < limit
            or rope.shape[1] != 128
            or not rope.is_contiguous()
        ):
            raise RuntimeError("MiniCPM5 mono requires canonical RoPE cache [N,128]")
        self.rope_cache = rope
        # The attention layer owns the cache. Keep only the validated identity
        # so graph profiling cleanup can release the temporary storage.
        self.key = self.cache_key(cache)
        if getattr(self.config, "speculative_tokens", 0):
            from .metadata import VerifyMetadata

            pages_version = getattr(self.ops, "shared_verify_pages_version", None)
            pages_tps = getattr(
                self.ops, "shared_verify_pages_supported_tps", lambda: (2,)
            )()
            self.verify = VerifyMetadata(
                limit,
                cache.shape[2],
                cache.device,
                shared_pages=(
                    self.config.tp in pages_tps
                    and pages_version is not None
                    and pages_version() == 2
                ),
            )

    @staticmethod
    def cache_key(cache):
        return cache.data_ptr(), tuple(cache.shape), cache.stride()

    @property
    def cache(self) -> torch.Tensor | None:
        if self.key is None:
            return None
        return cache_tensor(self.layer)

    def launch(self, metadata, positions, hidden, residual):
        cache = cache_tensor(self.layer)
        if self.key is None or self.cache_key(cache) != self.key:
            raise RuntimeError("MiniCPM5 mono cache moved without lifecycle rebind")
        rows = positions.numel()
        if self.split is not None and rows in self.split_rows:
            self.hits[rows] += 1
            self.split_hits[rows] += 1
            return self._launch_split(metadata, positions, hidden, residual)
        out, res = torch.empty_like(hidden), torch.empty_like(hidden)
        self.ops.decode(
            hidden,
            residual,
            positions,
            metadata.block_table,
            metadata.seq_lens,
            metadata.slot_mapping,
            out,
            res,
            self.scratch,
            self.control,
            self.weights,
            cache,
            self.region,
            self.index,
            self.config.tp,
            self.dense,
            ignore_padding=rows in self.padding_rows and not self.dense,
            rope_cache=self.rope_cache,
        )
        self.hits[rows] += 1
        return out, res

    def _launch_split(self, metadata, positions, hidden, residual):
        assert self.split is not None
        layer = self.layer
        if residual is None:
            hidden, residual = layer.input_layernorm(hidden), hidden
        else:
            hidden, residual = layer.input_layernorm(hidden, residual)
        args = (self.scratch, self.control, self.weights, self.region, self.index)
        if self.config.tp == 1:
            hidden = layer.self_attn(positions, hidden)
            normed, residual = layer.post_attention_layernorm(hidden, residual)
            output = torch.empty_like(normed)
            self.split(normed, metadata.slot_mapping, output, *args)
            return output, residual

        from vllm.models.minicpm5_moe.nvidia.model import (
            apply_attention_gate,
            apply_interleaved_rope,
        )

        attention = layer.self_attn
        qkv, _ = attention.qkv_proj(hidden)
        q, k, v = qkv.split(
            [2 * attention.q_size, attention.kv_size, attention.kv_size], dim=-1
        )
        q, gate = q.reshape(-1, attention.num_heads, 2 * attention.head_dim).chunk(
            2, -1
        )
        q, k = apply_interleaved_rope(positions, q, k, attention.rotary_emb)
        gated = apply_attention_gate(attention.attn(q, k, v), gate)
        output, res_out = torch.empty_like(hidden), torch.empty_like(hidden)
        self.split(
            gated.contiguous(),
            residual,
            metadata.slot_mapping,
            output,
            res_out,
            *args,
        )
        return output, res_out


class SpecializedDecode:
    def __init__(self, model, config, draft_slots=0):
        self.model, self.config = model, config
        self.tp = get_tp_group()
        reasons = []
        self.layers = {}
        try:
            from vllm_xpu_kernels.minicpm5_mono import load, workspace

            self.ops = load()
            self.rows = native_rows(self.ops)
            self.stream = torch.xpu.current_stream()
            parameter = next(model.parameters())
            self.scratch = workspace(config.tp, parameter.device, parameter.dtype)
            for i in range(model.start_layer, model.end_layer):
                self.layers[i] = MonoLayer(
                    model.layers[i], i, config, self.scratch, None, self.ops
                )
        except (AttributeError, ImportError, RuntimeError, ValueError) as error:
            reasons.append(str(error))
        agree(reasons, self.tp.cpu_group, "loaded weights/workspace")
        draft_layout = getattr(self.ops, "draft_weight_layout_version", None)
        self.draft_slots = (
            draft_slots if draft_layout is not None and draft_layout() == 2 else 0
        )
        self.region = region(len(self.layers) + self.draft_slots, self.tp, self.ops)
        self.failstop = FailStop(
            self.region.health(),
            self.tp.rank_in_group,
            config.tp,
            self.tp.cpu_group,
        )
        for layer in self.layers.values():
            layer.region = self.region
        self.bound = False

    def attach(self, model):
        """Install the optional XPU forward on the loaded target instance."""
        fallback = model.forward

        def forward(
            input_ids, positions, intermediate_tensors=None, inputs_embeds=None
        ):
            metadata = self.plan(positions, intermediate_tensors)
            if metadata is None:
                return fallback(
                    input_ids, positions, intermediate_tensors, inputs_embeds
                )

            hidden_states = (
                model.embed_input_ids(input_ids)
                if inputs_embeds is None
                else inputs_embeds
            )
            residual = None
            aux_hidden_states: list[torch.Tensor] = []
            model._maybe_add_hidden_state(
                aux_hidden_states, model.start_layer, hidden_states, residual
            )
            for index, layer in self.layers.items():
                hidden_states, residual = layer.launch(
                    metadata[layer.prefix], positions, hidden_states, residual
                )
                model._maybe_add_hidden_state(
                    aux_hidden_states, index + 1, hidden_states, residual
                )
            hidden_states, _ = model.norm(hidden_states, residual)
            if aux_hidden_states:
                return hidden_states, aux_hidden_states
            return hidden_states

        model.specialized_decode = self
        model.forward = forward

    def bind_caches(self):
        if torch.xpu.is_current_stream_capturing():
            raise RuntimeError("MiniCPM5 mono cache binding inside graph capture")
        self.bound = False
        reasons = []
        for i, layer in self.layers.items():
            try:
                layer.bind()
            except (RuntimeError, ValueError) as error:
                reasons.append(f"layer{i}: {error}")
        agree(reasons, self.tp.cpu_group, "cache/weight layout")
        self.bound = True
        logger.info(
            "MiniCPM5 mono: bound %d layers for TP%d", len(self.layers), self.config.tp
        )

    def plan(self, positions, intermediate_tensors):
        rows = positions.numel()
        if (
            not self.bound
            or rows not in self.rows
            or intermediate_tensors is not None
            or not is_forward_context_available()
        ):
            return None
        context = get_forward_context()
        if context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
            return None
        self.use_current_stream()
        metadata = context.attn_metadata
        if not isinstance(metadata, dict):
            return None
        seen = set()
        verify = {}
        for layer in self.layers.values():
            item = metadata.get(layer.prefix)
            key = id(item)
            if key not in seen:
                if not serves(
                    item, rows, getattr(self.config, "max_context_len", 32768)
                ):
                    return None
                if getattr(item, "max_query_len", 1) > 1:
                    if layer.verify is None or not layer.verify.supports(item):
                        return None
                    verify[key] = (layer.verify, item)
                seen.add(key)
        if verify:
            expanded = {
                key: buffers.expand(item, positions)
                for key, (buffers, item) in verify.items()
            }
            return {
                name: expanded.get(id(item), item) for name, item in metadata.items()
            }
        return metadata

    def use_current_stream(self):
        current = torch.xpu.current_stream()
        if current != self.stream:
            if not self.config.graph or torch.xpu.is_current_stream_capturing():
                raise RuntimeError("MiniCPM5 mono executor used on a different stream")
            # MRV2 warms each capture stream before capture. Its serialized
            # execution can transfer this shared workspace with a stream wait.
            current.wait_stream(self.stream)
            self.region.rebind()
            self.stream = current

    def after_step(self):
        self.failstop.after_step()
