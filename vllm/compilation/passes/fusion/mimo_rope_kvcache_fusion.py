# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fuse the partial RoPE, value scale and KV-cache update of MiMo-V2 attention.

The generic ``RopeKVCacheFusionPass`` cannot handle MiMo-V2 (Q/K head size 192,
V head size 128, rotary on 64 of 192 channels, ``v * attention_value_scale``).
This pass matches the unfused sequence per attention layer

    q, k, v = qkv.split(...)
    q, k = rotary_embedding(positions, q, k, ...)
    v = v * value_scale
    kv_cache_dummy = unified_kv_cache_update(k, v, layer_name)

and replaces it with one Triton launch (``mimo_rope_kv_update``) that rotates
Q and K, scales V, quantizes to fp8 if needed and writes the K/V cache. K and V
are passed on unchanged: the AITER unified attention backend reads K and V from
the cache, so only the rotated Q is consumed downstream.
"""

import torch
import torch._inductor.pattern_matcher as pm
from torch import fx
from torch._higher_order_ops import auto_functionalized
from torch._inductor.fx_passes.post_grad import view_to_reshape
from torch._inductor.pattern_matcher import PatternMatcherPass

from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.config.utils import Range
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.attention import Attention
from vllm.models.mimo_v2.amd import rope_kv  # noqa: F401  (registers the op)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import _USE_LAYERNAME, _encode_layer_name

from ..inductor_pass import enable_fake_mode
from ..vllm_inductor_pass import VllmInductorPass, VllmPatternMatcherPass
from .matcher_utils import MatcherRotaryEmbedding
from .rms_quant_fusion import empty_bf16, empty_i64

logger = init_logger(__name__)

# The V head size the Triton kernel supports.
_SUPPORTED_HEAD_SIZE_V = 128

FP8_DTYPE = current_platform.fp8_dtype()
STATIC_FP8_QUANT_OP = getattr(torch.ops._C, "static_scaled_fp8_quant", None)


class MiMoV2RopeKVCachePattern:
    """Partial RoPE + value scale + KV-cache update of one MiMo-V2 attention
    layer shape.

    With ``q_group_shape`` the pattern also covers the static fp8 quantization
    of Q that the attention layer applies for an fp8 KV cache (the rotated Q
    feeds a quant op instead of a plain reshape). ``QuantFP8`` picks the op per
    layer: the AITER per-tensor op for a per-tensor Q scale, else the generic
    static op with the layer's group shape (this includes a one-KV-head layer,
    whose scalar scale is represented as the whole row).
    """

    FUSED_OP = torch.ops.vllm.mimo_rope_kv_update.default

    def __init__(
        self,
        layer: Attention,
        rotary_dim: int,
        value_scale: float | None,
        q_group_shape: tuple[int, int] | None = None,
        q_use_aiter: bool = False,
    ) -> None:
        self.layer_name = layer.layer_name
        self.num_heads = layer.num_heads
        self.num_kv_heads = layer.num_kv_heads
        self.head_size = layer.head_size
        self.head_size_v = layer.head_size_v
        self.rotary_dim = rotary_dim
        self.value_scale = value_scale
        self.q_group_shape = q_group_shape
        self.q_quant = q_group_shape is not None
        self.q_use_aiter = q_use_aiter

        self.q_size = self.num_heads * self.head_size
        self.k_size = self.num_kv_heads * self.head_size
        self.v_size = self.num_kv_heads * self.head_size_v

        self.rope_matcher = MatcherRotaryEmbedding(
            is_neox=True,
            head_size=self.head_size,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
        )

    def get_inputs(self) -> list:
        T = 5
        L = 4096
        qkv = empty_bf16(T, self.q_size + self.k_size + self.v_size)
        positions = empty_i64(T)
        cos_sin_cache = empty_bf16(L, self.rotary_dim)
        inputs: list = [qkv, positions, cos_sin_cache]
        if self.q_quant:
            inputs.append(torch.empty((), dtype=torch.float32, device=qkv.device))
        if _USE_LAYERNAME:
            inputs.append(_encode_layer_name(self.layer_name))
        return inputs

    def _n_extra(self) -> int:
        return 1 if self.q_quant and self.q_use_aiter else 0

    def _quant(self, q, q_scale):
        """Returns the quantized Q and the extra outputs of the quant op that
        must stay inside the match (the AITER op's functionalized scale)."""
        q_fp8 = torch.empty(q.shape, device=q.device, dtype=FP8_DTYPE)
        if self.q_use_aiter:
            r = auto_functionalized(
                torch.ops.vllm.rocm_aiter_per_tensor_quant.default,
                out=q_fp8,
                x=q,
                scale=q_scale,
                is_dynamic=False,
            )
            return r[1], (r[2],)
        _, q_fp8 = auto_functionalized(
            STATIC_FP8_QUANT_OP.default,
            result=q_fp8,
            input=q,
            scale=q_scale,
            group_shape=self.q_group_shape,
        )
        return q_fp8, ()

    def _pattern(self, qkv, positions, cos_sin_cache, layer_name, q_scale=None):
        if qkv.shape[-1] != self.q_size + self.k_size + self.v_size:
            # The matcher re-traces this function with the shapes of every
            # candidate match, and ignores int/list constants when matching.
            # A layer of another shape must fail to match, not raise in split.
            return (qkv.new_empty(0), qkv, qkv, qkv) + (qkv,) * self._n_extra()
        q, k, v = qkv.split([self.q_size, self.k_size, self.v_size], dim=-1)
        q, k = self.rope_matcher(positions, q, k, cos_sin_cache)
        if self.value_scale is not None:
            v = v * self.value_scale
        extra = ()
        if self.q_quant:
            q, extra = self._quant(q, q_scale)
        # The match ends at the flat Q: the AITER quant op's scale write-back
        # (`copy_`) is a mutation barrier, and a match may not span regions, so
        # the trailing reshape of Q stays outside.
        k = k.view(-1, self.num_kv_heads, self.head_size)
        v = v.view(-1, self.num_kv_heads, self.head_size_v)
        dummy = torch.ops.vllm.unified_kv_cache_update(k, v, layer_name)
        return (dummy, q, k, v) + tuple(extra)

    def _replacement(self, qkv, positions, cos_sin_cache, layer_name, q_scale=None):
        q, k, v = qkv.split([self.q_size, self.k_size, self.v_size], dim=-1)
        q = q.view(-1, self.num_heads, self.head_size)
        k = k.view(-1, self.num_kv_heads, self.head_size)
        v = v.view(-1, self.num_kv_heads, self.head_size_v)
        dummy, q_out = self.FUSED_OP(
            q,
            k,
            v,
            positions,
            cos_sin_cache,
            1.0 if self.value_scale is None else self.value_scale,
            layer_name,
        )
        q_out = q_out.view(-1, self.q_size)
        extra = ()
        if self.q_quant:
            q_out, extra = self._quant(q_out, q_scale)
        return (dummy, q_out, k, v) + tuple(extra)

    def register(self, pm_pass: PatternMatcherPass) -> None:
        ln = _encode_layer_name(self.layer_name)
        # The matcher takes the argument names from the signatures, so spell
        # out each variant (layer name as an input or as a closure constant).
        if self.q_quant and _USE_LAYERNAME:

            def pattern(qkv, positions, cos_sin_cache, q_scale, layer_name):
                return self._pattern(qkv, positions, cos_sin_cache, layer_name, q_scale)

            def replacement(qkv, positions, cos_sin_cache, q_scale, layer_name):
                return self._replacement(
                    qkv, positions, cos_sin_cache, layer_name, q_scale
                )

        elif self.q_quant:

            def pattern(qkv, positions, cos_sin_cache, q_scale):
                return self._pattern(qkv, positions, cos_sin_cache, ln, q_scale)

            def replacement(qkv, positions, cos_sin_cache, q_scale):
                return self._replacement(qkv, positions, cos_sin_cache, ln, q_scale)

        elif _USE_LAYERNAME:

            def pattern(qkv, positions, cos_sin_cache, layer_name):
                return self._pattern(qkv, positions, cos_sin_cache, layer_name)

            def replacement(qkv, positions, cos_sin_cache, layer_name):
                return self._replacement(qkv, positions, cos_sin_cache, layer_name)

        else:

            def pattern(qkv, positions, cos_sin_cache):
                return self._pattern(qkv, positions, cos_sin_cache, ln)

            def replacement(qkv, positions, cos_sin_cache):
                return self._replacement(qkv, positions, cos_sin_cache, ln)

        def fwd_and_view_to_reshape(*args, **kwargs) -> fx.GraphModule:
            gm = pm.fwd_only(*args, **kwargs)
            view_to_reshape(gm)
            return gm

        pm.register_replacement(
            pattern,
            replacement,
            self.get_inputs(),
            fwd_and_view_to_reshape,
            pm_pass,
        )


def _layer_supported(layer: Attention) -> bool:
    from vllm.v1.attention.backends.rocm_aiter_unified_attn import (
        RocmAiterUnifiedAttentionBackend,
    )

    return (
        layer.get_attn_backend() is RocmAiterUnifiedAttentionBackend
        and layer.head_size_v == _SUPPORTED_HEAD_SIZE_V
        and layer.head_size > layer.head_size_v
    )


class MiMoV2RopeKVCacheFusionPass(VllmPatternMatcherPass):
    """Fuses partial RoPE, the value scale and the KV-cache update of MiMo-V2
    attention layers on ROCm with the AITER unified attention backend.

    Like ``RopeKVCacheFusionPass`` it only applies to small token ranges: the
    fused kernel is tuned for decode, and large prefill batches are compute
    bound.
    """

    @enable_fake_mode
    def __init__(self, config: VllmConfig) -> None:
        super().__init__(config)
        self.patterns = PatternMatcherPass(pass_name="mimo_v2_rope_kv_cache_fusion")
        self.max_token_num = (
            config.compilation_config.pass_config.rope_kvcache_fusion_max_token_num
        )

        text_config = config.model_config.hf_text_config
        value_scale = getattr(text_config, "attention_value_scale", None)
        partial_rotary_factor = getattr(text_config, "partial_rotary_factor", 1.0)

        registered: set[tuple] = set()
        for layer in get_layers_from_vllm_config(config, Attention).values():
            if not _layer_supported(layer):
                continue
            rotary_dim = int(layer.head_size * partial_rotary_factor)
            if rotary_dim == 0 or rotary_dim % 2:
                continue
            query_quant = layer.query_quant
            q_group_shape = None
            q_use_aiter = False
            if query_quant is not None:
                if STATIC_FP8_QUANT_OP is None or not query_quant.static:
                    continue
                q_group_shape = (
                    query_quant.group_shape.row,
                    query_quant.group_shape.col,
                )
                q_use_aiter = (
                    query_quant.group_shape.is_per_tensor()
                    and rocm_aiter_ops.is_linear_fp8_enabled()
                )
            # With a wildcard layer name all layers of a shape share one
            # pattern; MiMo-V2 mixes sliding-window and full-attention shapes.
            key = (
                layer.num_heads,
                layer.num_kv_heads,
                layer.head_size,
                layer.head_size_v,
                rotary_dim,
                q_group_shape,
                q_use_aiter,
                None if _USE_LAYERNAME else layer.layer_name,
            )
            if key in registered:
                continue
            registered.add(key)
            MiMoV2RopeKVCachePattern(
                layer, rotary_dim, value_scale, q_group_shape, q_use_aiter
            ).register(self.patterns)

        self.dump_patterns(config, self.patterns)

    @VllmInductorPass.time_and_log
    def __call__(self, graph: fx.Graph) -> None:
        self.matched_count = self.patterns.apply(graph)
        logger.info("MiMo-V2 RoPE+KV-cache fusion: %d matches", self.matched_count)

    def is_applicable_for_range(self, compile_range: Range) -> bool:
        return compile_range.end <= self.max_token_num

    def uuid(self) -> str:
        return VllmInductorPass.hash_source(self, MiMoV2RopeKVCachePattern)
