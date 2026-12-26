# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the MiMo-V2 partial RoPE + value scale + KV-cache update fusion."""

import pytest
import torch

import vllm.config
from tests.compile.backend import TestBackend
from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    dense_kv_cache_views,
)
from vllm._aiter_ops import is_aiter_found_and_supported, rocm_aiter_ops
from vllm.compilation.passes.utility.noop_elimination import NoOpEliminationPass
from vllm.compilation.passes.utility.post_cleanup import PostCleanupPass
from vllm.compilation.passes.utility.scatter_split_replace import (
    ScatterSplitReplacementPass,
)
from vllm.compilation.passes.utility.split_coalescing import SplitCoalescingPass
from vllm.config import (
    CacheConfig,
    CompilationConfig,
    CompilationMode,
    ModelConfig,
    PassConfig,
    VllmConfig,
)
from vllm.config.cache import CacheDType
from vllm.config.utils import Range
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
from vllm.platforms import current_platform
from vllm.utils.torch_utils import _encode_layer_name
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayout

pytestmark = pytest.mark.skipif(
    not is_aiter_found_and_supported(),
    reason="Only test on ROCm with AITER installed and supported",
)

HEAD_SIZE = 192
HEAD_SIZE_V = 128
ROTARY_DIM = 64
# int(HEAD_SIZE * PARTIAL_ROTARY_FACTOR) == ROTARY_DIM, as in MiMo-V2's config.
PARTIAL_ROTARY_FACTOR = 0.334
FP8_DTYPE = current_platform.fp8_dtype()
needs_static_quant = pytest.mark.skipif(
    not hasattr(torch.ops._C, "static_scaled_fp8_quant"),
    reason="static fp8 quant op not available on this build",
)


def _make_config(
    dtype: torch.dtype,
    block_size: int,
    kv_cache_dtype: CacheDType,
    value_scale: float | None,
) -> VllmConfig:
    vllm_config = VllmConfig(
        model_config=ModelConfig(dtype=dtype),
        cache_config=CacheConfig(block_size=block_size, cache_dtype=kv_cache_dtype),
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            pass_config=PassConfig(fuse_rope_kvcache=True, eliminate_noops=True),
        ),
    )
    text_config = vllm_config.model_config.hf_text_config
    text_config.partial_rotary_factor = PARTIAL_ROTARY_FACTOR
    text_config.attention_value_scale = value_scale
    return vllm_config


class MiMoRoPEKVCacheTestModel(torch.nn.Module):
    """The unfused MiMoV2Attention front half: split, partial RoPE, value scale
    and the KV-cache update (the attention op itself is not part of the test)."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        num_heads: int,
        num_kv_heads: int,
        value_scale: float | None,
        dtype: torch.dtype,
        device: torch.device,
        prefix: str = "model.layers.0.self_attn.attn",
        q_quant: str | None = None,
    ):
        super().__init__()
        # None, "per_tensor" or "per_head" (one Q scale per KV head), as the
        # attention layer's query quantizer.
        self.q_quant = q_quant
        n_scales = num_kv_heads if q_quant == "per_head" else 1
        self.q_scale = torch.ones(n_scales, dtype=torch.float32, device=device)
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.block_size = vllm_config.cache_config.block_size
        self.q_size = num_heads * HEAD_SIZE
        self.k_size = num_kv_heads * HEAD_SIZE
        self.v_size = num_kv_heads * HEAD_SIZE_V
        self.value_scale = value_scale
        self.device = device
        self.layer_name = prefix

        self.rotary_emb = RotaryEmbedding(
            HEAD_SIZE,
            rotary_dim=ROTARY_DIM,
            max_position_embeddings=4096,
            base=10000,
            is_neox_style=True,
            dtype=dtype,
        )
        self.attn = Attention(
            num_heads=num_heads,
            head_size=HEAD_SIZE,
            head_size_v=HEAD_SIZE_V,
            scale=1.0 / HEAD_SIZE**0.5,
            num_kv_heads=num_kv_heads,
            cache_config=vllm_config.cache_config,
            quant_config=vllm_config.quant_config,
            prefix=prefix,
            attn_backend=AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN.get_class(),
        )
        self.attn_backend = self.attn.get_attn_backend()
        assert not self.attn_backend.forward_includes_kv_cache_update
        self.q_group_shape = (
            GroupShape(-1, num_heads * HEAD_SIZE // num_kv_heads)
            if q_quant == "per_head"
            else GroupShape.PER_TENSOR
        )
        self.attn.query_quant = (
            QuantFP8(static=True, group_shape=self.q_group_shape) if q_quant else None
        )
        self.attn._k_scale = self.attn._k_scale.to(device)
        self.attn._v_scale = self.attn._v_scale.to(device)

        kv_cache_dtype_str = vllm_config.cache_config.cache_dtype
        kv_cache_dtype = FP8_DTYPE if kv_cache_dtype_str.startswith("fp8") else dtype
        self.kv_cache_spec = self.attn_backend.customize_spec(
            AttentionSpec(
                block_size=self.block_size,
                num_kv_heads=num_kv_heads,
                head_size=HEAD_SIZE,
                head_size_v=HEAD_SIZE_V,
                dtype=kv_cache_dtype,
            )
        )
        self.builder = self.attn_backend.get_builder_cls()(
            kv_cache_spec=self.kv_cache_spec,
            layer_names=[self.attn.layer_name],
            vllm_config=vllm_config,
            device=device,
        )

    def build_attn_metadata(self, batch_size: int):
        batch_spec = BatchSpec(seq_lens=[1] * batch_size, query_lens=[1] * batch_size)
        common = create_common_attn_metadata(
            batch_spec, self.block_size, self.device, arange_block_indices=True
        )
        max_blocks = (max(batch_spec.seq_lens) + self.block_size - 1) // self.block_size
        num_blocks = batch_size * max_blocks
        layout = KVCacheLayout.LBNHC
        supported = self.attn_backend.supported_kv_cache_layouts()
        if supported:
            layout = supported[0]
        raw = torch.zeros(
            num_blocks * self.kv_cache_spec.page_size_bytes,
            dtype=torch.int8,
            device=self.device,
        )
        self.attn.kv_cache = dense_kv_cache_views(
            raw, self.kv_cache_spec, num_blocks, num_layers=1, layout=layout
        )[0]
        self.builder.build(common_prefix_len=0, common_attn_metadata=common)
        return common

    def forward(self, qkv: torch.Tensor, positions: torch.Tensor):
        # Clone so in-place ops do not modify the caller's tensor.
        qkv = qkv.clone()
        q, k, v = qkv.split([self.q_size, self.k_size, self.v_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        if self.value_scale is not None:
            v = v * self.value_scale
        if self.q_quant:
            # Same quantizer and dispatch as Attention.forward.
            q, _ = self.attn.query_quant(q, self.q_scale)
        q = q.view(-1, self.num_heads, HEAD_SIZE)
        k = k.view(-1, self.num_kv_heads, HEAD_SIZE)
        v = v.view(-1, self.num_kv_heads, HEAD_SIZE_V)
        dummy = torch.ops.vllm.unified_kv_cache_update(
            k, v, _encode_layer_name(self.layer_name)
        )
        return q, dummy

    def ops_in_model_before(self) -> list[torch._ops.OpOverload]:
        return [
            torch.ops.vllm_ir.rotary_embedding.default,
            torch.ops.vllm.unified_kv_cache_update.default,
        ]

    def ops_in_model_after(self) -> list[torch._ops.OpOverload]:
        return [torch.ops.vllm.mimo_rope_kv_update.default]


def test_mimo_rope_kvcache_fusion_applies_to_decode_ranges_only():
    from vllm.compilation.passes.fusion.mimo_rope_kvcache_fusion import (
        MiMoV2RopeKVCacheFusionPass,
    )

    vllm_config = _make_config(torch.bfloat16, 16, "auto", 0.707)
    fusion_pass = MiMoV2RopeKVCacheFusionPass(vllm_config)
    assert fusion_pass.is_applicable_for_range(Range(1, 256))
    assert not fusion_pass.is_applicable_for_range(Range(257, 11650))


@pytest.mark.parametrize("num_heads, num_kv_heads", [(16, 1), (16, 2)])
@pytest.mark.parametrize("block_size", [16, 64])
@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
@pytest.mark.parametrize("value_scale", [0.707, None])
@pytest.mark.parametrize("enable_rope_custom_op", [True, False])
@pytest.mark.parametrize(
    "q_quant",
    [
        None,
        pytest.param("per_tensor", marks=needs_static_quant),
        pytest.param("per_head", marks=needs_static_quant),
    ],
)
def test_mimo_rope_kvcache_fusion(
    num_heads: int,
    num_kv_heads: int,
    block_size: int,
    kv_cache_dtype: CacheDType,
    value_scale: float | None,
    enable_rope_custom_op: bool,
    q_quant: str | None,
    monkeypatch: pytest.MonkeyPatch,
):
    from vllm.compilation.passes.fusion.mimo_rope_kvcache_fusion import (
        MiMoV2RopeKVCacheFusionPass,
    )

    if q_quant == "per_head" and num_kv_heads != 1:
        pytest.skip(
            "A per-head Q scale only keeps the static op for one local KV head; "
            "more heads use AITER's per-group quant, which is not fused"
        )
    dtype = torch.bfloat16
    torch.set_default_device("cuda")
    torch.set_default_dtype(dtype)
    torch.manual_seed(0)
    # All cases share one `forward` code object; without a reset dynamo hits its
    # recompile limit after 8 cases and silently runs eagerly.
    torch._dynamo.reset()

    vllm_config = _make_config(dtype, block_size, kv_cache_dtype, value_scale)
    if enable_rope_custom_op:
        vllm_config.compilation_config.custom_ops.append("+rotary_embedding")
    if q_quant:
        vllm_config.compilation_config.custom_ops.append("+quant_fp8")
    vllm_config.kernel_config.ir_op_priority.rotary_embedding = ["native"]

    with (
        vllm.config.set_current_vllm_config(vllm_config),
        monkeypatch.context() as m,
        vllm_config.kernel_config.ir_op_priority.set_priority(),
    ):
        m.setenv("VLLM_ROCM_USE_AITER", "1")
        rocm_aiter_ops.refresh_env_variables()

        model = MiMoRoPEKVCacheTestModel(
            vllm_config,
            num_heads,
            num_kv_heads,
            value_scale,
            dtype,
            torch.get_default_device(),
            q_quant=q_quant,
        )
        fusion_pass = MiMoV2RopeKVCacheFusionPass(vllm_config)
        backend = TestBackend(
            NoOpEliminationPass(vllm_config),
            SplitCoalescingPass(vllm_config),
            ScatterSplitReplacementPass(vllm_config),
            fusion_pass,
            PostCleanupPass(vllm_config),
        )

        T = 5
        qkv = torch.randn(
            T, num_heads * HEAD_SIZE + num_kv_heads * (HEAD_SIZE + HEAD_SIZE_V)
        )
        pos = torch.arange(T, dtype=torch.long)

        with set_forward_context(None, vllm_config):
            ctx = get_forward_context()
            common = model.build_attn_metadata(T)
            ctx.slot_mapping = {model.layer_name: common.slot_mapping}
            q_unfused, _ = model(qkv.clone(), pos.clone())
            kv_cache_unfused = ctx.no_compile_layers[model.layer_name].kv_cache.clone()
            # Start the fused run from an empty cache.
            ctx.no_compile_layers[model.layer_name].kv_cache.zero_()

        torch._dynamo.mark_dynamic(qkv, 0)
        torch._dynamo.mark_dynamic(pos, 0)
        with set_forward_context(None, vllm_config):
            model_fused = torch.compile(model, backend=backend)
            ctx = get_forward_context()
            common = model_fused.build_attn_metadata(T)
            ctx.slot_mapping = {model.layer_name: common.slot_mapping}
            q_fused, _ = model_fused(qkv, pos)
            kv_cache_fused = ctx.no_compile_layers[model.layer_name].kv_cache

        assert fusion_pass.matched_count == 1
        backend.check_before_ops(model.ops_in_model_before())
        backend.check_after_ops(model.ops_in_model_after())

        if q_quant:
            # Rotating in fp32 instead of bf16 can move a value across an fp8
            # rounding boundary, so allow one fp8 step.
            q_tol = dict(atol=0.5, rtol=0.2)
        else:
            q_tol = dict(atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(
            q_unfused.to(dtype), q_fused.to(dtype), **q_tol
        )
        # fp8 caches cannot be compared directly; cast to the model dtype.
        torch.testing.assert_close(
            kv_cache_unfused.to(dtype), kv_cache_fused.to(dtype), atol=1e-1, rtol=1e-1
        )


@pytest.mark.parametrize(
    "q_quant", [False, pytest.param(True, marks=needs_static_quant)]
)
def test_mimo_rope_kvcache_fusion_matches_every_layer_shape(
    q_quant: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    """MiMo-V2 mixes layers with different KV head counts (sliding-window vs
    full attention): each shape needs its own pattern in the same pass."""
    from vllm.compilation.passes.fusion.mimo_rope_kvcache_fusion import (
        MiMoV2RopeKVCacheFusionPass,
    )

    dtype = torch.bfloat16
    torch.set_default_device("cuda")
    torch.set_default_dtype(dtype)
    torch.manual_seed(0)
    torch._dynamo.reset()

    vllm_config = _make_config(dtype, 16, "auto", 0.707)
    vllm_config.kernel_config.ir_op_priority.rotary_embedding = ["native"]
    if q_quant:
        vllm_config.compilation_config.custom_ops.append("+quant_fp8")
    with (
        vllm.config.set_current_vllm_config(vllm_config),
        monkeypatch.context() as m,
        vllm_config.kernel_config.ir_op_priority.set_priority(),
    ):
        m.setenv("VLLM_ROCM_USE_AITER", "1")
        rocm_aiter_ops.refresh_env_variables()
        device = torch.get_default_device()
        kv_heads = (1, 2)
        # As in the real model: the one-KV-head layers keep the generic static
        # op (scalar scale shown as the whole row), the others use AITER's.
        q_quants = ("per_head", "per_tensor") if q_quant else (None, None)
        models = [
            MiMoRoPEKVCacheTestModel(
                vllm_config,
                16,
                kvh,
                0.707,
                dtype,
                device,
                prefix=f"model.layers.{i}.self_attn.attn",
                q_quant=q_quants[i],
            )
            for i, kvh in enumerate(kv_heads)
        ]

        class Both(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.m0, self.m1 = models

            def forward(self, qkv0, qkv1, pos):
                q0, d0 = self.m0(qkv0, pos)
                q1, d1 = self.m1(qkv1, pos)
                return q0, d0, q1, d1

        fusion_pass = MiMoV2RopeKVCacheFusionPass(vllm_config)
        backend = TestBackend(
            NoOpEliminationPass(vllm_config),
            SplitCoalescingPass(vllm_config),
            ScatterSplitReplacementPass(vllm_config),
            fusion_pass,
            PostCleanupPass(vllm_config),
        )
        T = 5
        qkvs = [
            torch.randn(T, 16 * HEAD_SIZE + kvh * (HEAD_SIZE + HEAD_SIZE_V))
            for kvh in kv_heads
        ]
        pos = torch.arange(T, dtype=torch.long)
        torch._dynamo.mark_dynamic(pos, 0)
        for qkv in qkvs:
            torch._dynamo.mark_dynamic(qkv, 0)
        with set_forward_context(None, vllm_config):
            ctx = get_forward_context()
            ctx.slot_mapping = {
                mod.layer_name: mod.build_attn_metadata(T).slot_mapping
                for mod in models
            }
            torch.compile(Both(), backend=backend)(qkvs[0], qkvs[1], pos)

        assert fusion_pass.matched_count == 2
        backend.check_after_ops([torch.ops.vllm.mimo_rope_kv_update.default])
