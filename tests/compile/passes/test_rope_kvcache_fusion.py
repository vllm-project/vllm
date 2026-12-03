# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from torch._higher_order_ops import auto_functionalized

import vllm.config
from tests.compile.backend import TestBackend
from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    dense_kv_cache_views,
)
from vllm._aiter_ops import is_aiter_found_and_supported, rocm_aiter_ops
from vllm.compilation.passes.fusion import rope_kvcache_fusion
from vllm.compilation.passes.fusion.rope_kvcache_fusion import RopeKVCacheFusionPass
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
from vllm.model_executor.layers.attention import attention as attention_module
from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
from vllm.platforms import current_platform
from vllm.utils.torch_utils import _encode_layer_name
from vllm.v1.attention.backend import (
    AttentionBackend,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayout,
)

VLLM_UNIFIED_KV_CACHE_UPDATE_OP = torch.ops.vllm.unified_kv_cache_update
FP8_DTYPE = current_platform.fp8_dtype()


def test_kv_cache_update_ops_fake_tensor_metadata(monkeypatch: pytest.MonkeyPatch):
    query = torch.empty(1, dtype=torch.bfloat16)
    kv_cache = torch.empty(1, dtype=torch.uint8)
    context = (None, None, kv_cache, None)
    monkeypatch.setattr(attention_module, "get_attention_context", lambda _: context)
    monkeypatch.setattr(rope_kvcache_fusion, "get_attention_context", lambda _: context)

    runtime_output = attention_module.unified_kv_cache_update(query, query, "layer")
    fake_output = attention_module.unified_kv_cache_update_fake(query, query, "layer")
    assert runtime_output.shape == fake_output.shape
    assert runtime_output.dtype == fake_output.dtype
    assert runtime_output.device == fake_output.device

    args = (
        query,
        query,
        query,
        torch.empty(1, dtype=torch.int64),
        torch.empty(1),
        True,
        "layer",
    )
    runtime_output = rope_kvcache_fusion.fused_rope_and_unified_kv_cache_update_impl(
        *args
    )
    fake_output = rope_kvcache_fusion.fused_rope_and_unified_kv_cache_update_fake(*args)
    for runtime_tensor, fake_tensor in zip(runtime_output, fake_output):
        assert runtime_tensor.shape == fake_tensor.shape
        assert runtime_tensor.dtype == fake_tensor.dtype
        assert runtime_tensor.device == fake_tensor.device


def test_rope_kvcache_fusion_default_keeps_large_ranges_unfused():
    vllm_config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            pass_config=PassConfig(fuse_rope_kvcache=True),
        ),
    )
    fusion_pass = RopeKVCacheFusionPass(vllm_config)

    assert fusion_pass.is_applicable_for_range(Range(1, 256))
    assert not fusion_pass.is_applicable_for_range(Range(257, 11650))
    assert not fusion_pass.is_applicable_for_range(Range(11651, 16384))


class QKRoPEKVCacheTestModel(torch.nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        attn_backend: AttentionBackendEnum,
        num_heads: int,
        num_kv_heads: int,
        head_size: int,
        is_neox: bool,
        dtype: torch.dtype,
        device: torch.device,
        prefix: str = "model.layers.0.self_attn.attn",
        rotary_dim: int | None = None,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        self.block_size = vllm_config.cache_config.block_size
        self.q_size = num_heads * head_size
        self.kv_size = num_kv_heads * head_size
        self.is_neox = is_neox
        self.dtype = dtype
        self.device = device
        self.layer_name = prefix

        self.rotary_emb = RotaryEmbedding(
            head_size,
            rotary_dim=rotary_dim or head_size,
            max_position_embeddings=4096,
            base=10000,
            is_neox_style=is_neox,
            dtype=self.dtype,
        )

        # Register layer metadata for the fusion pass via Attention.
        self.attn = Attention(
            num_heads=num_heads,
            head_size=head_size,
            scale=1.0 / head_size**0.5,
            num_kv_heads=num_kv_heads,
            cache_config=vllm_config.cache_config,
            quant_config=vllm_config.quant_config,
            prefix=prefix,
            attn_backend=attn_backend.get_class(),
        )
        self.attn_backend: type[AttentionBackend] = self.attn.get_attn_backend()
        assert not self.attn_backend.forward_includes_kv_cache_update, (
            f"Attention backend {self.attn_backend} does not support fuse_rope_kvcache."
        )
        self.attn._k_scale = self.attn._k_scale.to(device)
        self.attn._v_scale = self.attn._v_scale.to(device)

        kv_cache_dtype_str = vllm_config.cache_config.cache_dtype
        self.kv_cache_dtype = (
            FP8_DTYPE if kv_cache_dtype_str.startswith("fp8") else self.dtype
        )

        # Mirror the worker spec-collection loop: the backend publishes its
        # packing (e.g. ROCM_ATTN's separate K/V head groups).
        self.kv_cache_spec = self.attn_backend.customize_spec(
            AttentionSpec(
                block_size=self.block_size,
                num_kv_heads=self.num_kv_heads,
                head_size=self.head_size,
                dtype=self.kv_cache_dtype,
            )
        )

        # Initialize attn MetadataBuilder
        self.builder = self.attn_backend.get_builder_cls()(
            kv_cache_spec=self.kv_cache_spec,
            layer_names=[self.attn.layer_name],
            vllm_config=vllm_config,
            device=device,
        )

    def build_attn_metadata(self, batch_size: int) -> CommonAttentionMetadata:
        """Initialize attention metadata."""
        # Create common attn metadata
        batch_spec = BatchSpec(seq_lens=[1] * batch_size, query_lens=[1] * batch_size)
        common_attn_metadata = create_common_attn_metadata(
            batch_spec, self.block_size, self.device, arange_block_indices=True
        )

        max_blocks = (max(batch_spec.seq_lens) + self.block_size - 1) // self.block_size
        num_blocks = batch_size * max_blocks

        # A backend's preferred supported layout wins over the default, mirroring
        # selector-time resolution (e.g. ROCM_ATTN's head groups force LHBNC).
        layout = KVCacheLayout.LBNHC
        supported = self.attn_backend.supported_kv_cache_layouts()
        if supported:
            layout = supported[0]

        raw_tensor = torch.zeros(
            num_blocks * self.kv_cache_spec.page_size_bytes,
            dtype=torch.int8,
            device=self.device,
        )
        self.attn.kv_cache = dense_kv_cache_views(
            raw_tensor,
            self.kv_cache_spec,
            num_blocks,
            num_layers=1,
            layout=layout,
        )[0]

        # Build attn metadata
        attn_metadata = self.builder.build(
            common_prefix_len=0, common_attn_metadata=common_attn_metadata
        )

        return attn_metadata

    def forward(
        self, qkv: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Create copy so inplace ops do not modify the original tensors
        qkv = qkv.clone()
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)

        # Instead of a full forward pass, match only the KV cache update op here
        q = q.view(-1, self.num_heads, self.head_size)
        k = k.view(-1, self.num_kv_heads, self.head_size)
        v = v.view(-1, self.num_kv_heads, self.head_size)
        kv_cache_dummy_dep = torch.ops.vllm.unified_kv_cache_update(
            k, v, _encode_layer_name(self.layer_name)
        )
        return q, k, v, kv_cache_dummy_dep

    def ops_in_model_before(self) -> list[torch._ops.OpOverload]:
        ops = [torch.ops.vllm_ir.rotary_embedding.default]
        ops.append(torch.ops.vllm.unified_kv_cache_update.default)
        return ops

    def ops_in_model_after(self) -> list[torch._ops.OpOverload]:
        return [torch.ops.vllm.fused_rope_and_unified_kv_cache_update.default]


class QKRoPEKVCacheTransformersTestModel(QKRoPEKVCacheTestModel):
    """As the Transformers backend's Llama attention: HF's head views and
    `vllm_attention_forward`'s reshape sit between RoPE and the cache update."""

    def forward(
        self, qkv: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        qkv = qkv.clone()
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        hidden_shape = (1, qkv.shape[0], -1, self.head_size)
        q, k, v = (x.view(hidden_shape).transpose(1, 2) for x in (q, k, v))
        q, k, v = (x.transpose(1, 2).reshape(qkv.shape[0], -1) for x in (q, k, v))

        q = q.view(-1, self.num_heads, self.head_size)
        k = k.view(-1, self.num_kv_heads, self.head_size)
        v = v.view(-1, self.num_kv_heads, self.head_size)
        kv_cache_dummy_dep = torch.ops.vllm.unified_kv_cache_update(
            k, v, _encode_layer_name(self.layer_name)
        )
        return q, k, v, kv_cache_dummy_dep


class QKRoPEStaticQKVCacheTestModel(QKRoPEKVCacheTestModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.q_scale = torch.ones((), dtype=torch.float32, device=self.device)

    def forward(
        self, qkv: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Create copy so inplace ops do not modify the original tensors
        qkv = qkv.clone()
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)

        q_fp8 = torch.empty(q.shape, device=q.device, dtype=FP8_DTYPE)
        _, q_fp8 = auto_functionalized(
            torch.ops._C.static_scaled_fp8_quant.default,
            result=q_fp8,
            input=q,
            scale=self.q_scale,
            group_shape=(-1, -1),
        )
        q = q_fp8.view(-1, self.num_heads, self.head_size)
        k = k.view(-1, self.num_kv_heads, self.head_size)
        v = v.view(-1, self.num_kv_heads, self.head_size)
        kv_cache_dummy_dep = torch.ops.vllm.unified_kv_cache_update(
            k, v, _encode_layer_name(self.layer_name)
        )
        return q, k, v, kv_cache_dummy_dep

    def ops_in_model_before(self) -> list[torch._ops.OpOverload]:
        ops = [torch.ops.vllm_ir.rotary_embedding.default]
        ops.append(torch.ops.vllm.unified_kv_cache_update.default)
        return ops

    def ops_in_model_after(self) -> list[torch._ops.OpOverload]:
        return [torch.ops.vllm.fused_rope_and_unified_kv_cache_update.default]


class QKRoPEQuantFP8KVCacheTestModel(QKRoPEStaticQKVCacheTestModel):
    """Quantizes Q through QuantFP8 like Attention.query_quant, so the graph
    carries whichever static per-tensor quant op the platform dispatches to."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.query_quant = QuantFP8(static=True, group_shape=GroupShape.PER_TENSOR)

    def forward(
        self, qkv: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Create copy so inplace ops do not modify the original tensors
        qkv = qkv.clone()
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)

        q_fp8, _ = self.query_quant(q, self.q_scale)
        q = q_fp8.view(-1, self.num_heads, self.head_size)
        k = k.view(-1, self.num_kv_heads, self.head_size)
        v = v.view(-1, self.num_kv_heads, self.head_size)
        kv_cache_dummy_dep = torch.ops.vllm.unified_kv_cache_update(
            k, v, _encode_layer_name(self.layer_name)
        )
        return q, k, v, kv_cache_dummy_dep


@pytest.mark.parametrize(
    "attn_backend",
    [
        AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN,
        AttentionBackendEnum.TRITON_ATTN,
        AttentionBackendEnum.ROCM_ATTN,
        AttentionBackendEnum.ROCM_AITER_FA,
    ],
)
@pytest.mark.parametrize("enable_rope_custom_op", [True, False])
@pytest.mark.parametrize("enable_aiter_triton_rope", [True, False])
@pytest.mark.parametrize("num_heads", [64])
@pytest.mark.parametrize("num_kv_heads", [8])
@pytest.mark.parametrize("head_size", [64])
@pytest.mark.parametrize("block_size", [16])
@pytest.mark.parametrize("is_neox", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
# Fused RoPE+KV-cache kernels only rotate whole heads; partial rotary stays unfused.
@pytest.mark.parametrize("rotary_ratio", [1.0, 0.5])
@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
# ROCM_ATTN layers switched to the interleaved V cache (by the QK-norm fusion)
# must still get the same cache from the fused op as from the unfused write.
@pytest.mark.parametrize("interleaved_v", [False, True])
@pytest.mark.parametrize(
    "model_cls", [QKRoPEKVCacheTestModel, QKRoPEKVCacheTransformersTestModel]
)
@pytest.mark.skipif(
    not is_aiter_found_and_supported(),
    reason="Only test on ROCm with AITER installed and supported",
)
def test_rope_kvcache_fusion(
    model_cls: type[QKRoPEKVCacheTestModel],
    attn_backend: AttentionBackendEnum,
    enable_rope_custom_op: bool,
    enable_aiter_triton_rope: bool,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    block_size: int,
    is_neox: bool,
    dtype: torch.dtype,
    kv_cache_dtype: CacheDType,
    interleaved_v: bool,
    rotary_ratio: float,
    monkeypatch: pytest.MonkeyPatch,
):
    if interleaved_v and attn_backend != AttentionBackendEnum.ROCM_ATTN:
        pytest.skip("Only ROCM_ATTN has an interleaved V cache")
    if model_cls is QKRoPEKVCacheTransformersTestModel and (
        attn_backend != AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN
        or rotary_ratio < 1.0
    ):
        pytest.skip("The Transformers backend path is checked on one backend")
    torch.set_default_device("cuda")
    torch.set_default_dtype(dtype)
    torch.manual_seed(0)

    custom_ops: list[str] = []
    if enable_rope_custom_op:
        custom_ops.append("+rotary_embedding")

    vllm_config = VllmConfig(
        model_config=ModelConfig(dtype=dtype),
        cache_config=CacheConfig(
            block_size=block_size,
            cache_dtype=kv_cache_dtype,
        ),
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            custom_ops=custom_ops,
            pass_config=PassConfig(
                fuse_rope_kvcache=True,
                eliminate_noops=True,
            ),
        ),
    )

    rope_priority = ["aiter", "native"] if enable_aiter_triton_rope else ["native"]
    vllm_config.kernel_config.ir_op_priority.rotary_embedding = rope_priority

    with (
        vllm.config.set_current_vllm_config(vllm_config),
        monkeypatch.context() as m,
        vllm_config.kernel_config.ir_op_priority.set_priority(),
    ):
        m.setenv("VLLM_ROCM_USE_AITER", "1")
        m.setenv(
            "VLLM_ROCM_USE_AITER_TRITON_ROPE", "1" if enable_aiter_triton_rope else "0"
        )
        rocm_aiter_ops.refresh_env_variables()

        model = model_cls(
            vllm_config=vllm_config,
            attn_backend=attn_backend,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            is_neox=is_neox,
            dtype=dtype,
            device=torch.get_default_device(),
            rotary_dim=int(head_size * rotary_ratio),
        )
        if interleaved_v:
            model.attn.impl.set_interleaved_v_cache()

        fusion_pass = RopeKVCacheFusionPass(vllm_config)
        passes = [
            NoOpEliminationPass(vllm_config),
            SplitCoalescingPass(vllm_config),
            ScatterSplitReplacementPass(vllm_config),
            fusion_pass,
            PostCleanupPass(vllm_config),
        ]
        backend = TestBackend(*passes)

        T = 5

        qkv = torch.randn(
            T, num_heads * head_size + 2 * num_kv_heads * head_size, dtype=dtype
        )
        pos = torch.arange(T, dtype=torch.long)

        qkv_unfused = qkv.clone()
        pos_unfused = pos.clone()

        with set_forward_context(None, vllm_config):
            forward_context = get_forward_context()
            attn_metadata = model.build_attn_metadata(T)
            forward_context.slot_mapping = {
                model.layer_name: attn_metadata.slot_mapping
            }
            q_unfused, k_unfused, v_unfused, dummy = model(qkv_unfused, pos_unfused)
            attn_layer = forward_context.no_compile_layers[model.layer_name]
            kv_cache_unfused = attn_layer.kv_cache
        del dummy

        torch._dynamo.mark_dynamic(qkv, 0)
        torch._dynamo.mark_dynamic(pos, 0)
        with set_forward_context(None, vllm_config):
            model_fused = torch.compile(model, backend=backend)
            forward_context = get_forward_context()
            attn_metadata = model_fused.build_attn_metadata(T)
            forward_context.slot_mapping = {
                model.layer_name: attn_metadata.slot_mapping
            }
            q_fused, k_fused, v_fused, dummy = model_fused(qkv, pos)
            attn_layer = forward_context.no_compile_layers[model.layer_name]
            kv_cache_fused = attn_layer.kv_cache
        del dummy

        if rotary_ratio < 1.0:
            assert fusion_pass.matched_count == 0
        else:
            assert fusion_pass.matched_count == 1
            backend.check_before_ops(model.ops_in_model_before())
            backend.check_after_ops(model.ops_in_model_after())

        if dtype == torch.float16:
            ATOL, RTOL = (2e-3, 2e-3)
        else:
            ATOL, RTOL = (1e-2, 1e-2)

        torch.testing.assert_close(q_unfused, q_fused, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(k_unfused, k_fused, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(v_unfused, v_fused, atol=ATOL, rtol=RTOL)
        # Cannot compare fp8_* directly here, cast to model dtype instead
        # TODO(charlifu): switch back to ATOL, RTOL after aiter fix is merged.
        torch.testing.assert_close(
            kv_cache_unfused.to(dtype),
            kv_cache_fused.to(dtype),
            atol=1e-1,
            rtol=1e-1,
        )


@pytest.mark.parametrize(
    "attn_backend",
    [AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN],
)
@pytest.mark.parametrize("enable_rope_custom_op", [True, False])
@pytest.mark.parametrize("enable_aiter_triton_rope", [True, False])
@pytest.mark.parametrize("num_heads", [64])
@pytest.mark.parametrize("num_kv_heads", [8])
@pytest.mark.parametrize("head_size", [64])
@pytest.mark.parametrize("block_size", [16])
@pytest.mark.parametrize("is_neox", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
@pytest.mark.parametrize("use_quant_fp8", [False, True])
@pytest.mark.skipif(
    not is_aiter_found_and_supported(),
    reason="Only test on ROCm with AITER installed and supported",
)
@pytest.mark.skipif(
    not hasattr(torch.ops._C, "static_scaled_fp8_quant"),
    reason="static fp8 quant op not available on this build",
)
def test_rope_static_qquant_kvcache_fusion(
    attn_backend: AttentionBackendEnum,
    enable_rope_custom_op: bool,
    enable_aiter_triton_rope: bool,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    block_size: int,
    is_neox: bool,
    dtype: torch.dtype,
    kv_cache_dtype: CacheDType,
    use_quant_fp8: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    torch.set_default_device("cuda")
    torch.set_default_dtype(dtype)
    torch.manual_seed(0)

    custom_ops: list[str] = []
    if enable_rope_custom_op:
        custom_ops.append("+rotary_embedding")
    if use_quant_fp8:
        custom_ops.append("+quant_fp8")

    vllm_config = VllmConfig(
        model_config=ModelConfig(dtype=dtype),
        cache_config=CacheConfig(
            block_size=block_size,
            cache_dtype=kv_cache_dtype,
        ),
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            custom_ops=custom_ops,
            pass_config=PassConfig(
                fuse_rope_kvcache=True,
                eliminate_noops=True,
            ),
        ),
    )

    rope_priority = ["aiter", "native"] if enable_aiter_triton_rope else ["native"]
    vllm_config.kernel_config.ir_op_priority.rotary_embedding = rope_priority

    with (
        vllm.config.set_current_vllm_config(vllm_config),
        monkeypatch.context() as m,
        vllm_config.kernel_config.ir_op_priority.set_priority(),
    ):
        m.setenv("VLLM_ROCM_USE_AITER", "1")
        m.setenv(
            "VLLM_ROCM_USE_AITER_TRITON_ROPE", "1" if enable_aiter_triton_rope else "0"
        )
        rocm_aiter_ops.refresh_env_variables()

        model_cls = (
            QKRoPEQuantFP8KVCacheTestModel
            if use_quant_fp8
            else QKRoPEStaticQKVCacheTestModel
        )
        model = model_cls(
            vllm_config=vllm_config,
            attn_backend=attn_backend,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            is_neox=is_neox,
            dtype=dtype,
            device=torch.get_default_device(),
        )

        fusion_pass = RopeKVCacheFusionPass(vllm_config)
        passes = [
            NoOpEliminationPass(vllm_config),
            SplitCoalescingPass(vllm_config),
            ScatterSplitReplacementPass(vllm_config),
            fusion_pass,
            PostCleanupPass(vllm_config),
        ]
        backend = TestBackend(*passes)

        T = 5
        qkv = torch.randn(
            T, num_heads * head_size + 2 * num_kv_heads * head_size, dtype=dtype
        )
        pos = torch.arange(T, dtype=torch.long)

        qkv_unfused = qkv.clone()
        pos_unfused = pos.clone()

        with set_forward_context(None, vllm_config):
            forward_context = get_forward_context()
            attn_metadata = model.build_attn_metadata(T)
            forward_context.slot_mapping = {
                model.layer_name: attn_metadata.slot_mapping
            }
            q_unfused, k_unfused, v_unfused, dummy = model(qkv_unfused, pos_unfused)
            attn_layer = forward_context.no_compile_layers[model.layer_name]
            kv_cache_unfused = attn_layer.kv_cache
        del dummy

        torch._dynamo.mark_dynamic(qkv, 0)
        torch._dynamo.mark_dynamic(pos, 0)
        with set_forward_context(None, vllm_config):
            model_fused = torch.compile(model, backend=backend)
            forward_context = get_forward_context()
            attn_metadata = model_fused.build_attn_metadata(T)
            forward_context.slot_mapping = {
                model.layer_name: attn_metadata.slot_mapping
            }
            q_fused, k_fused, v_fused, dummy = model_fused(qkv, pos)
            attn_layer = forward_context.no_compile_layers[model.layer_name]
            kv_cache_fused = attn_layer.kv_cache
        del dummy

        assert fusion_pass.matched_count == 1
        backend.check_before_ops(model.ops_in_model_before())
        backend.check_after_ops(model.ops_in_model_after())
        # QuantFP8 sends the contiguous Q from the functional RoPE op to AITER.
        q_quant_op = (
            rocm_aiter_ops.get_per_tensor_quant_op()
            if use_quant_fp8
            else torch.ops._C.static_scaled_fp8_quant.default
        )
        static_quant_pre = backend.op_count(q_quant_op, before=True)
        static_quant_post = backend.op_count(q_quant_op)
        assert static_quant_pre > 0
        # The replacement still emits static quant, so count is expected to
        # remain non-zero after fusion.
        assert static_quant_post > 0

        # Negative control: without the static-Q pattern, the generic RoPE+KV
        # pattern cannot match this rope -> static-quant -> kv graph, so the
        # fusion above is attributable solely to RopeStaticQQuantKVCachePattern.
        # This is a structural property independent of the rope/dtype/neox axes,
        # so run the (extra compile) check only once on a representative combo.
        if is_neox and enable_aiter_triton_rope and kv_cache_dtype == "auto":
            m.setattr(
                rope_kvcache_fusion,
                "_supports_static_q_fp8_quant_fusion",
                lambda: False,
            )
            generic_pass = RopeKVCacheFusionPass(vllm_config)
            generic_backend = TestBackend(
                NoOpEliminationPass(vllm_config),
                SplitCoalescingPass(vllm_config),
                ScatterSplitReplacementPass(vllm_config),
                generic_pass,
                PostCleanupPass(vllm_config),
            )
            # Reset dynamo so the model is recompiled through generic_backend
            # instead of reusing the cached compilation from above.
            torch._dynamo.reset()
            with set_forward_context(None, vllm_config):
                model_generic = torch.compile(model, backend=generic_backend)
                forward_context = get_forward_context()
                attn_metadata = model_generic.build_attn_metadata(T)
                forward_context.slot_mapping = {
                    model.layer_name: attn_metadata.slot_mapping
                }
                model_generic(qkv, pos)
            # op_count reads the post-pass graph, so it also confirms the pass ran
            # (a no-op pass would raise instead of silently passing on count 0).
            assert generic_pass.matched_count == 0
            assert (
                generic_backend.op_count(
                    torch.ops.vllm.fused_rope_and_unified_kv_cache_update.default
                )
                == 0
            )

        if dtype == torch.float16:
            ATOL, RTOL = (2e-3, 2e-3)
        else:
            ATOL, RTOL = (1e-2, 1e-2)

        # TODO(charlifu): switch back to ATOL, RTOL after aiter fix is merged.
        torch.testing.assert_close(
            q_unfused.to(torch.float32),
            q_fused.to(torch.float32),
            atol=1e-1,
            rtol=1e-1,
        )
        torch.testing.assert_close(k_unfused, k_fused, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(v_unfused, v_fused, atol=ATOL, rtol=RTOL)
        # TODO(charlifu): switch back to ATOL, RTOL after aiter fix is merged.
        torch.testing.assert_close(
            kv_cache_unfused.to(dtype),
            kv_cache_fused.to(dtype),
            atol=1e-1,
            rtol=1e-1,
        )
