# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import contextlib
import os

import pytest
import torch

import vllm.compilation.passes.fusion.qk_norm_rope_kvcache_fusion as fusion_module
import vllm.config
from tests.compile.backend import TestBackend
from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    dense_kv_cache_views,
)
from vllm._aiter_ops import (
    IS_AITER_FOUND,
    is_aiter_found_and_supported,
    rocm_aiter_ops,
)
from vllm.compilation.passes.fusion.matcher_utils import MROPE_OP
from vllm.compilation.passes.fusion.muse_glimmer_qk_rope_cache_fusion import (
    MuseGlimmerQkRopeCacheFusionPass,
)
from vllm.compilation.passes.fusion.qk_norm_rope_kvcache_fusion import (
    QkNormRopeKvCacheFusionPass,
)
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
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.model_executor.layers.attention import Attention, EncoderOnlyAttention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.quantization.quark.quark import QuarkConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding
from vllm.platforms import current_platform
from vllm.utils.torch_utils import _USE_LAYERNAME, _encode_layer_name
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionType,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayout

if not is_aiter_found_and_supported():
    pytest.skip(
        "ROCm with supported AITER is required",
        allow_module_level=True,
    )

FP8_DTYPE = current_platform.fp8_dtype()


class QKNormRoPEKVCacheTestModel(torch.nn.Module):
    """Minimal model that reproduces the QK-norm + RoPE + KV cache update
    pattern matched by QkNormRopeKvCacheFusionPass:

        q, k, v = split(qkv)
        q = rms_norm(q.view(heads, dim), q_weight).view(flat)
        k = rms_norm(k.view(heads, dim), k_weight).view(flat)
        q, k = rotary_emb(positions, q, k)
        q = q.view(num_heads, head_dim)
        k = k.view(num_kv_heads, head_dim)
        v = v.view(num_kv_heads, head_dim)
        dummy = unified_kv_cache_update(k, v, layer_name)
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        attn_backend: AttentionBackendEnum,
        num_heads: int,
        num_kv_heads: int,
        head_size: int,
        is_neox: bool,
        rms_norm_eps: float,
        dtype: torch.dtype,
        device: torch.device,
        rotary_dim: int | None = None,
        prefix: str = "model.layers.0.self_attn.attn",
        expected_query_quant_group_shape: GroupShape | None = None,
        has_v_norm: bool = False,
        attn_type: str = AttentionType.DECODER,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        self.rotary_dim = rotary_dim if rotary_dim is not None else head_size
        self.block_size = vllm_config.cache_config.block_size
        self.q_size = num_heads * head_size
        self.kv_size = num_kv_heads * head_size
        self.is_neox = is_neox
        self.dtype = dtype
        self.device = device
        self.layer_name = prefix

        self.q_norm = RMSNorm(head_size, eps=rms_norm_eps)
        self.k_norm = RMSNorm(head_size, eps=rms_norm_eps)
        # Gemma4 applies a weightless V-norm on every attention layer.
        self.v_norm = (
            RMSNorm(head_size, eps=rms_norm_eps, has_weight=False)
            if has_v_norm
            else None
        )

        self.rotary_emb = RotaryEmbedding(
            head_size,
            rotary_dim=self.rotary_dim,
            max_position_embeddings=4096,
            base=10000,
            is_neox_style=is_neox,
            dtype=self.dtype,
        )

        attention_cls = (
            EncoderOnlyAttention
            if attn_type == AttentionType.ENCODER_ONLY
            else Attention
        )
        self.attn = attention_cls(
            num_heads=num_heads,
            head_size=head_size,
            scale=1.0 / head_size**0.5,
            num_kv_heads=num_kv_heads,
            cache_config=vllm_config.cache_config,
            quant_config=vllm_config.quant_config,
            prefix=prefix,
            attn_backend=attn_backend.get_class(),
            attn_type=attn_type,
        )
        self.attn_backend: type[AttentionBackend] = self.attn.get_attn_backend()
        if expected_query_quant_group_shape is not None:
            assert self.attn.query_quant is not None
            assert self.attn.query_quant.group_shape == expected_query_quant_group_shape
        assert not self.attn_backend.forward_includes_kv_cache_update, (
            f"Attention backend {self.attn_backend} does not support "
            "fuse_qk_norm_rope_kvcache."
        )
        kv_cache_dtype_str = vllm_config.cache_config.cache_dtype
        self.kv_cache_dtype = (
            FP8_DTYPE if kv_cache_dtype_str.startswith("fp8") else self.dtype
        )

        if self.kv_cache_dtype != self.dtype:
            # Non-unit scales so the fused and unfused writers must agree on them.
            self.attn._k_scale = torch.tensor(0.5, dtype=torch.float32, device=device)
            self.attn._v_scale = torch.tensor(0.25, dtype=torch.float32, device=device)
            self.attn._k_scale_cpu = torch.tensor(
                0.5, dtype=torch.float32, device="cpu"
            )
            self.attn._v_scale_cpu = torch.tensor(
                0.25, dtype=torch.float32, device="cpu"
            )
            self.attn._k_scale_float = 0.5
            self.attn._v_scale_float = 0.25
            if self.attn.query_quant is not None:
                self.attn._q_scale = torch.tensor(
                    0.5, dtype=torch.float32, device=device
                )
        else:
            self.attn._k_scale = self.attn._k_scale.to(device)
            self.attn._v_scale = self.attn._v_scale.to(device)

        # Mirror the worker spec-collection loop: the backend publishes the
        # packing it needs.
        self.kv_cache_spec = self.attn.attn_backend.customize_spec(
            AttentionSpec(
                block_size=self.block_size,
                num_kv_heads=self.num_kv_heads,
                head_size=head_size,
                dtype=self.kv_cache_dtype,
            )
        )
        self.builder = self.attn.attn_backend.get_builder_cls()(
            kv_cache_spec=self.kv_cache_spec,
            layer_names=[self.attn.layer_name],
            vllm_config=vllm_config,
            device=device,
        )

    def build_attn_metadata(
        self, batch_size: int, layout: KVCacheLayout
    ) -> CommonAttentionMetadata:
        batch_spec = BatchSpec(seq_lens=[1] * batch_size, query_lens=[1] * batch_size)
        common_attn_metadata = create_common_attn_metadata(
            batch_spec, self.block_size, self.device, arange_block_indices=True
        )

        max_blocks = (max(batch_spec.seq_lens) + self.block_size - 1) // self.block_size
        num_blocks = batch_size * max_blocks

        raw_tensor = torch.zeros(
            num_blocks * self.kv_cache_spec.page_size_bytes,
            dtype=torch.int8,
            device=self.device,
        )
        kv_cache = dense_kv_cache_views(
            raw_tensor,
            self.kv_cache_spec,
            num_blocks,
            num_layers=1,
            layout=layout,
        )[0]

        # Store as a bare tensor (not wrapped in a list) to match production
        # `bind_kv_cache` behavior.  `get_attention_context` returns this
        # attribute directly to the fused/unfused `do_kv_cache_update` impls,
        # which call `kv_cache.unbind(0)` and therefore require a tensor.
        self.attn.kv_cache = kv_cache

        self.builder.build(
            common_prefix_len=0, common_attn_metadata=common_attn_metadata
        )

        return common_attn_metadata

    def forward(
        self, qkv: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        qkv = qkv.clone()
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        # QK-norm: RMSNorm on per-head Q and K
        q = q.view(-1, self.num_heads, self.head_size)
        q = self.q_norm(q)
        q = q.view(-1, self.q_size)

        k = k.view(-1, self.num_kv_heads, self.head_size)
        k = self.k_norm(k)
        k = k.view(-1, self.kv_size)

        # RoPE
        q, k = self.rotary_emb(positions, q, k)

        # Mirror Attention.forward: quant-query impls consume an fp8 q.
        if (
            self.kv_cache_dtype != self.dtype
            and self.attn.impl.supports_quant_query_input
        ):
            assert self.attn.query_quant is not None
            q, _ = self.attn.query_quant(q, self.attn._q_scale)

        # Final views + KV cache update
        q = q.view(-1, self.num_heads, self.head_size)
        k = k.view(-1, self.num_kv_heads, self.head_size)
        v = v.view(-1, self.num_kv_heads, self.head_size)
        if self.v_norm is not None:
            v = self.v_norm(v)
        kv_cache_dummy_dep = torch.ops.vllm.unified_kv_cache_update(
            k, v, _encode_layer_name(self.layer_name)
        )
        return q, k, v, kv_cache_dummy_dep

    def ops_in_model_before(self) -> list[torch._ops.OpOverload]:
        ops = [torch.ops.vllm_ir.rotary_embedding.default]
        ops.append(torch.ops.vllm.unified_kv_cache_update.default)
        return ops

    def ops_in_model_after(self) -> list[torch._ops.OpOverload]:
        return [torch.ops.vllm.fused_qk_norm_rope_and_unified_kv_cache_update.default]


class QKNormRoPEVNormKVCacheTestModel(QKNormRoPEKVCacheTestModel):
    """Gemma4-style layer: weightless V-norm, normed V feeds only attention."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs, has_v_norm=True)

    def forward(
        self, qkv: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q, k, v, kv_cache_dummy_dep = super().forward(qkv, positions)
        output = torch.empty(
            q.shape[0],
            self.num_heads * self.head_size,
            device=q.device,
            dtype=self.dtype,
        )
        torch.ops.vllm.unified_attention_with_output(
            q,
            k,
            v,
            output,
            _encode_layer_name(self.layer_name),
            kv_cache_dummy_dep=kv_cache_dummy_dep,
        )
        # The fused graph keeps un-normed V, so return the attention output
        # (which reads normed V from the cache) in V's place.
        return q, k, output, kv_cache_dummy_dep

    def ops_in_model_before(self) -> list[torch._ops.OpOverload]:
        return [*super().ops_in_model_before(), torch.ops.vllm_ir.rms_norm.default]


class QKNormMRoPEKVCacheTestModel(QKNormRoPEKVCacheTestModel):
    def __init__(
        self,
        *,
        mrope_section: tuple[int, int, int],
        mrope_interleaved: bool,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.rotary_emb = MRotaryEmbedding(
            self.head_size,
            rotary_dim=self.rotary_dim,
            max_position_embeddings=4096,
            base=10000,
            is_neox_style=self.is_neox,
            dtype=self.dtype,
            mrope_section=list(mrope_section),
            mrope_interleaved=mrope_interleaved,
        )

    def forward(
        self, qkv: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q, k, v, kv_cache_dummy_dep = super().forward(qkv, positions)
        output = torch.empty(
            q.shape[0],
            self.num_heads * self.head_size,
            device=q.device,
            dtype=self.dtype,
        )
        torch.ops.vllm.unified_attention_with_output(
            q,
            k,
            v,
            output,
            _encode_layer_name(self.layer_name),
            kv_cache_dummy_dep=kv_cache_dummy_dep,
        )
        # Production decoder attention consumes K from the cache rather than
        # its direct K argument. Returning `output` keeps that production user
        # in the graph without exposing K to an unsupported consumer.
        return q, output, v, kv_cache_dummy_dep

    def ops_in_model_before(self) -> list[torch._ops.OpOverload]:
        return [MROPE_OP, torch.ops.vllm.unified_kv_cache_update.default]

    def ops_in_model_after(self) -> list[torch._ops.OpOverload]:
        return [torch.ops.vllm.fused_qk_norm_mrope_and_unified_kv_cache_update.default]


class QKNormMRoPEObservableKTestModel(QKNormMRoPEKVCacheTestModel):
    def forward(
        self, qkv: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return QKNormRoPEKVCacheTestModel.forward(self, qkv, positions)


class MuseQKNormRoPEKVCacheTestModel(QKNormRoPEKVCacheTestModel):
    q_scale = 3.875

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.qk_norm = RMSNorm(
            self.head_size, eps=self.q_norm.variance_epsilon, has_weight=False
        )

    def forward(
        self, qkv: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.reshape(-1, self.head_size)
        q = self.qk_norm(q).reshape(-1, self.q_size) * self.q_scale
        k = k.reshape(-1, self.head_size)
        k = self.qk_norm(k).reshape(-1, self.kv_size)
        q = q.to(v.dtype)
        k = k.to(v.dtype)
        q, k = self.rotary_emb(positions, q, k)
        q = q.view(-1, self.num_heads, self.head_size)
        k = k.view(-1, self.num_kv_heads, self.head_size)
        v = v.view(-1, self.num_kv_heads, self.head_size)
        dummy = torch.ops.vllm.unified_kv_cache_update(
            k, v, _encode_layer_name(self.layer_name)
        )
        return q, k, v, dummy


@pytest.mark.parametrize("num_tokens", [5, 512])
def test_muse_qk_norm_rope_cache_fuses_all_token_counts(
    num_tokens: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(0)
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_TRITON_ROPE", "0")
    monkeypatch.setenv("VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT", "0")
    rocm_aiter_ops.refresh_env_variables()

    device = torch.device(os.environ.get("VLLM_TEST_CUDA_DEVICE", "cuda"))
    vllm_config = VllmConfig(
        model_config=ModelConfig(
            model=os.environ.get("VLLM_TEST_MODEL", "Qwen/Qwen3-0.6B"),
            dtype=torch.bfloat16,
        ),
        cache_config=CacheConfig(block_size=16, cache_dtype="auto"),
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            custom_ops=["+rotary_embedding"],
            use_inductor_graph_partition=True,
        ),
    )
    text_config = vllm_config.model_config.hf_text_config
    text_config.head_dim = 128
    text_config.layer_rope_theta = [10000.0]
    text_config.rms_norm_eps = 1e-6
    text_config.qk_scale_factor = MuseQKNormRoPEKVCacheTestModel.q_scale
    with vllm.config.set_current_vllm_config(vllm_config):
        model = MuseQKNormRoPEKVCacheTestModel(
            vllm_config=vllm_config,
            attn_backend=AttentionBackendEnum.ROCM_AITER_FA,
            num_heads=32,
            num_kv_heads=8,
            head_size=128,
            is_neox=True,
            rms_norm_eps=1e-6,
            dtype=torch.bfloat16,
            device=device,
        ).to(device)
        fusion_pass = MuseGlimmerQkRopeCacheFusionPass(vllm_config)
        backend = TestBackend(
            NoOpEliminationPass(vllm_config),
            SplitCoalescingPass(vllm_config),
            ScatterSplitReplacementPass(vllm_config),
            fusion_pass,
            PostCleanupPass(vllm_config),
        )
        qkv = torch.randn(
            num_tokens,
            model.q_size + 2 * model.kv_size,
            device=device,
            dtype=torch.bfloat16,
        )
        positions = torch.arange(num_tokens, device=device)

        with set_forward_context(None, vllm_config):
            context = get_forward_context()
            common = model.build_attn_metadata(num_tokens, KVCacheLayout.LBHNC)
            context.slot_mapping = {model.layer_name: common.slot_mapping}
            expected = model(qkv, positions)
            expected_cache = model.attn.kv_cache.clone()

        torch._dynamo.mark_dynamic(qkv, 0)
        torch._dynamo.mark_dynamic(positions, 0)
        with set_forward_context(None, vllm_config):
            context = get_forward_context()
            common = model.build_attn_metadata(num_tokens, KVCacheLayout.LBHNC)
            context.slot_mapping = {model.layer_name: common.slot_mapping}
            actual = torch.compile(model, backend=backend)(qkv, positions)
            actual_cache = model.attn.kv_cache.clone()

        assert fusion_pass.matched_count == 1
        backend.check_before_ops([torch.ops.vllm.unified_kv_cache_update.default])
        backend.check_after_ops([torch.ops.vllm.fused_muse_qk_rope_cache.default])
        for expected_tensor, actual_tensor in zip(expected[:3], actual[:3]):
            torch.testing.assert_close(
                expected_tensor, actual_tensor, atol=4e-2, rtol=2e-2
            )
        torch.testing.assert_close(expected_cache, actual_cache, atol=4e-2, rtol=2e-2)


def _run_qk_norm_rope_kvcache_fusion_test(
    *,
    attn_backend: AttentionBackendEnum,
    enable_aiter_triton_rope: bool,
    num_tokens: int,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    rotary_dim: int,
    block_size: int,
    is_neox: bool,
    use_shuffle_kv_layout: str,
    kv_layout: KVCacheLayout,
    dtype: torch.dtype,
    kv_cache_dtype: CacheDType,
    rms_norm_eps: float,
    custom_op: str,
    monkeypatch: pytest.MonkeyPatch,
    mrope_section: tuple[int, int, int] | None = None,
    mrope_interleaved: bool = False,
    observe_mrope_k: bool = False,
    has_v_norm: bool = False,
    observe_v_norm: bool = False,
    extra_layer_shape: tuple[int, int, int] | None = None,
    extra_layer_backend: AttentionBackendEnum | None = None,
    attn_type: str = AttentionType.DECODER,
    expect_fusion: bool = True,
    use_quark_scalar_query_scale: bool = False,
) -> None:
    device = os.environ.get("VLLM_TEST_CUDA_DEVICE", "cuda")
    torch.set_default_device(device)
    torch.set_default_dtype(dtype)
    torch.manual_seed(0)

    # Set AITER toggles before VllmConfig initialization enables env caching.
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_LINEAR", "1")
    rocm_aiter_ops.refresh_env_variables()

    vllm_config = VllmConfig(
        model_config=ModelConfig(dtype=dtype),
        cache_config=CacheConfig(
            block_size=block_size,
            cache_dtype=kv_cache_dtype,
        ),
        quant_config=(
            QuarkConfig(quant_config={"exclude": []})
            if use_quark_scalar_query_scale
            else None
        ),
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            custom_ops=[custom_op],
            pass_config=PassConfig(
                fuse_qk_norm_rope_kvcache=True,
                eliminate_noops=True,
            ),
        ),
    )

    with (
        vllm.config.set_current_vllm_config(vllm_config),
        monkeypatch.context() as m,
        contextlib.ExitStack() as stack,
    ):
        m.setenv("VLLM_ROCM_USE_AITER", "1")
        m.setenv("VLLM_ROCM_USE_AITER_LINEAR", "1")
        m.setenv(
            "VLLM_ROCM_USE_AITER_TRITON_ROPE",
            "1" if enable_aiter_triton_rope else "0",
        )
        m.setenv("VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT", use_shuffle_kv_layout)
        rocm_aiter_ops.refresh_env_variables()
        # Unfused reference uses the same RoPE kernel as a real run.
        stack.enter_context(
            current_platform.get_default_ir_op_priority(vllm_config).set_priority()
        )

        expected_query_quant_group_shape = None
        if use_quark_scalar_query_scale:
            expected_query_quant_group_shape = (
                GroupShape(-1, num_heads * head_size)
                if num_kv_heads == 1
                else GroupShape.PER_TENSOR
            )

        model_kwargs = {
            "vllm_config": vllm_config,
            "attn_backend": attn_backend,
            "num_heads": num_heads,
            "num_kv_heads": num_kv_heads,
            "head_size": head_size,
            "rotary_dim": rotary_dim,
            "is_neox": is_neox,
            "rms_norm_eps": rms_norm_eps,
            "dtype": dtype,
            "device": torch.get_default_device(),
            "expected_query_quant_group_shape": expected_query_quant_group_shape,
            "attn_type": attn_type,
        }
        if extra_layer_shape is not None:
            # Create the additional layer first so its patterns register first.
            extra_heads, extra_kv_heads, extra_head_size = extra_layer_shape
            QKNormRoPEKVCacheTestModel(
                **{
                    **model_kwargs,
                    "num_heads": extra_heads,
                    "num_kv_heads": extra_kv_heads,
                    "head_size": extra_head_size,
                    "rotary_dim": extra_head_size,
                    "has_v_norm": has_v_norm,
                    "attn_backend": extra_layer_backend or attn_backend,
                }
            )
            model_kwargs["prefix"] = "model.layers.1.self_attn.attn"
        if mrope_section is None:
            if has_v_norm and not observe_v_norm:
                model = QKNormRoPEVNormKVCacheTestModel(**model_kwargs)
            else:
                model = QKNormRoPEKVCacheTestModel(
                    **model_kwargs, has_v_norm=has_v_norm
                )
        else:
            alternate_section = (8, 8, 8)
            m.setattr(
                fusion_module,
                "_discover_mrope_configs",
                lambda _: (
                    (mrope_section, mrope_interleaved),
                    (alternate_section, not mrope_interleaved),
                ),
            )
            model_cls = (
                QKNormMRoPEObservableKTestModel
                if observe_mrope_k
                else QKNormMRoPEKVCacheTestModel
            )
            model = model_cls(
                **model_kwargs,
                mrope_section=mrope_section,
                mrope_interleaved=mrope_interleaved,
            )

        fusion_pass = QkNormRopeKvCacheFusionPass(vllm_config)
        passes = [
            NoOpEliminationPass(vllm_config),
            SplitCoalescingPass(vllm_config),
            ScatterSplitReplacementPass(vllm_config),
            fusion_pass,
            PostCleanupPass(vllm_config),
        ]
        backend = TestBackend(*passes)

        qkv = torch.randn(
            num_tokens,
            num_heads * head_size + 2 * num_kv_heads * head_size,
            dtype=dtype,
        )
        if mrope_section is None:
            pos = torch.arange(num_tokens, dtype=torch.long)
        else:
            # Real Qwen-VL position IDs can be a strided [3, N] view.
            pos = torch.randint(0, 4096, (3, 2 * num_tokens), dtype=torch.long)[:, ::2]
            assert not pos.is_contiguous()

        qkv_unfused = qkv.clone()
        pos_unfused = pos.clone()

        # Run unfused (eager) forward
        with set_forward_context(None, vllm_config):
            forward_context = get_forward_context()
            common = model.build_attn_metadata(num_tokens, kv_layout)
            forward_context.slot_mapping = (
                {}
                if attn_type == AttentionType.ENCODER_ONLY
                else {model.layer_name: common.slot_mapping}
            )
            q_unfused, k_unfused, v_unfused, dummy = model(qkv_unfused, pos_unfused)
            attn_layer = forward_context.no_compile_layers[model.layer_name]
            kv_cache_unfused = attn_layer.kv_cache
        del dummy

        # Run fused (compiled) forward
        torch._dynamo.mark_dynamic(qkv, 0)
        torch._dynamo.mark_dynamic(pos, 0 if mrope_section is None else 1)
        with set_forward_context(None, vllm_config):
            model_fused = torch.compile(model, backend=backend)
            forward_context = get_forward_context()
            common = model_fused.build_attn_metadata(num_tokens, kv_layout)
            forward_context.slot_mapping = (
                {}
                if attn_type == AttentionType.ENCODER_ONLY
                else {model.layer_name: common.slot_mapping}
            )
            q_fused, k_fused, v_fused, dummy = model_fused(qkv, pos)
            attn_layer = forward_context.no_compile_layers[model.layer_name]
            kv_cache_fused = attn_layer.kv_cache
        del dummy

        assert fusion_pass.matched_count == int(expect_fusion)

        if expect_fusion:
            backend.check_before_ops(model.ops_in_model_before())
            backend.check_after_ops(model.ops_in_model_after())
        else:
            for op in model.ops_in_model_before():
                assert backend.op_count(op, before=True) > 0
                assert backend.op_count(op) > 0

        if q_fused.dtype == FP8_DTYPE:
            # Only the one-local-KV-head quark scale takes the static quant op.
            expected_quant_op = (
                torch.ops._C.static_scaled_fp8_quant.default
                if use_quark_scalar_query_scale and num_kv_heads == 1
                else torch.ops.vllm.rocm_aiter_per_tensor_quant.default
            )
            assert backend.op_count(expected_quant_op, before=True) > 0
            # The plain-RoPE kernel writes the fp8 query itself (q_out_fp8);
            # MRoPE keeps the separate quant op.
            if mrope_section is None:
                assert backend.op_count(expected_quant_op) == 0
            else:
                assert backend.op_count(expected_quant_op) > 0

        # Sweep-backed (18.2k pts, PR #42749): native-rope ref worst 7.7e-3 -> 1e-2;
        # AITER-triton-rope ref is itself approximate (plateau 1.28e-2) -> 2e-2.
        ATOL, RTOL = (
            (2e-2, 2e-2)
            if enable_aiter_triton_rope or mrope_section is not None
            else (1e-2, 1e-2)
        )
        is_fp8_cache = model.kv_cache_dtype != dtype

        if q_fused.dtype == FP8_DTYPE:
            # Quant-query path: both q are fp8; compare dequant within 1 fp8 ULP.
            torch.testing.assert_close(
                q_unfused.float(), q_fused.float(), atol=1.25e-1, rtol=1.25e-1
            )
        else:
            torch.testing.assert_close(q_unfused, q_fused, atol=ATOL, rtol=RTOL)

        # Fused and unfused arithmetic can straddle an FP8 rounding boundary.
        # Allow one E4M3 quantization step while still comparing every block.
        if is_fp8_cache:
            cache_atol = cache_rtol = 1.25e-1
        else:
            cache_atol, cache_rtol = ATOL, RTOL

        # FA and ROCM_ATTN prefill consume the fused k_out directly; it is the
        # pre-quant K, like the unfused path. Unified reads K from the cache and
        # asks the kernel not to write k_out.
        if attn_backend != AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN:
            torch.testing.assert_close(k_unfused, k_fused, atol=ATOL, rtol=RTOL)

        if has_v_norm and not observe_v_norm:
            # V's slot holds the attention output, which reads normed V from
            # the cache (decode: each token attends only to itself).
            torch.testing.assert_close(
                v_unfused, v_fused, atol=cache_atol, rtol=cache_rtol
            )
        else:
            # Bit exact since no processing had been done on v for both paths.
            torch.testing.assert_close(v_unfused, v_fused, atol=0.0, rtol=0.0)

        # Whole cache, so the interleaved V write (ROCM_ATTN kv_cache[1]) is checked.
        torch.testing.assert_close(
            kv_cache_unfused.float(),
            kv_cache_fused.float(),
            atol=cache_atol,
            rtol=cache_rtol,
        )


_FUSION_CONFIGS = [
    # Full rotary, both neox styles (the original coverage).
    pytest.param(64, 8, 64, 64, True, id="full-neox"),
    pytest.param(64, 8, 64, 64, False, id="full-non_neox"),
    # GLM-4.5/4.6/4.7 (glm4_moe.py:275 partial_rotary_factor=0.5, neox-style)
    pytest.param(32, 8, 128, 64, True, id="glm4_moe"),
    # GLM-4 dense (glm4.py:97,124 partial_rotary_factor=0.5, non-neox)
    pytest.param(32, 2, 128, 64, False, id="glm4_dense"),
    # Moondream3-style small head (head_size=64, rotary_dim=32)
    pytest.param(16, 2, 64, 32, True, id="partial_small_head"),
]

_BACKEND_LAYOUTS = [
    # ROCM_ATTN always writes the shuffled, interleaved-V layout and needs each
    # K/V side contiguous per block, so head-major only.
    pytest.param(
        AttentionBackendEnum.ROCM_ATTN,
        "0",
        KVCacheLayout.LBHNC,
        id="rocm_attn",
    ),
    # Unified never reads the shuffle env; its strided views take any layout.
    pytest.param(
        AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN,
        "0",
        KVCacheLayout.LBHNC,
        id="unified-head_major",
    ),
    pytest.param(
        AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN,
        "0",
        KVCacheLayout.LBNHC,
        id="unified-token_major",
    ),
    # FA takes any layout unshuffled; its shuffle writer needs each K/V side
    # contiguous per block, so head-major only.
    pytest.param(
        AttentionBackendEnum.ROCM_AITER_FA,
        "0",
        KVCacheLayout.LBHNC,
        id="fa-head_major",
    ),
    pytest.param(
        AttentionBackendEnum.ROCM_AITER_FA,
        "0",
        KVCacheLayout.LBNHC,
        id="fa-token_major",
    ),
    pytest.param(
        AttentionBackendEnum.ROCM_AITER_FA,
        "1",
        KVCacheLayout.LBHNC,
        id="fa-shuffle",
    ),
]

# Block size only changes the KV cache page, so it is swept across every layout
# on one head shape; the other shapes use the default block size.
_SHAPE_BLOCK_SIZES = [
    pytest.param(*shape.values, block_size, id=f"{shape.id}-bs{block_size}")
    for shape, block_size in [
        *((p, 16) for p in _FUSION_CONFIGS),
        (_FUSION_CONFIGS[0], 32),
        (_FUSION_CONFIGS[0], 64),
    ]
]

# On ROCm the RoPE custom op only picks the in-place or out-of-place IR node the
# pattern must match, and the AITER triton RoPE only replaces the unfused
# reference kernel, so the two are paired instead of crossed.
_ROPE_SETTINGS = [
    pytest.param("+rms_norm", False, id="rope_op_off-native_rope"),
    pytest.param("+rotary_embedding", True, id="rope_op_on-aiter_triton_rope"),
]


@pytest.mark.parametrize(
    "num_heads, num_kv_heads, head_size, rotary_dim, is_neox, block_size",
    _SHAPE_BLOCK_SIZES,
)
@pytest.mark.parametrize(
    "attn_backend, use_shuffle_kv_layout, kv_layout", _BACKEND_LAYOUTS
)
@pytest.mark.parametrize("num_tokens", [5, 2048])
@pytest.mark.parametrize("custom_op, enable_aiter_triton_rope", _ROPE_SETTINGS)
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
@pytest.mark.parametrize("rms_norm_eps", [1e-6])
@pytest.mark.skipif(
    not IS_AITER_FOUND,
    reason="Requires AITER",
)
def test_qk_norm_rope_kvcache_fusion(
    num_tokens: int,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    rotary_dim: int,
    is_neox: bool,
    attn_backend: AttentionBackendEnum,
    enable_aiter_triton_rope: bool,
    kv_layout: KVCacheLayout,
    block_size: int,
    dtype: torch.dtype,
    kv_cache_dtype: CacheDType,
    rms_norm_eps: float,
    custom_op: str,
    use_shuffle_kv_layout: str,
    monkeypatch: pytest.MonkeyPatch,
):
    _run_qk_norm_rope_kvcache_fusion_test(
        attn_backend=attn_backend,
        enable_aiter_triton_rope=enable_aiter_triton_rope,
        num_tokens=num_tokens,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        rotary_dim=rotary_dim,
        block_size=block_size,
        is_neox=is_neox,
        use_shuffle_kv_layout=use_shuffle_kv_layout,
        kv_layout=kv_layout,
        dtype=dtype,
        kv_cache_dtype=kv_cache_dtype,
        rms_norm_eps=rms_norm_eps,
        custom_op=custom_op,
        monkeypatch=monkeypatch,
    )


# Per-TP-rank heads from the HF configs, one per Q-scale fold: Qwen3-30B-A3B TP1
# is per-tensor; GLM-4.7 TP8 (partial rotary) has one local KV head.
_MODEL_CONFIGS = [
    pytest.param(32, 4, 128, 128, 1e-6, id="qwen3_30b_a3b-tp1"),
    pytest.param(12, 1, 128, 64, 1e-5, id="glm_4.7-tp8"),
]

# test_qk_norm_rope_kvcache_fusion sweeps layouts and block sizes on an fp8 cache.
_ONE_LAYOUT_PER_BACKEND = [
    p
    for p in _BACKEND_LAYOUTS
    if p.id in ("rocm_attn", "unified-head_major", "fa-head_major")
]


# With an fp8 KV cache, FA and ROCM_ATTN consume the kernel's k_out
# (k_out_unquantized); unified consumes its fp8 query (q_out_fp8).
@pytest.mark.parametrize(
    "num_heads, num_kv_heads, head_size, rotary_dim, rms_norm_eps", _MODEL_CONFIGS
)
@pytest.mark.parametrize(
    "attn_backend, use_shuffle_kv_layout, kv_layout", _ONE_LAYOUT_PER_BACKEND
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.skipif(
    not IS_AITER_FOUND,
    reason="Requires AITER",
)
def test_qk_norm_rope_kvcache_fusion_k_out_unquantized_and_q_out_fp8(
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    rotary_dim: int,
    rms_norm_eps: float,
    attn_backend: AttentionBackendEnum,
    use_shuffle_kv_layout: str,
    kv_layout: KVCacheLayout,
    dtype: torch.dtype,
    monkeypatch: pytest.MonkeyPatch,
):
    _run_qk_norm_rope_kvcache_fusion_test(
        attn_backend=attn_backend,
        enable_aiter_triton_rope=False,
        num_tokens=5,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        rotary_dim=rotary_dim,
        block_size=16,
        is_neox=True,
        use_shuffle_kv_layout=use_shuffle_kv_layout,
        kv_layout=kv_layout,
        dtype=dtype,
        kv_cache_dtype="fp8",
        rms_norm_eps=rms_norm_eps,
        custom_op="+rotary_embedding",
        monkeypatch=monkeypatch,
        # Only unified quantizes Q; the quark scale covers both the per-tensor
        # and the one-local-KV-head q_out_fp8 folds.
        use_quark_scalar_query_scale=(
            attn_backend == AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN
        ),
    )


# Gemma4 sliding (head_dim 256) and full (head_dim 512) layers, each built
# alongside the other shape as in the real model.
_GEMMA4_CONFIGS = [
    pytest.param((32, 16, 256), (32, 4, 512), id="gemma4_sliding"),
    pytest.param((32, 4, 512), (32, 16, 256), id="gemma4_full"),
]

# Only unified attention reads V solely from the cache, so only it fuses V-norm.
_UNIFIED_LAYOUTS = [p for p in _BACKEND_LAYOUTS if p.id.startswith("unified")]


@pytest.mark.parametrize("layer_shape, other_layer_shape", _GEMMA4_CONFIGS)
@pytest.mark.parametrize(
    "attn_backend, use_shuffle_kv_layout, kv_layout", _UNIFIED_LAYOUTS
)
@pytest.mark.parametrize("num_tokens", [5, 2048])
@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
@pytest.mark.skipif(
    not IS_AITER_FOUND,
    reason="Requires AITER",
)
def test_qk_norm_rope_kvcache_fusion_gemma4_v_norm(
    layer_shape: tuple[int, int, int],
    other_layer_shape: tuple[int, int, int],
    attn_backend: AttentionBackendEnum,
    use_shuffle_kv_layout: str,
    kv_layout: KVCacheLayout,
    num_tokens: int,
    kv_cache_dtype: CacheDType,
    monkeypatch: pytest.MonkeyPatch,
):
    num_heads, num_kv_heads, head_size = layer_shape
    _run_qk_norm_rope_kvcache_fusion_test(
        attn_backend=attn_backend,
        enable_aiter_triton_rope=False,
        num_tokens=num_tokens,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        rotary_dim=head_size,
        block_size=16,
        is_neox=True,
        use_shuffle_kv_layout=use_shuffle_kv_layout,
        kv_layout=kv_layout,
        dtype=torch.bfloat16,
        kv_cache_dtype=kv_cache_dtype,
        rms_norm_eps=1e-6,
        custom_op="+rotary_embedding",
        monkeypatch=monkeypatch,
        has_v_norm=True,
        extra_layer_shape=other_layer_shape,
    )


# The fused graph keeps un-normed V, so V-norm must not fuse when anything but
# cache-reading attention consumes the normed V.
@pytest.mark.parametrize(
    "attn_backend, observe_v_norm, attn_type",
    [
        # Their prefill paths read the V argument directly.
        pytest.param(
            AttentionBackendEnum.ROCM_AITER_FA,
            False,
            AttentionType.DECODER,
            id="fa",
        ),
        pytest.param(
            AttentionBackendEnum.ROCM_ATTN,
            False,
            AttentionType.DECODER,
            id="rocm_attn",
        ),
        pytest.param(
            AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN,
            True,
            AttentionType.DECODER,
            id="observable_v",
        ),
        # Unified encoder-only attention also reads V directly and has no cache.
        pytest.param(
            AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN,
            False,
            AttentionType.ENCODER_ONLY,
            id="encoder_only",
        ),
    ],
)
@pytest.mark.skipif(
    not IS_AITER_FOUND,
    reason="Requires AITER",
)
def test_v_norm_fusion_rejects_uncached_v_consumers(
    attn_backend: AttentionBackendEnum,
    observe_v_norm: bool,
    attn_type: str,
    monkeypatch: pytest.MonkeyPatch,
):
    _run_qk_norm_rope_kvcache_fusion_test(
        attn_backend=attn_backend,
        enable_aiter_triton_rope=False,
        num_tokens=5,
        num_heads=32,
        num_kv_heads=16,
        head_size=256,
        rotary_dim=256,
        block_size=16,
        is_neox=True,
        use_shuffle_kv_layout="0",
        kv_layout=KVCacheLayout.LBHNC,
        dtype=torch.bfloat16,
        kv_cache_dtype="auto",
        rms_norm_eps=1e-6,
        custom_op="+rotary_embedding",
        monkeypatch=monkeypatch,
        has_v_norm=True,
        observe_v_norm=observe_v_norm,
        attn_type=attn_type,
        expect_fusion=False,
    )


@pytest.mark.skipif(not _USE_LAYERNAME, reason="requires opaque LayerName")
def test_v_norm_fusion_rejects_mixed_backends_in_shape(
    monkeypatch: pytest.MonkeyPatch,
):
    # The unified layer registers first; its support must not permit V-norm
    # fusion for the FA layer with the identical attention shape.
    _run_qk_norm_rope_kvcache_fusion_test(
        attn_backend=AttentionBackendEnum.ROCM_AITER_FA,
        enable_aiter_triton_rope=False,
        num_tokens=5,
        num_heads=8,
        num_kv_heads=2,
        head_size=256,
        rotary_dim=256,
        block_size=16,
        is_neox=True,
        use_shuffle_kv_layout="0",
        kv_layout=KVCacheLayout.LBHNC,
        dtype=torch.bfloat16,
        kv_cache_dtype="auto",
        rms_norm_eps=1e-6,
        custom_op="+rotary_embedding",
        monkeypatch=monkeypatch,
        has_v_norm=True,
        extra_layer_shape=(8, 2, 256),
        extra_layer_backend=AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN,
        expect_fusion=False,
    )


@pytest.mark.parametrize(
    "mrope_section",
    [
        pytest.param((16, 24, 24), id="full_rotary"),
        pytest.param((4, 6, 6), id="partial_rotary"),
    ],
)
@pytest.mark.parametrize("mrope_interleaved", [False, True])
@pytest.mark.parametrize("is_neox", [False, True])
@pytest.mark.parametrize(
    "kv_layout",
    [
        pytest.param(KVCacheLayout.LBHNC, id="head_major"),
        pytest.param(KVCacheLayout.LBNHC, id="token_major"),
        pytest.param(KVCacheLayout.LHBNC, id="block_major"),
    ],
)
@pytest.mark.parametrize(
    "custom_op",
    [
        "+rotary_embedding",
        # MRoPE fusion must not depend on the user enabling the RoPE custom op.
        "+rms_norm",
    ],
)
@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
@pytest.mark.skipif(
    not IS_AITER_FOUND,
    reason="Requires AITER",
)
def test_qk_norm_mrope_kvcache_fusion(
    mrope_section: tuple[int, int, int],
    mrope_interleaved: bool,
    is_neox: bool,
    kv_layout: KVCacheLayout,
    kv_cache_dtype: CacheDType,
    custom_op: str,
    monkeypatch: pytest.MonkeyPatch,
):
    _run_qk_norm_rope_kvcache_fusion_test(
        attn_backend=AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN,
        enable_aiter_triton_rope=False,
        num_tokens=5,
        num_heads=8,
        num_kv_heads=2,
        head_size=128,
        rotary_dim=2 * sum(mrope_section),
        block_size=16,
        is_neox=is_neox,
        use_shuffle_kv_layout="0",
        kv_layout=kv_layout,
        dtype=torch.bfloat16,
        kv_cache_dtype=kv_cache_dtype,
        rms_norm_eps=1e-6,
        custom_op=custom_op,
        monkeypatch=monkeypatch,
        mrope_section=mrope_section,
        mrope_interleaved=mrope_interleaved,
    )


@pytest.mark.parametrize(
    ("num_heads", "num_kv_heads"),
    [(32, 2), (16, 1), (8, 1)],
    ids=["tp2", "tp4", "tp8"],
)
def test_qk_norm_mrope_kvcache_fusion_quark_scalar_query_scale(
    num_heads: int,
    num_kv_heads: int,
    monkeypatch: pytest.MonkeyPatch,
):
    _run_qk_norm_rope_kvcache_fusion_test(
        attn_backend=AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN,
        enable_aiter_triton_rope=False,
        num_tokens=5,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_size=128,
        rotary_dim=128,
        block_size=16,
        is_neox=True,
        use_shuffle_kv_layout="0",
        kv_layout=KVCacheLayout.LBHNC,
        dtype=torch.bfloat16,
        kv_cache_dtype="fp8",
        rms_norm_eps=1e-6,
        custom_op="+rotary_embedding",
        monkeypatch=monkeypatch,
        mrope_section=(24, 20, 20),
        mrope_interleaved=True,
        use_quark_scalar_query_scale=True,
    )


def test_mrope_fusion_rejects_observable_k(monkeypatch: pytest.MonkeyPatch):
    _run_qk_norm_rope_kvcache_fusion_test(
        attn_backend=AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN,
        enable_aiter_triton_rope=False,
        num_tokens=5,
        num_heads=8,
        num_kv_heads=2,
        head_size=128,
        rotary_dim=128,
        block_size=16,
        is_neox=True,
        use_shuffle_kv_layout="0",
        kv_layout=KVCacheLayout.LBHNC,
        dtype=torch.bfloat16,
        kv_cache_dtype="auto",
        rms_norm_eps=1e-6,
        custom_op="+rotary_embedding",
        monkeypatch=monkeypatch,
        mrope_section=(16, 24, 24),
        observe_mrope_k=True,
        expect_fusion=False,
    )


def test_mrope_fusion_rejects_unaligned_rotary_dim(
    monkeypatch: pytest.MonkeyPatch,
):
    _run_qk_norm_rope_kvcache_fusion_test(
        attn_backend=AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN,
        enable_aiter_triton_rope=False,
        num_tokens=5,
        num_heads=8,
        num_kv_heads=2,
        head_size=128,
        rotary_dim=6,
        block_size=16,
        is_neox=True,
        use_shuffle_kv_layout="0",
        kv_layout=KVCacheLayout.LBHNC,
        dtype=torch.bfloat16,
        kv_cache_dtype="auto",
        rms_norm_eps=1e-6,
        custom_op="+rotary_embedding",
        monkeypatch=monkeypatch,
        mrope_section=(1, 1, 1),
        expect_fusion=False,
    )


def test_mrope_fusion_rejects_unsupported_head_size(
    monkeypatch: pytest.MonkeyPatch,
):
    # The AITER RoPE writer supports head_dim 512, but the MRoPE writer aborts.
    _run_qk_norm_rope_kvcache_fusion_test(
        attn_backend=AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN,
        enable_aiter_triton_rope=False,
        num_tokens=5,
        num_heads=8,
        num_kv_heads=2,
        head_size=512,
        rotary_dim=128,
        block_size=16,
        is_neox=True,
        use_shuffle_kv_layout="0",
        kv_layout=KVCacheLayout.LBHNC,
        dtype=torch.bfloat16,
        kv_cache_dtype="auto",
        rms_norm_eps=1e-6,
        custom_op="+rotary_embedding",
        monkeypatch=monkeypatch,
        mrope_section=(16, 24, 24),
        expect_fusion=False,
    )


@pytest.mark.skipif(not _USE_LAYERNAME, reason="requires opaque LayerName")
def test_opaque_layer_name_patterns_register_once(monkeypatch: pytest.MonkeyPatch):
    device = os.environ.get("VLLM_TEST_CUDA_DEVICE", "cuda")
    vllm_config = VllmConfig(
        model_config=ModelConfig(dtype=torch.bfloat16),
        cache_config=CacheConfig(block_size=16, cache_dtype="fp8_e4m3"),
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            custom_ops=["+rotary_embedding"],
            pass_config=PassConfig(fuse_qk_norm_rope_kvcache=True),
        ),
    )

    with vllm.config.set_current_vllm_config(vllm_config), monkeypatch.context() as m:
        m.setenv("VLLM_ROCM_USE_AITER", "1")
        rocm_aiter_ops.refresh_env_variables()
        model_kwargs = {
            "vllm_config": vllm_config,
            "attn_backend": AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN,
            "num_heads": 8,
            "num_kv_heads": 2,
            "head_size": 128,
            "is_neox": True,
            "rms_norm_eps": 1e-6,
            "dtype": torch.bfloat16,
            "device": torch.device(device),
        }
        models = [
            QKNormRoPEKVCacheTestModel(
                **model_kwargs,
                prefix=f"model.layers.{index}.self_attn.attn",
            )
            for index in range(2)
        ]

        # Opaque layer names are wildcards in the pattern graph. Registering
        # once per physical layer raises "Duplicate pattern" on torch >= 2.11.
        fusion_pass = QkNormRopeKvCacheFusionPass(vllm_config)

    assert models
    assert len(fusion_pass.patterns_by_shape) == 1


def _call_fused_mrope_impl(q_out: torch.Tensor) -> None:
    device = q_out.device
    fusion_module.fused_qk_norm_mrope_and_unified_kv_cache_update_impl(
        q_out=q_out,
        qkv=torch.zeros(2, 16, device=device),
        positions=torch.arange(2, device=device),
        q_weight=torch.ones(4, device=device),
        k_weight=torch.ones(4, device=device),
        rms_norm_eps=1e-6,
        cos_sin_cache=torch.zeros(16, 4, device=device),
        is_neox=True,
        mrope_section_t=1,
        mrope_section_h=1,
        mrope_section_w=0,
        is_interleaved=False,
        rotary_dim=4,
        layer_name="model.layers.0.self_attn.attn",
    )


def test_mrope_profiling_pass_initializes_query(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        fusion_module,
        "get_attention_context",
        lambda _: (None, None, None, None),
    )
    q_out = torch.full((2, 8), torch.nan, device="cpu")

    _call_fused_mrope_impl(q_out)

    torch.testing.assert_close(q_out, torch.zeros_like(q_out))


def test_mrope_attention_context_failure_propagates(
    monkeypatch: pytest.MonkeyPatch,
):
    def fail_context(_):
        raise RuntimeError("missing attention context")

    monkeypatch.setattr(fusion_module, "get_attention_context", fail_context)

    with pytest.raises(RuntimeError, match="missing attention context"):
        _call_fused_mrope_impl(torch.empty(2, 8, device="cpu"))


@pytest.mark.skipif(
    not IS_AITER_FOUND,
    reason="Requires AITER",
)
def test_qk_norm_rope_kvcache_fusion_interleaves_every_layer(
    monkeypatch: pytest.MonkeyPatch,
):
    """The fused writer stores V interleaved in every layer it serves, so every
    eligible ROCM_ATTN layer must read V interleaved. With layer_name hoisted,
    only one layer registers the patterns, but all of them must switch."""
    torch.set_default_device(os.environ.get("VLLM_TEST_CUDA_DEVICE", "cuda"))
    torch.set_default_dtype(torch.bfloat16)
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    rocm_aiter_ops.refresh_env_variables()

    vllm_config = VllmConfig(
        model_config=ModelConfig(dtype=torch.bfloat16),
        cache_config=CacheConfig(block_size=16),
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            custom_ops=["+rotary_embedding"],
            pass_config=PassConfig(fuse_qk_norm_rope_kvcache=True),
        ),
    )
    with vllm.config.set_current_vllm_config(vllm_config):
        models = [
            QKNormRoPEKVCacheTestModel(
                vllm_config=vllm_config,
                attn_backend=AttentionBackendEnum.ROCM_ATTN,
                num_heads=8,
                num_kv_heads=2,
                head_size=128,
                is_neox=True,
                rms_norm_eps=1e-6,
                dtype=torch.bfloat16,
                device=torch.get_default_device(),
                prefix=f"model.layers.{i}.self_attn.attn",
            )
            for i in range(3)
        ]
        QkNormRopeKvCacheFusionPass(vllm_config)

    from vllm.v1.attention.backends.rocm_attn import RocmAttentionImpl

    impls = [model.attn.impl for model in models]
    assert all(
        isinstance(impl, RocmAttentionImpl) and impl._use_interleaved_v_cache
        for impl in impls
    )
