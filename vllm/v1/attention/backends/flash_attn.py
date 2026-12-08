# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention layer with FlashAttention."""

import functools
from dataclasses import dataclass
from typing import Any, ClassVar, Final

import torch

from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.warmup.jit_warmup import (
    VllmJitKernel,
    WarmupChoices,
    zip_inputs,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import (
    PIN_MEMORY,
    canonicalize_singleton_dim_strides,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionType,
    MultipleOf,
)
from vllm.v1.attention.backends.fa_utils import (
    FA4_SM90_FP8_HEAD_SIZES,
    flash_attn_supports_kv_cache_dtype,
    flash_attn_supports_quant_query_input,
    get_flash_attn_version,
    is_fa_version_supported,
    is_flash_attn_varlen_func_available,
)
from vllm.v1.attention.backends.utils import (
    build_doc_range_segments,
    fill_mm_prefix_query_ranges,
    find_attention_impl_variant,
    get_dcp_local_seq_lens,
    get_num_attention_heads_from_layers,
)
from vllm.v1.attention.ops.dcp import (
    cp_lse_ag_out_rs,
    dcp_a2a_lse_reduce,
)
from vllm.v1.attention.ops.merge_attn_states import merge_attn_states
from vllm.v1.worker.workspace import current_workspace_manager

if is_flash_attn_varlen_func_available():
    from vllm.v1.attention.backends.fa_utils import (
        compile_flash_attn_varlen_func_from_specs,
        flash_attn_supports_sinks,
        flash_attn_varlen_func,
        get_scheduler_metadata,
        reshape_and_cache_flash,
    )
import vllm.envs as envs
from vllm.config import (
    VllmConfig,
    get_current_vllm_config_or_none,
    get_layers_from_vllm_config,
)
from vllm.config.cache import CacheDType
from vllm.distributed.parallel_state import (
    get_dcp_group,
    get_dcp_world_size_and_rank,
)
from vllm.logger import init_logger
from vllm.platforms.interface import DeviceCapability
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    CommonAttentionMetadata,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheSpec,
    KVQuantMode,
    get_kv_quant_mode,
    is_quantized_kv_cache,
)
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.cp_utils import (
    run_split_fa2_dcp_context_attention,
    should_skip_dcp_context_attention,
    should_split_fa2_dcp_context_attention,
    split_dcp_context_queries,
)

logger = init_logger(__name__)

FA4_DENSE_FLOAT_DTYPES = (torch.bfloat16, torch.float16)
FA4_DENSE_Q_TILE = 128
FA4_DENSE_NUM_BLOCKS = 256
FA4_DENSE_MAX_SEQLEN_K = 8192
# Two splits of 64 KV blocks admit SplitKV S ping-pong.
FA4_DENSE_LONG_SEQLEN_K = 16384


class FA4DenseAttentionKernel(VllmJitKernel["FA4DenseAttentionKernel.CompileKey"]):
    """Warm paged FA4 on Blackwell and Hopper, causal or with segment masks."""

    @dataclass(frozen=True, slots=True)
    class CompileKey:
        q_stage: int
        dtype: torch.dtype
        qhead_per_kvhead: int
        # The SplitKV combine kernel keys on the layer's query heads.
        num_qo_heads: int
        head_dim: int
        page_size: int
        has_window_left: bool
        has_window_right: bool
        softcap: float
        is_single_batch: bool
        num_splits: int
        is_static_persistent: bool
        use_batch_lookup: bool
        variant: str
        seqlen_k_capacity: int
        # "causal", or "noncausal" or "dynamic" for document-range segments.
        mask: str = "causal"

    @staticmethod
    def kernel(*args: Any, **kwargs: Any) -> Any:
        assert flash_attn_varlen_func is not None
        return flash_attn_varlen_func(*args, **kwargs)

    def dispatch(
        self,
        *,
        q_stage: int,
        dtype: torch.dtype,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        window_size: tuple[int, int],
        softcap: float,
        seqlen_k_capacity: int = FA4_DENSE_MAX_SEQLEN_K,
        is_single_batch: bool = True,
        num_splits: int = 1,
        is_static_persistent: bool = True,
        use_batch_lookup: bool = False,
        variant: str = "",
        mask: str = "causal",
    ) -> CompileKey:
        return self.CompileKey(
            q_stage=q_stage,
            dtype=dtype,
            qhead_per_kvhead=num_qo_heads // num_kv_heads,
            num_qo_heads=num_qo_heads,
            head_dim=head_dim,
            page_size=page_size,
            has_window_left=window_size[0] >= 0,
            has_window_right=window_size[1] >= 0,
            softcap=softcap,
            is_single_batch=is_single_batch,
            num_splits=num_splits,
            # SplitKV is never statically persistent. The longer query of a
            # non-persistent key still changes FA4's GQA packing, but only
            # within one Q stage.
            is_static_persistent=(
                is_static_persistent or (num_splits > 1 and q_stage > 1)
            ),
            use_batch_lookup=use_batch_lookup,
            variant=variant,
            seqlen_k_capacity=seqlen_k_capacity,
            mask=mask,
        )

    def get_warmup_keys(
        self,
        *,
        vllm_config: VllmConfig,
        kv_cache_spec: AttentionSpec,
        num_qo_heads: int,
        window_size: tuple[int, int],
        doc_segments: bool = False,
    ) -> list[CompileKey]:
        capability = current_platform.get_device_capability()
        major = capability.major if capability is not None else None
        if (
            vllm_config.parallel_config.decode_context_parallel_size != 1
            or vllm_config.model_config.rswa_window is not None
            or kv_cache_spec.kv_quant_mode != KVQuantMode.NONE
            or kv_cache_spec.dtype not in FA4_DENSE_FLOAT_DTYPES
            or kv_cache_spec.head_size_v not in (None, kv_cache_spec.head_size)
        ):
            return []
        head_dim = kv_cache_spec.head_size
        page_size = kv_cache_spec.block_size
        softcap = float(
            getattr(
                vllm_config.model_config.hf_text_config, "attn_logit_softcapping", 0
            )
            or 0
        )
        single_batches = WarmupChoices(False)
        split_counts = WarmupChoices(1)
        batch_lookups = WarmupChoices(False)
        masks = WarmupChoices("causal")
        seqlen_k_capacity = FA4_DENSE_MAX_SEQLEN_K
        if major in (10, 11) and (8 <= head_dim <= 128 or head_dim == 256):
            from vllm.vllm_flash_attn.cute.interface import BIN_BATCH_SEARCH_THRESH

            max_model_len = vllm_config.model_config.max_model_len
            # SwapAB splits per sequence by block-table capacity.
            seqlen_k_capacity = max(max_model_len, FA4_DENSE_MAX_SEQLEN_K)
            if head_dim == 256:
                # Two Q stages exceed TMEM at head_dim 256.
                rows: list[dict[str, Any]] = [
                    dict(q_stage=1, is_static_persistent=True),
                    dict(q_stage=1, is_static_persistent=False),
                    # Past FA4's hd256 2CTA batch admission.
                    dict(q_stage=1, is_static_persistent=True, variant="large_batch"),
                ]
                if FA4_DENSE_Q_TILE % (num_qo_heads // kv_cache_spec.num_kv_heads):
                    # FA4 packs these GQA ratios only within one Q tile.
                    rows.append(
                        dict(
                            q_stage=1, is_static_persistent=False, variant="packed_tile"
                        )
                    )
            else:
                rows = [
                    dict(q_stage=1, is_static_persistent=True),
                    dict(q_stage=2, is_static_persistent=True),
                    dict(q_stage=2, is_static_persistent=False),
                ]
                kv_reach = max_model_len
                if window_size[0] >= 0:
                    kv_reach = min(kv_reach, window_size[0])
                if kv_reach >= FA4_DENSE_LONG_SEQLEN_K:
                    rows.append(
                        dict(q_stage=1, is_static_persistent=True, variant="long_kv")
                    )
            # SwapAB decode kernel.
            rows.append(dict(q_stage=1, is_static_persistent=True, variant="decode"))
            q_tiles = zip_inputs(*(dict(variant="") | row for row in rows))
            split_counts = WarmupChoices(1, 2)
            if vllm_config.scheduler_config.max_num_seqs > BIN_BATCH_SEARCH_THRESH:
                batch_lookups = WarmupChoices(False, True)
        elif (
            major == 9 and head_dim == 512 and window_size == (-1, -1) and softcap == 0
        ):
            # SM90 forward has split/non-split variants; its transitive
            # combine specializes at 32/64/128/256 splits.
            q_tiles = zip_inputs(dict(q_stage=1, is_static_persistent=True, variant=""))
            split_counts = WarmupChoices(1, 32, 64, 128, 256)
            if doc_segments:
                masks = WarmupChoices("causal", "noncausal", "dynamic")
        else:
            return []

        return self._trace_dispatch(self.dispatch)(
            q_tiles,
            is_single_batch=single_batches,
            num_splits=split_counts,
            use_batch_lookup=batch_lookups,
            # SplitKV schedules with a tile semaphore, not the batch lookup.
            _when=lambda *, num_splits, use_batch_lookup, variant, mask: (
                (
                    (num_splits > 1) == (variant == "long_kv")
                    or variant in ("", "decode")
                )
                and (
                    not use_batch_lookup
                    or (num_splits == 1 and variant in ("", "packed_tile"))
                )
                # One split variant covers the forward kernel for each mask.
                and (mask == "causal" or num_splits in (1, 32))
            ),
            dtype=vllm_config.model_config.dtype,
            num_qo_heads=num_qo_heads,
            num_kv_heads=kv_cache_spec.num_kv_heads,
            head_dim=head_dim,
            page_size=page_size,
            window_size=WarmupChoices(window_size),
            softcap=softcap,
            seqlen_k_capacity=seqlen_k_capacity,
            mask=masks,
        )

    def compile(self, compile_key: CompileKey) -> None:
        assert compile_flash_attn_varlen_func_from_specs is not None
        from vllm.vllm_flash_attn.cute.interface import BIN_BATCH_SEARCH_THRESH

        capability = current_platform.get_device_capability()
        is_sm100_family = capability is not None and capability.major in (10, 11)
        if compile_key.variant == "decode":
            max_seqlen_q = 1
        elif compile_key.variant == "packed_tile":
            max_seqlen_q = FA4_DENSE_Q_TILE
        else:
            # One packed row past q_stage - 1 tiles selects the Q stage. A key
            # without static persistence adds a tile of rows, which crosses
            # the boundary whether or not FA4 packs the GQA heads.
            max_seqlen_q = (
                compile_key.q_stage - 1
            ) * FA4_DENSE_Q_TILE // compile_key.qhead_per_kvhead + 1
            if not compile_key.is_static_persistent:
                max_seqlen_q += FA4_DENSE_Q_TILE
            if is_sm100_family:
                # One query row selects SwapAB.
                max_seqlen_q = max(max_seqlen_q, 2)
        # Serving passes num_splits=0; one KV block resolves it to one split.
        auto_unsplit = (
            is_sm100_family
            and compile_key.num_splits == 1
            and compile_key.variant != "decode"
        )
        if auto_unsplit:
            max_seqlen_k = FA4_DENSE_Q_TILE
        elif compile_key.variant == "long_kv":
            max_seqlen_k = FA4_DENSE_LONG_SEQLEN_K
        else:
            max_seqlen_k = FA4_DENSE_MAX_SEQLEN_K
        num_splits = 0 if auto_unsplit else min(compile_key.num_splits, 2)
        if compile_key.use_batch_lookup:
            batch_size = BIN_BATCH_SEARCH_THRESH + 1
        elif compile_key.variant == "large_batch":
            batch_size = BIN_BATCH_SEARCH_THRESH
        else:
            batch_size = 1 if compile_key.is_single_batch else 2
        kv_shape = (
            FA4_DENSE_NUM_BLOCKS,
            compile_key.page_size,
            1,
            compile_key.head_dim,
        )
        kv_stride = (
            2 * compile_key.page_size * compile_key.head_dim,
            2 * compile_key.head_dim,
            2 * compile_key.head_dim,
            1,
        )
        compile_flash_attn_varlen_func_from_specs(
            q_shape=(
                batch_size * max_seqlen_q,
                compile_key.qhead_per_kvhead,
                compile_key.head_dim,
            ),
            k_shape=kv_shape,
            v_shape=kv_shape,
            k_stride=kv_stride,
            v_stride=kv_stride,
            q_dtype=compile_key.dtype,
            cu_seqlens_q_shape=(batch_size + 1,),
            seqused_k_shape=(batch_size,),
            page_table_shape=(
                batch_size,
                cdiv(compile_key.seqlen_k_capacity, compile_key.page_size),
            ),
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            causal=compile_key.mask != "noncausal",
            dynamic_causal_shape=(
                (batch_size,) if compile_key.mask == "dynamic" else None
            ),
            window_size=[
                (max_seqlen_k if compile_key.variant == "long_kv" else 1)
                if compile_key.has_window_left
                else -1,
                1 if compile_key.has_window_right else -1,
            ],
            softcap=compile_key.softcap,
            num_splits=num_splits,
            fa_version=4,
            return_softmax_lse=False,
        )
        if compile_key.head_dim == 512 and compile_key.num_splits > 1:
            from torch._subclasses.fake_tensor import FakeTensorMode

            from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd_combine

            # FA4's forward compile-only entry returns before its transitive
            # SplitKV combine. Call the native combine entry in FakeTensorMode:
            # it populates the native cache without launching the kernel. The
            # combine keys on the layer's query heads.
            num_heads = compile_key.num_qo_heads
            with FakeTensorMode():
                _flash_attn_fwd_combine(
                    torch.empty(
                        (compile_key.num_splits, 2, num_heads, 512),
                        dtype=torch.float32,
                        device="cuda",
                    ),
                    torch.empty(
                        (compile_key.num_splits, 2, num_heads),
                        dtype=torch.float32,
                        device="cuda",
                    ),
                    torch.empty(
                        (2, num_heads, 512), dtype=compile_key.dtype, device="cuda"
                    ),
                    cu_seqlens=torch.empty((3,), dtype=torch.int32, device="cuda"),
                )

    def __call__(
        self,
        *,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        **kwargs: Any,
    ) -> Any:
        return self.kernel(q=q, k=k, v=v, **kwargs)


class FlashAttentionBackend(AttentionBackend):
    supports_kv_cache_update_bypass: bool = True

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "float16",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
    ]

    @staticmethod
    def _get_sm90_fa4_fp8_kv_block_size(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> int | None:
        if kv_cache_spec is None:
            vllm_config = get_current_vllm_config_or_none()
            if vllm_config is None or vllm_config.model_config is None:
                return None
            head_size = vllm_config.model_config.get_head_size()
            uses_fp8_kv = (
                get_kv_quant_mode(vllm_config.cache_config.cache_dtype)
                == KVQuantMode.FP8_PER_TENSOR
            )
        else:
            if not isinstance(kv_cache_spec, AttentionSpec):
                return None
            head_size = kv_cache_spec.head_size
            uses_fp8_kv = kv_cache_spec.kv_quant_mode == KVQuantMode.FP8_PER_TENSOR

        if (
            current_platform.is_device_capability_family(90)
            and uses_fp8_kv
            and head_size == 512
            and get_flash_attn_version(head_size=head_size) == 4
        ):
            # The SM90 FP8-KV-dequant kernel uses a 64-token TMA tile/page.
            return 64
        return None

    @staticmethod
    def _get_xpu_kernel_block_sizes() -> list[int | MultipleOf]:
        # XPU kernels run any multiple of 16; multiples of 64 are perf optimized.
        # Block-size heuristics that read only the supported sizes (composite
        # preferred size, SWA and skip-layer sizing) would pick sizes below 64,
        # so advertise 16 only when the user explicitly asked for a
        # non-64-multiple block size.
        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is not None:
            cache_config = vllm_config.cache_config
            if (
                cache_config.user_specified_block_size
                and cache_config.block_size % 64 != 0
            ):
                return [MultipleOf(16)]
        return [MultipleOf(64)]

    @classmethod
    def get_supported_kernel_block_sizes(
        cls, kv_cache_spec: KVCacheSpec | None = None
    ) -> list[int | MultipleOf]:
        if current_platform.is_xpu():
            return cls._get_xpu_kernel_block_sizes()
        if block_size := cls._get_sm90_fa4_fp8_kv_block_size(kv_cache_spec):
            return [block_size]
        return [MultipleOf(16)]

    forward_includes_kv_cache_update: bool = False

    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        if block_size := cls._get_sm90_fa4_fp8_kv_block_size():
            return max(default_block_size, block_size)
        if current_platform.is_xpu():
            return max(default_block_size, 64)
        return super().get_preferred_block_size(default_block_size)

    @staticmethod
    def get_name() -> str:
        return "FLASH_ATTN"

    @classmethod
    def supports_rswa(cls) -> bool:
        return True

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

    @classmethod
    def supports_non_causal(cls) -> bool:
        return True

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        """FlashAttention supports all attention types."""
        return attn_type in (
            AttentionType.DECODER,
            AttentionType.ENCODER,
            AttentionType.ENCODER_ONLY,
            AttentionType.ENCODER_DECODER,
        )

    @classmethod
    def supports_per_head_quant_scales(cls) -> bool:
        fa_version = get_flash_attn_version()
        return fa_version is not None and fa_version >= 3

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        if head_size % 8 != 0:
            return False
        if head_size <= 256:
            return True
        if current_platform.is_xpu():
            # The XPU SYCL kernels support head sizes up to 512.
            return head_size <= 512
        if is_fa_version_supported(4):
            return head_size <= 512
        return False

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        if kv_cache_dtype is None:
            return True
        if kv_cache_dtype not in cls.supported_kv_cache_dtypes:
            return False
        if is_quantized_kv_cache(kv_cache_dtype):
            return flash_attn_supports_kv_cache_dtype(kv_cache_dtype)
        return True

    @classmethod
    def supports_mm_prefix(cls) -> bool:
        return is_fa_version_supported(4)

    @classmethod
    def supports_sink(cls) -> bool:
        if not is_flash_attn_varlen_func_available():
            return False
        return flash_attn_supports_sinks()

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability >= DeviceCapability(8, 0)

    @classmethod
    def supports_combination(
        cls,
        head_size: int,
        dtype: torch.dtype,
        kv_cache_dtype: CacheDType | None,
        block_size: int | None,
        use_mla: bool,
        has_sink: bool,
        use_sparse: bool,
        use_mm_prefix: bool,
        device_capability: DeviceCapability,
    ) -> str | None:
        if (
            device_capability == DeviceCapability(9, 0)
            and kv_cache_dtype is not None
            and is_quantized_kv_cache(kv_cache_dtype)
            and head_size == 512
        ):
            if block_size is not None and block_size % 64 != 0:
                return "SM90 d512 FP8 KV requires a block size divisible by 64"
            if use_sparse:
                return "SM90 d512 FP8 KV does not support block sparsity"
        if has_sink and device_capability < DeviceCapability(9, 0):
            return "sink not supported on compute capability < 9.0"
        if (
            use_mm_prefix
            and kv_cache_dtype is not None
            and is_quantized_kv_cache(kv_cache_dtype)
            and device_capability == DeviceCapability(9, 0)
        ):
            return "SM90 FP8 KV with mm_prefix requires Triton"
        if (
            kv_cache_dtype is not None
            and is_quantized_kv_cache(kv_cache_dtype)
            and not flash_attn_supports_kv_cache_dtype(
                kv_cache_dtype,
                head_size=head_size,
                head_size_v=getattr(cls, "head_size_v", None),
                has_sinks=has_sink,
            )
        ):
            head_sizes = ", ".join(map(str, FA4_SM90_FP8_HEAD_SIZES))
            return (
                f"FP8 KV requires FA3 (SM90), FA4 with equal head sizes {head_sizes} "
                "or 512 (SM90), or FA4 (SM100)."
            )
        if (
            use_mm_prefix
            and get_flash_attn_version(
                head_size=head_size,
                has_sinks=has_sink,
            )
            != 4
        ):
            return (
                "mm_prefix (PrefixLM bidirectional attention) requires "
                "FlashAttention v4, which does not resolve for this "
                "head_size"
            )
        return None

    @staticmethod
    def get_impl_cls() -> type["FlashAttentionImpl"]:
        return FlashAttentionImpl

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
        block_table_width: int | None = None,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        model_config = vllm_config.model_config
        scheduler_config = vllm_config.scheduler_config
        compilation_config = vllm_config.compilation_config
        max_num_reqs = scheduler_config.max_num_seqs

        self.num_heads_q: Final = get_num_attention_heads_from_layers(
            vllm_config, layer_names
        ) or model_config.get_num_attention_heads(vllm_config.parallel_config)
        dcp_world_size, dcp_rank = get_dcp_world_size_and_rank(
            kv_cache_spec.dcp_sharded
        )
        self.dcp_world_size: Final = dcp_world_size
        self.dcp_rank: Final = dcp_rank
        self.cp_kv_cache_interleave_size: Final = (
            vllm_config.parallel_config.cp_kv_cache_interleave_size
        )
        self.use_full_cuda_graph: Final = (
            compilation_config.cudagraph_mode.has_full_cudagraphs()
        )
        self.max_cudagraph_size: Final = compilation_config.max_cudagraph_capture_size

        # Use the FA versions the layers' impls run: they also account for
        # softcap and sinks, which can keep a layer on FA3.
        layers = get_layers_from_vllm_config(vllm_config, Attention, layer_names)
        fa_versions = {
            impl.vllm_flash_attn_version
            for layer in layers.values()
            if (impl := find_attention_impl_variant(layer.impl, FlashAttentionImpl))
            is not None
        }
        if not fa_versions:  # No registered layers, e.g. in unit tests.
            fa_versions = {
                get_flash_attn_version(
                    head_size=kv_cache_spec.head_size,
                    head_size_v=getattr(kv_cache_spec, "head_size_v", None),
                    fp8_kv_cache=(
                        kv_cache_spec.kv_quant_mode == KVQuantMode.FP8_PER_TENSOR
                    ),
                )
            }
        self.use_doc_segments: Final = any(
            getattr(layer, "doc_range_segments", False) for layer in layers.values()
        )
        if vllm_config.kernel_config.enable_jit_warmup and fa_versions == {4}:
            window_sizes = {
                getattr(layer.impl, "sliding_window", None) for layer in layers.values()
            }
            if len(window_sizes) == 1:
                _FA4_DENSE_ATTENTION_KERNEL.register_warmup(
                    vllm_config=vllm_config,
                    kv_cache_spec=kv_cache_spec,
                    num_qo_heads=self.num_heads_q,
                    window_size=window_sizes.pop() or (-1, -1),
                    doc_segments=self.use_doc_segments,
                )

        # The AOT scheduler needs one sliding window for every layer.
        # FA3 layers need the AOT scheduler metadata under full CUDA graphs.
        uses_fa3 = 3 in fa_versions
        window_configs = _get_sliding_window_configs(vllm_config) if uses_fa3 else set()
        self.aot_schedule: Final = uses_fa3 and len(window_configs) <= 1
        self.aot_sliding_window: Final = next(iter(window_configs), None) or (-1, -1)

        graph_schedule = self.use_full_cuda_graph and self.aot_schedule
        self.max_num_splits_for_cuda_graph: Final = (
            vllm_config.attention_config.flash_attn_max_num_splits_for_cuda_graph
            if graph_schedule
            else 0
        )
        # FA3 scheduler metadata: a tile-count semaphore plus four vectors per
        # batch element, each padded to a multiple of four.
        max_batch_size = max(max_num_reqs, self.max_cudagraph_size or 0)
        self._scheduler_metadata_buffer: Final = (
            torch.zeros(
                1 + round_up(max_batch_size, 4) * 4, dtype=torch.int32, device=device
            )
            if graph_schedule
            else None
        )

        self._dcp_context_kv_lens_buffer: Final = (
            torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
            if self.dcp_world_size > 1
            else None
        )

        self.rswa_window: Final = model_config.rswa_window
        self._rswa_prefix_lens_buffer: Final = (
            torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
            if self.rswa_window is not None
            else None
        )
        self._rswa_window_tensor: Final = (
            torch.tensor([self.rswa_window], dtype=torch.int32, device=device)
            if self.rswa_window is not None
            else None
        )

        self._mm_prefix_query_ranges: Final = (
            CpuGpuBuffer(
                scheduler_config.max_num_batched_tokens,
                2,
                dtype=torch.int32,
                device=device,
                pin_memory=PIN_MEMORY,
            )
            if model_config.is_mm_prefix_lm and not self.use_doc_segments
            else None
        )

    def get_cudagraph_support(self) -> AttentionCGSupport:
        # FA2 graphs captured at max_query_len=1 use packed-GQA handling that
        # does not fit mixed batches, so FA2 drops to FULL_AND_PIECEWISE.
        if get_flash_attn_version() in (3, 4) or current_platform.is_xpu():
            return AttentionCGSupport.ALWAYS
        return AttentionCGSupport.UNIFORM_BATCH

    @property
    def supports_draft_decode_update(self) -> bool:
        # DCP's host-side context decisions are not refreshed between replays.
        return self.dcp_world_size == 1

    def prepare(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        for_cudagraph_capture: bool = False,
        **kwargs: Any,
    ) -> None:
        cm = common_attn_metadata
        if self.use_doc_segments and (segments := build_doc_range_segments(cm)):
            cm = segments
        num_reqs = cm.num_reqs
        self.num_actual_tokens = cm.num_actual_tokens
        self.max_query_len = cm.max_query_len
        self.query_start_loc = cm.query_start_loc
        self.max_seq_len = (
            self.vllm_config.model_config.max_model_len
            if envs.VLLM_BATCH_INVARIANT
            else cm.max_seq_len
        )
        self.seq_lens = cm.seq_lens
        self.block_table = cm.block_table_tensor
        self.slot_mapping = cm.slot_mapping
        self.causal = cm.causal
        if isinstance(self.causal, torch.Tensor) and self.causal.dtype != torch.int32:
            raise ValueError(
                f"Per-request causal tensor must be int32, got {self.causal.dtype}. "
                "Casting here would allocate a fresh tensor every step and "
                "break FULL CUDA graph replay; allocate the buffer as int32."
            )
        aot_schedule = self.aot_schedule and not envs.VLLM_BATCH_INVARIANT

        # Splits size the intermediate buffers, so bound them only under graphs.
        self.max_num_splits = 0
        if (
            self.use_full_cuda_graph
            and self.max_cudagraph_size is not None
            and self.num_actual_tokens <= self.max_cudagraph_size
        ):
            self.max_num_splits = self.max_num_splits_for_cuda_graph
        if envs.VLLM_BATCH_INVARIANT:
            self.max_num_splits = 1

        self.max_dcp_context_kv_len = 0
        self.dcp_context_kv_lens = None
        self.num_decode_reqs = 0
        self.num_prefill_reqs = 0
        self.num_decode_tokens = 0
        self.num_prefill_tokens = 0
        if self.dcp_world_size > 1:
            self._prepare_dcp(cm, aot_schedule)
        else:
            self.scheduler_metadata = self._schedule(
                aot_schedule,
                num_reqs,
                self.seq_lens,
                self.max_seq_len,
                self.causal,
            )

        self.mm_prefix_query_range_tensor = None
        ranges = self._mm_prefix_query_ranges
        if cm.mm_req_doc_ranges is not None and ranges is not None:
            # The upper bound is exact for the prefill rows that hold ranges.
            assert cm.seq_lens_cpu_upper_bound is not None, (
                "mm_prefix requires seq_lens_cpu_upper_bound"
            )
            num_mm_tokens = fill_mm_prefix_query_ranges(
                ranges.np,
                cm.mm_req_doc_ranges,
                cm.query_start_loc_cpu,
                cm.seq_lens_cpu_upper_bound,
            )
            if num_mm_tokens > 0:
                self.mm_prefix_query_range_tensor = ranges.copy_to_gpu(num_mm_tokens)

        self.rswa_prefix_lens = None
        if self.rswa_window is not None and cm.rswa_prefix_lens is not None:
            assert self._rswa_prefix_lens_buffer is not None
            self.rswa_prefix_lens = self._rswa_prefix_lens_buffer[:num_reqs]
            self.rswa_prefix_lens.copy_(
                cm.rswa_prefix_lens[:num_reqs], non_blocking=True
            )

    def _prepare_dcp(self, cm: CommonAttentionMetadata, aot_schedule: bool) -> None:
        num_reqs = cm.num_reqs
        query_lens = self.query_start_loc[1:] - self.query_start_loc[:-1]
        local_context_kv_lens = get_dcp_local_seq_lens(
            self.seq_lens - query_lens,
            self.dcp_world_size,
            self.dcp_rank,
            self.cp_kv_cache_interleave_size,
        )
        assert self._dcp_context_kv_lens_buffer is not None
        self._dcp_context_kv_lens_buffer[:num_reqs] = local_context_kv_lens
        self._dcp_context_kv_lens_buffer[num_reqs:] = 0
        self.dcp_context_kv_lens = self._dcp_context_kv_lens_buffer[:num_reqs]

        skip_context = False
        if cm.seq_lens_cpu_upper_bound is not None:
            query_lens_cpu = (
                cm.query_start_loc_cpu[1 : num_reqs + 1]
                - cm.query_start_loc_cpu[:num_reqs]
            )
            skip_context = should_skip_dcp_context_attention(
                cm.seq_lens_cpu_upper_bound[:num_reqs] - query_lens_cpu
            )
        if self.max_query_len > 1:
            (
                self.num_decode_reqs,
                self.num_prefill_reqs,
                self.num_decode_tokens,
                self.num_prefill_tokens,
            ) = split_dcp_context_queries(
                cm.query_start_loc_cpu,
                cm.seq_lens_cpu_upper_bound,
                self.max_query_len,
                self.num_actual_tokens,
            )
        self.scheduler_metadata = None
        if skip_context:
            return
        # After DCP distribution no rank holds more than ceil(L / (N * I)) * I
        # context tokens, which bounds the workspace without a host sync.
        num_partitions = self.dcp_world_size * self.cp_kv_cache_interleave_size
        self.max_dcp_context_kv_len = (
            cdiv(self.max_seq_len, num_partitions) * self.cp_kv_cache_interleave_size
        )
        self.scheduler_metadata = self._schedule(
            aot_schedule,
            num_reqs,
            self.dcp_context_kv_lens,
            self.max_dcp_context_kv_len,
            False,
        )

    def _schedule(
        self,
        aot_schedule: bool,
        batch_size: int,
        seqlens: torch.Tensor,
        max_seq_len: int,
        causal: bool | torch.Tensor,
    ) -> torch.Tensor | None:
        if not aot_schedule:
            return None
        spec = self.kv_cache_spec
        assert isinstance(spec, AttentionSpec)
        qkv_dtype = (
            current_platform.fp8_dtype()
            if is_quantized_kv_cache(self.vllm_config.cache_config.cache_dtype)
            else spec.dtype
        )
        scheduler_metadata = get_scheduler_metadata(
            batch_size=batch_size,
            max_seqlen_q=self.max_query_len,
            max_seqlen_k=max_seq_len,
            num_heads_q=self.num_heads_q * self.dcp_world_size,
            num_heads_kv=spec.num_kv_heads,
            headdim=spec.head_size,
            cache_seqlens=seqlens,
            qkv_dtype=qkv_dtype,
            cu_seqlens_q=self.query_start_loc,
            page_size=spec.block_size,
            causal=causal,
            window_size=_maybe_symmetrize_window(self.aot_sliding_window, causal),
            num_splits=self.max_num_splits,
        )
        buffer = self._scheduler_metadata_buffer
        if buffer is None:
            return scheduler_metadata
        assert scheduler_metadata is not None
        n = scheduler_metadata.shape[0]
        buffer[:n] = scheduler_metadata
        # Stale entries past n would let thread blocks overwrite the output.
        buffer[n:] = 0
        return buffer[:n]

    def update_draft_decode(self) -> None:
        if self.scheduler_metadata is None:
            return
        self.scheduler_metadata = self._schedule(
            True,
            self.num_decode_reqs or self.seq_lens.shape[0],
            self.seq_lens,
            self.max_seq_len,
            self.causal,
        )

    def forward(
        self,
        layer: torch.nn.Module,
        impl: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> None:
        # NOTE(woosuk): With piecewise CUDA graphs this runs in eager mode, where
        # even views and slices cost measurable CPU time. Keep the op count low
        # and benchmark any change.
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "fused output quantization is not supported for FlashAttention"
            )
        num_actual_tokens = self.num_actual_tokens
        if impl.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            self._forward_encoder(
                impl,
                layer,
                query[:num_actual_tokens],
                key[:num_actual_tokens],
                value[:num_actual_tokens],
                output[:num_actual_tokens],
            )
            return

        key_cache, value_cache = impl.split_kv_cache(layer.kv_cache)
        descale_shape = (self.query_start_loc.shape[0] - 1, impl.num_kv_heads)
        q_descale = (
            impl.descale(layer._q_scale, layer._q_scale_float, descale_shape)
            if impl.supports_quant_query_input
            else None
        )
        k_descale = impl.descale(layer._k_scale, layer._k_scale_float, descale_shape)
        v_descale = impl.descale(layer._v_scale, layer._v_scale_float, descale_shape)

        if self.dcp_world_size > 1:
            self._forward_dcp(
                impl,
                query[:num_actual_tokens],
                key[:num_actual_tokens],
                value[:num_actual_tokens],
                key_cache,
                value_cache,
                output[:num_actual_tokens],
                q_descale,
                k_descale,
                v_descale,
            )
            return

        causal = self.causal
        is_dynamic_causal = isinstance(causal, torch.Tensor)
        # The layer's own window wins over the group's: one KV cache group can
        # hold windowed and global layers, which its spec cannot describe.
        window = _maybe_symmetrize_window(impl.sliding_window, causal)
        sliding_window_size = list(window) if window is not None else None
        fa_version = impl.vllm_flash_attn_version

        mm_mask_mod = None
        mm_aux = None
        if (
            self.mm_prefix_query_range_tensor is not None
            and layer.use_mm_prefix
            and not is_dynamic_causal
            and causal is True
            and fa_version == 4
        ):
            # Triton convention: 1 + window_size[0]; global layers have no window.
            layer_window = impl.sliding_window
            window_left = (
                1 + layer_window[0]
                if layer_window is not None and layer_window[0] >= 0
                else None
            )
            clamp = (
                window_left
                if layer.mm_prefix_clamp_sliding_window and window_left is not None
                else 0
            )
            mm_mask_mod = _make_mm_prefix_mask_mod(
                sliding_window=clamp, sliding_window_left=window_left
            )
            mm_aux = [self.mm_prefix_query_range_tensor, self.query_start_loc]
            # mm_prefix is (causal AND window) OR range, not a subset of causal,
            # so FA's built-in causal and window masks must be off.
            causal = False
            sliding_window_size = None

        # R-SWA as an exact token-level mask_mod: causal AND (kv < prefix_len OR
        # q - kv < window). It supersedes the layer's sliding window.
        rswa_mask_mod = None
        rswa_aux = None
        if (
            self.rswa_prefix_lens is not None
            and fa_version == 4
            and not is_dynamic_causal
        ):
            rswa_mask_mod = _make_rswa_mask_mod()
            rswa_aux = [self.rswa_prefix_lens, self._rswa_window_tensor]
            sliding_window_size = None

        dynamic_causal = None
        if isinstance(causal, torch.Tensor):
            if fa_version != 4 and not (current_platform.is_xpu() and fa_version == 2):
                raise NotImplementedError(
                    "Per-sequence causal requires FA4 or XPU FA2. "
                    f"Current version: FA{fa_version}"
                )
            dynamic_causal = causal
            causal = not (
                sliding_window_size is not None and sliding_window_size[1] >= 0
            )

        _FA4_DENSE_ATTENTION_KERNEL(
            q=query[:num_actual_tokens],
            k=key_cache,
            v=value_cache,
            out=output[:num_actual_tokens],
            cu_seqlens_q=self.query_start_loc,
            max_seqlen_q=self.max_query_len,
            seqused_k=self.seq_lens,
            max_seqlen_k=self.max_seq_len,
            softmax_scale=impl.scale,
            causal=causal,
            alibi_slopes=impl.alibi_slopes,
            window_size=sliding_window_size,
            block_table=self.block_table,
            softcap=impl.logits_soft_cap,
            scheduler_metadata=self.scheduler_metadata,
            fa_version=fa_version,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            dynamic_causal=dynamic_causal,
            num_splits=self.max_num_splits,
            s_aux=impl.sinks,
            mask_mod=rswa_mask_mod or mm_mask_mod,
            aux_tensors=rswa_aux or mm_aux,
        )

    def _forward_dcp(
        self,
        impl: "FlashAttentionImpl",
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        output: torch.Tensor,
        q_descale: torch.Tensor | None,
        k_descale: torch.Tensor | None,
        v_descale: torch.Tensor | None,
    ) -> None:
        fa_version = impl.vllm_flash_attn_version
        assert fa_version is not None, "FlashAttention version not detected."
        cu_seqlens_q = self.query_start_loc
        max_seqlen_q = self.max_query_len
        sliding_window_size = (
            list(impl.sliding_window) if impl.sliding_window is not None else None
        )
        query = query.contiguous()
        if self.max_dcp_context_kv_len == 0:
            flash_attn_varlen_func(
                q=query,
                k=key,
                v=value,
                out=output,
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=max_seqlen_q,
                cu_seqlens_k=cu_seqlens_q,
                max_seqlen_k=max_seqlen_q,
                softmax_scale=impl.scale,
                causal=self.causal,
                alibi_slopes=impl.alibi_slopes,
                window_size=sliding_window_size,
                softcap=impl.logits_soft_cap,
                return_softmax_lse=True,
                fa_version=fa_version,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
                num_splits=self.max_num_splits,
                s_aux=impl.sinks,
            )
            return

        query_across_dcp = get_dcp_group().all_gather(query, dim=1)
        n = query_across_dcp.shape[0]
        num_reqs = cu_seqlens_q.shape[0] - 1
        (dcp_context_out_workspace,) = current_workspace_manager().get_simultaneous(
            (
                (
                    max(n, impl.dcp_max_num_tokens),
                    impl.num_heads * self.dcp_world_size,
                    output.shape[-1],
                ),
                impl.dcp_dtype,
            ),
        )
        dcp_context_out = dcp_context_out_workspace[:n]
        assert self.dcp_context_kv_lens is not None
        if should_split_fa2_dcp_context_attention(
            fa_version,
            max_seqlen_q,
            num_reqs,
            self.num_decode_reqs,
            self.num_prefill_reqs,
        ):
            # TODO: Remove this DCP + FA2 mixed decode/prefill workaround once
            # FA4 supports this Qwen3.5 shape.
            context_attn_out, context_lse = run_split_fa2_dcp_context_attention(
                flash_attn_varlen_func,
                query_across_dcp,
                key_cache,
                value_cache,
                dcp_context_out,
                cu_seqlens_q,
                max_seqlen_q,
                self.dcp_context_kv_lens,
                self.max_dcp_context_kv_len,
                impl.scale,
                impl.alibi_slopes,
                sliding_window_size,
                self.block_table,
                impl.logits_soft_cap,
                fa_version,
                q_descale,
                k_descale,
                v_descale,
                self.max_num_splits,
                impl.num_heads,
                self.dcp_world_size,
                self.num_decode_reqs,
                self.num_prefill_reqs,
                self.num_decode_tokens,
                self.num_prefill_tokens,
            )
        else:
            context_attn_out, context_lse = flash_attn_varlen_func(
                q=query_across_dcp,
                k=key_cache,
                v=value_cache,
                out=dcp_context_out,
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=max_seqlen_q,
                seqused_k=self.dcp_context_kv_lens,
                max_seqlen_k=self.max_dcp_context_kv_len,
                softmax_scale=impl.scale,
                causal=False,
                alibi_slopes=impl.alibi_slopes,
                window_size=sliding_window_size,
                block_table=self.block_table,
                softcap=impl.logits_soft_cap,
                return_softmax_lse=True,
                scheduler_metadata=self.scheduler_metadata,
                fa_version=fa_version,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
                num_splits=self.max_num_splits,
            )
        # FA returns LSE as [H, B]; the DCP combine wants [B, H].
        context_attn_out_cor, context_lse_cor = impl.dcp_combine(
            context_attn_out,
            context_lse.transpose(0, 1),
            get_dcp_group(),
            return_lse=True,
        )
        context_lse_cor = context_lse_cor.transpose(0, 1).contiguous()

        # Include sinks only in the new-token partition so the merged
        # softmax denominator counts each sink once.
        query_attn_out, query_lse = flash_attn_varlen_func(
            q=query,
            k=key,
            v=value,
            out=output,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            cu_seqlens_k=cu_seqlens_q,
            max_seqlen_k=max_seqlen_q,
            softmax_scale=impl.scale,
            causal=self.causal,
            alibi_slopes=impl.alibi_slopes,
            window_size=sliding_window_size,
            softcap=impl.logits_soft_cap,
            return_softmax_lse=True,
            fa_version=fa_version,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            num_splits=self.max_num_splits,
            s_aux=impl.sinks,
        )
        assert context_attn_out_cor.shape == query_attn_out.shape
        assert context_lse_cor.shape == query_lse.shape
        merge_attn_states(
            output, context_attn_out_cor, context_lse_cor, query_attn_out, query_lse
        )

    def _forward_encoder(
        self,
        impl: "FlashAttentionImpl",
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        """Bidirectional attention over this step's Q, K and V, without a cache."""
        assert impl.vllm_flash_attn_version is not None, (
            "FlashAttention version not detected."
        )
        if is_quantized_kv_cache(impl.kv_cache_dtype):
            raise NotImplementedError(
                "quantization is not supported for encoder attention"
            )
        descale_shape = (self.query_start_loc.shape[0] - 1, impl.num_kv_heads)
        flash_attn_varlen_func(
            q=query,
            k=key,
            v=value,
            out=output,
            cu_seqlens_q=self.query_start_loc,
            cu_seqlens_k=self.query_start_loc,
            max_seqlen_q=self.max_query_len,
            max_seqlen_k=self.max_query_len,
            softmax_scale=impl.scale,
            causal=False,
            alibi_slopes=impl.alibi_slopes,
            window_size=list(impl.sliding_window)
            if impl.sliding_window is not None
            else None,
            softcap=impl.logits_soft_cap,
            fa_version=impl.vllm_flash_attn_version,
            q_descale=layer._q_scale.expand(descale_shape)
            if impl.supports_quant_query_input
            else None,
            k_descale=layer._k_scale.expand(descale_shape),
            v_descale=layer._v_scale.expand(descale_shape),
            num_splits=1 if envs.VLLM_BATCH_INVARIANT else 0,
            s_aux=impl.sinks,
        )


def _get_sliding_window_configs(
    vllm_config: VllmConfig,
) -> set[tuple[int, int] | None]:
    """The sliding window configs of every FlashAttention layer in the model,
    including implementations wrapped by a composite backend."""
    sliding_window_configs: set[tuple[int, int] | None] = set()
    layers = get_layers_from_vllm_config(vllm_config, Attention)
    for layer in layers.values():
        for impl in layer.impl.get_impl_variants():
            if isinstance(impl, FlashAttentionImpl):
                sliding_window_configs.add(impl.sliding_window)
    return sliding_window_configs


def _maybe_symmetrize_window(
    window: tuple[int, int] | None,
    causal: bool | torch.Tensor,
) -> tuple[int, int] | None:
    """Make a causal sliding window `(w, 0)` symmetric `(w, w)` when attention
    is non-causal, so bidirectional queries attend in both directions. Leaves
    full-attention `(-1, -1)` and already-symmetric windows untouched.
    """
    non_causal = isinstance(causal, torch.Tensor) or causal is False
    if window is not None and window[0] >= 0 and window[1] == 0 and non_causal:
        return (window[0], window[0])
    return window


class FlashAttentionImpl(AttentionImpl):
    """A FlashAttention layer's state derived from its `LayerConfig`."""

    can_return_lse_for_decode: bool = True
    supports_dcp: bool = True

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: AttentionType = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor | None = None,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.alibi_slopes = (
            torch.tensor(alibi_slopes, dtype=torch.float32)
            if alibi_slopes is not None
            else None
        )
        if sliding_window is None:
            self.sliding_window = (-1, -1)
        elif attn_type == AttentionType.ENCODER_ONLY:
            self.sliding_window = (sliding_window - 1, sliding_window - 1)
        else:
            self.sliding_window = (sliding_window - 1, 0)
        self.kv_cache_dtype = kv_cache_dtype
        # FlashAttention reads a soft cap of 0 as none.
        self.logits_soft_cap = logits_soft_cap or 0
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads
        self.attn_type = attn_type
        self.vllm_flash_attn_version = get_flash_attn_version(
            requires_alibi=alibi_slopes is not None,
            head_size=head_size,
            has_sinks=sinks is not None,
            requires_softcap=bool(self.logits_soft_cap),
            fp8_kv_cache=self.kv_quant_mode == KVQuantMode.FP8_PER_TENSOR,
        )
        logger.info_once(
            "Using FlashAttention version %s", self.vllm_flash_attn_version
        )

        if is_quantized_kv_cache(
            self.kv_cache_dtype
        ) and not flash_attn_supports_kv_cache_dtype(
            self.kv_cache_dtype,
            requires_alibi=alibi_slopes is not None,
            head_size=head_size,
            head_size_v=head_size,
            has_sinks=sinks is not None,
        ):
            raise NotImplementedError(
                f"FlashAttention does not support {self.kv_cache_dtype}"
                " kv-cache on this device."
            )

        self.sinks = sinks
        if self.sinks is not None:
            assert flash_attn_supports_sinks(), (
                "Sinks are only supported in FlashAttention 3"
            )
            assert self.sinks.shape[0] == num_heads, (
                "Sinks must have the same number of heads as the number of "
                "heads in the layer"
            )

        # FA4's SM90 d512 FP8-KV path consumes native FP16/BF16 Q. Other FA4
        # FP8 paths (notably SM100) require Q, K, and V to share an FP8 dtype.
        uses_sm90_fa4_fp8_kv_dequant = (
            self.vllm_flash_attn_version == 4
            and current_platform.is_device_capability_family(90)
            and head_size == 512
            and self.kv_quant_mode == KVQuantMode.FP8_PER_TENSOR
        )
        self.supports_quant_query_input = flash_attn_supports_quant_query_input() and (
            not uses_sm90_fa4_fp8_kv_dequant
        )
        if uses_sm90_fa4_fp8_kv_dequant and self.dcp_world_size > 1:
            # DCP context attention is non-causal, which the SM90 FP8 MMA
            # kernel rejects at dispatch time.
            raise NotImplementedError(
                "FA4 SM90 FP8 KV cache does not support decode context "
                "parallelism; use an unquantized KV cache."
            )

        vllm_config = get_current_vllm_config_or_none()
        dcp_a2a = (
            vllm_config is not None
            and vllm_config.parallel_config.decode_context_parallel_size > 1
            and vllm_config.parallel_config.dcp_comm_backend == "a2a"
        )
        self.dcp_combine = dcp_a2a_lse_reduce if dcp_a2a else cp_lse_ag_out_rs
        self.dcp_dtype: torch.dtype | None = None
        self.dcp_max_num_tokens = 0
        if vllm_config is not None and self.dcp_world_size > 1:
            self.dcp_dtype = vllm_config.model_config.dtype
            self.dcp_max_num_tokens = (
                vllm_config.scheduler_config.max_num_batched_tokens
            )

    def split_kv_cache(
        self, kv_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The key and value caches, laid out for the FlashAttention kernels."""
        # (B, H, N, 2*D) -> ((B, N, H, D), (B, N, H, D))
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        # FA3/4 use TMA, which needs 16-byte aligned strides even on size-1
        # dims (e.g. num_kv_heads=1 under TP).
        key_cache = canonicalize_singleton_dim_strides(key_cache)
        value_cache = canonicalize_singleton_dim_strides(value_cache)
        if is_quantized_kv_cache(self.kv_cache_dtype):
            # Queries are quantized in the attention layer.
            key_cache = key_cache.view(current_platform.fp8_dtype())
            value_cache = value_cache.view(current_platform.fp8_dtype())
        return key_cache, value_cache

    def descale(
        self, scale: torch.Tensor, scale_float: float, shape: tuple[int, int]
    ) -> torch.Tensor | None:
        # FA4 reads a missing descale as 1.0. Except on the SM90 native FP8 path
        # (FP8 Q), which reads broadcast descales in place, the FA4 wrapper copies
        # every expanded view into a contiguous tensor: three copy kernels per
        # layer and step. The scales are fixed once weights are loaded, so a
        # per-tensor scale of 1.0 (FP8 KV cache without calibrated scales) needs
        # none. Per-head scales keep their tensor: their float mirror holds only
        # the maximum.
        if (
            self.vllm_flash_attn_version == 4
            and scale.numel() == 1
            and scale_float == 1.0
        ):
            return None
        # FA4 skips its copy for a (1, 1) expanded view, whose zero stride its
        # CuTe layout check then rejects.
        return canonicalize_singleton_dim_strides(scale.expand(shape))

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        if self.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            return
        # (B, H, N, 2*D) -> ((B, N, H, D), (B, N, H, D))
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        # key and value are padded; the kernel takes the token count from
        # slot_mapping.
        reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            self.kv_cache_dtype,
            layer._k_scale,
            layer._v_scale,
        )


@functools.cache
def _make_mm_prefix_mask_mod(
    sliding_window: int = 0,
    sliding_window_left: int | None = None,
):
    """Build a CuTE-DSL mask_mod implementing
    `(causal AND sliding_window) OR mm_prefix`.

    Cached so identical `(sliding_window, sliding_window_left)` reuse the
    same function object. FA4's `hash_callable` mixes `repr()` of closure
    cells into the compile key; the nested `_load_q_range` would otherwise
    get a new address each call and force a full JIT recompile every forward.

    The FA4 kernel passes *local* `q_idx` (0-based within the current
    prefill chunk) while `kv_idx` is absolute (0-based over the full
    KV cache).  We recover the absolute Q position via
    `q_abs = q_idx + seqlen_k - seqlen_q` (the context-length offset)
    so that causal, sliding-window, and mm_prefix range comparisons all
    use consistent absolute positions.  This matches the Triton
    reference path (`compute_kv_seq_mask`).

    `aux_tensors[0]` holds the absolute `[start, end]` bounds of the
    mm_prefix range containing each scheduled query token (`(-1, -1)` when
    none), and `aux_tensors[1]` is `cu_seqlens_q`, used to turn the local
    `q_idx` into a packed row index.  Because mm_prefix ranges never overlap,
    `r_start <= kv_idx <= r_end` is exactly "query and key share a range", so
    no key-side lookup is needed and `kv_idx` is never used as an index.
    The `(-1, -1)` sentinel falls out for free: `kv_idx <= -1` is false for
    every valid key.

    `sliding_window_left` enforces the sliding window on the causal
    term (None = full causal, no window).  `sliding_window` clamps the
    bidirectional block to the window (0 = unclamped; >0 = Gemma4 local
    layers via `mm_prefix_clamp_sliding_window`).
    """
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32  # type: ignore[attr-defined]

    from vllm.vllm_flash_attn.cute.utils import (  # type: ignore[import-untyped]
        scalar_to_ssa,
        ssa_to_scalar,
    )

    @cute.jit
    def _load_q_range(q_idx, seqlen_info, aux_tensors, batch_idx):
        """Load the mm_prefix range bounds for this query row.

        Both loads depend only on the query index, so they hoist out of the
        unrolled per-element mask loop.  `ssa_to_scalar` reads lane 0, so one
        call must not span query rows (hence the `__vec_size__` pin below).
        Clamping keeps `token_idx` in bounds for partial tiles and padded
        (`seqlen_q == 0`) rows; neither produces output.
        """
        q_ranges = aux_tensors[0]
        cu_seqlens_q = aux_tensors[1]
        b = batch_idx[0]
        q_local = cutlass.min(ssa_to_scalar(q_idx), seqlen_info.seqlen_q - Int32(1))
        token_idx = cutlass.max(cu_seqlens_q[b] + q_local, Int32(0))
        return (
            scalar_to_ssa(q_ranges[token_idx, 0], Int32),
            scalar_to_ssa(q_ranges[token_idx, 1], Int32),
        )

    if sliding_window_left is not None:

        @cute.jit
        def mm_prefix_mask_mod(
            batch_idx: cute.TensorSSA,
            head_idx: cute.TensorSSA,
            q_idx: cute.TensorSSA,
            kv_idx: cute.TensorSSA,
            seqlen_info,
            aux_tensors,
        ):
            ctx_off = scalar_to_ssa(seqlen_info.seqlen_k - seqlen_info.seqlen_q, Int32)
            q_abs = q_idx + ctx_off
            sw = scalar_to_ssa(Int32(sliding_window_left), Int32)
            keep = (kv_idx <= q_abs) & ((q_abs - kv_idx) < sw)
            r_start, r_end = _load_q_range(q_idx, seqlen_info, aux_tensors, batch_idx)
            mm = (kv_idx >= r_start) & (kv_idx <= r_end)
            if sliding_window > 0:
                mm = mm & ((q_abs - kv_idx) < sw)
            keep = keep | mm
            return keep

    else:

        @cute.jit
        def mm_prefix_mask_mod(
            batch_idx: cute.TensorSSA,
            head_idx: cute.TensorSSA,
            q_idx: cute.TensorSSA,
            kv_idx: cute.TensorSSA,
            seqlen_info,
            aux_tensors,
        ):
            ctx_off = scalar_to_ssa(seqlen_info.seqlen_k - seqlen_info.seqlen_q, Int32)
            q_abs = q_idx + ctx_off
            keep = kv_idx <= q_abs
            r_start, r_end = _load_q_range(q_idx, seqlen_info, aux_tensors, batch_idx)
            keep = keep | ((kv_idx >= r_start) & (kv_idx <= r_end))
            return keep

    mm_prefix_mask_mod.use_fast_sampling = True
    mm_prefix_mask_mod.__vec_size__ = 1  # _load_q_range takes lane 0 of q_idx
    return mm_prefix_mask_mod


def _make_rswa_mask_mod():
    """Build a CuTE-DSL mask_mod for Reference Sliding Window Attention (R-SWA).

    FA4 varlen + paged-KV convention (verified from cute/mask.py apply_mask):
      q_idx  = LOCAL query-token offset (0 .. seqlen_q - 1) within this sequence.
      kv_idx = LOCAL KV-token position (0 .. seqlen_k - 1) within this sequence.

    To recover the ABSOLUTE token position (needed for causal and the sliding
    window distance), use the standard offset:
      abs_q = q_idx + (seqlen_k - seqlen_q)

    R-SWA keep condition:
      abs_q >= kv_idx                    (causal: KV at or before the query)
      AND (kv_idx < prefix_len           (global prefix is always visible)
           OR  abs_q - kv_idx < window)  (generated tokens: sliding window)

    aux_tensors[0]: prefix_lens [num_reqs] int32 — per-request prefill length.
    aux_tensors[1]: rswa_window [1]        int32 — decode sliding window size.

    use_fast_sampling=True lets FA4 skip fully-masked KV blocks (gap blocks)
    without loading their data.
    """
    import cutlass.cute as cute
    from cutlass import Int32  # type: ignore[attr-defined]

    from vllm.vllm_flash_attn.cute.utils import (  # type: ignore[import-untyped]
        scalar_to_ssa,
    )

    @cute.jit
    def rswa_mask_mod(
        batch_idx: cute.TensorSSA,
        head_idx: cute.TensorSSA,
        q_idx: cute.TensorSSA,
        kv_idx: cute.TensorSSA,
        seqlen_info,
        aux_tensors,
    ):
        b = batch_idx[0]
        prefix_len = scalar_to_ssa(aux_tensors[0][b], Int32)
        window = scalar_to_ssa(aux_tensors[1][0], Int32)
        # Convert local q offset to absolute token position.
        offset = scalar_to_ssa(seqlen_info.seqlen_k - seqlen_info.seqlen_q, Int32)
        abs_q = q_idx + offset
        causal = kv_idx <= abs_q
        in_prefix = kv_idx < prefix_len
        in_window = (abs_q - kv_idx) < window
        return causal & (in_prefix | in_window)

    rswa_mask_mod.use_fast_sampling = True
    return rswa_mask_mod


_FA4_DENSE_ATTENTION_KERNEL = FA4DenseAttentionKernel()
