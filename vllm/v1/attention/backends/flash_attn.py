# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention layer with FlashAttention."""

import copy
import functools
import math
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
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
    kv_cache_dtype_str_to_dtype,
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
    split_decodes_and_prefills,
)
from vllm.v1.attention.ops.dcp import (
    cp_lse_ag_out_rs,
    dcp_a2a_lse_reduce,
)
from vllm.v1.attention.ops.merge_attn_states import merge_attn_states
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
)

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
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.attention.ops.dcp import (
    run_split_fa2_dcp_context_attention,
    should_skip_dcp_context_attention,
    should_split_fa2_dcp_context_attention,
    split_dcp_context_queries,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheSpec,
    KVQuantMode,
    get_kv_quant_mode,
    is_quantized_kv_cache,
)

logger = init_logger(__name__)

FA4_DENSE_FLOAT_DTYPES = (torch.bfloat16, torch.float16)
FA4_DENSE_Q_TILE = 128
FA4_DENSE_NUM_BLOCKS = 256
FA4_DENSE_MAX_SEQLEN_K = 8192
# Two splits of 64 KV blocks admit SplitKV S ping-pong.
FA4_DENSE_LONG_SEQLEN_K = 16384
# One KV head of head size 512 over this many keys outgrows Hopper's L2.
FA4_DENSE_KV_CLUSTER_SEQLEN_K = 65536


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
            from vllm.vllm_flash_attn.cute.cute_dsl_utils import get_l2_cache_bytes

            # SM90 forward has split/non-split variants; its transitive
            # combine specializes at 32/64/128/256 splits.
            rows = [dict(q_stage=1, is_static_persistent=True)]
            # An unsplit prefill pairs CTAs on each K/V load when a KV head has
            # at most two query heads, or when the K/V outgrows L2.
            num_kv_heads = kv_cache_spec.num_kv_heads
            kv_bytes = (
                num_kv_heads
                * vllm_config.model_config.max_model_len
                * 2
                * head_dim
                * kv_cache_spec.dtype.itemsize
            )
            assert capability is not None
            l2_bytes = get_l2_cache_bytes(
                torch.accelerator.current_device_index(), capability.to_int()
            )
            if num_qo_heads // num_kv_heads <= 2 or (
                l2_bytes is not None and kv_bytes > l2_bytes
            ):
                rows.append(
                    dict(q_stage=1, is_static_persistent=True, variant="kv_cluster")
                )
            q_tiles = zip_inputs(*(dict(variant="") | row for row in rows))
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
        elif compile_key.variant in ("packed_tile", "kv_cluster"):
            # kv_cluster: more than one 64-row tile per KV head.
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
        elif compile_key.variant == "kv_cluster":
            max_seqlen_k = FA4_DENSE_KV_CLUSTER_SEQLEN_K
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

            from vllm.vllm_flash_attn.cute.cute_dsl_utils import (
                get_num_sms_for_selection,
            )
            from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd_combine

            # FA4's forward compile-only entry returns before its transitive
            # SplitKV combine. Call the native combine entry in FakeTensorMode:
            # it populates the native cache without launching the kernel. The
            # combine keys on the layer's query heads. After the SM90 head size
            # 512 forward it also keys on its count of 8-row tiles: it uses
            # 16-, 32- or 64-wide column blocks while tiles * 512 / width fits
            # in one wave of CTAs (two waves from 100 splits), else 128-wide
            # ones. The key holds the split count rounded up to a power of two,
            # so 65-128 splits share a key across one and two waves. Warm the
            # most rows each width takes under either, and one row count past.
            num_heads = compile_key.num_qo_heads
            assert capability is not None
            num_sms = get_num_sms_for_selection(
                torch.accelerator.current_device_index(), capability.to_int()
            )
            row_counts = set()
            for max_ctas in (num_sms, 2 * num_sms):
                row_counts |= {
                    max_ctas // (512 // width) * 8 // num_heads
                    for width in (16, 32, 64)
                } | {cdiv((max_ctas // 8 + 1) * 8, num_heads)}
            with FakeTensorMode():
                for rows in sorted(row_counts - {0}):
                    _flash_attn_fwd_combine(
                        torch.empty(
                            (compile_key.num_splits, rows, num_heads, 512),
                            dtype=torch.float32,
                            device="cuda",
                        ),
                        torch.empty(
                            (compile_key.num_splits, rows, num_heads),
                            dtype=torch.float32,
                            device="cuda",
                        ),
                        torch.empty(
                            (rows, num_heads, 512),
                            dtype=compile_key.dtype,
                            device="cuda",
                        ),
                        cu_seqlens=torch.empty((2,), dtype=torch.int32, device="cuda"),
                        hd512_combine=True,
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

    @staticmethod
    def get_impl_cls() -> type["FlashAttentionImpl"]:
        return FlashAttentionImpl

    @staticmethod
    def get_builder_cls() -> type["FlashAttentionMetadataBuilder"]:
        return FlashAttentionMetadataBuilder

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
        return current_platform.is_xpu() or is_fa_version_supported(4)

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
            and not current_platform.is_xpu()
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


@dataclass
class FlashAttentionMetadata:
    # NOTE(sang): Definition of context_len, query_len, and seq_len.
    # |---------- N-1 iteration --------|
    # |---------------- N iteration ---------------------|
    # |- tokenA -|......................|-- newTokens ---|
    # |---------- context_len ----------|
    # |-------------------- seq_len ---------------------|
    #                                   |-- query_len ---|

    num_actual_tokens: int  # Number of tokens excluding padding.
    max_query_len: int
    query_start_loc: torch.Tensor
    max_seq_len: int
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor

    # For GQA DCP
    max_dcp_context_kv_len: int | None = None
    dcp_context_kv_lens: torch.Tensor | None = None

    # Split counts for FA2 DCP context attention. num_prefill_* tracks
    # context-bearing extend rows; pure prefills do not attend to DCP context.
    num_decode_reqs: int = 0
    num_prefill_reqs: int = 0
    num_decode_tokens: int = 0
    num_prefill_tokens: int = 0

    # FA2 mixed batches: the leading single-token decodes run as a separate
    # max_seqlen_q=1 call; the remaining requests use prefill_query_start_loc.
    num_split_decodes: int = 0
    prefill_query_start_loc: torch.Tensor | None = None

    # Optional aot scheduling
    scheduler_metadata: torch.Tensor | None = None
    max_num_splits: int = 0
    fixed_split_size: int = 0
    split_workspace: tuple[torch.Tensor, torch.Tensor] | None = None

    causal: bool | torch.Tensor = True

    # PrefixLM bidirectional range containing each scheduled query token.
    # Shape: (num_actual_tokens, 2) int32, absolute [start, end] bounds;
    # (-1, -1) for query tokens outside every multimodal range.
    mm_prefix_query_range_tensor: torch.Tensor | None = None

    # Reference Sliding Window Attention (R-SWA) fields.
    # rswa_prefix_lens:  per-request prompt lengths [num_reqs], int32, CUDA.
    # rswa_window:       sliding window size (scalar int, for logic checks).
    # rswa_window_tensor: [1] int32 CUDA tensor — pre-allocated in build() so
    #   no CPU→CUDA copy is needed inside forward() during CUDA graph capture.
    # Only populated when the model uses R-SWA (Unlimited-OCR).
    rswa_prefix_lens: torch.Tensor | None = None
    rswa_window: int | None = None
    rswa_window_tensor: torch.Tensor | None = None


_FA3_BI_FIXED_SPLIT_STRIDE = 1024
_FA3_BI_MAX_SPLITS = 256
_FA3_BI_MAX_BATCH = 992
# Cap persistent FULL-CUDA-graph FP32 split-KV workspace so long-context or
# wide-head configs cannot reserve multi-GiB scratch memory.
_FA3_BI_MAX_WORKSPACE_BYTES = 512 * 1024 * 1024


def _fa3_supports_fixed_split() -> bool:
    fa3 = getattr(torch.ops, "_vllm_fa3_C", None)
    meta = getattr(getattr(fa3, "get_scheduler_metadata", None), "default", None)
    fwd = getattr(getattr(fa3, "fwd", None), "default", None)
    if meta is None or fwd is None:
        return False
    meta_args = {a.name for a in meta._schema.arguments}
    fwd_args = {a.name for a in fwd._schema.arguments}
    return "fixed_split_size" in meta_args and {
        "out_accum",
        "softmax_lse_accum",
        "fixed_split_size",
    }.issubset(fwd_args)


def _is_bi_fixed_split_layer(impl: Any) -> bool:
    return (
        isinstance(impl, FlashAttentionImpl)
        and impl.attn_type == AttentionType.DECODER
        and impl.sliding_window == (-1, -1)
        and impl.logits_soft_cap == 0
        and impl.sinks is None
        and impl.alibi_slopes is None
    )


def _bi_split_workspace_specs(
    max_num_splits: int,
    num_heads_q: int,
    max_tokens: int,
    head_size_v: int,
) -> tuple[
    tuple[tuple[int, ...], torch.dtype],
    tuple[tuple[int, ...], torch.dtype],
]:
    shape = (max_num_splits, num_heads_q, max_tokens)
    return (((*shape, head_size_v), torch.float32), (shape, torch.float32))


def _resolve_bi_fixed_split(
    vllm_config: VllmConfig,
    *,
    fa_versions: set[int | None],
    dcp_world_size: int,
    num_heads_q: int,
    headdim: int,
    head_size_v: int,
    block_size: int | None,
    kv_cache_is_bf16: bool,
    use_doc_segments: bool = False,
    layers_eligible: bool = True,
    reserve_workspace: bool = False,
) -> tuple[int, int]:
    """Return `(fixed_split_size, max_num_splits)` for Hopper BI FA3, or `(0, 0)`."""
    if not envs.VLLM_BATCH_INVARIANT:
        return 0, 0
    mc = vllm_config.model_config
    cc = vllm_config.compilation_config
    if not (
        fa_versions == {3}
        and current_platform.is_cuda()
        and current_platform.is_device_capability((9, 0))
        and dcp_world_size == 1
        and vllm_config.parallel_config.prefill_context_parallel_size == 1
        and headdim in (128, 256)
        and head_size_v == headdim
        and (block_size is None or block_size in (16, 32, 64, 128))
        and kv_cache_is_bf16
        and mc.dtype == torch.bfloat16
        and not (mc.is_encoder_decoder or mc.is_multimodal_model or mc.is_mm_prefix_lm)
        and vllm_config.speculative_config is None
        and not use_doc_segments
        and mc.rswa_window is None
        and layers_eligible
        and _fa3_supports_fixed_split()
    ):
        return 0, 0

    max_cg_size = cc.max_cudagraph_capture_size or 0
    max_batch = max(vllm_config.scheduler_config.max_num_seqs, max_cg_size)
    max_splits = max(1, cdiv(mc.max_model_len, _FA3_BI_FIXED_SPLIT_STRIDE))
    if max_splits > _FA3_BI_MAX_SPLITS or max_batch > _FA3_BI_MAX_BATCH:
        logger.info_once(
            "Disabling FA3 fixed-stride split-KV under batch invariance "
            "(max_splits=%d/%d, max_batch=%d/%d); using max_num_splits=1.",
            max_splits,
            _FA3_BI_MAX_SPLITS,
            max_batch,
            _FA3_BI_MAX_BATCH,
        )
        return 0, 0

    if cc.cudagraph_mode.has_full_cudagraphs() and max_cg_size > 0 and max_splits > 1:
        specs = _bi_split_workspace_specs(
            max_splits, num_heads_q, max_cg_size, head_size_v
        )
        # Match WorkspaceManager.get_simultaneous 256-byte view alignment.
        ws_bytes = sum(
            round_up(math.prod(shape) * dtype.itemsize, 256) for shape, dtype in specs
        )
        if ws_bytes > _FA3_BI_MAX_WORKSPACE_BYTES:
            logger.info_once(
                "Disabling FA3 fixed-stride split-KV under batch invariance: "
                "FULL CUDA graph workspace requires %.1f MiB (limit %.1f MiB); "
                "using max_num_splits=1.",
                ws_bytes / (1024**2),
                _FA3_BI_MAX_WORKSPACE_BYTES / (1024**2),
            )
            return 0, 0
        if reserve_workspace and is_workspace_manager_initialized():
            current_workspace_manager().get_simultaneous(*specs)
    return _FA3_BI_FIXED_SPLIT_STRIDE, max_splits


def _get_sliding_window_configs(
    vllm_config: VllmConfig,
) -> set[tuple[int, int] | None]:
    """Get the set of all sliding window configs used in the model.

    Only inspects FlashAttentionImpl layers, including implementations wrapped
    by a composite backend. Other backends (e.g. TurboQuant, MLA) use their own
    metadata builders and are skipped.
    """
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


class FlashAttentionMetadataBuilder(AttentionMetadataBuilder[FlashAttentionMetadata]):
    # FA3/FA4:
    # Supports full cudagraphs for all cases.
    #
    # FA2:
    # For FA2, a graph is captured with max_query_len=1, (which is what we
    # capture by default for num_tokens <= max_num_seqs when there is no
    # spec-decode) then these graphs will not work for mixed prefill-decode
    # (unlike FA3). This is due to special max_query_len=1 packed-GQA handling
    # in FA2.
    # In summary if we are running with spec decodes the graphs would
    # work for mixed prefill-decode and uniform-decode. But for non-spec decodes
    # the graphs would not work for mixed prefill-decode; sorta the inverse
    # of UNIFORM_SINGLE_TOKEN_DECODE.
    # There's probably a better way to describe this using `AttentionCGSupport`
    # but for now just set it to `UNIFORM_BATCH` to get use to drop down
    # to FULL_AND_PIECEWISE.
    # TODO(luka, lucas): audit FA2 as part of:
    #  https://github.com/vllm-project/vllm/issues/22945
    _cudagraph_support = (
        AttentionCGSupport.ALWAYS
        if get_flash_attn_version() in (3, 4) or current_platform.is_xpu()
        else AttentionCGSupport.UNIFORM_BATCH
    )
    supports_update_block_table: bool = True

    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: "VllmConfig",
        kv_cache_spec: "KVCacheSpec",
    ) -> AttentionCGSupport:
        return cls._cudagraph_support

    def _get_scheduler_metadata(
        self,
        *,
        aot_schedule: bool,
        batch_size: int,
        cu_query_lens: torch.Tensor,
        max_query_len: int,
        seqlens: torch.Tensor,
        max_seq_len: int,
        causal: bool | torch.Tensor,
        max_num_splits: int,
        fixed_split_size: int = 0,
    ) -> torch.Tensor | None:
        if not aot_schedule:
            return None

        cache_dtype = self.cache_config.cache_dtype
        if is_quantized_kv_cache(cache_dtype):
            qkv_dtype = current_platform.fp8_dtype()
        else:
            qkv_dtype = self.kv_cache_dtype
        extra_kwargs: dict[str, Any] = {}
        if fixed_split_size > 0:
            extra_kwargs["fixed_split_size"] = fixed_split_size
        return get_scheduler_metadata(
            batch_size=batch_size,
            max_seqlen_q=max_query_len,
            max_seqlen_k=max_seq_len,
            num_heads_q=self.num_gathered_q_heads,
            num_heads_kv=self.num_heads_kv,
            headdim=self.headdim,
            cache_seqlens=seqlens,
            qkv_dtype=qkv_dtype,
            cu_seqlens_q=cu_query_lens,
            page_size=self.block_size,
            causal=causal,
            window_size=_maybe_symmetrize_window(self.aot_sliding_window, causal),
            num_splits=max_num_splits,
            **extra_kwargs,
        )

    def _store_scheduler_metadata(
        self, scheduler_metadata: torch.Tensor | None
    ) -> torch.Tensor | None:
        if self.use_full_cuda_graph and scheduler_metadata is not None:
            n = scheduler_metadata.shape[0]
            assert self.scheduler_metadata is not None
            self.scheduler_metadata[:n] = scheduler_metadata
            # NOTE(woosuk): We should zero out the rest of the scheduler
            # metadata to guarantee the correctness. Otherwise, some thread
            # blocks may use the invalid scheduler metadata and overwrite the
            # output buffer.
            self.scheduler_metadata[n:] = 0
            return self.scheduler_metadata[:n]
        return scheduler_metadata

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.model_config = vllm_config.model_config
        self.parallel_config = vllm_config.parallel_config
        self.cache_config = vllm_config.cache_config
        self.compilation_config = vllm_config.compilation_config
        self.attention_config = vllm_config.attention_config

        self.num_heads_q = get_num_attention_heads_from_layers(
            vllm_config, layer_names
        ) or self.model_config.get_num_attention_heads(self.parallel_config)
        self.num_heads_kv = kv_cache_spec.num_kv_heads
        self.kv_cache_dtype = kv_cache_spec.dtype
        self.headdim = kv_cache_spec.head_size
        self.block_size = kv_cache_spec.block_size

        self.max_num_splits = 0  # No upper bound on the number of splits.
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
                    head_size=self.headdim,
                    head_size_v=getattr(kv_cache_spec, "head_size_v", None),
                    fp8_kv_cache=(
                        kv_cache_spec.kv_quant_mode == KVQuantMode.FP8_PER_TENSOR
                    ),
                )
            }
        # FA3 layers need the AOT scheduler metadata under full CUDA graphs.
        self.aot_schedule = 3 in fa_versions

        self.use_doc_segments = any(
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

        self.dcp_world_size, self.dcp_rank = get_dcp_world_size_and_rank(
            kv_cache_spec.dcp_sharded
        )
        # Replicated queries already hold every head in the DCP group.
        replicates_q = any(layer.replicates_q for layer in layers.values())
        self.num_gathered_q_heads = self.num_heads_q * (
            1 if replicates_q else self.dcp_world_size
        )

        # Fused draft decode reuses the captured metadata object across draft
        # steps. For DCP, build-time host-side decisions such as
        # skip_dcp_context_attention() can change the metadata shape/control
        # path (for example max_dcp_context_kv_len), and those Python-side
        # fields are not refreshed in-place between graph replays. Keep the
        # fused path disabled until DCP gets a full replay-safe refresh model.
        self.supports_draft_decode_metadata_update = self.dcp_world_size == 1

        # FA2 has no tile scheduler: its grid is ceil(max_seqlen_q / 64) CTAs
        # per request, so decodes in a mixed batch launch mostly empty CTAs and
        # miss the max_seqlen_q=1 packed-GQA/split-KV path. Run them separately.
        self.split_mixed_batch = (
            fa_versions == {2}
            and self.dcp_world_size == 1
            and not current_platform.is_xpu()
        )

        self.cp_kv_cache_interleave_size = (
            self.parallel_config.cp_kv_cache_interleave_size
        )

        self.use_full_cuda_graph = (
            self.compilation_config.cudagraph_mode.has_full_cudagraphs()
        )
        self.max_cudagraph_size = self.compilation_config.max_cudagraph_capture_size

        if self.use_full_cuda_graph and self.aot_schedule:
            # FA3 scheduler_metadata size: 1 + round_up(batch_size, 4) * 4
            # The +1 is for the tile_count_semaphore (synchronization).
            # The 4 slots per batch element (num_prepare_batch_vectors) are:
            #   prepare_varlen + dynamic_split + sort_batches + head_swizzle
            # See: https://github.com/vllm-project/flash-attention/blob/5824e6e/hopper/flash_api.cpp#L664-L671
            max_batch_size = max(
                vllm_config.scheduler_config.max_num_seqs,
                self.max_cudagraph_size or 0,
            )
            self.scheduler_metadata = torch.zeros(
                1 + round_up(max_batch_size, 4) * 4,
                dtype=torch.int32,
                device=self.device,
            )
            # When using cuda graph, we need to set the upper bound of the
            # number of splits so that large enough intermediate buffers are
            # pre-allocated during capture.
            self.max_num_splits = (
                self.attention_config.flash_attn_max_num_splits_for_cuda_graph
            )

        self.head_size_v = getattr(kv_cache_spec, "head_size_v", None) or self.headdim
        self._bi_fixed_split_stride, self._bi_max_num_splits = _resolve_bi_fixed_split(
            vllm_config,
            fa_versions=fa_versions,
            dcp_world_size=self.dcp_world_size,
            num_heads_q=self.num_heads_q,
            headdim=self.headdim,
            head_size_v=self.head_size_v,
            block_size=self.block_size,
            kv_cache_is_bf16=self.kv_cache_dtype == torch.bfloat16,
            use_doc_segments=self.use_doc_segments,
            layers_eligible=not layers
            or all(_is_bi_fixed_split_layer(layer.impl) for layer in layers.values()),
            reserve_workspace=True,
        )

        if self.dcp_world_size > 1:
            max_num_reqs = vllm_config.scheduler_config.max_num_seqs
            self._dcp_context_kv_lens = torch.zeros(
                max_num_reqs,
                dtype=torch.int32,
                device=self.device,
            )

        # Sliding window size to be used with the AOT scheduler will be
        # populated on first build() call.
        self.aot_sliding_window: tuple[int, int] | None = None

        # R-SWA: persistent CUDA-graph-safe buffers owned by this builder.
        self.rswa_window: int | None = self.model_config.rswa_window
        self.persistent_rswa_prefix_lens: torch.Tensor | None = None
        self.persistent_rswa_window_tensor: torch.Tensor | None = None
        if self.rswa_window is not None:
            max_num_reqs = vllm_config.scheduler_config.max_num_seqs
            self.persistent_rswa_prefix_lens = torch.zeros(
                max_num_reqs, dtype=torch.int32, device=self.device
            )
            self.persistent_rswa_window_tensor = torch.tensor(
                [self.rswa_window], dtype=torch.int32, device=self.device
            )

        # mm_prefix: persistent staging + device buffers owned by this builder,
        # sized by scheduled query tokens so build() never allocates.
        self.mm_prefix_query_ranges_cpu: torch.Tensor | None = None
        self.mm_prefix_query_ranges_np: np.ndarray | None = None
        self.mm_prefix_query_ranges_gpu: torch.Tensor | None = None
        if self.model_config.is_mm_prefix_lm and not self.use_doc_segments:
            max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
            self.mm_prefix_query_ranges_cpu = torch.empty(
                (max_num_tokens, 2), dtype=torch.int32, pin_memory=PIN_MEMORY
            )
            self.mm_prefix_query_ranges_np = self.mm_prefix_query_ranges_cpu.numpy()
            self.mm_prefix_query_ranges_gpu = torch.empty(
                (max_num_tokens, 2), dtype=torch.int32, device=self.device
            )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> FlashAttentionMetadata:
        """fast_build disables AOT scheduling, used when there will be few
        iterations i.e. spec-decode
        """
        if self.use_doc_segments and (
            segments := build_doc_range_segments(common_attn_metadata)
        ):
            common_attn_metadata = segments
        num_reqs = common_attn_metadata.num_reqs
        num_actual_tokens = common_attn_metadata.num_actual_tokens
        max_query_len = common_attn_metadata.max_query_len
        max_seq_len = common_attn_metadata.max_seq_len
        if envs.VLLM_BATCH_INVARIANT:
            max_seq_len = self.model_config.max_model_len
        query_start_loc = common_attn_metadata.query_start_loc
        seq_lens = common_attn_metadata.seq_lens
        block_table_tensor = common_attn_metadata.block_table_tensor
        slot_mapping = common_attn_metadata.slot_mapping
        causal = common_attn_metadata.causal

        # Disable AOT schedule for spec-decode proposer (not worth the overhead)
        # and for batch invariance (schedule varies with max_seqlen_q/k).
        aot_schedule = (
            self.aot_schedule and not fast_build and not envs.VLLM_BATCH_INVARIANT
        )

        if self.aot_sliding_window is None:
            self.aot_sliding_window = (-1, -1)
            # For the AOT scheduler we need the sliding window value to be
            # constant for all layers to. We have to populate this on the first
            # build() call so the layers are constructed (cannot populate)
            # in __init__.
            if aot_schedule or (self._bi_fixed_split_stride and not fast_build):
                sliding_window_configs = _get_sliding_window_configs(self.vllm_config)
                if len(sliding_window_configs) == 1:
                    sliding_window_config = sliding_window_configs.pop()
                    if sliding_window_config is not None:
                        self.aot_sliding_window = sliding_window_config
                elif len(sliding_window_configs) > 1:
                    self.aot_schedule = False
                    aot_schedule = False

        max_num_splits = 0  # 0 means use FA3's heuristics, not CG compatible
        if (
            self.use_full_cuda_graph
            and self.max_cudagraph_size is not None
            and num_actual_tokens <= self.max_cudagraph_size
        ):
            # NOTE(woosuk): Setting num_splits > 1 may increase the memory
            # usage, because the intermediate buffers of size [num_splits,
            # num_heads, num_tokens, head_size] are allocated. Therefore,
            # we only set num_splits when using cuda graphs.
            max_num_splits = self.max_num_splits

        fixed_split_size = 0
        split_workspace: tuple[torch.Tensor, torch.Tensor] | None = None
        if envs.VLLM_BATCH_INVARIANT:
            if (
                self._bi_fixed_split_stride
                and causal is True
                and not fast_build
                and self.aot_sliding_window == (-1, -1)
            ):
                assert num_reqs <= _FA3_BI_MAX_BATCH, (
                    f"num_reqs ({num_reqs}) exceeds FA3 fixed-split limit "
                    f"({_FA3_BI_MAX_BATCH})"
                )
                fixed_split_size = self._bi_fixed_split_stride
                if (
                    self.use_full_cuda_graph
                    and self.max_cudagraph_size is not None
                    and self._bi_max_num_splits > 1
                    and num_actual_tokens <= self.max_cudagraph_size
                ):
                    max_num_splits = self._bi_max_num_splits
                    aot_schedule = True
                    specs = _bi_split_workspace_specs(
                        max_num_splits,
                        self.num_heads_q,
                        self.max_cudagraph_size,
                        self.head_size_v,
                    )
                    if is_workspace_manager_initialized():
                        out_accum, lse_accum = (
                            current_workspace_manager().get_simultaneous(*specs)
                        )
                    else:
                        out_accum, lse_accum = (
                            torch.empty(s, dtype=d, device=self.device)
                            for s, d in specs
                        )
                    split_workspace = (out_accum, lse_accum)
                else:
                    max_seq_len = common_attn_metadata.max_seq_len
                    max_num_splits = max(1, cdiv(max_seq_len, fixed_split_size))
                    aot_schedule = False
            else:
                max_num_splits = 1

        max_dcp_context_kv_len = 0
        dcp_context_kv_lens = None
        num_decode_reqs = 0
        num_prefill_reqs = 0
        num_decode_tokens = 0
        num_prefill_tokens = 0

        if self.dcp_world_size > 1:
            query_lens = query_start_loc[1:] - query_start_loc[:-1]
            context_kv_lens = seq_lens - query_lens
            local_context_kv_lens = get_dcp_local_seq_lens(
                context_kv_lens,
                self.dcp_world_size,
                self.dcp_rank,
                self.cp_kv_cache_interleave_size,
            )
            self._dcp_context_kv_lens[:num_reqs] = local_context_kv_lens
            self._dcp_context_kv_lens[num_reqs:] = 0
            dcp_context_kv_lens = self._dcp_context_kv_lens[:num_reqs]

            skip_dcp_context_attention = False
            if common_attn_metadata.seq_lens_cpu_upper_bound is not None:
                query_lens_cpu = (
                    common_attn_metadata.query_start_loc_cpu[1 : num_reqs + 1]
                    - common_attn_metadata.query_start_loc_cpu[:num_reqs]
                )
                context_kv_lens_cpu = (
                    common_attn_metadata.seq_lens_cpu_upper_bound[:num_reqs]
                    - query_lens_cpu
                )
                skip_dcp_context_attention = should_skip_dcp_context_attention(
                    context_kv_lens_cpu
                )

            if max_query_len > 1:
                (
                    num_decode_reqs,
                    num_prefill_reqs,
                    num_decode_tokens,
                    num_prefill_tokens,
                ) = split_dcp_context_queries(
                    common_attn_metadata.query_start_loc_cpu,
                    common_attn_metadata.seq_lens_cpu_upper_bound,
                    max_query_len,
                    num_actual_tokens,
                )

            # After DCP distribution, the maximum number of tokens for any rank is
            # ceil(L / (N * I)) * I, where L is max_seq_len, N is dcp_world_size,
            # and I is cp_kv_cache_interleave_size.
            # This eliminates GPU->CPU sync while minimizing workspace over-allocation.
            if skip_dcp_context_attention:
                max_dcp_context_kv_len = 0
                scheduler_metadata = None
            else:
                num_partitions = self.dcp_world_size * self.cp_kv_cache_interleave_size
                max_dcp_context_kv_len = (
                    (max_seq_len + num_partitions - 1) // num_partitions
                ) * self.cp_kv_cache_interleave_size

                scheduler_metadata = self._get_scheduler_metadata(
                    aot_schedule=aot_schedule,
                    batch_size=num_reqs,
                    cu_query_lens=query_start_loc,
                    max_query_len=max_query_len,
                    seqlens=dcp_context_kv_lens,
                    max_seq_len=max_dcp_context_kv_len,
                    causal=False,
                    max_num_splits=max_num_splits,
                )
        else:
            scheduler_metadata = self._get_scheduler_metadata(
                aot_schedule=aot_schedule,
                batch_size=num_reqs,
                cu_query_lens=query_start_loc,
                max_query_len=max_query_len,
                seqlens=seq_lens,
                max_seq_len=max_seq_len,
                causal=causal,
                max_num_splits=max_num_splits,
                fixed_split_size=fixed_split_size,
            )
        scheduler_metadata = self._store_scheduler_metadata(scheduler_metadata)

        num_split_decodes = 0
        prefill_query_start_loc = None
        if self.split_mixed_batch and max_query_len > 1:
            (
                num_split_decodes,
                num_split_prefills,
                num_split_decode_tokens,
                _,
            ) = split_decodes_and_prefills(common_attn_metadata, decode_threshold=1)
            if num_split_decodes and num_split_prefills:
                assert num_split_decode_tokens == num_split_decodes
                # Safe wrt CUDA graphs: FA2 uses UNIFORM_BATCH, so mixed
                # batches are never captured or replayed in a FULL CUDA graph.
                prefill_query_start_loc = (
                    query_start_loc[num_split_decodes:] - num_split_decodes
                )
            else:
                num_split_decodes = 0

        if isinstance(causal, torch.Tensor) and causal.dtype != torch.int32:
            raise ValueError(
                f"Per-request causal tensor must be int32, got {causal.dtype}. "
                "Casting here would allocate a fresh tensor each build() and "
                "break FULL CUDA graph replay; allocate the buffer as int32."
            )

        attn_metadata = FlashAttentionMetadata(
            num_actual_tokens=num_actual_tokens,
            max_query_len=max_query_len,
            query_start_loc=query_start_loc,
            max_seq_len=max_seq_len,
            seq_lens=seq_lens,
            block_table=block_table_tensor,
            slot_mapping=slot_mapping,
            max_dcp_context_kv_len=max_dcp_context_kv_len,
            dcp_context_kv_lens=dcp_context_kv_lens,
            num_decode_reqs=num_decode_reqs,
            num_prefill_reqs=num_prefill_reqs,
            num_decode_tokens=num_decode_tokens,
            num_prefill_tokens=num_prefill_tokens,
            num_split_decodes=num_split_decodes,
            prefill_query_start_loc=prefill_query_start_loc,
            scheduler_metadata=scheduler_metadata,
            max_num_splits=max_num_splits,
            fixed_split_size=fixed_split_size,
            split_workspace=split_workspace,
            causal=causal,
        )

        # Compute mm_prefix range tensor if the batch contains
        # multimodal tokens with bidirectional ranges.  Built for every FA
        # group; Gemma4 nulls the field for its non-sliding layers.
        mm_ranges = common_attn_metadata.mm_req_doc_ranges
        if mm_ranges is not None and self.mm_prefix_query_ranges_np is not None:
            # The upper bound is exact for prefill rows, which is where
            # mm_prefix ranges live; decode rows only ever get an optimistic
            # (larger) context, moving them further past every range.
            assert common_attn_metadata.seq_lens_cpu_upper_bound is not None, (
                "mm_prefix requires seq_lens_cpu_upper_bound"
            )
            num_mm_tokens = fill_mm_prefix_query_ranges(
                self.mm_prefix_query_ranges_np,
                mm_ranges,
                common_attn_metadata.query_start_loc_cpu,
                common_attn_metadata.seq_lens_cpu_upper_bound,
            )
            if num_mm_tokens > 0:
                assert self.mm_prefix_query_ranges_cpu is not None
                assert self.mm_prefix_query_ranges_gpu is not None
                mm_query_ranges = self.mm_prefix_query_ranges_gpu[:num_mm_tokens]
                mm_query_ranges.copy_(
                    self.mm_prefix_query_ranges_cpu[:num_mm_tokens],
                    non_blocking=True,
                )
                attn_metadata.mm_prefix_query_range_tensor = mm_query_ranges

        # R-SWA: copy prefix lengths into persistent buffers (outside the
        # compiled region) so forward() never allocates during CUDA graph
        # capture.  rswa_window is a static model config scalar read here.
        if (
            self.rswa_window is not None
            and common_attn_metadata.rswa_prefix_lens is not None
        ):
            assert self.persistent_rswa_prefix_lens is not None
            assert self.persistent_rswa_window_tensor is not None
            src = common_attn_metadata.rswa_prefix_lens
            rswa_prefix_lens = self.persistent_rswa_prefix_lens[:num_reqs]
            rswa_prefix_lens.copy_(src[:num_reqs], non_blocking=True)
            attn_metadata.rswa_prefix_lens = rswa_prefix_lens
            attn_metadata.rswa_window = self.rswa_window
            attn_metadata.rswa_window_tensor = self.persistent_rswa_window_tensor

        return attn_metadata

    def update_block_table(
        self,
        metadata: FlashAttentionMetadata,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> FlashAttentionMetadata:
        new_metadata = copy.copy(metadata)
        new_metadata.block_table = blk_table
        new_metadata.slot_mapping = slot_mapping
        return new_metadata

    def update_draft_decode_metadata(self, metadata: FlashAttentionMetadata) -> None:
        if metadata.scheduler_metadata is None:
            return

        num_reqs = metadata.num_decode_reqs or metadata.seq_lens.shape[0]

        assert self.dcp_world_size == 1

        scheduler_metadata = self._get_scheduler_metadata(
            aot_schedule=True,
            batch_size=num_reqs,
            cu_query_lens=metadata.query_start_loc,
            max_query_len=metadata.max_query_len,
            seqlens=metadata.seq_lens,
            max_seq_len=metadata.max_seq_len,
            causal=metadata.causal,
            max_num_splits=metadata.max_num_splits,
        )

        metadata.scheduler_metadata = self._store_scheduler_metadata(scheduler_metadata)


class FlashAttentionImpl(AttentionImpl):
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
        if alibi_slopes is not None:
            alibi_slopes = torch.tensor(alibi_slopes, dtype=torch.float32)
        self.alibi_slopes = alibi_slopes
        if sliding_window is None:
            self.sliding_window = (-1, -1)
        elif attn_type == AttentionType.ENCODER_ONLY:
            self.sliding_window = (sliding_window - 1, sliding_window - 1)
        else:
            self.sliding_window = (sliding_window - 1, 0)
        self.kv_cache_dtype = kv_cache_dtype
        if logits_soft_cap is None:
            # In flash-attn, setting logits_soft_cap as 0 means no soft cap.
            logits_soft_cap = 0
        self.logits_soft_cap = logits_soft_cap
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

        self.num_queries_per_kv = self.num_heads // self.num_kv_heads

        self.attn_type = attn_type
        vllm_config = get_current_vllm_config_or_none()
        self.vllm_flash_attn_version = get_flash_attn_version(
            requires_alibi=alibi_slopes is not None,
            head_size=head_size,
            has_sinks=sinks is not None,
            requires_softcap=bool(self.logits_soft_cap),
            fp8_kv_cache=self.kv_quant_mode == KVQuantMode.FP8_PER_TENSOR,
        )
        logger.info_once(
            "Using FlashAttention version %s",
            self.vllm_flash_attn_version,
        )
        # Cache the batch invariant result for use in forward passes
        self.batch_invariant_enabled = envs.VLLM_BATCH_INVARIANT
        self._vllm_config = vllm_config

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

        dcp_a2a = (
            vllm_config is not None
            and vllm_config.parallel_config.decode_context_parallel_size > 1
            and vllm_config.parallel_config.dcp_comm_backend == "a2a"
        )
        self.dcp_combine = dcp_a2a_lse_reduce if dcp_a2a else cp_lse_ag_out_rs

        self._dcp_dtype: torch.dtype | None = None
        self._dcp_max_num_tokens: int = 0
        if vllm_config is not None and self.dcp_world_size > 1:
            self._dcp_dtype = vllm_config.model_config.dtype
            self._dcp_max_num_tokens = (
                vllm_config.scheduler_config.max_num_batched_tokens
            )

    def _descale(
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
        # A (1, 1) expanded view (one sequence, one KV head per rank) counts
        # as contiguous, so FA4 skips its copy and its CuTe layout check then
        # rejects the zero stride.
        return canonicalize_singleton_dim_strides(scale.expand(shape))

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass with FlashAttention.

        Args:
            layer: The attention layer, providing the q/k/v quantization scales.
            query: shape = [num_tokens, num_heads, head_size]
            key: shape = [num_tokens, num_kv_heads, head_size]
            value: shape = [num_tokens, num_kv_heads, head_size]
            kv_cache: shape =
                [num_blocks, num_kv_heads, block_size, 2 * head_size]
            attn_metadata: Metadata for attention.
            output: Tensor that the attention result is written into.
            output_scale: Scale for fused output quantization; not supported
                by this backend.
            output_block_scale: Block scale for fused output quantization;
                not supported by this backend.

        Returns:
            shape = [num_tokens, num_heads * head_size]
        NOTE: FP8 quantization, flash-attn expect the size of
              {q,k,v}_descale to be (num_sequences, num_kv_heads).
              We use torch's .expand() to avoid duplicating values

        """
        assert self.vllm_flash_attn_version is not None, (
            "FlashAttention version not detected."
        )

        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "fused output quantization is not yet supported for FlashAttentionImpl"
            )

        if attn_metadata is None:
            # Profiling run: pre-reserve the shared BI split-KV workspace so
            # memory_profiling and _reserve_dbo_workspaces() account for it.
            if self.batch_invariant_enabled and self._vllm_config is not None:
                kv_is_bf16 = (
                    not is_quantized_kv_cache(self.kv_cache_dtype)
                    and kv_cache_dtype_str_to_dtype(
                        self.kv_cache_dtype, self._vllm_config.model_config
                    )
                    == torch.bfloat16
                )
                _resolve_bi_fixed_split(
                    self._vllm_config,
                    fa_versions={self.vllm_flash_attn_version},
                    dcp_world_size=self.dcp_world_size,
                    num_heads_q=self.num_heads,
                    headdim=self.head_size,
                    head_size_v=self.head_size,
                    block_size=self._vllm_config.cache_config.block_size,
                    kv_cache_is_bf16=kv_is_bf16,
                    layers_eligible=_is_bi_fixed_split_layer(self),
                    reserve_workspace=True,
                )
            return output.fill_(0)

        attn_type = self.attn_type

        # IMPORTANT!
        # NOTE(woosuk): With piece-wise CUDA graphs, this method is executed in
        # eager-mode PyTorch. Thus, we need to be careful about any CPU overhead
        # in this method. For example, `view` and `slice` (or `[:n]`) operations
        # are surprisingly slow even in the case they do not invoke any GPU ops.
        # Minimize the PyTorch ops in this method as much as possible.
        # Whenever making a change in this method, please benchmark the
        # performance to make sure it does not introduce any overhead.

        num_actual_tokens = attn_metadata.num_actual_tokens

        # Handle encoder attention differently - no KV cache needed
        if attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            # For encoder attention,
            # we use direct Q, K, V tensors without caching
            return self._forward_encoder_attention(
                query[:num_actual_tokens],
                key[:num_actual_tokens],
                value[:num_actual_tokens],
                output[:num_actual_tokens],
                attn_metadata,
                layer,
            )

        # (B, H, N, 2*D) -> ((B, N, H, D), (B, N, H, D))
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        # Fix degenerate strides on size-1 dims (e.g. num_kv_heads=1 with TP).
        # FA3/4 on H100+ uses TMA, which requires ≥16-byte stride alignment.
        # See vllm.utils.torch_utils.canonicalize_singleton_dim_strides.
        fixed_k = canonicalize_singleton_dim_strides(key_cache)
        fixed_v = canonicalize_singleton_dim_strides(value_cache)
        if fixed_k is not key_cache or fixed_v is not value_cache:
            logger.debug(
                "Canonicalized degenerate KV cache strides (FlashAttention): "
                "shape=%s, key strides before=%s after=%s, "
                "value strides before=%s after=%s",
                key_cache.shape,
                key_cache.stride(),
                fixed_k.stride(),
                value_cache.stride(),
                fixed_v.stride(),
            )
        key_cache, value_cache = fixed_k, fixed_v

        if is_quantized_kv_cache(self.kv_cache_dtype):
            # queries are quantized in the attention layer
            key_cache = key_cache.view(current_platform.fp8_dtype())
            value_cache = value_cache.view(current_platform.fp8_dtype())

        cu_seqlens_q = attn_metadata.query_start_loc
        seqused_k = attn_metadata.seq_lens
        max_seqlen_q = attn_metadata.max_query_len
        max_seqlen_k = attn_metadata.max_seq_len
        block_table = attn_metadata.block_table
        scheduler_metadata = attn_metadata.scheduler_metadata

        descale_shape = (cu_seqlens_q.shape[0] - 1, self.num_kv_heads)
        q_descale = (
            self._descale(layer._q_scale, layer._q_scale_float, descale_shape)
            if self.supports_quant_query_input
            else None
        )
        k_descale = self._descale(layer._k_scale, layer._k_scale_float, descale_shape)
        v_descale = self._descale(layer._v_scale, layer._v_scale_float, descale_shape)

        if self.dcp_world_size > 1:
            self._forward_with_dcp(
                query[:num_actual_tokens],
                key[:num_actual_tokens],
                value[:num_actual_tokens],
                key_cache,
                value_cache,
                output[:num_actual_tokens],
                attn_metadata,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
            )
            return output
        else:
            causal = attn_metadata.causal
            is_dynamic_causal = isinstance(causal, torch.Tensor)

            # The layer's own window wins over the group's: one KV cache
            # group can hold both windowed and global layers (e.g. Gemma-3
            # with the hybrid KV cache manager disabled), and the group spec
            # cannot describe both.
            window = _maybe_symmetrize_window(self.sliding_window, causal)
            sliding_window_size: list[int] | None = (
                list(window) if window is not None else None
            )

            mm_prefix_query_ranges = attn_metadata.mm_prefix_query_range_tensor
            mm_mask_mod = None
            mm_aux = None
            bidir_kwargs: dict[str, Any] = {}
            if (
                mm_prefix_query_ranges is not None
                and layer.use_mm_prefix
                and not is_dynamic_causal
                and causal is True
            ):
                if current_platform.is_xpu():
                    bidir_kwargs["bidir_range"] = mm_prefix_query_ranges
                    bidir_kwargs["bidir_clamp"] = bool(
                        getattr(layer, "mm_prefix_clamp_sliding_window", False)
                        and self.sliding_window is not None
                        and self.sliding_window[0] >= 0
                    )
                elif self.vllm_flash_attn_version == 4:
                    # Triton convention: 1 + window_size[0]. Global layers store
                    # (-1, -1) → sw stays None.
                    layer_window = self.sliding_window
                    sw_val = (
                        1 + layer_window[0]
                        if layer_window is not None and layer_window[0] >= 0
                        else None
                    )
                    # Gemma4: also clamp the bidirectional block to the
                    # sliding window when the layer opts in
                    # (mm_prefix_clamp_sliding_window flag from PR #47217).
                    mm_clamp_sw = 0
                    if (
                        getattr(layer, "mm_prefix_clamp_sliding_window", False)
                        and sw_val is not None
                    ):
                        mm_clamp_sw = sw_val
                    mm_mask_mod = _make_mm_prefix_mask_mod(
                        sliding_window=mm_clamp_sw,
                        sliding_window_left=sw_val,
                    )
                    mm_aux = [mm_prefix_query_ranges, attn_metadata.query_start_loc]
                    # mm_prefix is (causal ∧ window) ∨ bidirectional-range —
                    # not ⊆ causal. FA #155 stopped auto-clearing causal/local
                    # when mask_mod is set, so the caller must disable them or
                    # the built-in causal path shorts out / clips the mask_mod.
                    causal = False
                    sliding_window_size = None

            # R-SWA: use CuTE-DSL mask_mod on FA4 for exact token-level
            # mask without block-size approximation.  The mask_mod encodes
            # "causal AND (kv < prefix_len OR q - kv < rswa_window)", which
            # supersedes any FA-layer sliding_window_size parameter.
            rswa_mask_mod_fn = None
            rswa_aux = None
            if (
                attn_metadata.rswa_prefix_lens is not None
                and self.vllm_flash_attn_version == 4
                and not is_dynamic_causal
            ):
                rswa_mask_mod_fn = _make_rswa_mask_mod()
                rswa_aux = [
                    attn_metadata.rswa_prefix_lens.to(torch.int32),
                    attn_metadata.rswa_window_tensor,  # pre-allocated CUDA tensor
                ]
                # mask_mod fully expresses R-SWA; disable FA's own window.
                sliding_window_size = None

            dynamic_causal = None
            if isinstance(causal, torch.Tensor):
                fa_version = self.vllm_flash_attn_version
                if fa_version != 4 and not (
                    current_platform.is_xpu() and fa_version == 2
                ):
                    raise NotImplementedError(
                        "Per-sequence causal requires FA4 or XPU FA2. "
                        f"Current version: FA{fa_version}"
                    )
                dynamic_causal = causal
                has_window = (
                    sliding_window_size is not None and sliding_window_size[1] >= 0
                )
                causal = not has_window

            if num_decodes := attn_metadata.num_split_decodes:
                assert attn_metadata.prefill_query_start_loc is not None
                assert dynamic_causal is None and rswa_aux is None and mm_aux is None
                for tokens, seg_cu_seqlens_q, seg_max_seqlen_q, reqs in (
                    (
                        slice(0, num_decodes),
                        cu_seqlens_q[: num_decodes + 1],
                        1,
                        slice(None, num_decodes),
                    ),
                    (
                        slice(num_decodes, num_actual_tokens),
                        attn_metadata.prefill_query_start_loc,
                        max_seqlen_q,
                        slice(num_decodes, None),
                    ),
                ):
                    _FA4_DENSE_ATTENTION_KERNEL(
                        q=query[tokens],
                        k=key_cache,
                        v=value_cache,
                        out=output[tokens],
                        cu_seqlens_q=seg_cu_seqlens_q,
                        max_seqlen_q=seg_max_seqlen_q,
                        seqused_k=seqused_k[reqs],
                        max_seqlen_k=max_seqlen_k,
                        softmax_scale=self.scale,
                        causal=causal,
                        alibi_slopes=self.alibi_slopes,
                        window_size=sliding_window_size,
                        block_table=block_table[reqs],
                        softcap=self.logits_soft_cap,
                        scheduler_metadata=scheduler_metadata,
                        fa_version=self.vllm_flash_attn_version,
                        q_descale=q_descale[reqs] if q_descale is not None else None,
                        k_descale=k_descale[reqs] if k_descale is not None else None,
                        v_descale=v_descale[reqs] if v_descale is not None else None,
                        num_splits=attn_metadata.max_num_splits,
                        s_aux=self.sinks,
                    )
                return output

            if attn_metadata.fixed_split_size > 0:
                bidir_kwargs["split_workspace"] = attn_metadata.split_workspace
                bidir_kwargs["fixed_split_size"] = attn_metadata.fixed_split_size

            _FA4_DENSE_ATTENTION_KERNEL(
                q=query[:num_actual_tokens],
                k=key_cache,
                v=value_cache,
                out=output[:num_actual_tokens],
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=max_seqlen_q,
                seqused_k=seqused_k,
                max_seqlen_k=max_seqlen_k,
                softmax_scale=self.scale,
                causal=causal,
                alibi_slopes=self.alibi_slopes,
                window_size=sliding_window_size,
                block_table=block_table,
                softcap=self.logits_soft_cap,
                scheduler_metadata=scheduler_metadata,
                fa_version=self.vllm_flash_attn_version,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
                dynamic_causal=dynamic_causal,
                num_splits=attn_metadata.max_num_splits,
                s_aux=self.sinks,
                mask_mod=rswa_mask_mod_fn or mm_mask_mod,
                aux_tensors=rswa_aux or mm_aux,
                **bidir_kwargs,
            )
            return output

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        if self.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            # For encoder attention,
            # we use direct Q, K, V tensors without caching
            return

        # Scatter write into the KV cache using slot_mapping indices.
        # No TMA kernel is invoked here, so stride canonicalization is not needed.
        # (B, H, N, 2*D) -> ((B, N, H, D), (B, N, H, D))
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)

        # Reshape the input keys and values and store them in the cache.
        # Skip this if sharing KV cache with an earlier attention layer.
        # NOTE(woosuk): Here, key and value are padded while slot_mapping is
        # not padded. However, we don't need to do key[:num_actual_tokens]
        # and value[:num_actual_tokens] because the reshape_and_cache_flash
        # op uses the slot_mapping's shape to determine the number of
        # actual tokens.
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

    def _forward_with_dcp(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        q_descale: torch.Tensor | None = None,
        k_descale: torch.Tensor | None = None,
        v_descale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self.vllm_flash_attn_version is not None, (
            "FlashAttention version not detected."
        )

        cu_seqlens_q = attn_metadata.query_start_loc
        max_seqlen_q = attn_metadata.max_query_len
        block_table = attn_metadata.block_table

        query = query.contiguous()
        n = query.shape[0]
        # A query that already holds the DCP group's heads needs no gathering;
        # its local attention covers them all and keeps this rank's.
        num_heads = output.shape[1]
        replicates_q = query.shape[1] != num_heads
        local_heads = slice(self.dcp_rank * num_heads, (self.dcp_rank + 1) * num_heads)
        has_context = attn_metadata.max_dcp_context_kv_len != 0
        dcp_out_workspaces = []
        if has_context or replicates_q:
            dcp_out_spec = (
                (
                    max(n, self._dcp_max_num_tokens),
                    num_heads * self.dcp_world_size,
                    output.shape[-1],
                ),
                self._dcp_dtype,
            )
            dcp_out_workspaces = current_workspace_manager().get_simultaneous(
                *[dcp_out_spec] * (has_context + replicates_q)
            )
        local_out = dcp_out_workspaces[-1][:n] if replicates_q else output
        if not has_context:
            flash_attn_varlen_func(
                q=query,
                k=key,
                v=value,
                out=local_out,
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=max_seqlen_q,
                cu_seqlens_k=cu_seqlens_q,
                max_seqlen_k=max_seqlen_q,
                softmax_scale=self.scale,
                causal=attn_metadata.causal,
                alibi_slopes=self.alibi_slopes,
                window_size=list(self.sliding_window)
                if self.sliding_window is not None
                else None,
                softcap=self.logits_soft_cap,
                return_softmax_lse=True,
                fa_version=self.vllm_flash_attn_version,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
                num_splits=attn_metadata.max_num_splits,
                s_aux=self.sinks,
            )
            if replicates_q:
                output.copy_(local_out[:, local_heads])
            return output

        query_across_dcp = (
            query if replicates_q else get_dcp_group().all_gather(query, dim=1)
        )
        sliding_window_size = (
            list(self.sliding_window) if self.sliding_window is not None else None
        )
        num_reqs = cu_seqlens_q.shape[0] - 1
        num_decodes = attn_metadata.num_decode_reqs
        num_context_prefills = attn_metadata.num_prefill_reqs
        num_decode_tokens = attn_metadata.num_decode_tokens
        num_context_prefill_tokens = attn_metadata.num_prefill_tokens
        split_dcp_context = should_split_fa2_dcp_context_attention(
            self.vllm_flash_attn_version,
            max_seqlen_q,
            num_reqs,
            num_decodes,
            num_context_prefills,
        )
        dcp_context_out = dcp_out_workspaces[0][:n]

        if split_dcp_context:
            # TODO: Remove this DCP + FA2 mixed decode/prefill workaround once
            # FA4 supports this Qwen3.5 shape.
            assert attn_metadata.dcp_context_kv_lens is not None
            assert attn_metadata.max_dcp_context_kv_len is not None
            assert self.vllm_flash_attn_version is not None
            context_attn_out, context_lse = run_split_fa2_dcp_context_attention(
                flash_attn_varlen_func,
                query_across_dcp,
                key_cache,
                value_cache,
                dcp_context_out,
                cu_seqlens_q,
                max_seqlen_q,
                attn_metadata.dcp_context_kv_lens,
                attn_metadata.max_dcp_context_kv_len,
                self.scale,
                self.alibi_slopes,
                sliding_window_size,
                block_table,
                self.logits_soft_cap,
                self.vllm_flash_attn_version,
                q_descale,
                k_descale,
                v_descale,
                attn_metadata.max_num_splits,
                num_heads,
                self.dcp_world_size,
                num_decodes,
                num_context_prefills,
                num_decode_tokens,
                num_context_prefill_tokens,
            )
        else:
            context_attn_out, context_lse = flash_attn_varlen_func(
                q=query_across_dcp,
                k=key_cache,
                v=value_cache,
                out=dcp_context_out,
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=max_seqlen_q,
                seqused_k=attn_metadata.dcp_context_kv_lens,
                max_seqlen_k=attn_metadata.max_dcp_context_kv_len,
                softmax_scale=self.scale,
                causal=False,
                alibi_slopes=self.alibi_slopes,
                window_size=sliding_window_size,
                block_table=block_table,
                softcap=self.logits_soft_cap,
                return_softmax_lse=True,
                scheduler_metadata=attn_metadata.scheduler_metadata,
                fa_version=self.vllm_flash_attn_version,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
                num_splits=attn_metadata.max_num_splits,
            )
        # FA returns LSE in shape [ H, B ] but DCP combine wants [ B, H ]
        context_attn_out_cor, context_lse_cor = self.dcp_combine(
            context_attn_out,
            context_lse.transpose(0, 1),
            get_dcp_group(),
            return_lse=True,
        )
        # Reduce-scatter can leave a noncanonical head stride on a single head.
        if num_heads == 1:
            context_attn_out_cor = canonicalize_singleton_dim_strides(
                context_attn_out_cor
            )
        context_lse_cor = context_lse_cor.transpose(0, 1).contiguous()

        # Include sinks only in the new-token partition so the merged
        # softmax denominator counts each sink once.
        query_attn_out, query_lse = flash_attn_varlen_func(
            q=query,
            k=key,
            v=value,
            out=local_out,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            cu_seqlens_k=cu_seqlens_q,
            max_seqlen_k=max_seqlen_q,
            softmax_scale=self.scale,
            causal=attn_metadata.causal,
            alibi_slopes=self.alibi_slopes,
            window_size=sliding_window_size,
            softcap=self.logits_soft_cap,
            return_softmax_lse=True,
            fa_version=self.vllm_flash_attn_version,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            num_splits=attn_metadata.max_num_splits,
            s_aux=self.sinks,
        )
        if replicates_q:
            query_attn_out = query_attn_out[:, local_heads].contiguous()
            query_lse = query_lse[local_heads].contiguous()
        assert context_attn_out_cor.shape == query_attn_out.shape
        assert context_lse_cor.shape == query_lse.shape
        merge_attn_states(
            output,
            context_attn_out_cor,
            context_lse_cor,
            query_attn_out,
            query_lse,
        )

    def _forward_encoder_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        layer: torch.nn.Module,
    ) -> torch.Tensor:
        """Forward pass for encoder attention without KV cache.

        Args:
            query: shape = [num_encoder_tokens, num_heads, head_size]
            key: shape = [num_encoder_tokens, num_kv_heads, head_size]
            value: shape = [num_encoder_tokens, num_kv_heads, head_size]
            output: shape = [num_encoder_tokens, num_heads, head_size]
            attn_metadata: Encoder attention metadata
            layer: The attention layer

        """
        assert self.vllm_flash_attn_version is not None, (
            "FlashAttention version not detected."
        )

        # For encoder attention, process FP8 quantization if needed
        if is_quantized_kv_cache(self.kv_cache_dtype):
            raise NotImplementedError(
                "quantization is not supported for encoder attention"
            )

        # Use encoder-specific metadata for sequence information
        cu_seqlens_q = attn_metadata.query_start_loc
        cu_seqlens_k = attn_metadata.query_start_loc
        max_seqlen_q = attn_metadata.max_query_len
        max_seqlen_k = attn_metadata.max_query_len

        descale_shape = (
            cu_seqlens_q.shape[0] - 1,  # type: ignore[union-attr]
            self.num_kv_heads,
        )

        # Call flash attention directly on Q, K, V tensors
        sliding_window_size = (
            list(self.sliding_window) if self.sliding_window is not None else None
        )
        flash_attn_varlen_func(
            q=query,
            k=key,
            v=value,
            out=output,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=self.scale,
            causal=False,  # Encoder attention is bidirectional
            alibi_slopes=self.alibi_slopes,
            window_size=sliding_window_size,
            softcap=self.logits_soft_cap,
            fa_version=self.vllm_flash_attn_version,
            q_descale=layer._q_scale.expand(descale_shape)  # type: ignore[operator]
            if self.supports_quant_query_input
            else None,
            k_descale=layer._k_scale.expand(descale_shape),  # type: ignore[operator]
            v_descale=layer._v_scale.expand(descale_shape),  # type: ignore[operator]
            num_splits=1 if self.batch_invariant_enabled else 0,
            s_aux=self.sinks,
        )

        return output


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
