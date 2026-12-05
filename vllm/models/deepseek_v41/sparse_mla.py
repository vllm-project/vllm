# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 FlashMLA sparse and SWA backends."""

from typing import Any, ClassVar, Final

import torch

from vllm.config import VllmConfig
from vllm.config.cache import CacheDType
from vllm.distributed import get_pcp_group
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    CommonAttentionMetadata,
    MultipleOf,
    max_decode_query_len,
)
from vllm.v1.attention.backends.mla.compressor_utils import get_compressed_slot_mapping
from vllm.v1.attention.backends.mla.sparse_swa import (
    _LAYER_TYPE_C1A,
    _LAYER_TYPE_C2A,
    _LAYER_TYPE_SWAONLY,
    DeepseekSparseSWABackend,
)
from vllm.v1.kv_cache_interface import AttentionSpec, MLAAttentionSpec

# v4.1 per-layer compress ratios: 0 = pure sliding window, 1 = full-length
# compressed cache, 2 = ratio-2 compressed cache. Ratio-1 and ratio-2 layers
# both attend over indexer topk indices into a shared compressed cache but
# differ in compressed page block size (block_size // ratio), so each needs its
# own FlashMLA tile-scheduler plan.
_V41_LAYER_TYPES: dict[int, str] = {
    0: _LAYER_TYPE_SWAONLY,
    1: _LAYER_TYPE_C1A,
    2: _LAYER_TYPE_C2A,
}


def deepseek_v41_layer_type(compress_ratio: int) -> str:
    layer_type = _V41_LAYER_TYPES.get(compress_ratio)
    if layer_type is None:
        raise ValueError(
            f"Unsupported DeepSeek V4.1 compress_ratio={compress_ratio}; "
            "expected 0, 1, or 2."
        )
    return layer_type


class DeepseekV41SparseSWABackend(DeepseekSparseSWABackend):
    """SWA state base for v4.1.

    The shared backend classifies decode layer types by the v4.0 ratios
    (1 = SWA-only, 4, 128). v4.1 uses 0 / 1 / 2, so the set of tile-scheduler
    plans comes from the v4.1 topology. Under PCP, queries use this rank's
    slots and cache writes use the gathered ones.
    """

    def __init__(
        self,
        kv_cache_spec: MLAAttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
        block_table_width: int | None = None,
    ) -> None:
        super().__init__(
            kv_cache_spec, layer_names, vllm_config, device, block_table_width
        )
        pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        self.pcp_size: Final = pcp_size
        self.pcp_rank: Final = get_pcp_group().rank_in_group if pcp_size > 1 else 0
        # PCP batches hold up to two rank-local chunks per request.
        self.pcp_no_replay_start: Final = (
            torch.zeros(
                2 * vllm_config.scheduler_config.max_num_seqs + 1,
                dtype=torch.int32,
                device=device,
            )
            if pcp_size > 1
            else None
        )

    def _decode_layer_types(self) -> set[str]:
        compress_ratios = getattr(
            self.vllm_config.model_config.hf_config, "compress_ratios", None
        ) or [0]
        return {deepseek_v41_layer_type(int(ratio)) for ratio in compress_ratios}

    def prepare(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        for_cudagraph_capture: bool = False,
        replay_start: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> None:
        cm = common_attn_metadata
        if self.pcp_size == 1:
            super().prepare(cm, for_cudagraph_capture, replay_start, **kwargs)
            return
        local_cm = cm.replace(
            slot_mapping=cm.slot_mapping.chunk(self.pcp_size)[self.pcp_rank]
        )
        if replay_start is None:
            replay_start = self.pcp_no_replay_start
        super().prepare(local_cm, for_cudagraph_capture, replay_start, **kwargs)
        self.cache_slot_mapping = cm.slot_mapping
        assert local_cm.positions is not None
        self.cache_positions = get_pcp_group().all_gather(local_cm.positions, dim=0)


class DeepseekV4SparseMLABackend(AttentionBackend):
    """DeepSeek-V4.1 sparse-MLA backend base.

    Subclasses `AttentionBackend` directly (not the V3.2
    `FlashMLASparseBackend`): DeepSeek-V4.1 runs its own attention layer
    (`DeepseekV4Attention`), which reads this compressed cache's per-step state
    from the instance, so it does not reuse the V3.2 backend or impl, and only
    declares its own state, KV-cache layout, and the sparse-MLA capability
    flags.
    """

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "fp8_ds_mla",
        "fp8",  # alias for fp8_ds_mla
    ]

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [64 if current_platform.is_device_capability_family(90) else 128]

    @staticmethod
    def get_impl_cls() -> type[Any]:
        # DeepSeek-V4.1 runs its attention through ``DeepseekV4Attention.forward``,
        # not the generic ``Attention``/``MLAAttention`` layer, so the backend's
        # impl class is never instantiated.
        raise NotImplementedError(
            "DeepseekV4SparseMLABackend has no separate impl class; DeepSeek-V4.1 "
            "attention runs through DeepseekV4Attention."
        )

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        # DeepSeek V4 layout: 448 NoPE + 64 RoPE = 512.
        return [512]

    @classmethod
    def is_mla(cls) -> bool:
        return True

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major in [9, 10]

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
        block_table_width: int | None = None,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        self.pcp_size: Final = pcp_size
        self.pcp_rank: Final = get_pcp_group().rank_in_group if pcp_size > 1 else 0
        self.topk_tokens: Final = vllm_config.model_config.hf_config.index_topk
        self.block_size: Final = kv_cache_spec.block_size

        max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self._req_id_per_token_buf: Final = torch.empty(
            (max_num_batched_tokens,), dtype=torch.int32, device=device
        )

        assert isinstance(kv_cache_spec.tokens_per_state, int)
        compress_ratio = kv_cache_spec.tokens_per_state
        # Only kv-source layers own a compressed cache, and v4.1 compresses at
        # ratio 1 or 2.
        if compress_ratio not in (1, 2):
            raise ValueError(
                "DeepSeek V4.1 compressed-KV caches use compress_ratio 1 or 2; "
                f"got {compress_ratio}."
            )
        self.compress_ratio: Final = compress_ratio
        # Persistent for CUDA graph address stability.
        self._compressed_slot_mapping_buf: Final = (
            torch.empty(max_num_batched_tokens, dtype=torch.int64, device=device)
            if compress_ratio > 1
            else None
        )

    def get_cudagraph_support(self) -> AttentionCGSupport:
        return AttentionCGSupport.UNIFORM_BATCH

    def prepare(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        for_cudagraph_capture: bool = False,
        **kwargs: Any,
    ) -> None:
        cm = common_attn_metadata
        self.req_id_per_token = cm.token_to_req_indices(self._req_id_per_token_buf)

        slot_mapping = cm.slot_mapping
        if self._compressed_slot_mapping_buf is not None:
            local_slots = slot_mapping
            if self.pcp_size > 1:
                local_slots = slot_mapping.chunk(self.pcp_size)[self.pcp_rank]
            slot_mapping = get_compressed_slot_mapping(
                cm.num_actual_tokens,
                local_slots,
                cm.query_start_loc,
                cm.seq_lens,
                cm.block_table_tensor.clamp_(min=0),
                int(self.kv_cache_spec.num_states),
                self.compress_ratio,
                out=self._compressed_slot_mapping_buf,
            )
            if self.pcp_size > 1:
                slot_mapping = get_pcp_group().all_gather(
                    self._compressed_slot_mapping_buf[: local_slots.numel()], dim=0
                )

        self.num_reqs = cm.num_reqs
        self.max_query_len = cm.max_query_len
        self.max_seq_len = cm.max_seq_len
        # Number of tokens excluding padding.
        self.num_actual_tokens = cm.num_actual_tokens
        self.query_start_loc = cm.query_start_loc
        self.slot_mapping = slot_mapping
        self.block_table = cm.block_table_tensor


class DeepseekV4FlashMLABackend(DeepseekV4SparseMLABackend):
    @classmethod
    def supports_pcp(cls) -> bool:
        return True

    @staticmethod
    def get_name() -> str:
        return "FLASHMLA_SPARSE_DSV41"

    def get_varlen_cudagraph_max_query_len(self) -> int | None:
        # Decode replays use device request boundaries; prefill state is not
        # graph-safe.
        return max_decode_query_len(self.vllm_config)


class FlashMLAMegaAttnBackend(DeepseekV4FlashMLABackend):
    """FlashMLA's mega-attention kernel: Q RoPE + sparse attention + inverse
    RoPE + FP8 cast of the output, in one launch.

    Same metadata and KV-cache geometry as `FLASHMLA_SPARSE_DSV41` -- what
    differs is the attention layer's interface contract (it takes an unnormed,
    unroped Q and returns an already-inverse-RoPE'd, quantized output) and the
    extra `nvfp4_ds_mla` compressed-cache record only this kernel can read.
    SM100 only; the kernel has no SM90 instantiation.
    """

    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "fp8_ds_mla",
        "fp8",  # alias for fp8_ds_mla
        "nvfp4_ds_mla",  # V4.1 fp8 SWA cache + NVFP4 compressed cache
    ]

    @classmethod
    def supports_pcp(cls) -> bool:
        return False

    @staticmethod
    def get_name() -> str:
        return "FLASHMLA_MEGA_ATTN_DSV41"

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [128]

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major == 10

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
        # Imported here: the layer module imports this backend class.
        from vllm.models.deepseek_v41.nvidia.flash_mla_mega_attn import (
            is_flashmla_mega_attn_supported,
        )

        return is_flashmla_mega_attn_supported()[1]
