# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4 FlashMLA sparse backend."""

from dataclasses import dataclass
from typing import Any, ClassVar, Final

import torch

from vllm.config import VllmConfig
from vllm.config.cache import CacheDType
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    LaunchSpec,
    TritonWarmupTensor,
    VllmTritonJitKernel,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    CommonAttentionMetadata,
    MultipleOf,
    decode_threshold,
)
from vllm.v1.attention.backends.mla.compressor_utils import get_compressed_slot_mapping
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.kv_cache_interface import AttentionSpec

# Pad C128A topk width to this alignment. 128 covers both h_q=64 (B_TOPK=64) and
# h_q=128 (B_TOPK=128). FlashMLA decode asserts extra_topk % B_TOPK == 0;
# unaligned widths (e.g. 17 = ceil(2136/128)) crash the sm100 head64 kernel.
# Padded slots stay -1 and decode_lens caps them via topk_length, so the pad is a
# no-op at kernel level. Mirrors _SPARSE_PREFILL_TOPK_ALIGNMENT in cache_utils.py.
_C128A_TOPK_ALIGNMENT = 128


class DeepseekV4SparseMLABackend(AttentionBackend):
    """DeepSeek-V4 sparse-MLA backend base: the compressed KV cache's per-step
    state.

    Subclasses `AttentionBackend` directly (not the V3.2
    `FlashMLASparseBackend`): DeepSeek-V4 runs its own attention layer
    (`DeepseekV4Attention`), which reads this state together with its SWA
    cache's, so this backend only declares its KV-cache layout, the sparse-MLA
    capability flags and the state it prepares.
    """

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "fp8_ds_mla",
        "fp8",  # alias for fp8_ds_mla
    ]

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [256]

    @staticmethod
    def get_impl_cls() -> type[Any]:
        # DeepSeek-V4 runs its attention through ``DeepseekV4Attention.forward``,
        # not the generic ``Attention``/``MLAAttention`` layer, so the backend's
        # impl class is never instantiated.
        raise NotImplementedError(
            "DeepseekV4SparseMLABackend has no separate impl class; DeepSeek-V4 "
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
        model_config = vllm_config.model_config
        assert isinstance(kv_cache_spec.tokens_per_state, int)
        compress_ratio = kv_cache_spec.tokens_per_state
        self.compress_ratio: Final = compress_ratio
        self.block_size: Final = kv_cache_spec.block_size
        self.topk_tokens: Final = model_config.hf_config.index_topk
        # Single-token queries (plus num_speculative_tokens) are decodes; longer
        # queries go to prefill.
        threshold = decode_threshold(
            vllm_config, kv_cache_spec, 1, supports_spec_as_decode=True
        )
        assert threshold is not None
        self.decode_threshold: Final = threshold

        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self._req_id_per_token_buf: Final = torch.empty(
            (max_tokens,), dtype=torch.int32, device=device
        )
        self._compressed_slot_mapping_buf: Final = (
            torch.empty(max_tokens, dtype=torch.int64, device=device)
            if compress_ratio > 1
            else None
        )

        # C128A topk buffers, padded so the kernel's max_compressed_tokens
        # matches their stride. Otherwise the kernel's default 8192 iterates
        # past the row width and spills writes into adjacent rows.
        is_c128a = compress_ratio == 128
        self.c128a_max_compressed: Final = (
            round_up(
                cdiv(model_config.max_model_len, compress_ratio), _C128A_TOPK_ALIGNMENT
            )
            if is_c128a
            else 0
        )

        def c128a_buffer(*shape: int) -> torch.Tensor | None:
            return (
                torch.empty(shape, dtype=torch.int32, device=device)
                if is_c128a
                else None
            )

        self._c128a_global_decode_buf: Final = c128a_buffer(
            max_tokens, self.c128a_max_compressed
        )
        self._c128a_decode_lens_buf: Final = c128a_buffer(max_tokens)
        self._c128a_prefill_buf: Final = c128a_buffer(
            max_tokens, self.c128a_max_compressed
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
        req_id_per_token = cm.token_to_req_indices(self._req_id_per_token_buf)

        slot_mapping = cm.slot_mapping
        if self.compress_ratio > 1:
            slot_mapping = get_compressed_slot_mapping(
                cm.num_actual_tokens,
                cm.slot_mapping,
                cm.query_start_loc,
                cm.seq_lens,
                cm.block_table_tensor.clamp_(min=0),
                int(self.kv_cache_spec.num_states),
                self.compress_ratio,
                out=self._compressed_slot_mapping_buf,
            )

        self.num_reqs = cm.num_reqs
        self.max_query_len = cm.max_query_len
        self.max_seq_len = cm.max_seq_len
        self.num_actual_tokens = cm.num_actual_tokens
        self.query_start_loc = cm.query_start_loc
        self.slot_mapping = slot_mapping
        self.block_table = cm.block_table_tensor
        self.req_id_per_token = req_id_per_token
        # C128A topk (compress_ratio == 128 only). Decode: global slot ids and
        # valid-entry counts. Prefill: local topk indices (combined with the
        # SWA indices by combine_topk_swa_indices).
        (
            self.c128a_global_decode_topk_indices,
            self.c128a_decode_topk_lens,
            self.c128a_prefill_topk_indices,
        ) = (
            self._build_c128a(cm, req_id_per_token)
            if self.compress_ratio == 128
            else (None, None, None)
        )

    def _build_c128a(
        self,
        cm: CommonAttentionMetadata,
        req_id_per_token: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """This step's C128A (global decode topk, decode topk lens, prefill
        local topk), each None when the step has no such tokens."""
        # Must match SWA's decode split (no `require_uniform=True`) so the
        # global decode topk's rows line up with q in `_forward_decode`. The
        # per-token C128A kernel handles non-uniform query lengths.
        (num_decodes, _, num_decode_tokens, num_prefill_tokens) = (
            split_decodes_and_prefills(cm, decode_threshold=self.decode_threshold)
        )

        num_total = num_decode_tokens + num_prefill_tokens
        if num_total == 0:
            return None, None, None

        assert cm.positions is not None, (
            "positions is required for C128A metadata build"
        )
        assert self._c128a_global_decode_buf is not None
        assert self._c128a_decode_lens_buf is not None
        assert self._c128a_prefill_buf is not None
        active_topk_width = min(
            max(
                triton.next_power_of_2(max(cm.max_seq_len // self.compress_ratio, 1)),
                _C128A_TOPK_ALIGNMENT,
            ),
            self.c128a_max_compressed,
        )
        assert active_topk_width >= cm.max_seq_len // self.compress_ratio
        assert active_topk_width % _C128A_TOPK_ALIGNMENT == 0
        global_decode, decode_lens, prefill_local = build_c128a_topk_metadata(
            cm.positions[:num_total],
            self.compress_ratio,
            num_decode_tokens,
            req_id_per_token,
            cm.block_table_tensor[:num_decodes],
            self.block_size // self.compress_ratio,
            cm.slot_mapping,
            self._c128a_global_decode_buf,
            self._c128a_decode_lens_buf,
            self._c128a_prefill_buf,
            max_compressed_tokens=active_topk_width,
        )
        prefill = prefill_local if num_prefill_tokens > 0 else None
        if num_decode_tokens == 0:
            return None, None, prefill
        return global_decode.view(num_decode_tokens, 1, -1), decode_lens, prefill


class DeepseekV4FlashMLABackend(DeepseekV4SparseMLABackend):
    @staticmethod
    def get_name() -> str:
        return "FLASHMLA_SPARSE_DSV4"

    def get_cudagraph_support(self) -> AttentionCGSupport:
        return AttentionCGSupport.ALWAYS


def build_c128a_topk_metadata(
    positions: torch.Tensor,
    compress_ratio: int,
    num_decode_tokens: int,
    token_to_req_indices: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    slot_mapping: torch.Tensor,
    global_decode_buffer: torch.Tensor,
    decode_lens_buffer: torch.Tensor,
    prefill_buffer: torch.Tensor,
    max_compressed_tokens: int = 8192,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single kernel for all C128A tokens (decode + prefill).

    Decode tokens: position → block_table lookup → global slot ids + topk_lens.
    Prefill tokens: position → local indices [0, ..., n-1, -1, ...].

    Writes into pre-allocated buffers for CUDA graph address stability.
    Returns views of the buffers.
    """
    num_tokens = positions.shape[0]
    num_prefill_tokens = num_tokens - num_decode_tokens
    assert max_compressed_tokens % _C128A_TOPK_ALIGNMENT == 0
    assert (
        0
        < max_compressed_tokens
        <= min(global_decode_buffer.shape[1], prefill_buffer.shape[1])
    )
    assert global_decode_buffer.stride(-1) == prefill_buffer.stride(-1) == 1

    # TODO: support adaptive-width decode on SM120 (needs the FlashInfer
    # SM120 kernel to accept a real row stride for eidx).
    capability = current_platform.get_device_capability()
    if capability is not None and capability.major == 12:
        global_decode = global_decode_buffer[:num_decode_tokens]
    else:
        global_decode = global_decode_buffer[:num_decode_tokens, :max_compressed_tokens]
    decode_lens = decode_lens_buffer[:num_decode_tokens]
    prefill_local = prefill_buffer[:num_prefill_tokens, :max_compressed_tokens]
    assert global_decode.stride(0) == global_decode_buffer.stride(0)
    assert prefill_local.stride(0) == prefill_buffer.stride(0)

    if num_tokens == 0:
        return global_decode, decode_lens, prefill_local

    _BUILD_C128A_TOPK_METADATA_KERNEL(
        global_decode_buffer,
        decode_lens_buffer,
        prefill_buffer,
        positions,
        compress_ratio,
        max_compressed_tokens,
        num_decode_tokens,
        token_to_req_indices,
        block_table,
        block_size,
        slot_mapping,
    )
    return global_decode, decode_lens, prefill_local


class BuildC128ATopkMetadataKernel(
    VllmTritonJitKernel["BuildC128ATopkMetadataKernel.CompileKey"]
):
    @dataclass(frozen=True, slots=True)
    class CompileKey:
        compress_ratio: int
        max_compressed_tokens: int
        block_size: int
        triton_block_size: int

    @staticmethod
    @triton.jit(
        do_not_specialize=[
            "global_decode_stride",
            "prefill_local_stride",
            "num_decode_tokens",
            "block_table_stride",
        ]
    )
    def kernel(
        # Decode outputs
        global_decode_ptr,
        global_decode_stride,
        decode_lens_ptr,
        # Prefill output
        prefill_local_ptr,
        prefill_local_stride,
        # Inputs
        positions_ptr,
        compress_ratio,
        max_compressed_tokens,
        num_decode_tokens,
        token_to_req_indices_ptr,
        block_table_ptr,
        block_table_stride,
        block_size,
        slot_mapping_ptr,
        BLOCK_SIZE: tl.constexpr,
    ):
        token_idx = tl.program_id(0)
        position = tl.load(positions_ptr + token_idx)
        num_compressed = (position + 1) // compress_ratio
        num_compressed = tl.minimum(num_compressed, max_compressed_tokens)
        is_decode = token_idx < num_decode_tokens

        if is_decode:
            # --- Decode: block-table lookup → global slot ids + count ---
            is_valid_token = tl.load(slot_mapping_ptr + token_idx) >= 0
            req_idx = tl.load(token_to_req_indices_ptr + token_idx)
            count = tl.zeros((), dtype=tl.int32)
            for i in range(0, max_compressed_tokens, BLOCK_SIZE):
                offset = i + tl.arange(0, BLOCK_SIZE)
                mask = offset < max_compressed_tokens
                is_valid = offset < num_compressed

                block_indices = offset // block_size
                block_numbers = tl.load(
                    block_table_ptr + req_idx * block_table_stride + block_indices,
                    mask=mask & is_valid,
                )
                block_offsets = offset % block_size
                slot_ids = block_numbers * block_size + block_offsets
                slot_ids = tl.where(is_valid, slot_ids, -1)
                tl.store(
                    global_decode_ptr + token_idx * global_decode_stride + offset,
                    slot_ids,
                    mask=mask,
                )
                count += tl.sum(is_valid.to(tl.int32), axis=0)

            tl.store(
                decode_lens_ptr + token_idx,
                tl.where(is_valid_token, count, 0),
            )
        else:
            # --- Prefill: write local indices ---
            pfx_idx = token_idx - num_decode_tokens
            for i in range(0, max_compressed_tokens, BLOCK_SIZE):
                offset = i + tl.arange(0, BLOCK_SIZE)
                mask = offset < max_compressed_tokens
                tl.store(
                    prefill_local_ptr + pfx_idx * prefill_local_stride + offset,
                    tl.where(offset < num_compressed, offset, -1),
                    mask=mask,
                )

    def dispatch(
        self,
        **compile_key_fields: int,
    ) -> CompileKey:
        return self.CompileKey(**compile_key_fields)

    def get_warmup_keys(self, vllm_config: Any) -> list[CompileKey]:
        hf_config = vllm_config.model_config.hf_config
        if getattr(hf_config, "model_type", None) != "deepseek_v4":
            return []

        compress_ratio = 128
        max_model_len = vllm_config.model_config.max_model_len
        if max_model_len <= 0:
            return []
        max_compressed_tokens = cdiv(max_model_len, compress_ratio)
        max_compressed_tokens = (
            cdiv(max_compressed_tokens, _C128A_TOPK_ALIGNMENT) * _C128A_TOPK_ALIGNMENT
        )
        return self._trace_dispatch(self.dispatch)(
            compress_ratio=compress_ratio,
            max_compressed_tokens=max_compressed_tokens,
            # DeepSeek V4 sparse MLA uses 256-token KV pages; C128A metadata
            # works in compressed-token units.
            block_size=256 // compress_ratio,
            triton_block_size=1024,
        )

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
        int32_ptr = TritonWarmupTensor(torch.int32)
        return dict(
            global_decode_buffer=TritonWarmupTensor(
                torch.int32, shape=(1, 1), strides=(1, 1)
            ),
            decode_lens_buffer=int32_ptr,
            prefill_buffer=TritonWarmupTensor(
                torch.int32, shape=(1, 1), strides=(1, 1)
            ),
            positions=TritonWarmupTensor(torch.int64),
            compress_ratio=compile_key.compress_ratio,
            max_compressed_tokens=compile_key.max_compressed_tokens,
            num_decode_tokens=0,
            token_to_req_indices=int32_ptr,
            block_table=TritonWarmupTensor(torch.int32, shape=(1, 1), strides=(1, 1)),
            block_size=compile_key.block_size,
            slot_mapping=TritonWarmupTensor(torch.int64),
        )

    @kernel_launcher
    def __call__(
        self,
        global_decode_buffer: torch.Tensor,
        decode_lens_buffer: torch.Tensor,
        prefill_buffer: torch.Tensor,
        positions: torch.Tensor,
        compress_ratio: int,
        max_compressed_tokens: int,
        num_decode_tokens: int,
        token_to_req_indices: torch.Tensor,
        block_table: torch.Tensor,
        block_size: int,
        slot_mapping: torch.Tensor,
    ) -> LaunchSpec:
        return (positions.shape[0],), dict(
            global_decode_ptr=global_decode_buffer,
            global_decode_stride=global_decode_buffer.stride(0),
            decode_lens_ptr=decode_lens_buffer,
            prefill_local_ptr=prefill_buffer,
            prefill_local_stride=prefill_buffer.stride(0),
            block_table_stride=block_table.stride(0),
            BLOCK_SIZE=1024,
        )


_BUILD_C128A_TOPK_METADATA_KERNEL = BuildC128ATopkMetadataKernel()
