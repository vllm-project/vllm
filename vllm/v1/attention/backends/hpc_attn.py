# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HPC Attention Backend.

Pure attention (prefill + decode), without RoPE or RMSNorm.
KV cache layout is NHD:
(num_blocks, 2, block_size, num_kv_heads, head_size).
"""

import importlib.util
from typing import Any, ClassVar, Final

import torch

from vllm.config import VllmConfig
from vllm.config.cache import CacheDType
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
    decode_threshold,
)
from vllm.v1.attention.backends.utils import (
    split_decodes_and_prefills,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayout

logger = init_logger(__name__)

FP8_DTYPE = current_platform.fp8_dtype()


def _get_fp8_dtype_for_kv_cache(kv_cache_dtype: str) -> torch.dtype:
    """Return the torch FP8 dtype for the given kv_cache_dtype string."""
    if kv_cache_dtype in ("fp8", "fp8_e4m3"):
        return torch.float8_e4m3fn
    elif kv_cache_dtype == "fp8_e5m2":
        return torch.float8_e5m2
    else:
        raise ValueError(f"Unrecognized FP8 dtype: {kv_cache_dtype}")


class HpcAttentionBackend(AttentionBackend):
    """HPC attention backend (pure attention, no RoPE/Norm).

    KV cache layout: LBNHC (num_blocks, num_kv_heads, block_size, 2 * head_size).
    """

    accept_output_buffer: bool = True
    supported_dtypes: ClassVar[list[torch.dtype]] = [
        torch.float16,
        torch.bfloat16,
    ]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8_e4m3",
    ]

    # Avoid attention abstracted method call cache insert
    forward_includes_kv_cache_update: bool = True

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [64]

    @staticmethod
    def get_name() -> str:
        return "HPC_ATTN"

    @staticmethod
    def get_impl_cls() -> type["HpcAttentionImpl"]:
        return HpcAttentionImpl

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [128]

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability == DeviceCapability(9, 0)

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: "CacheDType | None") -> bool:
        if kv_cache_dtype is None:
            return True
        return kv_cache_dtype in cls.supported_kv_cache_dtypes

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (KVCacheLayout.LBNHC,)

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
        block_table_width: int | None = None,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        import hpc

        self.num_kv_heads: Final = kv_cache_spec.num_kv_heads
        self.hpc_dynamic_sched_attn_min_split_len: Final = 1024

        # MTP constraint: HPC decode kernel only supports mtp in {0, 1, 2, 3}
        spec_config = vllm_config.speculative_config
        if (
            spec_config is not None
            and spec_config.num_speculative_tokens is not None
            and spec_config.num_speculative_tokens > 3
        ):
            raise ValueError(
                f"HPC attention only supports up to 3 speculative tokens "
                f"(mtp ∈ {{0, 1, 2, 3}}), got "
                f"num_speculative_tokens={spec_config.num_speculative_tokens}. "
                f"Please reduce num_speculative_tokens or use a different "
                f"attention backend."
            )

        # 1 without speculation, 1 + num_speculative_tokens with it (MTP).
        self.decode_threshold: Final = decode_threshold(
            vllm_config, kv_cache_spec, supports_spec_as_decode=True
        )

        # Dynamic-scheduled decode:
        #   - fp8 KV cache path always uses task_map (FP8 decode kernel
        #     requires it).
        #   - bf16 KV cache path only uses task_map when the installed hpc
        #     version supports it (hpc >= 6e2eced / PR #73). Older builds
        #     take the static split-K path with no task_map.
        self._dynamic_sched: Final = True
        self.task_map: Final = (
            hpc.get_attention_decode_task_workspace(
                vllm_config.scheduler_config.max_num_seqs,
                vllm_config.model_config.max_model_len or 4096,
                self.num_kv_heads,
                min_process_len=self.hpc_dynamic_sched_attn_min_split_len,
            )
            if self._dynamic_sched
            else None
        )

    def get_cudagraph_support(self) -> AttentionCGSupport:
        spec_config = self.vllm_config.speculative_config
        if (
            spec_config is not None
            and spec_config.num_speculative_tokens is not None
            and spec_config.num_speculative_tokens > 0
        ):
            return AttentionCGSupport.UNIFORM_BATCH
        return AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE

    def prepare(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        for_cudagraph_capture: bool = False,
        **kwargs: Any,
    ) -> None:
        cm = common_attn_metadata
        num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
            split_decodes_and_prefills(
                cm,
                decode_threshold=self.decode_threshold,
                # MTP requires uniform query lengths across decode requests
                require_uniform=(self.decode_threshold > 1),
            )
        )
        self.num_actual_tokens = cm.num_actual_tokens
        self.num_decodes = num_decodes
        self.num_decode_tokens = num_decode_tokens
        self.num_prefills = num_prefills
        self.num_prefill_tokens = num_prefill_tokens
        self.max_query_len = cm.max_query_len
        # shape = [num_actual_tokens]
        self.slot_mapping = cm.slot_mapping
        # KV cache length per request. shape = [batch_size]
        self.seq_lens = cm.seq_lens
        # shape = [batch_size, max_num_blocks_per_seq]
        self.block_table_tensor = cm.block_table_tensor

        # Set by HpcRopeNorm._forward_impl() for the layers after it; the
        # defaults serve the standard (non-RopeNorm) path.
        # True when HpcRopeNorm has already written K/V into the paged cache.
        self.hpc_kv_written = False
        # FP8 per-token-per-head Q scale for prefill.
        self.hpc_prefill_q_scale: torch.Tensor | None = None
        # FP8 per-token-per-head Q scale for decode (persistent buffer), shape
        # [max_decode_tokens, num_q_heads]; only the first decode rows are valid.
        self.hpc_decode_q_scale: torch.Tensor | None = None
        # Split-K flag for FP8 decode (persistent buffer), shape
        # [max_num_seqs, num_kv_heads], int32.
        self.hpc_split_k_flag: torch.Tensor | None = None

        # Query tokens per decode request: 1, or mtp + 1 under MTP.
        self.decode_query_len = (
            num_decode_tokens // num_decodes
            if num_decodes > 0 and num_decode_tokens > num_decodes
            else 1
        )

        # Cumulative query lengths of the prefills, shape [num_prefills + 1].
        self.qo_indptr: torch.Tensor | None = None
        if num_prefills > 0:
            qo_indptr_cpu = cm.query_start_loc_cpu
            prefill_start = num_decodes
            qo_indptr_prefill_cpu = torch.empty(
                num_prefills + 1, dtype=torch.int32, pin_memory=PIN_MEMORY
            )
            torch.subtract(
                qo_indptr_cpu[prefill_start:],
                qo_indptr_cpu[prefill_start],
                out=qo_indptr_prefill_cpu,
            )
            self.qo_indptr = qo_indptr_prefill_cpu.to(self.device, non_blocking=True)

        # Cumulative query offsets of the decodes, shape [num_decodes + 1],
        # e.g. [0, 2, 4, 6] for 3 requests with decode_query_len=2.
        self.qo_indptr_decode: torch.Tensor | None = None
        if num_decodes > 0:
            seq_lens_decode = cm.seq_lens[:num_decodes]
            # block_table is per-request, indexed by num_decodes (not tokens)
            self.qo_indptr_decode = cm.query_start_loc[: num_decodes + 1]

            # Skip the task-map scheduler pass when dynamic scheduling is off
            # (bf16 KV cache on an older hpc that lacks bf16 decode task_map).
            if self._dynamic_sched:
                import hpc

                hpc.assign_attention_decode_task(
                    seq_lens_decode,
                    self.task_map,
                    self.num_kv_heads,
                    self.decode_query_len,
                    new_kv_included=True,
                    min_process_len=self.hpc_dynamic_sched_attn_min_split_len,
                )

    def forward(
        self,
        layer: torch.nn.Module,
        impl: "HpcAttentionImpl",
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> None:
        """HPC attention forward.

        Two modes:
        1. Standard: upstream handles RoPE/Norm; this backend writes KV + attn.
        2. HpcRopeNorm: fused op already did RoPE/Norm/KV-Write/Q-Quant and
           left its extra params in the `hpc_*` attributes.
        """
        import hpc

        assert output_scale is None, "HPC attention does not support fused output quant"
        assert output_block_scale is None

        hpc_kv_written = self.hpc_kv_written
        hpc_prefill_q_scale = self.hpc_prefill_q_scale
        hpc_decode_q_scale = self.hpc_decode_q_scale
        hpc_split_k_flag = self.hpc_split_k_flag

        num_actual_tokens = self.num_actual_tokens
        num_prefill_reqs = self.num_prefills
        num_decode_reqs = self.num_decodes
        num_decode_tokens = self.num_decode_tokens

        # Logical (B, H, N, 2*head_size) -> (B, N, H, head_size) K/V views.
        key_cache, value_cache = layer.kv_cache.transpose(1, 2).split(
            impl.head_size, dim=-1
        )

        # Standard-path KV write: when no upstream fused op wrote KV cache
        # (i.e. the model didn't wire HpcRopeNorm), fall back to the generic
        # reshape_and_cache_flash. This is what lets non-HunYuan-V3 models use
        # the HPC attention backend with bf16 KV cache without any model-side
        # changes. FP8 KV cache always needs HpcRopeNorm (see check below), so
        # we never take this path in fp8 mode.
        if (
            not impl.use_fp8
            and impl.kv_sharing_target_layer_name is None
            and not hpc_kv_written
        ):
            torch.ops._C_cache_ops.reshape_and_cache_flash(
                key,
                value,
                key_cache,
                value_cache,
                self.slot_mapping,
                impl.kv_cache_dtype,
                layer._k_scale,
                layer._v_scale,
            )

        if impl.use_fp8:
            if not hpc_kv_written:
                raise RuntimeError(
                    "HpcAttentionImpl: FP8 KV cache mode requires HpcRopeNorm "
                    "(the fused rope_norm_store_kv_fp8 op produces the "
                    "per-token-per-head Q scales the FP8 attention kernel "
                    "needs). Ensure the model wires hpc_rope_norm, or switch "
                    "to --kv-cache-dtype auto / bfloat16."
                    f" (layer={getattr(layer, 'layer_name', '?')})"
                )
            torch_dtype = _get_fp8_dtype_for_kv_cache(impl.kv_cache_dtype)
            key_cache = key_cache.view(torch_dtype)
            value_cache = value_cache.view(torch_dtype)
            k_scale = layer._k_scale.reshape(1)
            v_scale = layer._v_scale.reshape(1)

        query = query[:num_actual_tokens]
        output = output[:num_actual_tokens]

        # --- Prefill ---
        if num_prefill_reqs > 0:
            seq_lens_prefill = self.seq_lens[num_decode_reqs:]
            cu_seqlens_prefill = self.qo_indptr
            max_seqlens = self.max_query_len
            block_table_prefill = self.block_table_tensor[num_decode_reqs:]

            q_prefill = query[num_decode_tokens:]
            output_prefill = output[num_decode_tokens:]

            if impl.use_fp8:
                hpc.attention_with_kvcache_prefill_fp8(
                    q_prefill,
                    key_cache,
                    value_cache,
                    hpc_prefill_q_scale,
                    k_scale,
                    v_scale,
                    cu_seqlens_prefill,
                    block_table_prefill,
                    seq_lens_prefill,
                    max_seqlens,
                    quant_type=impl._quant_type,
                    output=output_prefill,
                )
            else:
                hpc.attention_with_kvcache_prefill_bf16(
                    q_prefill,
                    key_cache,
                    value_cache,
                    cu_seqlens_prefill,
                    block_table_prefill,
                    seq_lens_prefill,
                    max_seqlens,
                    output=output_prefill,
                )

        # --- Decode ---
        if num_decode_reqs > 0:
            num_seq_kvcache = self.seq_lens[:num_decode_reqs]
            block_table_decode = self.block_table_tensor[:num_decode_reqs]

            q_decode = query[:num_decode_tokens]
            output_decode = output[:num_decode_tokens]

            mtp = self.decode_query_len - 1

            if impl.use_fp8:
                hpc.attention_decode_fp8(
                    q_decode,
                    key_cache,
                    value_cache,
                    block_table_decode,
                    num_seq_kvcache,
                    hpc_decode_q_scale,
                    k_scale,
                    v_scale,
                    mtp=mtp,
                    # MTP: split_flag from rope_norm is unavailable
                    # when using prefill-mode kernel; let HPC decide.
                    # splitk=(impl.splitk if mtp == 0 else True),
                    new_kv_included=True,
                    quant_type=impl._quant_type,
                    splitk=impl.splitk,
                    task_map=self.task_map,
                    split_flag=hpc_split_k_flag,
                    output=output_decode,
                )
            else:
                # Older hpc's bf16 decode has no task_map kwarg; the map is
                # only ever built when the installed hpc supports it (see
                # `_dynamic_sched`). Pass task_map conditionally to stay
                # compatible with both versions
                task_map_kwargs = (
                    {"task_map": self.task_map} if self.task_map is not None else {}
                )
                hpc.attention_decode_bf16(
                    q_decode,
                    key_cache,
                    value_cache,
                    block_table_decode,
                    num_seq_kvcache,
                    mtp=mtp,
                    output=output_decode,
                    new_kv_included=True,
                    splitk=impl.splitk,
                    **task_map_kwargs,
                )


class HpcAttentionImpl(AttentionImpl):
    """HPC pure attention implementation (no RoPE/Norm).

    Constraints:
    - head_dim == 128
    - num_heads // num_kv_heads in {4, 8}
    - kv_cache_dtype in {"auto", "fp8_e4m3"}
    """

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
    ) -> None:
        if importlib.util.find_spec("hpc") is None:
            raise ImportError(
                "HPC attention requires the hpc module to be installed. "
                "Please install it from https://github.com/Tencent/hpc-ops"
            )
        if attn_type != AttentionType.DECODER:
            raise NotImplementedError("HPC attention only supports decoder attention")
        if alibi_slopes is not None:
            raise NotImplementedError("HPC attention does not support ALiBi")
        if logits_soft_cap is not None:
            raise NotImplementedError("HPC attention does not support logits_soft_cap")

        if head_size != 128:
            raise ValueError(
                f"HPC attention only supports head_dim=128, got {head_size}"
            )

        num_queries_per_kv = num_heads // num_kv_heads
        if num_queries_per_kv not in (4, 8):
            raise ValueError(
                f"HPC attention only supports head_per_group in {{4, 8}}, "
                f"got {num_queries_per_kv} "
                f"(num_heads={num_heads}, num_kv_heads={num_kv_heads})"
            )

        if kv_cache_dtype not in ("auto", "fp8_e4m3", "bfloat16"):
            raise ValueError(
                f"HPC attention only supports kv_cache_dtype 'auto' or "
                f"'fp8_e4m3' or 'bfloat16', got '{kv_cache_dtype}'"
            )

        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

        self.num_queries_per_kv = num_queries_per_kv

        if sliding_window is None:
            self.sliding_window = (-1, -1)
        else:
            self.sliding_window = (sliding_window - 1, 0)

        self.use_fp8 = kv_cache_dtype == "fp8_e4m3"

        self.supports_quant_query_input = False
        self.splitk = True

        import hpc

        if self.use_fp8:
            self._quant_type = hpc.QuantType.QPERTOKEN_PERHEAD_KPERTENSOR_VPERTENSOR
        else:
            self._quant_type = None
