# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""MLA benchmark runner - shared utilities for MLA benchmarks.

This module provides helpers for running MLA backends without
needing full VllmConfig integration.
"""

import statistics
import tempfile
from pathlib import Path

import numpy as np
import torch
from batch_spec import parse_batch_spec
from common import (
    BenchmarkResult,
    MockHfConfig,
    MockIndexer,
    MockLayer,
    run_do_bench,
    run_ncu_profile,
    setup_mla_dims,
)

from vllm.config import (
    CacheConfig,
    CompilationConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.v1.attention.backends.mla.prefill.registry import MLAPrefillBackendEnum
from vllm.v1.attention.backends.mla.sparse_utils import SparseMLAPrefillRoute

logger = init_logger(__name__)


def _safe_profile_name(value: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in value)


def _create_kv_b_proj(
    mla_dims: dict,
    device: torch.device,
):
    kv_b_proj = ColumnParallelLinear(
        mla_dims["kv_lora_rank"],
        mla_dims["num_q_heads"]
        * (mla_dims["qk_nope_head_dim"] + mla_dims["v_head_dim"]),
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=None,
        prefix="benchmark.kv_b_proj",
    ).to(device)
    with torch.no_grad():
        kv_b_proj.weight.copy_(torch.randn_like(kv_b_proj.weight))
    return kv_b_proj


def _ensure_single_rank_model_parallel() -> None:
    import torch.distributed as dist

    from vllm.distributed import (
        ensure_model_parallel_initialized,
        init_distributed_environment,
        model_parallel_is_initialized,
    )

    if not dist.is_available():
        return
    if not dist.is_initialized():
        with tempfile.NamedTemporaryFile(
            prefix="vllm_bench_dist_", delete=False
        ) as init_file:
            distributed_init_method = f"file://{init_file.name}"
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=distributed_init_method,
            local_rank=0,
            backend="nccl",
        )
    if not model_parallel_is_initialized():
        ensure_model_parallel_initialized(1, 1)


# ============================================================================
# VllmConfig Creation
# ============================================================================


def _add_mock_methods_to_model_config(model_config: ModelConfig) -> None:
    """Add mock methods for layer-specific queries to ModelConfig.

    These methods are needed by metadata builders but aren't normally
    present on ModelConfig when used in benchmark contexts.
    """
    import types

    model_config.get_num_layers = types.MethodType(lambda self: 1, model_config)
    model_config.get_sliding_window_for_layer = types.MethodType(
        lambda self, _i: None, model_config
    )
    model_config.get_logits_soft_cap_for_layer = types.MethodType(
        lambda self, _i: None, model_config
    )
    model_config.get_sm_scale_for_layer = types.MethodType(
        lambda self, _i: 1.0 / model_config.get_head_size() ** 0.5, model_config
    )


def create_minimal_vllm_config(
    model_name: str = "deepseek-v3",
    block_size: int = 128,
    max_num_seqs: int = 256,
    max_num_batched_tokens: int = 8192,
    max_model_len: int = 32768,
    mla_dims: dict | None = None,
    index_topk: int | None = None,
    prefill_backend: str | None = None,
    kv_cache_dtype: str = "auto",
) -> VllmConfig:
    """Create minimal VllmConfig for MLA benchmarks.

    Args:
        model_name: Model name (deepseek-v2, deepseek-v3, etc.) - used if mla_dims not
                    provided
        block_size: KV cache block size
        max_num_seqs: Maximum number of sequences
        max_num_batched_tokens: Maximum number of batched tokens
        max_model_len: Maximum model context length
        mla_dims: Optional custom MLA dimensions dict. If not provided, uses
                  setup_mla_dims(model_name)
        index_topk: Optional topk value for sparse MLA backends. If provided,
                    the config will include index_topk for sparse attention.
        prefill_backend: Prefill backend name (e.g., "fa3", "fa4", "flashinfer",
                        "trtllm"). Configures the attention config to force
                        the specified prefill backend.
        kv_cache_dtype: KV cache dtype, e.g. "auto" or "fp8"

    Returns:
        VllmConfig for benchmarking

    """
    # Get MLA dimensions - use provided or load from model name
    if mla_dims is None:
        mla_dims = setup_mla_dims(model_name)

    # Create mock HF config first (avoids downloading from HuggingFace)
    mock_hf_config = MockHfConfig(mla_dims, index_topk=index_topk)

    # Create a temporary minimal config.json to avoid HF downloads
    # This ensures consistent ModelConfig construction without network access
    import json
    import os
    import shutil
    import tempfile

    minimal_config = {
        "architectures": ["DeepseekV2ForCausalLM"],
        "model_type": "deepseek_v2",
        "num_attention_heads": mla_dims["num_q_heads"],
        "num_key_value_heads": mla_dims["num_kv_heads"],
        "hidden_size": mla_dims["head_dim"] * mla_dims["num_q_heads"],
        "torch_dtype": "bfloat16",
        "max_position_embeddings": 163840,  # DeepSeek V3 default
        "rope_theta": 10000.0,
        "vocab_size": 128256,
    }

    # Create temporary directory with config.json
    temp_dir = tempfile.mkdtemp(prefix="vllm_bench_")
    config_path = os.path.join(temp_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(minimal_config, f)

    try:
        # Create model config using local path - no HF downloads
        model_config = ModelConfig(
            model=temp_dir,  # Use local temp directory
            tokenizer=None,
            tokenizer_mode="auto",
            trust_remote_code=True,
            dtype="bfloat16",
            seed=0,
            max_model_len=max_model_len,
            quantization=None,
            enforce_eager=False,
            max_logprobs=20,
            disable_sliding_window=False,
            skip_tokenizer_init=True,
            served_model_name=None,
            limit_mm_per_prompt=None,
            config_format="auto",
        )
    finally:
        # Clean up temporary directory
        shutil.rmtree(temp_dir, ignore_errors=True)

    # Override with our mock config
    model_config.hf_config = mock_hf_config
    model_config.hf_text_config = mock_hf_config

    # Add mock methods for layer-specific queries
    _add_mock_methods_to_model_config(model_config)

    # Create sub-configs
    cache_config = CacheConfig(
        block_size=block_size,
        gpu_memory_utilization=0.9,
        cache_dtype=kv_cache_dtype,
        enable_prefix_caching=False,
    )

    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max(max_num_batched_tokens, max_num_seqs),
        max_model_len=max_model_len,
        is_encoder_decoder=False,
        enable_chunked_prefill=True,
    )

    parallel_config = ParallelConfig(
        tensor_parallel_size=1,
    )

    compilation_config = CompilationConfig()

    vllm_config = VllmConfig(
        model_config=model_config,
        cache_config=cache_config,
        parallel_config=parallel_config,
        scheduler_config=scheduler_config,
        compilation_config=compilation_config,
    )

    if prefill_backend is not None:
        prefill_cfg = get_prefill_backend_config(prefill_backend)
        vllm_config.attention_config.mla_prefill_backend = prefill_cfg[
            "mla_prefill_backend"
        ]
        if prefill_cfg["flash_attn_version"] is not None:
            vllm_config.attention_config.flash_attn_version = prefill_cfg[
                "flash_attn_version"
            ]

    return vllm_config


# ============================================================================
# Prefill Backend Configuration
# ============================================================================

# Maps prefill backend names to attention config overrides.
# FA backends set flash_attn_version and disable non-FA paths.
# Non-FA backends enable their specific path and disable others.
_PREFILL_BACKEND_CONFIG: dict[str, dict] = {
    "fa2": {
        "flash_attn_version": 2,
        "mla_prefill_backend": MLAPrefillBackendEnum.FLASH_ATTN,
    },
    "fa3": {
        "flash_attn_version": 3,
        "mla_prefill_backend": MLAPrefillBackendEnum.FLASH_ATTN,
    },
    "fa4": {
        "flash_attn_version": 4,
        "mla_prefill_backend": MLAPrefillBackendEnum.FLASH_ATTN,
    },
    "flashinfer": {
        "flash_attn_version": None,
        "mla_prefill_backend": MLAPrefillBackendEnum.FLASHINFER,
    },
    "trtllm": {
        "flash_attn_version": None,
        "mla_prefill_backend": MLAPrefillBackendEnum.TRTLLM_RAGGED,
    },
    "tokenspeed": {
        "flash_attn_version": None,
        "mla_prefill_backend": MLAPrefillBackendEnum.TOKENSPEED_MLA,
    },
}


def get_prefill_backend_config(prefill_backend: str) -> dict:
    """Get attention config overrides for a prefill backend."""
    if prefill_backend not in _PREFILL_BACKEND_CONFIG:
        raise ValueError(
            f"Unknown prefill backend: {prefill_backend!r}. "
            f"Available: {list(_PREFILL_BACKEND_CONFIG.keys())}"
        )
    return _PREFILL_BACKEND_CONFIG[prefill_backend]


# ============================================================================
# Decode Backend Configuration
# ============================================================================


# Backend-specific properties that can't be inferred from the backend class
# Keys are AttentionBackendEnum names (uppercase)
_BACKEND_PROPERTIES = {
    "FLASHMLA": {
        "query_format": "concat",  # Single concatenated tensor (vs tuple)
    },
    "FLASHMLA_SPARSE": {
        "query_format": "concat",  # Single concatenated tensor (vs tuple)
    },
    "FLASHINFER_MLA_SPARSE": {
        "query_format": "concat",  # Single concatenated tensor (vs tuple)
    },
}


def _get_backend_config(backend: str) -> dict:
    """Get backend configuration from AttentionBackendEnum.

    Uses the registry to get the backend class and extract configuration
    from its methods (get_impl_cls, get_builder_cls, is_sparse, etc.).

    Args:
        backend: Backend name matching AttentionBackendEnum exactly
        (e.g., "FLASHMLA_SPARSE")

    Returns:
        Dict with backend configuration

    """
    from vllm.v1.attention.backend import MultipleOf
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    try:
        backend_enum = AttentionBackendEnum[backend]
        backend_class = backend_enum.get_class()
    except (KeyError, ValueError) as e:
        valid_backends = [e.name for e in AttentionBackendEnum if e.name != "CUSTOM"]
        raise ValueError(
            f"Unknown backend: {backend}. "
            f"Valid MLA backends: {[b for b in valid_backends if 'MLA' in b]}"
        ) from e

    # Get block size from backend class
    block_sizes = backend_class.get_supported_kernel_block_sizes()
    # Use first supported block size (backends typically support one for MLA)
    block_size = block_sizes[0] if block_sizes else None
    if isinstance(block_size, MultipleOf):
        # No fixed block size; fall back to config value
        block_size = None

    # Check if sparse via class method if available
    is_sparse = getattr(backend_class, "is_sparse", lambda: False)()

    # Get properties that can't be inferred
    props = _BACKEND_PROPERTIES.get(backend, {})

    return {
        "backend_class": backend_class,
        "impl_class": backend_class.get_impl_cls(),
        "builder_class": backend_class.get_builder_cls(),
        "query_format": props.get("query_format", "tuple"),
        "block_size": block_size,
        "is_sparse": is_sparse,
    }


# ============================================================================
# Metadata Building Helpers
# ============================================================================


def _build_attention_metadata(
    requests: list,
    block_size: int,
    device: torch.device,
    builder_instance,
) -> tuple:
    """Build attention metadata from batch requests.

    Args:
        requests: List of BatchRequest objects
        block_size: KV cache block size
        device: Target device
        builder_instance: Metadata builder instance

    Returns:
        Tuple of (metadata, kv_cache_num_blocks)

    """
    q_lens = [r.q_len for r in requests]
    kv_lens = [r.kv_len for r in requests]
    total_q = sum(q_lens)
    max_kv = max(kv_lens)

    # Build query start locations
    q_start_cpu = torch.tensor(
        [0] + [sum(q_lens[: i + 1]) for i in range(len(q_lens))],
        dtype=torch.int32,
    )
    q_start_gpu = q_start_cpu.to(device)

    # Build sequence lengths
    seq_lens_cpu = torch.tensor(kv_lens, dtype=torch.int32)
    seq_lens_gpu = seq_lens_cpu.to(device)

    # Build block table
    num_blocks_per_req = [(kv + block_size - 1) // block_size for kv in kv_lens]
    max_num_blocks = max(num_blocks_per_req)

    block_table_cpu = np.zeros((len(requests), max_num_blocks), dtype=np.int32)
    current_block = 0
    for i, num_blocks in enumerate(num_blocks_per_req):
        for j in range(num_blocks):
            block_table_cpu[i, j] = current_block
            current_block += 1

    block_table_gpu = torch.from_numpy(block_table_cpu).to(device)

    # Build slot mapping
    slot_mapping_list = []
    for i, (q_len, kv_len, _) in enumerate(zip(q_lens, kv_lens, num_blocks_per_req)):
        context_len = kv_len - q_len
        for j in range(q_len):
            token_kv_idx = context_len + j
            block_idx = token_kv_idx // block_size
            offset_in_block = token_kv_idx % block_size
            global_block_id = block_table_cpu[i, block_idx]
            slot_id = global_block_id * block_size + offset_in_block
            slot_mapping_list.append(slot_id)

    slot_mapping = torch.tensor(slot_mapping_list, dtype=torch.int64, device=device)

    # Create CommonAttentionMetadata
    from vllm.v1.attention.backends.utils import CommonAttentionMetadata

    common_attn_metadata = CommonAttentionMetadata(
        num_reqs=len(requests),
        max_query_len=max(q_lens),
        max_seq_len=max_kv,
        num_actual_tokens=total_q,
        query_start_loc=q_start_gpu,
        query_start_loc_cpu=q_start_cpu,
        seq_lens=seq_lens_gpu,
        seq_lens_cpu_upper_bound=seq_lens_cpu,
        slot_mapping=slot_mapping,
        block_table_tensor=block_table_gpu,
        dcp_local_seq_lens=None,
    )

    # Use the production build() method
    metadata = builder_instance.build(
        common_prefix_len=0,
        common_attn_metadata=common_attn_metadata,
        fast_build=False,
    )

    return metadata, current_block


def _create_input_tensors(
    total_q: int,
    mla_dims: dict,
    query_format: str,
    device: torch.device,
    dtype: torch.dtype,
):
    """Create input tensors for both decode and prefill modes.

    MLA requires different tensor formats for decode vs prefill:
    - Decode: Uses kv_lora_rank (512) dimension
    - Prefill: Uses qk_nope_head_dim (128) to stay under FlashAttention's 256 limit

    Args:
        total_q: Total number of query tokens
        mla_dims: MLA dimension configuration
        query_format: Either "tuple" or "concat"
        device: Target device
        dtype: Tensor dtype

    Returns:
        Tuple of (decode_inputs, prefill_inputs)
        - decode_inputs: Query tensor(s) for decode mode
        - prefill_inputs: Dict with 'q', 'k_c_normed', 'k_pe', 'k_scale' for prefill

    """
    if query_format == "tuple":
        # Decode mode format: (q_nope, q_pe) where q_nope has kv_lora_rank dim
        q_nope_decode = torch.randn(
            total_q,
            mla_dims["num_q_heads"],
            mla_dims["kv_lora_rank"],
            device=device,
            dtype=dtype,
        )
        q_pe = torch.randn(
            total_q,
            mla_dims["num_q_heads"],
            mla_dims["qk_rope_head_dim"],
            device=device,
            dtype=dtype,
        )
        decode_inputs = (q_nope_decode, q_pe)

        # For prefill, we need q with qk_nope_head_dim instead of kv_lora_rank
        q_nope_prefill = torch.randn(
            total_q,
            mla_dims["num_q_heads"],
            mla_dims["qk_nope_head_dim"],
            device=device,
            dtype=dtype,
        )
        prefill_q = torch.cat([q_nope_prefill, q_pe], dim=-1)
    else:  # concat
        decode_inputs = torch.randn(
            total_q,
            mla_dims["num_q_heads"],
            mla_dims["kv_lora_rank"] + mla_dims["qk_rope_head_dim"],
            device=device,
            dtype=dtype,
        )
        # For prefill with concat format
        prefill_q = torch.randn(
            total_q,
            mla_dims["num_q_heads"],
            mla_dims["qk_nope_head_dim"] + mla_dims["qk_rope_head_dim"],
            device=device,
            dtype=dtype,
        )

    # Create additional inputs needed for prefill forward
    k_c_normed = torch.randn(
        total_q,
        mla_dims["kv_lora_rank"],
        device=device,
        dtype=dtype,
    )
    k_pe = torch.randn(
        total_q,
        1,  # Single head for MLA
        mla_dims["qk_rope_head_dim"],
        device=device,
        dtype=dtype,
    )
    k_scale = torch.ones(1, device=device, dtype=torch.float32)

    output = torch.zeros(
        total_q,
        mla_dims["num_q_heads"] * mla_dims["v_head_dim"],
        device=device,
        dtype=dtype,
    )

    prefill_inputs = {
        "q": prefill_q,
        "k_c_normed": k_c_normed,
        "k_pe": k_pe,
        "k_scale": k_scale,
        "output": output,
    }

    return decode_inputs, prefill_inputs


# ============================================================================
# Backend Initialization
# ============================================================================


def _create_backend_impl(
    backend_cfg: dict,
    mla_dims: dict,
    vllm_config: VllmConfig,
    device: torch.device,
    max_num_tokens: int = 8192,
    index_topk: int | None = None,
    kv_cache_dtype: str = "auto",
):
    """Create backend implementation instance.

    Args:
        backend_cfg: Backend configuration dict from _get_backend_config()
        mla_dims: MLA dimension configuration
        vllm_config: VllmConfig instance
        device: Target device
        max_num_tokens: Maximum number of tokens for sparse indexer buffer
        index_topk: Topk value for sparse MLA backends
        kv_cache_dtype: KV cache dtype, e.g. "auto" or "fp8"

    Returns:
        Tuple of (impl, layer, builder_instance, indexer)

    """
    # Get classes from backend config (already resolved by _get_backend_config)
    impl_class = backend_cfg["impl_class"]
    builder_class = backend_cfg["builder_class"]

    # Calculate scale
    scale = 1.0 / np.sqrt(mla_dims["qk_nope_head_dim"] + mla_dims["qk_rope_head_dim"])

    kv_b_proj = _create_kv_b_proj(mla_dims, device)

    # Create indexer for sparse backends
    indexer = None
    if backend_cfg.get("is_sparse", False):
        if index_topk is None:
            index_topk = 2048  # Default topk for sparse MLA
        indexer = MockIndexer(
            max_num_tokens=max_num_tokens,
            topk_tokens=index_topk,
            device=device,
        )

    # Build impl kwargs
    impl_kwargs = {
        "num_heads": mla_dims["num_q_heads"],
        "head_size": mla_dims["head_dim"],
        "scale": scale,
        "num_kv_heads": mla_dims["num_kv_heads"],
        "alibi_slopes": None,
        "sliding_window": None,
        "kv_cache_dtype": kv_cache_dtype,
        "logits_soft_cap": None,
        "attn_type": "decoder",
        "kv_sharing_target_layer_name": None,
        "q_lora_rank": None,
        "kv_lora_rank": mla_dims["kv_lora_rank"],
        "qk_nope_head_dim": mla_dims["qk_nope_head_dim"],
        "qk_rope_head_dim": mla_dims["qk_rope_head_dim"],
        "qk_head_dim": mla_dims["qk_nope_head_dim"] + mla_dims["qk_rope_head_dim"],
        "v_head_dim": mla_dims["v_head_dim"],
        "kv_b_proj": kv_b_proj,
    }

    # Add indexer for sparse backends
    if indexer is not None:
        impl_kwargs["indexer"] = indexer

    # Create impl
    impl = impl_class(**impl_kwargs)

    # Initialize DCP attributes
    if not hasattr(impl, "dcp_world_size") or impl.dcp_world_size in (None, -1):
        impl.dcp_world_size = 1
        impl.dcp_rank = 0

    # Create KV cache spec for MockLayer
    from vllm.v1.kv_cache_interface import AttentionSpec

    kv_cache_spec = AttentionSpec(
        block_size=backend_cfg["block_size"] or vllm_config.cache_config.block_size,
        num_kv_heads=1,  # MLA uses 1 KV head
        head_size=576,  # MLA head dim
        dtype=torch.bfloat16,
    )

    # Create mock layer
    layer = MockLayer(
        device,
        impl=impl,
        kv_cache_spec=kv_cache_spec,
        attn_backend=backend_cfg["backend_class"],
    )
    for name in (
        "q_lora_rank",
        "kv_lora_rank",
        "qk_nope_head_dim",
        "qk_rope_head_dim",
        "v_head_dim",
    ):
        setattr(layer, name, impl_kwargs[name])

    # Attach a prefill backend (MLAAttention does this in __init__; the metadata
    # builder reads layer.prefill_backend from static_forward_context).
    from vllm.v1.attention.backends.mla.prefill import get_mla_prefill_backend

    prefill_backend_cls = get_mla_prefill_backend(vllm_config)
    layer.prefill_backend = prefill_backend_cls(
        num_heads=mla_dims["num_q_heads"],
        scale=(mla_dims["qk_nope_head_dim"] + mla_dims["qk_rope_head_dim"]) ** -0.5,
        kv_lora_rank=mla_dims["kv_lora_rank"],
        qk_nope_head_dim=mla_dims["qk_nope_head_dim"],
        qk_rope_head_dim=mla_dims["qk_rope_head_dim"],
        v_head_dim=mla_dims["v_head_dim"],
        vllm_config=vllm_config,
    )

    from vllm.model_executor.layers.attention.mla_attention import (
        _DecodeConcatQuantFP8,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape

    layer._decode_concat_quant_fp8_op = _DecodeConcatQuantFP8(
        static=True, group_shape=GroupShape.PER_TENSOR, compile_native=True
    )

    # Create builder instance if needed
    builder_instance = None
    if builder_class:
        # Populate static_forward_context so builder can find the layer
        # MockLayer inherits from AttentionLayerBase, so isinstance checks pass
        vllm_config.compilation_config.static_forward_context = {"placeholder": layer}

        builder_instance = builder_class(
            kv_cache_spec=kv_cache_spec,
            layer_names=["placeholder"],
            vllm_config=vllm_config,
            device=device,
        )

    return impl, layer, builder_instance, indexer


# ============================================================================
# Config Helpers
# ============================================================================


def _extract_mla_dims_from_config(config) -> dict | None:
    """Extract MLA dimensions from BenchmarkConfig if all required fields are present.

    Args:
        config: BenchmarkConfig instance

    Returns:
        Dict with MLA dimensions if all fields are provided, None otherwise

    """
    # Check if all MLA-specific fields are provided
    if all(
        [
            config.kv_lora_rank is not None,
            config.qk_nope_head_dim is not None,
            config.qk_rope_head_dim is not None,
            config.v_head_dim is not None,
        ]
    ):
        return {
            "kv_lora_rank": config.kv_lora_rank,
            "qk_nope_head_dim": config.qk_nope_head_dim,
            "qk_rope_head_dim": config.qk_rope_head_dim,
            "v_head_dim": config.v_head_dim,
            "num_q_heads": config.num_q_heads,
            "num_kv_heads": config.num_kv_heads,
            "head_dim": config.head_dim,
        }
    # Fallback: if MLA fields not fully specified, try to construct from basic fields
    elif config.head_dim == 576:
        # This looks like a DeepSeek MLA config, use standard dimensions with custom
        # head count
        return {
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "num_q_heads": config.num_q_heads,
            "num_kv_heads": config.num_kv_heads,
            "head_dim": config.head_dim,
        }
    return None


# ============================================================================
# Benchmark Execution
# ============================================================================


def _run_single_benchmark(
    config,
    impl,
    layer,
    builder_instance,
    backend_cfg: dict,
    mla_dims: dict,
    device: torch.device,
    indexer=None,
    kv_cache_dtype: str | None = None,
    output_scale: float | None = None,
    fuse_quant_op: bool = False,
) -> BenchmarkResult:
    """Run a single benchmark iteration.

    Args:
        config: BenchmarkConfig instance
        impl: Backend implementation instance
        layer: MockLayer instance
        builder_instance: Metadata builder instance
        backend_cfg: Backend configuration dict
        mla_dims: MLA dimension configuration
        device: Target device
        indexer: Optional MockIndexer for sparse backends
        kv_cache_dtype: KV cache dtype. None keeps the backend default.
        output_scale: Static per-tensor FP8 scale for prefill output. None
            keeps the plain bf16 output (no quantization).
        fuse_quant_op: With output_scale set, True lets the prefill kernel write
            FP8 directly; False runs bf16 attention then a standalone static-FP8
            quant. The delta isolates the saved post-quant kernel.

    Returns:
        BenchmarkResult with timing statistics

    """
    # Parse batch spec
    requests = parse_batch_spec(config.batch_spec)
    q_lens = [r.q_len for r in requests]
    kv_lens = [r.kv_len for r in requests]
    total_q = sum(q_lens)
    max_kv_len = max(kv_lens)

    # Determine block size
    block_size = backend_cfg["block_size"] or config.block_size

    # Build metadata
    metadata, num_blocks = _build_attention_metadata(
        requests, block_size, device, builder_instance
    )

    # Create KV cache
    if kv_cache_dtype is None:
        kv_cache_dtype = getattr(config, "kv_cache_dtype", "auto")
    head_size = mla_dims["kv_lora_rank"] + mla_dims["qk_rope_head_dim"]
    if kv_cache_dtype == "fp8_ds_mla":
        # FlashMLA sparse custom format: 656 bytes per token, stored as uint8.
        # Layout: kv_lora_rank fp8 bytes + 4 float32 tile scales
        #         + 2*rope_dim bf16 bytes
        # = 512 + 16 + 128 = 656 bytes for DeepSeek dims.
        kv_cache = torch.zeros(
            num_blocks,
            block_size,
            656,
            device=device,
            dtype=torch.uint8,
        )
    elif kv_cache_dtype == "fp8":
        from vllm.platforms import current_platform

        kv_cache = torch.zeros(
            num_blocks,
            block_size,
            head_size,
            device=device,
            dtype=torch.uint8,
        ).view(current_platform.fp8_dtype())
    else:
        kv_cache = torch.zeros(
            num_blocks,
            block_size,
            head_size,
            device=device,
            dtype=torch.bfloat16,
        )

    # Fill indexer with random indices for sparse backends
    is_sparse = backend_cfg.get("is_sparse", False)
    if is_sparse and indexer is not None:
        indexer.fill_indices(
            total_q,
            max_kv_len,
            getattr(config, "sparse_mla_topk_pattern", "random"),
        )

    if is_sparse:
        if config.sparse_mla_route is not None:
            if (
                metadata.prefill is None
                and config.sparse_mla_route is not SparseMLAPrefillRoute.SPARSE_MQA
            ):
                raise RuntimeError("Sparse MLA MHA benchmark requires prefill metadata")
            if metadata.prefill is not None:
                metadata.prefill.route = config.sparse_mla_route
        has_prefill = (
            metadata.prefill is not None
            and metadata.prefill.route is not SparseMLAPrefillRoute.SPARSE_MQA
        )
        has_decode = metadata.num_decode_tokens > 0 or not has_prefill
    else:
        has_decode = metadata.decode is not None
        has_prefill = metadata.prefill is not None
    if not has_decode and not has_prefill:
        raise RuntimeError("Metadata has neither decode nor prefill metadata")
    if output_scale is not None and not has_prefill:
        raise ValueError("FP8 output benchmarking requires an MHA prefill route")
    actual_route = None
    if is_sparse:
        actual_route = (
            metadata.prefill.route
            if metadata.prefill is not None
            else SparseMLAPrefillRoute.SPARSE_MQA
        )

    num_decode = (
        metadata.num_decode_tokens
        if (has_decode and has_prefill)
        else total_q
        if has_decode
        else 0
    )
    num_prefill = total_q - num_decode

    # Some backends requires fp8 queries when using fp8 KV cache.
    is_fp8_kvcache = kv_cache_dtype.startswith("fp8")
    quantize_query = is_fp8_kvcache and getattr(
        impl, "supports_quant_query_input", False
    )

    # quantize_query forces concat format
    query_fmt = "concat" if quantize_query else backend_cfg["query_format"]

    # Create decode query tensors
    if has_decode:
        decode_inputs, _ = _create_input_tensors(
            num_decode, mla_dims, query_fmt, device, torch.bfloat16
        )
        # Cast decode query to fp8 if the backend supports it
        if quantize_query:
            from vllm.platforms import current_platform

            if isinstance(decode_inputs, tuple):
                decode_inputs = torch.cat(list(decode_inputs), dim=-1)
            decode_inputs = decode_inputs.to(current_platform.fp8_dtype())

    # Create prefill input tensors
    if has_prefill:
        _, prefill_inputs = _create_input_tensors(
            num_prefill, mla_dims, query_fmt, device, torch.bfloat16
        )

    # Prefill FP8 output: fused (kernel writes e4m3) vs separate post-quant.
    prefill_fp8_output = None
    prefill_output_scale = None
    prefill_quant_op = None
    if has_prefill and output_scale is not None:
        from vllm.platforms import current_platform

        prefill_output_scale = torch.tensor(
            [output_scale], device=device, dtype=torch.float32
        )
        if fuse_quant_op:
            prefill_fp8_output = torch.empty_like(
                prefill_inputs["output"], dtype=current_platform.fp8_dtype()
            )
        else:
            from vllm.model_executor.layers.quantization.input_quant_fp8 import (
                QuantFP8,
            )
            from vllm.model_executor.layers.quantization.utils.quant_utils import (
                GroupShape,
            )

            prefill_quant_op = QuantFP8(static=True, group_shape=GroupShape.PER_TENSOR)

    fused_output = output_scale is not None and fuse_quant_op

    # Build forward function (runs a single decode/prefill pass)
    def forward_fn():
        results = []
        if has_decode:
            results.append(impl.forward_mqa(decode_inputs, kv_cache, metadata, layer))
        if has_prefill:
            out = impl.forward_mha(
                prefill_inputs["q"],
                prefill_inputs["k_c_normed"],
                prefill_inputs["k_pe"],
                kv_cache,
                metadata,
                prefill_inputs["k_scale"],
                prefill_fp8_output if fused_output else prefill_inputs["output"],
            )
            if fused_output:
                out = prefill_fp8_output
            elif prefill_quant_op is not None:
                out, _ = prefill_quant_op(
                    prefill_inputs["output"], prefill_output_scale
                )
            results.append(out)
        return results[0] if len(results) == 1 else tuple(results)

    def benchmark_fn():
        for _ in range(config.num_layers):
            forward_fn()

    if config.ncu_profile:
        run_ncu_profile(benchmark_fn)
        return BenchmarkResult(
            config=config,
            mean_time=0.0,
            median_time=0.0,
            std_time=0.0,
            min_time=0.0,
            max_time=0.0,
            throughput_tokens_per_sec=0.0,
            actual_sparse_mla_route=actual_route,
        )

    if config.torch_profile:
        profile_dir = Path(
            config.torch_profile_dir or "benchmark_outputs/torch_profiles"
        )
        profile_dir.mkdir(parents=True, exist_ok=True)
        trace_name = _safe_profile_name(f"{config.backend}_{config.batch_spec}")
        trace_path = profile_dir / f"{trace_name}.json"
        iters = max(config.torch_profile_iters, 1)

        forward_fn()
        torch.accelerator.synchronize()
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
        ) as prof:
            for _ in range(iters):
                forward_fn()
                torch.accelerator.synchronize()
                prof.step()
        prof.export_chrome_trace(str(trace_path))
        print(f"Saved PyTorch profiler trace to {trace_path}")
        print(
            prof.key_averages().table(
                sort_by="cuda_time_total",
                row_limit=25,
            )
        )
        return BenchmarkResult(
            config=config,
            mean_time=0.0,
            median_time=0.0,
            std_time=0.0,
            min_time=0.0,
            max_time=0.0,
            throughput_tokens_per_sec=0.0,
            actual_sparse_mla_route=actual_route,
        )

    all_ms = run_do_bench(benchmark_fn, config.use_cuda_graphs, config.warmup_ms)

    # Convert ms to seconds per layer
    times = [t / 1000.0 / config.num_layers for t in all_ms]
    mean_time = statistics.mean(times)

    return BenchmarkResult(
        config=config,
        mean_time=mean_time,
        median_time=statistics.median(times),
        std_time=statistics.stdev(times) if len(times) > 1 else 0.0,
        min_time=min(times),
        max_time=max(times),
        throughput_tokens_per_sec=total_q / mean_time if mean_time > 0 else 0,
        actual_sparse_mla_route=actual_route,
    )


def _run_mla_benchmark_batched(
    backend: str,
    configs_with_params: list[tuple],  # [(config, threshold, num_splits), ...]
    index_topk: int = 2048,
    decode_kernel: str | None = None,
    prefill_backend: str | None = None,
    output_scale: float | None = None,
    fuse_quant_op: bool = False,
) -> list[BenchmarkResult]:
    """Unified batched MLA benchmark runner for all backends.

    Works for: flashattn_mla, flashmla, flashinfer_mla, cutlass_mla,
               flashinfer_mla_sparse, flashmla_sparse

    This function reuses backend initialization across multiple benchmarks
    to avoid setup/teardown overhead.

    Args:
        backend: Backend name (decode backend used for impl construction)
        configs_with_params: List of (config, threshold, num_splits) tuples
            - threshold: reorder_batch_threshold (FlashAttn/FlashMLA only)
            - num_splits: num_kv_splits (CUTLASS only)
        index_topk: Topk value for sparse MLA backends (default 2048)
        decode_kernel: ROCM_AITER_MLA only: run single-token decode on an fp8
            KV cache with "asm" (mla_decode_fwd) or "gluon" (mla_gluon) instead
            of the kernel the builder's batch-size rule picks. None keeps the
            rule.
        prefill_backend: Prefill backend name (e.g., "fa3", "fa4").
            When set, forces the specified FlashAttention version for prefill.
        output_scale: Static per-tensor FP8 scale for prefill output. None
            keeps the plain bf16 output (no quantization).
        fuse_quant_op: With output_scale set, True lets the prefill kernel write
            FP8 directly; False runs bf16 attention then a standalone quant.

    Returns:
        List of BenchmarkResult objects

    """
    if not configs_with_params:
        return []

    backend_cfg = _get_backend_config(backend)
    device = torch.device(configs_with_params[0][0].device)
    torch.accelerator.set_device_index(device)

    # Determine block size
    config_block_size = configs_with_params[0][0].block_size
    block_size = backend_cfg["block_size"] or config_block_size

    # Extract MLA dimensions from the first config
    first_config = configs_with_params[0][0]
    mla_dims = _extract_mla_dims_from_config(first_config)

    # A config-level top-k overrides the runner default (single-config runs).
    index_topk = first_config.index_topk or index_topk
    if first_config.flashmla_small_head_kernel == "padded" and index_topk % 128:
        raise ValueError("The padded FlashMLA baseline requires top-k % 128 == 0")

    # If config didn't provide MLA dims, fall back to default model
    if mla_dims is None:
        mla_dims = setup_mla_dims("deepseek-v3")

    # Determine if this is a sparse backend
    is_sparse = backend_cfg.get("is_sparse", False)

    # Extract kv_cache_dtype from the first config
    kv_cache_dtype = getattr(first_config, "kv_cache_dtype", "auto")

    # FlashMLA sparse only supports "fp8_ds_mla" internally (not generic "fp8").
    # Remap here so the user can pass --kv-cache-dtype fp8 regardless of backend.
    if backend.upper() == "FLASHMLA_SPARSE" and kv_cache_dtype == "fp8":
        kv_cache_dtype = "fp8_ds_mla"

    # Compute max total_q across all configs so the metadata builder buffer
    # and scheduler config are large enough for all batch specs.
    max_total_q = max(
        sum(r.q_len for r in parse_batch_spec(cfg.batch_spec))
        for cfg, *_ in configs_with_params
    )
    max_model_len = max(
        max_total_q,
        max(
            getattr(cfg, "max_model_len", None) or 32768
            for cfg, *_ in configs_with_params
        ),
    )

    # Create and set vLLM config for MLA (reused across all benchmarks)
    vllm_config = create_minimal_vllm_config(
        model_name="deepseek-v3",  # Used only for model path
        block_size=block_size,
        max_num_batched_tokens=max_total_q,
        max_model_len=max_model_len,
        mla_dims=mla_dims,  # Use custom dims from config or default
        index_topk=index_topk if is_sparse else None,
        prefill_backend=prefill_backend,
        kv_cache_dtype=kv_cache_dtype,
    )

    results = []

    # Initialize workspace manager (needed by metadata builders)
    from vllm.v1.worker.workspace import (
        init_workspace_manager,
        is_workspace_manager_initialized,
    )

    if not is_workspace_manager_initialized():
        init_workspace_manager(device)

    with set_current_vllm_config(vllm_config):
        _ensure_single_rank_model_parallel()

        # Create backend impl, layer, builder, and indexer (reused across benchmarks)
        impl, layer, builder_instance, indexer = _create_backend_impl(
            backend_cfg,
            mla_dims,
            vllm_config,
            device,
            max_num_tokens=max_total_q,
            index_topk=index_topk if is_sparse else None,
            kv_cache_dtype=kv_cache_dtype,
        )
        if decode_kernel is not None:
            if decode_kernel not in ("asm", "gluon") or not getattr(
                builder_instance, "_gluon_fp8_decode_max_batch", 0
            ):
                raise ValueError(
                    f"decode_kernel={decode_kernel!r} needs 'asm' or 'gluon' and "
                    "ROCM_AITER_MLA where its fp8 decode rule applies (see "
                    "_gluon_fp8_decode_max_batch)"
                )
            builder_instance._gluon_fp8_decode_max_batch = (
                max_total_q if decode_kernel == "gluon" else 0
            )

        # Force the small-head kernel choice for A/B benchmarking. The
        # production dispatch stays untouched; only this impl instance is
        # overridden. 64 heads take the same path in both arms.
        small_head_kernel = first_config.flashmla_small_head_kernel
        if small_head_kernel is not None:
            if backend.upper() != "FLASHMLA_SPARSE":
                raise ValueError(
                    "flashmla_small_head_kernel only applies to FLASHMLA_SPARSE"
                )
            if small_head_kernel == "native":
                impl._should_use_bf16_small_head_kernel = lambda actual_num_heads: (
                    actual_num_heads in (8, 16, 32)
                )
            elif small_head_kernel == "padded":
                impl._should_use_bf16_small_head_kernel = lambda actual_num_heads: False
            else:
                raise ValueError(
                    "flashmla_small_head_kernel must be 'native' or 'padded', "
                    f"got {small_head_kernel!r}"
                )

        # Verify the actual prefill backend matches what was requested. The
        # selector + impl construction already raise on misuse; here we just
        # check the resolved class against the requested name as a sanity guard.
        if prefill_backend is not None:
            expected_class = {
                "fa2": "FlashAttnPrefillBackend",
                "fa3": "FlashAttnPrefillBackend",
                "fa4": "FlashAttnPrefillBackend",
                "flashinfer": "FlashInferPrefillBackend",
                "trtllm": "TrtllmRaggedPrefillBackend",
                "tokenspeed": "TokenspeedMLAPrefillBackend",
            }.get(prefill_backend)
            actual_class = type(getattr(layer, "prefill_backend", None)).__name__
            if expected_class and actual_class != expected_class:
                raise RuntimeError(
                    f"Prefill backend '{prefill_backend}' requested "
                    f"{expected_class}, got {actual_class}. Check "
                    f"attention_config plumbing or installed deps."
                )
            if prefill_backend in {"fa2", "fa3", "fa4"}:
                fa_version = int(prefill_backend[2:])
                actual_fa_version = getattr(
                    layer.prefill_backend, "vllm_flash_attn_version", None
                )
                if actual_fa_version != fa_version:
                    raise RuntimeError(
                        f"Prefill backend '{prefill_backend}' requested FA "
                        f"version {fa_version}, got "
                        f"{actual_fa_version} on {actual_class}."
                    )
        # Run each benchmark with the shared impl
        for config, threshold, num_splits in configs_with_params:
            vllm_config.attention_config.sparse_mla_force_mqa = (
                config.sparse_mla_route is SparseMLAPrefillRoute.SPARSE_MQA
            )
            force_masked_mha = (
                is_sparse
                and config.sparse_mla_route is SparseMLAPrefillRoute.MASKED_MHA
            )
            if force_masked_mha:
                if prefill_backend not in (None, "fa4"):
                    raise ValueError(
                        "Sparse MLA masked MHA requires prefill_backend=fa4"
                    )
                impl.masked_mha_available = True
                from vllm.model_executor.layers.attention.sparse_mla_attention import (
                    GLOBAL_TOPK_MASK_MAX_BYTES,
                    _topk_mask_shape,
                )

                requests = parse_batch_spec(config.batch_spec)
                max_query_len = max(request.q_len for request in requests)
                mask_shape = _topk_mask_shape(
                    len(requests), max_query_len, max_query_len
                )
                mask_words = max(
                    GLOBAL_TOPK_MASK_MAX_BYTES // torch.int32.itemsize,
                    mask_shape[0] * mask_shape[1] * mask_shape[2],
                )
                if (
                    builder_instance.topk_mask_workspace is None
                    or builder_instance.topk_mask_workspace.numel() != mask_words
                ):
                    builder_instance.topk_mask_workspace = torch.zeros(
                        mask_words,
                        dtype=torch.int32,
                        device=device,
                    )

            # Set threshold for this benchmark (FlashAttn/FlashMLA only)
            original_threshold = None
            effective_threshold = threshold
            force_mha = is_sparse and config.sparse_mla_route in (
                SparseMLAPrefillRoute.DENSE_MHA,
                SparseMLAPrefillRoute.MASKED_MHA,
            )
            if force_mha:
                # Sparse MLA normally treats q_len <= 1 as decode. Use an
                # impossible threshold so forced MHA benchmarks actually run
                # the prefill/MHA path, including q_len=1 short extends.
                effective_threshold = -1
            if effective_threshold is not None and builder_instance:
                original_threshold = builder_instance.reorder_batch_threshold
                builder_instance.reorder_batch_threshold = effective_threshold

            # Set num_splits for CUTLASS
            original_num_splits = None
            if num_splits is not None and hasattr(impl, "_num_kv_splits"):
                original_num_splits = impl._num_kv_splits
                impl._num_kv_splits = num_splits

            try:
                result = _run_single_benchmark(
                    config,
                    impl,
                    layer,
                    builder_instance,
                    backend_cfg,
                    mla_dims,
                    device,
                    indexer=indexer,
                    kv_cache_dtype=kv_cache_dtype,
                    output_scale=output_scale,
                    fuse_quant_op=fuse_quant_op,
                )
                results.append(result)
                if (
                    prefill_backend is not None
                    and config.sparse_mla_route is None
                    and result.actual_sparse_mla_route
                    is SparseMLAPrefillRoute.SPARSE_MQA
                ):
                    logger.warning_once(
                        "The actual sparse MLA route is SPARSE_MQA; requested "
                        "prefill backend %r was not executed. Set "
                        "BenchmarkConfig.sparse_mla_route explicitly to benchmark MHA.",
                        prefill_backend,
                    )

            finally:
                # Restore original threshold
                if original_threshold is not None:
                    builder_instance.reorder_batch_threshold = original_threshold

                # Restore original num_splits
                if original_num_splits is not None:
                    impl._num_kv_splits = original_num_splits

    return results


# ============================================================================
# Public API
# ============================================================================


def run_mla_benchmark(
    backend: str,
    config,
    reorder_batch_threshold: int | None = None,
    num_kv_splits: int | None = None,
    decode_kernel: str | None = None,
    index_topk: int = 2048,
    prefill_backend: str | None = None,
    *,
    output_scale: float | None = None,
    fuse_quant_op: bool = False,
) -> BenchmarkResult | list[BenchmarkResult]:
    """Unified MLA benchmark runner for all backends.

    Works for: flashattn_mla, flashmla, flashinfer_mla, cutlass_mla,
               flashinfer_mla_sparse, flashmla_sparse

    Always uses batched execution internally for optimal performance.

    Args:
        backend: Backend name (flashattn_mla, flashmla, flashinfer_mla, cutlass_mla,
                 flashinfer_mla_sparse, flashmla_sparse)
        config: BenchmarkConfig or list of (BenchmarkConfig, param) tuples
        reorder_batch_threshold: Threshold override for FlashAttn/FlashMLA
                                 (single config mode only)
        num_kv_splits: Number of KV splits for CUTLASS (single config mode only)
        decode_kernel: ROCM_AITER_MLA fp8-KV decode kernel to pin, "asm" or
            "gluon". See _run_mla_benchmark_batched.
        index_topk: Topk value for sparse MLA backends (default 2048)
        prefill_backend: Backend used for MHA prefill (e.g., "fa3", "fa4").
            Sparse MLA routing is controlled by config.sparse_mla_route.
        output_scale: Static per-tensor FP8 scale for prefill output (None = bf16).
        fuse_quant_op: With output_scale set, fuse the FP8 write into the prefill
            kernel vs a standalone post-quant kernel. See _run_single_benchmark.

    Returns:
        BenchmarkResult (single mode) or list of BenchmarkResult (batched mode)

    """
    # Normalize to batched mode: (config, threshold, num_splits)
    if isinstance(config, list):
        # Already in batched format
        if len(config) > 0 and isinstance(config[0], tuple):
            # Format: [(cfg, param), ...] where param is threshold or num_splits
            if backend in ("flashattn_mla", "flashmla", "flashmla_sparse"):
                configs_with_params = [(cfg, param, None) for cfg, param in config]
            else:  # cutlass_mla, flashinfer_mla, or sparse backends
                configs_with_params = [(cfg, None, param) for cfg, param in config]
        else:
            # Format: [cfg, ...] - just configs
            configs_with_params = [(cfg, None, None) for cfg in config]
        return_single = False
    else:
        # Single config: convert to batched format
        configs_with_params = [(config, reorder_batch_threshold, num_kv_splits)]
        return_single = True

    # Use unified batched execution
    results = _run_mla_benchmark_batched(
        backend,
        configs_with_params,
        index_topk,
        decode_kernel=decode_kernel,
        prefill_backend=prefill_backend,
        output_scale=output_scale,
        fuse_quant_op=fuse_quant_op,
    )

    # Return single result or list based on input
    return results[0] if return_single else results
