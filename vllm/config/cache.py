# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from dataclasses import field
from functools import cache
from typing import Any, ClassVar, Literal, Protocol, get_args, runtime_checkable

import torch
from pydantic import Field, field_validator, model_validator

from vllm.config.utils import CompileFactors, config, get_compile_factors
from vllm.logger import init_logger
from vllm.utils.cpu_resource_utils import parse_id_list
from vllm.utils.torch_utils import (
    STR_DTYPE_TO_TORCH_DTYPE,
)
from vllm.v1.kv_cache_interface import (
    DS_MLA_STATE_CONTENT_BYTES,
    KVQuantMode,
    is_quantized_kv_cache,
    kv_cache_uses_per_token_head_scales,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

logger = init_logger(__name__)

_LAYOUT_COMPAT_ALIASES = {
    "NHD": "LBNHC",
    "HND": "LBHNC",
}


@cache
def _layout_from_name(layout_name: str) -> KVCacheLayout:
    layout_name = _LAYOUT_COMPAT_ALIASES.get(layout_name, layout_name)
    try:
        return KVCacheLayout[layout_name]
    except KeyError:
        raise ValueError(
            f"Unknown KV cache layout {layout_name!r}. "
            f"Valid layouts: {[m.name for m in KVCacheLayout]}"
        ) from None


CacheDType = Literal[
    "auto",
    "float16",
    "bfloat16",
    "fp8",
    "fp8_e4m3",
    "fp8_e5m2",
    "fp8_inc",
    "fp8_ds_mla",
    "nvfp4_ds_mla",
    "turboquant_k8v4",
    "turboquant_4bit_nc",
    "turboquant_k3v4_nc",
    "turboquant_3bit_nc",
    "octave_k3v4",
    "octave_k3v3",
    "octave_k3v3_compact",
    "ultraquant_4bit",
    "int4_per_token_head",
    "int8_per_token_head",
    "fp8_per_token_head",
    "nvfp4",
    "nvfp4_4over6",
    "mxfp4_mla",
    # Recipes expanded by `CacheConfig` into per-attention-type dtypes; see
    # `KV_CACHE_DTYPE_RECIPES`.
    "nvfp4_swa_fp8",
    "nvfp4_4over6_swa_fp8",
]

# Mutable mirror of the CacheDType Literal. Custom dtypes registered by
# platform backends are appended here at registration time. Never snapshot
# this list (no list(...), tuple(...), or import-time key capture) —
# later-registered entries must stay visible to all consumers.
KV_CACHE_DTYPES: list[str] = list(get_args(CacheDType))


@runtime_checkable
class KVCacheDTypeHandler(Protocol):
    """Contract for a custom `--kv-cache-dtype` value.

    A platform backend implements this protocol to answer the questions vLLM
    currently answers with closed tables (`STR_DTYPE_TO_TORCH_DTYPE` /
    `get_kv_quant_mode` / `is_quantized_kv_cache`). A single handler may
    be device-aware (e.g., resolving different torch dtypes per device
    generation).
    """

    name: str

    def torch_dtype(self) -> torch.dtype:
        """Storage dtype for KV cache tensors.

        Called once at registration time; the result is injected into the
        shared `STR_DTYPE_TO_TORCH_DTYPE` dict so existing consumers need no
        changes. The device must already be resolvable (registration runs at
        platform activation time).
        """
        ...

    def quant_mode(self) -> KVQuantMode:
        """The `KVQuantMode` used by generic kernels.

        Return an existing mode to reuse generic kernel paths, or
        `KVQuantMode.CUSTOM` when the backend fully self-manages kernel
        dispatch.
        """
        ...


# Custom dtype handlers: name -> handler instance. Defined after
# KVCacheDTypeHandler so the annotation resolves at module load time.
_KV_CACHE_DTYPE_HANDLERS: dict[str, KVCacheDTypeHandler] = {}


def register_kv_cache_dtype(name: str):
    """Register a custom `--kv-cache-dtype` value (eager decorator).

    Runs at platform activation time (first `current_platform` access),
    which is after `--help` exits and before any KV cache tensor is
    allocated. During decoration the handler will:

    - append `name` to the mutable `KV_CACHE_DTYPES` list (driving
      Pydantic + CLI validation);
    - resolve `torch_dtype()` once and inject it into
      `STR_DTYPE_TO_TORCH_DTYPE`, so all existing `dict[name]` /
      `name in dict` sites need zero changes;
    - be stored for later `quant_mode()` queries.

    Examples:
        >>> @register_kv_cache_dtype("int8")
        ... class Int8Handler:
        ...     name = "int8"
        ...
        ...     def torch_dtype(self):
        ...         return torch.int8
        ...
        ...     def quant_mode(self):
        ...         return KVQuantMode.CUSTOM

    """

    def _decorate(cls):
        if name in KV_CACHE_DTYPES:
            logger.warning(
                "The kv-cache-dtype '%s' already exists and will be "
                "overwritten by handler %s.",
                name,
                cls,
            )
        else:
            KV_CACHE_DTYPES.append(name)
        inst = cls()
        # Inject into the shared dtype dict in-place so every existing
        # direct [] / `in` access site sees the new entry.
        STR_DTYPE_TO_TORCH_DTYPE[name] = inst.torch_dtype()
        _KV_CACHE_DTYPE_HANDLERS[name] = inst
        return cls

    return _decorate


def get_kv_cache_dtype_handler(name: str) -> KVCacheDTypeHandler | None:
    """Return the handler for `name`.

    Returns None for upstream dtypes that have no handler (the dtype table
    already covers these).
    """
    return _KV_CACHE_DTYPE_HANDLERS.get(name)


def is_known_kv_cache_dtype(name: str) -> bool:
    """Whether `name` is a valid `--kv-cache-dtype` value."""
    return name in KV_CACHE_DTYPES


# `--kv-cache-dtype` recipes: name -> (full-attention dtype, sliding-window
# dtype). The full-attention dtype must be the more compressed one, since
# sliding-window pages are padded up to the full-attention page.
KV_CACHE_DTYPE_RECIPES: dict[str, tuple[CacheDType, CacheDType]] = {
    "nvfp4_swa_fp8": ("nvfp4", "fp8"),
    "nvfp4_4over6_swa_fp8": ("nvfp4_4over6", "fp8"),
}


MambaDType = Literal["auto", "float32", "float16", "bfloat16"]
MambaSSMDType = Literal["auto", "float32", "float16", "bfloat16", "int8", "fp8"]
QUANTIZED_MAMBA_SSM_DTYPES: tuple[str, ...] = ("int8", "fp8")
"""SSM state dtypes stored with an FP32 scale per state row."""
PrefixCachingHashAlgo = Literal["sha256", "sha256_cbor", "xxhash", "xxhash_cbor"]
KVOffloadingBackend = Literal["native", "lmcache"]


@config
class CacheConfig:
    """Configuration for the KV cache."""

    DEFAULT_BLOCK_SIZE: ClassVar[int] = 64
    DEFAULT_GPU_MEMORY_UTILIZATION: ClassVar[float] = 0.92

    block_size: int = Field(default=None, gt=0)  # type: ignore[assignment]
    """Size of a contiguous cache block in number of tokens.
    Accepts None (meaning "use default"). After construction, always int."""
    user_specified_block_size: bool = field(default=False, init=False)
    """Whether block_size was explicitly provided. Derived automatically."""
    kv_cache_layout: str | None = field(default=None, init=False)
    """Resolved physical KV cache layout name (a `KVCacheLayout` member).

    `None` means the layout has not been resolved yet. The engine core
    resolves it once (`resolve_kv_cache_layout`) before memory profiling, and
    every worker process adopts the resolved name — via the
    `set_kv_cache_layout` RPC, or `KVCacheConfig.kv_cache_layout` for
    workers spawned after resolution — before the KV cache is allocated. Once
    set the value is final and read with `get_resolved_kv_cache_layout`,
    which raises on `None`. Tests and standalone tools may pre-set a value,
    which resolution then honors as-is."""
    prefix_match_unit: int | None = Field(default=None, gt=0)
    """The finest token boundary (in tokens) a prefix-cache hit can land on.

    Prefix-cache keys are computed every `prefix_match_unit` tokens. It can
    be set finer than the physical KV cache block sizes (e.g. 32 vs a
    1024-token hybrid-model block) as long as every KV cache group's
    `block_size` is divisible by it, enabling cache hits at boundaries
    inside a physical block. It controls matching granularity only, not how
    often states are stored.

    An explicit value fails at startup if prefix-cache hits would fall back
    to the scheduler block size (for example, when a sliding-window group
    requires block-aligned lookups).

    This equals to the `hash_block_size` used throughout the KV cache code.
    """
    gpu_memory_utilization: float | None = Field(default=None, gt=0, le=1)
    """The fraction of GPU memory to be used for the model executor, which can
    range from 0 to 1. For example, a value of 0.5 would imply 50% GPU memory
    utilization. This is a per-instance limit, and only applies to the current
    vLLM instance. It does not matter if you have another vLLM instance running
    on the same GPU. For example, if you have two vLLM instances running on the
    same GPU, you can set the GPU memory utilization to 0.5 for each instance.
    On non-GPU installs, this value controls the corresponding device memory
    utilization.

    If unspecified, 1.0 with the extensible KV cache (sized from measured
    memory) and 0.92 otherwise; see `resolved_gpu_memory_utilization`.

    With the extensible KV cache (the default on CUDA and ROCm), leave this
    unset unless something needs memory that vLLM does not measure: other
    processes sharing the GPU (including ones that allocate after vLLM has
    started), unified-memory devices whose memory the CPU also uses, weight
    transfer buffers for weight updates, or KV connectors that allocate their
    own device buffers. A lower value takes memory away from the KV cache."""

    @property
    def device_memory_utilization(self) -> float | None:
        """Device-neutral alias for `gpu_memory_utilization`."""
        return self.gpu_memory_utilization

    @device_memory_utilization.setter
    def device_memory_utilization(self, value: float | None) -> None:
        self.gpu_memory_utilization = value

    cache_dtype: CacheDType | str = "auto"
    """Data type for kv cache storage. If "auto", will use model data type.
    An explicit float16 or bfloat16 must match the model data type.
    Custom dtypes can registered by platform backends via
    `register_kv_cache_dtype` are accepted (see vllm.config.cache).
    CUDA 11.8+ supports fp8 (=fp8_e4m3) and fp8_e5m2. ROCm (AMD GPU) supports
    fp8 (=fp8_e4m3). Intel Gaudi (HPU) supports fp8 (using fp8_inc).
    Some models (namely DeepSeekV3.2) default to fp8, set to bfloat16 to use
    bfloat16 instead, this is an invalid option for models that do not default
    to fp8.
    "nvfp4_4over6" uses the NVFP4 layout and selects between max/6 and max/4
    scales per 16 values by minimizing squared reconstruction error.
    "nvfp4_swa_fp8" and "nvfp4_4over6_swa_fp8" store full-attention layers in
    "nvfp4" / "nvfp4_4over6" and sliding-window layers in "fp8".
    On dense MLA models, "nvfp4" stores the latent as NVFP4 and the RoPE dims as
    fp8 (FLASHINFER_MLA on SM100/SM103).
    """
    is_attention_free: bool = False
    """Whether the model is attention-free. This is primarily set in
    `ModelConfig` and that value should be manually duplicated here."""
    num_gpu_blocks_override: int | None = None
    """Number of GPU blocks to use. This overrides the profiled `num_gpu_blocks`
    if specified. Does nothing if `None`. Used for testing preemption."""
    sliding_window: int | None = None
    """Sliding window size for the KV cache. This is primarily set in
    `ModelConfig` and that value should be manually duplicated here."""
    enable_prefix_caching: bool = True
    """Whether to enable prefix caching."""
    prefix_caching_hash_algo: PrefixCachingHashAlgo = "sha256"
    """Set the hash algorithm for prefix caching:

    - "sha256" uses Pickle for object serialization before hashing. This is the current
      default, as SHA256 is the most secure choice to avoid potential hash collisions.
    - "sha256_cbor" provides a reproducible, cross-language compatible hash. It
      serializes objects using canonical CBOR and hashes them with SHA-256.
    - "xxhash" uses Pickle serialization with xxHash (128-bit) for faster,
      non-cryptographic hashing. Requires the optional `xxhash` package.
      IMPORTANT: Use of a hashing algorithm that is not considered  cryptographically
      secure theoretically increases the risk of hash collisions, which can cause
      undefined behavior or even leak private information in multi-tenant environments.
      Even if collisions are still very unlikely, it is important to consider your
      security risk tolerance against the performance benefits before turning this on.
    - "xxhash_cbor" combines canonical CBOR serialization with xxHash for
      reproducible hashing. Requires the optional `xxhash` package."""
    prefix_cache_retention_interval: int | None = Field(default=0, ge=0)
    """Token interval between retained sliding-window and Mamba prefix-cache
    checkpoints. `0` retains only semantic checkpoints, including the latest
    replay boundary and shared-prefix junctions. `None` retains checkpoints
    densely. Positive values additionally retain periodic checkpoints at the
    specified interval, which must be a multiple of the scheduler block size;
    positive values apply only to sliding-window cache groups (Mamba and hybrid
    Mamba models only allow `0` or `None`)."""
    kv_cache_dtype_skip_layers: list[str] = field(default_factory=list)
    """Layer patterns to skip KV cache quantization. Accepts layer indices
    (e.g., '0', '2', '4') or attention type names (e.g., 'sliding_window')."""
    kv_cache_preset: str | None = None
    """Keep layer 0 at model precision with `layer0_bf16`. The
    `layer0_bf16_key_centered` and `layer0_bf16_sink_protected` presets also
    center keys in full decoder layers and select `int4_per_token_head` for
    `auto`. The latter preserves the first `num_sink_tokens` K/V pairs."""
    num_sink_tokens: int = Field(default=4, ge=0)
    """Number of initial full-precision K/V tokens for the sink preset."""
    sliding_window_cache_dtype: CacheDType | None = field(default=None, init=False)
    """KV cache dtype of sliding-window layers; `None` follows `cache_dtype`.
    Set only by the `KV_CACHE_DTYPE_RECIPES` recipes. Layers in
    `kv_cache_dtype_skip_layers` keep the model dtype regardless."""
    kv_cache_dtype_per_layer: dict[CacheDType, str] = field(default_factory=dict)
    """Per-layer KV cache dtype overrides for MLA models, mapping a dtype to the
    layer indices or ranges that use it (e.g., '{"fp8_ds_mla": "0-2,59"}'). Only
    packed DS-MLA formats are supported; layers not listed use `cache_dtype`."""
    resolved_kv_cache_dtype_per_layer: dict[int, CacheDType] = field(
        default_factory=dict, init=False
    )
    """Expanded KV cache dtype overrides keyed by layer index."""
    mamba_page_size_padded: int | None = None
    """ Optional override for mamba page size; used by hybrid mamba/attention
    models to ensure exact alignment with attention page size."""
    skip_page_size_padded: int | None = None
    """Optional override for the page size of layers skipped from KV cache
    quantization (`--kv-cache-dtype-skip-layers`) and of sliding-window layers
    under a `KV_CACHE_DTYPE_RECIPES` recipe; set during block-size alignment so
    these higher-precision layers pad up to the quantized primary's page."""
    mamba_block_size: int | None = Field(default=None, gt=0)
    """Size of a contiguous cache block in number of tokens for mamba cache.
    Can be set only when prefix caching is enabled."""
    mamba_cache_dtype: MambaDType = "auto"
    """The data type to use for the Mamba cache (both the conv as well as the
    ssm state). If set to 'auto', the data type will be inferred from the model
    config."""
    mamba_ssm_cache_dtype: MambaSSMDType = "auto"
    """The data type to use for the Mamba cache (ssm state only, conv state will
    still be controlled by mamba_cache_dtype). If set to 'auto', the data type
    for the ssm state will be determined by mamba_cache_dtype. 'int8' and 'fp8'
    (E4M3FN) store one FP32 scale per state row; only Mamba2 decode and prefill
    backends that declare these dtypes accept them (currently FlashInfer
    ReplaySSM with Triton prefill). Decode writes honor the Mamba
    stochastic-rounding settings; prefill uses nearest rounding."""
    enable_mamba_shared_prefix_checkpoint: bool = False
    """Also register a Mamba checkpoint at the shared-prefix junction --
    where a sibling request was observed to resume -- instead of only at the
    prompt tail. Off by default; only takes effect with prefix caching enabled
    and a prefix match unit smaller than the Mamba block size."""
    replayssm_buffer_len: int = Field(default=16, gt=0)
    """ReplaySSM logical history length B. Mamba2 Triton standard decode and
    Gated DeltaNet (Qwen3.5, Qwen4Exp) use B physical rows, at most 32 for Gated
    DeltaNet; FlashInfer and Triton speculative decoding use B+T, where T is
    the target verification length. Kimi-K3 speculative decode does not use B.
    Default 16."""
    use_replayssm: bool = False
    """Use the ReplaySSM decode kernels for Mamba2 and Gated DeltaNet (Qwen3.5,
    Qwen4Exp): cache recent SSM inputs and skip the per-step full-state store,
    writing the checkpoint back only on flush. Triton and FlashInfer support
    Mamba prefix caching on and off. Mamba2 speculative decoding supports both
    backends; Gated DeltaNet supports Triton standard and speculative decode.
    Pipeline parallelism is not supported, and `SimpleCPUOffloadConnector` is
    the only supported KV connector. Flushes are most efficient when
    mamba_block_size is a multiple of replayssm_buffer_len, but this is not
    required."""
    use_kda_recoverssm: bool = field(default=False, init=False)
    """Whether Kimi-K3 KDA uses RecoverSSM speculative decode."""

    # Will be set after profiling.
    num_gpu_blocks: int | None = field(default=None, init=False)
    """The number of blocks to allocate for GPU memory."""
    num_cpu_blocks: int | None = field(default=None, init=False)
    """The number of blocks to allocate for CPU memory."""

    # Set after KV cache initialization.
    effective_attention_block_size: int | None = field(default=None, init=False)
    """Full-attention block size in tokens, including DCP, or None if unavailable."""
    kv_cache_size_tokens: int | None = field(default=None, init=False)
    """Per-DP-engine KV cache capacity in tokens (group-aware). Uses
    group-aware capacity since num_gpu_blocks * block_size can be wrong
    for hybrid models where requests occupy multiple KV cache groups."""
    kv_cache_max_concurrency: float | None = field(default=None, init=False)
    """Per-DP-engine maximum concurrency at max_model_len tokens."""
    # The two differ when hashes are finer than the scheduler block but partial
    # hash hits are off (e.g. a sliding-window group cannot look up sub-block
    # hits), so hits only land on the scheduler block.
    # TODO(zjy0516): Merge into one value
    hash_block_size: int | None = field(default=None, init=False)
    """Tokens per prefix-cache block hash."""
    cache_hit_alignment_tokens: int | None = field(default=None, init=False)
    """Token granularity at which prefix-cache hits land: `hash_block_size`
    with partial hash hits, otherwise the scheduler block size."""

    kv_sharing_fast_prefill: bool = False
    """In some KV sharing setups, e.g. YOCO (https://arxiv.org/abs/2405.05254),
    some layers can skip tokens corresponding to prefill. This flag enables
    attention metadata for eligible layers to be overridden with metadata
    necessary for implementing this optimization in some models (e.g. Gemma3n).
    In Model Runner V2, batches containing LoRA requests use regular prefill;
    batches without LoRA requests can still use fast prefill.
    """

    swa_bounded_replay: bool = True
    """Keep the sliding-window KV of models that support it (DeepSeek-V4.1)
    out of prefix caching and rebuild it after a prefix hit by recomputing the
    hit's last window. The layers past the last KV-source layer then also run
    eager prefill steps on each request's trailing window only. Requires model
    runner V2."""

    kv_cache_memory_bytes: int | None = None
    """Size of KV Cache per GPU in bytes. By default, this is set to None
    and vllm can automatically infer the kv cache size based on
    gpu_memory_utilization. However, users may want to manually specify
    the kv cache memory size. kv_cache_memory_bytes allows more fine-grain
    control of how much memory gets used when compared with using
    gpu_memory_utilization. Note that kv_cache_memory_bytes
    (when not-None) ignores gpu_memory_utilization"""

    enable_extensible_kv_cache: bool = Field(default=None)  # type: ignore[assignment]
    """Reserve the KV cache address range with device virtual memory and commit
    physical pages after warmup, so the cache is sized from the memory actually
    free after CUDA graph capture rather than from a profiling estimate. If
    unspecified, enabled on CUDA and ROCm (off on XPU) unless kv_cache_memory_bytes is
    set, or NIXL on device memory has no IMEX channel; falls back to
    estimate-based sizing where the driver lacks VMM support. Explicitly
    requesting it where unsupported is an error. On unpartitioned discrete ROCm
    GPUs, the sizing adds back free memory that HIP hides by counting each
    allocation as at least 2 MiB, so gpu_memory_utilization bounds exact device
    memory use there. When a KV connector registers the KV cache for RDMA or
    exports it to another process, each segment is backed by a single physical
    allocation; connectors declare this by overriding
    `KVConnectorBase_V1.kv_cache_access`."""

    kv_cache_host_pinned: bool = False
    """Back the KV cache with host-pinned memory instead of device memory.
    Integrated (unified-memory) GPUs only, such as GB10 / DGX Spark or Thor, and
    refused elsewhere: on those parts device allocations cannot be registered
    for RDMA (no GPUDirect RDMA, no dma-buf) while host-pinned memory can. With
    the NIXL connector the KV cache is then registered as DRAM and transferred
    zero-copy, without the staging copy through a host bounce buffer.
    The memory is THP-backed and registered with cudaHostRegister, which the
    GPU caches in L2 on parts with sysmem full coherency, so prefill attention
    and decode over shared prefixes run at device speed. Not supported with
    sleep mode."""

    kv_offloading_size: float | None = None
    """Size of the KV cache offloading buffer in GiB. When TP > 1, this is
    the total buffer size summed across all TP ranks. By default, this is set
    to None, which means no KV offloading is enabled. When set, vLLM will
    enable KV cache offloading to CPU using the kv_offloading_backend."""

    kv_offloading_backend: KVOffloadingBackend = "native"
    """The backend to use for KV cache offloading. Supported backends include
    'native' (vLLM native CPU offloading), 'lmcache'.
    KV offloading is only activated when kv_offloading_size is set."""

    def compile_factors(self) -> CompileFactors:
        """WARNING: Whenever a new field is added to this config, add it to
        `ignored_factors` if it does not affect the computation graph.

        Provide a hash that uniquely identifies all the configs
        that affect the structure of the computation
        graph from input ids/embeddings to the final hidden states,
        excluding anything before input ids/embeddings and after
        the final hidden states.
        """
        ignored_factors = {
            # Runtime/derived knobs that don't affect compiled graph shape
            "gpu_memory_utilization",
            "kv_cache_memory_bytes",
            "is_attention_free",
            "num_gpu_blocks_override",
            "enable_prefix_caching",
            "prefix_caching_hash_algo",
            "prefix_cache_retention_interval",
            # Prefix-caching implementation detail (doesn't affect compiled graph).
            "prefix_match_unit",
            "enable_mamba_shared_prefix_checkpoint",
            "mamba_page_size_padded",
            "skip_page_size_padded",
            "user_specified_block_size",
            "resolved_kv_cache_dtype_per_layer",
            "_block_size_resolved",
            "_extensible_kv_cache_resolved",
            # Post-init/derived counters
            "num_gpu_blocks",
            "num_cpu_blocks",
            "effective_attention_block_size",
            "kv_cache_size_tokens",
            "kv_cache_max_concurrency",
            "hash_block_size",
            "cache_hit_alignment_tokens",
            # Feature toggles not impacting compiled graph shape
            "kv_sharing_fast_prefill",
            "swa_bounded_replay",
            # Runtime memory allocation strategy, not graph structure.
            "enable_extensible_kv_cache",
        }

        if self.kv_cache_preset is None:
            ignored_factors.update(("kv_cache_preset", "num_sink_tokens"))
        return get_compile_factors(self, ignored_factors)

    def metrics_info(self):
        # convert cache_config to dict(key: str, value: str) for prometheus
        # metrics info
        info = {key: str(value) for key, value in self.__dict__.items()}
        if self.kv_cache_preset is None:
            info.pop("kv_cache_preset", None)
            info.pop("num_sink_tokens", None)
        return info

    _block_size_resolved: bool = field(default=False, init=False)
    """Guard against pydantic re-running _apply_block_size_default."""

    _extensible_kv_cache_resolved: bool = field(default=False, init=False)
    """Set once `enable_extensible_kv_cache` has been settled for the model."""

    @field_validator("block_size", "enable_extensible_kv_cache", mode="wrap")
    @classmethod
    def _skip_none_validation(cls, value: Any, handler: Callable) -> Any:
        if value is None:
            return value
        return handler(value)

    @model_validator(mode="after")
    def _apply_block_size_default(self) -> "CacheConfig":
        # Pydantic re-runs validators when CacheConfig is nested inside
        # another pydantic model (e.g. VllmConfig). Guard against that.
        if self._block_size_resolved:
            return self
        self._block_size_resolved = True
        if self.block_size is None:
            self.block_size = self.DEFAULT_BLOCK_SIZE
        else:
            self.user_specified_block_size = True
        return self

    @model_validator(mode="after")
    def _expand_kv_cache_dtype_recipe(self) -> "CacheConfig":
        recipe = KV_CACHE_DTYPE_RECIPES.get(self.cache_dtype)
        if recipe is None:
            return self
        if "sliding_window" in self.kv_cache_dtype_skip_layers:
            raise ValueError(
                f"--kv-cache-dtype {self.cache_dtype} sets the sliding-window "
                "KV cache dtype; it cannot be combined with "
                "--kv-cache-dtype-skip-layers sliding_window."
            )
        full_attention_dtype, sliding_window_dtype = recipe
        self.cache_dtype = full_attention_dtype
        self.sliding_window_cache_dtype = sliding_window_dtype
        logger.info(
            "Expanded kv-cache recipe to cache_dtype=%s, sliding_window_cache_dtype=%s",
            self.cache_dtype,
            self.sliding_window_cache_dtype,
        )
        return self

    @property
    def resolved_gpu_memory_utilization(self) -> float:
        """`gpu_memory_utilization`, or its default given the sizing mode."""
        if self.gpu_memory_utilization is not None:
            return self.gpu_memory_utilization
        if self.enable_extensible_kv_cache:
            return 1.0
        return self.DEFAULT_GPU_MEMORY_UTILIZATION

    @field_validator("cache_dtype", mode="after")
    @classmethod
    def _validate_cache_dtype(cls, cache_dtype: CacheDType | str) -> CacheDType | str:
        if not is_known_kv_cache_dtype(cache_dtype):
            raise ValueError(
                f"Invalid kv_cache_dtype: {cache_dtype!r}. "
                f"Valid values are: {KV_CACHE_DTYPES}"
            )
        if kv_cache_uses_per_token_head_scales(cache_dtype):
            logger.info(
                "Using %s data type to store kv cache. It reduces the GPU "
                "memory footprint and boosts the performance. "
                "Dynamic per-token-head scales will be computed at runtime.",
                str(cache_dtype),
            )
        elif is_quantized_kv_cache(cache_dtype):
            logger.info(
                "Using %s data type to store kv cache. It reduces the GPU "
                "memory footprint and boosts the performance. "
                "Meanwhile, it may cause accuracy drop without a proper "
                "scaling factor",
                str(cache_dtype),
            )
        return cache_dtype

    def __post_init__(self) -> None:
        if self.kv_cache_preset is not None:
            from vllm.model_executor.layers.quantization.kv_cache_presets import (
                resolve_kv_cache_preset,
            )

            preset = resolve_kv_cache_preset(self.kv_cache_preset)
            if preset.center_keys:
                if self.cache_dtype not in ("auto", "int4_per_token_head"):
                    raise ValueError(
                        f"{self.kv_cache_preset} requires int4_per_token_head"
                    )
                self.cache_dtype = "int4_per_token_head"
            if "0" not in self.kv_cache_dtype_skip_layers:
                self.kv_cache_dtype_skip_layers = [
                    *self.kv_cache_dtype_skip_layers,
                    "0",
                ]
        for dtype, indices in self.kv_cache_dtype_per_layer.items():
            if dtype not in DS_MLA_STATE_CONTENT_BYTES:
                raise ValueError(
                    "kv_cache_dtype_per_layer only supports "
                    f"{sorted(DS_MLA_STATE_CONTENT_BYTES)}, got {dtype!r}."
                )
            for layer in parse_id_list(indices):
                if layer in self.resolved_kv_cache_dtype_per_layer:
                    raise ValueError(
                        f"kv_cache_dtype_per_layer assigns layer {layer} "
                        "to more than one dtype."
                    )
                if str(layer) in self.kv_cache_dtype_skip_layers:
                    raise ValueError(
                        f"Layer {layer} is in both kv_cache_dtype_per_layer and "
                        "kv_cache_dtype_skip_layers."
                    )
                self.resolved_kv_cache_dtype_per_layer[layer] = dtype

    def get_resolved_kv_cache_layout(self) -> KVCacheLayout:
        if self.kv_cache_layout is None:
            raise ValueError(
                "KV cache layout has not been resolved yet; it is resolved once "
                "by the engine core (resolve_kv_cache_layout) unless explicitly "
                "set by the user."
            )
        return _layout_from_name(self.kv_cache_layout)
