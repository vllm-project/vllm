# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import field
from typing import Any, Literal

from pydantic import Field, field_validator

from vllm.config.utils import CompileFactors, config, get_compile_factors
from vllm.v1.attention.backends.mla.prefill.registry import MLAPrefillBackendEnum
from vllm.v1.attention.backends.registry import AttentionBackendEnum

IndexerKVDType = Literal["auto", "bf16", "fp8", "mxfp4", "nvfp4"]
MiniMaxM3MSADecodeBackend = Literal["triton", "cutlass"]


@config
class HiSparseConfig:
    """Configuration for HiSparse DSA and QSA KV offloading."""

    device_buffer_size: int | None = Field(default=None, gt=0)
    """Total per-request GPU hot-buffer rows, including the newest-token slot.

    Defaults to one top-k per decode query plus one top-k of LRU slack. The
    physical allocation is rounded up to the GPU cache block size selected
    from the active backends.
    """

    eager_host_mirror: bool = True
    """Mirror decode-written KV rows to the host pool during the forward so
    page write-backs complete without moving data. When disabled, decode rows
    stay on the GPU until their page is written back. Prefill rows are always
    mirrored during the forward."""


@config
class AttentionConfig:
    """Configuration for attention mechanisms in vLLM."""

    backend: AttentionBackendEnum | None = None
    """Attention backend to use. Use "auto" or None for automatic
    selection. TORCH_SDPA is reserved for multi-modal encoder attention."""

    minimax_m3_msa_decode_backend: MiniMaxM3MSADecodeBackend = "cutlass"
    """Sparse decode kernel used by the MiniMax M3 MSA backend. "cutlass" falls
    back to Triton where the CUTLASS kernel does not support the platform, KV
    cache dtype, or head layout."""

    backend_per_kind: dict[str, AttentionBackendEnum] = field(default_factory=dict)
    """Per-KV-cache-group attention backend overrides, keyed by
    `KVCacheSpecKind` (e.g. `{"mla_attention": "FLASHINFER_MLA",
    "sliding_window_mla": "TRITON_MLA"}`). This lets a model that splits its
    layers across multiple KV-cache groups (e.g. interleaved full and
    sliding-window attention) use a different backend per group.

    An entry overrides `backend` for layers of the matching kind; kinds not
    listed fall back to `backend` (or automatic selection). A selected backend
    that is invalid for that kind raises at startup."""

    flash_attn_version: Literal[2, 3, 4] | None = None
    """Force vllm to use a specific flash-attention version (2, 3, or 4).
    Only valid when using the flash-attention backend."""

    flash_attn_max_num_splits_for_cuda_graph: int = 32
    """Flash Attention max number splits for cuda graph decode."""

    tokenspeed_mla_min_split_kv: int = Field(default=1, ge=1, le=256)
    """Minimum KV splits for TokenSpeed MLA decode. The default of 1 preserves
    automatic scheduling. Larger values request a split floor and may increase
    workspace memory. Only applies to the TokenSpeed MLA backend."""

    tq_max_kv_splits_for_cuda_graph: int = 32
    """TurboQuant max NUM_KV_SPLITS for cuda graph decode.
    Fixes the split count so grid dimensions are constant across captures,
    and buffers can be pre-allocated to avoid inflating the memory estimate."""

    use_trtllm_attention: bool | None = None
    """If set to True/False, use or don't use the TRTLLM attention backend
    in flashinfer. If None, auto-detect the attention backend in flashinfer."""

    disable_flashinfer_q_quantization: bool = False
    """If set, when using fp8 kv, do not quantize Q to fp8."""

    mla_prefill_backend: MLAPrefillBackendEnum | None = None
    """MLA prefill backend to use. If None, will be selected automatically.
    Valid options: FLASH_ATTN (FA3/FA4), FLASHINFER, TRTLLM_RAGGED; on ROCm,
    ROCM_AITER_FA and ROCM_AITER_FLYDSL_FP8. ROCM_AITER_FLYDSL_FP8 is opt-in
    (gfx950, bf16 models): it quantizes Q/K/V to FP8 per tensor at runtime and
    falls back to ROCM_AITER_FA for inputs the FlyDSL kernel cannot take."""

    use_prefill_query_quantization: bool = False
    """If set, quantize query for attention in prefill. On ROCM_AITER_FA
    (gfx942 and gfx950, FP8 KV cache) this applies to the full-attention
    layers. As in the attention backends that quantize the query with an FP8
    KV cache, the query uses the layer's static q scale, 1.0 unless the
    checkpoint provides one, so values whose magnitude exceeds the FP8 maximum
    are clipped."""

    flashinfer_paged_backend: Literal["trtllm-gen", "cake"] = "trtllm-gen"
    """FlashInfer backend of the FLASHINFER backend's paged TRTLLM decode and
    prefill calls. Set to "cake" by `--attention-backend CAKE`."""

    trtllm_ragged_backend: Literal["trtllm-gen", "cute-dsl"] = "trtllm-gen"
    """Kernel backend for cached-context TRTLLM_RAGGED MLA prefill.
    CuTe DSL requires FP8 queries for head dimension 192 and does not support
    head dimension 256. New-token prefill always uses TRTLLM."""

    indexer_kv_dtype: IndexerKVDType | str = "auto"
    """Data type for the sparse-attention indexer K cache. "auto" picks the
    model's default (bf16 for MiniMax M3, fp8 for the DeepSeek sparse
    indexer, mxfp4 for DeepSeek-V4 on ROCm CDNA4 with aiter). Quantized
    formats (fp8, mxfp4, nvfp4) require indexer kernel support in the
    backend; MiniMax M3 supports nvfp4 on SM100/SM103/SM107 with at most 8
    decode queries per request."""

    indexer_decode_cp: bool = False
    """Split the sparse-attention indexer's decode scoring across the
    tensor-parallel ranks by context instead of by index head: each rank scores
    a 1/TP slice of the index-K pages for every head and the ranks exchange
    their local top-k, so each reads 1/TP of the index-K cache per sparse
    layer. The index-K cache stays replicated, so this is unrelated to
    `--decode-context-parallel-size`, which shards the KV cache itself; the two
    cannot be combined. Implemented for the MiniMax M3 NVFP4 indexer, which
    needs `indexer_kv_dtype="nvfp4"` and TP 4 (one index head per rank); it is
    ignored with a warning where it does not apply. It pays off from about 4
    concurrent decodes at 128K context and grows with batch and context."""

    indexer_sparse_logits: bool | None = None
    """Score only candidate blocks in the DeepSeek V4.1 two-level indexer.
    None (default) enables it on SM90 and supported SM100 configurations;
    True forces it; False uses dense scoring. Requires no context parallelism.
    SM90 uses CuTe DSL with FP8 cache and dense fallback for short prefills.
    Unsupported cache, model geometry or microbatching raises at initialization,
    including with the default None.
    SM100 requires DeepGEMM >= 2.8 and DeepSelect (FP8/MXFP4 cache).
    ROCm gfx950 uses aiter with MXFP4 cache and remains opt-in."""

    indexer_logits_dtype: Literal["auto", "float32", "bfloat16"] = "auto"
    """Output dtype of DeepGEMM's dense MQA-logits kernels in the DeepSeek
    sparse-attention indexer, also used by Kimi K3. "auto" (default) picks the
    model's default: "bfloat16" for DeepSeek-V3.2 and DeepSeek-V4 on SM100,
    "float32" otherwise (Kimi K3 included; with the Kimi K3 "sm107_specialized"
    backend selected, "bfloat16" on SM10x, as that backend is served).
    "float32" reduces the head-weighted scores in FP32 and feeds them to the
    top-k as is. "bfloat16" halves the logits memory; on SM100 it also reduces
    in BF16 with BF16 head weights and lets the top-k kernels that take BF16
    rank the logits directly (DeepSelect; in decode also the cooperative and
    persistent kernels), while the others read an FP32 copy. The sparse
    MQA-logits path (`indexer_sparse_logits`) emits BF16 on SM100 and FP32
    on SM90 and ROCm, independently of this setting."""

    sparse_mla_shard_q: bool = True
    """Under tensor parallelism, shard sparse-MLA (DSA) prefill by token
    instead of by head: each TP rank runs the indexer and the sparse attention
    for its slice of the tokens with all heads, and all-to-all exchanges move
    the query and the attention output between the layouts. Applies to steps
    with at least `sparse_mla_shard_q_min_tokens` prefill tokens on the
    FlashInfer sparse MLA or FlashAttention sparse MLA backend, or on FlashMLA
    sparse with an FP8 DeepSeek KV cache, without PCP.
    Under DCP (on FlashInfer and SM100, with
    the DCP group equal to the TP group), each rank attends a gathered copy of
    its tokens' context instead of the DCP-local cache. A mixed step's decode
    tokens stay sharded by head in the default mode (on the DCP path under
    DCP). On ROCm, models that opt in (currently HY4) shard on
    `ROCM_AITER_MLA_SPARSE` with an `fp8_ds_mla` KV cache or
    `VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=1`, and only with fewer than 16
    local heads (e.g. HY4 at TP8). DeepSeek-V4.1 on ROCm shards only its
    indexer prefill this way and all-gathers the top-k back, with its
    attention sharded by head."""

    sparse_mla_shard_q_mode: Literal["default", "fuse_sp"] = "default"
    """ShardQ projection and communication mode. "default" uses head-sharded
    projections followed by query and output all-to-all exchanges. "fuse_sp"
    keeps contiguous SP input shards through the projections on the NVIDIA
    DeepSeek-V3.2 / GLM DSA path with `use_sequence_parallel_moe`, PP=1, and
    DCP=1: Q weights are replicated, compact KV and indexer K inputs are
    gathered for complete caches, and only the attention output is exchanged.
    Mixed steps then shard decode rows by token too. This trades additional
    Q/UK weight memory and less balanced causal indexer work for eliminating
    the hidden-state all-gather and query all-to-all. Requires
    `sparse_mla_shard_q=True`; unsupported configurations and ineligible
    steps retain the default path. `fuse_sp` is disabled when HiSparse is
    active."""

    sparse_mla_shard_q_min_tokens: int = Field(default=1024, ge=1)
    """Minimum number of tokens after a step's decodes (requests of at most
    `max_decode_query_len` tokens) for `sparse_mla_shard_q` to apply. Below
    it the all-to-all exchanges can cost more than they save."""

    dcp_prefill_layout: Literal["stock", "shardq_v2"] = "stock"
    """How DCP ShardQ prefill steps (`sparse_mla_shard_q` under DCP) lay out
    and move their gathered context. "stock" keeps the upstream layout: one
    token-ordered gather per layer, and a step whose prefill context does not
    fit the workspace takes the DCP path whole. "shardq_v2"
    (vllm.v1.attention.ops.dcp_shardq.context) holds 2M context tokens, runs
    larger steps in request groups that each fit, plans the indexer chunks so
    every rank scores equal row counts in the same number of calls (ranks
    without rows of a chunk skip it), moves a single group's context MLA rows
    rank-major on the copy engine while the indexer runs, writes the new
    tokens' MLA rows into the local cache and the workspace with one kernel,
    and, on a per-tensor FP8 cache, exchanges the 16-bit query before W_UK and
    the value output after W_UV (all TP heads of W_UK / W_UV are kept on each
    rank: about 0.5 GB per GPU for Kimi K3.1). It also bounds the DCP path's
    MQA rows like `dcp_path_row_bound`. Requires the FlashInfer sparse MLA
    trtllm-gen backend; elsewhere the stock layout runs."""

    shard_q_own_stream: bool = False
    """"shardq_v2" only: run the rank-major context copies on a CUDA stream of
    their own (created with the driver API). The default side stream comes
    from torch's stream pool, which can hand out the forward's own stream, in
    which case the copies run in line with the forward."""

    shard_q_split: Literal["fold", "request_local"] = "fold"
    """"shardq_v2" only: how a DCP ShardQ step of several requests splits its
    prefill tokens across ranks. "fold" is the per-request two-piece fold.
    "request_local" gives each rank about n / world tokens of even attention
    work in few runs of few requests (requests laid out by context length),
    and the rank-major copies skip the ranks without rows of a request."""

    shard_q_prefetch: bool = False
    """"shardq_v2" only: a rank-major step whose rows fit half of the
    workspace's MLA pages alternates the halves by DSA layer and copies the next
    layer's context MLA rows into the other half while the layers in between
    run."""

    dcp_path_row_bound: bool = False
    """Bound the rows of one DCP-path MQA pass (query gather, DCP-local sparse
    attention with LSE, LSE combine, W_UV) and run steps with more MQA rows in
    row chunks of that bound, end to end; rows are independent, so the output
    is the whole step's. The memory profile then claims one chunk's working
    set, and FlashInfer's trtllm-gen softmax-stats slab holds that many rows.
    On a decode-only instance (P/D kv_consumer, not kv_both) the bound is the
    DCP workspace's tokens (its rare larger steps stay on the direct
    symmetric-memory collectives instead of their NCCL fallback, whose
    communicator buffers stay allocated), and the slab holds the decode rows.
    "shardq_v2" implies it (bound: the steps its planner leaves on the DCP
    path). Off: the DCP path takes a step's rows in one pass."""

    dcp_startup_guard: bool = False
    """Start-up robustness of the direct (symmetric-memory) DCP collectives,
    which wait for their peers on the device. While the worker starts (compile,
    warmup, CUDA-graph capture), every eager direct collective first waits for
    its group on a host barrier, so a rank stalled by a JIT build or a cubin
    load cannot exhaust its peers' device wait; afterwards only the first
    collective after an explicit arrival request does. A watcher thread per
    device aborts the worker when its CUDA context faults (e.g. a collective's
    timeout trap), so the engine fails instead of hanging."""

    minimax_m3_indexer_cp: bool = False
    """MiniMax M3 on ROCm with tensor_parallel_size > 1: score the sparse
    indexer context-parallel at decode. Each rank reads 1/TP of the index
    cache, scores every index head on it, and per-head top-k candidates are
    exchanged and merged, so the selected blocks match the default path.
    `indexer_kv_dtype` picks the kernels that do it: a bf16 index cache ("auto"
    or "bf16") runs the Triton CP indexer, an fp8 e4m3 one the AITER MSA CP
    indexer on gfx950. This shards indexer *work* and not the KV cache, so it
    is not `decode_context_parallel_size` and requires that to be 1."""

    hisparse_config: HiSparseConfig | None = None
    """HiSparse host-resident KV configuration. Setting this enables experimental
    Model Runner V2-only HiSparse DSA and QSA decode hot-buffering. It is inferred
    with defaults when HiSparseConnector is configured (directly or via
    MultiConnector); set it explicitly only to tune its fields."""

    use_non_causal: bool = False
    """Whether to use non-causal (bidirectional) attention."""

    sparse_mla_force_mqa: bool = False
    """Force sparse MLA to use forward_mqa for all requests, including prefill.
    When False (default), pure prefill batches use forward_mha when implemented.
    Set to True to always use the MQA path."""

    sparse_mla_prefill_workspace_factor: int | None = Field(default=None, ge=2)
    """Sparse MLA prefill workspace size, in multiples of `max_model_len`.
    FlashMLA sparse gathers a prefill step's context KV into this workspace and
    runs attention in more chunks when the step holds more. The sparse indexer's
    prefill K buffer is sized to fit in the same memory. Lower values return
    memory to the KV cache at long `max_model_len`; the minimum of 2 leaves room
    for a full-length request's context-parallel shard. If None, 5 when
    `max_model_len` is at most 256K tokens, else 2."""

    flex_attn_block_m: int | None = None
    """Triton kernel BLOCK_M tile size for flex attention.
    Must be a power of 2 >= 16. If None and VLLM_BATCH_INVARIANT=1,
    defaults to 16."""

    flex_attn_block_n: int | None = None
    """Triton kernel BLOCK_N tile size for flex attention.
    Must be a power of 2 >= 16. If None and VLLM_BATCH_INVARIANT=1,
    defaults to 16."""

    flex_attn_q_block_size: int | None = None
    """Logical Q block size for the flex attention block mask.
    Must be a power of 2 and divisible by flex_attn_block_m.
    If None, uses 16 for paged KV attention and 128 for encoder-only
    attention."""

    flex_attn_kv_block_size: int | None = None
    """Logical KV block size for the flex attention block mask.
    Must be a multiple of 16 and divisible by flex_attn_block_n.
    If None, uses the KV cache block size for paged KV attention and 128
    for encoder-only attention."""

    def __post_init__(self) -> None:
        msa_aliases: dict[AttentionBackendEnum, MiniMaxM3MSADecodeBackend] = {
            AttentionBackendEnum.CUTLASS_MSA: "cutlass",
            AttentionBackendEnum.TRITON_MSA: "triton",
        }
        if self.backend in msa_aliases:
            self.minimax_m3_msa_decode_backend = msa_aliases[self.backend]
            # The alias selects only MiniMax's sparse decode kernel. Dense
            # layers still use the platform's normal automatic backend.
            self.backend = None
        if self.backend == AttentionBackendEnum.CAKE:
            self.flashinfer_paged_backend = "cake"
            self.backend = AttentionBackendEnum.FLASHINFER
        if AttentionBackendEnum.TORCH_SDPA in (
            self.backend,
            *self.backend_per_kind.values(),
        ):
            raise ValueError(
                "TORCH_SDPA is only supported for multi-modal encoder attention "
                "and cannot be used as a decoder attention backend."
            )
        if self.dcp_prefill_layout != "shardq_v2":
            v2_only = {
                "shard_q_own_stream": self.shard_q_own_stream,
                "shard_q_split": self.shard_q_split != "fold",
                "shard_q_prefetch": self.shard_q_prefetch,
            }
            set_fields = [name for name, on in v2_only.items() if on]
            if set_fields:
                raise ValueError(
                    f"{', '.join(set_fields)} require(s) "
                    "dcp_prefill_layout='shardq_v2'."
                )
        # Checked here rather than at indexer selection, which the two CP
        # backends reach separately: bf16 goes to the Triton indexer and fp8
        # to the AITER MSA one, so neither ever sees the other's dtype and
        # neither can speak for the dtypes that have no CP indexer at all.
        if self.minimax_m3_indexer_cp and self.indexer_kv_dtype not in (
            "auto",
            "bf16",
            "fp8",
            "fp8_e4m3",
        ):
            raise ValueError(
                "minimax_m3_indexer_cp requires a bf16 or fp8 e4m3 index cache "
                "(indexer_kv_dtype 'auto', 'bf16', 'fp8' or 'fp8_e4m3'), got "
                f"{self.indexer_kv_dtype!r}"
            )

    def resolve_indexer_kv_dtype(
        self, default: IndexerKVDType | str
    ) -> IndexerKVDType | str:
        """Resolve `indexer_kv_dtype`, substituting `default` for "auto"."""
        if self.indexer_kv_dtype == "auto":
            return default
        return self.indexer_kv_dtype

    def resolve_indexer_logits_dtype(
        self, default: Literal["float32", "bfloat16"]
    ) -> Literal["float32", "bfloat16"]:
        """Resolve `indexer_logits_dtype`, substituting `default` for "auto"."""
        if self.indexer_logits_dtype == "auto":
            return default
        return self.indexer_logits_dtype

    def compile_factors(self) -> CompileFactors:
        """Provide a hash that uniquely identifies all the configs
        that affect the structure of the computation
        graph from input ids/embeddings to the final hidden states,
        excluding anything before input ids/embeddings and after
        the final hidden states.
        """
        return get_compile_factors(self, set())

    @field_validator("backend", mode="before")
    @classmethod
    def validate_backend_before(cls, value: Any) -> Any:
        """Enable parsing of the `backend` enum type from string.

        The special value "auto" is treated as None, which triggers
        automatic backend selection.
        """
        if isinstance(value, str):
            if value.lower() == "auto":
                return None
            return AttentionBackendEnum[value.upper()]
        return value

    @field_validator("mla_prefill_backend", mode="before")
    @classmethod
    def validate_mla_prefill_backend_before(cls, value: Any) -> Any:
        """Enable parsing of the `mla_prefill_backend` enum type from string."""
        if isinstance(value, str):
            return MLAPrefillBackendEnum[value.upper()]
        return value

    @field_validator("backend_per_kind", mode="before")
    @classmethod
    def validate_backend_per_kind_before(cls, value: Any) -> Any:
        """Parse the `backend_per_kind` map from strings.

        Keys must be valid `KVCacheSpecKind` values; values are parsed like
        `backend` (enum name, case-insensitive).
        """
        from vllm.v1.kv_cache_interface import KVCacheSpecKind

        if not isinstance(value, dict):
            return value
        valid_kinds = {kind.value for kind in KVCacheSpecKind}
        parsed: dict[str, AttentionBackendEnum] = {}
        for kind, backend in value.items():
            if kind not in valid_kinds:
                raise ValueError(
                    f"Unknown KV cache group kind '{kind}' in "
                    f"backend_per_kind. Valid kinds are: "
                    f"{', '.join(sorted(valid_kinds))}."
                )
            if isinstance(backend, str):
                backend = AttentionBackendEnum[backend.upper()]
            parsed[kind] = backend
        return parsed
