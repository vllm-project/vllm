# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import functools
import json
import logging
import os
import sys
import tempfile
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    VLLM_HOST_IP: str = ""
    VLLM_PORT: int | None = None
    VLLM_RPC_BASE_PATH: str = tempfile.gettempdir()
    VLLM_USE_MODELSCOPE: bool = False
    VLLM_USE_FASTOKENS: bool = False
    VLLM_RINGBUFFER_WARNING_INTERVAL: int = 60
    VLLM_NCCL_SO_PATH: str | None = None
    LD_LIBRARY_PATH: str | None = None
    VLLM_ROCM_SLEEP_MEM_CHUNK_SIZE: int = 256
    LOCAL_RANK: int = 0
    CUDA_VISIBLE_DEVICES: str | None = None
    VLLM_ENGINE_READY_TIMEOUT_S: int = 600
    VLLM_CHAT_TEMPLATE_RENDER_TIMEOUT: float = 30.0
    VLLM_POOLING_PREPROCESSING_TIMEOUT_S: float = 0.0
    VLLM_CHAT_TEMPLATE_FUEL: int = 500000
    VLLM_API_KEY: str | None = None
    VLLM_DEBUG_LOG_API_SERVER_RESPONSE: bool = False
    S3_ACCESS_KEY_ID: str | None = None
    S3_SECRET_ACCESS_KEY: str | None = None
    S3_ENDPOINT_URL: str | None = None
    AZURE_STORAGE_CONNECTION_STRING: str | None = None
    AZURE_STORAGE_ACCOUNT_NAME: str | None = None
    AZURE_STORAGE_ENDPOINT_SUFFIX: str = "blob.core.windows.net"
    AZURE_STORAGE_SAS_TOKEN: str | None = None
    AZURE_STORAGE_ACCOUNT_KEY: str | None = None
    VLLM_MODEL_REDIRECT_PATH: str | None = None
    VLLM_CACHE_ROOT: str = os.path.expanduser("~/.cache/vllm")
    VLLM_CONFIG_ROOT: str = os.path.expanduser("~/.config/vllm")
    VLLM_USAGE_STATS_SERVER: str = "https://stats.vllm.ai"
    VLLM_NO_USAGE_STATS: bool = False
    VLLM_DO_NOT_TRACK: bool = False
    VLLM_USAGE_SOURCE: str = "production"
    VLLM_CONFIGURE_LOGGING: bool = True
    VLLM_LOGGING_LEVEL: str = "INFO"
    VLLM_LOGGING_PREFIX: str = ""
    VLLM_LOGGING_STREAM: str = "ext://sys.stdout"
    VLLM_LOGGING_CONFIG_PATH: str | None = None
    VLLM_LOGGING_COLOR: str = "auto"
    NO_COLOR: bool = False
    FORCE_COLOR: bool = False
    VLLM_LOG_STATS_INTERVAL: float = 10.0
    VLLM_TRACE_FUNCTION: int = 0
    VLLM_USE_FLASHINFER_SAMPLER: bool = True
    VLLM_PP_LAYER_PARTITION: str | None = None
    VLLM_CPU_KVCACHE_SPACE: int | None = None
    VLLM_CPU_OMP_THREADS_BIND: str = "auto"
    VLLM_CPU_NUM_OF_RESERVED_CPU: int | None = None
    VLLM_CPU_CI_ENV: bool = False
    VLLM_CPU_ATTN_SPLIT_KV: bool = True
    VLLM_ZENTORCH_WEIGHT_PREPACK: bool = True
    VLLM_CPU_INT4_W4A8: bool = True
    VLLM_XLA_CACHE_PATH: str = os.path.join(VLLM_CACHE_ROOT, "xla_cache")
    VLLM_XLA_CHECK_RECOMPILATION: bool = False
    VLLM_USE_FUSED_MQA_TOPK: bool = True
    VLLM_SPARSE_INDEXER_MAX_LOGITS_MB: int = 512
    VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB: int = 2048
    VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN: int = 8192
    VLLM_XPU_PP_MICROBATCH: bool = True
    VLLM_DISTRIBUTED_USE_SPLIT_GROUP: bool = False
    VLLM_XLA_USE_SPMD: bool = False
    VLLM_WORKER_MULTIPROC_METHOD: Literal["fork", "spawn"] = "fork"
    VLLM_ASSETS_CACHE: str = os.path.join(VLLM_CACHE_ROOT, "assets")
    VLLM_ASSETS_CACHE_MODEL_CLEAN: bool = False
    VLLM_IMAGE_FETCH_TIMEOUT: int = 5
    VLLM_VIDEO_FETCH_TIMEOUT: int = 30
    VLLM_AUDIO_FETCH_TIMEOUT: int = 10
    VLLM_MEDIA_CACHE: str = ""
    VLLM_MEDIA_CACHE_MAX_SIZE_MB: int = 5120
    VLLM_MEDIA_CACHE_TTL_HOURS: float = 24
    VLLM_MEDIA_FETCH_MAX_RETRIES: int = 3
    VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB: int = 256
    VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB: int = 256
    VLLM_MEDIA_URL_ALLOW_REDIRECTS: bool = True
    VLLM_MEDIA_LOADING_THREAD_COUNT: int = 8
    VLLM_MAX_AUDIO_CLIP_FILESIZE_MB: int = 25
    VLLM_MAX_AUDIO_DECODE_DURATION_S: int = 600
    VLLM_MAX_AUDIO_DECODE_BYTES: int = 268_435_456
    VLLM_MAX_AUDIO_PREPROCESS_WORKERS: int = max(1, min(os.cpu_count() or 1, 2))
    VLLM_MAX_EMBED_DECODE_BYTES: int = 2_147_483_648
    VLLM_MAX_IMAGE_PIXELS: int = 178_956_970
    VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES: int = 715_827_880
    VLLM_MAX_MEDIA_PREPROCESSING_BYTES: int = 715_827_880
    VLLM_VIDEO_LOADER_BACKEND: str = "opencv"
    VLLM_MEDIA_CONNECTOR: str = "http"
    VLLM_TARGET_DEVICE: str = "cuda"
    VLLM_MAIN_CUDA_VERSION: str = "13.2"
    VLLM_FLOAT32_MATMUL_PRECISION: Literal["highest", "high", "medium"] = "highest"
    VLLM_BATCH_INVARIANT: bool = False
    VLLM_TRITON_USE_TD: bool | None = None
    VLLM_GPU_SYNC_CHECK: Literal["warn", "error"] | None = None
    MAX_JOBS: str | None = None
    NVCC_THREADS: str | None = None
    VLLM_USE_PRECOMPILED: bool = False
    VLLM_USE_PRECOMPILED_RUST: bool = False
    VLLM_SKIP_PRECOMPILED_VERSION_SUFFIX: bool = False
    VLLM_DOCKER_BUILD_CONTEXT: bool = False
    VLLM_BUILD_COMMIT: str = "unknown"
    VLLM_BUILD_PIPELINE: str = "local"
    VLLM_BUILD_URL: str = ""
    VLLM_IMAGE_TAG: str = ""
    VLLM_KEEP_ALIVE_ON_ENGINE_DEATH: bool = False
    CMAKE_BUILD_TYPE: Literal["Debug", "Release", "RelWithDebInfo"] | None = None
    VERBOSE: bool = False
    VLLM_ALLOW_LONG_MAX_MODEL_LEN: bool = False
    VLLM_HTTP_TIMEOUT_KEEP_ALIVE: int = 5  # seconds
    VLLM_HTTP_MAX_REQUEST_BODY_SIZE: int = 32 * 1024 * 1024  # bytes
    VLLM_MAX_N_SEQUENCES: int = 16384
    VLLM_MAX_COMPLETION_PROMPTS: int = 1024
    VLLM_MAX_STOP_STRINGS: int = 4
    VLLM_MAX_STOP_TOKEN_IDS: int = 128
    VLLM_MAX_TOKENIZE_TOKENS: int | None = None
    VLLM_MAX_NUM_BAD_WORDS: int = 128
    VLLM_MAX_BAD_WORDS_TOTAL_TOKENS: int = 1024
    VLLM_PLUGINS: list[str] | None = None
    VLLM_LORA_RESOLVER_CACHE_DIR: str | None = None
    VLLM_LORA_RESOLVER_HF_REPO_LIST: str | None = None
    VLLM_USE_AOT_COMPILE: bool = False
    VLLM_USE_BYTECODE_HOOK: bool = True
    VLLM_FORCE_AOT_LOAD: bool = False
    VLLM_USE_MEGA_AOT_ARTIFACT: bool = False
    VLLM_COMPILE_ON_ONE_RANK: bool = False
    VLLM_USE_TRITON_AWQ: bool = False
    VLLM_FASTSAFETENSORS_QUEUE_SIZE: int = 0
    VLLM_TRITON_FORCE_FIRST_CONFIG: bool = False
    VLLM_TRITON_JIT_WARMUP_NUM_THREADS: int = 4
    VLLM_ALLOW_RUNTIME_LORA_UPDATING: bool = False
    VLLM_SKIP_P2P_CHECK: bool = True
    VLLM_PP_TRANSPORT: Literal["auto", "nccl", "copy_engine"] = "auto"
    VLLM_DISABLED_KERNELS: list[str] = []
    VLLM_USE_HW_AGNOSTIC: bool = False
    VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE: bool = True
    VLLM_GDN_DECODE_KERNEL: Literal["cuda", "triton"] = "cuda"
    VLLM_DISABLE_PYNCCL: bool = False
    VLLM_USE_OINK_OPS: bool = False
    VLLM_MXFP4_EMULATION_DEQUANT_AT_LOAD: bool = False
    VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD: bool = True
    VLLM_RESIDUAL_SP_MIN_TOKENS: int = 1024
    VLLM_ROCM_USE_AITER: bool = False
    VLLM_ROCM_USE_AITER_CUSTOM_AR: bool = True
    VLLM_ROCM_MUSE_MOE_REDUCE_DTYPE: str = "fp32"
    VLLM_ROCM_MUSE_MOE_ONLINE_QUANT: str = ""
    VLLM_ROCM_MUSE_SP_MIN_TOKENS: int = 1024
    VLLM_ROCM_USE_AITER_LINEAR: bool = True
    VLLM_ROCM_USE_AITER_LINEAR_HIPBMM: bool = False
    VLLM_ROCM_USE_AITER_MOE: bool = True
    VLLM_FP8_MOE_REQUANT: Literal["none", "mxfp4"] = "none"
    VLLM_FP8_MOE_REQUANT_ACT: Literal["a8w4", "a4w4", "a16w4"] = "a8w4"
    VLLM_ROCM_AITER_MOE_DISPATCH_POLICY: int = 0
    VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4: bool | None = None
    VLLM_ROCM_USE_AITER_MOE_SITUV2: Literal["auto", "a4w4", "a8w4", "a16w4"] = "auto"
    VLLM_ROCM_USE_AITER_RMSNORM: bool = True
    VLLM_ROCM_USE_AITER_MLA: bool = True
    VLLM_ROCM_AITER_MLA_ASM_PADDING: Literal["auto", "gluon", "asm"] = "auto"
    VLLM_ROCM_USE_AITER_MHA: bool = True
    VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA: bool = False
    VLLM_ROCM_USE_AITER_FLYDSL_SPARSE_MLA: bool = False
    VLLM_ROCM_AITER_FLYDSL_SPARSE_MLA_MIN_TOKENS: int = 160
    VLLM_ROCM_AITER_FA_CP_TOKENS_PER_ITER: int = 32 * 1024
    VLLM_ROCM_USE_AITER_TRITON_ROPE: bool = False
    VLLM_ROCM_USE_AITER_FP8BMM: bool = False
    VLLM_ROCM_USE_AITER_FP4BMM: bool = False
    VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION: bool = False
    VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS: bool = False
    VLLM_ROCM_USE_AITER_TRITON_GEMM: bool = True
    VLLM_ROCM_USE_SKINNY_GEMM: bool = True
    VLLM_ROCM_FP8_PADDING: bool = True
    VLLM_ROCM_MOE_PADDING: bool = True
    VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT: bool = False
    VLLM_ROCM_ENGRAM_HIP_VMM: bool = False
    VLLM_ROCM_PARALLEL_INDEX_TOPK: bool = False
    VLLM_ENABLE_V1_MULTIPROCESSING: bool = True
    VLLM_LOG_BATCHSIZE_INTERVAL: float = -1
    VLLM_DISABLE_COMPILE_CACHE: bool = False
    VLLM_REPLICATE_EMBED: bool = False
    VLLM_USE_LAYERNAME: bool = True
    VLLM_USE_RUST_FRONTEND: bool | None = None
    VLLM_USE_RUST_BENCH: bool = False
    VLLM_RUST_FRONTEND_PATH: str | None = "auto"
    VLLM_SERVER_DEV_MODE: bool = False
    VLLM_V1_OUTPUT_PROC_CHUNK_SIZE: int = 128
    VLLM_MLA_DISABLE: bool = False
    VLLM_RAY_PER_WORKER_GPUS: float = 1.0
    VLLM_RAY_BUNDLE_INDICES: str = ""
    VLLM_CUDART_SO_PATH: str | None = None
    VLLM_DP_RANK: int = 0
    VLLM_DP_RANK_LOCAL: int = -1
    VLLM_DP_SIZE: int = 1
    VLLM_USE_STANDALONE_COMPILE: bool = True
    VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME: bool = False
    VLLM_USE_BREAKABLE_CUDAGRAPH: bool = False
    VLLM_DP_MASTER_IP: str = "127.0.0.1"
    VLLM_DP_MASTER_PORT: int = 0
    VLLM_RANDOMIZE_DP_DUMMY_INPUTS: bool = False
    VLLM_RAY_DP_PACK_STRATEGY: Literal["strict", "fill", "span"] = "strict"
    VLLM_RAY_DP_PLACEMENT_NODE_IPS: str = ""
    VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY: str = ""
    VLLM_RAY_EXTRA_ENV_VARS_TO_COPY: str = ""
    VLLM_MARLIN_USE_ATOMIC_ADD: bool = False
    VLLM_HUMMING_ONLINE_QUANT_CONFIG: dict[str, Any] | None = None
    VLLM_HUMMING_INPUT_QUANT_CONFIG: dict[str, Any] | None = None
    VLLM_HUMMING_USE_F16_ACCUM: bool = False
    VLLM_HUMMING_MOE_GEMM_TYPE: Literal["indexed", "grouped", "auto"] | None = None
    VLLM_B12X_MOE_FP4_FORCE_A16: bool = False
    VLLM_STRICT_QUANT_SCHEME: bool = False
    VLLM_DEEPEPLL_NVFP4_DISPATCH: bool = False
    VLLM_V1_USE_OUTLINES_CACHE: bool = False
    VLLM_TPU_USING_PATHWAYS: bool = False
    VLLM_USE_DEEP_GEMM: bool = True
    VLLM_MOE_USE_DEEP_GEMM: bool = True
    VLLM_USE_DEEP_GEMM_E8M0: bool = True
    VLLM_USE_DEEP_GEMM_TMA_ALIGNED_SCALES: bool = True
    VLLM_DCP_Q_REPLICATE: bool = False
    VLLM_USE_DIRECT_DCP_A2A: bool | None = None
    VLLM_USE_DIRECT_DCP_Q_GATHER: bool | None = None
    VLLM_USE_DIRECT_DCP_KV_GATHER: bool | None = None
    VLLM_DEEP_GEMM_WARMUP: Literal[
        "skip",
        "full",
        "relax",
    ] = "relax"
    VLLM_USE_FUSED_MOE_GROUPED_TOPK: bool = True
    VLLM_MOE_SKIP_PADDING: bool = True
    VLLM_DSV41_EXPERT_COUNTS: str = ""
    VLLM_STEP5_SHARD_SP_SHARED_EXPERT: bool = False
    VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT: bool = False
    VLLM_KIMI_K3_HYBRID_EP_MOE: bool = False
    VLLM_KIMI_K3_HYBRID_WIDE_DECODE: bool = False
    VLLM_PD_ROLE: str = ""
    VLLM_K31_SERVED_DEFAULTS: bool = True
    VLLM_KV_TRANSFER_STEP_FENCE: bool = True
    VLLM_KIMI_K3_LOW_LATENCY_DECODE: bool = False
    VLLM_KIMI_K3_HIGH_THROUGHPUT: bool = False
    VLLM_KIMI_K3_VERIFY_ROWS: int = 0
    VLLM_KIMI_K3_FRONT_SITU_GEMM: bool = False
    VLLM_KIMI_K3_PREFILL_SHARED_GU: bool = False
    VLLM_KIMI_K3_PREFILL_KDA_NORM_QUANT: bool = False
    VLLM_KIMI_K3_PREFILL_KDA_CONV_IN_PROJ: bool = False
    VLLM_KIMI_K3_FLASHINFER_FP32_KDA_PREFILL: bool = False
    VLLM_KIMI_K3_FLASHINFER_KDA_PERSISTENT: bool = True
    VLLM_KIMI_K3_AUX_ATTN_RES_STREAM: bool = False
    VLLM_KIMI_K3_GEMM_AR: bool = True
    VLLM_KIMI_K3_DEP_SPLITK_GEMMS: bool = True
    VLLM_KIMI_K3_FULL_STEP_112_ROWS: bool | None = None
    VLLM_KIMI_K3_FULL_STEP_MAX_ROWS: int = 112
    VLLM_KIMI_K3_KDA_SPLIT_WS: bool | None = None
    VLLM_KIMI_K3_TP8_DIRECT_TAIL_32_ROWS: bool | None = None
    VLLM_KIMI_K3_MARKOV_SHARD_ROWS: int | None = None
    VLLM_KIMI_K3_TP16_WIDE_VERIFY: bool = False
    K31P_POOL_ROLE: str = ""
    K31_PF_GU: bool = False
    K31_PF_GNQ: bool = False
    K31_PF_ATTNRES: bool = False
    K31_PF_RTOPK: bool = False
    K31_PF_QABS: bool = False
    K31_PF_STAGE: bool = False
    VLLM_K31_IDX_SCHED: bool = False
    VLLM_K31_PF_TOPK32: str = "per_row"
    K31P_GPUSEG_GIB: str = ""
    K31P_GPUSEG_GUARD_GIB: float | None = 4.0
    VLLM_K31_FUSED_TOPK_CAP: int = 8192
    VLLM_K31_IDX_RS: str = "0"
    VLLM_K31_IDX_RS_DXM: int = 0
    VLLM_K31_PP_MOE_SPILL: str | None = None
    VLLM_K31_P_SPEC0: bool = False
    K31_DECK2_R2DX: str = "0"
    K31_DEPFRONT_FR3_MAX: int | None = 96
    K31_D_NODE_TP4: str = "0"
    K31_D_NODE_TP4_FAMS: set[str] = {"mla", "l0"}
    K31_D_NODE_TP4_SE: str = "c1"
    K31_D_NODE_TP4_SE_GEMM: str = "mm"
    K31_KDA_NODE_TP_BF16: bool = False
    K31_KDA_NODE_TP_BF16_GEMM: str = "auto"
    K31_K7_ALIAS: bool = False
    K31_MKDEP_R2D: str = "0"
    K31_MKDEP_R2D_ROWS: int | None = 120
    K31_R2D_NMAX: int | None = 32
    K31_R2D_KFREE: bool = False
    K31_R2D_KFREE_SCRATCH: int | None = None
    K31_R2D_KDA_FAST: bool = False
    K31_KDA_PS_Q8: str = ""
    K31_HYB_KDA_B32: bool = False
    VLLM_K31_HYB_SMALL_SEATS: bool = False
    K31_PK7_LMHEAD: bool = False
    VLLM_K31_SWA_RING: int = 0
    VLLM_K31_ADMIT_HEADROOM: float = 0.0
    VLLM_K31_PREEMPT_GRACE: float | None = 0
    VLLM_K31_PREEMPT_VICTIM: str = ""
    VLLM_K31_DP_LB: str | None = None
    VLLM_K31_DP_LB_GATE: int | None = None
    VLLM_K31_DGATE_ACK: bool = False
    K31_DRF_NODE_SHARD: int = 0
    K31_DRF_NODE_SHARD_CAP: int | None = 24
    K31_LMHEAD_TP4: bool = False
    K31_LMHEAD_TP4_CAP: int = 96
    K31_TP32_WIDE: bool = False
    K31_TP32_TOPK16: bool = False
    K31_HYB_DENSE0_TP: bool = True
    K31_HYB_OPROJ_FUSED: bool = True
    K31_HYB_OPROJ_KDA: bool = False
    K31_HYB_OPROJ_ROWS: int = 64
    VLLM_K31_HYB_TPMOE: bool = True
    VLLM_K31_HYB_TPMOE_SIDE: bool = True
    VLLM_K31_HYB_TPMOE_SK: bool = True
    VLLM_K31_HYB_TPMOE_MX: bool = True
    VLLM_K31_HYB_FOLD: bool = True
    VLLM_K31_HYB_GENPHASE: bool = False
    VLLM_K31_MLA_REQ_OWNER: int = 0
    VLLM_K31_MLA_REQ_MOVE: bool = False
    VLLM_K31_DSA_SPLIT_SELECT: bool = False
    VLLM_K31_GENPHASE_EPLB: bool = False
    VLLM_K31_DEP_GENPHASE: bool = False
    K31_MXFP8_TACTICS: bool = False
    K31_MXFP8_TACTICS_HYB: bool = False
    K31_MXFP8_FASTQ: bool = False
    DG_NVFP4_MOE_BLOCK_M: int | None = None
    VLLM_K31_FST_LOCAL_READ: bool = False
    K31_S31FC: bool = False
    K31_S31MK: bool = False
    K31_S31DG: bool = False
    K31_S31AR: bool = False
    K31_DRF_ACT: bool = False
    K31_DRF_NORM: bool = False
    K31_DRF_ATTN: bool = False
    K31_DRF_OWNER_EMB: bool = False
    K31_DFLASH_PREP1: bool = True
    K31_DUMMY_DRAFT_INERT: bool = True
    K31_SE2: bool = True
    K31_PCTX: bool = True
    K31_DRF_CTX_EARLY: bool = False
    K31_DRF_CTX_LMHEAD_FIRST: bool = False
    K31_STEP_PREP_OVERLAP: bool = False
    K31_DRF_NODE_MARKOV: bool = False
    K31_KFREE_COPY_TILES: int = 16
    VLLM_K31_MM_EXACT_TOKENS: bool = False
    VLLM_K31_DSA_FP8_QWIRE: bool = True
    VLLM_MLA_FUSED_Q_QUANT_PAD: bool = False
    VLLM_MLA_FUSED_OUTPUT_GATE: bool = False
    VLLM_MLA_FUSED_Q_ABSORB: bool = False
    VLLM_LONG_PREFILL_FILL_BUDGET: bool = False
    VLLM_SHORT_PREFILL_FIRST: str = ""
    VLLM_ENABLE_GEMM_RS: bool = False
    VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER: bool = True
    VLLM_USE_FLASHINFER_MOE_INT4: bool = False
    VLLM_TRITON_AUTOTUNE_CACHE_DIR: str | None = None
    VLLM_TRITON_AUTOTUNE_FORCE: bool = False
    VLLM_USE_LOCALITY_DOMAINS: bool = False
    VLLM_MOE_LOCALIZE_BACKFILL: bool = False
    VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_MEMSET_OVERLAP: bool = True
    VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_FREE_FULL_WEIGHTS: bool = False
    VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR: str | None = None
    VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS: list[str] | None = None
    VLLM_FLASHINFER_ALLREDUCE_BACKEND: Literal["auto", "trtllm", "mnnvl"] = "auto"
    VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE: int = 394 * 1024 * 1024
    VLLM_FLASHINFER_MOE_A2A_LOW_PRECISION_COMBINE: bool = False
    VLLM_XGRAMMAR_CACHE_MB: int = 512
    VLLM_REGEX_COMPILATION_TIMEOUT_S: int = 5
    VLLM_MSGPACK_ZERO_COPY_THRESHOLD: int = 256
    VLLM_ALLOW_INSECURE_SERIALIZATION: bool = False
    VLLM_DISABLE_REQUEST_ID_RANDOMIZATION: bool = False
    VLLM_NIXL_SIDE_CHANNEL_HOST: str = "localhost"
    VLLM_NIXL_SIDE_CHANNEL_PORT: int = 5600
    VLLM_P2P_SIDE_CHANNEL_HOST: str = "localhost"
    VLLM_P2P_SIDE_CHANNEL_PORT: int = 5710
    VLLM_P2P_MAX_PEERS: int = 128
    VLLM_P2P_HANDSHAKE_TIMEOUT_S: int = 30
    VLLM_P2P_IDLE_TIMEOUT_S: int = 300
    VLLM_P2P_TRANSFER_STALL_TIMEOUT_S: float = 20.0
    VLLM_EC_SIDE_CHANNEL_HOST: str = ""
    VLLM_EC_SIDE_CHANNEL_PORT: int = 0
    VLLM_MOONCAKE_BOOTSTRAP_PORT: int = 8998
    VLLM_MOONCAKE_STORE_TIER_LOG: bool = False
    VLLM_MOONCAKE_STORE_SELECTIVE_LEASE: bool = False
    VLLM_MOONCAKE_STORE_DROP_CONSUMED_TAILS: bool = False
    VLLM_MOONCAKE_TAIL_GC_DELAY_S: float = 65.0
    VLLM_MOONCAKE_STORE_KEEP_LOADED_TAIL: bool = False
    K31_M1: str | None = None
    K31_M1C: str | None = None
    K31_NVFP4_DEPMOE: str | None = None
    K31_DEPMOE_F3: str | None = None
    K31_F3: str | None = None
    K31_DEPMOE_SIDE_PRIO: str | None = None
    K31_TP16_INDEXER: str | None = None
    K31_TP16_EXPERTS: str | None = None
    K31_TP16_TAIL: str | None = None
    K31_TP16_OPROJ: str | None = None
    K31_TP16_SPARSE_DCP: str | None = None
    VLLM_K31_STORE_BIN_SPLIT: str | None = None
    VLLM_K31_STORE_KDA_SPLIT_LAYERS: str | None = None
    VLLM_K31_LOOKUP_HIER: str | None = None
    VLLM_K31_STORE_EARLY_ISSUE: str | None = None
    VLLM_K31_PUSH_F1: str | None = None
    VLLM_EPLB_STICKY: str | None = None
    VLLM_EPLB_STICKY_AFTER: str | None = None
    K31_EPLB_DECODE_ONLY: str | None = None
    DG_NVFP4_MOE_BLOCK_K: str | None = None
    K31_PF_IDXG: str | None = None
    K31_PF_IDXQ: str | None = None
    K31_PF_KVS: str | None = None
    K31_PF_STAGE2: str | None = None
    K31_PF_K3: str | None = None
    K31_EMBED_HOST: str | None = None
    K31_K7_DYNEPI: str | None = None
    K31_SLOPE_R2DTAC: str | None = None
    K31_SLOPE4_CLIFF: str | None = None
    VLLM_K31_IDX_PREFILL_BUF: str | None = None
    K31_TP32_Q32: str | None = None
    K31_TP32_Q32_MASK: str | None = None
    K31EXP_Q32BOX1: str | None = None
    K31_TP32_OPROJ: str | None = None
    K31_TP32_SPARSE_DCP: str | None = None
    K31_TP32_QAF: str | None = None
    K31_TAILPOLL: str | None = None
    K31_EP_GEMV: str | None = None
    K31_MARKOV_PSTEP: str | None = None
    K31_MBX_ONEROUND: str | None = None
    K31_DRS: str | None = None
    VLLM_MOONCAKE_SHORT_TAIL_TTL_S: float = 0.0
    VLLM_MOONCAKE_SHORT_TAIL_MAX_TOKENS: int = 16384
    VLLM_MOONCAKE_ALIGNED_STATE_TTL_S: float = 0.0
    VLLM_MOONCAKE_ALIGNED_STATE_TTL_MIN_BLOCKS: int = 3
    VLLM_MOONCAKE_LOAD_RECV_THREADS: int = 1
    VLLM_MOONCAKE_DISK_STAGING_USABLE_RATIO: float = 0.9
    MOONCAKE_PREFERRED_SEGMENT: str | None = None
    MOONCAKE_REQUESTER_LOCAL_HOSTNAME: str | None = None
    VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE: int = 163840
    VLLM_TOOL_PARSE_REGEX_TIMEOUT_SECONDS: int = 1
    VLLM_ENFORCE_STRICT_TOOL_CALLING: bool = True
    VLLM_BEAM_ALWAYS_CONSTRAIN_OUTPUT: bool = True
    VLLM_MQ_MAX_CHUNK_BYTES_MB: int = 16
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS: int = 300
    VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS: int = 5
    VLLM_KV_CACHE_LAYOUT: (
        Literal["LBNHC", "LBHNC", "LHBNC", "NHD", "HND", "BLHNC", "BLNHC", "BHLNC"]
        | None
    ) = None
    VLLM_SSM_CONV_STATE_LAYOUT: Literal["SD", "DS"] | None = None
    VLLM_COMPUTE_NANS_IN_LOGITS: bool = False
    VLLM_RAISE_ON_LOGIT_NANS: bool = False
    VLLM_CONFIDENTIAL_COMPUTE: str | None = None
    VLLM_ROCM_QUICK_REDUCE_QUANTIZATION: Literal[
        "FP", "INT8", "INT6", "INT4", "INT3", "NONE"
    ] = "NONE"
    VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16: bool = True
    VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB: int | None = None
    VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB: int | None = None
    VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB: int | None = None
    VLLM_ROCM_VIT_FP8_PAD_HEAD_DIM: int = 16
    VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT: int = 480
    VLLM_MOONCAKE_CONNECTOR_TIMEOUT: float = 30.0
    VLLM_ENABLE_CUDAGRAPH_GC: bool = False
    VLLM_ALLOW_CHUNKED_LOCAL_ATTN_WITH_HYBRID_KV_CACHE: bool = True
    VLLM_ENABLE_RESPONSES_API_STORE: bool = False
    VLLM_ENABLE_COHERE_API: bool = False
    VLLM_HAS_FLASHINFER_CUBIN: bool = False
    VLLM_ROCM_FP8_MFMA_PAGE_ATTN: bool = False
    VLLM_ALLREDUCE_USE_SYMM_MEM: bool = True
    VLLM_ALLREDUCE_USE_FLASHINFER: bool = True
    VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC: bool = True
    VLLM_TUNED_CONFIG_FOLDER: str | None = None
    VLLM_ENABLE_STARTUP_PLAN: bool = False
    VLLM_STARTUP_TIMING_DIR: str | None = None
    VLLM_GPT_OSS_SYSTEM_TOOL_MCP_LABELS: set[str] = set()
    VLLM_USE_EXPERIMENTAL_PARSER_CONTEXT: bool = False
    VLLM_GPT_OSS_HARMONY_SYSTEM_INSTRUCTIONS: bool = False
    VLLM_SYSTEM_START_DATE: str | None = None
    VLLM_TOOL_JSON_ERROR_AUTOMATIC_RETRY: bool = False
    VLLM_CUSTOM_SCOPES_FOR_PROFILING: bool = False
    VLLM_NVTX_SCOPES_FOR_PROFILING: bool = False
    VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES: bool = True
    VLLM_OBJECT_STORAGE_SHM_BUFFER_NAME: str | None = None
    VLLM_DEEPEP_BUFFER_SIZE_MB: int = 1024
    VLLM_DEEPEP_HIGH_THROUGHPUT_FORCE_INTRA_NODE: bool = False
    VLLM_MORI_EP_V2: bool | None = None
    VLLM_MORI_DISPATCH_INTER_KERNEL_SWITCH_THRESHOLD: int = 256
    VLLM_DEEPEP_LOW_LATENCY_USE_MNNVL: bool = False
    VLLM_DEEPEP_V2_ALLOW_HYBRID_MODE: bool = True
    VLLM_DEEPEP_V2_PREFER_OVERLAP: bool = False
    VLLM_DEEPEP_V2_ALLOW_MULTIPLE_REDUCTION: bool = False
    VLLM_DBO_COMM_SMS: int = 20
    VLLM_PATTERN_MATCH_DEBUG: str | None = None
    VLLM_DEBUG_DUMP_PATH: str | None = None
    VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE: bool = True
    VLLM_ENABLE_INDUCTOR_COORDINATE_DESCENT_TUNING: bool = True
    VLLM_USE_NCCL_SYMM_MEM: bool = False
    VLLM_NCCL_INCLUDE_PATH: str | None = None
    VLLM_GC_DEBUG: str = ""
    VLLM_DEBUG_WORKSPACE: bool = False
    VLLM_DISABLE_SHARED_EXPERTS_STREAM: bool = False
    VLLM_DISABLE_DSV4_MEGAMOE_SHARED_EXPERT_FUSION: bool = False
    VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES: int = 0
    VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD: int = 256
    VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD: int = 1024
    VLLM_COHERE2_ATTN_MOE_DUAL_STREAM_TOKEN_THRESHOLD: int = 256
    VLLM_COMPILE_CACHE_SAVE_FORMAT: Literal["binary", "unpacked"] = "binary"
    VLLM_LOG_MODEL_INSPECTION: bool = False
    VLLM_DEBUG_MFU_METRICS: bool = False
    VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY: bool = False
    VLLM_WEIGHT_OFFLOADING_DISABLE_UVA: bool = False
    VLLM_RELOAD_MODE: Literal["auto", "layerwise", "direct"] = "auto"
    VLLM_KV_OFFLOAD_MAX_BATCH_DESCRIPTORS: int = 0
    VLLM_WSL2_ENABLE_PIN_MEMORY: bool = False
    VLLM_DISABLE_LOG_LOGO: bool = False
    VLLM_ENABLE_CUDA_COMPATIBILITY: bool = False
    VLLM_CUDA_COMPATIBILITY_PATH: str | None = None
    VLLM_SKIP_MODEL_NAME_VALIDATION: bool = False
    """If set, vLLM will skip model name validation in API requests.
    This allows any model name to be accepted in the 'model' field of requests,
    making the server model-name agnostic. Useful for proxy/gateway scenarios."""
    VLLM_ELASTIC_EP_SCALE_UP_LAUNCH: bool = False
    VLLM_ELASTIC_EP_DRAIN_REQUESTS: bool = False
    VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS: bool = True
    VLLM_XPU_SUPPORT_FP8_QUERY: bool | None = None
    VLLM_XPU_USE_SAMPLER_KERNEL: bool = True
    VLLM_XPU_INC_WNA16_BACKEND: Literal["auto", "ark", "w4a16", "w4a8"] = "auto"
    VLLM_GPU_NIC_PCIE_MAPPING: str = ""
    VLLM_NIC_SELECTION_VARS: str = ""
    VLLM_ENABLE_HPC_OPS: bool = False
    VLLM_REQUEST_BODY_LOG_LEVEL: str = "DEBUG"
    VLLM_TEST_FORCE_LOAD_FORMAT: str = "dummy"
    VLLM_MOE_ROUTING_SIMULATION_STRATEGY: str = ""
    VLLM_PROCESS_NAME_PREFIX: str = "VLLM"
    VLLM_USE_SIMPLE_KV_OFFLOAD: bool = False
    VLLM_USE_SPINLOOP_EXT: bool = False
    VLLM_SKIP_VERSION_SUFFIX: bool = False


def get_default_cache_root():
    return os.getenv(
        "XDG_CACHE_HOME",
        os.path.join(os.path.expanduser("~"), ".cache"),
    )


def get_default_config_root():
    return os.getenv(
        "XDG_CONFIG_HOME",
        os.path.join(os.path.expanduser("~"), ".config"),
    )


def maybe_convert_int(value: str | None) -> int | None:
    if value is None:
        return None
    return int(value)


def maybe_convert_bool(value: str | None) -> bool | None:
    if value is None:
        return None
    return bool(int(value))


def maybe_convert_json_str_or_file(value: str | None) -> dict[str, Any] | None:
    if value is None:
        return None
    if os.path.exists(value):
        with open(value) as f:
            return json.load(f)
    return json.loads(value)


def disable_compile_cache() -> bool:
    return bool(int(os.getenv("VLLM_DISABLE_COMPILE_CACHE", "0")))


def use_aot_compile() -> bool:
    default_value = "0" if disable_compile_cache() else "1"

    return os.environ.get("VLLM_USE_AOT_COMPILE", default_value) == "1"


def use_mega_aot_artifact():
    default_value = "1" if use_aot_compile() else "0"

    return os.environ.get("VLLM_USE_MEGA_AOT_ARTIFACT", default_value) == "1"


def compile_on_one_rank() -> bool:
    from vllm.platforms import current_platform
    from vllm.utils.torch_utils import is_torch_equal_or_newer

    if not is_torch_equal_or_newer("2.14.0.dev"):
        return False
    # Inductor implements the mode for CUDA/ROCm and XPU only.
    if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
        return False
    return os.environ.get("VLLM_COMPILE_ON_ONE_RANK", "0") == "1"


def env_with_choices(
    env_name: str,
    default: str | None,
    choices: list[str] | Callable[[], list[str]],
    case_sensitive: bool = True,
) -> Callable[[], str | None]:
    """Create a lambda that validates environment variable against allowed choices.

    Args:
        env_name: Name of the environment variable
        default: Default value if not set (can be None)
        choices: List of valid string options or callable that returns list
        case_sensitive: Whether validation should be case sensitive

    Returns:
        Lambda function for environment_variables dict

    """

    def _get_validated_env() -> str | None:
        value = os.getenv(env_name)
        if value is None:
            return default

        # Resolve choices if it's a callable (for lazy loading)
        actual_choices = choices() if callable(choices) else choices

        if not case_sensitive:
            check_value = value.lower()
            check_choices = [choice.lower() for choice in actual_choices]
        else:
            check_value = value
            check_choices = actual_choices

        if check_value not in check_choices:
            raise ValueError(
                f"Invalid value '{value}' for {env_name}. "
                f"Valid options: {actual_choices}."
            )

        return value

    return _get_validated_env


def env_list_with_choices(
    env_name: str,
    default: list[str],
    choices: list[str] | Callable[[], list[str]],
    case_sensitive: bool = True,
) -> Callable[[], list[str]]:
    """Create a lambda that validates environment variable
    containing comma-separated values against allowed choices

    Args:
        env_name: Name of the environment variable
        default: Default list of values if not set
        choices: List of valid string options or callable that returns list
        case_sensitive: Whether validation should be case sensitive

    Returns:
        Lambda function for environment_variables
        dict that returns list of strings

    """

    def _get_validated_env_list() -> list[str]:
        value = os.getenv(env_name)
        if value is None:
            return default

        # Split comma-separated values and strip whitespace
        values = [v.strip() for v in value.split(",") if v.strip()]

        if not values:
            return default

        # Resolve choices if it's a callable (for lazy loading)
        actual_choices = choices() if callable(choices) else choices

        # Validate each value
        for val in values:
            if not case_sensitive:
                check_value = val.lower()
                check_choices = [choice.lower() for choice in actual_choices]
            else:
                check_value = val
                check_choices = actual_choices

            if check_value not in check_choices:
                raise ValueError(
                    f"Invalid value '{val}' in {env_name}. "
                    f"Valid options: {actual_choices}."
                )

        return values

    return _get_validated_env_list


def env_set_with_choices(
    env_name: str,
    default: list[str],
    choices: list[str] | Callable[[], list[str]],
    case_sensitive: bool = True,
) -> Callable[[], set[str]]:
    """Creates a lambda which that validates environment variable
    containing comma-separated values against allowed choices which
    returns choices as a set.
    """

    def _get_validated_env_set() -> set[str]:
        return set(env_list_with_choices(env_name, default, choices, case_sensitive)())

    return _get_validated_env_set


def get_vllm_port() -> int | None:
    """Get the port from VLLM_PORT environment variable.

    Returns:
        The port number as an integer if VLLM_PORT is set, None otherwise.

    Raises:
        ValueError: If VLLM_PORT is a URI, suggest k8s service discovery issue.

    """
    if "VLLM_PORT" not in os.environ:
        return None

    port = os.getenv("VLLM_PORT", "0")

    try:
        return int(port)
    except ValueError as err:
        from urllib3.util import parse_url

        parsed = parse_url(port)
        if parsed.scheme:
            raise ValueError(
                f"VLLM_PORT '{port}' appears to be a URI. "
                "This may be caused by a Kubernetes service discovery issue,"
                "check the warning in: https://docs.vllm.ai/en/latest/configuration/env_vars.html"
            ) from None
        raise ValueError(f"VLLM_PORT '{port}' must be a valid integer") from err


# The start-* and end* here are used by the documentation generator
# to extract the used env vars.

# --8<-- [start:env-vars-definition]

logger = logging.getLogger(__name__)


def _use_rust_frontend() -> bool | None:
    """VLLM_USE_RUST_FRONTEND: True or False when forced, None for "auto"."""
    value = os.getenv("VLLM_USE_RUST_FRONTEND", "auto")
    if value.strip().lower() == "auto":
        return None
    return bool(int(value))


def _resolve_rust_cli_path() -> str | None:
    """Resolve the vllm-rs binary path.

    Returns None unless VLLM_USE_RUST_FRONTEND (1 or auto) or VLLM_USE_RUST_BENCH
    is enabled. When enabled, resolves VLLM_RUST_FRONTEND_PATH ("auto" by
    default) to the actual binary path, or None if discovery finds no binary,
    rather than an error, since `enable_envs_cache` evaluates it in every
    process; each consumer that needs the binary reports its absence.
    """
    use_rust = _use_rust_frontend() is not False or bool(
        int(os.environ.get("VLLM_USE_RUST_BENCH", "0"))
    )
    raw = os.environ.get("VLLM_RUST_FRONTEND_PATH", "auto")

    if not use_rust:
        if os.environ.get("VLLM_RUST_FRONTEND_PATH") is not None:
            logger.warning(
                "VLLM_RUST_FRONTEND_PATH is set without enabling "
                "VLLM_USE_RUST_FRONTEND or VLLM_USE_RUST_BENCH. "
                "Set one of them to 1 to use the vllm-rs binary."
            )
        return None

    if raw.lower() in ("auto", "1", "true"):
        pkg_dir = os.path.dirname(os.path.abspath(__file__))
        candidate = os.path.join(pkg_dir, "vllm-rs")
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
        return None
    return raw


def _with_fallback(
    getter: Callable[[], Any], fallback: Any = None
) -> Callable[[], Any]:
    """`getter`, or `fallback` for a value it rejects, since `enable_envs_cache`
    evaluates every accessor in every process."""

    def _get() -> Any:
        try:
            return getter()
        except (ValueError, OverflowError):
            return fallback

    return _get


def _k31_pool_role() -> str:
    return os.getenv("K31P_POOL_ROLE", "").strip().lower()


def _k31_prefill_pool_flag(name: str) -> Callable[[], bool]:
    """Flag `name`: "1" is on, any other non-empty value off; unset or empty is
    on only for K31P_POOL_ROLE=prefill."""

    def _get() -> bool:
        value = os.getenv(name)
        if value is None or value == "":
            return _k31_pool_role() == "prefill"
        return value == "1"

    return _get


def _k31_preempt_grace() -> float | None:
    """Steps: inf for "inf" / "unbounded", else whole steps (non-numbers count
    as 0); None for a step count that does not fit an int."""
    raw = os.getenv("VLLM_K31_PREEMPT_GRACE", "")
    if raw.strip().lower() in ("inf", "unbounded"):
        return float("inf")
    try:
        steps = float(raw or 0.0)
    except ValueError:
        steps = 0.0
    return _with_fallback(lambda: int(steps))()


def _k31_drafter_switch(name: str, *modes: str) -> Callable[[], bool]:
    """Switch `name`: any value other than empty or "0" is on; unset is on when
    one of the decode-mode variables `modes` is on."""

    def _get() -> bool:
        value = os.getenv(name)
        if value is not None:
            return value not in ("", "0")
        return any(
            _with_fallback(lambda m=m: bool(int(os.getenv(m, "0"))), False)()
            for m in modes
        )

    return _get


def _k31_kfree_scratch() -> int | None:
    """A positive block count, or None (one per request slot) when unset, empty,
    not an integer or < 1."""
    count = _with_fallback(lambda: int(os.getenv("K31_R2D_KFREE_SCRATCH", "")))()
    return count if count is not None and count > 0 else None


# Environment variables that were removed, mapped to a migration hint. Setting
# one is an error rather than an "unknown variable" warning.
removed_environment_variables: dict[str, str] = {
    "VLLM_MARLIN_INPUT_DTYPE": (
        "Marlin no longer supports 8-bit activations. Use "
        "`--quantization humming` and set the activation dtype with "
        'VLLM_HUMMING_INPUT_QUANT_CONFIG, e.g. \'{"dtype":"int8"}\'.'
    ),
}

environment_variables: dict[str, Callable[[], Any]] = {
    # ================== Installation Time Env Vars ==================
    # Target device of vLLM, supporting [cuda (by default),
    # rocm, cpu]
    "VLLM_TARGET_DEVICE": lambda: os.getenv("VLLM_TARGET_DEVICE", "cuda").lower(),
    # Main CUDA version of vLLM. This follows PyTorch but can be overridden.
    "VLLM_MAIN_CUDA_VERSION": lambda: (
        os.getenv("VLLM_MAIN_CUDA_VERSION", "").lower() or "13.2"
    ),
    # Controls PyTorch float32 matmul precision mode within vLLM workers.
    # Valid options mirror torch.set_float32_matmul_precision
    "VLLM_FLOAT32_MATMUL_PRECISION": env_with_choices(
        "VLLM_FLOAT32_MATMUL_PRECISION",
        "highest",
        ["highest", "high", "medium"],
        case_sensitive=False,
    ),
    # Enable batch-invariant mode: deterministic results regardless of
    # batch composition. Requires NVIDIA GPU with compute capability >= 9.0.
    "VLLM_BATCH_INVARIANT": lambda: bool(int(os.getenv("VLLM_BATCH_INVARIANT", "0"))),
    "VLLM_REPLICATE_EMBED": lambda: (
        os.getenv("VLLM_REPLICATE_EMBED", "0").strip().lower() in ("1", "true")
    ),
    # Use tensor descriptors (TD) for loads/stores in Triton kernels that
    # have a TD path: unified attention (`triton_attn` backend), the fused
    # MoE kernels (`fused_moe_kernel` for unquantized weights,
    # `fused_moe_kernel_gptq_awq` for grouped int4_w4a16 weights, batched
    # MoE), the compressed-tensors `triton_scaled_mm` and the Mamba2 SSD
    # prefill kernels (`_chunk_scan_fwd_kernel`, `_chunk_state_fwd_kernel`).
    # Enables HW 2D block reads on Intel XPU; the non-TD branch is
    # dead-code-eliminated at Triton compile time so other platforms see no
    # overhead.
    # Tri-state override: unset (default) auto-enables TD on XPU only;
    # ``1`` forces TD on (on CUDA the MoE TD paths need sm100+; the int4
    # WNA16 MoE kernel stays on the pointer path below sm100 and for shapes
    # its TD path does not cover); ``0`` forces TD off.  Useful for A/B
    # benchmarking the TD path.
    "VLLM_TRITON_USE_TD": lambda: {"1": True, "0": False}.get(
        os.getenv("VLLM_TRITON_USE_TD", "").strip()
    ),
    # If set, enable GPU<->CPU synchronization checking around the worker's
    # `execute_model` and `sample_tokens` calls, via PyTorch's sync debug mode
    # plus wrappers flagging `non_blocking` CPU<->CUDA copies that silently
    # block the host (CPU tensors that are not pinned or not densely laid out).
    # Valid values are "warn" (warn on each sync) or "error" (raise on sync).
    # Unset disables the check. See `torch.cuda.set_sync_debug_mode`.
    "VLLM_GPU_SYNC_CHECK": env_with_choices(
        "VLLM_GPU_SYNC_CHECK", None, ["warn", "error"]
    ),
    # Maximum number of compilation jobs to run in parallel.
    # By default this is the number of CPUs
    "MAX_JOBS": lambda: os.getenv("MAX_JOBS", None),
    # Number of threads to use for nvcc
    # By default this is 1.
    # If set, `MAX_JOBS` will be reduced to avoid oversubscribing the CPU.
    "NVCC_THREADS": lambda: os.getenv("NVCC_THREADS", None),
    # If set, vllm will use precompiled native binaries (*.so and vllm-rs).
    "VLLM_USE_PRECOMPILED": lambda: (
        os.environ.get("VLLM_USE_PRECOMPILED", "").strip().lower() in ("1", "true")
        or bool(os.environ.get("VLLM_PRECOMPILED_WHEEL_LOCATION"))
    ),
    # If set, vllm will use the precompiled Rust frontend binary (vllm-rs).
    "VLLM_USE_PRECOMPILED_RUST": lambda: (
        os.environ.get("VLLM_USE_PRECOMPILED_RUST", "").strip().lower() in ("1", "true")
    ),
    # If set, skip adding +precompiled suffix to version string
    "VLLM_SKIP_PRECOMPILED_VERSION_SUFFIX": lambda: bool(
        int(os.environ.get("VLLM_SKIP_PRECOMPILED_VERSION_SUFFIX", "0"))
    ),
    # Used to mark that setup.py is running in a Docker build context,
    # in order to force the use of precompiled binaries.
    "VLLM_DOCKER_BUILD_CONTEXT": lambda: (
        os.environ.get("VLLM_DOCKER_BUILD_CONTEXT", "").strip().lower() in ("1", "true")
    ),
    # Build provenance metadata embedded in official vllm-openai images.
    # Set via Docker ENV at image build time; informational only.
    "VLLM_BUILD_COMMIT": lambda: os.environ.get("VLLM_BUILD_COMMIT", "unknown"),
    "VLLM_BUILD_PIPELINE": lambda: os.environ.get("VLLM_BUILD_PIPELINE", "local"),
    "VLLM_BUILD_URL": lambda: os.environ.get("VLLM_BUILD_URL", ""),
    "VLLM_IMAGE_TAG": lambda: os.environ.get("VLLM_IMAGE_TAG", ""),
    # CMake build type
    # If not set, defaults to "Debug" or "RelWithDebInfo"
    # Available options: "Debug", "Release", "RelWithDebInfo"
    "CMAKE_BUILD_TYPE": env_with_choices(
        "CMAKE_BUILD_TYPE", None, ["Debug", "Release", "RelWithDebInfo"]
    ),
    # If set, vllm will print verbose logs during installation
    "VERBOSE": lambda: bool(int(os.getenv("VERBOSE", "0"))),
    # Root directory for vLLM configuration files
    # Defaults to `~/.config/vllm` unless `XDG_CONFIG_HOME` is set
    # Note that this not only affects how vllm finds its configuration files
    # during runtime, but also affects how vllm installs its configuration
    # files during **installation**.
    "VLLM_CONFIG_ROOT": lambda: os.path.expanduser(
        os.getenv(
            "VLLM_CONFIG_ROOT",
            os.path.join(get_default_config_root(), "vllm"),
        )
    ),
    # ================== Runtime Env Vars ==================
    # Root directory for vLLM cache files
    # Defaults to `~/.cache/vllm` unless `XDG_CACHE_HOME` is set
    "VLLM_CACHE_ROOT": lambda: os.path.expanduser(
        os.getenv(
            "VLLM_CACHE_ROOT",
            os.path.join(get_default_cache_root(), "vllm"),
        )
    ),
    # used in distributed environment to determine the ip address
    # of the current node, when the node has multiple network interfaces.
    # If you are using multi-node inference, you should set this differently
    # on each node.
    "VLLM_HOST_IP": lambda: os.getenv("VLLM_HOST_IP", ""),
    # used in distributed environment to manually set the communication port
    # Note: if VLLM_PORT is set, and some code asks for multiple ports, the
    # VLLM_PORT will be used as the first port, and the rest will be generated
    # by incrementing the VLLM_PORT value.
    "VLLM_PORT": get_vllm_port,
    # path used for ipc when the frontend api server is running in
    # multi-processing mode to communicate with the backend engine process.
    "VLLM_RPC_BASE_PATH": lambda: os.getenv(
        "VLLM_RPC_BASE_PATH", tempfile.gettempdir()
    ),
    # If true, will load models from ModelScope instead of Hugging Face Hub.
    "VLLM_USE_MODELSCOPE": lambda: (
        os.environ.get("VLLM_USE_MODELSCOPE", "False").strip().lower() in ("1", "true")
    ),
    # If true, replace the Rust BPE backend that powers HF fast tokenizers
    # with the `fastokens` (https://github.com/crusoecloud/fastokens) shim.
    # Applies to any tokenizer mode that loads an HF fast tokenizer
    # (`hf`, `deepseek_v32`, `deepseek_v4`, …). The `fastokens`
    # Python package (>= 0.3.6) must be installed.
    "VLLM_USE_FASTOKENS": lambda: bool(int(os.getenv("VLLM_USE_FASTOKENS", "0"))),
    # Interval in seconds to log a warning message when the ring buffer is full
    "VLLM_RINGBUFFER_WARNING_INTERVAL": lambda: int(
        os.environ.get("VLLM_RINGBUFFER_WARNING_INTERVAL", "60")
    ),
    # path to cudatoolkit home directory, under which should be bin, include,
    # and lib directories.
    "CUDA_HOME": lambda: os.environ.get("CUDA_HOME", None),
    # Path to the NCCL library file. It is needed because nccl>=2.19 brought
    # by PyTorch contains a bug: https://github.com/NVIDIA/nccl/issues/1234
    "VLLM_NCCL_SO_PATH": lambda: os.environ.get("VLLM_NCCL_SO_PATH", None),
    # when `VLLM_NCCL_SO_PATH` is not set, vllm will try to find the nccl
    # library file in the locations specified by `LD_LIBRARY_PATH`
    "LD_LIBRARY_PATH": lambda: os.environ.get("LD_LIBRARY_PATH", None),
    # flag to control the chunk size (in MB) for sleeping memory allocations under ROCm
    "VLLM_ROCM_SLEEP_MEM_CHUNK_SIZE": lambda: int(
        os.environ.get("VLLM_ROCM_SLEEP_MEM_CHUNK_SIZE", "256")
    ),
    # Feature flag to enable/disable Inductor standalone compile.
    "VLLM_USE_STANDALONE_COMPILE": lambda: (
        os.environ.get("VLLM_USE_STANDALONE_COMPILE", "1") == "1"
    ),
    # Experimental: set to 1 to warm up only the largest MRV2 CUDA graph
    # in each capture regime. Defaults to warming up every capture size.
    "VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME": lambda: (
        os.environ.get("VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME", "0") == "1"
    ),
    # Experimental: breakable cudagraph does not rely on torch.compile
    "VLLM_USE_BREAKABLE_CUDAGRAPH": lambda: (
        os.environ.get("VLLM_USE_BREAKABLE_CUDAGRAPH", "0") == "1"
    ),
    # Debug pattern matching inside custom passes.
    # Should be set to the fx.Node name (e.g. 'getitem_34' or 'scaled_mm_3').
    "VLLM_PATTERN_MATCH_DEBUG": lambda: os.environ.get(
        "VLLM_PATTERN_MATCH_DEBUG", None
    ),
    # Dump fx graphs to the given directory.
    # It will override CompilationConfig.debug_dump_path if set.
    "VLLM_DEBUG_DUMP_PATH": lambda: os.environ.get("VLLM_DEBUG_DUMP_PATH", None),
    # Feature flag to enable/disable AOT compilation. This will ensure
    # compilation is done in warmup phase and the compilation will be
    # reused in subsequent calls.
    "VLLM_USE_AOT_COMPILE": use_aot_compile,
    # Feature flag to enable/disable bytecode in
    # TorchCompileWithNoGuardsWrapper.
    "VLLM_USE_BYTECODE_HOOK": lambda: bool(
        int(os.environ.get("VLLM_USE_BYTECODE_HOOK", "1"))
    ),
    # Force vllm to always load AOT compiled models from disk. Failure
    # to load will result in a hard error when this is enabled.
    # Will be ignored when VLLM_USE_AOT_COMPILE is disabled.
    "VLLM_FORCE_AOT_LOAD": lambda: os.environ.get("VLLM_FORCE_AOT_LOAD", "0") == "1",
    # Enable loading compiled models directly from cached standalone compile artifacts
    # without re-splitting graph modules. This reduces overhead during model
    # loading by using reconstruct_serializable_fn_from_mega_artifact.
    "VLLM_USE_MEGA_AOT_ARTIFACT": use_mega_aot_artifact,
    # Compile with torch's compile-on-one-rank mode, which resolves the device
    # at run time instead of baking the compile-time index into the cached
    # code, so a compile cache can be reused on any device index (e.g. across
    # --device-ids). Off by default. Requires torch >= 2.14 on CUDA/ROCm or
    # XPU; not yet compatible with use_inductor_graph_partition or
    # debug_dump_path.
    "VLLM_COMPILE_ON_ONE_RANK": compile_on_one_rank,
    # local rank of the process in the distributed setting, used to determine
    # the GPU device id
    "LOCAL_RANK": lambda: int(os.environ.get("LOCAL_RANK", "0")),
    # used to control the visible devices in the distributed setting
    "CUDA_VISIBLE_DEVICES": lambda: os.environ.get("CUDA_VISIBLE_DEVICES", None),
    # Timeout in seconds for waiting for engine cores to become ready
    # during startup. When unset, engine startup has no deadline, and the
    # other waits that read it use 600 seconds.
    "VLLM_ENGINE_READY_TIMEOUT_S": lambda: int(
        os.environ.get("VLLM_ENGINE_READY_TIMEOUT_S", "600")
    ),
    # Maximum wall-clock seconds allowed for a single chat template render.
    # Set to 0 to disable the timeout.
    "VLLM_CHAT_TEMPLATE_RENDER_TIMEOUT": lambda: float(
        os.environ.get("VLLM_CHAT_TEMPLATE_RENDER_TIMEOUT", "30")
    ),
    # Maximum wall-clock seconds for Python pooling API preprocessing, including
    # time waiting for preprocessing workers. An expired request receives HTTP
    # 500 before model execution. A running worker can finish after the deadline.
    # Synchronous IOProcessor plugin hooks finish before the deadline is checked.
    # Non-positive values disable the timeout (default: 0).
    "VLLM_POOLING_PREPROCESSING_TIMEOUT_S": lambda: float(
        os.environ.get("VLLM_POOLING_PREPROCESSING_TIMEOUT_S", "0")
    ),
    # Maximum template instructions (MiniJinja fuel) for rendering a
    # request-supplied chat template (--trust-request-chat-template) in the
    # Rust frontend; the server's own template has no limit. Set to 0 to
    # disable the limit.
    "VLLM_CHAT_TEMPLATE_FUEL": lambda: int(
        os.environ.get("VLLM_CHAT_TEMPLATE_FUEL", "500000")
    ),
    # API key for vLLM API server
    "VLLM_API_KEY": lambda: os.environ.get("VLLM_API_KEY", None),
    # Whether to log responses from API Server for debugging
    "VLLM_DEBUG_LOG_API_SERVER_RESPONSE": lambda: (
        os.environ.get("VLLM_DEBUG_LOG_API_SERVER_RESPONSE", "False").lower() == "true"
    ),
    # S3 access information, used for tensorizer to load model from S3
    "S3_ACCESS_KEY_ID": lambda: os.environ.get("S3_ACCESS_KEY_ID", None),
    "S3_SECRET_ACCESS_KEY": lambda: os.environ.get("S3_SECRET_ACCESS_KEY", None),
    "S3_ENDPOINT_URL": lambda: os.environ.get("S3_ENDPOINT_URL", None),
    # Azure Blob connection string. Takes precedence over account-based settings.
    "AZURE_STORAGE_CONNECTION_STRING": lambda: os.getenv(
        "AZURE_STORAGE_CONNECTION_STRING"
    ),
    # Azure Blob storage account name, used when there is no connection string.
    "AZURE_STORAGE_ACCOUNT_NAME": lambda: os.getenv("AZURE_STORAGE_ACCOUNT_NAME"),
    # Azure Blob endpoint suffix for the storage account.
    "AZURE_STORAGE_ENDPOINT_SUFFIX": lambda: os.getenv(
        "AZURE_STORAGE_ENDPOINT_SUFFIX", "blob.core.windows.net"
    ),
    # Azure Blob SAS token, preferred over the account key when set.
    "AZURE_STORAGE_SAS_TOKEN": lambda: os.getenv("AZURE_STORAGE_SAS_TOKEN"),
    # Azure Blob account key. Falls back to DefaultAzureCredential when unset
    # and no SAS token is provided.
    "AZURE_STORAGE_ACCOUNT_KEY": lambda: os.getenv("AZURE_STORAGE_ACCOUNT_KEY"),
    # Usage stats collection
    "VLLM_USAGE_STATS_SERVER": lambda: os.environ.get(
        "VLLM_USAGE_STATS_SERVER", "https://stats.vllm.ai"
    ),
    "VLLM_NO_USAGE_STATS": lambda: os.environ.get("VLLM_NO_USAGE_STATS", "0") == "1",
    "VLLM_DO_NOT_TRACK": lambda: (
        (
            os.environ.get("VLLM_DO_NOT_TRACK", None)
            or os.environ.get("DO_NOT_TRACK", None)
            or "0"
        )
        == "1"
    ),
    "VLLM_USAGE_SOURCE": lambda: os.environ.get("VLLM_USAGE_SOURCE", "production"),
    # Logging configuration
    # If set to 0, vllm will not configure logging
    # If set to 1, vllm will configure logging using the default configuration
    #    or the configuration file specified by VLLM_LOGGING_CONFIG_PATH
    "VLLM_CONFIGURE_LOGGING": lambda: bool(
        int(os.getenv("VLLM_CONFIGURE_LOGGING", "1"))
    ),
    "VLLM_LOGGING_CONFIG_PATH": lambda: os.getenv("VLLM_LOGGING_CONFIG_PATH"),
    # this is used for configuring the default logging level
    "VLLM_LOGGING_LEVEL": lambda: os.getenv("VLLM_LOGGING_LEVEL", "INFO").upper(),
    # this is used for configuring the default logging stream
    "VLLM_LOGGING_STREAM": lambda: os.getenv("VLLM_LOGGING_STREAM", "ext://sys.stdout"),
    # if set, VLLM_LOGGING_PREFIX will be prepended to all log messages
    "VLLM_LOGGING_PREFIX": lambda: os.getenv("VLLM_LOGGING_PREFIX", ""),
    # Controls colored logging output. Options: "auto" (default, colors when terminal),
    # "1" (always use colors), "0" (never use colors)
    "VLLM_LOGGING_COLOR": lambda: os.getenv("VLLM_LOGGING_COLOR", "auto"),
    # Standard unix flag for disabling ANSI color codes
    "NO_COLOR": lambda: os.getenv("NO_COLOR", "0") != "0",
    # De-facto standard flag for forcing ANSI color codes (e.g. non-tty case)
    "FORCE_COLOR": lambda: os.getenv("FORCE_COLOR", "0") != "0",
    # If set, vllm will log stats at this interval in seconds
    # If not set, vllm will log stats every 10 seconds.
    "VLLM_LOG_STATS_INTERVAL": lambda: (
        val
        if (val := float(os.getenv("VLLM_LOG_STATS_INTERVAL", "10."))) > 0.0
        else 10.0
    ),
    # Trace function calls
    # If set to 1, vllm will trace function calls
    # Useful for debugging
    "VLLM_TRACE_FUNCTION": lambda: int(os.getenv("VLLM_TRACE_FUNCTION", "0")),
    # Whether to use the FlashInfer top-k / top-p sampler on CUDA. Enabled
    # by default when the hardware supports it — set to 0 to opt out
    # explicitly, which forces the PyTorch-native (Triton for bs>=8) path.
    "VLLM_USE_FLASHINFER_SAMPLER": lambda: (
        bool(int(os.environ["VLLM_USE_FLASHINFER_SAMPLER"]))
        if "VLLM_USE_FLASHINFER_SAMPLER" in os.environ
        else True
    ),
    # Comma-separated layer counts in pipeline order, one per stage.
    # For example, "5,6,7,4" splits 22 layers across four stages.
    # Counts must be nonnegative and sum to the model's layer count.
    # Ignored when the pipeline parallel size is 1.
    "VLLM_PP_LAYER_PARTITION": lambda: os.getenv("VLLM_PP_LAYER_PARTITION", None),
    # (CPU backend only) CPU key-value cache space.
    # default is None and will be set as 4 GB
    "VLLM_CPU_KVCACHE_SPACE": lambda: (
        int(os.getenv("VLLM_CPU_KVCACHE_SPACE", "0"))
        if "VLLM_CPU_KVCACHE_SPACE" in os.environ
        else None
    ),
    # (CPU backend only) CPU core ids bound by OpenMP threads, e.g., "0-31",
    # "0,1,2", "0-31,33". CPU cores of different ranks are separated by '|'.
    "VLLM_CPU_OMP_THREADS_BIND": lambda: os.getenv("VLLM_CPU_OMP_THREADS_BIND", "auto"),
    # (CPU backend only) CPU cores not used by OMP threads .
    # Those CPU cores will not be used by OMP threads of a rank.
    "VLLM_CPU_NUM_OF_RESERVED_CPU": lambda: (
        int(os.getenv("VLLM_CPU_NUM_OF_RESERVED_CPU", "0"))
        if "VLLM_CPU_NUM_OF_RESERVED_CPU" in os.environ
        else None
    ),
    # (CPU backend only) whether vLLM is running in a CI environment.
    "VLLM_CPU_CI_ENV": lambda: bool(int(os.getenv("VLLM_CPU_CI_ENV", "0"))),
    # (CPU backend only) whether to enable attention spilt KV.
    "VLLM_CPU_ATTN_SPLIT_KV": lambda: bool(
        int(os.getenv("VLLM_CPU_ATTN_SPLIT_KV", "1"))
    ),
    # (Zen CPU backend) eagerly prepack weights into ZenDNN blocked layout
    # at model load time. Eliminates per-inference layout conversion overhead.
    "VLLM_ZENTORCH_WEIGHT_PREPACK": lambda: bool(
        int(os.getenv("VLLM_ZENTORCH_WEIGHT_PREPACK", "1"))
    ),
    # (CPU backend only) whether to use SGLang INT4 W4A8 kernels for AWQ, and on
    # Zen CPUs zentorch DA8W4 kernels for int4, and DA8W8 for grouped int8 MoE.
    "VLLM_CPU_INT4_W4A8": lambda: bool(int(os.getenv("VLLM_CPU_INT4_W4A8", "1"))),
    # Using a flag to control microbatch on XPU device, users on XPU device can
    # decide to disable it when they needed.
    "VLLM_XPU_PP_MICROBATCH": lambda: bool(
        int(os.getenv("VLLM_XPU_PP_MICROBATCH", "1"))
    ),
    # When True, GroupCoordinator constructs its CPU/device subgroups via
    # ``torch.distributed.split_group(backend=...)``
    # and ``init_distributed_environment`` initializes the default PG with
    # mixed ``cpu:gloo,cuda:nccl`` backend + eager ``device_id`` binding.
    "VLLM_DISTRIBUTED_USE_SPLIT_GROUP": lambda: bool(
        int(os.getenv("VLLM_DISTRIBUTED_USE_SPLIT_GROUP", "0"))
    ),
    # Use dedicated multiprocess context for workers.
    # Both spawn and fork work
    "VLLM_WORKER_MULTIPROC_METHOD": env_with_choices(
        "VLLM_WORKER_MULTIPROC_METHOD", "fork", ["spawn", "fork"]
    ),
    # Path to the cache for storing downloaded assets
    "VLLM_ASSETS_CACHE": lambda: os.path.expanduser(
        os.getenv(
            "VLLM_ASSETS_CACHE",
            os.path.join(get_default_cache_root(), "vllm", "assets"),
        )
    ),
    # If the env var is set, we will clean model file in
    # this path $VLLM_ASSETS_CACHE/model_streamer/$model_name
    "VLLM_ASSETS_CACHE_MODEL_CLEAN": lambda: bool(
        int(os.getenv("VLLM_ASSETS_CACHE_MODEL_CLEAN", "0"))
    ),
    # Timeout for fetching images when serving multimodal models
    # Default is 5 seconds
    "VLLM_IMAGE_FETCH_TIMEOUT": lambda: int(os.getenv("VLLM_IMAGE_FETCH_TIMEOUT", "5")),
    # Timeout for fetching videos when serving multimodal models
    # Default is 30 seconds
    "VLLM_VIDEO_FETCH_TIMEOUT": lambda: int(
        os.getenv("VLLM_VIDEO_FETCH_TIMEOUT", "30")
    ),
    # Timeout for fetching audio when serving multimodal models
    # Default is 10 seconds
    "VLLM_AUDIO_FETCH_TIMEOUT": lambda: int(
        os.getenv("VLLM_AUDIO_FETCH_TIMEOUT", "10")
    ),
    # Directory for caching media downloads (images, video, audio fetched
    # from URLs during inference). Empty string disables caching.
    "VLLM_MEDIA_CACHE": lambda: os.getenv("VLLM_MEDIA_CACHE", ""),
    # Maximum cache size in MB. When exceeded, least-recently-used entries
    # are evicted. Default is 5120 (5 GB).
    "VLLM_MEDIA_CACHE_MAX_SIZE_MB": lambda: int(
        os.getenv("VLLM_MEDIA_CACHE_MAX_SIZE_MB", "5120")
    ),
    # Time-to-live in hours for cached media files. Entries older than this
    # are evicted regardless of cache size. Default is 24 hours.
    "VLLM_MEDIA_CACHE_TTL_HOURS": lambda: float(
        os.getenv("VLLM_MEDIA_CACHE_TTL_HOURS", "24")
    ),
    # Maximum number of retries for fetching media (images, audio, video)
    # from URLs. Each retry quadruples the timeout. Default is 3. If the
    # last attempt still fails, the request fails with HTTP 422.
    "VLLM_MEDIA_FETCH_MAX_RETRIES": lambda: int(
        os.getenv("VLLM_MEDIA_FETCH_MAX_RETRIES", "3")
    ),
    # Maximum size in MB for a single remote media download. The limit is
    # enforced while streaming the response body so oversized or infinite
    # responses cannot grow the API server heap without bound. Default is 256.
    "VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB": lambda: int(
        os.getenv("VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB", "256")
    ),
    # Whether to allow HTTP redirects when fetching from media URLs.
    # Default to True
    "VLLM_MEDIA_URL_ALLOW_REDIRECTS": lambda: bool(
        int(os.getenv("VLLM_MEDIA_URL_ALLOW_REDIRECTS", "1"))
    ),
    # Max number of workers for the thread pool handling
    # media bytes loading. Set to 1 to disable parallel processing.
    # Default is 8
    "VLLM_MEDIA_LOADING_THREAD_COUNT": lambda: int(
        os.getenv("VLLM_MEDIA_LOADING_THREAD_COUNT", "8")
    ),
    # Maximum filesize in MB for a single audio file. Enforced on all
    # audio inputs (multimodal chat, speech-to-text uploads, data: URLs,
    # and local file:// paths). Files larger than this will be rejected
    # before decoding. Default is 25 MB.
    "VLLM_MAX_AUDIO_CLIP_FILESIZE_MB": lambda: int(
        os.getenv("VLLM_MAX_AUDIO_CLIP_FILESIZE_MB", "25")
    ),
    # Maximum decoded audio duration in seconds.  Compressed audio files
    # (e.g. OPUS at very low bitrate) can expand into gigabytes of float32
    # PCM.  This limit is enforced *during* decoding so the memory is never
    # allocated.  Default is 600s (10 minutes).
    "VLLM_MAX_AUDIO_DECODE_DURATION_S": lambda: int(
        os.getenv("VLLM_MAX_AUDIO_DECODE_DURATION_S", "600")
    ),
    # Maximum float32 PCM bytes that audio decoding may allocate.
    # Guards against sample-rate forgery where an attacker inflates
    # the header sample rate to bypass the duration guard while the
    # actual frame count still causes a multi-GiB allocation.
    # Default is 256 MiB (sufficient for 600s mono 48 kHz float32).
    "VLLM_MAX_AUDIO_DECODE_BYTES": lambda: int(
        os.getenv("VLLM_MAX_AUDIO_DECODE_BYTES", "268435456")
    ),
    # Maximum bytes a client-supplied embedding payload (`prompt_embeds`,
    # `image_embeds`, `audio_embeds`, `video_embeds`) may allocate once it is
    # densified. A sparse tensor carries its own declared shape, so a payload
    # of a few hundred bytes can expand into hundreds of GiB. The limit is
    # checked before `to_dense()` so the memory is never allocated. Set to 0
    # to disable. Default is 2 GiB, which covers a 128K-token float32
    # embedding at hidden_size 4096.
    "VLLM_MAX_EMBED_DECODE_BYTES": lambda: int(
        os.getenv("VLLM_MAX_EMBED_DECODE_BYTES", "2147483648")
    ),
    # Maximum number of worker threads used for STT preprocessing. The default
    # intentionally caps at 2 because that performed best in profiling.
    # https://github.com/vllm-project/vllm/pull/44612#issuecomment-4662757781
    "VLLM_MAX_AUDIO_PREPROCESS_WORKERS": lambda: int(
        os.getenv(
            "VLLM_MAX_AUDIO_PREPROCESS_WORKERS",
            str(max(1, min(os.cpu_count() or 1, 2))),
        )
    ),
    # Maximum decoded image size in pixels.  Small compressed images can
    # expand into gigabytes of raster memory.  This limit is enforced before
    # decoding so the memory is never allocated.  Default matches PIL's
    # built-in 2x decompression-bomb threshold (~179M pixels, ~680 MB RGB).
    "VLLM_MAX_IMAGE_PIXELS": lambda: int(
        os.getenv("VLLM_MAX_IMAGE_PIXELS", "178956970")
    ),
    # Maximum aggregate decoded bytes across media in one request.
    # The default allows one image at the per-image pixel limit at 4 bytes
    # per pixel. Set to 0 to disable.
    "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES": lambda: int(
        os.getenv("VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", "715827880")
    ),
    # Maximum estimated bytes per prompt in supported media preprocessors.
    # Set to 0 to disable the preprocessing checks.
    "VLLM_MAX_MEDIA_PREPROCESSING_BYTES": lambda: int(
        os.getenv("VLLM_MAX_MEDIA_PREPROCESSING_BYTES", "715827880")
    ),
    "VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB": lambda: int(
        os.getenv("VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB", "256")
    ),
    # Backend for Video IO — selects the frame-sampling algorithm.
    # - "opencv": uniform sampling.
    # - "opencv_dynamic": duration-aware dynamic sampling.
    #
    # Custom backend implementations can be registered
    # via `@VIDEO_LOADER_REGISTRY.register("my_custom_video_loader")` and
    # imported at runtime.
    # If a non-existing backend is used, an AssertionError will be thrown.
    "VLLM_VIDEO_LOADER_BACKEND": lambda: os.getenv(
        "VLLM_VIDEO_LOADER_BACKEND", "opencv"
    ),
    # Media connector implementation.
    # - "http": Default connector that supports fetching media via HTTP.
    #
    # Custom implementations can be registered
    # via `@MEDIA_CONNECTOR_REGISTRY.register("my_custom_media_connector")` and
    # imported at runtime.
    # If a non-existing backend is used, an AssertionError will be thrown.
    "VLLM_MEDIA_CONNECTOR": lambda: os.getenv("VLLM_MEDIA_CONNECTOR", "http"),
    # Path to the XLA persistent cache directory.
    # Only used for XLA devices such as TPUs.
    "VLLM_XLA_CACHE_PATH": lambda: os.path.expanduser(
        os.getenv(
            "VLLM_XLA_CACHE_PATH",
            os.path.join(get_default_cache_root(), "vllm", "xla_cache"),
        )
    ),
    # If set, assert on XLA recompilation after each execution step.
    "VLLM_XLA_CHECK_RECOMPILATION": lambda: bool(
        int(os.getenv("VLLM_XLA_CHECK_RECOMPILATION", "0"))
    ),
    # Enable SPMD mode for TPU backend.
    "VLLM_XLA_USE_SPMD": lambda: bool(int(os.getenv("VLLM_XLA_USE_SPMD", "0"))),
    # Use the single-launch fused FP8 MQA-logits + top-k kernel for the sparse
    # MLA indexer prefill chunks it supports on SM100-family GPUs (see
    # use_fused_mqa_topk / fused_mqa_topk_chunk); other chunks take the dense
    # path. Default: on (set to 0 for the dense path).
    # Role default: K31P_POOL_ROLE=decode
    # defaults to 0 (the dense path for decode-pool prefill / recompute
    # rows); an explicit value always wins; other / unset roles keep 1.
    "VLLM_USE_FUSED_MQA_TOPK": lambda: bool(
        int(
            os.getenv("VLLM_USE_FUSED_MQA_TOPK")
            or (
                "0"
                if os.getenv("K31P_POOL_ROLE", "").strip().lower() == "decode"
                else "1"
            )
        )
    ),
    # Maximum size (in MB) for logits tensor in sparse MLA indexer prefill chunks.
    # Bounds the [M, N] float32 logits tensor to prevent CUDA OOM.
    # Default: 512 MB; 2048 for Kimi K3 P/D prefill engines
    # (vllm/k31_served_defaults.py).
    "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": lambda: int(
        os.getenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "512")
    ),
    # Per-chunk decode logits budget (MiB) for the SM100 sparse indexer;
    # 0 disables decode chunking.
    "VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB": lambda: int(
        os.getenv("VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB", "2048")
    ),
    # KV context length each adaptive-verification profiling request pretends to
    # carry, so the profiled step reads a realistic amount of cache.
    # Raise it for long-context deployments, where step cost is dominated by
    # attention over a much larger KV cache than the default assumes.
    # Clamped to max_model_len - query_len. Default: 8192 tokens
    "VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN": lambda: int(
        os.getenv("VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN", "8192")
    ),
    # Deprecated: use --keep-alive-on-engine-death instead.
    # This environment variable will be removed in v0.36.0.
    # If set, the OpenAI API server will stay alive even after the underlying
    # AsyncLLMEngine errors and stops serving requests
    "VLLM_KEEP_ALIVE_ON_ENGINE_DEATH": lambda: bool(
        int(os.getenv("VLLM_KEEP_ALIVE_ON_ENGINE_DEATH", "0"))
    ),
    # If the env var VLLM_ALLOW_LONG_MAX_MODEL_LEN is set, it allows
    # the user to specify a max sequence length greater than
    # the max length derived from the model's config.json.
    # To enable this, set VLLM_ALLOW_LONG_MAX_MODEL_LEN=1.
    "VLLM_ALLOW_LONG_MAX_MODEL_LEN": lambda: (
        os.environ.get("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "0").strip().lower()
        in ("1", "true")
    ),
    "VLLM_TEST_FORCE_LOAD_FORMAT": lambda: os.getenv(
        "VLLM_TEST_FORCE_LOAD_FORMAT", "dummy"
    ),
    # Queue size for fastsafetensors ParallelLoader pipelined weight
    # loading. Peak load-time VRAM is roughly
    # model_weights + (2 + queue_size) * chunk_size, where a chunk is a
    # shard, or part of one for shards over 5 GiB.
    # Default 0 preserves the non-pipelined memory footprint so this
    # change does not shrink the loadable-model envelope. Set to 1
    # (or higher) to overlap producing the next shard's device buffer
    # with the consumer copying the current shard into model params,
    # at the cost of `queue_size` extra chunk-sized buffers resident
    # at peak during loading.
    "VLLM_FASTSAFETENSORS_QUEUE_SIZE": lambda: int(
        os.getenv("VLLM_FASTSAFETENSORS_QUEUE_SIZE", "0")
    ),
    # Timeout in seconds for keeping HTTP connections alive in API server
    "VLLM_HTTP_TIMEOUT_KEEP_ALIVE": lambda: int(
        os.environ.get("VLLM_HTTP_TIMEOUT_KEEP_ALIVE", "5")
    ),
    # Maximum request body size in bytes accepted by the HTTP API server; 0
    # removes the limit. Only enforced by the Rust frontend; the Python
    # frontend has no limit.
    "VLLM_HTTP_MAX_REQUEST_BODY_SIZE": lambda: int(
        os.environ.get("VLLM_HTTP_MAX_REQUEST_BODY_SIZE", str(32 * 1024 * 1024))
    ),
    # Maximum allowed value for the `n` sampling parameter (number of output
    # sequences per request). Limits resource consumption to prevent
    # denial-of-service via excessively large fan-out. Default: 16384.
    "VLLM_MAX_N_SEQUENCES": lambda: int(
        os.environ.get("VLLM_MAX_N_SEQUENCES", "16384")
    ),
    # Maximum number of prompts allowed in a single /v1/completions request
    # when the prompt field is a list. Prevents unbounded fan-out of engine
    # requests from a single API call. Default: 1024.
    "VLLM_MAX_COMPLETION_PROMPTS": lambda: int(
        os.environ.get("VLLM_MAX_COMPLETION_PROMPTS", "1024")
    ),
    # Maximum number of stop strings allowed in a single request.
    "VLLM_MAX_STOP_STRINGS": lambda: int(os.environ.get("VLLM_MAX_STOP_STRINGS", "4")),
    # Maximum number of stop token IDs allowed in a single request.
    "VLLM_MAX_STOP_TOKEN_IDS": lambda: int(
        os.environ.get("VLLM_MAX_STOP_TOKEN_IDS", "128")
    ),
    # Maximum number of tokens allowed for /tokenize, /detokenize, and
    # /v1/messages/count_tokens requests. Defaults to max(max_model_len * 2, 131072);
    # set <= 0 to disable. The --max-tokenize-tokens CLI flag takes precedence.
    "VLLM_MAX_TOKENIZE_TOKENS": lambda: (
        int(val)
        if (val := os.environ.get("VLLM_MAX_TOKENIZE_TOKENS", "").strip())
        else None
    ),
    # Maximum number of bad-word token sequences generated per request.
    "VLLM_MAX_NUM_BAD_WORDS": lambda: int(
        os.environ.get("VLLM_MAX_NUM_BAD_WORDS", "128")
    ),
    # Maximum total number of bad-word tokens (summed across all bad words)
    # allowed per request. Bounds the per-request GPU buffer width.
    "VLLM_MAX_BAD_WORDS_TOTAL_TOKENS": lambda: int(
        os.environ.get("VLLM_MAX_BAD_WORDS_TOTAL_TOKENS", "1024")
    ),
    # a list of plugin names to load, separated by commas.
    # if this is not set, it means all plugins will be loaded
    # if this is set to an empty string, no plugins will be loaded
    "VLLM_PLUGINS": lambda: (
        None
        if "VLLM_PLUGINS" not in os.environ
        else os.environ["VLLM_PLUGINS"].split(",")
    ),
    # a local directory to look in for unrecognized LoRA adapters.
    # only works if plugins are enabled and
    # VLLM_ALLOW_RUNTIME_LORA_UPDATING is enabled.
    "VLLM_LORA_RESOLVER_CACHE_DIR": lambda: os.getenv(
        "VLLM_LORA_RESOLVER_CACHE_DIR", None
    ),
    # A remote HF repo(s) containing one or more LoRA adapters, which
    # may be downloaded and leveraged as needed. Only works if plugins
    # are enabled and VLLM_ALLOW_RUNTIME_LORA_UPDATING is enabled.
    # Values should be comma separated.
    "VLLM_LORA_RESOLVER_HF_REPO_LIST": lambda: os.getenv(
        "VLLM_LORA_RESOLVER_HF_REPO_LIST", None
    ),
    # If set, vLLM will use Triton implementations of AWQ.
    "VLLM_USE_TRITON_AWQ": lambda: bool(int(os.getenv("VLLM_USE_TRITON_AWQ", "0"))),
    # If set, monkey-patch triton.runtime.autotuner.Autotuner.run to skip
    # benchmarking and select the first valid config (walking past invalid
    # ones). Used to eliminate autotuning variability when measuring kernel
    # performance and applied before running any kernel.
    "VLLM_TRITON_FORCE_FIRST_CONFIG": lambda: (
        os.environ.get("VLLM_TRITON_FORCE_FIRST_CONFIG", "0").strip().lower()
        in ("1", "true")
    ),
    # Maximum compiler threads per worker for registered CUDA Triton JIT warmup.
    # Set to 1 for serial warmup. Does not affect runtime JIT or autotuning.
    "VLLM_TRITON_JIT_WARMUP_NUM_THREADS": lambda: int(
        os.getenv("VLLM_TRITON_JIT_WARMUP_NUM_THREADS", "4")
    ),
    # If set, allow loading or unloading lora adapters in runtime,
    "VLLM_ALLOW_RUNTIME_LORA_UPDATING": lambda: (
        os.environ.get("VLLM_ALLOW_RUNTIME_LORA_UPDATING", "0").strip().lower()
        in ("1", "true")
    ),
    # We assume drivers can report p2p status correctly.
    # If the program hangs when using custom allreduce,
    # potantially caused by a bug in the driver (535 series),
    # if might be helpful to set VLLM_SKIP_P2P_CHECK=0
    # so that vLLM can verify if p2p is actually working.
    # See https://github.com/vllm-project/vllm/blob/a9b15c606fea67a072416ea0ea115261a2756058/vllm/distributed/device_communicators/custom_all_reduce_utils.py#L101-L108 for details. # noqa
    "VLLM_SKIP_P2P_CHECK": lambda: os.getenv("VLLM_SKIP_P2P_CHECK", "1") == "1",
    # How a PP stage sends its intermediate tensors to the next stage (with CUDA
    # copy engines, also the last stage's sampled and draft tokens to the other
    # stages).
    # "copy_engine" uses copy engines instead of NCCL kernels: CUDA copy engines
    # over NVLink, or SDMA engines over xGMI on ROCm gfx950. It needs each PP
    # chain's GPUs directly connected: on one node, or with CUDA across nodes in
    # one multi-node NVLink domain with an IMEX channel. It fails startup
    # without. "auto" uses copy engines when every rank can, and NCCL otherwise;
    # on ROCm it keeps NCCL.
    "VLLM_PP_TRANSPORT": env_with_choices(
        "VLLM_PP_TRANSPORT", "auto", ["auto", "nccl", "copy_engine"]
    ),
    # List of quantization kernels that should be disabled, used for testing
    # and performance comparisons. Currently only affects MPLinearKernel
    # selection
    # (kernels: MacheteLinearKernel, MarlinLinearKernel, HummingLinearKernel)
    "VLLM_DISABLED_KERNELS": lambda: (
        []
        if "VLLM_DISABLED_KERNELS" not in os.environ
        else os.environ["VLLM_DISABLED_KERNELS"].split(",")
    ),
    # Selects hw-agnostic layers for HF transformer backend
    "VLLM_USE_HW_AGNOSTIC": lambda: (
        os.getenv("VLLM_USE_HW_AGNOSTIC", "False").lower() in ("true", "1")
    ),
    "VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE": lambda: bool(
        int(os.getenv("VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE", "1"))
    ),
    # Select the GDN MTP decode implementation. "cuda" uses the fused decode
    # kernel where supported and falls back to "triton" otherwise; setting it
    # explicitly to "cuda" raises when unsupported.
    "VLLM_GDN_DECODE_KERNEL": env_with_choices(
        "VLLM_GDN_DECODE_KERNEL",
        "cuda",
        ["cuda", "triton"],
        case_sensitive=False,
    ),
    # Disable pynccl (using torch.distributed instead)
    "VLLM_DISABLE_PYNCCL": lambda: (
        os.getenv("VLLM_DISABLE_PYNCCL", "False").lower() in ("true", "1")
    ),
    # Optional: enable external Oink custom ops (e.g., Blackwell RMSNorm).
    # Disabled by default.
    "VLLM_USE_OINK_OPS": lambda: (
        os.getenv("VLLM_USE_OINK_OPS", "False").lower() in ("true", "1")
    ),
    # Set to 1 to dequantize MXFP4 weights to BF16 once at load time and run as
    # a BF16 checkpoint (no per-step weight dequant). This improves emulation
    # latency at the cost of additional device memory. Default off.
    "VLLM_MXFP4_EMULATION_DEQUANT_AT_LOAD": lambda: (
        os.getenv("VLLM_MXFP4_EMULATION_DEQUANT_AT_LOAD", "False").lower()
        in ("true", "1")
    ),
    # On hardware without a native MXFP8 kernel (e.g. ROCm gfx942 / MI300), the
    # MXFP8 emulation path dequantizes weights MXFP8->BF16 once at load time and
    # runs as a BF16 checkpoint (no per-step dequant). Set to 0 to fall back to
    # per-step dequant: keeps the 1-byte MXFP8 weights (~half the weight memory)
    # at the cost of dequantizing every forward step (much slower). Default on.
    "VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD": lambda: (
        os.getenv("VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD", "True").lower()
        in ("true", "1")
    ),
    # Minimum tokens per forward for residual sequence parallelism in supported
    # models Default: 1024;
    "VLLM_RESIDUAL_SP_MIN_TOKENS": lambda: int(
        os.getenv("VLLM_RESIDUAL_SP_MIN_TOKENS", "1024")
    ),
    # Disable aiter ops unless specifically enabled.
    # Acts as a parent switch to enable the rest of the other operations.
    "VLLM_ROCM_USE_AITER": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER", "False").lower() in ("true", "1")
    ),
    # Use AITER's CustomAllreduce as the custom-allreduce backend inside vLLM's
    # CudaCommunicator on ROCm. Also enables AITER AG/RS for DP communication.
    "VLLM_ROCM_USE_AITER_CUSTOM_AR": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_CUSTOM_AR", "True").lower() in ("true", "1")
    ),
    # Muse Spark on ROCm: dtype of the TP reduction before the post-expert norm.
    "VLLM_ROCM_MUSE_MOE_REDUCE_DTYPE": lambda: os.getenv(
        "VLLM_ROCM_MUSE_MOE_REDUCE_DTYPE", "fp32"
    ).lower(),
    # Muse Spark on ROCm: online-quantize routed experts ("" or "mxfp4"; first
    # and last layer stay BF16).
    "VLLM_ROCM_MUSE_MOE_ONLINE_QUANT": lambda: os.getenv(
        "VLLM_ROCM_MUSE_MOE_ONLINE_QUANT", ""
    ).lower(),
    # Muse Spark on ROCm with TP + expert parallelism: forwards of at least this
    # many tokens keep the residual stream sharded by token across the TP ranks.
    # Disabled by =0.
    "VLLM_ROCM_MUSE_SP_MIN_TOKENS": lambda: int(
        os.getenv(
            "VLLM_ROCM_MUSE_SP_MIN_TOKENS",
            os.getenv("VLLM_RESIDUAL_SP_MIN_TOKENS", "1024"),
        )
    ),
    # use aiter linear op if aiter ops are enabled
    # The following list of related ops
    # - scaled_mm (per-tensor / rowwise)
    # - use aiter tuned gemms for unquantized gemms
    "VLLM_ROCM_USE_AITER_LINEAR": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_LINEAR", "True").lower() in ("true", "1")
    ),
    "VLLM_ROCM_USE_AITER_LINEAR_HIPBMM": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_LINEAR_HIPBMM", "False").lower() in ("true", "1")
    ),
    # Whether to use aiter moe ops.
    # By default is enabled.
    # ROCm: re-quantize block-FP8 routed experts to MXFP4 at load (half the
    # expert bytes, aiter MXFP4 MoE kernels). _ACT picks the activation dtype:
    # a8w4 (fp8 per-token, FlyDSL interleaved kernels; default), a4w4 (MXFP4
    # activations, FlyDSL separated kernels) or a16w4 (bf16, aiter Triton).
    "VLLM_FP8_MOE_REQUANT": env_with_choices(
        "VLLM_FP8_MOE_REQUANT", "none", ["none", "mxfp4"], case_sensitive=False
    ),
    "VLLM_FP8_MOE_REQUANT_ACT": env_with_choices(
        "VLLM_FP8_MOE_REQUANT_ACT",
        "a8w4",
        ["a8w4", "a4w4", "a16w4"],
        case_sensitive=False,
    ),
    "VLLM_ROCM_USE_AITER_MOE": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_MOE", "True").lower() in ("true", "1")
    ),
    # Activation dtype for the Kimi-K3 SiTU MXFP4 MoE (AITER FlyDSL SiTUv2):
    # auto (= a4w4), a4w4, a8w4 or a16w4. Legacy 1/0 mean a4w4/a16w4.
    "VLLM_ROCM_USE_AITER_MOE_SITUV2": env_with_choices(
        "VLLM_ROCM_USE_AITER_MOE_SITUV2",
        "auto",
        ["auto", "a4w4", "a8w4", "a16w4", "0", "1"],
        case_sensitive=False,
    ),
    # Opt-in switch for a4w4 (FP4 activation) MoE on DeepSeek V4.1, AITER
    # MXFP4 backend. Default is a8w4 (FP8); set to "1" to enable a4w4
    # ("true" is not accepted -- only "0"/"1"). Raises if set for other
    # models.
    "VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4": lambda: maybe_convert_bool(
        os.getenv("VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4")
    ),
    # MoE sorting dispatch policy for AITER fused MoE kernels.
    #   0 = auto (default): single-pass for small batches, multi-pass
    #       for large batches
    #   1 = always single-pass: one kernel launch, no workspace,
    #       may be preferred for low-concurrency decode workloads
    #   2 = always multi-pass: can be faster for MoE-heavy models
    #       (e.g., +2-5% on Qwen3-Next, +1.5% on DeepSeek-V3 at TP4,
    #       see PR #39177 for benchmarks)
    "VLLM_ROCM_AITER_MOE_DISPATCH_POLICY": lambda: int(
        os.getenv("VLLM_ROCM_AITER_MOE_DISPATCH_POLICY", "0")
    ),
    # use aiter rms norm op if aiter ops are enabled.
    "VLLM_ROCM_USE_AITER_RMSNORM": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_RMSNORM", "True").lower() in ("true", "1")
    ),
    # Whether to use aiter mla ops.
    # By default is enabled.
    "VLLM_ROCM_USE_AITER_MLA": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_MLA", "True").lower() in ("true", "1")
    ),
    # Small-head (<16) AITER MLA decode kernel selection. Small head counts
    # (e.g. Kimi-K3: 12 heads/rank at TP8, 6 at TP16) can decode either through
    # the Gluon small-head kernel or through the padded persistent-scheduling
    # (PS) ASM kernel. "auto" (default) keeps Gluon for head counts that divide
    # 16 where a Gluon build exists (gfx950/CDNA4) and otherwise uses the padded
    # PS ASM decode; "gluon" forces the Gluon path wherever a build exists;
    # "asm" forces the padded PS ASM decode. On gfx942/CDNA3 there is no Gluon
    # build, so the ASM path is always used regardless of this setting.
    "VLLM_ROCM_AITER_MLA_ASM_PADDING": env_with_choices(
        "VLLM_ROCM_AITER_MLA_ASM_PADDING",
        "auto",
        ["auto", "gluon", "asm"],
        case_sensitive=False,
    ),
    # Whether to use aiter mha ops.
    # By default is enabled.
    "VLLM_ROCM_USE_AITER_MHA": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_MHA", "True").lower() in ("true", "1")
    ),
    # Whether sparse MLA prefill and decode run on aiter's Triton kernel, which
    # reads the KV cache as stored (bf16 or fp8, paged or flat). Used by the
    # ROCM_AITER_MLA_SPARSE backend (DeepSeek V3.2, GLM-5.x) and DeepSeek
    # V4 / V4.1. gfx950 only. By default is disabled.
    "VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA", "False").lower()
        in ("true", "1")
    ),
    # Run the sparse MLA calls the FlyDSL kernel accepts (bf16 q, fp8_ds_mla
    # cache, no sinks: Kimi-K3.1 DSA) on it instead of Triton; others stay on
    # Triton. gfx950 only. Disabled by default.
    "VLLM_ROCM_USE_AITER_FLYDSL_SPARSE_MLA": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_FLYDSL_SPARSE_MLA", "False").lower()
        in ("true", "1")
    ),
    # Smallest query batch VLLM_ROCM_USE_AITER_FLYDSL_SPARSE_MLA sends to the
    # FlyDSL kernel; smaller ones (decode) stay on Triton, which is faster
    # there. 160 is the measured gfx950 crossover for 2048-key rows, H 8..16.
    "VLLM_ROCM_AITER_FLYDSL_SPARSE_MLA_MIN_TOKENS": lambda: int(
        os.getenv("VLLM_ROCM_AITER_FLYDSL_SPARSE_MLA_MIN_TOKENS", "160")
    ),
    # Context-token workspace budget per iteration in ROCM_AITER_FA chunked
    # extend attention (`extend_forward`). Raising this (e.g. 262144 on
    # 288 GiB MI355X, ~112 MiB workspace) collapses multi-pass 32K KV-gather
    # + merge_attn_states loops on long prefix-cached extends into 1-2 passes.
    # The workspace is allocated when the attention metadata builder is created,
    # after KV cache sizing, so leave room for it in --gpu-memory-utilization.
    "VLLM_ROCM_AITER_FA_CP_TOKENS_PER_ITER": lambda: int(
        os.getenv("VLLM_ROCM_AITER_FA_CP_TOKENS_PER_ITER", str(32 * 1024))
    ),
    # Whether to use aiter rope.
    # By default is disabled.
    "VLLM_ROCM_USE_AITER_TRITON_ROPE": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_TRITON_ROPE", "False").lower() in ("true", "1")
    ),
    # Whether to use aiter triton fp8 bmm kernel for MLA kv_b_proj.
    # By default is disabled: it re-quantizes the projection weights online,
    # regardless of the precision the checkpoint asked for.
    "VLLM_ROCM_USE_AITER_FP8BMM": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_FP8BMM", "False").lower() in ("true", "1")
    ),
    # Whether to use aiter triton fp4 bmm kernel for MLA kv_b_proj.
    # By default is disabled, for the same reason as the fp8 variant above.
    "VLLM_ROCM_USE_AITER_FP4BMM": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_FP4BMM", "False").lower() in ("true", "1")
    ),
    # Use AITER triton unified attention for V1 attention
    "VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION", "False").lower()
        in ("true", "1")
    ),
    # Whether to use aiter fusion shared experts ops.
    # By default is disabled.
    "VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS", "False").lower()
        in ("true", "1")
    ),
    # Whether to use aiter triton kernels for gemm ops.
    # By default is enabled.
    "VLLM_ROCM_USE_AITER_TRITON_GEMM": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_TRITON_GEMM", "True").lower() in ("true", "1")
    ),
    # use rocm skinny gemms
    "VLLM_ROCM_USE_SKINNY_GEMM": lambda: (
        os.getenv("VLLM_ROCM_USE_SKINNY_GEMM", "True").lower() in ("true", "1")
    ),
    # Pad the fp8 weights to 256 bytes for ROCm
    "VLLM_ROCM_FP8_PADDING": lambda: bool(int(os.getenv("VLLM_ROCM_FP8_PADDING", "1"))),
    # Pad the weights for the moe kernel
    "VLLM_ROCM_MOE_PADDING": lambda: bool(int(os.getenv("VLLM_ROCM_MOE_PADDING", "1"))),
    # Whether to use the shuffled kv cache layout
    "VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT": lambda: (
        os.getenv("VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT", "False").lower() in ("true", "1")
    ),
    # Share DP-shared Engram host tables (EngramConfig.dp_shared_memory) as
    # HIP VMM host memory instead of /dev/shm. Disabled by default: on some
    # amdgpu drivers (e.g. 6.16.6) a peer's access to the imported memory
    # keeps it allocated after every process exits (ROCm/rocm-systems#13573).
    "VLLM_ROCM_ENGRAM_HIP_VMM": lambda: (
        os.getenv("VLLM_ROCM_ENGRAM_HIP_VMM", "False").lower() in ("true", "1")
    ),
    # Custom quick allreduce kernel for MI3* cards
    # Choice of quantization level: FP, INT8, INT6, INT4, INT3 or NONE
    # On PCIe-only TP4/TP8 groups, INT6 selects AITER's lossy FlyDSL ring with
    # INT6 reduce-scatter/all-gather codecs. INT4 selects the ring with AITER's
    # default codec pair (INT6 reduce-scatter and INT4 all-gather). Only
    # contiguous, 16-byte-aligned eager BF16 all-reduces of
    # VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB (default 4 MiB) or more use it.
    # Smaller payloads and graph capture use the other backends.
    # Recommended for large models to get allreduce
    "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION": env_with_choices(
        "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION",
        "NONE",
        ["FP", "INT8", "INT6", "INT4", "INT3", "NONE"],
    ),
    # Custom quick allreduce kernel for MI3* cards
    # Due to the lack of the bfloat16 asm instruction, bfloat16
    # kernels are slower than fp16,
    # If environment variable is set to 1, the input is converted to fp16
    "VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16": lambda: (
        os.getenv("VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16", "True").lower()
        in ("true", "1")
    ),
    # Custom quick allreduce kernel for MI3* cards.
    # Controls the maximum allowed number of data bytes(MB) for custom quick
    # allreduce communication.
    # Default: 2048 MB.
    # Data exceeding this size will use either custom allreduce or RCCL
    # communication.
    "VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB": lambda: maybe_convert_int(
        os.environ.get("VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB", None)
    ),
    # Custom quick allreduce kernel for MI3* cards.
    # Controls the minimum allowed number of data bytes(MB) required to use
    # custom quick allreduce communication.
    # If unset, HIP QuickReduce uses its built-in threshold table and the
    # FlyDSL PCIe route uses 4 MiB.
    "VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB": lambda: maybe_convert_int(
        os.environ.get("VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB", None)
    ),
    # Controls the minimum tensor size (KB, where 1 KB = 1024 bytes) required
    # to use the configured QuickReduce codec. Smaller tensors use FP
    # QuickReduce. This does not affect QuickReduce eligibility.
    "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB": lambda: maybe_convert_int(
        os.environ.get("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB", None)
    ),
    # Enable parallel decode top-16 selection for the MiniMax-M3.1 NVFP4
    # indexer on ROCm gfx950 (MI355X). Set to 1 to enable; disabled by default.
    # Uses runtime shape metadata for mixed batches. FP8 indexers (including
    # mono decode) bypass this path. Requires an image containing this kernel;
    # select the recipe's parallel_topk feature or set this variable explicitly.
    "VLLM_ROCM_PARALLEL_INDEX_TOPK": lambda: (
        os.getenv("VLLM_ROCM_PARALLEL_INDEX_TOPK", "0") == "1"
    ),
    # FP8 ViT attention on ROCm with the AITER backend
    # (--mm-encoder-attn-dtype fp8). 128 zero-pads Q/K/V head_dims below 128
    # to 128 and runs AITER's asm FP8 head_dim-128 kernel instead of its CK-tile
    # kernel (validated on gfx950 with head_dim 80 only; gfx942 is unmeasured).
    # 16 (default; empty or 0 also mean 16) pads only to a multiple of 16.
    # Other values are rejected.
    # Opt-in: it only pays off for large images (break-even about 5k patches
    # per single-image pass; 768x1024 is 0.86x vs BF16 on MI350X, 2048x1600
    # 1.72x). Remove it once AITER has a native head_dim-80 asm FP8 kernel.
    "VLLM_ROCM_VIT_FP8_PAD_HEAD_DIM": lambda: (
        int(
            env_with_choices(
                "VLLM_ROCM_VIT_FP8_PAD_HEAD_DIM", "16", ["", "0", "16", "128"]
            )()
            or 16
        )
        or 16
    ),
    # If set, enable multiprocessing in LLM for the V1 code path.
    "VLLM_ENABLE_V1_MULTIPROCESSING": lambda: bool(
        int(os.getenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1"))
    ),
    "VLLM_LOG_BATCHSIZE_INTERVAL": lambda: float(
        os.getenv("VLLM_LOG_BATCHSIZE_INTERVAL", "-1")
    ),
    "VLLM_DISABLE_COMPILE_CACHE": disable_compile_cache,
    # If set to "0", disable LayerName opaque type for layer_name
    # parameters in custom ops.
    "VLLM_USE_LAYERNAME": lambda: bool(int(os.getenv("VLLM_USE_LAYERNAME", "1"))),
    # Which frontend `vllm serve` runs: "1" the Rust frontend binary, "0" the
    # Python API server process(es), and "auto" (the default) the Rust frontend
    # when it can serve the configuration and the Python frontend otherwise,
    # with the choice and its reason logged.
    "VLLM_USE_RUST_FRONTEND": _use_rust_frontend,
    # If set, use the packaged Rust client for `vllm bench serve`.
    "VLLM_USE_RUST_BENCH": lambda: bool(int(os.getenv("VLLM_USE_RUST_BENCH", "0"))),
    # Path to the vllm-rs binary. Defaults to "auto" which discovers the
    # binary installed with the vllm package. Used when VLLM_USE_RUST_FRONTEND is
    # 1 or auto, or VLLM_USE_RUST_BENCH=1.
    "VLLM_RUST_FRONTEND_PATH": lambda: _resolve_rust_cli_path(),
    # If set, vllm will run in development mode, which will enable
    # some additional endpoints for developing and debugging,
    # e.g. `/reset_prefix_cache`, and default `--enable-scale-out` to on
    "VLLM_SERVER_DEV_MODE": lambda: bool(int(os.getenv("VLLM_SERVER_DEV_MODE", "0"))),
    # Controls the maximum number of requests to handle in a
    # single asyncio task when processing per-token outputs in the
    # V1 AsyncLLM interface. It is applicable when handling a high
    # concurrency of streaming requests.
    # Setting this too high can result in a higher variance of
    # inter-message latencies. Setting it too low can negatively impact
    # TTFT and overall throughput.
    "VLLM_V1_OUTPUT_PROC_CHUNK_SIZE": lambda: int(
        os.getenv("VLLM_V1_OUTPUT_PROC_CHUNK_SIZE", "128")
    ),
    # If set, vLLM will disable the MLA attention optimizations.
    "VLLM_MLA_DISABLE": lambda: bool(int(os.getenv("VLLM_MLA_DISABLE", "0"))),
    # Number of GPUs per worker in Ray, if it is set to be a fraction,
    # it allows ray to schedule multiple actors on a single GPU,
    # so that users can colocate other actors on the same GPUs as vLLM.
    "VLLM_RAY_PER_WORKER_GPUS": lambda: float(
        os.getenv("VLLM_RAY_PER_WORKER_GPUS", "1.0")
    ),
    # Bundle indices for Ray, if it is set, it can control precisely
    # which indices are used for the Ray bundle, for every worker.
    # Format: comma-separated list of integers, e.g. "0,1,2,3"
    "VLLM_RAY_BUNDLE_INDICES": lambda: os.getenv("VLLM_RAY_BUNDLE_INDICES", ""),
    # In some system, find_loaded_library() may not work. So we allow users to
    # specify the path through environment variable VLLM_CUDART_SO_PATH.
    "VLLM_CUDART_SO_PATH": lambda: os.getenv("VLLM_CUDART_SO_PATH", None),
    # Rank of the process in the data parallel setting
    "VLLM_DP_RANK": lambda: int(os.getenv("VLLM_DP_RANK", "0")),
    # Rank of the process in the data parallel setting.
    # Defaults to VLLM_DP_RANK when not set.
    "VLLM_DP_RANK_LOCAL": lambda: int(
        os.getenv("VLLM_DP_RANK_LOCAL", sys.modules[__name__].VLLM_DP_RANK)
    ),
    # World size of the data parallel setting
    "VLLM_DP_SIZE": lambda: int(os.getenv("VLLM_DP_SIZE", "1")),
    # IP address of the master node in the data parallel setting
    "VLLM_DP_MASTER_IP": lambda: os.getenv("VLLM_DP_MASTER_IP", "127.0.0.1"),
    # Port of the master node in the data parallel setting
    "VLLM_DP_MASTER_PORT": lambda: int(os.getenv("VLLM_DP_MASTER_PORT", "0")),
    # Randomize inputs during dummy runs when using Data Parallel
    "VLLM_RANDOMIZE_DP_DUMMY_INPUTS": lambda: (
        os.environ.get("VLLM_RANDOMIZE_DP_DUMMY_INPUTS", "0") == "1"
    ),
    # Strategy to pack the data parallel ranks for Ray.
    # Available options:
    # - "fill":
    #   for DP master node, allocate exactly data-parallel-size-local DP ranks,
    #   for non-master nodes, allocate as many DP ranks as can fit;
    # - "strict":
    #   allocate exactly data-parallel-size-local DP ranks to each picked node;
    # - "span":
    #   Should be used only when a single DP rank requires multiple nodes.
    #   allocate one DP rank over as many nodes as required for set world_size;
    # This environment variable is ignored if data-parallel-backend is not Ray.
    "VLLM_RAY_DP_PACK_STRATEGY": lambda: os.getenv(
        "VLLM_RAY_DP_PACK_STRATEGY", "strict"
    ),
    # Optional comma-separated list of node IPs that Ray data-parallel
    # placement groups may use. When set, create_dp_placement_groups only
    # considers these nodes (the DP master node is always included).
    # This environment variable is ignored if data-parallel-backend is not Ray.
    "VLLM_RAY_DP_PLACEMENT_NODE_IPS": lambda: os.getenv(
        "VLLM_RAY_DP_PLACEMENT_NODE_IPS", ""
    ),
    # Comma-separated *additional* prefixes of env vars to copy from the
    # driver to Ray workers.  These are merged with the built-in defaults
    # defined in ``vllm.ray.ray_env`` (VLLM_, etc.).  Example: "MYLIB_,OTHER_"
    "VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY": lambda: os.getenv(
        "VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY", ""
    ),
    # Comma-separated *additional* individual env var names to copy from
    # the driver to Ray workers.  Merged with the built-in defaults
    # defined in ``vllm.ray.ray_env`` (PYTHONHASHSEED).
    # Example: "MY_SECRET,MY_FLAG"
    "VLLM_RAY_EXTRA_ENV_VARS_TO_COPY": lambda: os.getenv(
        "VLLM_RAY_EXTRA_ENV_VARS_TO_COPY", ""
    ),
    # Use model_redirect to redirect the model name to a local folder.
    # `model_redirect` can be a json file mapping the model between
    # repo_id and local folder:
    # {"meta-llama/Llama-3.2-1B": "/tmp/Llama-3.2-1B"}
    # or a space separated values table file:
    # meta-llama/Llama-3.2-1B   /tmp/Llama-3.2-1B
    "VLLM_MODEL_REDIRECT_PATH": lambda: os.environ.get(
        "VLLM_MODEL_REDIRECT_PATH", None
    ),
    # Whether to use atomicAdd reduce in gptq/awq marlin kernel.
    "VLLM_MARLIN_USE_ATOMIC_ADD": lambda: (
        os.environ.get("VLLM_MARLIN_USE_ATOMIC_ADD", "0") == "1"
    ),
    # The online quantization dtype for humming kernel
    "VLLM_HUMMING_ONLINE_QUANT_CONFIG": lambda: maybe_convert_json_str_or_file(
        os.environ.get("VLLM_HUMMING_ONLINE_QUANT_CONFIG", None)
    ),
    # The activation dtype config for humming kernel. Explicit schemas disable
    # fallback unless the config includes "allow_fallback": true.
    "VLLM_HUMMING_INPUT_QUANT_CONFIG": lambda: maybe_convert_json_str_or_file(
        os.environ.get("VLLM_HUMMING_INPUT_QUANT_CONFIG", None)
    ),
    # Whether to use fp16 accumulator mma
    "VLLM_HUMMING_USE_F16_ACCUM": lambda: maybe_convert_bool(
        os.environ.get("VLLM_HUMMING_USE_F16_ACCUM", "0")
    ),
    # Whether to use indexed gemm for humming moe
    # if 1, force use indexed gemm
    # if 0, force use grouped gemm
    # if None, choose better gemm type automatically
    "VLLM_HUMMING_MOE_GEMM_TYPE": lambda: os.environ.get(
        "VLLM_HUMMING_MOE_GEMM_TYPE", None
    ),
    # Whether to use DeepEPLL kernels for NVFP4 quantization and dispatch method
    # only supported on Blackwell GPUs and with
    # https://github.com/deepseek-ai/DeepEP/pull/341
    "VLLM_DEEPEPLL_NVFP4_DISPATCH": lambda: bool(
        int(os.getenv("VLLM_DEEPEPLL_NVFP4_DISPATCH", "0"))
    ),
    # Whether to turn on the outlines cache for V1
    # This cache is unbounded and on disk, so it's not safe to use in
    # an environment with potentially malicious users.
    "VLLM_V1_USE_OUTLINES_CACHE": lambda: (
        os.environ.get("VLLM_V1_USE_OUTLINES_CACHE", "0") == "1"
    ),
    # Whether using Pathways
    "VLLM_TPU_USING_PATHWAYS": lambda: bool(
        "proxy" in os.getenv("JAX_PLATFORMS", "").lower()
    ),
    # Allow use of DeepGemm kernels for fused moe ops.
    "VLLM_USE_DEEP_GEMM": lambda: bool(int(os.getenv("VLLM_USE_DEEP_GEMM", "1"))),
    # Allow use of DeepGemm specifically for MoE fused ops (overrides only MoE).
    "VLLM_MOE_USE_DEEP_GEMM": lambda: bool(
        int(os.getenv("VLLM_MOE_USE_DEEP_GEMM", "1"))
    ),
    # Whether to use E8M0 scaling when DeepGEMM is used on Blackwell GPUs.
    "VLLM_USE_DEEP_GEMM_E8M0": lambda: bool(
        int(os.getenv("VLLM_USE_DEEP_GEMM_E8M0", "1"))
    ),
    # Whether to create TMA-aligned scale tensor when DeepGEMM is used.
    "VLLM_USE_DEEP_GEMM_TMA_ALIGNED_SCALES": lambda: bool(
        int(os.getenv("VLLM_USE_DEEP_GEMM_TMA_ALIGNED_SCALES", "1"))
    ),
    # Opt-in MLA DCP query replication: skip the decode query all-gather.
    "VLLM_DCP_Q_REPLICATE": lambda: bool(int(os.getenv("VLLM_DCP_Q_REPLICATE", "0"))),
    # DeepGemm JITs the kernels on-demand. The warmup attempts to make DeepGemm
    # JIT all the required kernels before model execution so there is no
    # JIT'ing in the hot-path. However, this warmup increases the engine
    # startup time by a couple of minutes.
    # Available options:
    #  - "skip"  : Skip warmup.
    #  - "full"  : Warmup deepgemm by running all possible gemm shapes the
    #   engine could encounter.
    #  - "relax" : Select gemm shapes to run based on some heuristics. The
    #   heuristic aims to have the same effect as running all possible gemm
    #   shapes, but provides no guarantees.
    "VLLM_DEEP_GEMM_WARMUP": env_with_choices(
        "VLLM_DEEP_GEMM_WARMUP",
        "relax",
        [
            "skip",
            "full",
            "relax",
        ],
    ),
    # Whether to use fused grouped_topk used for MoE expert selection.
    "VLLM_USE_FUSED_MOE_GROUPED_TOPK": lambda: bool(
        int(os.getenv("VLLM_USE_FUSED_MOE_GROUPED_TOPK", "1"))
    ),
    # Skip cudagraph/DP padding tokens in the MoE path by forcing their expert
    # ids to -1 so the dispatch and experts drop them. Requires a MoE kernel that
    # treats topk_id == -1 as a skip sentinel. Grouped routers apply it too;
    # on ROCm AITER only with the model's opt-in under DeepEP v2.
    # Under DP, TRT-LLM block-FP8/MXFP8 monolithic MoE then takes vLLM's
    # routing instead of routing from logits; 0 restores the kernel's routing.
    "VLLM_MOE_SKIP_PADDING": lambda: bool(int(os.getenv("VLLM_MOE_SKIP_PADDING", "1"))),
    # DeepSeek-V4.1 on ROCm with the AITER MegaMoE experts: a directory to write
    # each DP rank's routed-expert load into (`expert_counts_dp<rank>.npz`,
    # rewritten every 60 s and at exit), the input of the expert placement
    # planner `python -m vllm.models.deepseek_v41.amd.expert_placement_plan`.
    # Empty: nothing is counted.
    "VLLM_DSV41_EXPERT_COUNTS": lambda: os.getenv("VLLM_DSV41_EXPERT_COUNTS", ""),
    # Step5 SP dense/shared MLPs: opt into TP-sharded weights with AG/RS
    # instead of replicated weights and local-token computation.
    "VLLM_STEP5_SHARD_SP_SHARED_EXPERT": lambda: bool(
        int(os.getenv("VLLM_STEP5_SHARD_SP_SHARED_EXPERT", "0"))
    ),
    # Kimi-K3 only. Under sequence-parallel MoE the dense and shared-expert MLPs
    # are replicated on every rank, so each rank streams the whole weight to
    # serve its own token shard. Shard them across TP instead: the MLP then
    # all-gathers the full token set, computes this rank's partial, and
    # reduce-scatters (which both sums across TP and restores the sequence
    # sharding). Trades weight bandwidth and resident memory for two collectives
    # per layer, so it only wins at low token counts: intended for decode
    # instances in a P/D disaggregated deployment, not for prefill or unified
    # serving.
    "VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT": lambda: bool(
        int(os.getenv("VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT", "0"))
    ),
    # Kimi K3 hybrid decode (TP attention + sequence-parallel MegaMoE layers with a
    # replicated shared expert): run each MoE layer through the DEP MoE schedule
    # (EpMoeLayer) up to its FRONT_MAX tokens per rank.
    "VLLM_KIMI_K3_HYBRID_EP_MOE": lambda: bool(
        int(os.getenv("VLLM_KIMI_K3_HYBRID_EP_MOE", "0"))
    ),
    # Kimi K3 hybrid decode (VLLM_KIMI_K3_HYBRID_EP_MOE) serving wide batches: the
    # DCP query poll beside the indexer (QueryWait, or the BF16 query wire's
    # receiver) runs on 64 CTAs instead of 32, the split query's Q_B and the
    # indexer's wq_b run as one GEMM over a packed weight, and the TP8 x DCP8
    # target-logits gather and the drafter's logits gather serve up to 128 rows on
    # their Lamport mailboxes. The packed GEMM changes the rounding order (same
    # math); the rest moves the same bytes. Default off.
    "VLLM_KIMI_K3_HYBRID_WIDE_DECODE": lambda: bool(
        int(os.getenv("VLLM_KIMI_K3_HYBRID_WIDE_DECODE", "0"))
    ),
    # Role of this engine in a P/D disaggregated deployment: "prefill" or
    # "decode". Keys the role-dependent serving defaults of Kimi K3 P/D
    # deployments (vllm/k31_served_defaults.py). Empty (default): taken from
    # --kv-transfer-config (kv_producer -> prefill, kv_consumer -> decode). Set it
    # when the connectors are kv_both on both sides.
    "VLLM_PD_ROLE": env_with_choices("VLLM_PD_ROLE", "", ["", "prefill", "decode"]),
    # Kimi K3 P/D deployments: before the engine starts, fill in the per-role
    # serving defaults of vllm/k31_served_defaults.py for the role in VLLM_PD_ROLE
    # (or the KV roles). A variable the user sets keeps its value. 0 = off.
    "VLLM_K31_SERVED_DEFAULTS": lambda: (
        os.getenv("VLLM_K31_SERVED_DEFAULTS", "1") == "1"
    ),
    # KV transfers into newly allocated blocks, and pushes out of a finished
    # request's blocks, wait for the GPU work enqueued before the step that handed
    # them over (vllm/distributed/kv_transfer/kv_connector/v1/step_fence.py).
    # 0 = off.
    "VLLM_KV_TRANSFER_STEP_FENCE": lambda: (
        os.getenv("VLLM_KV_TRANSFER_STEP_FENCE", "1") == "1"
    ),
    # Kimi K3 TP8 x DCP8 decode instances that serve a few requests each (P/D
    # decode at 1-11 requests per engine, 5-55 verify rows) and TP16 x DCP16
    # instances that serve one request: turn on the measured low-latency entries
    # of the specialized decode step (DSA attention chain: the tensor-core sparse
    # decode, the DCP8 value spread, top-k digits and local split, the scorer
    # prefetch and tile schedule, 40-row query tiles; KdaSplitB and its
    # token-owned variant (same bits), four-CTA KDA clusters and merged KDA
    # flushes; the o_proj options; MoE front/experts/tail,
    # the TP16 published MoE tails; next-layer prefetch; the TP8 x DCP8
    # target-logits HeadGather), the drafter's fused linears, all-reduce + RMSNorm
    # and (TP16) one-launch Markov draft steps, the one-launch next-step
    # preparation of the GPU model runner and the deferred prompt release after
    # a response ends. TP16 engines also take the TP16 indexer chain, routed
    # experts, MoE tail, fused o_proj and fused sparse attention + DcpValue
    # kernels (K31_TP16_*, vllm/k31_served_defaults.py). An aggregated TP32 x DCP32
    # engine that serves one request (DP = PP = 1, no expert parallelism) also takes
    # the TP32 experts geometry, MoE tail polling, fused o_proj and fused sparse
    # attention forms, the drafter's owner-row embedding and split-K GEMMs, and the
    # device-resident decode step (vllm/k31_served_defaults.py). Each entry keeps
    # its own eligibility checks; other TP/DCP sizes and row counts are unchanged.
    # Some change the reduction order. Validated on GB300 only.
    "VLLM_KIMI_K3_LOW_LATENCY_DECODE": lambda: bool(
        int(os.getenv("VLLM_KIMI_K3_LOW_LATENCY_DECODE", "0"))
    ),
    # Kimi K3 NVFP4 P/D pools that serve many requests at once: set on the prefill
    # and the decode engines (with their role, see VLLM_PD_ROLE) to fill in the
    # settings measured for the pool's shape before the engine starts. Same math as
    # without it, not always the same bits: the FP32 reduction order can differ, and
    # the fused MoE kernel chain keeps the activation inputs in FP32.
    # - Prefill with TP 1, expert parallelism and 4 pipeline stages: the prefill
    #   kernels of K31P_POOL_ROLE=prefill, sharing of the sparse indexer rows
    #   between data-parallel ranks and, with VLLM_PP_LAYER_PARTITION=24,24,23,22,
    #   MoE layers moved to the next pipeline stage.
    # - Decode with TP 1, 32 data-parallel ranks and 5 speculative tokens: KDA,
    #   lm_head, drafter MLP and dense layers split over the ranks of a host, KV
    #   admission by free blocks, and the drafter's window KV outside the KV cache
    #   (the Mooncake store connector must then be kv_consumer, and
    #   max_num_batched_tokens at most 757). With at most 16 active requests per rank
    #   (max_num_active_seqs) also the fused MoE kernel chain, whose weight copy takes
    #   about 45 GiB per GPU from the KV cache.
    # - Hybrid decode (VLLM_KIMI_K3_HYBRID_EP_MOE) with TP 8, DCP 8, 4 data-parallel
    #   ranks and max_num_seqs 32 (5 speculative tokens) or 16 (7): the fused MoE
    #   kernel chain and request-owned sparse attention (26 to 30 GiB per GPU outside
    #   the KV cache).
    # Other shapes are unchanged, with a warning. A variable the user sets keeps its
    # value. The tables are in vllm/k31_served_defaults.py. Validated on GB300 only.
    # Default off.
    "VLLM_KIMI_K3_HIGH_THROUGHPUT": lambda: bool(
        int(os.getenv("VLLM_KIMI_K3_HIGH_THROUGHPUT", "0"))
    ),
    # Kimi K3 specialized decode: verify rows per request (1 + speculative
    # tokens). The per-batch policy tables are indexed by multiples of 5 rows;
    # with 6 (k = 5), rows that only 6-token steps have take the entry of the
    # nearest multiple of 5. Other values remap nothing. Unset: 6 with
    # VLLM_KIMI_K3_LOW_LATENCY_DECODE and k = 5 (vllm/k31_served_defaults.py),
    # else 0 (no remapped rows). A value set here is kept.
    "VLLM_KIMI_K3_VERIFY_ROWS": lambda: int(os.getenv("VLLM_KIMI_K3_VERIFY_ROWS", "0")),
    # Kimi K3 MegaMoE layers, prefill-sized batches: compute the shared expert's
    # gate_up GEMM with its SiTU-and-mul epilogue and the latent down projection
    # in one SM100 GEMM launch (bitwise equal to the stock cuBLAS GEMMs +
    # situ_and_mul at the token counts it serves). On for Kimi K3 P/D prefill
    # engines (vllm/k31_served_defaults.py).
    "VLLM_KIMI_K3_FRONT_SITU_GEMM": lambda: bool(
        int(os.getenv("VLLM_KIMI_K3_FRONT_SITU_GEMM", "0"))
    ),
    # Kimi K3 MegaMoE layers with an MXFP8 shared expert: run its gate_up GEMM,
    # SiTU-and-mul and the down projection's MXFP8 activation quantization as one
    # SM100 GEMM launch (bitwise equal to the stock module; enabled only after an
    # init probe matches it). On for Kimi K3 P/D prefill engines
    # (vllm/k31_served_defaults.py).
    "VLLM_KIMI_K3_PREFILL_SHARED_GU": lambda: bool(
        int(os.getenv("VLLM_KIMI_K3_PREFILL_SHARED_GU", "0"))
    ),
    # Kimi K3 KDA layers with an MXFP8 o_proj: run the gated o_norm and the
    # o_proj's MXFP8 activation quantization as one kernel (bitwise equal to the
    # stock pair; enabled per layer only after a probe matches it). On for Kimi
    # K3 P/D prefill engines (vllm/k31_served_defaults.py).
    "VLLM_KIMI_K3_PREFILL_KDA_NORM_QUANT": lambda: bool(
        int(os.getenv("VLLM_KIMI_K3_PREFILL_KDA_NORM_QUANT", "0"))
    ),
    # Kimi K3 KDA layers on FlashInfer's persistent FP32 prefill route: run the
    # causal conv1d in the MXFP8 in_proj GEMM epilogue on pure-prefill steps of at
    # least 6656 tokens (bitwise equal to the stock in_proj + conv; enabled per
    # layer only after a probe matches it). On for Kimi K3 P/D prefill engines
    # (vllm/k31_served_defaults.py).
    "VLLM_KIMI_K3_PREFILL_KDA_CONV_IN_PROJ": lambda: bool(
        int(os.getenv("VLLM_KIMI_K3_PREFILL_KDA_CONV_IN_PROJ", "0"))
    ),
    # Kimi K3 KDA layers with the FlashKDA prefill backend: run eager prefill
    # through FlashInfer's CuTe DSL KDA prefill kernel, which keeps the FP32
    # recurrent state, instead of FlashKDA. Same recurrence; the outputs and
    # states are not bitwise equal to FlashKDA. Graph capture and checkpoint
    # offsets that are not multiples of 32 keep FlashKDA. On for Kimi K3 P/D
    # prefill engines (vllm/k31_served_defaults.py).
    "VLLM_KIMI_K3_FLASHINFER_FP32_KDA_PREFILL": lambda: bool(
        int(os.getenv("VLLM_KIMI_K3_FLASHINFER_FP32_KDA_PREFILL", "0"))
    ),
    # With VLLM_KIMI_K3_FLASHINFER_FP32_KDA_PREFILL: batches without prefix
    # checkpoints use FlashInfer's persistent KDA prefill kernel, launched with
    # a schedule built from host offsets once per step. 0 keeps the CuTe DSL
    # chunked kernel for every batch.
    "VLLM_KIMI_K3_FLASHINFER_KDA_PERSISTENT": lambda: bool(
        int(os.getenv("VLLM_KIMI_K3_FLASHINFER_KDA_PERSISTENT", "1"))
    ),
    # Kimi K3 only, and unrelated to the MoE flags above. Tap the pre-norm
    # AttnRes mixture, rather than the post-mixture sum, as the auxiliary
    # hidden state handed to a DFlash drafter. This changes the numerics the
    # speculator sees, so it is off by default while the effect is measured.
    "VLLM_KIMI_K3_AUX_ATTN_RES_STREAM": lambda: bool(
        int(os.getenv("VLLM_KIMI_K3_AUX_ATTN_RES_STREAM", "0"))
    ),
    # Use the SM100 BF16 GEMM-AR kernel for eligible Kimi-K3 row-parallel
    # attention projections. All TP ranks must belong to one NVLink domain.
    "VLLM_KIMI_K3_GEMM_AR": lambda: bool(int(os.getenv("VLLM_KIMI_K3_GEMM_AR", "1"))),
    # Kimi K3 specialized decode at DEP (TP1 attention + EP MoE): the BF16
    # projections the DEP step prepares (DSA input projection, q_b / wq_b and
    # o_proj, MoE router and latent down projection) and its MXFP8 linears (KDA
    # in_proj / o_proj, shared expert) run on the engine measured per weight
    # shape and row count: a cluster split-K CuTe DSL GEMM with all of the
    # step's rows in one token tile, cuBLAS / cuBLASLt, or the default kernel.
    # FP32 accumulation throughout; only the split-K summation order differs.
    # 0 keeps the default kernels.
    "VLLM_KIMI_K3_DEP_SPLITK_GEMMS": lambda: bool(
        int(os.getenv("VLLM_KIMI_K3_DEP_SPLITK_GEMMS", "1"))
    ),
    # Kimi K3 specialized decode: TP8 verify steps of 65-112 rows run the full
    # step. Unset: on with VLLM_KIMI_K3_LOW_LATENCY_DECODE, else off; other
    # engines (not TP8, or expert parallel) get 0 (vllm/k31_served_defaults.py).
    "VLLM_KIMI_K3_FULL_STEP_112_ROWS": lambda: maybe_convert_bool(
        os.getenv("VLLM_KIMI_K3_FULL_STEP_112_ROWS")
    ),
    # Kimi K3 specialized decode: the most rows of the TP8 full step that
    # VLLM_KIMI_K3_FULL_STEP_112_ROWS turns on (112 to 128; wider steps run the wide
    # step). Same math; a verify step takes requests x (draft tokens + 1) rows.
    "VLLM_KIMI_K3_FULL_STEP_MAX_ROWS": lambda: int(
        os.getenv("VLLM_KIMI_K3_FULL_STEP_MAX_ROWS", "112")
    ),
    # Kimi K3 specialized decode: the KDA steps that take the fused WS kernel run
    # its prep + scan split (bitwise equal). Unset: on with
    # VLLM_KIMI_K3_HYBRID_EP_MOE or VLLM_KIMI_K3_LOW_LATENCY_DECODE, else off.
    "VLLM_KIMI_K3_KDA_SPLIT_WS": lambda: maybe_convert_bool(
        os.getenv("VLLM_KIMI_K3_KDA_SPLIT_WS")
    ),
    # Kimi K3 specialized decode: the TP8 MoE tail's direct-poll entry reaches 32
    # rows (same output bits). Unset: on with VLLM_KIMI_K3_LOW_LATENCY_DECODE.
    "VLLM_KIMI_K3_TP8_DIRECT_TAIL_32_ROWS": lambda: maybe_convert_bool(
        os.getenv("VLLM_KIMI_K3_TP8_DIRECT_TAIL_32_ROWS")
    ),
    # Kimi K3 TP Markov drafter: the most sampled rows its sharded path serves.
    # Unset: 256 with VLLM_KIMI_K3_HYBRID_EP_MOE, 320 with
    # VLLM_KIMI_K3_LOW_LATENCY_DECODE, else 0 (its built-in cap).
    "VLLM_KIMI_K3_MARKOV_SHARD_ROWS": lambda: maybe_convert_int(
        os.getenv("VLLM_KIMI_K3_MARKOV_SHARD_ROWS")
    ),
    # Kimi K3 specialized decode, TP16 x DCP16 with four sequences and k = 7
    # (capture sizes 8, 16, 24, 32): the 16, 24 and 32 row verify steps run the
    # fused sparse attention and the indexer chain (score, select, histogram merge)
    # of the 8 row step and the early-released experts, at any KV page size and with
    # an FP32 KDA conv cache; so does the 24 row step of four sequences at k = 5
    # (capture sizes 6, 12, 18, 24). Their experts prefetch the next layer's
    # attention weights into L2 and deal the second projection's tiles between the
    # first's, TP16 two-shot all-reduces and logits gathers load several fragments
    # per poll, the logits of up to 32 rows skip NCCL, the KDA state flush stages
    # each page in shared memory, and one CTA per request (not one for all) gathers
    # each Markov draft step's votes. Default off.
    "VLLM_KIMI_K3_TP16_WIDE_VERIFY": lambda: bool(
        int(os.getenv("VLLM_KIMI_K3_TP16_WIDE_VERIFY", "0"))
    ),
    # Kimi K3 P/D engine pool role: "prefill", "decode" or "agg" (read stripped
    # and lower-cased). Sets the defaults of the K31_PF_* flags,
    # VLLM_K31_IDX_SCHED and VLLM_K31_PF_TOPK32 (prefill) and of
    # VLLM_USE_FUSED_MQA_TOPK (decode); an explicit value always wins.
    # VLLM_K31_P_SPEC0 needs "prefill". Independent of VLLM_PD_ROLE. Default:
    # empty (no role defaults).
    "K31P_POOL_ROLE": _k31_pool_role,
    # Kimi K3 prefill flags below: "1" = on, any other non-empty value = off,
    # unset or empty = on only for K31P_POOL_ROLE=prefill.
    # K31_PF_GU: shown in the pool-role startup log only; nothing else reads it.
    "K31_PF_GU": _k31_prefill_pool_flag("K31_PF_GU"),
    # K31_PF_GNQ: shown in that log. Separately, with K31_MKDEP_R2D=1 any value
    # other than empty or "0" keeps the full KDA o_proj weights resident.
    "K31_PF_GNQ": _k31_prefill_pool_flag("K31_PF_GNQ"),
    # K31_PF_ATTNRES: the AttnRes kernel also writes the MXFP8 quantization of
    # its output; each variant is used only after a bitwise check against the
    # unfused pair. Needs the compiled op.
    "K31_PF_ATTNRES": _k31_prefill_pool_flag("K31_PF_ATTNRES"),
    # K31_PF_RTOPK: MegaMoE router top-k through a dedicated kernel for FP32
    # router logits above a row threshold.
    "K31_PF_RTOPK": _k31_prefill_pool_flag("K31_PF_RTOPK"),
    # K31_PF_QABS: MLA query absorption, FP8 quantization and head padding of
    # prefill rows in one kernel.
    "K31_PF_QABS": _k31_prefill_pool_flag("K31_PF_QABS"),
    # K31_PF_STAGE: prefill-row launch shape of the NVFP4 MegaMoE input staging
    # kernel.
    "K31_PF_STAGE": _k31_prefill_pool_flag("K31_PF_STAGE"),
    # Kimi K3 sparse indexer prefill: cost-balanced DeepGEMM schedule for the
    # dense logits calls where the MX-scale MQA logits kernel runs. Same values
    # and default as the K31_PF_* flags.
    "VLLM_K31_IDX_SCHED": _k31_prefill_pool_flag("VLLM_K31_IDX_SCHED"),
    # Kimi K3 sparse indexer prefill: top-k of FP32 logits. "gvr2" = FlashInfer
    # gvr_2 (same top-k sets; ties at the k-th score may resolve differently),
    # any other value = the configured backend. Unset or empty: "gvr2" for
    # K31P_POOL_ROLE=prefill, else "per_row".
    "VLLM_K31_PF_TOPK32": lambda: (
        os.getenv("VLLM_K31_PF_TOPK32")
        or ("gvr2" if _k31_pool_role() == "prefill" else "per_row")
    ),
    # Mooncake store connector: GiB of free GPU memory each worker mounts as an
    # extra store segment once the engine is ready, or "auto" (free memory
    # minus K31P_GPUSEG_GUARD_GIB minus 1 GiB). Read stripped and lower-cased;
    # unset, empty, "0", "off" or "none" = off (default).
    "K31P_GPUSEG_GIB": lambda: (os.getenv("K31P_GPUSEG_GIB") or "").strip().lower(),
    # Free GPU memory in GiB left after mounting that segment. Default: 4.
    "K31P_GPUSEG_GUARD_GIB": _with_fallback(
        lambda: float(os.getenv("K31P_GPUSEG_GUARD_GIB", "4") or 4)
    ),
    # Fused DSA indexer (MQA + top-k) kernel: candidate slots per query row, 6
    # bytes each. A row with more candidates sends its 8-row block to an exact
    # rescan on one CTA (~10 ms on long contexts), which stalls the rank. 16384
    # avoids it when a batch puts > 512K keys in one call, for 805 MB instead of
    # 403 MB of transient memory per 8192 rows. The kept top-k is exact either
    # way. A multiple of 8 in [2048, 65536]. Default: 8192.
    "VLLM_K31_FUSED_TOPK_CAP": lambda: int(
        os.getenv("VLLM_K31_FUSED_TOPK_CAP", "8192")
    ),
    # Kimi K3 data-parallel prefill: score the sparse indexer rows of the
    # deepest prefill requests on less-loaded DP ranks of the same group (same
    # top-k sets; ties at the k-th score may order differently). Format
    # <mode>[:<max_donors>[:<min_rows>[:<min_keys>]]]: mode "1" = on, "2" = on
    # with dummy-batch ranks helping too, anything else = off; defaults 4, 128
    # and 65536. Default: "0".
    "VLLM_K31_IDX_RS": lambda: os.getenv("VLLM_K31_IDX_RS", "0"),
    # With VLLM_K31_IDX_RS: a helper rank scores donated and own rows in one
    # call. 0 = never (default), 1 = always, N > 1 = when it receives at least
    # N rows. Non-integers count as 0.
    "VLLM_K31_IDX_RS_DXM": _with_fallback(
        lambda: max(0, int(os.getenv("VLLM_K31_IDX_RS_DXM", "0"))), 0
    ),
    # Kimi K3 with pipeline parallelism: comma list of <layer>[:<stage>]. Each
    # layer must be the last layer of a non-final stage; its MoE half then runs
    # on the next stage while its attention and KV stay. Unset or empty = off
    # (default); an invalid list fails at model init.
    "VLLM_K31_PP_MOE_SPILL": lambda: os.getenv("VLLM_K31_PP_MOE_SPILL"),
    # Kimi K3 prefill engine with speculative decoding and a KV connector
    # (K31P_POOL_ROLE=prefill): allocate no per-draft-token Mamba / KDA state
    # blocks; the engine then never schedules draft tokens. "1" = on; default
    # off.
    "VLLM_K31_P_SPEC0": lambda: os.getenv("VLLM_K31_P_SPEC0") == "1",
    # Kimi K3 DEP decode with K31_MKDEP_R2D=1: fuse the node row exchanges into
    # the KDA AttnRes kernels. "1" = both exchanges, "pub" / "mbx" = one of
    # them, "1c" / "pubc" = "1" / "pub" with a counter wait; anything else =
    # off. Default: "0".
    "K31_DECK2_R2DX": lambda: os.getenv("K31_DECK2_R2DX", "0"),
    # Kimi K3 DEP decode: the largest row count whose latent-down GEMM epilogue
    # also writes the NVFP4 MegaMoE input. Default: 96.
    "K31_DEPFRONT_FR3_MAX": _with_fallback(
        lambda: int(os.getenv("K31_DEPFRONT_FR3_MAX", "96") or 96)
    ),
    # Kimi K3 DEP decode: shard the replicated non-MoE BF16 weights of the
    # K31_D_NODE_TP4_FAMS families over the DEP ranks of a node. "free" = the
    # full weights are released after a build check (more KV room); any other
    # value except empty or "0" = the shards are added next to them. Same math;
    # the reduction order differs. Default: "0" (off); the Kimi K3 serving
    # defaults set "free" (with K31_D_NODE_TP4_FAMS "mla,l0") on DEP decode
    # pools of 48 or more data-parallel ranks with max_num_seqs <= 8.
    "K31_D_NODE_TP4": lambda: os.getenv("K31_D_NODE_TP4", "0"),
    # Comma list of K31_D_NODE_TP4 families: "mla" (DSA layer input and output
    # projections), "l0" (the layer-0 dense MLP), and for BF16 weights (MXFP4
    # checkpoint) "kdao" (every KDA layer's o_proj, column-parallel) and "se"
    # (every DEP MoE layer's shared expert, see K31_D_NODE_TP4_SE). Default:
    # "mla,l0".
    "K31_D_NODE_TP4_FAMS": lambda: {
        f.strip()
        for f in os.getenv("K31_D_NODE_TP4_FAMS", "mla,l0").split(",")
        if f.strip()
    },
    # K31_D_NODE_TP4 family "se": the shared expert's gate_up is split by columns
    # over the node. "c1" = each row's activations go back to its owner, which
    # runs the unsharded down projection (same math; bitwise when the gate_up
    # GEMM matches, checked at build); "c2" = the down projection is split too
    # and summed by a node reduce-scatter (same math, the reduction order
    # differs). Any value other than "c2" = "c1" (default).
    "K31_D_NODE_TP4_SE": lambda: os.getenv("K31_D_NODE_TP4_SE", "c1"),
    # GEMM of the K31_D_NODE_TP4 "se" gate_up shard: "proj" = the DEP split-K
    # projection kernel; any other value = cuBLAS. Default: "mm".
    "K31_D_NODE_TP4_SE_GEMM": lambda: os.getenv("K31_D_NODE_TP4_SE_GEMM", "mm"),
    # Kimi K3 DEP decode of a P/D decode instance: also split a BF16 KDA in_proj
    # (MXFP4 checkpoint) by columns over the DEP ranks of a node, as the MXFP8
    # node path does, and free the full weight (more KV room). Each element
    # keeps its K order (checked at build). "1" = on; default off.
    "K31_KDA_NODE_TP_BF16": lambda: os.getenv("K31_KDA_NODE_TP_BF16", "0") == "1",
    # Shard GEMM of K31_KDA_NODE_TP_BF16: "auto" = the DEP split-K projection
    # kernel up to 160 node rows, the K7 GEMM (split 1) up to 256, cuBLAS above;
    # "k7" = the K7 GEMM up to 256 rows, cuBLAS above; any other value = cuBLAS.
    # Default: "auto".
    "K31_KDA_NODE_TP_BF16_GEMM": lambda: os.getenv("K31_KDA_NODE_TP_BF16_GEMM", "auto"),
    # Kimi K3 decode K7 GEMM with split-K: reuse the operand pipeline stages for
    # the split-K reduction (deeper pipeline). "1" = on; default off.
    "K31_K7_ALIAS": lambda: os.getenv("K31_K7_ALIAS", "0") == "1",
    # Kimi K3 P/D decode with DEP: on full verify steps, run each KDA layer
    # tensor-parallel over the DEP ranks of a node with the request state in a
    # node-shared region; by default the per-rank KDA o_proj weights are then
    # released. "1" = on; "probe" = a timing-only mode with invalid outputs,
    # never for serving; anything else = off. Same math; the reduction order
    # differs. Default: "0".
    "K31_MKDEP_R2D": lambda: os.getenv("K31_MKDEP_R2D", "0"),
    # Row capacity of the K31_MKDEP_R2D path. Default: 120.
    "K31_MKDEP_R2D_ROWS": _with_fallback(
        lambda: int(os.getenv("K31_MKDEP_R2D_ROWS", "120") or 120)
    ),
    # Requests per node member in the K31_MKDEP_R2D row exchange: a power of two
    # >= 16 that covers the path's requests per member (checked at startup).
    # Default: 32.
    "K31_R2D_NMAX": _with_fallback(lambda: int(os.getenv("K31_R2D_NMAX", "32") or 32)),
    # With K31_MKDEP_R2D=1 and align-mode Mamba prefix caching: return the KDA
    # state blocks of requests whose state lives in the node region to the
    # scheduler (more KV room). Any value other than empty or "0" = on; default
    # off.
    "K31_R2D_KFREE": lambda: os.getenv("K31_R2D_KFREE", "0") not in ("", "0"),
    # Scratch blocks the scheduler reserves for K31_R2D_KFREE rows, capped at
    # the request slots. Unset, empty, not an integer or < 1: one per request
    # slot (default).
    "K31_R2D_KFREE_SCRATCH": _k31_kfree_scratch,
    # With K31_MKDEP_R2D=1: the KDA state scan skips the requests that only pad a
    # step, and the KDA input (up to 256 node rows) and output (up to 512)
    # projections use the GEMM tiles that are fastest within the layer. Same bits.
    # "1" = on; default off.
    "K31_R2D_KDA_FAST": lambda: os.getenv("K31_R2D_KDA_FAST", "0") == "1",
    # Kimi K3 decode, K=7: run the deferred KDA verify step on the split-scan
    # kernels instead of the single-kernel form when the convolution state is FP32.
    # Same math; the FP32 summation order differs. "1" = DEP and hybrid decode,
    # "0" = neither; unset (default) = DEP decode only.
    "K31_KDA_PS_Q8": lambda: os.getenv("K31_KDA_PS_Q8", ""),
    # Kimi K3 hybrid decode (TP8, DCP8) with 24, 48 (K=5) or 32 (K=5, K=7) requests per
    # DP group: run the KDA layers on the overlapped MXFP8 projections, with the TP8
    # reduction inside the post-attention residual. Same bits. K=7 needs
    # K31_KDA_PS_Q8=1.
    # Ignored with a warning if the build's TP8 residual kernels stop at 128 rows.
    # "1" = on; default off.
    "K31_HYB_KDA_B32": lambda: os.getenv("K31_HYB_KDA_B32", "0") == "1",
    # Kimi K3 NVFP4 hybrid decode at EP32 (TP 8, DCP 8, data-parallel size 4): let the
    # full-batch paths of VLLM_K31_HYB_GENPHASE and K31_HYB_KDA_B32 and the compact
    # draft logits also take max_num_seqs 8, 12 and 16 (K=5) or 8 and 12 (K=7).
    # "1" = on; default off.
    "VLLM_K31_HYB_SMALL_SEATS": lambda: (
        os.getenv("VLLM_K31_HYB_SMALL_SEATS", "0") == "1"
    ),
    # Kimi K3 last PP rank: run the BF16 lm_head on the persistent K7 GEMM core
    # (weight re-laid out in place). "1" = on; default off.
    "K31_PK7_LMHEAD": lambda: os.getenv("K31_PK7_LMHEAD", "0") == "1",
    # Kimi K3 P/D decode: keep each running request's drafter sliding-window KV
    # in a ring of this many tokens instead of pool blocks (more KV room). 0,
    # unset or not an integer = off (default).
    "VLLM_K31_SWA_RING": _with_fallback(
        lambda: max(0, int(os.getenv("VLLM_K31_SWA_RING", "0") or 0)), 0
    ),
    # Kimi K3 P/D decode scheduler: fraction of the KV pool kept free when
    # admitting waiting requests and starting async KV loads (as the watermark,
    # except that an admission needing no new block is not held back). 0 = off
    # (default); non-numbers count as 0.
    "VLLM_K31_ADMIT_HEADROOM": _with_fallback(
        lambda: float(os.getenv("VLLM_K31_ADMIT_HEADROOM", "") or 0.0), 0.0
    ),
    # Steps a running decode request that cannot get a KV block waits before
    # the scheduler preempts (new admissions are held meanwhile). "inf" /
    # "unbounded" = wait until a block frees up, preempting only when no
    # running request can progress. 0 (default) = preempt at once.
    "VLLM_K31_PREEMPT_GRACE": _k31_preempt_grace,
    # Preemption victim: "min_ctx" = the running request with the fewest
    # computed tokens; any other value = the newest request (default).
    "VLLM_K31_PREEMPT_VICTIM": lambda: os.getenv("VLLM_K31_PREEMPT_VICTIM", ""),
    # Data-parallel engine choice for new requests (Python and Rust front ends):
    # "mix[:<wr>:<land>[:<bs>[:<size_ref>[:<cap>]]]]" scores engines by KV
    # blocks in use, pending admissions and routing load; "count", "lr", "off",
    # "0", unset or an invalid value = the count policy (default).
    "VLLM_K31_DP_LB": lambda: (
        os.getenv("VLLM_K31_DP_LB")
        if (os.getenv("VLLM_K31_DP_LB") or "").strip()
        else None
    ),
    # Front-end KV admission gate: send a request to an engine only if its KV
    # pool keeps this many blocks free after the admission, else hold it at the
    # front end. Unset or 0 = off (default).
    "VLLM_K31_DP_LB_GATE": _with_fallback(
        lambda: int((os.getenv("VLLM_K31_DP_LB_GATE") or "").strip() or 0) or None
    ),
    # Engine side of VLLM_K31_DP_LB_GATE: report the ids of newly allocated
    # waiting requests in the scheduler stats (needs stats). "1" = on; default
    # off.
    "VLLM_K31_DGATE_ACK": lambda: os.getenv("VLLM_K31_DGATE_ACK", "") == "1",
    # Kimi K3 DEP decode (P/D decode role, drafter TP 1, no pipeline
    # parallelism): split the DSpark drafter's MLP weights over groups of this
    # many data-parallel ranks, 4 (the ranks of one host) or 8 (two hosts of one
    # NVLink domain), inside the drafter's full CUDA graphs; each member then
    # exchanges rows with its group instead of reading the whole MLP. Same math
    # as a tensor-parallel MLP: the down projection's partial sums are added in
    # FP32 in a fixed order and rounded once. A failed startup check against the
    # replicated MLP and an FP32 reference, an unsupported layout or any other
    # group size keeps the replicated MLP on every rank. The shards are added
    # next to the full weights. 0, unset or not an integer = off.
    # Default: 0; the Kimi K3 serving defaults set 4 on DEP decode pools of 48
    # or more data-parallel ranks.
    "K31_DRF_NODE_SHARD": _with_fallback(
        lambda: int(os.getenv("K31_DRF_NODE_SHARD", "0") or 0), 0
    ),
    # Largest row count per group member that takes the K31_DRF_NODE_SHARD
    # path; wider drafter steps use the replicated MLP. An integer; outside
    # [1, 128] the replicated MLP is kept. Default: 24.
    "K31_DRF_NODE_SHARD_CAP": _with_fallback(
        lambda: int(os.getenv("K31_DRF_NODE_SHARD_CAP", "24"))
    ),
    # Kimi K3 DEP decode (P/D decode role, attention TP 1): split the lm_head by
    # vocabulary over the data-parallel ranks of one host (2, 4 or 8). The ranks
    # exchange their hidden states, each computes its share of the logits with
    # the K31_PK7_LMHEAD kernel (required), and every row's logits return to its
    # owner. The logits equal those of the replicated lm_head bit for bit,
    # except that an exact zero can change sign. An unsupported layout keeps the
    # replicated lm_head on every rank. "1" enables it. Default: "0".
    "K31_LMHEAD_TP4": lambda: os.getenv("K31_LMHEAD_TP4", "0") == "1",
    # Largest logit row count per rank that takes the K31_LMHEAD_TP4 path; wider
    # steps use the replicated lm_head. Row count times ranks per host must be
    # at most 512. Default: 96.
    "K31_LMHEAD_TP4_CAP": lambda: int(os.getenv("K31_LMHEAD_TP4_CAP", "96")),
    # Kimi K3 specialized decode at TP32: also run the verify steps wider than
    # the 8-row prepared step through the stock layer loop with each attention
    # layer's input projection and core specialized (MoE stock). "1" = on;
    # default off (those steps run fully stock).
    "K31_TP32_WIDE": lambda: os.getenv("K31_TP32_WIDE", "0") == "1",
    # Kimi K3 specialized decode at DCP32 with K31_TP16_INDEXER: the indexer's
    # score, top-k select and exchange merge path also serves 16- and 32-row
    # verify steps (2 or 4 requests of 8 query rows, see K31_TP32_WIDE), not
    # only 8-row ones. "1" = on; default off.
    "K31_TP32_TOPK16": lambda: os.getenv("K31_TP32_TOPK16", "0") == "1",
    # Kimi K3 hybrid decode (VLLM_KIMI_K3_HYBRID_EP_MOE): build the dense (non-MoE)
    # MLP layers TP-sharded instead of replicated under sequence parallelism. The
    # hybrid decode step then all-reduces their partial outputs over the TP group
    # once per layer, and stock sequence-parallel steps all-gather and
    # reduce-scatter around them. Each rank reads and holds 1/TP of the weights.
    # The all-reduce changes the summation order of the down projection (same
    # math). "0" keeps the replicated MLP. Default: on.
    "K31_HYB_DENSE0_TP": lambda: os.getenv("K31_HYB_DENSE0_TP", "1") == "1",
    # Kimi K3 hybrid decode at TP8: the DSA layers' BF16 o_proj, its TP all-reduce
    # and the post-attention AttnRes run as one fused o-projection (the producer
    # pushes each rank's BF16 partial into its peers' symmetric-memory mailbox, the
    # consumer sums the ranks in FP32, rounds once to BF16 and applies AttnRes).
    # Same math as the separate kernels (another summation order). "0" = the
    # separate kernels. Default: on, up to K31_HYB_OPROJ_ROWS rows.
    "K31_HYB_OPROJ_FUSED": lambda: os.getenv("K31_HYB_OPROJ_FUSED", "1") == "1",
    # With K31_HYB_OPROJ_FUSED: the KDA layers whose o_proj is BF16 take the
    # fused o-projection too (MXFP8 o_proj layers keep the separate kernels).
    # Same math. "1" = on; default off.
    "K31_HYB_OPROJ_KDA": lambda: os.getenv("K31_HYB_OPROJ_KDA", "0") == "1",
    # With K31_HYB_OPROJ_FUSED: the most rows (verify tokens of a DP group) of a
    # fused o-projection step, at most 112. Rows above 64 use the two-shot
    # all-reduce (each rank sums its own columns and multicasts them). Wider
    # steps keep the separate kernels. Default: 64.
    "K31_HYB_OPROJ_ROWS": _with_fallback(
        lambda: max(0, min(int(os.getenv("K31_HYB_OPROJ_ROWS", "64")), 112)), 64
    ),
    # Kimi K3 hybrid decode (VLLM_KIMI_K3_HYBRID_EP_MOE): the MoE layers' shared
    # expert runs TP-sharded over the TP group and joins the routed output in one
    # TP all-reduce, instead of a replicated shared expert and an all-gather.
    # Same math (another summation order). "0" = the stock sequence. Default: on.
    "VLLM_K31_HYB_TPMOE": lambda: os.getenv("VLLM_K31_HYB_TPMOE", "1") == "1",
    # With VLLM_K31_HYB_TPMOE: the shared expert runs on a side stream beside the
    # routed experts. Same results. Default: on.
    "VLLM_K31_HYB_TPMOE_SIDE": lambda: os.getenv("VLLM_K31_HYB_TPMOE_SIDE", "1") == "1",
    # With VLLM_K31_HYB_TPMOE: the router and the latent down projection of a
    # rank's rows run on the split-K GEMM kernels. Same math. Default: on.
    "VLLM_K31_HYB_TPMOE_SK": lambda: os.getenv("VLLM_K31_HYB_TPMOE_SK", "1") == "1",
    # With VLLM_K31_HYB_TPMOE: also slice a shared expert that the checkpoint
    # stores as MXFP8 (nvidia/Kimi-K3.1-Pro-NVFP4). The precision stays the
    # checkpoint's. Default: on.
    "VLLM_K31_HYB_TPMOE_MX": lambda: os.getenv("VLLM_K31_HYB_TPMOE_MX", "1") == "1",
    # With VLLM_K31_HYB_TPMOE: split the latent down and up projections over the
    # TP group's rows instead of repeating them on every rank. Same math. Needs a
    # MegaMoE build with the folded dispatch and combine. Default: on.
    "VLLM_K31_HYB_FOLD": lambda: os.getenv("VLLM_K31_HYB_FOLD", "1") == "1",
    # Kimi K3 NVFP4 hybrid decode (TP 8, DCP 8, data-parallel size 4, 6 or 8,
    # static expert placement, K=7 with max_num_seqs 8, 16, 24 or 32, or K=5 with
    # max_num_seqs 24, 32, 40, 48 or 64): run routing, expert exchange, the experts,
    # the reduction and the latent RMSNorm of the full-batch graph as one fused CuTe
    # DSL kernel chain, next to the shared expert. Same math as the MegaMoE path
    # (SiTU with tanh(x) = 2*sigmoid(2x)-1, NVFP4 activations). Keeps a second,
    # re-tiled copy of the expert weights. An unsupported layout keeps the MegaMoE
    # path on every rank. Default: off.
    "VLLM_K31_HYB_GENPHASE": lambda: os.getenv("VLLM_K31_HYB_GENPHASE", "0") == "1",
    # Kimi K3 hybrid decode with TP = DCP and the FP8 FlashInfer MLA cache: one GPU
    # of the group runs all 96 heads of a request's sparse attention over a copy of
    # its cache, instead of every GPU 1/TP of the heads over 1/TP of the tokens.
    # Same math; one softmax over all selected keys replaces the per-shard merge,
    # and the indexer logits follow indexer_logits_dtype. The value is the GiB each
    # GPU reserves for the copies outside the KV cache (17 KB per token over the 24
    # sparse layers). A step whose requests need more keeps the stock split and the
    # copies catch up later. The full blocks a KV transfer brought are copied beside
    # the running step. Default: 0 (off).
    "VLLM_K31_MLA_REQ_OWNER": lambda: int(os.getenv("VLLM_K31_MLA_REQ_OWNER", "0")),
    # With VLLM_K31_MLA_REQ_OWNER: when the GPUs of a group hold uneven context lengths,
    # a request that a KV transfer brought moves to another GPU, one at a time. Its
    # blocks are copied beside a few steps. For up to 32 requests a DP group: more even
    # out by themselves. Bitwise the same results. Default: off.
    "VLLM_K31_MLA_REQ_MOVE": lambda: os.getenv("VLLM_K31_MLA_REQ_MOVE", "0") == "1",
    # With VLLM_K31_MLA_REQ_OWNER (24 to 48 requests a DP group): the sparse attention
    # top-k of a token whose context is longer than 32K tokens runs on two to four SMs
    # instead of one, and the gate projection and the writes to the engine's cache start
    # after the indexer's scores instead of beside them. DEP decode over FP32 logits
    # splits its top-k alike, which short contexts pay for. Bitwise the same results.
    # Default: off.
    "VLLM_K31_DSA_SPLIT_SELECT": lambda: (
        os.getenv("VLLM_K31_DSA_SPLIT_SELECT", "0") == "1"
    ),
    # The fused MoE kernel chain under dynamic (async) EPLB without redundant experts:
    # its kernels read the EPLB expert map and record the expert load, and each commit
    # refills the moved experts of the re-tiled weight copy. Default: off (the chain
    # then needs a static placement).
    "VLLM_K31_GENPHASE_EPLB": lambda: os.getenv("VLLM_K31_GENPHASE_EPLB", "0") == "1",
    # Kimi K3 NVFP4 decode with TP 1 and 32 data-parallel ranks, async EPLB without
    # redundant experts: the CUDA graph steps of up to 96 tokens per rank run the MoE
    # layers on the fused kernel chain of VLLM_K31_HYB_GENPHASE, up to 48 tokens with
    # the shared expert split over the 4 ranks of a node (BF16 partial sums). Same math
    # as MegaMoE but not the same bits: the experts' gate and up values enter the
    # activation in FP32, where MegaMoE first rounds them to BF16. Keeps a second,
    # re-tiled copy of the expert weights: about 45 GiB per GPU less KV cache, so leave
    # it off where ranks hold 12 or more long requests. An unsupported deployment keeps
    # the MegaMoE path on every rank. Default: off.
    "VLLM_K31_DEP_GENPHASE": lambda: os.getenv("VLLM_K31_DEP_GENPHASE", "0") == "1",
    # MXFP8 linear layers take the CTA tactic measured for their decode batch
    # instead of the FlashInfer default. Scheduling only, bitwise the same.
    # _HYB adds the tactics of the hybrid decode's TP8 slices. Default: on under
    # VLLM_KIMI_K3_HYBRID_EP_MOE and on DEP decode pools, else off.
    "K31_MXFP8_TACTICS": lambda: (
        os.getenv("K31_MXFP8_TACTICS", os.getenv("VLLM_KIMI_K3_HYBRID_EP_MOE", "0"))
        == "1"
    ),
    "K31_MXFP8_TACTICS_HYB": lambda: (
        os.getenv("K31_MXFP8_TACTICS_HYB", os.getenv("VLLM_KIMI_K3_HYBRID_EP_MOE", "0"))
        == "1"
    ),
    # MXFP8 activation quantization of decode rows in one kernel with the same
    # arithmetic as FlashInfer's. Bitwise the same. Default: as K31_MXFP8_TACTICS.
    "K31_MXFP8_FASTQ": lambda: (
        os.getenv("K31_MXFP8_FASTQ", os.getenv("VLLM_KIMI_K3_HYBRID_EP_MOE", "0"))
        == "1"
    ),
    # DeepGEMM NVFP4 MegaMoE: token rows per M tile. Unset: DeepGEMM picks it per
    # launch from this rank's mean tokens per expert, except DEP decode pools (128).
    # Set one value on every rank when expert load differs between ranks. Bitwise
    # the same (row results do not depend on the M tiling).
    "DG_NVFP4_MOE_BLOCK_M": lambda: (
        int(os.environ["DG_NVFP4_MOE_BLOCK_M"])
        if os.getenv("DG_NVFP4_MOE_BLOCK_M")
        else None
    ),
    # With --load-format fastsafetensors and an expert-parallel weight filter or
    # a pipeline stage: each rank reads only its own tensors with InstantTensor
    # (io_uring, no collective) instead of fastsafetensors' broadcast of every
    # file to every rank. The same tensors reach the same weight loaders. Needs
    # the instanttensor package and a filesystem that serves io_uring reads;
    # some shared filesystems fail them with EIO, which aborts the load. "1" =
    # on; default off (the broadcast load).
    "VLLM_K31_FST_LOCAL_READ": lambda: os.getenv("VLLM_K31_FST_LOCAL_READ") == "1",
    # Kimi K3 DSpark drafter (TP > 1) decode paths below. Unset, the first five
    # are on with VLLM_KIMI_K3_LOW_LATENCY_DECODE and K31_S31FC, K31_S31MK,
    # K31_S31DG, K31_S31AR and K31_DRF_ATTN also with VLLM_KIMI_K3_HYBRID_EP_MOE;
    # any value other than empty or "0" turns one on, empty or "0" off.
    # K31_S31FC: the context projection is column-parallel with its output
    # gathered (each rank reads 1/TP of the weight). Same math.
    "K31_S31FC": _k31_drafter_switch(
        "K31_S31FC", "VLLM_KIMI_K3_LOW_LATENCY_DECODE", "VLLM_KIMI_K3_HYBRID_EP_MOE"
    ),
    # K31_S31MK: the sequential Markov draft sampling runs vocabulary-sharded
    # (each rank selects over its own vocabulary range, then one exchange of
    # the per-rank maxima per draft step). Same math.
    "K31_S31MK": _k31_drafter_switch(
        "K31_S31MK", "VLLM_KIMI_K3_LOW_LATENCY_DECODE", "VLLM_KIMI_K3_HYBRID_EP_MOE"
    ),
    # K31_S31DG: the draft layers' BF16 linears run on the drafter decode GEMM
    # (split-K up to 32 rows, FP32 accumulation, one BF16 rounding; cuBLAS
    # above). Same math, another summation order. Unquantized drafters only.
    "K31_S31DG": _k31_drafter_switch(
        "K31_S31DG", "VLLM_KIMI_K3_LOW_LATENCY_DECODE", "VLLM_KIMI_K3_HYBRID_EP_MOE"
    ),
    # K31_S31AR: each draft-layer all-reduce runs fused with the RMSNorm after
    # it (BF16 partials summed in FP32 in rank order, one rounding), for
    # 1 < TP <= K31_S31AR_MAXTP (default 8). Same math, another summation
    # order.
    "K31_S31AR": _k31_drafter_switch(
        "K31_S31AR", "VLLM_KIMI_K3_LOW_LATENCY_DECODE", "VLLM_KIMI_K3_HYBRID_EP_MOE"
    ),
    # K31_DRF_ACT: the draft layers' gate_up projection applies SiLU-and-mul in
    # its epilogue. Bitwise equal. K31_DRF_NORM implies it.
    "K31_DRF_ACT": _k31_drafter_switch(
        "K31_DRF_ACT", "VLLM_KIMI_K3_LOW_LATENCY_DECODE"
    ),
    # K31_DRF_NORM: the draft layers' residual adds and RMSNorms move into the
    # projections around them (norm weights folded into the next GEMM). Not
    # bitwise equal, and it lowers the draft acceptance: keep it off. Default:
    # off.
    "K31_DRF_NORM": lambda: os.getenv("K31_DRF_NORM", "0") not in ("", "0"),
    # K31_DRF_ATTN: each draft layer's attention block (q/k RMSNorm, RoPE, K/V
    # cache write, paged sliding-window attention) runs as one launch. The
    # attention merges its splits in another order than FA4 (same math, not
    # bitwise equal); the K/V cache rows match the stock path except, rarely,
    # one BF16 ulp of a K element. Steps it does not serve take the stock
    # path. The Kimi K3 serving defaults also set "1" on DEP decode pools of 48
    # or more data-parallel ranks with max_num_seqs <= 8.
    "K31_DRF_ATTN": _k31_drafter_switch(
        "K31_DRF_ATTN", "VLLM_KIMI_K3_LOW_LATENCY_DECODE", "VLLM_KIMI_K3_HYBRID_EP_MOE"
    ),
    # K31_DRF_OWNER_EMB: the draft embedding and first RMSNorm as a multicast of
    # each token's row from the rank that owns it, instead of the
    # vocab-parallel all-reduce of one row with zeros. Bitwise equal. "1" = on;
    # default off; the Kimi K3 serving defaults set "1" on an aggregated
    # TP32 x DCP32 low-latency engine with max_num_seqs 1.
    "K31_DRF_OWNER_EMB": lambda: os.getenv("K31_DRF_OWNER_EMB", "0") == "1",
    # DFlash / DSpark speculators (any model). Empty or "0" turns these off.
    # K31_DFLASH_PREP1: a drafter with several KV cache groups prepares its
    # inputs for all groups in one launch instead of one per group. Bitwise
    # equal. Default: on.
    "K31_DFLASH_PREP1": lambda: os.getenv("K31_DFLASH_PREP1", "1") not in ("", "0"),
    # K31_DUMMY_DRAFT_INERT: a dummy batch (a data-parallel rank with no work)
    # writes no draft-logits rows, so it cannot overwrite those of the live
    # requests whose state slots its rows name. Default: on.
    "K31_DUMMY_DRAFT_INERT": lambda: (
        os.getenv("K31_DUMMY_DRAFT_INERT", "1").strip() not in ("", "0")
    ),
    # K31_SE2: the drafter's context step runs on a side stream from the end of
    # the target's lm_head (beside the logits gather and verification) instead
    # of in the drafter's graph after verification; at data parallelism > 1
    # only with K31_DRF_CTX_EARLY. Same kernels and inputs. "0" (or a
    # non-integer) = off; default on.
    "K31_SE2": _with_fallback(
        lambda: min(1, max(0, int(os.getenv("K31_SE2", "1") or 0))) == 1, False
    ),
    # K31_PCTX: with K31_SE2 and K31_DRS, also capture the context step of prefill
    # rows as CUDA graphs (row buckets K31_PCTX_BUCKETS, default
    # "256,512,1024,2048").
    # Same kernels. Default: on.
    "K31_PCTX": lambda: os.getenv("K31_PCTX", "1") not in ("", "0"),
    # K31_DRF_CTX_EARLY: with K31_SE2, fork the context step at the end of the
    # target's CUDA graph (before the verify lm_head), also at data parallelism
    # > 1, where it otherwise runs on the main stream before the draft graph.
    # Same graph and inputs; only the fork point moves. Default: off; the Kimi
    # K3 serving defaults set "1" where they set K31_DRF_ATTN.
    "K31_DRF_CTX_EARLY": lambda: (
        os.getenv("K31_DRF_CTX_EARLY", "0").strip() not in ("", "0")
    ),
    # K31_DRF_CTX_LMHEAD_FIRST: with K31_DRF_CTX_EARLY, on steps whose verify
    # lm_head runs over the ranks of one host (K31_LMHEAD_TP4), fork the drafter's
    # context step when that lm_head has its input instead of before it. The
    # lm_head then takes its processors first and the context step the rest. Same
    # graph and inputs; only the fork point moves. "1" enables it. Default: "0".
    "K31_DRF_CTX_LMHEAD_FIRST": lambda: (
        os.getenv("K31_DRF_CTX_LMHEAD_FIRST", "0") == "1"
    ),
    # K31_STEP_PREP_OVERLAP: with DSpark drafting in FULL CUDA graphs at data
    # parallelism > 1, run the next step's input and metadata preparation on a
    # side stream beside the drafter's lm_head and sampling. It starts when the
    # draft layers have read the buffers both share; the launches that touch the
    # new draft tokens stay on the main stream. "1" enables it. Default: "0".
    "K31_STEP_PREP_OVERLAP": lambda: (
        os.getenv("K31_STEP_PREP_OVERLAP", "0") == "1"
    ),
    # K31_DRF_NODE_MARKOV: with K31_LMHEAD_TP4, the DSpark drafter's FULL graphs keep
    # the draft logits on each data-parallel rank's vocabulary shard: every rank of a
    # host runs the Markov steps on its shard for all the host's requests, and stores
    # the final logits into the owner's cache. Same tokens and logits as the
    # replicated steps. "1" enables it. Default: "0".
    "K31_DRF_NODE_MARKOV": lambda: (
        os.getenv("K31_DRF_NODE_MARKOV", "0") == "1"
    ),
    # K31_KFREE_COPY_TILES: with K31_R2D_KFREE, the programs that share one KDA
    # temporal state's block copy. The states of nearly every request then live
    # outside the pool and skip the copy, so 1 saves launching thousands of empty
    # programs a step. Default: "16", as without K31_R2D_KFREE.
    "K31_KFREE_COPY_TILES": lambda: int(os.getenv("K31_KFREE_COPY_TILES", "16")),
    # Kimi K3 NVFP4 MegaMoE: size each layer's symmetric buffer for its maximum
    # tokens per rank instead of DeepGEMM's count rounded up to a multiple of
    # every candidate block size. The routed-activation ring shrinks and the
    # memory goes to the KV cache; the kernels run unchanged. "1" = on; default
    # off; the Kimi K3 serving defaults set "1" on DEP decode pools.
    "VLLM_K31_MM_EXACT_TOKENS": lambda: (
        os.getenv("VLLM_K31_MM_EXACT_TOKENS", "0") == "1"
    ),
    # Kimi K3 TP8 x DCP8 decode (12 local DSA query heads): send the DSA query
    # to the DCP peers in FP8 instead of BF16, so no receiver-side conversion
    # runs. FlashInfer gets the same FP8 operand bits at half the wire bytes.
    # Default on; "0" sends BF16. Other TP/DCP shapes ignore it.
    "VLLM_K31_DSA_FP8_QWIRE": lambda: os.getenv("VLLM_K31_DSA_FP8_QWIRE", "1") == "1",
    # MLA fp8-query MQA path (FlashInfer sparse MLA on trtllm-gen, no DCP):
    # build the padded fp8 query in one kernel instead of a RoPE copy, the
    # static fp8 quant and a head-padding copy. Bitwise identical. Off by
    # default; on for Kimi K3 P/D prefill engines (vllm/k31_served_defaults.py).
    "VLLM_MLA_FUSED_Q_QUANT_PAD": lambda: bool(
        int(os.getenv("VLLM_MLA_FUSED_Q_QUANT_PAD", "0"))
    ),
    # MLA output gate (Kimi-K3 g_proj): apply `attn_out * gate.sigmoid()` in
    # one kernel instead of two. Bitwise identical. Off by default; on for
    # Kimi K3 P/D prefill engines (vllm/k31_served_defaults.py).
    "VLLM_MLA_FUSED_OUTPUT_GATE": lambda: bool(
        int(os.getenv("VLLM_MLA_FUSED_OUTPUT_GATE", "0"))
    ),
    # With the fused fp8 query (as VLLM_MLA_FUSED_Q_QUANT_PAD, which it
    # implies), also absorb the NoPE query (the W_UK_T bmm) in the same kernel.
    # Bitwise identical. Off by default; on for Kimi K3 P/D prefill engines
    # (vllm/k31_served_defaults.py).
    "VLLM_MLA_FUSED_Q_ABSORB": lambda: bool(
        int(os.getenv("VLLM_MLA_FUSED_Q_ABSORB", "0"))
    ),
    # Scheduler: when a step still has token budget after the WAITING pass, give
    # it to RUNNING prefill chunks that the (adaptive) long-prefill threshold
    # cut. Only chunk boundaries move; off by default while it is measured.
    "VLLM_LONG_PREFILL_FILL_BUDGET": lambda: bool(
        int(os.getenv("VLLM_LONG_PREFILL_FILL_BUDGET", "0"))
    ),
    # Scheduler: `<short_tokens>[:<reserve_fraction>]` admits WAITING requests
    # with at most <short_tokens> uncached prefill tokens first and has long
    # RUNNING prefill chunks leave them up to <reserve_fraction> (default 0.5)
    # of the step budget; see vllm/v1/core/sched/short_prefill_first.py. Empty
    # (the default) keeps FCFS admission. Implies VLLM_LONG_PREFILL_FILL_BUDGET.
    # A WAITING request that has waited 120 s goes ahead of the short ones, so
    # a long prompt is delayed by at most that bound rather than starved.
    "VLLM_SHORT_PREFILL_FIRST": lambda: os.getenv("VLLM_SHORT_PREFILL_FIRST", ""),
    # Fuse eligible sequence-parallel row-parallel projections with their TP
    # reduce-scatter using the SM100 BF16/MXFP8 GEMM-RS kernel (Kimi-K3
    # attention/shared-expert projections, DeepSeek-V4.1 ``wo_b``, Ergo
    # attention ``wo``). All TP ranks must belong to one NVLink domain.
    "VLLM_ENABLE_GEMM_RS": lambda: bool(int(os.getenv("VLLM_ENABLE_GEMM_RS", "0"))),
    # Allow use of FlashInfer FP8 block-scale GEMM for linear layers.
    # This uses TensorRT-LLM kernels and requires SM90+ (Hopper).
    "VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER": lambda: bool(
        int(os.getenv("VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER", "1"))
    ),
    # Force b12x FP4 MoE to use BF16 activations.
    "VLLM_B12X_MOE_FP4_FORCE_A16": lambda: bool(
        int(os.getenv("VLLM_B12X_MOE_FP4_FORCE_A16", "0"))
    ),
    # Forbid kernels that run a different activation quantization than the
    # checkpoint or quantization config requests (e.g. Marlin running FP8 W8A8
    # layers as W8A16). Otherwise such fallbacks are allowed with a warning.
    "VLLM_STRICT_QUANT_SCHEME": lambda: bool(
        int(os.getenv("VLLM_STRICT_QUANT_SCHEME", "0"))
    ),
    # Allow use of FlashInfer MxInt4 MoE kernels for fused moe ops.
    "VLLM_USE_FLASHINFER_MOE_INT4": lambda: bool(
        int(os.getenv("VLLM_USE_FLASHINFER_MOE_INT4", "0"))
    ),
    # Split Rubin NVFP4 MoE across locality domains. Requires cuda-bindings >= 13.4,
    # a PyTorch build with torch.cuda.execute_on_streams, and FlashInfer with
    # locality-domain MoE support (see vllm/distributed/localization.py).
    "VLLM_USE_LOCALITY_DOMAINS": lambda: bool(
        int(os.getenv("VLLM_USE_LOCALITY_DOMAINS", "0"))
    ),
    # Give each compute partition an equal share of all SMs, allowing remote SMs.
    "VLLM_MOE_LOCALIZE_BACKFILL": lambda: bool(
        int(os.getenv("VLLM_MOE_LOCALIZE_BACKFILL", "0"))
    ),
    # FlashInfer CuteDSL NVFP4 MoE only: with locality domains, overlap the
    # output memset with FC1 on an auxiliary stream.
    "VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_MEMSET_OVERLAP": lambda: bool(
        int(os.getenv("VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_MEMSET_OVERLAP", "1"))
    ),
    # FlashInfer CuteDSL NVFP4 MoE only: with locality domains, release the
    # full-width weight storage after sharding, disabling the full-width
    # fallback. EPLB uses the registered shards instead of the originals.
    "VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_FREE_FULL_WEIGHTS": lambda: bool(
        int(os.getenv("VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_FREE_FULL_WEIGHTS", "0"))
    ),
    # Control the cache sized used by the xgrammar compiler. The default
    # of 512 MB should be enough for roughly 1000 JSON schemas.
    # It can be changed with this variable if needed for some reason.
    "VLLM_XGRAMMAR_CACHE_MB": lambda: int(os.getenv("VLLM_XGRAMMAR_CACHE_MB", "512")),
    # Maximum time in seconds allowed for regex compilation in structured
    # output backends (xgrammar, outlines). Prevents ReDoS attacks where
    # adversarial patterns cause exponential DFA state-space explosion.
    # Set to 0 to disable the timeout (not recommended in production).
    "VLLM_REGEX_COMPILATION_TIMEOUT_S": lambda: int(
        os.getenv("VLLM_REGEX_COMPILATION_TIMEOUT_S", "5")
    ),
    # Control the threshold for msgspec to use 'zero copy' for
    # serialization/deserialization of tensors. Tensors below
    # this limit will be encoded into the msgpack buffer, and
    # tensors above will instead be sent via a separate message.
    # While the sending side still actually copies the tensor
    # in all cases, on the receiving side, tensors above this
    # limit will actually be zero-copy decoded. The unit is bytes.
    "VLLM_MSGPACK_ZERO_COPY_THRESHOLD": lambda: int(
        os.getenv("VLLM_MSGPACK_ZERO_COPY_THRESHOLD", "256")
    ),
    # If set, allow insecure serialization using pickle.
    # This is useful for environments where it is deemed safe to use the
    # insecure method and it is needed for some reason.
    "VLLM_ALLOW_INSECURE_SERIALIZATION": lambda: bool(
        int(os.getenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "0"))
    ),
    # Temporary: skip adding random suffix to internal request IDs. May be
    # needed for KV connectors that match request IDs across instances.
    "VLLM_DISABLE_REQUEST_ID_RANDOMIZATION": lambda: bool(
        int(os.getenv("VLLM_DISABLE_REQUEST_ID_RANDOMIZATION", "0"))
    ),
    # IP address used for NIXL handshake between remote agents.
    "VLLM_NIXL_SIDE_CHANNEL_HOST": lambda: os.getenv(
        "VLLM_NIXL_SIDE_CHANNEL_HOST", "localhost"
    ),
    # Port used for NIXL handshake between remote agents.
    "VLLM_NIXL_SIDE_CHANNEL_PORT": lambda: int(
        os.getenv("VLLM_NIXL_SIDE_CHANNEL_PORT", "5600")
    ),
    # Address the P2P KV-offload control socket binds to. Defaults to
    # ``localhost`` (loopback only); must be set to the node IP for
    # cross-host P2P so remote peers can reach the socket.
    "VLLM_P2P_SIDE_CHANNEL_HOST": lambda: os.getenv(
        "VLLM_P2P_SIDE_CHANNEL_HOST", "localhost"
    ),
    # Port the P2P KV-offload control socket binds to.
    "VLLM_P2P_SIDE_CHANNEL_PORT": lambda: int(
        os.getenv("VLLM_P2P_SIDE_CHANNEL_PORT", "5710")
    ),
    # Maximum number of concurrent P2P peer sessions. Limits ZMQ socket
    # consumption to prevent denial-of-service via unbounded peer
    # creation from client-supplied kv_transfer_params. Default: 128.
    "VLLM_P2P_MAX_PEERS": lambda: int(os.getenv("VLLM_P2P_MAX_PEERS", "128")),
    # Seconds to wait for a P2P peer handshake to complete (connected
    # but not yet ready). Sessions exceeding this deadline are reaped.
    # Prevents never-responding peers from accumulating indefinitely.
    "VLLM_P2P_HANDSHAKE_TIMEOUT_S": lambda: int(
        os.getenv("VLLM_P2P_HANDSHAKE_TIMEOUT_S", "30")
    ),
    # Seconds a P2P session may remain idle (no pending work, no
    # messages) before it is eligible for eviction. Idle eviction runs
    # only when remaining peer slots are within 8 of VLLM_P2P_MAX_PEERS.
    # Default: 300. Set to 0 to disable.
    "VLLM_P2P_IDLE_TIMEOUT_S": lambda: int(os.getenv("VLLM_P2P_IDLE_TIMEOUT_S", "300")),
    # Seconds a P2P WRITE may stay in progress before the source treats its
    # peer as faulted: no new WRITEs to it, and the session is torn down.
    # The stalled transfer and its pins are held until it stops. Default:
    # 20. Set to 0 to disable.
    "VLLM_P2P_TRANSFER_STALL_TIMEOUT_S": lambda: float(
        os.getenv("VLLM_P2P_TRANSFER_STALL_TIMEOUT_S", "20")
    ),
    # Optional EC control address override; otherwise use get_ip().
    "VLLM_EC_SIDE_CHANNEL_HOST": lambda: os.getenv("VLLM_EC_SIDE_CHANNEL_HOST", ""),
    # EC control base port plus DP index. Zero requests an OS-assigned port.
    "VLLM_EC_SIDE_CHANNEL_PORT": lambda: int(
        os.getenv("VLLM_EC_SIDE_CHANNEL_PORT", "0")
    ),
    # Per-request timeout (seconds) when a prefiller worker registers with
    # the Mooncake bootstrap server.
    "VLLM_MOONCAKE_CONNECTOR_TIMEOUT": lambda: float(
        os.getenv("VLLM_MOONCAKE_CONNECTOR_TIMEOUT", "30.0")
    ),
    # Port used for Mooncake handshake between remote agents.
    "VLLM_MOONCAKE_BOOTSTRAP_PORT": lambda: int(
        os.getenv("VLLM_MOONCAKE_BOOTSTRAP_PORT", "8998")
    ),
    # Log per-batch memory/disk tier breakdown on external GETs.
    "VLLM_MOONCAKE_STORE_TIER_LOG": lambda: (
        os.getenv("VLLM_MOONCAKE_STORE_TIER_LOG", "False").lower() in ("true", "1")
    ),
    # Probe prefix-lookup keys without a read lease and lease only the keys the
    # hit loads. Requires Mooncake >= 0.3.14.
    "VLLM_MOONCAKE_STORE_SELECTIVE_LEASE": lambda: (
        os.getenv("VLLM_MOONCAKE_STORE_SELECTIVE_LEASE", "False").lower()
        in ("true", "1")
    ),
    # Remove a partial-tail key that a request loaded once the request stores
    # its own, longer tail. Each multi-turn prompt then keeps one tail in the
    # store instead of one per turn.
    "VLLM_MOONCAKE_STORE_DROP_CONSUMED_TAILS": lambda: (
        os.getenv("VLLM_MOONCAKE_STORE_DROP_CONSUMED_TAILS", "False").lower()
        in ("true", "1")
    ),
    # Seconds to wait before removing a superseded tail key. Keep it above the
    # Mooncake master's KV lease TTL so readers that leased the key finish first.
    "VLLM_MOONCAKE_TAIL_GC_DELAY_S": lambda: float(
        os.getenv("VLLM_MOONCAKE_TAIL_GC_DELAY_S", "65")
    ),
    # With VLLM_MOONCAKE_STORE_DROP_CONSUMED_TAILS, keep the tail a request
    # loaded and remove the older tails stored along its prompt instead, so a
    # prompt that branches back one turn still hits.
    "VLLM_MOONCAKE_STORE_KEEP_LOADED_TAIL": lambda: (
        os.getenv("VLLM_MOONCAKE_STORE_KEEP_LOADED_TAIL", "False").lower()
        in ("true", "1")
    ),
    # Kimi K3 MegaMoE decode, NVFP4 routed experts: run the dispatch head of a
    # launch as its own early kernel (K31_M1), with the route stage of the input
    # staging inside it (K31_M1C). "1" = on. Unset: on with
    # VLLM_KIMI_K3_HYBRID_EP_MOE; K31_M1 also on for DEP decode engines
    # (vllm/k31_served_defaults.py); else off.
    "K31_M1": lambda: os.getenv("K31_M1"),
    "K31_M1C": lambda: os.getenv("K31_M1C"),
    # Kimi K3 DEP decode (TP1 attention, experts sharded over the data-parallel
    # ranks), on there by default (vllm/k31_served_defaults.py), else off.
    # K31_NVFP4_DEPMOE: prepared MoE step for NVFP4 routed experts with an MXFP8
    # shared expert. K31_DEPMOE_F3 and K31_F3: fuse the shared expert's SiTU with
    # the down projection's MXFP8 quantization, as a CuTe DSL and as a CUDA
    # kernel; each is used only after a bitwise probe. "1" = on.
    "K31_NVFP4_DEPMOE": lambda: os.getenv("K31_NVFP4_DEPMOE"),
    "K31_DEPMOE_F3": lambda: os.getenv("K31_DEPMOE_F3"),
    "K31_F3": lambda: os.getenv("K31_F3"),
    # With K31_NVFP4_DEPMOE: run the shared expert on its own CUDA stream of this
    # priority (negative = higher). Default: -2 for DEP decode engines, else unset
    # (the default side stream).
    "K31_DEPMOE_SIDE_PRIO": lambda: os.getenv("K31_DEPMOE_SIDE_PRIO"),
    # Kimi K3 TP16 x DCP16 low-latency decode: the TP16 indexer chain, routed
    # experts (needs K31_TP16_TAIL), MoE tail, fused o_proj and fused sparse
    # attention kernels. "0" or empty = off, else on. Default: on for TP16 engines
    # with VLLM_KIMI_K3_LOW_LATENCY_DECODE (vllm/k31_served_defaults.py).
    "K31_TP16_INDEXER": lambda: os.getenv("K31_TP16_INDEXER"),
    "K31_TP16_EXPERTS": lambda: os.getenv("K31_TP16_EXPERTS"),
    "K31_TP16_TAIL": lambda: os.getenv("K31_TP16_TAIL"),
    "K31_TP16_OPROJ": lambda: os.getenv("K31_TP16_OPROJ"),
    "K31_TP16_SPARSE_DCP": lambda: os.getenv("K31_TP16_SPARSE_DCP"),
    # Kimi K3 P/D engines, both roles (the store keys must match; on there by
    # default, vllm/k31_served_defaults.py). VLLM_K31_STORE_BIN_SPLIT: store a value
    # as two keys, the largest size the Mooncake allocator holds without rounding
    # plus the remainder: "1" or "all", or a comma list of "attention" and "mamba";
    # unset or "0" = off. VLLM_K31_STORE_KDA_SPLIT_LAYERS: one key per this many
    # layers of a KDA group state (default there: 2); 0 = one key per group.
    # VLLM_K31_LOOKUP_HIER: "1" = look a prefix up in up to four small rounds
    # instead of one key per hash unit; the hits are the same.
    "VLLM_K31_STORE_BIN_SPLIT": lambda: os.getenv("VLLM_K31_STORE_BIN_SPLIT"),
    "VLLM_K31_STORE_KDA_SPLIT_LAYERS": lambda: os.getenv(
        "VLLM_K31_STORE_KDA_SPLIT_LAYERS"
    ),
    "VLLM_K31_LOOKUP_HIER": lambda: os.getenv("VLLM_K31_LOOKUP_HIER"),
    # Scheduler, for early store loads: look at no more than this many requests that
    # wait for a load per loads-only pass, and let the short-prefill reserve count
    # those requests too. "0" or unset = no limit, not counted. Default: 64 for Kimi
    # K3 prefill engines (vllm/k31_served_defaults.py).
    "VLLM_K31_STORE_EARLY_ISSUE": lambda: os.getenv("VLLM_K31_STORE_EARLY_ISSUE"),
    # P/D push of a finished request: "1" = write its KV once the step that last
    # touched it has run, instead of after the batches still in flight. Same bytes.
    # "ab:<s>" and "split:<n>" apply it to a share of the requests for comparisons.
    # "0" = off. Default: "1" for Kimi K3 prefill engines
    # (vllm/k31_served_defaults.py), else off.
    "VLLM_K31_PUSH_F1": lambda: os.getenv("VLLM_K31_PUSH_F1"),
    # EPLB default policy: VLLM_EPLB_STICKY limits a rearrangement to this fraction
    # of a layer's physical expert slots; the first VLLM_EPLB_STICKY_AFTER calls
    # still place every expert freely. Defaults: 0.25 and 1 for Kimi K3 P/D engines
    # with the DEP layout (TP1 attention, experts sharded over the data-parallel
    # ranks; vllm/k31_served_defaults.py), else unset (no limit).
    "VLLM_EPLB_STICKY": lambda: os.getenv("VLLM_EPLB_STICKY"),
    "VLLM_EPLB_STICKY_AFTER": lambda: os.getenv("VLLM_EPLB_STICKY_AFTER"),
    # Record expert load only from steps without prefill rows. "1" = on. Default:
    # on for Kimi K3 DEP decode engines (vllm/k31_served_defaults.py), else off.
    "K31_EPLB_DECODE_ONLY": lambda: os.getenv("K31_EPLB_DECODE_ONLY"),
    # DeepGEMM NVFP4 Mega MoE: K block of the generated kernel. Default: 256, with
    # DG_NVFP4_MOE_BLOCK_M=240, for Kimi K3 DEP prefill engines
    # (vllm/k31_served_defaults.py), else DeepGEMM's choice.
    "DG_NVFP4_MOE_BLOCK_K": lambda: os.getenv("DG_NVFP4_MOE_BLOCK_K"),
    # Kimi K3 DEP prefill kernels, each bitwise equal to the one it replaces: the
    # sparse indexer's key gather (K31_PF_IDXG) and query quantization
    # (K31_PF_IDXQ), the MLA KV cache insert (K31_PF_KVS), the NVFP4 MoE input
    # staging (K31_PF_STAGE2) and the large MXFP8 projections (K31_PF_K3). "1" = on.
    # Default: on for DEP prefill engines (vllm/k31_served_defaults.py), else off.
    "K31_PF_IDXG": lambda: os.getenv("K31_PF_IDXG"),
    "K31_PF_IDXQ": lambda: os.getenv("K31_PF_IDXQ"),
    "K31_PF_KVS": lambda: os.getenv("K31_PF_KVS"),
    "K31_PF_STAGE2": lambda: os.getenv("K31_PF_STAGE2"),
    "K31_PF_K3": lambda: os.getenv("K31_PF_K3"),
    # Keep the input embedding table in pinned host memory of the GPU's NUMA node,
    # which leaves more GPU memory for the KV cache. The GPU reads it in place. "0"
    # or empty = off, else on. Default: on for Kimi K3 DEP decode engines
    # (vllm/k31_served_defaults.py), else off.
    "K31_EMBED_HOST": lambda: os.getenv("K31_EMBED_HOST"),
    # Kimi K3 DEP decode, same bits as the paths they replace: one code copy for
    # the split-K epilogue of the K7 GEMM (K31_K7_DYNEPI), and the projection tile
    # shapes above 504 (K31_SLOPE_R2DTAC) and 576 rows per node (K31_SLOPE4_CLIFF).
    # "1" = on. Default: on for DEP decode engines (vllm/k31_served_defaults.py),
    # else off.
    "K31_K7_DYNEPI": lambda: os.getenv("K31_K7_DYNEPI"),
    "K31_SLOPE_R2DTAC": lambda: os.getenv("K31_SLOPE_R2DTAC"),
    "K31_SLOPE4_CLIFF": lambda: os.getenv("K31_SLOPE4_CLIFF"),
    # Cap, in tokens, of the sparse indexer's prefill key buffer on engines without
    # context parallelism; larger steps are split. Never below max_model_len, so "1"
    # = max_model_len. Default: 1 for Kimi K3 DEP decode engines
    # (vllm/k31_served_defaults.py), else no cap.
    "VLLM_K31_IDX_PREFILL_BUF": lambda: os.getenv("VLLM_K31_IDX_PREFILL_BUF"),
    # Kimi K3 TP32 x DCP32 low-latency decode of one request. Set by
    # vllm/k31_served_defaults.py for that engine shape, else off.
    # K31_TP32_Q32: pad the experts' intermediate shard to 128 rows instead of 256.
    # K31_TP32_Q32_MASK and K31EXP_Q32BOX1: do not load its zero rows and unused
    # chunk. K31_TP32_OPROJ and K31_TP32_SPARSE_DCP: fused o_proj and fused sparse
    # attention kernels. K31_TP32_QAF: launch the MLA query after the indexer front.
    # "1" = on; same math, and the same bits except for K31_TP32_Q32.
    "K31_TP32_Q32": lambda: os.getenv("K31_TP32_Q32"),
    "K31_TP32_Q32_MASK": lambda: os.getenv("K31_TP32_Q32_MASK"),
    "K31EXP_Q32BOX1": lambda: os.getenv("K31EXP_Q32BOX1"),
    "K31_TP32_OPROJ": lambda: os.getenv("K31_TP32_OPROJ"),
    "K31_TP32_SPARSE_DCP": lambda: os.getenv("K31_TP32_SPARSE_DCP"),
    "K31_TP32_QAF": lambda: os.getenv("K31_TP32_QAF"),
    # Kimi K3 low-latency decode: how the MoE tail polls its peers' partial sums.
    # "3" = until none is pending, before it adds; same bits. Default: "3" for the
    # TP32 engine above, else "0".
    "K31_TAILPOLL": lambda: os.getenv("K31_TAILPOLL"),
    # Drafter projections on the cluster split-K GEMM ("2"): same math, the FP32
    # summation order differs. Default: "2" for the TP32 engine above, else "0" (the
    # stock kernels).
    "K31_EP_GEMV": lambda: os.getenv("K31_EP_GEMV"),
    # Forms of two Kimi K3 decode kernels, same bits either way. "1" = one persistent
    # launch per drafter step (K31_MARKOV_PSTEP), one polling round for the residual
    # mix's mailbox (K31_MBX_ONEROUND). "0" = the stock step, one round per slice.
    # Default: "1", and "0" for the TP32 engine above.
    "K31_MARKOV_PSTEP": lambda: os.getenv("K31_MARKOV_PSTEP"),
    "K31_MBX_ONEROUND": lambda: os.getenv("K31_MBX_ONEROUND"),
    # Run a whole uniform speculative decode step as one CUDA graph, with the same
    # kernels (PP = 1). "0" or empty = off, else on. Default: on for the TP32 engine
    # above, else off.
    "K31_DRS": lambda: os.getenv("K31_DRS"),
    # Mooncake store: seconds after which a rank removes the prompt-tail keys it
    # put for prompts below VLLM_MOONCAKE_SHORT_TAIL_MAX_TOKENS (16384) tokens. A
    # removed key only means recomputation. 0 = keep. Default: 60 for Kimi K3 P/D
    # engines (vllm/k31_served_defaults.py), else 0. The connector's
    # `short_tail_ttl_s` extra config overrides it.
    "VLLM_MOONCAKE_SHORT_TAIL_TTL_S": lambda: float(
        os.getenv("VLLM_MOONCAKE_SHORT_TAIL_TTL_S", "0")
    ),
    "VLLM_MOONCAKE_SHORT_TAIL_MAX_TOKENS": lambda: int(
        os.getenv("VLLM_MOONCAKE_SHORT_TAIL_MAX_TOKENS", "16384")
    ),
    # The same for block-aligned Mamba states at or beyond
    # VLLM_MOONCAKE_ALIGNED_STATE_TTL_MIN_BLOCKS (3) blocks. Default: 20 for Kimi
    # K3 prefill engines, 600 for decode engines, else 0. The connector's
    # `aligned_state_ttl_s` extra config overrides it.
    "VLLM_MOONCAKE_ALIGNED_STATE_TTL_S": lambda: float(
        os.getenv("VLLM_MOONCAKE_ALIGNED_STATE_TTL_S", "0")
    ),
    "VLLM_MOONCAKE_ALIGNED_STATE_TTL_MIN_BLOCKS": lambda: int(
        os.getenv("VLLM_MOONCAKE_ALIGNED_STATE_TTL_MIN_BLOCKS", "3")
    ),
    # Number of parallel KV-load receive threads per worker rank. Lets the
    # per-request control overhead (Python prep + master key lookup) of one
    # request overlap with the RDMA transfer of another, keeping the transfer
    # engine's queue pairs busy. Helps when that overhead is significant or
    # per-request batches are too small to saturate the link on their own.
    "VLLM_MOONCAKE_LOAD_RECV_THREADS": lambda: int(
        os.getenv("VLLM_MOONCAKE_LOAD_RECV_THREADS", "1")
    ),
    # Fraction of the owner's DirectIO staging buffer to fill per GET batch.
    "VLLM_MOONCAKE_DISK_STAGING_USABLE_RATIO": lambda: float(
        os.getenv("VLLM_MOONCAKE_DISK_STAGING_USABLE_RATIO", "0.9")
    ),
    # Pin this rank to a specific owner segment ("host:port").
    "MOONCAKE_PREFERRED_SEGMENT": lambda: os.getenv("MOONCAKE_PREFERRED_SEGMENT"),
    # Override the hostname the rank registers as a Mooncake requester.
    "MOONCAKE_REQUESTER_LOCAL_HOSTNAME": lambda: os.getenv(
        "MOONCAKE_REQUESTER_LOCAL_HOSTNAME"
    ),
    # Root directory for Triton launch configs tuned during kernel warmup.
    # Defaults to $VLLM_CACHE_ROOT/triton_autotune.
    "VLLM_TRITON_AUTOTUNE_CACHE_DIR": lambda: os.getenv(
        "VLLM_TRITON_AUTOTUNE_CACHE_DIR", None
    ),
    # If set, retune even when a tuned, user, or bundled config already exists.
    "VLLM_TRITON_AUTOTUNE_FORCE": lambda: bool(
        int(os.getenv("VLLM_TRITON_AUTOTUNE_FORCE", "0"))
    ),
    # Override the directory for the FlashInfer autotune config cache.
    "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR": lambda: os.getenv(
        "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", None
    ),
    # Comma-separated FlashInfer op names to exclude from autotuning, using
    # the heuristic fallback tactic instead. Unset: skip "fp4_gemm" when the
    # CuTe-DSL NVFP4 linear kernel is selected. Empty: skip nothing.
    "VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS": lambda: (
        None
        if "VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS" not in os.environ
        else [
            v.strip()
            for v in os.environ["VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS"].split(",")
            if v.strip()
        ]
    ),
    # Flashinfer fused allreduce backend.
    "VLLM_FLASHINFER_ALLREDUCE_BACKEND": env_with_choices(
        "VLLM_FLASHINFER_ALLREDUCE_BACKEND",
        "auto",
        ["auto", "trtllm", "mnnvl"],
    ),
    # Control the workspace buffer size for the FlashInfer backend.
    "VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE": lambda: int(
        os.getenv("VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE", str(394 * 1024 * 1024))
    ),
    # Transmit MoE all-to-all combine (expert-output) payloads in FP8 instead
    # of BF16, halving NVLink traffic on the combine leg. Only takes effect
    # when the installed FlashInfer MoeAlltoAll kernel supports it.
    "VLLM_FLASHINFER_MOE_A2A_LOW_PRECISION_COMBINE": lambda: bool(
        int(os.getenv("VLLM_FLASHINFER_MOE_A2A_LOW_PRECISION_COMBINE", "0"))
    ),
    # Control the maximum number of tokens per expert supported by the
    # NVFP4 MoE CUTLASS Kernel. This value is used to create a buffer for
    # the blockscale tensor of activations NVFP4 Quantization.
    # This is used to prevent the kernel from running out of memory.
    "VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE": lambda: int(
        os.getenv("VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE", "163840")
    ),
    # MoE routing strategy selector.
    # See `RoutingSimulator.get_available_strategies()` # for available
    # strategies.
    # Custom routing strategies can be registered by
    # RoutingSimulator.register_strategy()
    # Note: custom strategies may not produce correct model outputs
    "VLLM_MOE_ROUTING_SIMULATION_STRATEGY": lambda: os.environ.get(
        "VLLM_MOE_ROUTING_SIMULATION_STRATEGY", ""
    ).lower(),
    # Regex timeout for use by the vLLM tool parsing plugins.
    "VLLM_TOOL_PARSE_REGEX_TIMEOUT_SECONDS": lambda: int(
        os.getenv("VLLM_TOOL_PARSE_REGEX_TIMEOUT_SECONDS", "1")
    ),
    # Enforce function parameter schemas in structural-tag based tool calling.
    "VLLM_ENFORCE_STRICT_TOOL_CALLING": lambda: (
        os.getenv("VLLM_ENFORCE_STRICT_TOOL_CALLING", "True").lower() in ("true", "1")
    ),
    # Constrain every `beam` output to its response template's format, also
    # without tool or structured output constraints.
    "VLLM_BEAM_ALWAYS_CONSTRAIN_OUTPUT": lambda: (
        os.getenv("VLLM_BEAM_ALWAYS_CONSTRAIN_OUTPUT", "True").lower() in ("true", "1")
    ),
    # Control the max chunk bytes (in MB) for the rpc message queue.
    # Object larger than this threshold will be broadcast to worker
    # processes via zmq.
    "VLLM_MQ_MAX_CHUNK_BYTES_MB": lambda: int(
        os.getenv("VLLM_MQ_MAX_CHUNK_BYTES_MB", "16")
    ),
    # Timeout in seconds for execute_model RPC calls in multiprocessing
    # executor (only applies when TP > 1).
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": lambda: int(
        os.getenv("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "300")
    ),
    # Timeout in seconds for engine and worker process shutdown
    "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS": lambda: int(
        os.getenv("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", "5")
    ),
    # KV Cache layout used throughout vllm.
    # Some common values are:
    # - LBNHC
    # - LBHNC
    # Where N=num_states, H=num_heads and C=state_content. The default value will
    # leave the layout choice to the backend. Mind that backends may only
    # implement and support a subset of all possible layouts.
    # LHBNC hoists the head dim outside the block dim; backends must opt in via
    # AttentionBackend.supported_kv_cache_layouts().
    "VLLM_KV_CACHE_LAYOUT": env_with_choices(
        "VLLM_KV_CACHE_LAYOUT",
        None,
        ["LBNHC", "LBHNC", "LHBNC", "NHD", "HND", "BLHNC", "BLNHC", "BHLNC"],
    ),
    # SSM conv state layout used for Mamba models.
    # - SD: (state_len, dim) — dim contiguous (default)
    # - DS: (dim, state_len) — TP-sharded dim on dim1,
    #   consistent with SSM temporal state and LBHNC KV cache layout.
    "VLLM_SSM_CONV_STATE_LAYOUT": env_with_choices(
        "VLLM_SSM_CONV_STATE_LAYOUT", None, ["SD", "DS"]
    ),
    # Enable checking whether the generated logits contain NaNs,
    # indicating corrupted output. Useful for debugging low level bugs
    # or bad hardware but it may add compute overhead.
    "VLLM_COMPUTE_NANS_IN_LOGITS": lambda: bool(
        int(os.getenv("VLLM_COMPUTE_NANS_IN_LOGITS", "0"))
        or int(os.getenv("VLLM_RAISE_ON_LOGIT_NANS", "0"))
    ),
    # Raise an exception when generated logits contain NaNs. Enabling this
    # also enables the NaN computation required to detect them.
    "VLLM_RAISE_ON_LOGIT_NANS": lambda: bool(
        int(os.getenv("VLLM_RAISE_ON_LOGIT_NANS", "0"))
    ),
    # Override NVIDIA Confidential Computing detection. Unset (default)
    # auto-detects via NVML; "1" forces it on, "0" forces it off. Gates the
    # Confidential Computing copy paths (see vllm.v1.conf_compute_utils).
    "VLLM_CONFIDENTIAL_COMPUTE": lambda: os.getenv("VLLM_CONFIDENTIAL_COMPUTE"),
    # Timeout (in seconds) for MooncakeConnector in PD disaggregated setup.
    "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT": lambda: int(
        os.getenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "480")
    ),
    # If set, it means we pre-downloaded cubin files and flashinfer will
    # read the cubin files directly.
    "VLLM_HAS_FLASHINFER_CUBIN": lambda: bool(
        int(os.getenv("VLLM_HAS_FLASHINFER_CUBIN", "0"))
    ),
    # Controls garbage collection during CUDA graph capture.
    # If set to 0 (default), enables GC freezing to speed up capture time.
    # If set to 1, allows GC to run during capture.
    "VLLM_ENABLE_CUDAGRAPH_GC": lambda: bool(
        int(os.getenv("VLLM_ENABLE_CUDAGRAPH_GC", "0"))
    ),
    # Used to set the process name prefix for vLLM processes.
    # This is useful for debugging and monitoring purposes.
    # The default value is "VLLM".
    "VLLM_PROCESS_NAME_PREFIX": lambda: os.getenv("VLLM_PROCESS_NAME_PREFIX", "VLLM"),
    # Allow chunked local attention with hybrid kv cache manager.
    # Enabled by default; set to 0 to disable chunked local attention when using
    # the hybrid KV cache manager.
    "VLLM_ALLOW_CHUNKED_LOCAL_ATTN_WITH_HYBRID_KV_CACHE": lambda: bool(
        int(os.getenv("VLLM_ALLOW_CHUNKED_LOCAL_ATTN_WITH_HYBRID_KV_CACHE", "1"))
    ),
    # Enables support for the "store" option in the OpenAI Responses API.
    # When set to 1, vLLM's OpenAI server will retain the input and output
    # messages for those requests in memory. By default, this is disabled (0),
    # and the "store" option is ignored.
    # NOTE/WARNING:
    # 1. Messages are kept in memory only (not persisted to disk) and will be
    #    lost when the vLLM server shuts down.
    # 2. Enabling this option will cause a memory leak, as stored messages are
    #    never removed from memory until the server terminates.
    "VLLM_ENABLE_RESPONSES_API_STORE": lambda: bool(
        int(os.getenv("VLLM_ENABLE_RESPONSES_API_STORE", "0"))
    ),
    # If set to 1, expose the Cohere Chat v2 API at ``POST /cohere/v2/chat``
    # and its render endpoint at ``POST /cohere/v2/chat/render``.
    # Default off
    "VLLM_ENABLE_COHERE_API": lambda: bool(
        int(os.getenv("VLLM_ENABLE_COHERE_API", "0"))
    ),
    # If set, use the fp8 mfma in rocm paged attention.
    "VLLM_ROCM_FP8_MFMA_PAGE_ATTN": lambda: bool(
        int(os.getenv("VLLM_ROCM_FP8_MFMA_PAGE_ATTN", "0"))
    ),
    # Whether to use pytorch symmetric memory for allreduce
    "VLLM_ALLREDUCE_USE_SYMM_MEM": lambda: bool(
        int(os.getenv("VLLM_ALLREDUCE_USE_SYMM_MEM", "1"))
    ),
    # Whether to use FlashInfer allreduce
    "VLLM_ALLREDUCE_USE_FLASHINFER": lambda: bool(
        int(os.getenv("VLLM_ALLREDUCE_USE_FLASHINFER", "1"))
    ),
    # Whether to use FlashInfer's single-node PCIe CUDA-IPC all-reduce for small
    # messages. On by default where auto-detected as supported (single-node PCIe
    # P2P GPUs of compute capability 12.0); otherwise falls back to another
    # backend. Set to 0 to disable.
    "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC": lambda: bool(
        int(os.getenv("VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC", "1"))
    ),
    # Experimental: use this to enable MCP tool calling for non harmony models
    "VLLM_USE_EXPERIMENTAL_PARSER_CONTEXT": lambda: bool(
        int(os.getenv("VLLM_USE_EXPERIMENTAL_PARSER_CONTEXT", "0"))
    ),
    # User override folder for tuned Triton-kernel configs. Shared by MoE,
    # Mamba SSU, and LoRA. Filenames are distinct so one folder can hold all.
    # Each component first checks this folder, then the configs shipped with
    # vLLM (if any). If no JSON matches, it uses a hard-coded heuristic.
    # A matching LoRA shrink config takes precedence over VLLM_BATCH_INVARIANT
    # and --lora-split-k-reduction as an explicit user override.
    "VLLM_TUNED_CONFIG_FOLDER": lambda: os.getenv("VLLM_TUNED_CONFIG_FOLDER", None),
    # Opt-in persistence of the startup plan. When enabled, each worker
    # saves the memory-profiling result (the suggested --kv-cache-memory value
    # and the free-memory baseline) under VLLM_CACHE_ROOT/startup_plan/,
    # keyed by a hardware+config fingerprint, and later boots auto-apply it
    # -- skipping memory profiling -- when the fingerprint matches and
    # current free memory >= the recorded baseline.
    # See vllm/v1/worker/startup_plan.py.
    "VLLM_ENABLE_STARTUP_PLAN": lambda: bool(
        int(os.getenv("VLLM_ENABLE_STARTUP_PLAN", "0"))
    ),
    # If set, each worker writes its startup timing (phase durations and the
    # kernel compile/autotune time inside them) as JSON to this directory.
    "VLLM_STARTUP_TIMING_DIR": lambda: os.getenv("VLLM_STARTUP_TIMING_DIR", None),
    # Valid values are container,code_interpreter,web_search_preview
    # ex VLLM_GPT_OSS_SYSTEM_TOOL_MCP_LABELS=container,code_interpreter
    # If the server_label of your mcp tool is not in this list it will
    # be completely ignored.
    "VLLM_GPT_OSS_SYSTEM_TOOL_MCP_LABELS": env_set_with_choices(
        "VLLM_GPT_OSS_SYSTEM_TOOL_MCP_LABELS",
        default=[],
        choices=["container", "code_interpreter", "web_search_preview"],
    ),
    # Allows harmony instructions to be injected on system messages
    "VLLM_GPT_OSS_HARMONY_SYSTEM_INSTRUCTIONS": lambda: bool(
        int(os.getenv("VLLM_GPT_OSS_HARMONY_SYSTEM_INSTRUCTIONS", "0"))
    ),
    # Pin the conversation start date injected into the Harmony system
    # message. When unset the current date is used, which introduces
    # non-determinism (different tokens -> different model behaviour at
    # temperature=0). Set to an ISO date string, e.g. "2023-09-12",
    # for reproducible inference or testing.
    "VLLM_SYSTEM_START_DATE": lambda: os.getenv("VLLM_SYSTEM_START_DATE", None),
    # Enable automatic retry when tool call JSON parsing fails
    # If enabled, returns an error message to the model to retry
    # If disabled (default), raises an exception and fails the request
    "VLLM_TOOL_JSON_ERROR_AUTOMATIC_RETRY": lambda: bool(
        int(os.getenv("VLLM_TOOL_JSON_ERROR_AUTOMATIC_RETRY", "0"))
    ),
    # Add optional custom scopes for profiling, disable to avoid overheads
    "VLLM_CUSTOM_SCOPES_FOR_PROFILING": lambda: bool(
        int(os.getenv("VLLM_CUSTOM_SCOPES_FOR_PROFILING", "0"))
    ),
    # Add optional nvtx scopes for profiling, disable to avoid overheads
    "VLLM_NVTX_SCOPES_FOR_PROFILING": lambda: bool(
        int(os.getenv("VLLM_NVTX_SCOPES_FOR_PROFILING", "0"))
    ),
    # Represent block hashes in KV cache events as 64-bit integers instead of
    # raw bytes. Defaults to True for backward compatibility.
    "VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES": lambda: bool(
        int(os.getenv("VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES", "1"))
    ),
    # Deprecated: use mm_config.mm_shm_cache_buffer_name instead.
    # This environment variable will be removed in v0.36.0.
    "VLLM_OBJECT_STORAGE_SHM_BUFFER_NAME": lambda: os.getenv(
        "VLLM_OBJECT_STORAGE_SHM_BUFFER_NAME"
    ),
    # The size in MB of the buffers (NVL and RDMA) used by DeepEP
    "VLLM_DEEPEP_BUFFER_SIZE_MB": lambda: int(
        os.getenv("VLLM_DEEPEP_BUFFER_SIZE_MB", "1024")
    ),
    # Force DeepEP to use intranode kernel for inter-node communication in
    # high throughput mode. This is useful archive higher prefill throughput
    # on system supports multi-node nvlink (e.g GB200).
    "VLLM_DEEPEP_HIGH_THROUGHPUT_FORCE_INTRA_NODE": lambda: bool(
        int(os.getenv("VLLM_DEEPEP_HIGH_THROUGHPUT_FORCE_INTRA_NODE", "0"))
    ),
    # MoRI EPv2 for --all2all-backend mori. Unset prefers EPv2 and falls back to
    # EPv1 where EPv2 is unsupported; 1 forces EPv2; 0 selects EPv1.
    "VLLM_MORI_EP_V2": lambda: maybe_convert_bool(os.getenv("VLLM_MORI_EP_V2")),
    # With --all2all-backend mori on MoRI EPv1 across nodes, use InterNodeV1LL
    # when the per-rank token budget is at most this, else InterNodeV1.
    "VLLM_MORI_DISPATCH_INTER_KERNEL_SWITCH_THRESHOLD": lambda: int(
        os.getenv("VLLM_MORI_DISPATCH_INTER_KERNEL_SWITCH_THRESHOLD", "256")
    ),
    # Allow DeepEP to use MNNVL (multi-node nvlink) for internode_ll kernel,
    # turn this for better latency on GB200 like system
    "VLLM_DEEPEP_LOW_LATENCY_USE_MNNVL": lambda: bool(
        int(os.getenv("VLLM_DEEPEP_LOW_LATENCY_USE_MNNVL", "0"))
    ),
    # DeepEP v2: use NVLink+RDMA hybrid communication across NVLink domains.
    #   * hybrid mode = multi-node RDMA
    #   * non hybrid mode = nvlink
    # Set to 1 (the default) to allow DeepEP to autoselect hybrid vs non-hybrid.
    # Set to 0 to disable hybrid mode.
    "VLLM_DEEPEP_V2_ALLOW_HYBRID_MODE": lambda: bool(
        int(os.getenv("VLLM_DEEPEP_V2_ALLOW_HYBRID_MODE", "1"))
    ),
    # DeepEP v2: use fewer SMs at slight throughput cost
    "VLLM_DEEPEP_V2_PREFER_OVERLAP": lambda: bool(
        int(os.getenv("VLLM_DEEPEP_V2_PREFER_OVERLAP", "0"))
    ),
    # DeepEP v2: trade precision for transfer size in combine
    "VLLM_DEEPEP_V2_ALLOW_MULTIPLE_REDUCTION": lambda: bool(
        int(os.getenv("VLLM_DEEPEP_V2_ALLOW_MULTIPLE_REDUCTION", "0"))
    ),
    # The number of SMs/CUs to allocate for communication kernels when
    # running DBO; the rest will be allocated to compute.
    # Default: 20 on CUDA (SMs), 64 on ROCm (CUs).
    "VLLM_DBO_COMM_SMS": lambda: int(
        os.getenv(
            "VLLM_DBO_COMM_SMS",
            "64"
            if hasattr(__import__("torch").version, "hip")
            and __import__("torch").version.hip is not None
            else "20",
        )
    ),
    # Enable max_autotune & coordinate_descent_tuning in inductor_config
    # to compile static shapes passed from compile_sizes in compilation_config
    # If set to 1, enable max_autotune; By default, this is enabled (1)
    "VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE": lambda: bool(
        int(os.getenv("VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE", "1"))
    ),
    # If set to 1, enable coordinate_descent_tuning;
    # By default, this is enabled (1)
    "VLLM_ENABLE_INDUCTOR_COORDINATE_DESCENT_TUNING": lambda: bool(
        int(os.getenv("VLLM_ENABLE_INDUCTOR_COORDINATE_DESCENT_TUNING", "1"))
    ),
    # Flag to enable NCCL symmetric memory allocation and registration
    "VLLM_USE_NCCL_SYMM_MEM": lambda: bool(
        int(os.getenv("VLLM_USE_NCCL_SYMM_MEM", "0"))
    ),
    # NCCL header path
    "VLLM_NCCL_INCLUDE_PATH": lambda: os.environ.get("VLLM_NCCL_INCLUDE_PATH", None),
    # GC debug config
    # - VLLM_GC_DEBUG=0: disable GC debugger
    # - VLLM_GC_DEBUG=1: enable GC debugger with gc.collect elapsed times
    # - VLLM_GC_DEBUG='{"top_objects":5}': enable GC debugger with
    #                                      top 5 collected objects
    "VLLM_GC_DEBUG": lambda: os.getenv("VLLM_GC_DEBUG", ""),
    # Debug workspace allocations.
    # logging of workspace resize operations.
    "VLLM_DEBUG_WORKSPACE": lambda: bool(int(os.getenv("VLLM_DEBUG_WORKSPACE", "0"))),
    # Disables parallel execution of shared_experts via separate cuda stream
    "VLLM_DISABLE_SHARED_EXPERTS_STREAM": lambda: bool(
        int(os.getenv("VLLM_DISABLE_SHARED_EXPERTS_STREAM", "0"))
    ),
    # Emergency rollback for the DeepSeek-V4 NVIDIA MegaMoE path. By default,
    # DeepGEMM computes replicated FP8 shared experts in the same persistent
    # SM100 kernel as the routed FP4 experts.
    "VLLM_DISABLE_DSV4_MEGAMOE_SHARED_EXPERT_FUSION": lambda: bool(
        int(os.getenv("VLLM_DISABLE_DSV4_MEGAMOE_SHARED_EXPERT_FUSION", "0"))
    ),
    # Size cap for the lm_head skinny-GEMM (wvSplitK) weight guard: weights
    # larger than this skip the skinny path at 1 < n <= 5 (see
    # vllm.model_executor.layers.utils.lmhead_skinny_guard_permits).
    # wvSplitK's cost at n activation rows scales as ~n passes over the
    # weight, so once the weight exceeds the last-level (memory-side)
    # cache those extra passes are HBM round trips. 0 (the default)
    # derives the cap from that cache size once at first use (256 MiB on
    # MI355X, 128 MiB on MI300X-class parts), with a 256 MiB fallback
    # where the size cannot be read. Hardware without a memory-side cache
    # has no automatic cap — see the guard for how it's read.
    # The portable device-properties API cannot be used: it exposes only
    # the far smaller L2 (4 MiB on gfx950), which would disable the
    # fastpath on every real lm_head shard. Set a value explicitly to
    # override the hardware-derived cap; set it very large (e.g. 2**60)
    # to disable the guard.
    "VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES": lambda: int(
        os.getenv("VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES", "0")
    ),
    # Limits when we run shared_experts in a separate stream.
    # We found out that for large batch sizes, the separate stream
    # execution is not beneficial (most likely because of the input clone)
    # TODO(alexm-redhat): Tune to be more dynamic based on GPU type
    "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD": lambda: int(
        int(os.getenv("VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD", 256))
    ),
    # Token-count cutoff for multi-stream overlap of the attention input
    # GEMM with auxiliary GEMMs (e.g. fused_wqa_wkv overlapped with indexer
    # weights / kv-score projections in DeepSeek-V4). At or below this many
    # tokens the FP8 main GEMM has idle SMs to share with the bf16 aux GEMMs
    # and overlap is a 5-45% win; above it the FP8 GEMM saturates the device
    # and the cross-stream sync becomes pure overhead. Set to 0 to disable
    # the multi-stream path entirely. See #PR 41526 for the empirical result
    # for the default value of 1024 tokens.
    "VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD": lambda: int(
        os.getenv("VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD", "1024")
    ),
    # Cohere2 MoE runs the MLP/MoE of its parallel blocks on a side CUDA stream,
    # overlapping it with attention, for batches of at most this many tokens.
    # Larger batches and piecewise CUDA graphs (prefill / mixed batches) run
    # the MLP inline. Set to 0 to disable the dual stream.
    "VLLM_COHERE2_ATTN_MOE_DUAL_STREAM_TOKEN_THRESHOLD": lambda: int(
        os.getenv("VLLM_COHERE2_ATTN_MOE_DUAL_STREAM_TOKEN_THRESHOLD", "256")
    ),
    # Format for saving torch.compile cache artifacts
    # - "binary": saves as binary file
    #     Safe for multiple vllm serve processes accessing the same torch compile cache.
    # - "unpacked": saves as directory structure (for inspection/debugging)
    #     NOT multiprocess safe - race conditions may occur with multiple processes.
    #     Allows viewing and setting breakpoints in Inductor's code output files.
    "VLLM_COMPILE_CACHE_SAVE_FORMAT": env_with_choices(
        "VLLM_COMPILE_CACHE_SAVE_FORMAT", "binary", ["binary", "unpacked"]
    ),
    # Log model inspection after loading.
    # If enabled, logs a transformers-style hierarchical view of the model
    # with quantization methods and attention backends.
    "VLLM_LOG_MODEL_INSPECTION": lambda: bool(
        int(os.getenv("VLLM_LOG_MODEL_INSPECTION", "0"))
    ),
    # Debug logging for --enable-mfu-metrics
    "VLLM_DEBUG_MFU_METRICS": lambda: bool(
        int(os.getenv("VLLM_DEBUG_MFU_METRICS", "0"))
    ),
    # Disable using pytorch's pin memory for CPU offloading.
    "VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY": lambda: bool(
        int(os.getenv("VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY", "0"))
    ),
    # Disable using UVA (Unified Virtual Addressing) for CPU offloading.
    "VLLM_WEIGHT_OFFLOADING_DISABLE_UVA": lambda: bool(
        int(os.getenv("VLLM_WEIGHT_OFFLOADING_DISABLE_UVA", "0"))
    ),
    # How weight updates reload the model: "layerwise" rebuilds each layer
    # from the checkpoint tensors; "direct" writes them into the live
    # tensors and reruns post-load processing in place; "auto" reloads
    # directly with runtime weight updates where supported, else layerwise.
    "VLLM_RELOAD_MODE": env_with_choices(
        "VLLM_RELOAD_MODE", "auto", ["auto", "layerwise", "direct"]
    ),
    # Max descriptors per CPU-KV-offload batch-memcpy call. 0 = platform default
    # (ROCm chunks at 8192, since hipMemcpyBatchAsync faults above that on
    # rocm 7.14/7.15 when batch copy is optimized; CUDA uncapped). Set >0 to override.
    "VLLM_KV_OFFLOAD_MAX_BATCH_DESCRIPTORS": lambda: int(
        os.getenv("VLLM_KV_OFFLOAD_MAX_BATCH_DESCRIPTORS", "0")
    ),
    # On WSL2 with a compatible kernel (>= 4.19.121), pinned memory is
    # supported but disabled by default due to a small performance regression.
    # Set to 1 when pinned memory or UVA is required (e.g. CPU offloading
    # or v2 model runner).
    "VLLM_WSL2_ENABLE_PIN_MEMORY": lambda: bool(
        int(os.getenv("VLLM_WSL2_ENABLE_PIN_MEMORY", "0"))
    ),
    # Disable logging of vLLM logo at server startup time.
    "VLLM_DISABLE_LOG_LOGO": lambda: bool(int(os.getenv("VLLM_DISABLE_LOG_LOGO", "0"))),
    # Enable CUDA compatibility mode for datacenter GPUs with older
    # driver versions than the CUDA toolkit major version of vLLM.
    "VLLM_ENABLE_CUDA_COMPATIBILITY": lambda: (
        os.environ.get("VLLM_ENABLE_CUDA_COMPATIBILITY", "0").strip().lower()
        in ("1", "true")
    ),
    # Path to the CUDA compatibility libraries when CUDA compatibility is enabled.
    "VLLM_CUDA_COMPATIBILITY_PATH": lambda: os.environ.get(
        "VLLM_CUDA_COMPATIBILITY_PATH", None
    ),
    # Deprecated: use --skip-model-name-validation instead.
    # This environment variable will be removed in v0.36.0.
    # Skip model name validation in OpenAI API requests.
    # When set to 1, any model name will be accepted in the 'model' field
    # of API requests. This is useful for proxy/gateway scenarios where
    # the actual model is served but different names may be used in requests.
    "VLLM_SKIP_MODEL_NAME_VALIDATION": lambda: (
        os.getenv("VLLM_SKIP_MODEL_NAME_VALIDATION", "0").strip().lower()
        in ("1", "true")
    ),
    # Whether it is a scale up launch engine for elastic EP,
    # Should only be set by EngineCoreClient.
    "VLLM_ELASTIC_EP_SCALE_UP_LAUNCH": lambda: bool(
        int(os.getenv("VLLM_ELASTIC_EP_SCALE_UP_LAUNCH", "0"))
    ),
    # Whether to wait for all requests to drain before sending the
    # scaling command in elastic EP.
    "VLLM_ELASTIC_EP_DRAIN_REQUESTS": lambda: bool(
        int(os.getenv("VLLM_ELASTIC_EP_DRAIN_REQUESTS", "0"))
    ),
    # If set to 1, enable CUDA graph memory estimation during memory profiling.
    # This profiles CUDA graph memory usage to provide more accurate KV cache
    # memory allocation. Enabled by default as of v0.21.0
    "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": lambda: bool(
        int(os.getenv("VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", "1"))
    ),
    # whether use xpu specific sample kernel
    # Whether XPU attention takes an FP8 query. If unset, enabled on Xe3p
    # (native FP8) and disabled otherwise.
    "VLLM_XPU_SUPPORT_FP8_QUERY": lambda: (
        bool(int(os.environ["VLLM_XPU_SUPPORT_FP8_QUERY"]))
        if "VLLM_XPU_SUPPORT_FP8_QUERY" in os.environ
        else None
    ),
    "VLLM_XPU_USE_SAMPLER_KERNEL": lambda: bool(
        int(os.getenv("VLLM_XPU_USE_SAMPLER_KERNEL", "1"))
    ),
    # Kernel backend for INC weight-only intN (WNA16) linear layers on XPU.
    # "auto" keeps the default preference order (ARK when importable, else the
    # oneDNN w4a16 path). "ark" forces the auto_round_kernel backend, "w4a16"
    # forces oneDNN int4_gemm_w4a16, and "w4a8" additionally quantizes
    # activations to per-token int8 (int4_gemm_w4a8) for large token counts.
    # The two oneDNN backends are int4-only; ARK also serves int2.
    # Which one is fastest is device-dependent, so this is left as an opt-in.
    "VLLM_XPU_INC_WNA16_BACKEND": env_with_choices(
        "VLLM_XPU_INC_WNA16_BACKEND", "auto", ["auto", "ark", "w4a16", "w4a8"]
    ),
    # Enable simple KV offload.
    "VLLM_USE_SIMPLE_KV_OFFLOAD": lambda: bool(
        int(os.getenv("VLLM_USE_SIMPLE_KV_OFFLOAD", "0"))
    ),
    # Direct DCP ops default on when applicable. Set to 1 to bypass feature
    # heuristics (but not topology safety), or 0 to disable.
    "VLLM_USE_DIRECT_DCP_A2A": lambda: maybe_convert_bool(
        os.getenv("VLLM_USE_DIRECT_DCP_A2A")
    ),
    "VLLM_USE_DIRECT_DCP_Q_GATHER": lambda: maybe_convert_bool(
        os.getenv("VLLM_USE_DIRECT_DCP_Q_GATHER")
    ),
    "VLLM_USE_DIRECT_DCP_KV_GATHER": lambda: maybe_convert_bool(
        os.getenv("VLLM_USE_DIRECT_DCP_KV_GATHER")
    ),
    # If set to 1, use Python spinloop extension to poll in a more efficient
    # way when using the mp backend.
    "VLLM_USE_SPINLOOP_EXT": lambda: bool(int(os.getenv("VLLM_USE_SPINLOOP_EXT", "0"))),
    # Comma-separated GPU_BDF=NIC_BDF pairs for RDMA NIC selection.
    # Must be set together with VLLM_NIC_SELECTION_VARS.
    "VLLM_GPU_NIC_PCIE_MAPPING": lambda: os.getenv("VLLM_GPU_NIC_PCIE_MAPPING", ""),
    # Comma-separated list of env vars to set from the GPU-NIC mapping.
    # Each entry is VAR_NAME or VAR_NAME:<suffix> (suffix appended to
    # RDMA device name). Must be set together with VLLM_GPU_NIC_PCIE_MAPPING.
    "VLLM_NIC_SELECTION_VARS": lambda: os.getenv("VLLM_NIC_SELECTION_VARS", ""),
    # If set to 1, enable the HPC fused kernels (requires the hpc package
    # (.so) and an sm100/sm103 device). Covers:
    #   * the HY V4 iHC ops -- each of the eager HYV4HCPreLayer /
    #     HYV4HCPostLayer / HYV4HCHeadLayer bodies becomes one kernel launch;
    #   * the gated-MLA output gating (attn_out * sigmoid(gate projection)),
    #     fused into gated_mla_gemm; elementwise gating only.
    # Each op additionally checks its own shape / dtype constraints and falls
    # back to the eager path when they do not hold.
    "VLLM_ENABLE_HPC_OPS": lambda: bool(int(os.getenv("VLLM_ENABLE_HPC_OPS", "0"))),
    # Whether to skip version suffix when building package
    "VLLM_SKIP_VERSION_SUFFIX": lambda: bool(
        int(os.getenv("VLLM_SKIP_VERSION_SUFFIX", "0"))
    ),
    # Logging level for request JSON body.
    "VLLM_REQUEST_BODY_LOG_LEVEL": lambda: os.getenv(
        "VLLM_REQUEST_BODY_LOG_LEVEL", "DEBUG"
    ).upper(),
}


# --8<-- [end:env-vars-definition]


def __getattr__(name: str):
    """Gets environment variables lazily.

    NOTE: After enable_envs_cache() invocation (which triggered after service
    initialization), all environment variables will be cached.
    """
    if name in environment_variables:
        return environment_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _is_envs_cache_enabled() -> bool:
    """Checked if __getattr__ is wrapped with functools.cache."""
    global __getattr__
    return hasattr(__getattr__, "cache_clear")


def enable_envs_cache() -> None:
    """Enables caching of environment variables. This is useful for performance
    reasons, as it avoids the need to re-evaluate environment variables on
    every call.

    NOTE: Currently, it's invoked after service initialization to reduce
    runtime overhead. This also means that environment variables should NOT
    be updated after the service is initialized.
    """
    if _is_envs_cache_enabled():
        # Avoid wrapping functools.cache multiple times
        return
    # Tag __getattr__ with functools.cache
    global __getattr__
    __getattr__ = functools.cache(__getattr__)

    # Cache all environment variables
    for key in environment_variables:
        __getattr__(key)


def disable_envs_cache() -> None:
    """Resets the environment variables cache. It could be used to isolate environments
    between unit tests.
    """
    global __getattr__
    # If __getattr__ is wrapped by functions.cache, unwrap the caching layer.
    if _is_envs_cache_enabled():
        assert hasattr(__getattr__, "__wrapped__")
        __getattr__ = __getattr__.__wrapped__


def __dir__():
    return list(environment_variables.keys())


def is_set(name: str):
    """Check if an environment variable is explicitly set."""
    if name in environment_variables:
        return name in os.environ
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def compile_factors() -> dict[str, object]:
    """Return env vars used for torch.compile cache keys.

    Start with every known vLLM env var; drop entries in `ignored_factors`;
    hash everything else. This keeps the cache key aligned across workers."""
    ignored_factors: set[str] = {
        "MAX_JOBS",
        "VLLM_PP_TRANSPORT",
        "VLLM_TRITON_JIT_WARMUP_NUM_THREADS",
        # Capture warmup frequency does not change the compiled model.
        "VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME",
        "VLLM_RPC_BASE_PATH",
        "VLLM_USE_MODELSCOPE",
        "VLLM_RINGBUFFER_WARNING_INTERVAL",
        "VLLM_DEBUG_DUMP_PATH",
        # Expert-load dump directory; the counting runs in eager or CUDA graph
        # regions only (DeepSeek-V4.1 on ROCm is not torch.compiled).
        "VLLM_DSV41_EXPERT_COUNTS",
        "VLLM_PORT",
        "VLLM_CACHE_ROOT",
        "VLLM_STARTUP_TIMING_DIR",
        # Runtime memory-plan persistence; does not affect compiled graphs.
        "VLLM_ENABLE_STARTUP_PLAN",
        # Location-only derived paths: where a cache/config directory lives
        # cannot affect compiled artifacts, and hashing them means relocating
        # HOME or the XDG roots silently invalidates every compile cache
        # (VLLM_CACHE_ROOT above and VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR below
        # are already ignored for the same reason).
        "VLLM_XLA_CACHE_PATH",
        "VLLM_CONFIG_ROOT",
        "LD_LIBRARY_PATH",
        "VLLM_SERVER_DEV_MODE",
        "VLLM_DP_MASTER_IP",
        "VLLM_DP_MASTER_PORT",
        "VLLM_NIXL_SIDE_CHANNEL_HOST",
        "VLLM_RANDOMIZE_DP_DUMMY_INPUTS",
        "VLLM_MODEL_REDIRECT_PATH",
        "VLLM_HOST_IP",
        "VLLM_RAY_BUNDLE_INDICES",
        "VLLM_CHAT_TEMPLATE_FUEL",
        "VLLM_ELASTIC_EP_SCALE_UP_LAUNCH",
        "VLLM_FORCE_AOT_LOAD",
        "S3_ACCESS_KEY_ID",
        "S3_SECRET_ACCESS_KEY",
        "S3_ENDPOINT_URL",
        # Azure Blob connection settings and credentials are frontend-only.
        "AZURE_STORAGE_CONNECTION_STRING",
        "AZURE_STORAGE_ACCOUNT_NAME",
        "AZURE_STORAGE_ENDPOINT_SUFFIX",
        "AZURE_STORAGE_SAS_TOKEN",
        "AZURE_STORAGE_ACCOUNT_KEY",
        # Credential; never affects compiled artifacts and must not be
        # persisted in cache_key_factors.json.
        "VLLM_API_KEY",
        "VLLM_USAGE_STATS_SERVER",
        "VLLM_NO_USAGE_STATS",
        "VLLM_DO_NOT_TRACK",
        "VLLM_LOGGING_LEVEL",
        "VLLM_LOGGING_PREFIX",
        "VLLM_LOGGING_STREAM",
        "VLLM_LOGGING_CONFIG_PATH",
        "VLLM_LOGGING_COLOR",
        "VLLM_LOG_STATS_INTERVAL",
        "VLLM_DEBUG_LOG_API_SERVER_RESPONSE",
        "VLLM_TUNED_CONFIG_FOLDER",
        "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR",
        "VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS",
        "VLLM_TRITON_AUTOTUNE_CACHE_DIR",
        "VLLM_TRITON_AUTOTUNE_FORCE",
        "VLLM_HTTP_TIMEOUT_KEEP_ALIVE",
        "VLLM_HTTP_MAX_REQUEST_BODY_SIZE",
        "VLLM_MAX_TOKENIZE_TOKENS",
        "VLLM_POOLING_PREPROCESSING_TIMEOUT_S",
        "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS",
        "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS",
        "VLLM_KEEP_ALIVE_ON_ENGINE_DEATH",
        "VLLM_IMAGE_FETCH_TIMEOUT",
        "VLLM_VIDEO_FETCH_TIMEOUT",
        "VLLM_AUDIO_FETCH_TIMEOUT",
        "VLLM_MEDIA_CACHE",
        "VLLM_MEDIA_CACHE_MAX_SIZE_MB",
        "VLLM_MEDIA_CACHE_TTL_HOURS",
        "VLLM_MEDIA_FETCH_MAX_RETRIES",
        "VLLM_MEDIA_URL_ALLOW_REDIRECTS",
        "VLLM_MEDIA_LOADING_THREAD_COUNT",
        "VLLM_MAX_AUDIO_CLIP_FILESIZE_MB",
        "VLLM_MAX_AUDIO_DECODE_DURATION_S",
        "VLLM_MAX_AUDIO_DECODE_BYTES",
        "VLLM_MAX_AUDIO_PREPROCESS_WORKERS",
        "VLLM_MAX_EMBED_DECODE_BYTES",
        "VLLM_MAX_IMAGE_PIXELS",
        "VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB",
        "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES",
        "VLLM_MAX_MEDIA_PREPROCESSING_BYTES",
        "VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB",
        "VLLM_VIDEO_LOADER_BACKEND",
        "VLLM_MEDIA_CONNECTOR",
        "VLLM_OBJECT_STORAGE_SHM_BUFFER_NAME",
        "VLLM_ASSETS_CACHE",
        "VLLM_ASSETS_CACHE_MODEL_CLEAN",
        "VLLM_WORKER_MULTIPROC_METHOD",
        "VLLM_ENABLE_V1_MULTIPROCESSING",
        "VLLM_V1_OUTPUT_PROC_CHUNK_SIZE",
        "VLLM_CPU_KVCACHE_SPACE",
        "VLLM_ZENTORCH_WEIGHT_PREPACK",
        "VLLM_TEST_FORCE_LOAD_FORMAT",
        "VLLM_RELOAD_MODE",
        "VLLM_ENABLE_CUDA_COMPATIBILITY",
        "VLLM_CUDA_COMPATIBILITY_PATH",
        "VLLM_SKIP_MODEL_NAME_VALIDATION",
        "LOCAL_RANK",
        "CUDA_VISIBLE_DEVICES",
        "NO_COLOR",
        "VLLM_SKIP_VERSION_SUFFIX",
        # Install-time switches, like VLLM_SKIP_VERSION_SUFFIX above.
        "VLLM_USE_PRECOMPILED",
        "VLLM_USE_PRECOMPILED_RUST",
        "VLLM_SKIP_PRECOMPILED_VERSION_SUFFIX",
        # Frontend selection: the Python and Rust frontends drive the same
        # engine graphs.
        "VLLM_USE_RUST_FRONTEND",
        "VLLM_USE_RUST_BENCH",
        "VLLM_RUST_FRONTEND_PATH",
        "FORCE_COLOR",
        "VLLM_REQUEST_BODY_LOG_LEVEL",
        # Where Engram host tables live; the GPU views and graphs are the same.
        "VLLM_ROCM_ENGRAM_HIP_VMM",
        # Read by their modules from os.environ; documented above. They pick
        # kernels in eager or CUDA graph regions, or store retention.
        "K31_M1",
        "K31_M1C",
        "K31_NVFP4_DEPMOE",
        "K31_DEPMOE_F3",
        "K31_F3",
        "K31_DEPMOE_SIDE_PRIO",
        "K31_TP16_INDEXER",
        "K31_TP16_EXPERTS",
        "K31_TP16_TAIL",
        "K31_TP16_OPROJ",
        "K31_TP16_SPARSE_DCP",
        "VLLM_K31_STORE_BIN_SPLIT",
        "VLLM_K31_STORE_KDA_SPLIT_LAYERS",
        "VLLM_K31_LOOKUP_HIER",
        "VLLM_K31_STORE_EARLY_ISSUE",
        "VLLM_K31_PUSH_F1",
        "VLLM_EPLB_STICKY",
        "VLLM_EPLB_STICKY_AFTER",
        "K31_EPLB_DECODE_ONLY",
        "DG_NVFP4_MOE_BLOCK_K",
        "K31_PF_IDXG",
        "K31_PF_IDXQ",
        "K31_PF_KVS",
        "K31_PF_STAGE2",
        "K31_PF_K3",
        "K31_EMBED_HOST",
        "K31_K7_DYNEPI",
        "K31_SLOPE_R2DTAC",
        "K31_SLOPE4_CLIFF",
        "VLLM_K31_IDX_PREFILL_BUF",
        "K31_TP32_Q32",
        "K31_TP32_Q32_MASK",
        "K31EXP_Q32BOX1",
        "K31_TP32_OPROJ",
        "K31_TP32_SPARSE_DCP",
        "K31_TP32_QAF",
        "K31_TAILPOLL",
        "K31_EP_GEMV",
        "K31_MARKOV_PSTEP",
        "K31_MBX_ONEROUND",
        "K31_DRS",
        "VLLM_MOONCAKE_SHORT_TAIL_TTL_S",
        "VLLM_MOONCAKE_SHORT_TAIL_MAX_TOKENS",
        "VLLM_MOONCAKE_ALIGNED_STATE_TTL_S",
        "VLLM_MOONCAKE_ALIGNED_STATE_TTL_MIN_BLOCKS",
        # Kimi K3 serving knobs that their modules read from os.environ
        # directly; listed above as documentation, they stay out of the hash.
        "K31P_POOL_ROLE",
        "K31_PF_GU",
        "K31_PF_GNQ",
        "K31_PF_ATTNRES",
        "K31_PF_RTOPK",
        "K31_PF_QABS",
        "K31_PF_STAGE",
        "VLLM_K31_IDX_SCHED",
        "VLLM_K31_PF_TOPK32",
        "K31P_GPUSEG_GIB",
        "K31P_GPUSEG_GUARD_GIB",
        "VLLM_K31_FUSED_TOPK_CAP",
        "VLLM_K31_IDX_RS",
        "VLLM_K31_IDX_RS_DXM",
        "VLLM_K31_PP_MOE_SPILL",
        "VLLM_K31_P_SPEC0",
        "K31_DECK2_R2DX",
        "K31_DEPFRONT_FR3_MAX",
        "K31_D_NODE_TP4",
        "K31_D_NODE_TP4_FAMS",
        "K31_D_NODE_TP4_SE",
        "K31_D_NODE_TP4_SE_GEMM",
        "K31_KDA_NODE_TP_BF16",
        "K31_KDA_NODE_TP_BF16_GEMM",
        "K31_K7_ALIAS",
        "K31_MKDEP_R2D",
        "K31_MKDEP_R2D_ROWS",
        "K31_R2D_NMAX",
        "K31_R2D_KFREE",
        "K31_R2D_KFREE_SCRATCH",
        "K31_R2D_KDA_FAST",
        "K31_KDA_PS_Q8",
        "K31_HYB_KDA_B32",
        "VLLM_K31_HYB_SMALL_SEATS",
        "K31_PK7_LMHEAD",
        "VLLM_K31_SWA_RING",
        "VLLM_K31_ADMIT_HEADROOM",
        "VLLM_K31_PREEMPT_GRACE",
        "VLLM_K31_PREEMPT_VICTIM",
        "VLLM_K31_DP_LB",
        "VLLM_K31_DP_LB_GATE",
        "VLLM_K31_DGATE_ACK",
        "K31_DRF_NODE_SHARD",
        "K31_DRF_NODE_SHARD_CAP",
        "K31_LMHEAD_TP4",
        "K31_LMHEAD_TP4_CAP",
        "K31_TP32_WIDE",
        "K31_TP32_TOPK16",
        "K31_HYB_DENSE0_TP",
        "K31_HYB_OPROJ_FUSED",
        "K31_HYB_OPROJ_KDA",
        "K31_HYB_OPROJ_ROWS",
        "VLLM_K31_HYB_TPMOE",
        "VLLM_K31_HYB_TPMOE_SIDE",
        "VLLM_K31_HYB_TPMOE_SK",
        "VLLM_K31_HYB_TPMOE_MX",
        "VLLM_K31_HYB_FOLD",
        "VLLM_K31_HYB_GENPHASE",
        "VLLM_K31_MLA_REQ_OWNER",
        "VLLM_K31_MLA_REQ_MOVE",
        "VLLM_K31_DSA_SPLIT_SELECT",
        "VLLM_K31_GENPHASE_EPLB",
        "VLLM_K31_DEP_GENPHASE",
        "K31_MXFP8_TACTICS",
        "K31_MXFP8_TACTICS_HYB",
        "K31_MXFP8_FASTQ",
        "DG_NVFP4_MOE_BLOCK_M",
        "VLLM_K31_FST_LOCAL_READ",
        "K31_S31FC",
        "K31_S31MK",
        "K31_S31DG",
        "K31_S31AR",
        "K31_DRF_ACT",
        "K31_DRF_NORM",
        "K31_DRF_ATTN",
        "K31_DRF_OWNER_EMB",
        "K31_DFLASH_PREP1",
        "K31_DUMMY_DRAFT_INERT",
        "K31_SE2",
        "K31_PCTX",
        "K31_DRF_CTX_EARLY",
        "K31_DRF_CTX_LMHEAD_FIRST",
        "K31_STEP_PREP_OVERLAP",
        "K31_DRF_NODE_MARKOV",
        "K31_KFREE_COPY_TILES",
        "VLLM_K31_MM_EXACT_TOKENS",
        # Read from os.environ by the Kimi K3 DSA modules; listed above as
        # documentation, it stays out of the hash.
        "VLLM_K31_DSA_FP8_QWIRE",
    }

    from vllm.config.utils import normalize_value

    factors: dict[str, object] = {}
    for factor, getter in environment_variables.items():
        if factor in ignored_factors:
            continue

        try:
            raw = getter()
        except Exception as exc:  # pragma: no cover - defensive logging
            logger.warning(
                "Skipping environment variable %s while hashing compile factors: %s",
                factor,
                exc,
            )
            continue

        factors[factor] = normalize_value(raw)

    ray_noset_env_vars = [
        # Refer to
        # https://github.com/ray-project/ray/blob/c584b1ea97b00793d1def71eaf81537d70efba42/python/ray/_private/accelerators/nvidia_gpu.py#L11
        # https://github.com/ray-project/ray/blob/c584b1ea97b00793d1def71eaf81537d70efba42/python/ray/_private/accelerators/amd_gpu.py#L11
        # https://github.com/ray-project/ray/blob/b97d21dab233c2bd8ed7db749a82a1e594222b5c/python/ray/_private/accelerators/amd_gpu.py#L10
        # https://github.com/ray-project/ray/blob/c584b1ea97b00793d1def71eaf81537d70efba42/python/ray/_private/accelerators/npu.py#L12
        # https://github.com/ray-project/ray/blob/c584b1ea97b00793d1def71eaf81537d70efba42/python/ray/_private/accelerators/hpu.py#L12
        # https://github.com/ray-project/ray/blob/c584b1ea97b00793d1def71eaf81537d70efba42/python/ray/_private/accelerators/neuron.py#L14
        # https://github.com/ray-project/ray/blob/c584b1ea97b00793d1def71eaf81537d70efba42/python/ray/_private/accelerators/tpu.py#L38
        # https://github.com/ray-project/ray/blob/c584b1ea97b00793d1def71eaf81537d70efba42/python/ray/_private/accelerators/intel_gpu.py#L10
        # https://github.com/ray-project/ray/blob/c584b1ea97b00793d1def71eaf81537d70efba42/python/ray/_private/accelerators/rbln.py#L10
        "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES",
        "RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES",
        "RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES",
        "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES",
        "RAY_EXPERIMENTAL_NOSET_HABANA_VISIBLE_MODULES",
        "RAY_EXPERIMENTAL_NOSET_NEURON_RT_VISIBLE_CORES",
        "RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS",
        "RAY_EXPERIMENTAL_NOSET_ONEAPI_DEVICE_SELECTOR",
        "RAY_EXPERIMENTAL_NOSET_RBLN_RT_VISIBLE_DEVICES",
    ]

    for var in ray_noset_env_vars:
        factors[var] = normalize_value(os.getenv(var))

    return factors
