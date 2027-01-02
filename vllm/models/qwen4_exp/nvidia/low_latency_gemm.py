# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp decode GEMM selection on Ampere, Ada, Hopper, and Blackwell.

Dispatch follows Kimi-K3 and uses the local `(N, K)` shape and token count.
Plans contain measured CUDA graph capture sizes; other token counts use the
standard linear implementation.
"""

import functools

import torch
from torch import nn

import vllm.envs as envs
from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
    SkinnyGemmConfig,
    row_stride_ok,
    shape_dynamic_skinny_gemm,
)
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

QWEN4_EXP_SM103_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # GDN fused QKVZ projection, TP=4.
    (4096, 2560): {
        1: SkinnyGemmConfig(1, 64, 4, k_unroll=4),
        2: SkinnyGemmConfig(2, 64, 4, k_unroll=4),
    },
    # GDN and QSA output projections, TP=4.
    (2560, 1536): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, vector_width=4),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=2, vector_width=4),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=2),
    },
    # GDN fused B/A projection, TP=4.
    (24, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=4, vector_width=4),
        4: SkinnyGemmConfig(4, 128, 2, k_unroll=4, vector_width=4),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=4, vector_width=4),
    },
    # QSA fused QKV/gate + replicated indexer Q/K, TP=4 (GB300).
    (4224, 2560): {
        1: SkinnyGemmConfig(1, 128, 4, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 4, vector_width=4, static_k=2560),
    },
    # Shared-expert fused gate/up projection, TP=4.
    (320, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=4, vector_width=4),
        4: SkinnyGemmConfig(4, 128, 2, k_unroll=4, vector_width=4),
        8: SkinnyGemmConfig(8, 64, 1, k_unroll=4),
        16: SkinnyGemmConfig(16, 128, 2, k_unroll=4, vector_width=4),
    },
    # LM head, TP=4.
    (62080, 2560): {
        1: SkinnyGemmConfig(1, 64, 4, k_unroll=2),
        2: SkinnyGemmConfig(2, 32, 4, k_unroll=2),
    },
    # GDN and QSA output projections, TP=1 (DGX Station GB300).
    (2560, 6144): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, vector_width=4, static_k=6144),
        2: SkinnyGemmConfig(2, 128, 2, static_k=6144),
    },
    # GDN fused B/A projection, TP=1.
    (96, 2560): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 160, 1, k_unroll=2, static_k=2560),
    },
    # QSA fused QKV/gate + replicated indexer Q/K, TP=1.
    (13952, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=6, vector_width=2, static_k=2560),
    },
    # Shared-expert fused gate/up projection, TP=1.
    (1280, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2560),
    },
    # Shared-expert down projection, TP=1.
    (2560, 640): {
        1: SkinnyGemmConfig(1, 160, 4, k_unroll=2, vector_width=4),
        2: SkinnyGemmConfig(2, 160, 4, vector_width=4),
    },
    # HC final down projection, TP=1.
    (320, 10240): {
        1: SkinnyGemmConfig(1, 256, 1, k_unroll=2, static_k=10240),
        2: SkinnyGemmConfig(2, 256, 1, k_unroll=2, static_k=10240),
        4: SkinnyGemmConfig(4, 256, 1, k_unroll=2),
    },
}

# H200 plans selected by exhaustive CUDA graph replay measurements over
# M={1, 2, 4, 8, 16}. Only points that beat the standard linear implementation
# in both hot-cache and L2-flush measurements are retained; other token counts
# keep the standard implementation and its GEMM heuristics.
QWEN4_EXP_SM90_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # GDN fused QKVZ projection, TP=4.
    (4096, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 4, vector_width=4, static_k=2560),
    },
    # QSA fused QKV/gate + replicated indexer Q/K, TP=4.
    (4224, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=6, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=3, vector_width=2, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 4, k_unroll=1, vector_width=8),
    },
    # GDN and QSA output projections, TP=4.
    (2560, 1536): {
        1: SkinnyGemmConfig(1, 128, 4, vector_width=2, static_k=1536),
        2: SkinnyGemmConfig(2, 128, 4, vector_width=4, static_k=1536),
        4: SkinnyGemmConfig(4, 64, 4, k_unroll=6, vector_width=4),
    },
    # GDN fused B/A projection, TP=4.
    (24, 2560): {
        1: SkinnyGemmConfig(1, 128, 3, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 1, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 128, 1, vector_width=4, static_k=2560),
    },
    # Shared-expert fused gate/up projection, TP=4.
    (320, 2560): {
        1: SkinnyGemmConfig(1, 64, 2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 4, k_unroll=5, vector_width=4),
        4: SkinnyGemmConfig(4, 160, 1, k_unroll=2),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 128, 1, vector_width=4, static_k=2560),
    },
    # LM head, TP=4.
    (62080, 2560): {
        1: SkinnyGemmConfig(1, 64, 2, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 2, vector_width=2, static_k=2560),
    },
    # Final HC down projection, replicated in a TP=4 deployment.
    (320, 10240): {
        1: SkinnyGemmConfig(1, 256, 1, static_k=10240),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=10),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=10),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=10),
    },
    # Qwen4-35B-A3B TP=1. Shared-expert GEMMs overlap the routed experts on the
    # aux stream, so they only win at small M (down_proj never does).
    # linear_attn.in_proj_ba.
    (64, 2048): {
        1: SkinnyGemmConfig(1, 256, 1),
        2: SkinnyGemmConfig(2, 256, 1),
        3: SkinnyGemmConfig(3, 256, 1),
        4: SkinnyGemmConfig(4, 256, 1, k_unroll=4),
        8: SkinnyGemmConfig(8, 256, 1),
        12: SkinnyGemmConfig(12, 128, 1, k_unroll=2),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=2),
    },
    # linear_attn.in_proj_qkvz.
    (12288, 2048): {
        1: SkinnyGemmConfig(1, 256, 2, k_unroll=6, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=6, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 8, k_unroll=6, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 8, k_unroll=2, vector_width=4, static_k=2048),
    },
    # self_attn.qkv_proj + index_qk.
    (9856, 2048): {
        1: SkinnyGemmConfig(1, 256, 2),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=6, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 8, vector_width=4),
    },
    # GDN and QSA out_proj.
    (2048, 4096): {
        1: SkinnyGemmConfig(1, 256, 4),
        2: SkinnyGemmConfig(2, 256, 4),
        3: SkinnyGemmConfig(3, 128, 2),
        4: SkinnyGemmConfig(4, 128, 2),
        8: SkinnyGemmConfig(8, 128, 4, vector_width=4, static_k=4096),
    },
    # mlp.gate router.
    (256, 2048): {
        1: SkinnyGemmConfig(1, 256, 1),
        2: SkinnyGemmConfig(2, 256, 1),
        3: SkinnyGemmConfig(3, 256, 2, k_unroll=6),
        4: SkinnyGemmConfig(4, 256, 2),
        8: SkinnyGemmConfig(8, 128, 2, k_unroll=4, vector_width=4),
        12: SkinnyGemmConfig(12, 128, 2, k_unroll=2),
    },
    # shared_expert.gate_up_proj.
    (1024, 2048): {
        1: SkinnyGemmConfig(1, 256, 4, k_unroll=4),
        2: SkinnyGemmConfig(2, 256, 2, k_unroll=2, vector_width=4),
        4: SkinnyGemmConfig(4, 256, 2, vector_width=4),
    },
    # mlp.shared_expert_gate.
    (1, 2048): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=4),
        3: SkinnyGemmConfig(3, 128, 1, k_unroll=3, static_k=2048),
        4: SkinnyGemmConfig(4, 256, 1, k_unroll=6, vector_width=2, static_k=2048),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 1, k_unroll=6, static_k=2048),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=2),
    },
    # ple.kv_proj.
    (10240, 2048): {
        1: SkinnyGemmConfig(1, 256, 2),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=3, vector_width=2, static_k=2048),
    },
    # hyper_connection_mixer.down.
    (256, 8192): {
        1: SkinnyGemmConfig(1, 256, 1, k_unroll=4),
        2: SkinnyGemmConfig(2, 256, 1, k_unroll=4),
        3: SkinnyGemmConfig(3, 256, 1, k_unroll=4),
        4: SkinnyGemmConfig(4, 256, 2, k_unroll=4),
        8: SkinnyGemmConfig(8, 256, 2, k_unroll=4),
        12: SkinnyGemmConfig(12, 256, 2, k_unroll=4),
        16: SkinnyGemmConfig(16, 256, 2, k_unroll=6, static_k=8192),
    },
    # mtp.fc.
    (2048, 2048): {
        1: SkinnyGemmConfig(1, 256, 4),
        2: SkinnyGemmConfig(2, 128, 4),
        3: SkinnyGemmConfig(3, 128, 4),
        4: SkinnyGemmConfig(4, 128, 2),
        8: SkinnyGemmConfig(8, 64, 4, k_unroll=3, vector_width=4, static_k=2048),
    },
    # lm_head.
    (248320, 2048): {
        1: SkinnyGemmConfig(1, 128, 4, k_unroll=2, vector_width=4),
        2: SkinnyGemmConfig(2, 64, 4, k_unroll=2),
        3: SkinnyGemmConfig(3, 32, 4, k_unroll=2),
        4: SkinnyGemmConfig(4, 32, 4, k_unroll=2, vector_width=4),
    },
}


# B200 plans for TP=4 and TP=1; the winning configs differ from the B300 table.
QWEN4_EXP_SM100_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # GDN fused B/A projection, TP=4.
    (24, 2560): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=4, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
    },
    # Shared-expert fused gate/up projection, TP=4.
    (320, 2560): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 160, 1, k_unroll=2, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 128, 1, vector_width=4, static_k=2560),
    },
    # Final HC down projection, replicated in a TP=4 deployment.
    (320, 10240): {
        1: SkinnyGemmConfig(1, 256, 1, k_unroll=4, static_k=10240),
        2: SkinnyGemmConfig(2, 256, 1, k_unroll=4, static_k=10240),
        4: SkinnyGemmConfig(4, 256, 1, k_unroll=2),
        8: SkinnyGemmConfig(8, 256, 1),
    },
    # GDN and QSA output projections, TP=4.
    (2560, 1536): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, vector_width=4, static_k=1536),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, static_k=1536),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=2, static_k=1536),
    },
    # QSA fused QKV/gate + replicated indexer Q/K, TP=4.
    (4224, 2560): {
        1: SkinnyGemmConfig(1, 128, 4, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 4, vector_width=4, static_k=2560),
    },
    # GDN fused QKVZ projection, TP=4.
    (4096, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2560),
    },
    # LM head, TP=4.
    (62080, 2560): {
        1: SkinnyGemmConfig(1, 160, 2, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 160, 4, k_unroll=2),
    },
    # Router, replicated at every TP size.
    (512, 2560): {
        1: SkinnyGemmConfig(1, 256, 1, k_unroll=4, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 2, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2560),
    },
    # GDN fused B/A projection, TP=8.
    (12, 2560): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2560),
    },
    # Shared-expert fused gate/up projection, TP=8.
    (160, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 160, 2, k_unroll=2, static_k=2560),
        4: SkinnyGemmConfig(4, 160, 1, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2560),
    },
    # GDN fused QKVZ projection, TP=8.
    (2048, 2560): {
        1: SkinnyGemmConfig(1, 160, 2, static_k=2560),
        2: SkinnyGemmConfig(2, 160, 2, static_k=2560),
        4: SkinnyGemmConfig(4, 160, 2, static_k=2560),
    },
    # GDN and QSA output projections, TP=8.
    (2560, 768): {
        1: SkinnyGemmConfig(1, 32, 4, vector_width=4, static_k=768),
        2: SkinnyGemmConfig(2, 64, 4, k_unroll=2, vector_width=4, static_k=768),
        4: SkinnyGemmConfig(4, 32, 2, k_unroll=4, vector_width=4, static_k=768),
    },
    # QSA fused QKV/gate + replicated KV and indexer Q/K, TP=8.
    (2688, 2560): {
        1: SkinnyGemmConfig(1, 160, 2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 160, 2, static_k=2560),
        4: SkinnyGemmConfig(4, 32, 2, static_k=2560),
    },
    # LM head, TP=8.
    (31040, 2560): {
        1: SkinnyGemmConfig(1, 160, 2, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 160, 4, k_unroll=2),
        4: SkinnyGemmConfig(4, 32, 2, k_unroll=4, vector_width=4),
    },
    # GDN fused B/A projection, TP=1.
    (96, 2560): {
        1: SkinnyGemmConfig(1, 128, 4, k_unroll=2, vector_width=2, static_k=2560),
    },
    # Shared-expert fused gate/up projection, TP=1.
    (1280, 2560): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, static_k=2560),
    },
    # Shared-expert down projection, TP=1.
    (2560, 640): {
        1: SkinnyGemmConfig(1, 160, 4, k_unroll=2, vector_width=4),
        2: SkinnyGemmConfig(2, 160, 4, vector_width=4),
    },
    # GDN and QSA output projections, TP=1.
    (2560, 6144): {
        1: SkinnyGemmConfig(1, 256, 2, k_unroll=2, static_k=6144),
        2: SkinnyGemmConfig(2, 128, 2, static_k=6144),
    },
    # GDN fused B/A projection, TP=2.
    (48, 2560): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 1, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 160, 1, k_unroll=2, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2560),
    },
    # Shared-expert fused gate/up projection, TP=2.
    (640, 2560): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 160, 2, k_unroll=2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 160, 1, k_unroll=4, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2560),
    },
    # GDN fused QKVZ projection, TP=2.
    (8192, 2560): {
        1: SkinnyGemmConfig(1, 32, 4, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=4, vector_width=4, static_k=2560),
    },
    # GDN and QSA output projections, TP=2.
    (2560, 3072): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=4, static_k=3072),
        2: SkinnyGemmConfig(2, 128, 2, vector_width=4, static_k=3072),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=2),
    },
    # QSA fused QKV/gate + KV and replicated indexer Q/K, TP=2.
    (7296, 2560): {
        1: SkinnyGemmConfig(1, 160, 2, k_unroll=2),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, vector_width=4, static_k=2560),
    },
    # LM head, TP=2.
    (124160, 2560): {
        1: SkinnyGemmConfig(1, 160, 2, k_unroll=2),
        2: SkinnyGemmConfig(2, 160, 4, k_unroll=2),
    },
}


# DGX Spark (GB10) plans for TP=1 and TP=2 local shapes.
QWEN4_EXP_SM121_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # Shared-expert gate.
    (1, 2560): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=2, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 1, vector_width=2, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 128, 1, vector_width=4, static_k=2560),
    },
    # GDN fused B/A projection, TP=2.
    (48, 2560): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=4, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
    },
    # GDN fused B/A projection.
    (96, 2560): {
        1: SkinnyGemmConfig(1, 128, 4, k_unroll=2, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 4, vector_width=2, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 4, vector_width=2, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 4, k_unroll=2, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 64, 1),
    },
    # Router.
    (512, 2560): {
        1: SkinnyGemmConfig(1, 256, 1, k_unroll=4, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 256, 1, k_unroll=4, vector_width=2, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=2, static_k=2560),
        8: SkinnyGemmConfig(8, 64, 2, static_k=2560),
        16: SkinnyGemmConfig(16, 64, 2, k_unroll=2, static_k=2560),
    },
    # Shared-expert fused gate/up, TP=2; retain after indexer fusion.
    (640, 2560): {
        1: SkinnyGemmConfig(1, 256, 1, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 256, 1, vector_width=2, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 64, 1, static_k=2560),
    },
    # Shared-expert fused gate/up projection.
    (1280, 2560): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 1, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=2, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=2, vector_width=2, static_k=2560),
        16: SkinnyGemmConfig(16, 32, 1, k_unroll=2, static_k=2560),
    },
    # Shared-expert down projection.
    (2560, 640): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=4, vector_width=2, static_k=640),
        2: SkinnyGemmConfig(2, 64, 1, vector_width=2, static_k=640),
        4: SkinnyGemmConfig(4, 64, 1, vector_width=2, static_k=640),
        8: SkinnyGemmConfig(8, 32, 1, k_unroll=4, vector_width=4, static_k=640),
        16: SkinnyGemmConfig(16, 32, 1, k_unroll=2, vector_width=4, static_k=640),
    },
    # GDN and QSA output projections, TP=2.
    (2560, 3072): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, vector_width=4, static_k=3072),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, static_k=3072),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=2, static_k=3072),
    },
    # GDN and QSA output projections.
    (2560, 6144): {
        1: SkinnyGemmConfig(1, 64, 2, vector_width=4, static_k=6144),
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=4, vector_width=4, static_k=6144),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=4, vector_width=4, static_k=6144),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=2, static_k=6144),
        16: SkinnyGemmConfig(16, 32, 1, static_k=6144),
    },
    # QSA fused QKV/gate projection, TP=2 (LoRA keeps the indexer projection separate).
    (6656, 2560): {
        1: SkinnyGemmConfig(1, 128, 4, k_unroll=2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 4, k_unroll=2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2560),
    },
    # QSA fused QKV/gate + replicated indexer Q/K projection, TP=2.
    (7296, 2560): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=2, static_k=2560),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=2, static_k=2560),
        8: SkinnyGemmConfig(8, 32, 1, vector_width=2, static_k=2560),
        16: SkinnyGemmConfig(16, 32, 4, vector_width=2, static_k=2560),
    },
    # GDN fused QKVZ projection, TP=2.
    (8192, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2560),
    },
    # HC up projection.
    (10240, 320): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, vector_width=2, static_k=320),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=2, static_k=320),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=2, vector_width=2, static_k=320),
        8: SkinnyGemmConfig(8, 32, 1, vector_width=2, static_k=320),
    },
    # QSA fused QKV/gate + replicated indexer Q/K projection.
    (13952, 2560): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 64, 1, vector_width=2, static_k=2560),
        16: SkinnyGemmConfig(16, 32, 1, k_unroll=2, vector_width=4, static_k=2560),
    },
    # GDN fused QKVZ projection.
    (16384, 2560): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=4, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=2, static_k=2560),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=2, vector_width=2, static_k=2560),
        8: SkinnyGemmConfig(8, 64, 1, vector_width=2, static_k=2560),
        16: SkinnyGemmConfig(16, 32, 1, k_unroll=2, vector_width=2, static_k=2560),
    },
    # LM head, TP=2.
    (124160, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2),
    },
    # --- Qwen4-35B-A3B (hidden_size=2048) TP=1 and TP=2 shapes ---
    # shared_expert.down_proj (TP=2).
    (2048, 256): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=2, static_k=256),
        2: SkinnyGemmConfig(2, 64, 1, vector_width=2, static_k=256),
        3: SkinnyGemmConfig(3, 64, 1, vector_width=2, static_k=256),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=2, vector_width=2),
        6: SkinnyGemmConfig(6, 32, 1, k_unroll=2, vector_width=4),
        8: SkinnyGemmConfig(8, 32, 1, k_unroll=2, vector_width=4),
        12: SkinnyGemmConfig(12, 32, 1, k_unroll=2, vector_width=4),
        16: SkinnyGemmConfig(16, 32, 1, k_unroll=2, vector_width=4),
    },
    # hyperconnection.up.
    (8192, 256): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=2, static_k=256),
        2: SkinnyGemmConfig(2, 64, 1, vector_width=2, static_k=256),
        3: SkinnyGemmConfig(3, 32, 1, vector_width=2, static_k=256),
        4: SkinnyGemmConfig(4, 64, 1, vector_width=2, static_k=256),
        6: SkinnyGemmConfig(6, 32, 1, vector_width=2, static_k=256),
        8: SkinnyGemmConfig(8, 32, 1, k_unroll=2, vector_width=4),
        12: SkinnyGemmConfig(12, 32, 1, k_unroll=2, vector_width=4),
    },
    # shared_expert.down_proj (TP=1).
    (2048, 512): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=2, static_k=512),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=2, static_k=512),
        3: SkinnyGemmConfig(3, 32, 2, vector_width=2, static_k=512),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=2, static_k=512),
        6: SkinnyGemmConfig(6, 32, 1, vector_width=2, static_k=512),
        8: SkinnyGemmConfig(8, 32, 1, vector_width=2, static_k=512),
        12: SkinnyGemmConfig(12, 32, 1, vector_width=2, static_k=512),
        16: SkinnyGemmConfig(16, 32, 1, k_unroll=2),
    },
    # mlp.shared_expert_gate.
    (1, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 256, 1, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 256, 1, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 128, 1, vector_width=2, static_k=2048),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 1, vector_width=4, static_k=2048),
    },
    # linear_attn.in_proj_ba (TP=2).
    (32, 2048): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 128, 2, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 256, 1, k_unroll=2, vector_width=4),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=4),
        6: SkinnyGemmConfig(6, 128, 1, k_unroll=2),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=2),
        12: SkinnyGemmConfig(12, 128, 1),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=4, vector_width=4),
    },
    # linear_attn.in_proj_ba (TP=1).
    (64, 2048): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 256, 1, k_unroll=2, vector_width=4),
        3: SkinnyGemmConfig(3, 256, 1, k_unroll=2, vector_width=4),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=4),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=4),
        8: SkinnyGemmConfig(8, 64, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 1),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=4, vector_width=4),
    },
    # mlp.gate router.
    (256, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, vector_width=2, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, vector_width=2, static_k=2048),
        6: SkinnyGemmConfig(6, 128, 1, vector_width=2, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, static_k=2048),
        12: SkinnyGemmConfig(12, 32, 1, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 1, vector_width=4, static_k=2048),
    },
    # shared_expert.gate_up_proj (TP=2).
    (512, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, vector_width=2, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, vector_width=2, static_k=2048),
        6: SkinnyGemmConfig(6, 128, 1, vector_width=2, static_k=2048),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=2, static_k=2048),
        12: SkinnyGemmConfig(12, 32, 1, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 1, static_k=2048),
    },
    # shared_expert.gate_up (TP=1) / mtp.fc (TP=2).
    (1024, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, vector_width=2, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, vector_width=2, static_k=2048),
        6: SkinnyGemmConfig(6, 128, 1, vector_width=2, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, static_k=2048),
        12: SkinnyGemmConfig(12, 32, 1, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 1, static_k=2048),
    },
    # GDN+QSA out_proj + PLE kv_proj (TP=2) / mtp.fc (TP=1).
    (2048, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, vector_width=2, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, vector_width=2, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 1, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 1, static_k=2048),
    },
    # ple.kv_proj (TP=1).
    (4096, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 1, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 1, static_k=2048),
    },
    # self_attn.qkv_proj unmerged (TP=2).
    (4608, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, vector_width=2, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, vector_width=2, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 1, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 1, static_k=2048),
    },
    # self_attn.qkv_proj + index_qk (TP=2).
    (5248, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, vector_width=2, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, vector_width=2, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 1, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 1, static_k=2048),
    },
    # linear_attn.in_proj_qkvz (TP=2).
    (6144, 2048): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 1, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, vector_width=2, static_k=2048),
        16: SkinnyGemmConfig(16, 64, 1, vector_width=2, static_k=2048),
    },
    # self_attn.qkv_proj unmerged (TP=1).
    (9216, 2048): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 1, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, vector_width=2, static_k=2048),
        16: SkinnyGemmConfig(16, 64, 1, vector_width=2, static_k=2048),
    },
    # self_attn.qkv_proj + index_qk (TP=1).
    (9856, 2048): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 1, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, vector_width=2, static_k=2048),
        16: SkinnyGemmConfig(16, 64, 1, vector_width=2, static_k=2048),
    },
    # linear_attn.in_proj_qkvz (TP=1).
    (12288, 2048): {
        1: SkinnyGemmConfig(1, 32, 4, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, vector_width=2, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=2, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 1, vector_width=2, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, vector_width=2, static_k=2048),
        16: SkinnyGemmConfig(16, 64, 1, vector_width=2, static_k=2048),
    },
    # lm_head (TP=2).
    (124160, 2048): {
        1: SkinnyGemmConfig(1, 256, 1, vector_width=2, static_k=2048),
        8: SkinnyGemmConfig(8, 256, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 64, 1, vector_width=2, static_k=2048),
    },
    # lm_head (TP=1).
    (248320, 2048): {
        1: SkinnyGemmConfig(1, 256, 1, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 256, 1, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 256, 1, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 256, 1, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 256, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, static_k=2048),
        16: SkinnyGemmConfig(16, 128, 1, static_k=2048),
    },
    # GDN+QSA out_proj (TP=1).
    (2048, 4096): {
        1: SkinnyGemmConfig(1, 256, 1, vector_width=2, static_k=4096),
        2: SkinnyGemmConfig(2, 256, 1, vector_width=2, static_k=4096),
        3: SkinnyGemmConfig(3, 32, 1, static_k=4096),
        4: SkinnyGemmConfig(4, 256, 1, vector_width=2, static_k=4096),
        6: SkinnyGemmConfig(6, 64, 1, vector_width=4, static_k=4096),
        8: SkinnyGemmConfig(8, 64, 1, static_k=4096),
        12: SkinnyGemmConfig(12, 128, 1, vector_width=4, static_k=4096),
        16: SkinnyGemmConfig(16, 64, 2, static_k=4096),
    },
    # hyper_connection_mixer.down.
    (256, 8192): {
        1: SkinnyGemmConfig(1, 128, 2, static_k=8192),
        2: SkinnyGemmConfig(2, 256, 1, vector_width=4, static_k=8192),
        3: SkinnyGemmConfig(3, 256, 1, vector_width=4, static_k=8192),
        4: SkinnyGemmConfig(4, 256, 1, vector_width=4, static_k=8192),
        6: SkinnyGemmConfig(6, 256, 1, vector_width=4, static_k=8192),
        8: SkinnyGemmConfig(8, 128, 2, static_k=8192),
        12: SkinnyGemmConfig(12, 128, 2, static_k=8192),
        16: SkinnyGemmConfig(16, 128, 2, vector_width=4, static_k=8192),
    },
    # LM head.
    (248320, 2560): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 64, 1, k_unroll=2, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
    },
}


QWEN4_EXP_SM120_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # --- TP=1 shapes on SM120 (RTX PRO 6000 Blackwell) ---
    # Shared-expert scalar gate (dispatches M <= 8 to _qwen4_dot_n1_k2048_kernel).
    (1, 2048): {},
    # Final HyperConnection mixer down projection (dispatches M <= 64 to BN=32 TC Triton).
    (256, 8192): {},
    # GDN fused B/A projection (avoids SM80 cutlass_80_wmma grid=[4,1,1] fallback).
    (64, 2048): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=4, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=4, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 2, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 4, k_unroll=2, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 4, k_unroll=2, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 64, 4, k_unroll=2, vector_width=4, static_k=2048),
    },
    # MoE router gate (avoids SM80 cutlass_80_wmma grid=[8,2,1] critical-path stall).
    (256, 2048): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 4, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 128, 2, k_unroll=4, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 2, k_unroll=2, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 128, 2, k_unroll=2, vector_width=4, static_k=2048),
    },
    # Shared-expert fused gate/up projection.
    (1024, 2048): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, k_unroll=4, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 128, 1, k_unroll=4, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
    },
    # GDN and QSA output projections.
    (2048, 4096): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=4, vector_width=4, static_k=4096),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=2, vector_width=4, static_k=4096),
        3: SkinnyGemmConfig(3, 64, 2, k_unroll=4, vector_width=4, static_k=4096),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=4096),
        6: SkinnyGemmConfig(6, 64, 2, k_unroll=4, vector_width=4, static_k=4096),
        8: SkinnyGemmConfig(8, 64, 2, k_unroll=4, vector_width=4, static_k=4096),
    },
    # QSA fused QKV/gate + indexer Q/K projection (8192 + 512 + 512 + 640 = 9856).
    (9856, 2048): {
        1: SkinnyGemmConfig(1, 64, 4, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=4, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 2, k_unroll=4, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2048),
    },
    # GDN fused QKVZ projection.
    (12288, 2048): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=4, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 2, k_unroll=4, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2048),
    },
    # LM head (TP1: 248320 x 2048).
    (248320, 2048): {
        1: SkinnyGemmConfig(1, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=4, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
    },
    # --- TP=2 sharded shapes on SM120 ---
    # GDN fused B/A projection (TP2: 64 / 2 = 32).
    (32, 2048): {
        2: SkinnyGemmConfig(2, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 2, k_unroll=4, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 32, 1, k_unroll=4, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 2, k_unroll=4, vector_width=4, static_k=2048),
    },
    # Shared-expert fused gate/up projection (TP2: 1024 / 2 = 512).
    (512, 2048): {
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=4, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 64, 1, k_unroll=4, vector_width=4, static_k=2048),
    },
    # GDN/QSA output projections (TP2: K = 4096 / 2 = 2048) and MTP fc layers.
    (2048, 2048): {
        1: SkinnyGemmConfig(1, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=4, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 2, k_unroll=4, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 64, 4, k_unroll=2, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 4, k_unroll=4, vector_width=4, static_k=2048),
    },
    # QSA fused QKV/gate + replicated indexer Q/K projection (TP2: 9216/2 + 640 = 5248).
    (5248, 2048): {
        2: SkinnyGemmConfig(2, 128, 4, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 2, k_unroll=4, vector_width=4, static_k=2048),
    },
    # GDN fused QKVZ projection (TP2: 12288 / 2 = 6144).
    (6144, 2048): {
        1: SkinnyGemmConfig(1, 32, 4, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 4, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2048),
    },
    # LM head (TP2: 248320 / 2 = 124160).
    (124160, 2048): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=4, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=4, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=4, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=4, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 64, 1, k_unroll=4, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, k_unroll=4, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
    },
}


# A800 (SM80) plans for Qwen4-35B-A3B TP=1, selected by CUDA graph replay
# measurements over M={1, 2, 3, 4, 6, 8, 12, 16}. Only points that beat
# F.linear in both hot-cache and L2-flush measurements without aux-stream
# contention against routed MoE experts are retained.
QWEN4_EXP_SM80_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # mlp.shared_expert_gate.
    (1, 2048): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=2, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 1, k_unroll=2, vector_width=4, static_k=2048),
    },
    # linear_attn.in_proj_ba.
    (64, 2048): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 128, 1, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 1, k_unroll=2, vector_width=4, static_k=2048),
    },
    # mlp.gate router.
    (256, 2048): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=2, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=2, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 1, k_unroll=2, vector_width=4, static_k=2048),
    },
    # shared_expert.gate_up_proj.
    (1024, 2048): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, k_unroll=2, static_k=2048),
    },
    # shared_expert.down_proj (small M only to avoid aux-stream MoE contention).
    (2048, 512): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, vector_width=4, static_k=512),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=512),
        3: SkinnyGemmConfig(3, 32, 1, k_unroll=2, vector_width=4, static_k=512),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=2, vector_width=4, static_k=512),
    },
    # mtp.fc.
    (2048, 2048): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
    },
    # GDN and QSA out_proj.
    (2048, 4096): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, vector_width=4, static_k=4096),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=4096),
    },
    # self_attn.qkv_proj + index_qk.
    (9856, 2048): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
    },
    # linear_attn.in_proj_qkvz.
    (12288, 2048): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
    },
    # hyper_connection_mixer.down.
    (256, 8192): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, static_k=8192),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=2, static_k=8192),
        3: SkinnyGemmConfig(3, 128, 1, k_unroll=2, static_k=8192),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=2, static_k=8192),
    },
    # lm_head.
    (248320, 2048): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=2, static_k=2048),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, static_k=2048),
    },
}


# Ada (RTX 4090 / SM89) plans for Qwen4-35B-A3B TP=1. Shared-expert GEMMs
# overlap routed MoE on the aux stream and are omitted based on E2E ablation.
QWEN4_EXP_SM89_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # linear_attn.in_proj_ba.
    (64, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, static_k=2048),
        3: SkinnyGemmConfig(3, 256, 1, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, static_k=2048),
        6: SkinnyGemmConfig(6, 256, 1, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 1, static_k=2048),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=2),
    },
    # linear_attn.in_proj_qkvz.
    (12288, 2048): {
        2: SkinnyGemmConfig(2, 256, 1, vector_width=4),
        3: SkinnyGemmConfig(3, 32, 2, k_unroll=6),
        4: SkinnyGemmConfig(4, 32, 1),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=4, vector_width=4),
        8: SkinnyGemmConfig(8, 32, 1),
        12: SkinnyGemmConfig(12, 32, 1),
        16: SkinnyGemmConfig(16, 32, 2, vector_width=4, static_k=2048),
    },
    # GDN and QSA out_proj.
    (2048, 4096): {
        1: SkinnyGemmConfig(1, 256, 1, k_unroll=3, vector_width=4),
        2: SkinnyGemmConfig(2, 256, 1, vector_width=4),
        3: SkinnyGemmConfig(3, 256, 1, k_unroll=3, vector_width=4),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=2),
        6: SkinnyGemmConfig(6, 128, 1, k_unroll=2, vector_width=4),
        8: SkinnyGemmConfig(8, 32, 1),
        12: SkinnyGemmConfig(12, 32, 2, k_unroll=4, vector_width=4),
        16: SkinnyGemmConfig(16, 32, 2, k_unroll=3),
    },
    # mlp.gate router.
    (256, 2048): {
        1: SkinnyGemmConfig(1, 256, 1, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, k_unroll=2, vector_width=4),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=2, vector_width=4),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=4),
        8: SkinnyGemmConfig(8, 128, 4),
        12: SkinnyGemmConfig(12, 128, 1, static_k=2048),
    },
    # hyper_connection.input_mix_weight_up.
    (8192, 256): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=4, static_k=256),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=4, static_k=256),
        3: SkinnyGemmConfig(3, 32, 1, vector_width=4, static_k=256),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=2, static_k=256),
        6: SkinnyGemmConfig(6, 32, 1),
        8: SkinnyGemmConfig(8, 32, 1, vector_width=4, static_k=256),
    },
    # hyper_connection_mixer.down.
    (256, 8192): {
        1: SkinnyGemmConfig(1, 256, 1),
        2: SkinnyGemmConfig(2, 128, 1, static_k=8192),
        3: SkinnyGemmConfig(3, 256, 1),
        4: SkinnyGemmConfig(4, 256, 1, k_unroll=2),
        6: SkinnyGemmConfig(6, 128, 1, static_k=8192),
        8: SkinnyGemmConfig(8, 256, 4, static_k=8192),
    },
    # mtp.fc.
    (2048, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=2, vector_width=4),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=3, vector_width=4),
        3: SkinnyGemmConfig(3, 32, 1, k_unroll=3),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=3),
        6: SkinnyGemmConfig(6, 32, 1, k_unroll=2, vector_width=4),
        8: SkinnyGemmConfig(8, 32, 1, k_unroll=2, vector_width=4),
        12: SkinnyGemmConfig(12, 32, 1, k_unroll=2, vector_width=4),
        16: SkinnyGemmConfig(16, 32, 2),
    },
}


QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY: dict[
    tuple[int, int] | None, dict[tuple[int, int], dict[int, SkinnyGemmConfig]]
] = {
    (10, 3): QWEN4_EXP_SM103_GEMM_PLANS,
    (10, 0): QWEN4_EXP_SM100_GEMM_PLANS,
    (9, 0): QWEN4_EXP_SM90_GEMM_PLANS,
    (8, 9): QWEN4_EXP_SM89_GEMM_PLANS,
    (8, 0): QWEN4_EXP_SM80_GEMM_PLANS,
    (12, 0): QWEN4_EXP_SM120_GEMM_PLANS,
    (12, 1): QWEN4_EXP_SM121_GEMM_PLANS,
}


def _is_packed_row_major(tensor: torch.Tensor) -> bool:
    return tensor.dim() == 2 and tensor.stride() == (tensor.shape[1], 1)


def _runtime_ok(
    x: torch.Tensor, weight: torch.Tensor, config: SkinnyGemmConfig
) -> bool:
    return (
        not envs.VLLM_BATCH_INVARIANT
        and x.dim() == 2
        and row_stride_ok(x, config)
        and _is_packed_row_major(weight)
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_cuda
        and weight.is_cuda
        and x.device == weight.device
        and x.shape[1] == weight.shape[1]
    )


class _Qwen4ExpLowLatencyApply:
    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if bias is None and not envs.VLLM_BATCH_INVARIANT:
            return torch.ops.vllm.qwen4_exp_low_latency_gemm(x, layer.weight)
        return super().apply(layer, x, bias)  # type: ignore[misc]


class Qwen4ExpLowLatencyLinearMethod(_Qwen4ExpLowLatencyApply, UnquantizedLinearMethod):
    pass


class Qwen4ExpLowLatencyEmbeddingMethod(
    _Qwen4ExpLowLatencyApply, UnquantizedEmbeddingMethod
):
    pass


@triton.jit
def _qwen4_dot_n1_k2048_kernel(
    X,
    W,
    Y,
    stride_xm,
    BLOCK_K: tl.constexpr,
):
    m = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    x = tl.load(X + m.to(tl.int64) * stride_xm + offs_k).to(tl.float32)
    w = tl.load(W + offs_k).to(tl.float32)
    acc = tl.sum(x * w, axis=0)
    tl.store(Y + m, acc.to(Y.dtype.element_ty))


@triton.jit(do_not_specialize=["M"])
def _qwen4_tc_gemm_nosplit_kernel(
    X,
    W,
    Y,
    M,
    stride_xm,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    row_mask = rows < M

    x_ptrs = X + rows[:, None].to(tl.int64) * stride_xm + offs_k[None, :]
    w_ptrs = W + cols[None, :].to(tl.int64) * K + offs_k[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        w = tl.load(w_ptrs)
        x = tl.load(x_ptrs, mask=row_mask[:, None], other=0.0)
        acc = tl.dot(x, w, acc)
        x_ptrs += BK
        w_ptrs += BK
    tl.store(
        Y + rows[:, None].to(tl.int64) * N + cols[None, :],
        acc.to(Y.dtype.element_ty),
        mask=row_mask[:, None],
    )


@triton.jit(do_not_specialize=["M"])
def _qwen4_tc_gemm_splitk_partial_kernel(
    X,
    W,
    P,
    M,
    stride_xm,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    K_PER_SPLIT: tl.constexpr,
):
    pid_n = tl.program_id(0)
    s = tl.program_id(1)
    rows = tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    k_start = s * K_PER_SPLIT
    offs_k = k_start + tl.arange(0, BK)
    row_mask = rows < M

    x_ptrs = X + rows[:, None].to(tl.int64) * stride_xm + offs_k[None, :]
    w_ptrs = W + cols[None, :].to(tl.int64) * K + offs_k[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K_PER_SPLIT, BK):
        w = tl.load(w_ptrs)
        x = tl.load(x_ptrs, mask=row_mask[:, None], other=0.0)
        acc = tl.dot(x, w, acc)
        x_ptrs += BK
        w_ptrs += BK
    p_ptrs = (
        P
        + (s.to(tl.int64) * tl.full((), M, tl.int64) + rows[:, None].to(tl.int64)) * N
        + cols[None, :]
    )
    tl.store(p_ptrs, acc, mask=row_mask[:, None])


@triton.jit(do_not_specialize=["M"])
def _qwen4_tc_gemm_splitk_reduce_kernel(
    P,
    Y,
    M,
    N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    m = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    base = m.to(tl.int64) * N + cols
    step = tl.full((), M, tl.int64) * N
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(P + base + s * step)
    tl.store(Y + base, acc.to(Y.dtype.element_ty))


# Heavy-bandwidth SM120 BF16 shapes for M <= 64 where CuteSkinnyGemm has no plan,
# standardized on BN=32 (0 spills, 24 KiB SMEM); discrete router/decay gates
# (256, 2048) and (64, 2048) stay on unsplit cuBLAS above their CuteSkinnyGemm M.
_TRITON_SM120_SHAPES: dict[tuple[int, int], tuple[int, int, int, int]] = {
    (2048, 4096): (32, 2, 32, 2),
    (2048, 2048): (32, 1, 32, 1),
    (256, 8192): (32, 2, 32, 2),
    (1024, 2048): (32, 1, 32, 1),
}


def _triton_gemm_ok(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        HAS_TRITON
        and not envs.VLLM_BATCH_INVARIANT
        and x.dim() == 2
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and _is_packed_row_major(weight)
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_cuda
        and weight.is_cuda
        and x.device == weight.device
        and x.shape[1] == weight.shape[1]
    )


@functools.cache
def _zero_bias(n: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.zeros(n, dtype=dtype, device=device)


def _qwen4_exp_low_latency_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    m = x.shape[0]
    n, k = weight.shape[0], weight.shape[1]
    cap = current_platform.get_device_capability()
    if cap == (12, 0) and n == 1 and k == 2048 and 1 <= m <= 8 and _triton_gemm_ok(x, weight):
        out = x.new_empty((m, 1))
        _qwen4_dot_n1_k2048_kernel[(m,)](
            x,
            weight,
            out,
            x.stride(0),
            BLOCK_K=2048,
            num_warps=8,
            num_stages=1,
        )
        return out

    plans = QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY.get(cap, {})
    plan = plans.get((n, k))
    config = None if plan is None else plan.get(m)
    if (
        config is not None
        and _runtime_ok(x, weight, config)
        and shape_dynamic_skinny_gemm.is_available()
    ):
        return shape_dynamic_skinny_gemm(x, weight, config)

    tc_spec = _TRITON_SM120_SHAPES.get((n, k)) if cap == (12, 0) else None
    if tc_spec is not None and 1 <= m <= 64 and _triton_gemm_ok(x, weight):
        bm = 16 if m <= 16 else (32 if m <= 32 else 64)
        bn, split_k = (tc_spec[0], tc_spec[1]) if m <= 32 else (tc_spec[2], tc_spec[3])
        out = x.new_empty((m, n))
        if split_k == 1:
            _qwen4_tc_gemm_nosplit_kernel[(n // bn, 1)](
                x,
                weight,
                out,
                m,
                x.stride(0),
                N=n,
                K=k,
                BM=bm,
                BN=bn,
                BK=128,
                num_warps=4,
                num_stages=3,
            )
            return out
        partials = torch.empty((split_k, m, n), dtype=torch.float32, device=x.device)
        _qwen4_tc_gemm_splitk_partial_kernel[(n // bn, split_k)](
            x,
            weight,
            partials,
            m,
            x.stride(0),
            N=n,
            K=k,
            BM=bm,
            BN=bn,
            BK=128,
            K_PER_SPLIT=k // split_k,
            num_warps=4,
            num_stages=3,
        )
        red_bn = 64 if n % 64 == 0 else n
        _qwen4_tc_gemm_splitk_reduce_kernel[(m, n // red_bn)](
            partials,
            out,
            m,
            N=n,
            SPLIT_K=split_k,
            BLOCK_N=red_bn,
            num_warps=2,
            num_stages=1,
        )
        return out
    # SM120 BF16 TP1 lm_head: at M=17..31 cuBLAS picks an nvjet kernel that takes
    # ~2 ms vs ~0.7 ms (still in cuBLAS 13.10). A 1-D bias routes F.linear through
    # cuBLASLt, which is faster up to M=127 and 3-7% slower from M=128 (cuBLAS 13.4).
    if (
        not envs.VLLM_BATCH_INVARIANT
        and current_platform.get_device_capability() == (12, 0)
        and x.dim() == 2
        and 17 <= x.shape[0] < 128
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_cuda
        and weight.is_cuda
        and weight.shape == (248320, 2048)
    ):
        bias = _zero_bias(weight.shape[0], weight.dtype, weight.device)
        return torch.nn.functional.linear(x, weight, bias)
    return torch.nn.functional.linear(x, weight)


def _qwen4_exp_low_latency_gemm_fake(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


direct_register_custom_op(
    op_name="qwen4_exp_low_latency_gemm",
    op_func=_qwen4_exp_low_latency_gemm,
    fake_impl=_qwen4_exp_low_latency_gemm_fake,
)


def enable_qwen4_exp_low_latency_gemm(
    module: nn.Module,
    dtype: torch.dtype,
) -> None:
    plans = QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY.get(
        current_platform.get_device_capability(), {}
    )
    if dtype != torch.bfloat16 or not plans:
        return
    if not shape_dynamic_skinny_gemm.is_available():
        return

    warmup_configs: set[SkinnyGemmConfig] = set()
    for child in module.modules():
        is_linear = (
            isinstance(child, LinearBase)
            and type(child.quant_method) is UnquantizedLinearMethod
        )
        # ModelOpt gives an excluded head UnquantizedLinearMethod.
        is_head = isinstance(child, ParallelLMHead) and type(child.quant_method) in (
            UnquantizedEmbeddingMethod,
            UnquantizedLinearMethod,
        )
        if not (is_linear or is_head):
            continue
        weight = getattr(child, "weight", None)
        if weight is None or weight.dim() != 2:
            continue
        plan = plans.get((weight.shape[0], weight.shape[1]))
        if plan is None:
            continue
        if is_linear:
            child.quant_method = Qwen4ExpLowLatencyLinearMethod()
        else:
            child.quant_method = Qwen4ExpLowLatencyEmbeddingMethod()
        warmup_configs.update(plan.values())

    if warmup_configs:
        shape_dynamic_skinny_gemm.request_warmup_configs(dtype, warmup_configs)
