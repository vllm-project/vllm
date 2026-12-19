# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import NamedTuple

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability

logger = init_logger(__name__)


class _MatmulMConfig(NamedTuple):
    block_m: int
    block_n: int
    num_warps: int
    num_stages: int
    group_m: int = 8


class _MatmulShapeConfig(NamedTuple):
    block_k: int
    m_buckets: tuple[tuple[int, _MatmulMConfig], ...]
    # K is summed as split_k fixed chunks added in order, so M never changes bits.
    split_k: int = 1
    # Up to this M, each chunk gets its own CTA and a second kernel adds them.
    m_split: int = 64


_BATCH_INVARIANT_MATMUL_TUNED_CONFIGS: dict[
    str, dict[tuple[int, int], _MatmulShapeConfig]
] = {
    "ampere": {
        (6144, 4096): _MatmulShapeConfig(
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 64, 4, 5)),
                (4, _MatmulMConfig(16, 64, 4, 5)),
                (8, _MatmulMConfig(16, 64, 8, 5)),
                (16, _MatmulMConfig(16, 64, 4, 4)),
                (32, _MatmulMConfig(32, 64, 4, 5)),
                (64, _MatmulMConfig(64, 128, 4, 3)),
                (96, _MatmulMConfig(32, 256, 4, 3)),
                (128, _MatmulMConfig(64, 128, 4, 4)),
                (192, _MatmulMConfig(32, 128, 4, 4)),
                (256, _MatmulMConfig(128, 128, 4, 3)),
                (320, _MatmulMConfig(64, 128, 4, 4)),
                (512, _MatmulMConfig(128, 128, 4, 3)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (4096, 4096): _MatmulShapeConfig(
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 64, 4, 5)),
                (4, _MatmulMConfig(16, 64, 4, 5)),
                (8, _MatmulMConfig(16, 64, 4, 5)),
                (16, _MatmulMConfig(16, 64, 4, 5)),
                (32, _MatmulMConfig(32, 128, 4, 4)),
                (64, _MatmulMConfig(32, 128, 4, 4)),
                (96, _MatmulMConfig(32, 128, 4, 4)),
                (128, _MatmulMConfig(64, 128, 4, 3)),
                (192, _MatmulMConfig(64, 128, 4, 4)),
                (256, _MatmulMConfig(128, 128, 4, 3)),
                (320, _MatmulMConfig(64, 128, 4, 4)),
                (512, _MatmulMConfig(64, 128, 4, 4)),
                (1024, _MatmulMConfig(128, 64, 4, 4)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (24576, 4096): _MatmulShapeConfig(
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 256, 4, 3)),
                (4, _MatmulMConfig(16, 128, 4, 5)),
                (8, _MatmulMConfig(16, 256, 4, 3)),
                (16, _MatmulMConfig(16, 256, 4, 3)),
                (32, _MatmulMConfig(32, 256, 4, 3)),
                (64, _MatmulMConfig(64, 128, 4, 4)),
                (96, _MatmulMConfig(128, 128, 4, 3)),
                (128, _MatmulMConfig(128, 128, 4, 3)),
                (192, _MatmulMConfig(64, 128, 8, 4)),
                (256, _MatmulMConfig(128, 128, 4, 3)),
                (320, _MatmulMConfig(64, 128, 4, 4)),
                (512, _MatmulMConfig(128, 128, 4, 3)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (4096, 12288): _MatmulShapeConfig(
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 64, 4, 5)),
                (4, _MatmulMConfig(16, 64, 4, 4)),
                (8, _MatmulMConfig(16, 64, 4, 5)),
                (16, _MatmulMConfig(16, 64, 4, 5)),
                (32, _MatmulMConfig(16, 128, 4, 4)),
                (64, _MatmulMConfig(64, 64, 4, 5)),
                (96, _MatmulMConfig(32, 128, 4, 4)),
                (128, _MatmulMConfig(64, 128, 4, 3)),
                (192, _MatmulMConfig(64, 128, 4, 4)),
                (256, _MatmulMConfig(128, 128, 4, 3)),
                (320, _MatmulMConfig(64, 128, 4, 4)),
                (512, _MatmulMConfig(64, 128, 4, 4)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (151936, 4096): _MatmulShapeConfig(
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 256, 4, 3)),
                (4, _MatmulMConfig(16, 256, 4, 3)),
                (8, _MatmulMConfig(16, 128, 4, 4)),
                (16, _MatmulMConfig(16, 256, 4, 3)),
                (32, _MatmulMConfig(32, 256, 4, 3)),
                (64, _MatmulMConfig(64, 128, 4, 4)),
                (96, _MatmulMConfig(128, 128, 4, 3)),
                (128, _MatmulMConfig(128, 128, 4, 3)),
                (192, _MatmulMConfig(64, 128, 4, 3)),
                (256, _MatmulMConfig(128, 128, 4, 3)),
                (320, _MatmulMConfig(64, 128, 8, 3)),
                (512, _MatmulMConfig(128, 128, 4, 3)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (28672, 4096): _MatmulShapeConfig(
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 128, 4, 5)),
                (4, _MatmulMConfig(16, 128, 4, 4)),
                (8, _MatmulMConfig(16, 128, 4, 4)),
                (16, _MatmulMConfig(16, 128, 4, 5)),
                (32, _MatmulMConfig(32, 128, 4, 4)),
                (64, _MatmulMConfig(64, 128, 4, 4)),
                (96, _MatmulMConfig(32, 128, 4, 3)),
                (128, _MatmulMConfig(128, 128, 4, 3)),
                (192, _MatmulMConfig(64, 128, 4, 3)),
                (256, _MatmulMConfig(128, 128, 4, 3)),
                (320, _MatmulMConfig(64, 128, 4, 4)),
                (512, _MatmulMConfig(128, 128, 4, 3)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (4096, 14336): _MatmulShapeConfig(
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 64, 4, 5)),
                (4, _MatmulMConfig(16, 64, 4, 5)),
                (8, _MatmulMConfig(16, 64, 4, 5)),
                (16, _MatmulMConfig(16, 64, 4, 5)),
                (32, _MatmulMConfig(32, 64, 4, 5)),
                (64, _MatmulMConfig(64, 64, 4, 5)),
                (96, _MatmulMConfig(32, 128, 4, 4)),
                (128, _MatmulMConfig(64, 128, 4, 3)),
                (192, _MatmulMConfig(64, 128, 8, 4)),
                (256, _MatmulMConfig(128, 128, 4, 3)),
                (320, _MatmulMConfig(64, 128, 4, 4)),
                (512, _MatmulMConfig(64, 128, 4, 4)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (128256, 4096): _MatmulShapeConfig(
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 256, 4, 3)),
                (4, _MatmulMConfig(16, 256, 8, 3)),
                (8, _MatmulMConfig(16, 256, 4, 3)),
                (16, _MatmulMConfig(16, 256, 4, 3)),
                (32, _MatmulMConfig(32, 256, 8, 3)),
                (64, _MatmulMConfig(64, 128, 4, 4)),
                (96, _MatmulMConfig(128, 128, 4, 3)),
                (128, _MatmulMConfig(128, 128, 4, 3)),
                (192, _MatmulMConfig(64, 128, 4, 3)),
                (256, _MatmulMConfig(128, 128, 4, 3)),
                (320, _MatmulMConfig(64, 128, 4, 4)),
                (512, _MatmulMConfig(128, 128, 4, 3)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
    },
    "ada": {
        (12288, 2048): _MatmulShapeConfig(
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 128, 8, 2)),
                (4, _MatmulMConfig(16, 64, 8, 5)),
                (8, _MatmulMConfig(16, 128, 8, 4)),
                (16, _MatmulMConfig(16, 128, 4, 5)),
                (32, _MatmulMConfig(32, 128, 4, 5)),
                (64, _MatmulMConfig(32, 256, 4, 3)),
                (256, _MatmulMConfig(128, 128, 8, 3)),
                (512, _MatmulMConfig(128, 64, 4, 4)),
                (1024, _MatmulMConfig(128, 128, 8, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (2048, 6144): _MatmulShapeConfig(
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 64, 4, 4)),
                (4, _MatmulMConfig(16, 64, 8, 4)),
                (8, _MatmulMConfig(16, 32, 8, 4)),
                (16, _MatmulMConfig(16, 32, 8, 4)),
                (32, _MatmulMConfig(16, 64, 8, 3)),
                (64, _MatmulMConfig(32, 64, 4, 4)),
                (256, _MatmulMConfig(32, 64, 4, 4)),
                (512, _MatmulMConfig(64, 64, 4, 3)),
                (1024, _MatmulMConfig(64, 64, 4, 3)),
                (2048, _MatmulMConfig(64, 64, 4, 3)),
            ),
        ),
        (4096, 2048): _MatmulShapeConfig(
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 256, 8, 3)),
                (4, _MatmulMConfig(16, 64, 4, 3)),
                (8, _MatmulMConfig(16, 128, 8, 2)),
                (16, _MatmulMConfig(16, 32, 4, 5)),
                (32, _MatmulMConfig(16, 64, 4, 4)),
                (64, _MatmulMConfig(64, 64, 8, 3)),
                (256, _MatmulMConfig(64, 64, 4, 5)),
                (512, _MatmulMConfig(64, 64, 4, 5)),
                (1024, _MatmulMConfig(128, 64, 4, 4)),
                (2048, _MatmulMConfig(128, 64, 8, 4)),
            ),
        ),
        (151936, 2048): _MatmulShapeConfig(
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 32, 8, 5)),
                (4, _MatmulMConfig(16, 32, 8, 5)),
                (8, _MatmulMConfig(16, 32, 8, 5)),
                (16, _MatmulMConfig(16, 32, 4, 4)),
                (32, _MatmulMConfig(16, 64, 4, 4)),
                (64, _MatmulMConfig(32, 64, 4, 4)),
                (256, _MatmulMConfig(128, 128, 4, 3)),
                (512, _MatmulMConfig(128, 128, 4, 3)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (2048, 2048): _MatmulShapeConfig(
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(32, 128, 8, 5)),
                (4, _MatmulMConfig(16, 256, 8, 3)),
                (8, _MatmulMConfig(32, 128, 8, 3)),
                (16, _MatmulMConfig(32, 128, 8, 3)),
                (32, _MatmulMConfig(16, 128, 8, 5)),
                (64, _MatmulMConfig(16, 256, 4, 3)),
                (256, _MatmulMConfig(64, 128, 8, 4)),
                (512, _MatmulMConfig(64, 64, 4, 5)),
                (1024, _MatmulMConfig(64, 64, 4, 5)),
                (2048, _MatmulMConfig(64, 64, 4, 5)),
            ),
        ),
    },
    "hopper": {
        (12288, 2048): _MatmulShapeConfig(
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 256, 4, 3)),
                (4, _MatmulMConfig(16, 256, 4, 4)),
                (8, _MatmulMConfig(16, 64, 4, 4)),
                (16, _MatmulMConfig(16, 64, 4, 4)),
                (32, _MatmulMConfig(32, 64, 8, 5)),
                (64, _MatmulMConfig(64, 64, 4, 4)),
                (256, _MatmulMConfig(64, 128, 4, 3)),
                (512, _MatmulMConfig(128, 128, 8, 3)),
                (1024, _MatmulMConfig(128, 256, 8, 2)),
                (2048, _MatmulMConfig(128, 256, 8, 2)),
            ),
        ),
        (2048, 6144): _MatmulShapeConfig(
            block_k=128,
            m_buckets=(
                (16, _MatmulMConfig(16, 64, 4, 4)),
                (32, _MatmulMConfig(32, 64, 4, 4)),
                (256, _MatmulMConfig(64, 64, 4, 4)),
                (512, _MatmulMConfig(64, 128, 4, 4)),
                (2048, _MatmulMConfig(128, 128, 8, 3)),
            ),
            split_k=4,
        ),
        (4096, 2048): _MatmulShapeConfig(
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 64, 8, 5)),
                (4, _MatmulMConfig(16, 64, 4, 5)),
                (8, _MatmulMConfig(16, 128, 4, 3)),
                (16, _MatmulMConfig(16, 64, 4, 5)),
                (32, _MatmulMConfig(16, 64, 4, 4)),
                (64, _MatmulMConfig(64, 32, 4, 3)),
                (256, _MatmulMConfig(64, 256, 4, 2)),
                (512, _MatmulMConfig(64, 64, 4, 3)),
                (1024, _MatmulMConfig(64, 128, 4, 3)),
                (2048, _MatmulMConfig(64, 64, 4, 4)),
            ),
        ),
        (151936, 2048): _MatmulShapeConfig(
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 256, 4, 4)),
                (4, _MatmulMConfig(16, 256, 4, 4)),
                (8, _MatmulMConfig(16, 256, 4, 3)),
                (16, _MatmulMConfig(16, 256, 4, 3)),
                (32, _MatmulMConfig(32, 256, 8, 3)),
                (64, _MatmulMConfig(64, 128, 4, 3)),
                (256, _MatmulMConfig(64, 128, 4, 3)),
                (512, _MatmulMConfig(128, 128, 8, 3)),
                (1024, _MatmulMConfig(128, 256, 8, 2)),
                (2048, _MatmulMConfig(128, 256, 8, 2)),
            ),
        ),
        (2048, 2048): _MatmulShapeConfig(
            block_k=128,
            m_buckets=(
                (16, _MatmulMConfig(16, 64, 4, 4)),
                (32, _MatmulMConfig(32, 64, 4, 4)),
                (256, _MatmulMConfig(64, 64, 4, 4)),
                (512, _MatmulMConfig(64, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 8, 3)),
            ),
            split_k=4,
        ),
        (24576, 4096): _MatmulShapeConfig(  # Qwen3-8B gate_up_proj
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 128, 4, 5)),
                (4, _MatmulMConfig(16, 64, 4, 5)),
                (8, _MatmulMConfig(16, 64, 4, 5)),
                (16, _MatmulMConfig(16, 128, 4, 4)),
                (32, _MatmulMConfig(16, 128, 4, 5)),
                (64, _MatmulMConfig(32, 128, 4, 5)),
                (256, _MatmulMConfig(128, 128, 4, 3)),
                (512, _MatmulMConfig(128, 128, 4, 3)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 8, 3)),
            ),
        ),
        (4096, 12288): _MatmulShapeConfig(  # Qwen3-8B down_proj
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 64, 4, 5)),
                (4, _MatmulMConfig(16, 64, 4, 5)),
                (8, _MatmulMConfig(16, 64, 4, 5)),
                (16, _MatmulMConfig(16, 32, 4, 5)),
                (32, _MatmulMConfig(16, 64, 4, 5)),
                (64, _MatmulMConfig(64, 32, 4, 5)),
                (256, _MatmulMConfig(64, 128, 4, 4)),
                (512, _MatmulMConfig(128, 128, 4, 3)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (6144, 4096): _MatmulShapeConfig(  # Qwen3-8B/Llama-3.1-8B qkv_proj
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 128, 4, 5)),
                (4, _MatmulMConfig(16, 64, 4, 5)),
                (8, _MatmulMConfig(16, 64, 4, 5)),
                (16, _MatmulMConfig(16, 64, 4, 5)),
                (32, _MatmulMConfig(16, 128, 4, 5)),
                (64, _MatmulMConfig(64, 64, 4, 5)),
                (256, _MatmulMConfig(128, 128, 4, 3)),
                (512, _MatmulMConfig(64, 128, 4, 4)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (4096, 4096): _MatmulShapeConfig(  # Qwen3-8B/Llama-3.1-8B o_proj
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 64, 4, 5)),
                (4, _MatmulMConfig(16, 64, 4, 5)),
                (8, _MatmulMConfig(16, 64, 4, 5)),
                (16, _MatmulMConfig(16, 32, 4, 5)),
                (32, _MatmulMConfig(32, 32, 4, 5)),
                (64, _MatmulMConfig(64, 32, 4, 5)),
                (256, _MatmulMConfig(64, 128, 4, 4)),
                (512, _MatmulMConfig(128, 128, 4, 3)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (151936, 4096): _MatmulShapeConfig(  # Qwen3-8B lm_head
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 128, 8, 3)),
                (4, _MatmulMConfig(16, 128, 4, 3)),
                (8, _MatmulMConfig(16, 128, 8, 3)),
                (16, _MatmulMConfig(16, 128, 4, 5)),
                (32, _MatmulMConfig(32, 128, 4, 4)),
                (64, _MatmulMConfig(64, 128, 4, 3)),
                (256, _MatmulMConfig(128, 128, 4, 3)),
                (512, _MatmulMConfig(128, 128, 4, 3)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (28672, 4096): _MatmulShapeConfig(  # Llama-3.1-8B gate_up_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 128, 8, 5)),
                (4, _MatmulMConfig(16, 128, 8, 5)),
                (8, _MatmulMConfig(16, 128, 8, 5)),
                (16, _MatmulMConfig(16, 128, 8, 5)),
                (32, _MatmulMConfig(32, 128, 4, 5)),
                (64, _MatmulMConfig(64, 128, 4, 5)),
                (256, _MatmulMConfig(128, 256, 8, 4)),
                (512, _MatmulMConfig(128, 256, 8, 4)),
                (1024, _MatmulMConfig(128, 256, 8, 3)),
                (2048, _MatmulMConfig(128, 256, 8, 3)),
            ),
        ),
        (4096, 14336): _MatmulShapeConfig(  # Llama-3.1-8B down_proj
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 64, 4, 5)),
                (4, _MatmulMConfig(16, 64, 4, 5)),
                (8, _MatmulMConfig(16, 32, 4, 5)),
                (16, _MatmulMConfig(16, 32, 4, 5)),
                (32, _MatmulMConfig(32, 32, 4, 5)),
                (64, _MatmulMConfig(64, 32, 4, 5)),
                (256, _MatmulMConfig(64, 128, 4, 4)),
                (512, _MatmulMConfig(128, 128, 4, 3)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (128256, 4096): _MatmulShapeConfig(  # Llama-3.1-8B lm_head
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 128, 4, 3)),
                (4, _MatmulMConfig(16, 256, 4, 3)),
                (8, _MatmulMConfig(16, 128, 4, 5)),
                (16, _MatmulMConfig(16, 128, 4, 5)),
                (32, _MatmulMConfig(32, 256, 8, 3)),
                (64, _MatmulMConfig(64, 128, 4, 3)),
                (256, _MatmulMConfig(128, 128, 4, 3)),
                (512, _MatmulMConfig(128, 128, 4, 3)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (5120, 2880): _MatmulShapeConfig(  # gpt-oss-20b qkv_proj
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 64, 4, 5)),
                (4, _MatmulMConfig(16, 64, 4, 5)),
                (8, _MatmulMConfig(16, 64, 4, 5)),
                (16, _MatmulMConfig(16, 64, 4, 5)),
                (32, _MatmulMConfig(32, 64, 8, 5)),
                (64, _MatmulMConfig(64, 64, 4, 5)),
                (256, _MatmulMConfig(128, 128, 4, 3)),
                (512, _MatmulMConfig(64, 128, 4, 4)),
                (1024, _MatmulMConfig(64, 128, 4, 4)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (2880, 4096): _MatmulShapeConfig(  # gpt-oss-20b o_proj
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 64, 4, 5)),
                (4, _MatmulMConfig(16, 32, 4, 5)),
                (8, _MatmulMConfig(16, 32, 4, 5)),
                (16, _MatmulMConfig(16, 32, 4, 5)),
                (32, _MatmulMConfig(32, 32, 4, 5)),
                (64, _MatmulMConfig(64, 32, 4, 5)),
                (256, _MatmulMConfig(64, 128, 4, 4)),
                (512, _MatmulMConfig(128, 128, 4, 3)),
                (1024, _MatmulMConfig(128, 64, 4, 4)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (201088, 2880): _MatmulShapeConfig(  # gpt-oss-20b lm_head
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 128, 8, 5)),
                (4, _MatmulMConfig(16, 128, 8, 5)),
                (8, _MatmulMConfig(16, 128, 8, 5)),
                (16, _MatmulMConfig(16, 128, 8, 5)),
                (32, _MatmulMConfig(32, 128, 4, 5)),
                (64, _MatmulMConfig(64, 128, 4, 5)),
                (256, _MatmulMConfig(128, 256, 8, 4)),
                (512, _MatmulMConfig(128, 256, 8, 3)),
                (1024, _MatmulMConfig(128, 256, 8, 3)),
                (2048, _MatmulMConfig(128, 256, 8, 3)),
            ),
        ),
        (32, 2880): _MatmulShapeConfig(  # gpt-oss-20b MoE router
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 32, 4, 5)),
                (4, _MatmulMConfig(16, 32, 4, 5)),
                (8, _MatmulMConfig(16, 32, 4, 5)),
                (16, _MatmulMConfig(16, 32, 4, 5)),
                (32, _MatmulMConfig(16, 32, 4, 5)),
                (64, _MatmulMConfig(16, 32, 4, 5)),
                (256, _MatmulMConfig(16, 32, 4, 5)),
                (512, _MatmulMConfig(16, 32, 4, 5)),
                (1024, _MatmulMConfig(16, 32, 4, 5)),
                (2048, _MatmulMConfig(16, 32, 4, 5)),
            ),
        ),
        (128, 2880): _MatmulShapeConfig(  # gpt-oss-120b MoE router
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 32, 4, 4)),
                (4, _MatmulMConfig(16, 32, 4, 5)),
                (8, _MatmulMConfig(16, 32, 4, 5)),
                (16, _MatmulMConfig(16, 32, 4, 5)),
                (32, _MatmulMConfig(16, 32, 4, 5)),
                (64, _MatmulMConfig(16, 32, 4, 5)),
                (256, _MatmulMConfig(16, 32, 4, 5)),
                (512, _MatmulMConfig(16, 32, 4, 5)),
                (1024, _MatmulMConfig(64, 32, 4, 5)),
                (2048, _MatmulMConfig(64, 32, 4, 5)),
            ),
        ),
        (16384, 5376): _MatmulShapeConfig(  # Gemma-4-31B qkv_proj (sliding)
            block_k=64,
            m_buckets=(
                (16, _MatmulMConfig(16, 128, 8, 5)),
                (32, _MatmulMConfig(32, 128, 4, 5)),
                (64, _MatmulMConfig(64, 128, 4, 5)),
                (128, _MatmulMConfig(128, 128, 4, 5)),
                (512, _MatmulMConfig(128, 256, 8, 4)),
                (8192, _MatmulMConfig(128, 256, 8, 3)),
            ),
        ),
        (20480, 5376): _MatmulShapeConfig(  # Gemma-4-31B qkv_proj (full)
            block_k=64,
            m_buckets=(
                (4, _MatmulMConfig(16, 256, 4, 4)),
                (32, _MatmulMConfig(32, 256, 8, 4)),
                (64, _MatmulMConfig(64, 256, 4, 4)),
                (128, _MatmulMConfig(128, 256, 8, 4)),
                (256, _MatmulMConfig(64, 256, 4, 5, group_m=4)),
                (512, _MatmulMConfig(128, 256, 8, 3)),
                (8192, _MatmulMConfig(128, 256, 8, 3, group_m=16)),
            ),
        ),
        (5376, 8192): _MatmulShapeConfig(  # Gemma-4-31B o_proj (sliding)
            block_k=64,
            m_buckets=(
                (2, _MatmulMConfig(16, 64, 8, 5)),
                (16, _MatmulMConfig(16, 64, 4, 5)),
                (32, _MatmulMConfig(32, 64, 8, 5)),
                (64, _MatmulMConfig(64, 64, 4, 5)),
                (128, _MatmulMConfig(128, 64, 4, 5)),
                (384, _MatmulMConfig(64, 256, 4, 4)),
                (512, _MatmulMConfig(128, 256, 8, 3)),
                (8192, _MatmulMConfig(128, 256, 8, 4)),
            ),
        ),
        (5376, 16384): _MatmulShapeConfig(  # Gemma-4-31B o_proj (full)
            block_k=128,
            m_buckets=(
                (16, _MatmulMConfig(16, 64, 4, 5)),
                (32, _MatmulMConfig(32, 64, 8, 5)),
                (64, _MatmulMConfig(64, 64, 4, 5)),
                (128, _MatmulMConfig(64, 128, 4, 4, group_m=4)),
                (256, _MatmulMConfig(128, 128, 4, 3, group_m=1)),
                (512, _MatmulMConfig(64, 128, 4, 4)),
                (8192, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (43008, 5376): _MatmulShapeConfig(  # Gemma-4-31B gate_up_proj
            block_k=64,
            m_buckets=(
                (16, _MatmulMConfig(16, 128, 8, 5)),
                (32, _MatmulMConfig(32, 128, 4, 5)),
                (64, _MatmulMConfig(64, 128, 4, 5)),
                (128, _MatmulMConfig(64, 256, 4, 5)),
                (8192, _MatmulMConfig(128, 256, 8, 4, group_m=4)),
            ),
        ),
        (5376, 21504): _MatmulShapeConfig(  # Gemma-4-31B down_proj
            block_k=128,
            m_buckets=(
                (16, _MatmulMConfig(16, 64, 4, 5)),
                (32, _MatmulMConfig(32, 64, 8, 5)),
                (64, _MatmulMConfig(64, 64, 4, 5)),
                (128, _MatmulMConfig(64, 128, 4, 4)),
                (256, _MatmulMConfig(128, 128, 4, 3, group_m=4)),
                (512, _MatmulMConfig(64, 128, 4, 4, group_m=16)),
                (8192, _MatmulMConfig(128, 128, 4, 3, group_m=4)),
            ),
        ),
        (262144, 5376): _MatmulShapeConfig(  # Gemma-4-31B lm_head
            block_k=64,
            m_buckets=(
                (4, _MatmulMConfig(16, 128, 8, 5)),
                (32, _MatmulMConfig(32, 128, 4, 5)),
                (64, _MatmulMConfig(64, 128, 4, 5)),
                (96, _MatmulMConfig(64, 256, 4, 5, group_m=4)),
                (8192, _MatmulMConfig(128, 256, 8, 4)),
            ),
        ),
        (8192, 3840): _MatmulShapeConfig(  # Gemma-4-12B qkv_proj (sliding)
            block_k=64,
            m_buckets=(
                (16, _MatmulMConfig(16, 64, 8, 5)),
                (32, _MatmulMConfig(32, 64, 8, 5)),
                (64, _MatmulMConfig(64, 64, 4, 5)),
                (128, _MatmulMConfig(64, 128, 4, 5)),
                (256, _MatmulMConfig(128, 128, 8, 5, group_m=1)),
                (8192, _MatmulMConfig(128, 256, 8, 3)),
            ),
        ),
        (9216, 3840): _MatmulShapeConfig(  # Gemma-4-12B qkv_proj (full)
            block_k=64,
            m_buckets=(
                (16, _MatmulMConfig(16, 128, 8, 5)),
                (32, _MatmulMConfig(32, 128, 4, 5)),
                (64, _MatmulMConfig(64, 128, 4, 5)),
                (128, _MatmulMConfig(128, 128, 4, 5)),
                (256, _MatmulMConfig(128, 256, 8, 4, group_m=1)),
                (512, _MatmulMConfig(128, 128, 4, 5)),
                (8192, _MatmulMConfig(128, 256, 8, 3)),
            ),
        ),
        (3840, 4096): _MatmulShapeConfig(  # Gemma-4-12B o_proj (sliding)
            block_k=128,
            m_buckets=(
                (8, _MatmulMConfig(16, 64, 4, 5, group_m=4)),
                (16, _MatmulMConfig(16, 32, 4, 5)),
                (32, _MatmulMConfig(16, 64, 4, 5, group_m=4)),
                (128, _MatmulMConfig(64, 64, 4, 5)),
                (256, _MatmulMConfig(64, 128, 4, 4)),
                (8192, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (3840, 8192): _MatmulShapeConfig(  # Gemma-4-12B o_proj (full)
            block_k=128,
            m_buckets=(
                (16, _MatmulMConfig(16, 64, 4, 5)),
                (32, _MatmulMConfig(32, 64, 4, 5)),
                (64, _MatmulMConfig(64, 64, 4, 4)),
                (128, _MatmulMConfig(64, 64, 4, 5, group_m=4)),
                (256, _MatmulMConfig(64, 128, 4, 4, group_m=4)),
                (8192, _MatmulMConfig(128, 128, 8, 3)),
            ),
            split_k=2,
        ),
        (30720, 3840): _MatmulShapeConfig(  # Gemma-4-12B gate_up_proj
            block_k=64,
            m_buckets=(
                (16, _MatmulMConfig(16, 128, 8, 5)),
                (32, _MatmulMConfig(32, 128, 4, 5)),
                (64, _MatmulMConfig(64, 128, 4, 5)),
                (128, _MatmulMConfig(64, 256, 4, 5, group_m=4)),
                (8192, _MatmulMConfig(128, 256, 8, 4)),
            ),
        ),
        (3840, 15360): _MatmulShapeConfig(  # Gemma-4-12B down_proj
            block_k=128,
            m_buckets=(
                (16, _MatmulMConfig(16, 64, 4, 5)),
                (32, _MatmulMConfig(32, 64, 4, 5)),
                (64, _MatmulMConfig(64, 64, 4, 5)),
                (128, _MatmulMConfig(64, 64, 4, 5)),
                (256, _MatmulMConfig(64, 128, 4, 4)),
                (8192, _MatmulMConfig(128, 128, 8, 3)),
            ),
            split_k=2,
        ),
        (262144, 3840): _MatmulShapeConfig(  # Gemma-4-12B lm_head
            block_k=64,
            m_buckets=(
                (8, _MatmulMConfig(16, 128, 8, 5)),
                (32, _MatmulMConfig(32, 128, 4, 5)),
                (96, _MatmulMConfig(64, 256, 4, 5)),
                (8192, _MatmulMConfig(128, 256, 8, 4)),
            ),
        ),
    },
    "blackwell": {
        (12288, 2048): _MatmulShapeConfig(
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 128, 8, 5)),
                (4, _MatmulMConfig(16, 128, 4, 5)),
                (8, _MatmulMConfig(16, 128, 4, 5)),
                (16, _MatmulMConfig(16, 128, 4, 5)),
                (32, _MatmulMConfig(32, 128, 4, 5)),
                (64, _MatmulMConfig(64, 128, 8, 5)),
                (256, _MatmulMConfig(128, 256, 4, 4)),
                (512, _MatmulMConfig(128, 256, 4, 4)),
                (1024, _MatmulMConfig(128, 256, 4, 4)),
                (2048, _MatmulMConfig(128, 256, 4, 4)),
            ),
        ),
        (2048, 6144): _MatmulShapeConfig(
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 32, 4, 5)),
                (4, _MatmulMConfig(16, 32, 4, 5)),
                (8, _MatmulMConfig(16, 32, 4, 5)),
                (16, _MatmulMConfig(16, 32, 4, 5)),
                (32, _MatmulMConfig(16, 32, 4, 5)),
                (64, _MatmulMConfig(32, 32, 4, 5)),
                (256, _MatmulMConfig(64, 64, 4, 5)),
                (512, _MatmulMConfig(128, 64, 4, 4)),
                (1024, _MatmulMConfig(128, 128, 8, 3)),
                (2048, _MatmulMConfig(128, 128, 8, 3)),
            ),
        ),
        (4096, 2048): _MatmulShapeConfig(
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 64, 4, 5)),
                (4, _MatmulMConfig(16, 64, 4, 5)),
                (8, _MatmulMConfig(16, 32, 4, 5)),
                (16, _MatmulMConfig(16, 32, 4, 5)),
                (32, _MatmulMConfig(32, 32, 4, 5)),
                (64, _MatmulMConfig(32, 64, 4, 4)),
                (256, _MatmulMConfig(128, 64, 4, 4)),
                (512, _MatmulMConfig(128, 128, 8, 3)),
                (1024, _MatmulMConfig(128, 128, 8, 3)),
                (2048, _MatmulMConfig(128, 128, 8, 3)),
            ),
        ),
        (151936, 2048): _MatmulShapeConfig(
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 256, 4, 5)),
                (4, _MatmulMConfig(16, 256, 4, 5)),
                (8, _MatmulMConfig(16, 256, 4, 5)),
                (16, _MatmulMConfig(16, 256, 4, 5)),
                (32, _MatmulMConfig(64, 256, 4, 5)),
                (64, _MatmulMConfig(64, 256, 4, 5)),
                (256, _MatmulMConfig(128, 256, 4, 4)),
                (512, _MatmulMConfig(128, 256, 4, 4)),
                (1024, _MatmulMConfig(128, 256, 4, 4)),
                (2048, _MatmulMConfig(128, 256, 4, 4)),
            ),
        ),
        (2048, 2048): _MatmulShapeConfig(
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 32, 4, 4)),
                (4, _MatmulMConfig(16, 32, 4, 4)),
                (8, _MatmulMConfig(16, 32, 4, 5)),
                (16, _MatmulMConfig(16, 32, 8, 5)),
                (32, _MatmulMConfig(16, 32, 4, 4)),
                (64, _MatmulMConfig(32, 32, 4, 5)),
                (256, _MatmulMConfig(64, 64, 4, 4)),
                (512, _MatmulMConfig(128, 64, 4, 4)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 8, 3)),
            ),
        ),
    },
    "sm120": {
        (12288, 2048): _MatmulShapeConfig(  # Qwen3-1.7B gate_up_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 128, 8, 5)),
                (4, _MatmulMConfig(16, 128, 8, 4)),
                (8, _MatmulMConfig(16, 128, 8, 4)),
                (16, _MatmulMConfig(16, 128, 4, 4)),
                (32, _MatmulMConfig(32, 128, 8, 5)),
                (64, _MatmulMConfig(64, 128, 4, 3)),
                (256, _MatmulMConfig(64, 64, 4, 4)),
                (512, _MatmulMConfig(64, 128, 4, 5)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (2048, 6144): _MatmulShapeConfig(  # Qwen3-1.7B down_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 32, 8, 5)),
                (4, _MatmulMConfig(16, 32, 8, 3)),
                (8, _MatmulMConfig(16, 32, 8, 4)),
                (16, _MatmulMConfig(16, 32, 4, 5)),
                (32, _MatmulMConfig(32, 32, 4, 5)),
                (64, _MatmulMConfig(32, 32, 4, 4)),
                (256, _MatmulMConfig(64, 64, 4, 5)),
                (512, _MatmulMConfig(128, 64, 4, 3)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 64, 8, 4)),
            ),
        ),
        (4096, 2048): _MatmulShapeConfig(  # Qwen3-1.7B qkv_proj
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 64, 4, 4)),
                (4, _MatmulMConfig(16, 64, 8, 5)),
                (8, _MatmulMConfig(16, 64, 8, 5)),
                (16, _MatmulMConfig(16, 64, 8, 3)),
                (32, _MatmulMConfig(16, 64, 8, 5)),
                (64, _MatmulMConfig(32, 64, 4, 2)),
                (256, _MatmulMConfig(64, 128, 4, 3)),
                (512, _MatmulMConfig(64, 64, 4, 3)),
                (1024, _MatmulMConfig(64, 128, 4, 3)),
                (2048, _MatmulMConfig(64, 128, 4, 3)),
            ),
        ),
        (151936, 2048): _MatmulShapeConfig(  # Qwen3-1.7B lm_head
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 64, 8, 5)),
                (4, _MatmulMConfig(16, 128, 4, 4)),
                (8, _MatmulMConfig(16, 128, 4, 5)),
                (16, _MatmulMConfig(16, 128, 8, 3)),
                (32, _MatmulMConfig(32, 128, 8, 3)),
                (64, _MatmulMConfig(32, 128, 8, 5)),
                (256, _MatmulMConfig(128, 128, 4, 3)),
                (512, _MatmulMConfig(128, 128, 8, 3)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (2048, 2048): _MatmulShapeConfig(  # Qwen3-1.7B o_proj
            block_k=32,
            m_buckets=(
                (1, _MatmulMConfig(16, 128, 4, 3)),
                (4, _MatmulMConfig(16, 128, 4, 4)),
                (8, _MatmulMConfig(16, 64, 4, 5)),
                (16, _MatmulMConfig(32, 32, 8, 4)),
                (32, _MatmulMConfig(16, 64, 4, 5)),
                (64, _MatmulMConfig(32, 32, 4, 5)),
                (256, _MatmulMConfig(128, 32, 4, 5)),
                (512, _MatmulMConfig(128, 64, 4, 4)),
                (1024, _MatmulMConfig(128, 128, 8, 5)),
                (2048, _MatmulMConfig(128, 256, 8, 4)),
            ),
        ),
        (19456, 2560): _MatmulShapeConfig(  # Qwen3-4B gate_up_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 128, 8, 4)),
                (4, _MatmulMConfig(16, 128, 8, 3)),
                (8, _MatmulMConfig(16, 128, 8, 5)),
                (16, _MatmulMConfig(16, 128, 8, 5)),
                (32, _MatmulMConfig(32, 128, 4, 4)),
                (64, _MatmulMConfig(64, 128, 8, 4)),
                (256, _MatmulMConfig(128, 128, 4, 3)),
                (512, _MatmulMConfig(64, 128, 4, 5)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (2560, 9728): _MatmulShapeConfig(  # Qwen3-4B down_proj
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 64, 4, 5)),
                (4, _MatmulMConfig(16, 64, 4, 4)),
                (8, _MatmulMConfig(16, 64, 4, 4)),
                (16, _MatmulMConfig(16, 32, 4, 5)),
                (32, _MatmulMConfig(32, 32, 4, 3)),
                (64, _MatmulMConfig(32, 64, 8, 4)),
                (256, _MatmulMConfig(64, 64, 4, 3)),
                (512, _MatmulMConfig(64, 128, 4, 3)),
                (1024, _MatmulMConfig(64, 128, 4, 3)),
                (2048, _MatmulMConfig(64, 128, 4, 3)),
            ),
        ),
        (6144, 2560): _MatmulShapeConfig(  # Qwen3-4B qkv_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 128, 8, 4)),
                (4, _MatmulMConfig(16, 256, 4, 3)),
                (8, _MatmulMConfig(16, 128, 4, 5)),
                (16, _MatmulMConfig(16, 64, 8, 3)),
                (32, _MatmulMConfig(16, 128, 8, 4)),
                (64, _MatmulMConfig(64, 64, 4, 5)),
                (256, _MatmulMConfig(128, 128, 8, 3)),
                (512, _MatmulMConfig(64, 64, 4, 5)),
                (1024, _MatmulMConfig(64, 128, 8, 4)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (151936, 2560): _MatmulShapeConfig(  # Qwen3-4B lm_head
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 64, 8, 5)),
                (4, _MatmulMConfig(16, 64, 8, 5)),
                (8, _MatmulMConfig(16, 64, 4, 5)),
                (16, _MatmulMConfig(16, 64, 4, 5)),
                (32, _MatmulMConfig(32, 64, 4, 5)),
                (64, _MatmulMConfig(64, 64, 4, 5)),
                (256, _MatmulMConfig(128, 128, 4, 3)),
                (512, _MatmulMConfig(128, 128, 4, 3)),
                (1024, _MatmulMConfig(128, 128, 8, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (2560, 4096): _MatmulShapeConfig(  # Qwen3-4B o_proj
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 64, 8, 3)),
                (4, _MatmulMConfig(16, 64, 8, 4)),
                (8, _MatmulMConfig(16, 64, 8, 5)),
                (16, _MatmulMConfig(16, 64, 4, 4)),
                (32, _MatmulMConfig(16, 32, 4, 4)),
                (64, _MatmulMConfig(16, 64, 8, 3)),
                (256, _MatmulMConfig(64, 64, 8, 3)),
                (512, _MatmulMConfig(64, 128, 4, 3)),
                (1024, _MatmulMConfig(64, 128, 4, 3)),
                (2048, _MatmulMConfig(64, 128, 4, 3)),
            ),
        ),
        (24576, 4096): _MatmulShapeConfig(  # Qwen3-8B gate_up_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 256, 8, 3)),
                (4, _MatmulMConfig(16, 256, 8, 3)),
                (8, _MatmulMConfig(16, 256, 8, 3)),
                (16, _MatmulMConfig(16, 256, 8, 3)),
                (32, _MatmulMConfig(32, 256, 8, 3)),
                (64, _MatmulMConfig(64, 256, 4, 3)),
                (256, _MatmulMConfig(64, 128, 4, 5)),
                (512, _MatmulMConfig(128, 128, 4, 3)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (4096, 12288): _MatmulShapeConfig(  # Qwen3-8B down_proj
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 64, 4, 5)),
                (4, _MatmulMConfig(16, 64, 4, 5)),
                (8, _MatmulMConfig(16, 64, 4, 4)),
                (16, _MatmulMConfig(16, 32, 4, 4)),
                (32, _MatmulMConfig(32, 32, 8, 5)),
                (64, _MatmulMConfig(32, 64, 4, 5)),
                (256, _MatmulMConfig(64, 128, 4, 3)),
                (512, _MatmulMConfig(64, 64, 4, 3)),
                (1024, _MatmulMConfig(64, 128, 4, 3)),
                (2048, _MatmulMConfig(64, 128, 4, 3)),
            ),
        ),
        (6144, 4096): _MatmulShapeConfig(  # Qwen3-8B qkv_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 64, 8, 4)),
                (4, _MatmulMConfig(16, 128, 8, 4)),
                (8, _MatmulMConfig(16, 128, 4, 4)),
                (16, _MatmulMConfig(16, 64, 4, 5)),
                (32, _MatmulMConfig(16, 128, 8, 5)),
                (64, _MatmulMConfig(64, 64, 4, 4)),
                (256, _MatmulMConfig(128, 128, 8, 3)),
                (512, _MatmulMConfig(64, 64, 4, 5)),
                (1024, _MatmulMConfig(128, 64, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (151936, 4096): _MatmulShapeConfig(  # Qwen3-8B lm_head
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 64, 8, 5)),
                (4, _MatmulMConfig(16, 64, 8, 5)),
                (8, _MatmulMConfig(16, 64, 4, 5)),
                (16, _MatmulMConfig(16, 64, 4, 5)),
                (32, _MatmulMConfig(32, 64, 4, 5)),
                (64, _MatmulMConfig(32, 128, 8, 5)),
                (256, _MatmulMConfig(128, 128, 4, 3)),
                (512, _MatmulMConfig(128, 128, 8, 3)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (4096, 4096): _MatmulShapeConfig(  # Qwen3-8B o_proj
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 64, 8, 4)),
                (4, _MatmulMConfig(16, 64, 4, 3)),
                (8, _MatmulMConfig(16, 32, 4, 4)),
                (16, _MatmulMConfig(16, 32, 4, 3)),
                (32, _MatmulMConfig(16, 64, 4, 5)),
                (64, _MatmulMConfig(64, 32, 8, 4)),
                (256, _MatmulMConfig(64, 128, 4, 3)),
                (512, _MatmulMConfig(64, 64, 4, 3)),
                (1024, _MatmulMConfig(64, 128, 4, 3)),
                (2048, _MatmulMConfig(64, 128, 4, 3)),
            ),
        ),
        (6144, 2048): _MatmulShapeConfig(  # Qwen3-1.7B tp2_gate_up_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 32, 8, 3)),
                (4, _MatmulMConfig(16, 128, 8, 5)),
                (8, _MatmulMConfig(16, 128, 4, 5)),
                (16, _MatmulMConfig(16, 32, 4, 5)),
                (32, _MatmulMConfig(32, 128, 8, 5)),
                (64, _MatmulMConfig(32, 128, 4, 4)),
                (256, _MatmulMConfig(128, 128, 4, 3)),
                (512, _MatmulMConfig(64, 64, 4, 5)),
                (1024, _MatmulMConfig(128, 64, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (2048, 3072): _MatmulShapeConfig(  # Qwen3-1.7B tp2_down_proj
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 32, 8, 5)),
                (4, _MatmulMConfig(16, 64, 4, 3)),
                (8, _MatmulMConfig(16, 64, 8, 4)),
                (16, _MatmulMConfig(16, 64, 8, 3)),
                (32, _MatmulMConfig(16, 64, 8, 3)),
                (64, _MatmulMConfig(16, 64, 4, 5)),
                (256, _MatmulMConfig(64, 64, 8, 3)),
                (512, _MatmulMConfig(64, 128, 4, 3)),
                (1024, _MatmulMConfig(64, 64, 4, 3)),
                (2048, _MatmulMConfig(64, 128, 4, 3)),
            ),
        ),
        (2048, 1024): _MatmulShapeConfig(  # Qwen3-1.7B tp2_o_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 256, 8, 2)),
                (4, _MatmulMConfig(16, 32, 8, 4)),
                (8, _MatmulMConfig(32, 128, 8, 5)),
                (16, _MatmulMConfig(32, 128, 4, 4)),
                (32, _MatmulMConfig(64, 128, 4, 3)),
                (64, _MatmulMConfig(16, 256, 4, 3)),
                (256, _MatmulMConfig(32, 128, 4, 3)),
                (512, _MatmulMConfig(64, 128, 4, 4)),
                (1024, _MatmulMConfig(128, 128, 8, 3)),
                (2048, _MatmulMConfig(64, 128, 4, 5)),
            ),
        ),
        (75968, 2048): _MatmulShapeConfig(  # Qwen3-1.7B tp2_lm_head
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 256, 8, 3)),
                (4, _MatmulMConfig(16, 256, 8, 3)),
                (8, _MatmulMConfig(16, 256, 8, 3)),
                (16, _MatmulMConfig(16, 256, 4, 3)),
                (32, _MatmulMConfig(32, 256, 8, 3)),
                (64, _MatmulMConfig(64, 256, 8, 3)),
                (256, _MatmulMConfig(64, 128, 4, 5)),
                (512, _MatmulMConfig(128, 128, 4, 3)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (3072, 2048): _MatmulShapeConfig(  # Qwen3-1.7B tp4_gate_up_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 256, 4, 3)),
                (4, _MatmulMConfig(32, 128, 4, 5)),
                (8, _MatmulMConfig(16, 128, 8, 3)),
                (16, _MatmulMConfig(32, 128, 8, 4)),
                (32, _MatmulMConfig(32, 128, 8, 5)),
                (64, _MatmulMConfig(64, 32, 8, 3)),
                (256, _MatmulMConfig(128, 64, 8, 3)),
                (512, _MatmulMConfig(128, 128, 4, 3)),
                (1024, _MatmulMConfig(64, 64, 4, 5)),
                (2048, _MatmulMConfig(64, 128, 8, 4)),
            ),
        ),
        (2048, 1536): _MatmulShapeConfig(  # Qwen3-1.7B tp4_down_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 128, 8, 2)),
                (4, _MatmulMConfig(16, 256, 4, 3)),
                (8, _MatmulMConfig(32, 128, 4, 2)),
                (16, _MatmulMConfig(32, 32, 8, 5)),
                (32, _MatmulMConfig(32, 32, 8, 4)),
                (64, _MatmulMConfig(32, 128, 4, 4)),
                (256, _MatmulMConfig(64, 64, 4, 3)),
                (512, _MatmulMConfig(128, 64, 8, 4)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 64, 8, 4)),
            ),
        ),
        (1024, 2048): _MatmulShapeConfig(  # Qwen3-1.7B tp4_qkv_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(32, 128, 8, 4)),
                (4, _MatmulMConfig(16, 32, 8, 4)),
                (8, _MatmulMConfig(16, 32, 4, 4)),
                (16, _MatmulMConfig(32, 128, 8, 3)),
                (32, _MatmulMConfig(32, 128, 8, 4)),
                (64, _MatmulMConfig(32, 64, 4, 5)),
                (256, _MatmulMConfig(64, 32, 4, 3)),
                (512, _MatmulMConfig(64, 64, 4, 3)),
                (1024, _MatmulMConfig(64, 128, 4, 5)),
                (2048, _MatmulMConfig(128, 128, 8, 3)),
            ),
        ),
        (2048, 512): _MatmulShapeConfig(  # Qwen3-1.7B tp4_o_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(32, 32, 4, 5)),
                (4, _MatmulMConfig(64, 128, 4, 2)),
                (8, _MatmulMConfig(16, 128, 4, 2)),
                (16, _MatmulMConfig(16, 256, 8, 3)),
                (32, _MatmulMConfig(64, 32, 8, 4)),
                (64, _MatmulMConfig(16, 128, 8, 4)),
                (256, _MatmulMConfig(64, 64, 8, 5)),
                (512, _MatmulMConfig(32, 128, 8, 4)),
                (1024, _MatmulMConfig(64, 64, 8, 3)),
                (2048, _MatmulMConfig(64, 128, 8, 3)),
            ),
        ),
        (37984, 2048): _MatmulShapeConfig(  # Qwen3-1.7B tp4_lm_head
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 128, 8, 4)),
                (4, _MatmulMConfig(16, 128, 8, 5)),
                (8, _MatmulMConfig(16, 128, 4, 5)),
                (16, _MatmulMConfig(16, 128, 8, 4)),
                (32, _MatmulMConfig(32, 128, 4, 5)),
                (64, _MatmulMConfig(64, 128, 4, 5)),
                (256, _MatmulMConfig(64, 128, 4, 5)),
                (512, _MatmulMConfig(128, 128, 4, 3)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (1536, 2048): _MatmulShapeConfig(  # Qwen3-1.7B tp8_gate_up_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(32, 128, 8, 3)),
                (4, _MatmulMConfig(16, 256, 4, 3)),
                (8, _MatmulMConfig(16, 32, 8, 5)),
                (16, _MatmulMConfig(32, 32, 8, 3)),
                (32, _MatmulMConfig(32, 128, 8, 4)),
                (64, _MatmulMConfig(16, 128, 8, 4)),
                (256, _MatmulMConfig(32, 128, 8, 3)),
                (512, _MatmulMConfig(64, 128, 8, 4)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(64, 64, 4, 4)),
            ),
        ),
        (2048, 768): _MatmulShapeConfig(  # Qwen3-1.7B tp8_down_proj
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(32, 64, 4, 3)),
                (4, _MatmulMConfig(32, 64, 8, 3)),
                (8, _MatmulMConfig(16, 32, 4, 5)),
                (16, _MatmulMConfig(32, 64, 4, 2)),
                (32, _MatmulMConfig(16, 64, 8, 3)),
                (64, _MatmulMConfig(16, 32, 8, 2)),
                (256, _MatmulMConfig(32, 32, 4, 4)),
                (512, _MatmulMConfig(32, 64, 4, 5)),
                (1024, _MatmulMConfig(64, 128, 4, 3)),
                (2048, _MatmulMConfig(64, 128, 4, 3)),
            ),
        ),
        (512, 2048): _MatmulShapeConfig(  # Qwen3-1.7B tp8_qkv_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(64, 64, 8, 5)),
                (4, _MatmulMConfig(16, 32, 4, 4)),
                (8, _MatmulMConfig(16, 32, 4, 5)),
                (16, _MatmulMConfig(32, 128, 8, 3)),
                (32, _MatmulMConfig(64, 64, 8, 5)),
                (64, _MatmulMConfig(32, 128, 8, 4)),
                (256, _MatmulMConfig(16, 128, 4, 4)),
                (512, _MatmulMConfig(32, 64, 8, 3)),
                (1024, _MatmulMConfig(64, 64, 4, 4)),
                (2048, _MatmulMConfig(64, 128, 4, 4)),
            ),
        ),
        (2048, 256): _MatmulShapeConfig(  # Qwen3-1.7B tp8_o_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(32, 128, 8, 2)),
                (4, _MatmulMConfig(16, 128, 4, 2)),
                (8, _MatmulMConfig(32, 256, 4, 2)),
                (16, _MatmulMConfig(32, 32, 8, 4)),
                (32, _MatmulMConfig(16, 256, 4, 3)),
                (64, _MatmulMConfig(128, 32, 8, 3)),
                (256, _MatmulMConfig(16, 32, 8, 2)),
                (512, _MatmulMConfig(16, 32, 4, 3)),
                (1024, _MatmulMConfig(64, 256, 4, 3)),
                (2048, _MatmulMConfig(64, 128, 8, 4)),
            ),
        ),
        (18992, 2048): _MatmulShapeConfig(  # Qwen3-1.7B tp8_lm_head
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 64, 8, 5)),
                (4, _MatmulMConfig(16, 128, 8, 5)),
                (8, _MatmulMConfig(16, 128, 8, 3)),
                (16, _MatmulMConfig(16, 128, 4, 5)),
                (32, _MatmulMConfig(32, 128, 8, 5)),
                (64, _MatmulMConfig(64, 128, 8, 4)),
                (256, _MatmulMConfig(128, 128, 4, 3)),
                (512, _MatmulMConfig(128, 128, 4, 3)),
                (1024, _MatmulMConfig(128, 128, 8, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (9728, 2560): _MatmulShapeConfig(  # Qwen3-4B tp2_gate_up_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 32, 8, 4)),
                (4, _MatmulMConfig(16, 64, 8, 3)),
                (8, _MatmulMConfig(16, 128, 4, 5)),
                (16, _MatmulMConfig(16, 32, 4, 5)),
                (32, _MatmulMConfig(32, 64, 8, 4)),
                (64, _MatmulMConfig(32, 128, 4, 3)),
                (256, _MatmulMConfig(128, 128, 4, 3)),
                (512, _MatmulMConfig(128, 128, 4, 3)),
                (1024, _MatmulMConfig(64, 128, 4, 5)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (2560, 4864): _MatmulShapeConfig(  # Qwen3-4B tp2_down_proj
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 32, 4, 3)),
                (4, _MatmulMConfig(16, 128, 8, 3)),
                (8, _MatmulMConfig(16, 64, 8, 4)),
                (16, _MatmulMConfig(32, 64, 8, 4)),
                (32, _MatmulMConfig(16, 64, 4, 3)),
                (64, _MatmulMConfig(32, 32, 8, 4)),
                (256, _MatmulMConfig(64, 64, 4, 3)),
                (512, _MatmulMConfig(64, 128, 4, 3)),
                (1024, _MatmulMConfig(64, 128, 4, 3)),
                (2048, _MatmulMConfig(64, 128, 4, 3)),
            ),
        ),
        (3072, 2560): _MatmulShapeConfig(  # Qwen3-4B tp2_qkv_proj
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 128, 8, 3)),
                (4, _MatmulMConfig(16, 32, 8, 2)),
                (8, _MatmulMConfig(16, 32, 8, 4)),
                (16, _MatmulMConfig(16, 64, 4, 3)),
                (32, _MatmulMConfig(32, 64, 4, 4)),
                (64, _MatmulMConfig(16, 128, 4, 3)),
                (256, _MatmulMConfig(64, 128, 4, 3)),
                (512, _MatmulMConfig(64, 64, 4, 3)),
                (1024, _MatmulMConfig(64, 128, 4, 3)),
                (2048, _MatmulMConfig(64, 128, 4, 3)),
            ),
        ),
        (2560, 2048): _MatmulShapeConfig(  # Qwen3-4B tp2_o_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(32, 128, 8, 4)),
                (4, _MatmulMConfig(32, 128, 4, 4)),
                (8, _MatmulMConfig(16, 128, 4, 3)),
                (16, _MatmulMConfig(32, 128, 4, 5)),
                (32, _MatmulMConfig(16, 128, 8, 4)),
                (64, _MatmulMConfig(16, 128, 8, 4)),
                (256, _MatmulMConfig(128, 32, 8, 5)),
                (512, _MatmulMConfig(128, 64, 8, 3)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 8, 3)),
            ),
        ),
        (75968, 2560): _MatmulShapeConfig(  # Qwen3-4B tp2_lm_head
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 64, 8, 5)),
                (4, _MatmulMConfig(16, 64, 8, 5)),
                (8, _MatmulMConfig(16, 64, 4, 5)),
                (16, _MatmulMConfig(16, 64, 4, 5)),
                (32, _MatmulMConfig(32, 64, 4, 5)),
                (64, _MatmulMConfig(64, 256, 4, 3)),
                (256, _MatmulMConfig(64, 128, 4, 5)),
                (512, _MatmulMConfig(128, 128, 4, 3)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 8, 3)),
            ),
        ),
        (4864, 2560): _MatmulShapeConfig(  # Qwen3-4B tp4_gate_up_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 32, 8, 5)),
                (4, _MatmulMConfig(16, 128, 4, 4)),
                (8, _MatmulMConfig(16, 32, 8, 4)),
                (16, _MatmulMConfig(16, 128, 8, 4)),
                (32, _MatmulMConfig(16, 128, 4, 5)),
                (64, _MatmulMConfig(16, 128, 4, 3)),
                (256, _MatmulMConfig(64, 128, 4, 5)),
                (512, _MatmulMConfig(128, 128, 4, 3)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (2560, 2432): _MatmulShapeConfig(  # Qwen3-4B tp4_down_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 32, 8, 4)),
                (4, _MatmulMConfig(16, 32, 4, 5)),
                (8, _MatmulMConfig(32, 64, 8, 4)),
                (16, _MatmulMConfig(32, 128, 8, 5)),
                (32, _MatmulMConfig(16, 128, 4, 4)),
                (64, _MatmulMConfig(64, 32, 4, 3)),
                (256, _MatmulMConfig(32, 128, 8, 4)),
                (512, _MatmulMConfig(64, 128, 4, 5)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (1536, 2560): _MatmulShapeConfig(  # Qwen3-4B tp4_qkv_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 32, 8, 4)),
                (4, _MatmulMConfig(16, 32, 8, 3)),
                (8, _MatmulMConfig(16, 32, 4, 4)),
                (16, _MatmulMConfig(32, 128, 8, 3)),
                (32, _MatmulMConfig(16, 128, 4, 3)),
                (64, _MatmulMConfig(16, 64, 8, 4)),
                (256, _MatmulMConfig(128, 32, 4, 5)),
                (512, _MatmulMConfig(64, 128, 4, 5)),
                (1024, _MatmulMConfig(64, 256, 4, 3)),
                (2048, _MatmulMConfig(64, 128, 4, 4)),
            ),
        ),
        (2560, 1024): _MatmulShapeConfig(  # Qwen3-4B tp4_o_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(32, 128, 8, 5)),
                (4, _MatmulMConfig(16, 32, 8, 3)),
                (8, _MatmulMConfig(16, 128, 4, 3)),
                (16, _MatmulMConfig(32, 256, 4, 3)),
                (32, _MatmulMConfig(16, 128, 4, 2)),
                (64, _MatmulMConfig(32, 256, 8, 3)),
                (256, _MatmulMConfig(32, 128, 4, 5)),
                (512, _MatmulMConfig(64, 128, 8, 3)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (37984, 2560): _MatmulShapeConfig(  # Qwen3-4B tp4_lm_head
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 128, 8, 3)),
                (4, _MatmulMConfig(16, 128, 8, 3)),
                (8, _MatmulMConfig(16, 128, 4, 3)),
                (16, _MatmulMConfig(16, 32, 4, 5)),
                (32, _MatmulMConfig(16, 32, 4, 5)),
                (64, _MatmulMConfig(32, 32, 4, 5)),
                (256, _MatmulMConfig(64, 128, 4, 3)),
                (512, _MatmulMConfig(64, 128, 4, 3)),
                (1024, _MatmulMConfig(64, 128, 4, 3)),
                (2048, _MatmulMConfig(64, 128, 4, 3)),
            ),
        ),
        (2432, 2560): _MatmulShapeConfig(  # Qwen3-4B tp8_gate_up_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 32, 4, 5)),
                (4, _MatmulMConfig(32, 128, 4, 3)),
                (8, _MatmulMConfig(16, 128, 8, 3)),
                (16, _MatmulMConfig(16, 128, 4, 4)),
                (32, _MatmulMConfig(16, 128, 8, 4)),
                (64, _MatmulMConfig(16, 128, 4, 3)),
                (256, _MatmulMConfig(64, 64, 4, 5)),
                (512, _MatmulMConfig(64, 128, 4, 4)),
                (1024, _MatmulMConfig(128, 128, 8, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (2560, 1216): _MatmulShapeConfig(  # Qwen3-4B tp8_down_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 256, 8, 2)),
                (4, _MatmulMConfig(16, 128, 8, 4)),
                (8, _MatmulMConfig(16, 32, 4, 3)),
                (16, _MatmulMConfig(32, 32, 4, 3)),
                (32, _MatmulMConfig(16, 128, 8, 4)),
                (64, _MatmulMConfig(32, 128, 8, 4)),
                (256, _MatmulMConfig(32, 128, 4, 5)),
                (512, _MatmulMConfig(64, 128, 8, 4)),
                (1024, _MatmulMConfig(64, 256, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (768, 2560): _MatmulShapeConfig(  # Qwen3-4B tp8_qkv_proj
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(32, 32, 4, 2)),
                (4, _MatmulMConfig(16, 64, 8, 3)),
                (8, _MatmulMConfig(16, 64, 8, 4)),
                (16, _MatmulMConfig(16, 64, 4, 5)),
                (32, _MatmulMConfig(32, 64, 8, 4)),
                (64, _MatmulMConfig(16, 64, 8, 4)),
                (256, _MatmulMConfig(64, 32, 4, 5)),
                (512, _MatmulMConfig(64, 64, 8, 3)),
                (1024, _MatmulMConfig(64, 128, 4, 3)),
                (2048, _MatmulMConfig(64, 64, 4, 3)),
            ),
        ),
        (2560, 512): _MatmulShapeConfig(  # Qwen3-4B tp8_o_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 128, 8, 4)),
                (4, _MatmulMConfig(16, 32, 4, 2)),
                (8, _MatmulMConfig(16, 128, 4, 5)),
                (16, _MatmulMConfig(32, 32, 4, 5)),
                (32, _MatmulMConfig(32, 256, 4, 3)),
                (64, _MatmulMConfig(32, 128, 8, 5)),
                (256, _MatmulMConfig(16, 256, 4, 2)),
                (512, _MatmulMConfig(32, 128, 8, 4)),
                (1024, _MatmulMConfig(128, 128, 8, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (18992, 2560): _MatmulShapeConfig(  # Qwen3-4B tp8_lm_head
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 64, 8, 4)),
                (4, _MatmulMConfig(16, 64, 8, 5)),
                (8, _MatmulMConfig(16, 128, 8, 3)),
                (16, _MatmulMConfig(16, 128, 8, 5)),
                (32, _MatmulMConfig(32, 128, 8, 5)),
                (64, _MatmulMConfig(64, 128, 8, 4)),
                (256, _MatmulMConfig(128, 128, 4, 3)),
                (512, _MatmulMConfig(128, 128, 4, 3)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (12288, 4096): _MatmulShapeConfig(  # Qwen3-8B tp2_gate_up_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 128, 8, 3)),
                (4, _MatmulMConfig(16, 128, 8, 5)),
                (8, _MatmulMConfig(16, 128, 8, 4)),
                (16, _MatmulMConfig(16, 128, 4, 4)),
                (32, _MatmulMConfig(32, 128, 4, 4)),
                (64, _MatmulMConfig(64, 128, 4, 5)),
                (256, _MatmulMConfig(64, 64, 4, 5)),
                (512, _MatmulMConfig(128, 64, 4, 3)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (4096, 6144): _MatmulShapeConfig(  # Qwen3-8B tp2_down_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 32, 8, 5)),
                (4, _MatmulMConfig(16, 32, 8, 5)),
                (8, _MatmulMConfig(16, 32, 8, 3)),
                (16, _MatmulMConfig(16, 32, 4, 5)),
                (32, _MatmulMConfig(16, 64, 8, 4)),
                (64, _MatmulMConfig(32, 64, 4, 5)),
                (256, _MatmulMConfig(64, 128, 4, 5)),
                (512, _MatmulMConfig(128, 128, 4, 3)),
                (1024, _MatmulMConfig(128, 64, 8, 4)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (3072, 4096): _MatmulShapeConfig(  # Qwen3-8B tp2_qkv_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 32, 8, 4)),
                (4, _MatmulMConfig(16, 32, 8, 3)),
                (8, _MatmulMConfig(16, 128, 4, 3)),
                (16, _MatmulMConfig(16, 32, 4, 4)),
                (32, _MatmulMConfig(32, 32, 8, 5)),
                (64, _MatmulMConfig(16, 128, 8, 4)),
                (256, _MatmulMConfig(64, 128, 4, 5)),
                (512, _MatmulMConfig(128, 128, 8, 3)),
                (1024, _MatmulMConfig(64, 64, 4, 5)),
                (2048, _MatmulMConfig(128, 64, 4, 3)),
            ),
        ),
        (75968, 4096): _MatmulShapeConfig(  # Qwen3-8B tp2_lm_head
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 256, 8, 3)),
                (4, _MatmulMConfig(16, 256, 8, 3)),
                (8, _MatmulMConfig(16, 256, 8, 3)),
                (16, _MatmulMConfig(16, 256, 8, 3)),
                (32, _MatmulMConfig(32, 256, 8, 3)),
                (64, _MatmulMConfig(64, 256, 8, 3)),
                (256, _MatmulMConfig(128, 128, 4, 3)),
                (512, _MatmulMConfig(128, 128, 8, 3)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (4096, 3072): _MatmulShapeConfig(  # Qwen3-8B tp4_down_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 256, 8, 3)),
                (4, _MatmulMConfig(16, 128, 4, 5)),
                (8, _MatmulMConfig(16, 128, 4, 4)),
                (16, _MatmulMConfig(16, 64, 4, 5)),
                (32, _MatmulMConfig(32, 128, 4, 3)),
                (64, _MatmulMConfig(16, 128, 4, 4)),
                (256, _MatmulMConfig(64, 128, 4, 5)),
                (512, _MatmulMConfig(128, 128, 4, 3)),
                (1024, _MatmulMConfig(128, 64, 8, 4)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (1536, 4096): _MatmulShapeConfig(  # Qwen3-8B tp4_qkv_proj
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 64, 4, 5)),
                (4, _MatmulMConfig(16, 64, 8, 3)),
                (8, _MatmulMConfig(32, 64, 4, 5)),
                (16, _MatmulMConfig(16, 64, 8, 4)),
                (32, _MatmulMConfig(16, 32, 8, 3)),
                (64, _MatmulMConfig(16, 64, 8, 5)),
                (256, _MatmulMConfig(64, 64, 4, 3)),
                (512, _MatmulMConfig(64, 128, 4, 3)),
                (1024, _MatmulMConfig(64, 64, 4, 3)),
                (2048, _MatmulMConfig(64, 128, 4, 3)),
            ),
        ),
        (4096, 1024): _MatmulShapeConfig(  # Qwen3-8B tp4_o_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 128, 8, 4)),
                (4, _MatmulMConfig(32, 128, 8, 4)),
                (8, _MatmulMConfig(16, 256, 8, 3)),
                (16, _MatmulMConfig(16, 128, 8, 3)),
                (32, _MatmulMConfig(16, 128, 4, 4)),
                (64, _MatmulMConfig(64, 64, 4, 3)),
                (256, _MatmulMConfig(128, 64, 4, 3)),
                (512, _MatmulMConfig(64, 64, 4, 5)),
                (1024, _MatmulMConfig(128, 64, 4, 4)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (37984, 4096): _MatmulShapeConfig(  # Qwen3-8B tp4_lm_head
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 128, 8, 3)),
                (4, _MatmulMConfig(16, 128, 4, 5)),
                (8, _MatmulMConfig(16, 128, 4, 5)),
                (16, _MatmulMConfig(16, 128, 8, 3)),
                (32, _MatmulMConfig(32, 128, 8, 3)),
                (64, _MatmulMConfig(64, 128, 8, 3)),
                (256, _MatmulMConfig(64, 128, 4, 5)),
                (512, _MatmulMConfig(128, 128, 4, 3)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
        (4096, 1536): _MatmulShapeConfig(  # Qwen3-8B tp8_down_proj
            block_k=32,
            m_buckets=(
                (1, _MatmulMConfig(32, 128, 8, 5)),
                (4, _MatmulMConfig(16, 256, 4, 5)),
                (8, _MatmulMConfig(16, 64, 4, 4)),
                (16, _MatmulMConfig(16, 128, 8, 3)),
                (32, _MatmulMConfig(16, 64, 4, 3)),
                (64, _MatmulMConfig(16, 128, 4, 4)),
                (256, _MatmulMConfig(64, 128, 4, 4)),
                (512, _MatmulMConfig(128, 128, 8, 5)),
                (1024, _MatmulMConfig(128, 256, 8, 4)),
                (2048, _MatmulMConfig(128, 128, 8, 4)),
            ),
        ),
        (768, 4096): _MatmulShapeConfig(  # Qwen3-8B tp8_qkv_proj
            block_k=128,
            m_buckets=(
                (1, _MatmulMConfig(16, 32, 8, 5)),
                (4, _MatmulMConfig(16, 32, 8, 3)),
                (8, _MatmulMConfig(32, 64, 4, 5)),
                (16, _MatmulMConfig(32, 64, 8, 3)),
                (32, _MatmulMConfig(32, 32, 8, 5)),
                (64, _MatmulMConfig(64, 32, 8, 3)),
                (256, _MatmulMConfig(32, 64, 4, 4)),
                (512, _MatmulMConfig(64, 64, 8, 3)),
                (1024, _MatmulMConfig(64, 128, 4, 3)),
                (2048, _MatmulMConfig(64, 64, 4, 3)),
            ),
        ),
        (4096, 512): _MatmulShapeConfig(  # Qwen3-8B tp8_o_proj
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 128, 8, 2)),
                (4, _MatmulMConfig(32, 128, 4, 2)),
                (8, _MatmulMConfig(16, 256, 4, 2)),
                (16, _MatmulMConfig(32, 256, 4, 3)),
                (32, _MatmulMConfig(32, 256, 8, 3)),
                (64, _MatmulMConfig(32, 128, 4, 5)),
                (256, _MatmulMConfig(64, 32, 8, 4)),
                (512, _MatmulMConfig(128, 128, 8, 3)),
                (1024, _MatmulMConfig(128, 64, 4, 4)),
                (2048, _MatmulMConfig(128, 128, 8, 3)),
            ),
        ),
        (18992, 4096): _MatmulShapeConfig(  # Qwen3-8B tp8_lm_head
            block_k=64,
            m_buckets=(
                (1, _MatmulMConfig(16, 64, 8, 5)),
                (4, _MatmulMConfig(16, 64, 8, 4)),
                (8, _MatmulMConfig(16, 64, 8, 5)),
                (16, _MatmulMConfig(16, 128, 4, 3)),
                (32, _MatmulMConfig(32, 64, 8, 5)),
                (64, _MatmulMConfig(64, 128, 8, 3)),
                (256, _MatmulMConfig(128, 128, 4, 3)),
                (512, _MatmulMConfig(128, 128, 4, 3)),
                (1024, _MatmulMConfig(128, 128, 4, 3)),
                (2048, _MatmulMConfig(128, 128, 4, 3)),
            ),
        ),
    },
}

_TUNED_MATMUL_CONFIGS_FOR_DEVICE: dict[tuple[int, int], _MatmulShapeConfig] | None = (
    None
)
_TUNED_MATMUL_ARCH_FAMILY: str | None = None
_TUNED_MATMUL_CONFIGS_RESOLVED = False

_HOPPER_GENERIC_MATMUL_CONFIG = _MatmulShapeConfig(
    block_k=128,
    m_buckets=(
        (1, _MatmulMConfig(16, 64, 4, 5)),
        (4, _MatmulMConfig(16, 64, 4, 5)),
        (8, _MatmulMConfig(16, 32, 4, 5)),
        (16, _MatmulMConfig(16, 32, 4, 5)),
        (32, _MatmulMConfig(32, 32, 4, 5)),
        (64, _MatmulMConfig(64, 32, 4, 5)),
        (256, _MatmulMConfig(64, 128, 4, 4)),
        (512, _MatmulMConfig(64, 128, 4, 4)),
        (1024, _MatmulMConfig(128, 128, 4, 3)),
        (2048, _MatmulMConfig(128, 128, 4, 3)),
    ),
)


class _MoEConfig(NamedTuple):
    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int


# One fused MoE config per expert shape, used for every M under
# VLLM_BATCH_INVARIANT=1. Key: (arch family, dtype, block_shape, E, N, K) with
# N and K as seen by the kernel (per-rank w2 shape[2] and w1 shape[2]).
_BATCH_INVARIANT_MOE_CONFIGS: dict[
    tuple[str, str | None, tuple[int, ...] | None, int, int, int], _MoEConfig
] = {
    # Qwen3-235B-A22B-FP8, TP=4
    ("blackwell", "fp8_w8a8", (128, 128), 128, 384, 4096): _MoEConfig(
        64, 128, 128, 4, 4
    ),
    # DeepSeek-V3.1, TP=4
    ("blackwell", "fp8_w8a8", (128, 128), 256, 512, 7168): _MoEConfig(
        32, 128, 128, 4, 3
    ),
    # GLM-5.3, TP=4
    ("blackwell", "fp8_w8a8", (128, 128), 256, 512, 6144): _MoEConfig(
        32, 128, 128, 4, 3
    ),
    # Qwen3-30B-A3B (bf16), TP=1
    ("blackwell", None, None, 128, 768, 2048): _MoEConfig(64, 128, 64, 4, 3),
    # Qwen3-30B-A3B-FP8, TP=1
    ("blackwell", "fp8_w8a8", (128, 128), 128, 768, 2048): _MoEConfig(
        64, 128, 128, 4, 4
    ),
}

# Shapes without a tuned entry keep this fixed config.
_BATCH_INVARIANT_MOE_DEFAULT_CONFIG: dict[str, int] = {
    "BLOCK_SIZE_M": 64,
    "BLOCK_SIZE_N": 64,
    "BLOCK_SIZE_K": 32,
    "GROUP_SIZE_M": 8,
    "SPLIT_K": 1,
}


def _get_tuned_matmul_arch_family(capability: DeviceCapability | None) -> str | None:
    if capability is None:
        return None
    if capability.major == 12:
        return "sm120"
    if capability.major == 10:
        return "blackwell"
    if capability.major == 9:
        return "hopper"
    if capability.major == 8 and capability.minor == 9:
        return "ada"
    if capability.major == 8 and capability.minor == 0:
        return "ampere"
    return None


def resolve_tuned_matmul_configs() -> None:
    global _TUNED_MATMUL_CONFIGS_FOR_DEVICE
    global _TUNED_MATMUL_ARCH_FAMILY
    global _TUNED_MATMUL_CONFIGS_RESOLVED

    if _TUNED_MATMUL_CONFIGS_RESOLVED:
        return

    # Normal vLLM initialization resolves this before torch.compile tracing.
    capability = (
        current_platform.get_device_capability() if current_platform.is_cuda() else None
    )
    arch_family = _get_tuned_matmul_arch_family(capability)
    _TUNED_MATMUL_ARCH_FAMILY = arch_family
    if arch_family is None:
        _TUNED_MATMUL_CONFIGS_FOR_DEVICE = None
    else:
        _TUNED_MATMUL_CONFIGS_FOR_DEVICE = _BATCH_INVARIANT_MATMUL_TUNED_CONFIGS.get(
            arch_family
        )
    _TUNED_MATMUL_CONFIGS_RESOLVED = True


def _get_matmul_config(
    M: int,
    N: int,
    K: int,
    dtype: torch.dtype,
    default: dict[str, int],
) -> dict[str, int]:
    if not _TUNED_MATMUL_CONFIGS_RESOLVED:
        resolve_tuned_matmul_configs()
    if dtype != torch.bfloat16:
        return default
    device_configs = _TUNED_MATMUL_CONFIGS_FOR_DEVICE
    if device_configs is None:
        return default
    shape_config = device_configs.get((N, K))
    if shape_config is None:
        if _TUNED_MATMUL_ARCH_FAMILY == "hopper":
            shape_config = _HOPPER_GENERIC_MATMUL_CONFIG
        else:
            return default
    # Values above the tuned range reuse the largest bucket;
    # shape-wide BLOCK_K keeps this batch-invariant.
    m_config = shape_config.m_buckets[-1][1]
    for max_m, bucket_config in shape_config.m_buckets:
        if max_m >= M:
            m_config = bucket_config
            break
    return {
        "BLOCK_SIZE_M": m_config.block_m,
        "BLOCK_SIZE_N": m_config.block_n,
        "BLOCK_SIZE_K": shape_config.block_k,
        "GROUP_SIZE_M": m_config.group_m,
        "num_warps": m_config.num_warps,
        "num_stages": m_config.num_stages,
    }


def _get_matmul_split_k(M: int, N: int, K: int, dtype: torch.dtype) -> tuple[int, bool]:
    """Return (K chunks, whether M takes the two-pass split-K kernels)."""
    if not _TUNED_MATMUL_CONFIGS_RESOLVED:
        resolve_tuned_matmul_configs()
    configs = _TUNED_MATMUL_CONFIGS_FOR_DEVICE
    shape_config = configs.get((N, K)) if configs and dtype == torch.bfloat16 else None
    if shape_config is None or shape_config.split_k == 1:
        return 1, False
    assert K % (shape_config.split_k * shape_config.block_k) == 0
    return shape_config.split_k, shape_config.m_split >= M


def _get_descriptor_matmul_config(
    M: int, N: int, K: int, dtype: torch.dtype
) -> dict[str, int]:
    """Select a config for the XPU descriptor matmul from shape and dtype.

    The default 128×128×64 config is optimized for large square-ish GEMMs but
    wastes resources on skinny shapes (small M during decode, or very tall/thin
    matrices during prefill).  Shape-dependent tuning closes the gap with oneDNN.

    Only BLOCK_SIZE_M/N and the launch parameters vary with M; dtype alone
    decides BLOCK_SIZE_K, so the K-reduction order never depends on batch size.
    """
    # fp32 uses smaller BLOCK_SIZE_K due to register pressure
    block_k = 32 if dtype == torch.float32 else 64

    if M <= 16:
        # Decode: M=1-16. Tiny M means most of a 128-row tile is wasted.
        # Use small M-block, wide N-block to maximize useful work per tile.
        return {
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 256,
            "BLOCK_SIZE_K": block_k,
            "GROUP_SIZE_M": 1,
            "num_stages": 4,
            "num_warps": 8,
        }
    elif M <= 64:
        # Small batch decode or very short prefill.
        return {
            "BLOCK_SIZE_M": 32,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": block_k,
            "GROUP_SIZE_M": 4,
            "num_stages": 4,
            "num_warps": 8,
        }
    else:
        # Medium and large prefill (M > 64). 64×128 tiles provide the best
        # balance of register pressure vs parallelism on Intel XPU.
        # M=2048, N=4096 → 32×32 = 1024 tiles, well above ~160 compute units.
        return {
            "BLOCK_SIZE_M": 64,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": block_k,
            "GROUP_SIZE_M": 8,
            "num_stages": 3,
            "num_warps": 8,
        }


def get_batch_invariant_moe_config(
    E: int,
    N: int,
    K: int,
    dtype: str | None,
    block_shape: list[int] | None = None,
) -> dict[str, int]:
    capability = (
        current_platform.get_device_capability() if current_platform.is_cuda() else None
    )
    family = _get_tuned_matmul_arch_family(capability)
    if family is not None:
        shape = tuple(block_shape) if block_shape is not None else None
        key = (family, dtype, shape, E, N, K)
        config = _BATCH_INVARIANT_MOE_CONFIGS.get(key)
        if config is not None:
            logger.info_once("Using tuned batch-invariant fused MoE config for %s", key)
            return {
                "BLOCK_SIZE_M": config.block_m,
                "BLOCK_SIZE_N": config.block_n,
                "BLOCK_SIZE_K": config.block_k,
                "GROUP_SIZE_M": 8,
                "SPLIT_K": 1,
                "num_warps": config.num_warps,
                "num_stages": config.num_stages,
            }
    return dict(_BATCH_INVARIANT_MOE_DEFAULT_CONFIG)
