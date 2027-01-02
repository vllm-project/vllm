# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hopper SDSA with BF16 indexer keys and K/V."""

from dataclasses import replace

import pytest
import torch

from tests.v1.attention.utils import BatchSpec
from vllm.models.nemotron_shortcut.nvidia.sdsa.flashinfer_ops import (
    missing_requirements,
)
from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import SdsaConfig
from vllm.platforms import current_platform

from .test_sdsa_backend import SdsaFixture, check_decode_cudagraph, worker_config

pytestmark = [
    pytest.mark.skipif(
        not current_platform.is_device_capability(90) or bool(missing_requirements()),
        reason="Hopper SDSA needs SM90 and its FlashInfer and FlashAttention 4 kernels",
    ),
    pytest.mark.usefixtures("dist_init"),
]


HOPPER_CONFIG = SdsaConfig(
    indexer_dtype="bf16",
    decode_core="fa4",
    prefill_core="fa4",
    decode_fused=False,
    prefill_fused=False,
)


@pytest.mark.parametrize("kv_cache_dtype", ["auto", "bfloat16"])
@torch.inference_mode()
def test_hopper_bf16_prefill_and_verify(kv_cache_dtype, workspace_init) -> None:
    """Compare mixed prefill and MTP verification with a reference on packed KV."""
    step = BatchSpec([2048, 2049, 2179], [4, 4, 129])
    worker = worker_config(
        96, 4096, step.compute_num_tokens(), kv_cache_dtype, drafts=3
    )
    SdsaFixture(worker, HOPPER_CONFIG, slack=3, packed_bf16=True).run([step])


@pytest.mark.parametrize("top_k", [512, 2048])
@torch.inference_mode()
def test_hopper_bf16_decode_cudagraph(top_k, workspace_init) -> None:
    """Replay MTP verification with new lengths and padded requests."""
    config = replace(HOPPER_CONFIG, top_k=top_k)
    check_decode_cudagraph(config, 96, 3, 131072, "bfloat16")
