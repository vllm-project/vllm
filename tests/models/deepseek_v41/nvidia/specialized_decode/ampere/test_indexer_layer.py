# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SM80 indexer layer needs no DeepGEMM: its op scores with the SM80
kernels, and a vLLM built for SM80 alone has no DeepGEMM. vLLM's layer, whose
op calls DeepGEMM, still refuses to be built without it. Host only."""

from types import SimpleNamespace

import pytest
import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers import sparse_attn_indexer as stock
from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.indexer import (
    AmpereSparseAttnIndexer,
)


def test_only_the_stock_layer_requires_deep_gemm(monkeypatch) -> None:
    monkeypatch.setattr(stock, "has_deep_gemm", lambda: False)
    monkeypatch.setattr(
        stock, "current_platform", SimpleNamespace(is_cuda=lambda: True)
    )
    config = VllmConfig()
    config.kernel_config.enable_jit_warmup = False
    arguments = dict(
        k_cache=None,
        quant_block_size=128,
        scale_fmt="ue8m0",
        topk_tokens=512,
        head_dim=64,
        max_model_len=4096,
        max_total_seq_len=8192,
        topk_indices_buffer=torch.zeros(1, dtype=torch.int32),
        skip_k_cache_insert=True,
    )
    with set_current_vllm_config(config):
        with pytest.raises(RuntimeError, match="DeepGEMM"):
            stock.SparseAttnIndexer(**arguments)
        assert isinstance(AmpereSparseAttnIndexer(**arguments), stock.SparseAttnIndexer)
