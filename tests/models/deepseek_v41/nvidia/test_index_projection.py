# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90 replicated projections for the DeepSeek-V4.1 indexer."""

import json

import pytest
import torch
from transformers import DeepseekV3Config

from tests.config_utils import create_test_vllm_config
from tests.model_executor.layers.test_mla_short_prefill_indexer import (
    INDEXER_LAYER,
    make_indexer_metadata,
)
from vllm.config import CUDAGraphMode, set_current_vllm_config
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.model_executor.kernels.linear import (
    HummingMxfp8LinearKernel,
    Mxfp8LinearLayerConfig,
)
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.models.deepseek_v41.attention import (
    DeepseekV4Indexer,
    DeepseekV4IndexerCache,
)
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_humming

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not current_platform.is_device_capability_family(90),
    reason="Requires SM90",
)


@pytest.mark.usefixtures("dist_init")
@pytest.mark.parametrize("enabled", [False, True])
def test_consistent_index_q_dispatch(monkeypatch, enabled):
    """A long decode cannot qualify a short prefill or a graph replay."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    config = create_test_vllm_config(
        additional_config={"ds41_consistent_index_q": True} if enabled else {}
    )
    config.parallel_config.tensor_parallel_size = 8
    config.attention_config.indexer_kv_dtype = "fp8"
    with set_current_vllm_config(config):
        cache = DeepseekV4IndexerCache(
            132, torch.uint8, INDEXER_LAYER, config.cache_config, 2
        )
        indexer = DeepseekV4Indexer(
            config,
            DeepseekV3Config(index_topk=512, index_n_heads=32, index_head_dim=128),
            hidden_size=128,
            q_lora_rank=128,
            quant_config=None,
            cache_config=config.cache_config,
            topk_indices_buffer=None,
            compress_ratio=2,
            prefix="model.layers.0.self_attn.indexer",
            owns_k=False,
            k_cache=cache,
            main_head_dim=512,
        )
    assert indexer._consistent_prefill_q is enabled
    if not enabled:
        assert not getattr(indexer.wq_b, "needs_consistent_prefill", False)
        return
    assert indexer.wq_b.needs_consistent_prefill
    assert not indexer._has_eager_prefill()
    meta = make_indexer_metadata(num_decodes=1, num_decode_tokens=1)
    ctx = ForwardContext({}, {INDEXER_LAYER: meta}, {})
    with override_forward_context(ctx):
        assert meta.prefill is not None
        meta.prefill.max_prefill_seq_len = 2047
        assert not indexer._has_eager_prefill()
        meta.prefill.max_prefill_seq_len = 2048
        assert indexer._has_eager_prefill()
        for mode in (CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE):
            ctx.cudagraph_runtime_mode = mode
            assert not indexer._has_eager_prefill()
        ctx.cudagraph_runtime_mode = CUDAGraphMode.NONE
        ctx.attn_metadata = {
            INDEXER_LAYER: make_indexer_metadata(
                num_decodes=1, num_decode_tokens=1, num_prefills=0, num_prefill_tokens=0
            )
        }
        assert not indexer._has_eager_prefill()


@pytest.mark.skipif(not has_humming(), reason="requires Humming")
@pytest.mark.usefixtures("dist_init")
def test_replicated_humming_prefill_is_repeatable(monkeypatch):
    """Replicas must agree on the same rows without forcing global determinism."""
    monkeypatch.setenv("VLLM_HUMMING_INPUT_QUANT_CONFIG", '{"a_dtype":"bfloat16"}')
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    n, k = 4096, 1280
    rng = torch.Generator(device="cuda").manual_seed(17)
    codes = torch.randint(
        0, 256, (n, k), dtype=torch.uint8, device="cuda", generator=rng
    )
    codes[(codes & 0x7F) == 0x7F] -= 1  # Exclude NaNs.
    blocks = torch.randint(
        112, 131, (n // 32, k // 32), dtype=torch.uint8, device="cuda", generator=rng
    )
    layer = ReplicatedLinear(
        k, n, bias=False, params_dtype=torch.bfloat16, disable_tp=True
    )
    layer.weight = torch.nn.Parameter(
        codes.view(torch.float8_e4m3fn), requires_grad=False
    )
    layer.weight_scale = torch.nn.Parameter(
        blocks.repeat_interleave(32, 0), requires_grad=False
    )
    layer.needs_consistent_prefill = True
    kernel = HummingMxfp8LinearKernel(Mxfp8LinearLayerConfig(weight_shape=(n, k)))
    kernel.process_weights_after_loading(layer)
    default = layer.humming_forward
    project = getattr(layer, "consistent_prefill_forward", default)
    x = torch.randn(8192, k, dtype=torch.bfloat16, device="cuda", generator=rng)
    y = project(x, skip_bias_add=True)
    torch.testing.assert_close(y, project(x, skip_bias_add=True), rtol=0, atol=0)
    assert not json.loads(default.compute_config)["use_batch_invariant"]
    assert json.loads(project.compute_config)["use_batch_invariant"]
    assert project.tensors is default.tensors
