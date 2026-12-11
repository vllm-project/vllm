# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The block-outer (BLHNC) KV cache of Nemotron Shortcut, on CPU: the
deployment the model refuses."""

from types import SimpleNamespace

import pytest
import torch

from vllm.config import CacheConfig
from vllm.models.nemotron_shortcut.nvidia.model import check_supported

from ..utils import make_config

# A small hybrid model (not a real configuration): NUM_SDSA SDSA layers, one
# more with the MTP head, and two GDP layers per SDSA layer.
NUM_SDSA = 3
MODEL_LAYERS = ["linear_attention", "shortcut_moe_gdp", "shortcut_moe_attn"] * NUM_SDSA
MODEL_LAYERS += ["mlp"]
MODEL_GDP = dict(
    gdp_num_heads=8,
    gdp_num_groups=8,
    gdp_head_dim=128,
    gdp_key_head_dim=128,
    gdp_num_householder=2,
    gdp_conv_kernel=4,
)
MTP = 7


def vllm_config(
    *,
    draft_cache_dtype: str | None = None,
    pp: int = 1,
) -> SimpleNamespace:
    """A stand-in vLLM config, with an MTP head, holding the fields the model
    and the planner read."""
    text_config = make_config(
        layer_types=MODEL_LAYERS,
        index_topk=2048,
        head_dim=256,
        sdsa_indexer_dtype="bf16",
        **MODEL_GDP,
    )
    cache_config = CacheConfig(
        block_size=64, cache_dtype="fp8", enable_prefix_caching=True
    )
    cache_config.kv_cache_layout = "BLHNC"
    draft = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="nemotron_shortcut_mtp"),
        hf_text_config=SimpleNamespace(mtp_use_repeated_layer=True),
        use_mla=False,
        get_num_kv_heads=lambda _: 1,
        get_head_size=lambda: 256,
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=text_config,
            architecture="NemotronShortcutForCausalLM",
            dtype=torch.bfloat16,
            use_mla=False,
            # As ModelConfig reads them from the text config.
            get_num_kv_heads=lambda _: text_config.num_key_value_heads,
            get_head_size=lambda: text_config.head_dim,
        ),
        cache_config=cache_config,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=pp,
            decode_context_parallel_size=1,
        ),
        speculative_config=SimpleNamespace(
            draft_model_config=draft,
            draft_parallel_config=None,
            num_speculative_tokens=MTP,
            kv_cache_dtype=draft_cache_dtype,
        ),
        num_speculative_tokens=MTP,
        kv_transfer_config=None,
        attention_config=SimpleNamespace(hisparse_config=None),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        compilation_config=SimpleNamespace(static_forward_context={}),
        use_flashinfer_replayssm=False,
    )


@pytest.fixture(autouse=True)
def default_layout(monkeypatch):
    monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)


def test_refuses_pp():
    """The model refuses PP when it is built, before KV cache planning: the
    block row holds only a stage's layers."""
    with pytest.raises(ValueError, match="Pipeline parallelism is not supported"):
        check_supported(vllm_config(pp=2))
