# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The block-outer (BLHNC) KV cache of Nemotron Shortcut, on CPU: the
deployment the model refuses, and its block size and KV cache groups."""

from types import SimpleNamespace

import pytest
import torch

from tests.v1.core.utils import full_layer, mamba_layer
from vllm.config import CacheConfig
from vllm.models.nemotron_shortcut.nvidia.gdp import gdp_state_dtype, gdp_state_shape
from vllm.models.nemotron_shortcut.nvidia.model import check_supported
from vllm.models.nemotron_shortcut.nvidia.sdsa import backend
from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
from vllm.v1.core.kv_cache_planning import get_kv_cache_groups
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
    get_kv_quant_mode,
)
from vllm.v1.worker.utils import customize_attention_spec

from ..utils import make_config

# Three SDSA layers, six GDP layers and an extra SDSA layer in the MTP head.
NUM_SDSA, NUM_GDP = 3, 6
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
CORE_BYTES = 512
INDEXER_BYTES = 256
GDP_SHAPES = gdp_state_shape(
    1,
    MODEL_GDP["gdp_num_groups"],
    MODEL_GDP["gdp_num_heads"],
    MODEL_GDP["gdp_key_head_dim"],
    MODEL_GDP["gdp_head_dim"],
    MODEL_GDP["gdp_conv_kernel"],
    MODEL_GDP["gdp_num_householder"],
    MTP,
)
GDP_DTYPES = gdp_state_dtype(torch.bfloat16, "auto")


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


def core_spec(block_size: int, cache_dtype: str) -> AttentionSpec:
    """An SDSA core's spec in `cache_dtype`, as the worker customizes it."""
    spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=256,
        dtype=STR_DTYPE_TO_TORCH_DTYPE[cache_dtype],
        kv_quant_mode=get_kv_quant_mode(cache_dtype),
    )
    return customize_attention_spec(backend.SdsaAttentionBackend, spec, "core")


def layer_configs(block_size: int) -> dict:
    """Every SDSA core and indexer cache, and every GDP state, in layer order
    (each indexer right after its core), as the workers report them, with the
    SDSA backends' own specs (whole 64-token kernel blocks); the MTP head's core
    is NVFP4 (144 B per token for K and for V)."""
    core = core_spec(block_size, "fp8")
    mtp_core = core_spec(block_size, "nvfp4")
    index = customize_attention_spec(
        backend.SdsaIndexerBackend,  # type: ignore[type-abstract]
        MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=INDEXER_BYTES,
            dtype=torch.uint8,
            cache_role=SparseCacheRole.INDEXER,
        ),
        "indexer",
    )
    gdp = MambaSpec(
        block_size=block_size,
        shapes=GDP_SHAPES,
        dtypes=GDP_DTYPES,
        block_stride_alignment=1,
    )
    configs = {}
    for i, layer_type in enumerate(MODEL_LAYERS + ["shortcut_moe_attn"]):
        prefix = f"model.layers.{i}"
        if layer_type == "shortcut_moe_attn":
            is_mtp = i == len(MODEL_LAYERS)
            configs[f"{prefix}.self_attn.attn.core"] = full_layer(
                mtp_core if is_mtp else core
            )
            configs[f"{prefix}.self_attn.attn.indexer.cache"] = full_layer(index)
        elif layer_type != "mlp":
            configs[f"{prefix}.mixer"] = mamba_layer(
                gdp, enable_prefix_caching=True, num_speculative_blocks=MTP
            )
    return configs


def test_block_outer_row():
    """Core, indexer and GDP use separate groups with native page sizes."""
    config = vllm_config(draft_cache_dtype="nvfp4")
    block_size = config.cache_config.block_size
    groups = get_kv_cache_groups(config, layer_configs(block_size))
    gdp, core, indexer = groups
    assert len(gdp.layer_names) == NUM_GDP
    assert len(core.layer_names) == NUM_SDSA + 1
    assert indexer.layer_names == [
        name.removesuffix(".core") + ".indexer.cache" for name in core.layer_names
    ]
    assert core.page_size_bytes == block_size * (NUM_SDSA * CORE_BYTES + 288)
    assert indexer.page_size_bytes == block_size * (NUM_SDSA + 1) * INDEXER_BYTES
