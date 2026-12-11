# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The block-outer (BLHNC) KV cache of Nemotron Shortcut, on CPU: the
deployment the model refuses, and its block size and KV cache groups."""

import math
from types import SimpleNamespace

import pytest
import torch

from tests.v1.core.utils import full_layer, mamba_layer
from vllm.config import CacheConfig
from vllm.models.nemotron_shortcut.nvidia.gdp import gdp_state_dtype, gdp_state_shape
from vllm.models.nemotron_shortcut.nvidia.model import (
    NemotronShortcutForCausalLM,
    check_supported,
)
from vllm.models.nemotron_shortcut.nvidia.sdsa import SdsaConfig, backend
from vllm.models.nemotron_shortcut.nvidia.sdsa.attention import SdsaIndexerCache
from vllm.platforms import current_platform
from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
from vllm.v1.core.kv_cache_planning import get_kv_cache_groups
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
    get_kv_quant_mode,
)
from vllm.v1.worker.utils import AttentionGroup, customize_attention_spec

from ..utils import make_config

# A small hybrid model (not a real configuration): NUM_SDSA SDSA layers, one
# more with the MTP head, and NUM_GDP GDP layers, whose states a block row
# holds STATES_PER_ROW at a time; fp8 core K/V (one 256-dim head: 512 B per
# token) and BF16 indexer keys (256 B per token). The GDP state is sized so
# that counting the MTP core at 512 B per token, not 288, makes the block too
# small for STATES_PER_ROW states.
NUM_SDSA, NUM_GDP = 3, 6
MODEL_LAYERS = ["linear_attention", "shortcut_moe_gdp", "shortcut_moe_attn"] * NUM_SDSA
MODEL_LAYERS += ["mlp"]
STATES_PER_ROW = math.ceil(NUM_GDP / math.ceil(NUM_GDP / (NUM_SDSA + 1)))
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
    cache_dtype: str = "fp8",
    draft_cache_dtype: str | None = None,
    indexer_cache_dtype: str = "bf16",
    mtp_indexer_cache_dtype: str | None = None,
    pp: int = 1,
) -> SimpleNamespace:
    """A stand-in vLLM config, with an MTP head, holding the fields the model
    and the planner read."""
    sdsa_fields = dict(sdsa_indexer_dtype=indexer_cache_dtype)
    if mtp_indexer_cache_dtype is not None:
        sdsa_fields["sdsa_mtp_indexer_dtype"] = mtp_indexer_cache_dtype
    text_config = make_config(
        layer_types=MODEL_LAYERS,
        index_topk=2048,
        head_dim=256,
        **sdsa_fields,
        **MODEL_GDP,
    )
    cache_config = CacheConfig(
        block_size=64, cache_dtype=cache_dtype, enable_prefix_caching=True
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


@pytest.mark.parametrize("cache_dtype", ["fp8", "nvfp4"])
@pytest.mark.parametrize("block_size", [64, 256])
def test_hopper_compact_kernel_pages(cache_dtype, block_size, monkeypatch):
    """Core pages alias their BLHNC storage, with a distinct physical table."""
    monkeypatch.setattr(current_platform, "is_device_capability", lambda cap: cap == 90)
    spec = core_spec(block_size, cache_dtype)
    kernel_size = 64
    page_bytes = spec.copy_with_new_block_size(kernel_size).page_size_bytes
    assert spec.get_block_stride_alignment() == page_bytes
    width = spec.state_content_size_bytes
    storage = torch.zeros(3, 3 * spec.page_size_bytes, dtype=torch.uint8)
    manager = storage[:, spec.page_size_bytes : 2 * spec.page_size_bytes].view(
        3, 1, block_size, width
    )
    pages_per_block = block_size // kernel_size
    group = AttentionGroup(
        backend.SdsaAttentionBackend,
        ["core"],
        spec,
        0,
        kernel_block_size=kernel_size,
        kernel_block_table=torch.empty(1, 1, 2 * pages_per_block, dtype=torch.int32),
        kernel_block_offsets=torch.arange(pages_per_block, dtype=torch.int32),
    )
    pages = group.map_kv_cache_to_kernel_blocks(manager)
    table = group.map_to_kernel_block_table(torch.tensor([[2, 1]], dtype=torch.int32))
    assert pages.is_contiguous() and group.kernel_block_stride == 3 * pages_per_block
    pages[table[0], 0, 0, 0] = 31
    assert manager[1:, 0, ::kernel_size, 0].eq(31).all()
    assert torch.equal(group.map_kv_cache_to_manager_blocks(pages, 3), manager)
    assert storage[:, : spec.page_size_bytes].eq(0).all()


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
    """The planner packs the block the model sizes: each SDSA indexer cache in
    its core's group, and each GDP group STATES_PER_ROW states. An NVFP4 MTP head
    next to an fp8 target holds its core in 288 B per token, not 512, and the
    block is sized for that row."""
    config = vllm_config(draft_cache_dtype="nvfp4")
    state_bytes = sum(
        math.prod(shape) * dtype.itemsize
        for shape, dtype in zip(GDP_SHAPES, GDP_DTYPES, strict=True)
    )
    hook = NemotronShortcutForCausalLM.get_packed_hybrid_block_size
    block_size = hook(config, CORE_BYTES, state_bytes, 64)
    configs = layer_configs(block_size)
    groups = get_kv_cache_groups(config, configs)
    sdsa = [g for g in groups if any(n.endswith(".core") for n in g.layer_names)]
    assert len(sdsa) == 1
    cores = [name for name in sdsa[0].layer_names if name.endswith(".core")]
    assert len(cores) == NUM_SDSA + 1
    assert sorted(sdsa[0].layer_names) == sorted(
        cores + [name.removesuffix(".core") + ".indexer.cache" for name in cores]
    )
    gdp_groups = [g for g in groups if g is not sdsa[0]]
    num_groups = NUM_GDP // STATES_PER_ROW
    sizes = [len(group.layer_names) for group in gdp_groups]
    assert sizes == [STATES_PER_ROW] * num_groups


def test_mtp_indexer_cache_follows_its_own_kv_cache():
    """The MTP head's indexer cache follows the head's KV cache dtype, not the
    target's, and sdsa_mtp_indexer_dtype sets it."""
    hook = NemotronShortcutForCausalLM.get_packed_hybrid_block_size
    fields = dict(cache_dtype="nvfp4", draft_cache_dtype="fp8")
    config = vllm_config(**fields, indexer_cache_dtype="auto")
    auto = hook(config, CORE_BYTES, 1 << 20, 64)
    block = {
        dtype: hook(
            vllm_config(
                **fields, indexer_cache_dtype="auto", mtp_indexer_cache_dtype=dtype
            ),
            CORE_BYTES,
            1 << 20,
            64,
        )
        for dtype in ("bf16", "fp8", "nvfp4")
    }
    # The head uses 256, 128 or 72 bytes per key, respectively.
    assert auto is not None and auto == block["fp8"]
    assert block["bf16"] is not None and block["nvfp4"] is not None
    assert block["bf16"] < auto < block["nvfp4"]


def test_mtp_indexer_uses_aligned_block_size(default_vllm_config):
    draft = CacheConfig(block_size=64, cache_dtype="bfloat16")
    indexer = SdsaIndexerCache(SdsaConfig(indexer_dtype="bf16"), "mtp.indexer", draft)
    default_vllm_config.cache_config.block_size = 384

    spec = indexer.get_kv_cache_config(default_vllm_config).spec
    assert spec.block_size == 384
    assert spec.page_size_bytes == 384 * INDEXER_BYTES
