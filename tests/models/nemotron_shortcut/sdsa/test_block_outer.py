# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The block-outer (BLHNC) KV cache plan of Nemotron Shortcut, on CPU: when it
is used, its block size, and where each cache sits in a block row."""

import contextlib
import copy
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

import vllm.config.vllm as vllm_config_mod
from tests.v1.core.utils import full_layer, mamba_layer
from vllm.config import CacheConfig, KVTransferConfig
from vllm.model_executor.models import ModelRegistry
from vllm.models.nemotron_shortcut.nvidia.block_outer import (
    block_outer_kv_supported,
    packed_block_size,
)
from vllm.models.nemotron_shortcut.nvidia.gdp import gdp_state_dtype, gdp_state_shape
from vllm.models.nemotron_shortcut.nvidia.model import NemotronShortcutForCausalLM
from vllm.models.nemotron_shortcut.nvidia.sdsa.attention import SdsaIndexerCache
from vllm.models.nemotron_shortcut.nvidia.sdsa.backend import (
    SdsaIndexerBackend,
    sdsa_attention_backend,
)
from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import SdsaConfig
from vllm.models.nemotron_shortcut.nvidia.vision import (
    NemotronShortcutForConditionalGeneration,
)
from vllm.platforms.interface import Platform
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.attention.backends.utils import (
    get_supported_kv_cache_layouts,
    resolve_kv_cache_layout,
)
from vllm.v1.core.kv_cache_planning import (
    _pool_bytes_per_block,
    get_kv_cache_config_from_groups,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayout,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)

from ..utils import make_config

# A Nemotron Shortcut model: 8 SDSA layers (9 with the MTP head), 32 GDP layers
# and 4 MLP layers; fp8 core K/V (one 256-dim head: 512 B per token).
MODEL_LAYERS = ["linear_attention"] + ["shortcut_moe_gdp"] * 3 + ["shortcut_moe_attn"]
MODEL_LAYERS = MODEL_LAYERS * 8 + ["mlp"] * 4
MODEL_GDP = dict(
    gdp_num_heads=24,
    gdp_num_groups=24,
    gdp_head_dim=64,
    gdp_key_head_dim=128,
    gdp_num_householder=3,
    gdp_conv_kernel=4,
)
CORE_BYTES = 512
INDEXER_BYTES = {"bf16": 256, "nvfp4": 72}
KERNEL_PAGE = 64
CORE_PAGE = KERNEL_PAGE * CORE_BYTES  # 32 KiB


def gdp_state_bytes(mtp: int, tp: int = 1) -> int:
    """One GDP layer's state on one TP rank: bf16 conv plus fp32 recurrent."""
    shapes = gdp_state_shape(
        tp,
        MODEL_GDP["gdp_num_groups"],
        MODEL_GDP["gdp_num_heads"],
        MODEL_GDP["gdp_key_head_dim"],
        MODEL_GDP["gdp_head_dim"],
        MODEL_GDP["gdp_conv_kernel"],
        MODEL_GDP["gdp_num_householder"],
        mtp,
    )
    dtypes = gdp_state_dtype(torch.bfloat16, "auto")
    return sum(
        math.prod(shape) * dtype.itemsize
        for shape, dtype in zip(shapes, dtypes, strict=True)
    )


def vllm_config(
    *,
    mtp: int = 7,
    indexer: str = "bf16",
    cache_dtype: str = "fp8",
    kv_connector: str | None = None,
    index_topk: int | None = 2048,
    layers=None,
    layout: str | None = None,
    draft_cache_dtype: str | None = None,
    pp: int = 1,
    dcp: int = 1,
    hisparse: bool = False,
) -> SimpleNamespace:
    """A stand-in vLLM config with the fields the planner hooks read."""
    text_config = make_config(
        layer_types=MODEL_LAYERS if layers is None else layers,
        index_topk=index_topk,
        head_dim=256,
        sdsa_indexer_dtype=indexer,
        **MODEL_GDP,
    )
    cache_config = CacheConfig(
        block_size=64, cache_dtype=cache_dtype, enable_prefix_caching=True
    )
    cache_config.kv_cache_layout = layout
    draft = None
    if mtp:
        draft = SimpleNamespace(
            hf_config=SimpleNamespace(model_type="nemotron_shortcut_mtp"),
            hf_text_config=SimpleNamespace(mtp_use_repeated_layer=True),
            use_mla=False,
            get_num_kv_heads=lambda _: 1,
            get_head_size=lambda: 256,
        )
    transfer = None
    if kv_connector is not None:
        transfer = KVTransferConfig(kv_connector=kv_connector, kv_role="kv_both")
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
            decode_context_parallel_size=dcp,
        ),
        speculative_config=(
            SimpleNamespace(
                draft_model_config=draft,
                draft_parallel_config=None,
                num_speculative_tokens=mtp,
                kv_cache_dtype=draft_cache_dtype,
            )
            if mtp
            else None
        ),
        num_speculative_tokens=mtp,
        kv_transfer_config=transfer,
        attention_config=SimpleNamespace(
            hisparse_config=object() if hisparse else None
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        compilation_config=SimpleNamespace(static_forward_context={}),
        use_flashinfer_replayssm=False,
    )


@pytest.fixture(autouse=True)
def default_layout(monkeypatch):
    monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)


# The block for 8 GDP states per row at TP 1 and the 64-token alignment.
BLOCK_SIZES = {
    (7, "bf16"): 1344,
    (0, "bf16"): 1216,
    (7, "nvfp4"): 1728,
    (0, "nvfp4"): 1536,
}


@pytest.mark.parametrize(("mtp", "indexer"), list(BLOCK_SIZES))
@pytest.mark.parametrize(("tp", "alignment"), [(1, 64), (4, 256)])
def test_block_size_fits_eight_gdp_states_per_row(mtp, indexer, tp, alignment):
    """A row of every SDSA layer's core and indexer pages holds 8 GDP states
    (32 GDP layers in 4 groups), and is the smallest block that does in whole
    kernel pages and the platform's alignment. The GDP state shards over TP and
    the SDSA caches do not, so the block shrinks with TP."""
    num_sdsa = 9 if mtp else 8
    state = gdp_state_bytes(mtp, tp)
    bytes_per_token = num_sdsa * (CORE_BYTES + INDEXER_BYTES[indexer])
    got = packed_block_size(
        num_sdsa, 32, CORE_BYTES, INDEXER_BYTES[indexer], state, alignment
    )
    step = math.lcm(alignment, KERNEL_PAGE)
    assert got % step == 0
    assert got * bytes_per_token >= 8 * state > (got - step) * bytes_per_token
    if tp == 1:
        assert got == BLOCK_SIZES[mtp, indexer]
    else:
        assert got < BLOCK_SIZES[mtp, indexer]


def indexer_layer(indexer_dtype: str) -> SdsaIndexerCache:
    """A built indexer cache layer, as the hook finds it, with its format."""
    layer = SdsaIndexerCache.__new__(SdsaIndexerCache)
    torch.nn.Module.__init__(layer)
    layer.sdsa_config = SdsaConfig(indexer_dtype=indexer_dtype)
    return layer


def align_block_size(monkeypatch, config) -> list[int]:
    """Run the platform's hybrid block sizing on the stand-in config, with the
    real SDSA backends; returns the per-token core bytes the hook was given."""
    seen = []
    hook = NemotronShortcutForCausalLM.get_packed_hybrid_block_size

    class Model(NemotronShortcutForCausalLM):
        @classmethod
        def get_packed_hybrid_block_size(cls, config, page_1_token, *args):
            seen.append(page_1_token)
            return hook(config, page_1_token, *args)

    monkeypatch.setattr(
        ModelRegistry, "resolve_model_cls", lambda *a, **k: (Model, None)
    )
    monkeypatch.setattr(
        vllm_config_mod, "set_current_vllm_config", lambda _: contextlib.nullcontext()
    )
    backends = [sdsa_attention_backend(config), SdsaIndexerBackend]
    monkeypatch.setattr(
        Platform, "_find_non_ssm_backends", classmethod(lambda cls, _: backends)
    )
    Platform._align_hybrid_block_size(config, backends[0])
    return seen


@pytest.mark.parametrize(("mtp", "packed", "today"), [(7, 1344, 2240), (0, 1216, 1792)])
def test_platform_sizes_the_block_from_the_model(monkeypatch, mtp, packed, today):
    """By default the platform takes the model's packed block and leaves GDP
    pages unpadded; the SDSA core's real spec gives the hook 512 B per token
    (fp8, one 256-dim K/V head). VLLM_KV_CACHE_LAYOUT=LBHNC gives today's
    layout: one core page holds a GDP state, and the GDP page is padded to it.
    The text and vision classes size the block alike, without SDSA the
    platform keeps sizing it, and the block is sized for the smallest indexer
    format of this worker's SDSA layers ("auto" resolves per layer), or of
    every format without a built layer."""
    config = vllm_config(mtp=mtp)
    assert align_block_size(monkeypatch, config) == [CORE_BYTES]
    assert config.cache_config.block_size == packed
    assert config.cache_config.mamba_block_size == packed
    assert config.cache_config.mamba_page_size_padded is None

    monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "LBHNC")
    config = vllm_config(mtp=mtp)
    align_block_size(monkeypatch, config)
    assert config.cache_config.block_size == today
    assert config.cache_config.mamba_page_size_padded == today * CORE_BYTES
    monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT")

    state = gdp_state_bytes(mtp)
    for model_cls in (
        NemotronShortcutForCausalLM,
        NemotronShortcutForConditionalGeneration,
    ):
        hook = model_cls.get_packed_hybrid_block_size
        assert hook(vllm_config(mtp=mtp), CORE_BYTES, state, 64) == packed
        no_sdsa = vllm_config(mtp=mtp, index_topk=None)
        assert hook(no_sdsa, CORE_BYTES, state, 64) is None

    hook = NemotronShortcutForCausalLM.get_packed_hybrid_block_size
    nvfp4 = BLOCK_SIZES[mtp, "nvfp4"]
    config = vllm_config(mtp=mtp, indexer="auto")
    assert hook(config, CORE_BYTES, state, 64) == nvfp4
    layers = config.compilation_config.static_forward_context
    layers["mtp.indexer.cache"] = indexer_layer("bf16")
    assert hook(config, CORE_BYTES, state, 64) == packed
    # An NVFP4 target next to a BF16 MTP head that the quantization skips.
    layers["target.indexer.cache"] = indexer_layer("nvfp4")
    assert hook(config, CORE_BYTES, state, 64) == nvfp4


def draft_of(config: SimpleNamespace) -> SimpleNamespace:
    """The draft's config: the target's, with the draft's KV cache dtype (as
    `SpeculativeConfig.apply_draft_overrides`)."""
    spec_config = config.speculative_config
    if spec_config is None or spec_config.kv_cache_dtype is None:
        return config
    # A copy, not dataclasses.replace, which drops the resolved kv_cache_layout.
    cache_config = copy.copy(config.cache_config)
    cache_config.cache_dtype = spec_config.kv_cache_dtype
    return SimpleNamespace(**{**vars(config), "cache_config": cache_config})


def resolve(config: SimpleNamespace) -> KVCacheLayout:
    """Resolve the layout from what the workers really declare: the indexer
    backend, and the core backend each SDSA layer picks from its config (the
    target's, and the MTP head's draft config)."""
    backends = [SdsaIndexerBackend, sdsa_attention_backend(config)]
    if config.speculative_config is not None:
        backends.append(sdsa_attention_backend(draft_of(config)))
    declared = [[layout.name for layout in get_supported_kv_cache_layouts(backends)]]
    return resolve_kv_cache_layout(config, declared)


@pytest.mark.parametrize(
    ("change", "supported"),
    [
        (dict(), True),  # the default
        (dict(env="BLHNC"), True),
        (dict(env="LBHNC"), False),
        (dict(layout="BLHNC"), True),  # a resolved layout is final
        (dict(layout="LBHNC"), False),
        (dict(index_topk=None), False),  # no SDSA: nothing to pack
        (dict(layers=["shortcut_moe_attn", "mlp"] * 4), False),  # no GDP
        (dict(cache_dtype="nvfp4"), False),  # two head slots: K and V
        (dict(draft_cache_dtype="nvfp4"), False),  # the MTP head's core too
        (dict(draft_cache_dtype="fp8"), True),
        (dict(pp=2), False),  # a stage's row holds only its SDSA layers
        (dict(dcp=2), False),  # slots from global positions
        (dict(hisparse=True), False),  # owns the grouping
        (dict(kv_connector="NixlConnector"), False),  # requires LBHNC
        (dict(kv_connector="OffloadingConnector"), False),  # requires LBHNC
        (dict(kv_connector="SimpleCPUOffloadConnector"), True),  # whole rows
        (dict(indexer="nvfp4"), True),
        (dict(mtp=0), True),
    ],
)
def test_fallbacks(monkeypatch, change, supported):
    """Block-outer is the default, VLLM_KV_CACHE_LAYOUT or a resolved layout
    overrides it, and where it does not work it falls back to LBHNC. The layout
    that the real declarations (and the connector's preference) resolve to is
    always the one the block was sized for."""
    change = dict(change)
    if (env := change.pop("env", None)) is not None:
        monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", env)
    config = vllm_config(**change)
    assert block_outer_kv_supported(config) is supported
    assert block_outer_kv_supported(draft_of(config)) is supported
    hook = NemotronShortcutForCausalLM.get_packed_hybrid_block_size
    packed = hook(config, CORE_BYTES, gdp_state_bytes(7), 64)
    assert (packed is not None) is supported
    resolved = resolve(vllm_config(**change))
    assert resolved == (KVCacheLayout.BLHNC if supported else KVCacheLayout.LBHNC)
    if not supported:
        # Not even forced: the declarations then refuse BLHNC.
        monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "BLHNC")
        refused = {"cache_dtype", "draft_cache_dtype", "pp", "dcp", "hisparse"}
        if change.keys() & refused:
            assert not block_outer_kv_supported(vllm_config(**change))
            with pytest.raises(ValueError, match="VLLM_KV_CACHE_LAYOUT=BLHNC"):
                resolve(vllm_config(**change))


def layer_configs(
    block_size: int,
    mtp: int,
    indexer: str,
    padded: int | None,
    mtp_indexer: str | None = None,
    mtp_core_head_size: int = 256,
):
    """Every SDSA core and indexer cache, and every GDP state, in layer order
    (each indexer right after its core), as the workers report them. The
    attention specs take whole 64-token kernel blocks, as
    `customize_attention_spec` sets for the SDSA backends. The MTP head's
    indexer and core may have their own formats."""
    kernel_blocks = MultipleOf(KERNEL_PAGE)
    core = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=256,
        dtype=torch.uint8,
        block_stride_alignment=kernel_blocks,
    )
    index = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=INDEXER_BYTES[indexer],
        dtype=torch.uint8,
        cache_role=SparseCacheRole.INDEXER,
        block_stride_alignment=kernel_blocks,
    )
    shapes = gdp_state_shape(1, 24, 24, 128, 64, 4, 3, mtp)
    gdp = MambaSpec(
        block_size=block_size,
        shapes=shapes,
        dtypes=gdp_state_dtype(torch.bfloat16, "auto"),
        page_size_padded=padded,
        block_stride_alignment=1,
    )
    mtp_index = replace(index, head_size=INDEXER_BYTES[mtp_indexer or indexer])
    mtp_core = replace(core, head_size=mtp_core_head_size)
    configs = {}
    sdsa = 0
    for i, layer_type in enumerate(MODEL_LAYERS + ["shortcut_moe_attn"] * (mtp > 0)):
        prefix = f"model.layers.{i}"
        if layer_type == "shortcut_moe_attn":
            configs[f"{prefix}.self_attn.attn.core"] = full_layer(
                mtp_core if i == len(MODEL_LAYERS) else core
            )
            configs[f"{prefix}.self_attn.attn.indexer.cache"] = full_layer(
                mtp_index if i == len(MODEL_LAYERS) else index
            )
            sdsa += 1
        elif layer_type != "mlp":
            configs[f"{prefix}.mixer"] = mamba_layer(
                gdp, enable_prefix_caching=True, num_speculative_blocks=mtp
            )
    assert sdsa == (9 if mtp else 8)
    return configs


def split_groups(groups):
    """The SDSA group and the GDP groups."""
    sdsa = [g for g in groups if any(n.endswith(".core") for n in g.layer_names)]
    assert len(sdsa) == 1
    return sdsa[0], [g for g in groups if g is not sdsa[0]]


@pytest.mark.parametrize(
    ("mtp", "indexer", "block_size", "row"),
    [
        (7, "bf16", 1344, 9_306_112),
        (0, "bf16", 1216, 7_471_104),
        (7, "nvfp4", 1728, 9_142_272),
        (0, "nvfp4", 1536, 7_372_800),
    ],
)
def test_block_outer_row(mtp, indexer, block_size, row):
    """Under BLHNC each block is one row: the SDSA group puts every core page,
    then every indexer page, and each of the 4 GDP groups puts 8 states at
    their own size. Pages do not overlap, every view's block stride is the row,
    a whole number of core and indexer kernel pages, and the row is the pool's
    bytes per block."""
    config = vllm_config(mtp=mtp, indexer=indexer, layout="BLHNC")
    configs = layer_configs(block_size, mtp, indexer, padded=None)
    groups = NemotronShortcutForCausalLM.get_kv_cache_groups(config, configs)
    num_sdsa = 9 if mtp else 8
    core_page = block_size * CORE_BYTES
    index_page = block_size * INDEXER_BYTES[indexer]
    index_kernel_page = KERNEL_PAGE * INDEXER_BYTES[indexer]
    state = gdp_state_bytes(mtp)

    attention, gdp_groups = split_groups(groups)
    names = attention.layer_names
    cores = [name for name in names if name.endswith(".core")]
    assert sorted(names) == sorted(
        cores + [name.removesuffix(".core") + ".indexer.cache" for name in cores]
    )
    assert len(cores) == num_sdsa
    assert [len(group.layer_names) for group in gdp_groups] == [8] * 4

    assert _pool_bytes_per_block(config, groups) == row
    assert row % CORE_PAGE == 0 and row % index_kernel_page == 0
    kv_cache_config = get_kv_cache_config_from_groups(config, groups, num_blocks=3)
    pages: dict[int, list[tuple[int, int]]] = {}
    for tensor in kv_cache_config.kv_cache_tensors:
        assert tensor.block_stride == row
        assert tensor.size == 3 * row
        name = tensor.layers[0]
        page = core_page if name.endswith(".core") else index_page
        if name.endswith(".mixer"):
            page = state
        assert tensor.layer_stride == page
        group = next(i for i, g in enumerate(groups) if name in g.layer_names)
        pages.setdefault(group, []).extend(
            (tensor.offset + i * page, page) for i in range(len(tensor.layers))
        )
        if name.endswith(".core"):
            assert tensor.offset == 0
            assert core_page % CORE_PAGE == 0
        elif name.endswith(".indexer.cache"):
            # Right after the cores; whole indexer kernel pages apart.
            assert tensor.offset == num_sdsa * core_page
            assert index_page % index_kernel_page == 0
            if mtp or indexer == "bf16":
                assert tensor.offset % index_kernel_page == 0
        else:
            assert tensor.offset == 0
    for group_pages in pages.values():
        group_pages.sort()
        assert group_pages[-1][0] + group_pages[-1][1] <= row
        for (start, size), (next_start, _) in zip(group_pages, group_pages[1:]):
            assert start + size <= next_start


def test_layer_compact_plan():
    """Under LBHNC (VLLM_KV_CACHE_LAYOUT=LBHNC) the plan is today's: the
    indexers join their core's group after the cores, and a block spans every
    core and indexer region. If the layout resolves to LBHNC after the block
    was sized for block-outer rows (a misprediction), grouping refuses it
    rather than overlaying GDP states larger than a core page; an MTP head's
    core of another KV dtype is padded as before."""
    block_size = 2240
    config = vllm_config(mtp=7, layout="LBHNC")
    configs = layer_configs(block_size, 7, "bf16", padded=block_size * CORE_BYTES)
    groups = NemotronShortcutForCausalLM.get_kv_cache_groups(config, configs)
    attention, gdp_groups = split_groups(groups)
    cores = [name for name in attention.layer_names if name.endswith(".core")]
    assert attention.layer_names == cores + [
        name.removesuffix(".core") + ".indexer.cache" for name in cores
    ]
    assert [len(group.layer_names) for group in gdp_groups] == [8] * 4
    assert _pool_bytes_per_block(config, groups) == 15_482_880

    configs = layer_configs(1344, 7, "bf16", padded=None)
    with pytest.raises(ValueError, match="sized for block-outer rows"):
        NemotronShortcutForCausalLM.get_kv_cache_groups(config, configs)

    # An NVFP4 MTP head next to an fp8 target (288 B per token, not 512).
    configs = layer_configs(
        block_size,
        7,
        "bf16",
        padded=block_size * CORE_BYTES,
        mtp_core_head_size=144,
    )
    groups = NemotronShortcutForCausalLM.get_kv_cache_groups(config, configs)
    attention, gdp_groups = split_groups(groups)
    assert len(attention.layer_names) == 18
    assert [len(group.layer_names) for group in gdp_groups] == [8] * 4
