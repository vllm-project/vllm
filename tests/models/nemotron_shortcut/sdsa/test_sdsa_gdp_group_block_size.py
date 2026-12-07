# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The state group size and the packed block size under HiSparse, for FP8 and
NVFP4 K/V."""

from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

from vllm.models.nemotron_shortcut.nvidia.sdsa.sdsa_cache import (  # noqa: E402
    GDP_LAYER_TYPES,
    SDSA_LAYER_TYPES,
    hisparse_state_group_layers,
    packed_sdsa_block_size,
)
from vllm.v1.hisparse.layout import (  # noqa: E402
    get_hisparse_kv_cache_layout,
    get_state_group_layers,
    plan_state_groups,
)

pytestmark = pytest.mark.skip_global_cleanup

NUM_SDSA = 12
NUM_GDP = 40
MAMBA_PAGE = 384_000  # bytes, one GDP state
ALIGNMENT = 64  # the SDSA page
FP8_TOKEN = 2 * 256  # K and V, one head, FP8
NVFP4_TOKEN = 2 * (256 // 2 + 256 // 16)  # K and V: packed data + block scales


def _config(
    cache_dtype: str,
    hisparse: bool = True,
    num_sdsa: int = NUM_SDSA,
    num_gdp: int = NUM_GDP,
):
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        speculative_config=None,
        attention_config=SimpleNamespace(
            hisparse_config=object() if hisparse else None
        ),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                index_topk=2048,
                layer_types=[SDSA_LAYER_TYPES[0]] * num_sdsa
                + [GDP_LAYER_TYPES[0]] * num_gdp,
            )
        ),
    )


def test_token_bytes():
    assert (FP8_TOKEN, NVFP4_TOKEN) == (512, 288)


def test_nvfp4_row_is_the_block_size_input():
    # The HiSparse NVFP4 row is the token size the packed block is sized with.
    from vllm.models.nemotron_shortcut.nvidia.sdsa.nvfp4_rows import (
        nvfp4_row_layout,
    )

    assert nvfp4_row_layout(256).row_bytes == NVFP4_TOKEN


@pytest.mark.parametrize(
    ("cache_dtype", "expected"),
    [("fp8", NUM_SDSA), ("auto", NUM_SDSA), ("bfloat16", NUM_SDSA), ("nvfp4", 6)],
)
def test_state_group_layers(cache_dtype, expected):
    assert hisparse_state_group_layers(_config(cache_dtype), NUM_SDSA) == expected


def test_state_group_layers_never_exceeds_the_sparse_layers():
    assert hisparse_state_group_layers(_config("nvfp4"), 4) == 4


@pytest.mark.parametrize(
    ("cache_dtype", "token_bytes", "expected"),
    [
        # FP8 keeps the default grouping: 10 states per row, 640-token block.
        ("fp8", FP8_TOKEN, 640),
        # NVFP4 with 6-layer groups: 704 (10-layer groups would give 1152).
        ("nvfp4", NVFP4_TOKEN, 704),
    ],
)
def test_block_size(cache_dtype, token_bytes, expected):
    assert (
        packed_sdsa_block_size(_config(cache_dtype), token_bytes, MAMBA_PAGE, ALIGNMENT)
        == expected
    )


@pytest.mark.parametrize(
    ("target", "num_state", "expected"),
    [
        # 40 state layers: four groups of 10 (target 12), seven of 6 or 5 (target 6).
        (12, 40, (10, 10, 10, 10)),
        (6, 40, (6, 6, 6, 6, 6, 5, 5)),
        # Fewer than 1.5 times the target stays one group.
        (10, 14, (14,)),
        (10, 15, (8, 7)),
        (10, 10, (10,)),
        (12, 0, ()),
    ],
)
def test_plan_state_groups(target, num_state, expected):
    plan = plan_state_groups(target, num_state)
    assert plan == expected
    assert sum(plan) == num_state


class _ModelWithHook:
    @classmethod
    def get_hisparse_state_group_layers(cls, vllm_config, num_sparse_layers):
        return 3


@pytest.mark.parametrize(
    ("model_cls", "expected"), [(object, NUM_SDSA), (_ModelWithHook, 3)]
)
def test_layout_asks_the_model_for_the_state_group_size(model_cls, expected):
    # HiSparse's layout knows no K/V dtype: the model sets the target, which
    # defaults to the number of sparse layers.
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=["Arch"],
            registry=SimpleNamespace(
                resolve_model_cls=lambda architectures, model_config: (
                    model_cls,
                    architectures[0],
                )
            ),
        )
    )
    assert get_state_group_layers(config, NUM_SDSA) == expected


def test_block_holds_a_state_group_that_is_not_split():
    # 14 state layers and 10 sparse layers stay one group (under 1.5x), so a row
    # must hold all 14 states, not 7.
    config = _config("fp8", num_sdsa=10, num_gdp=14)
    block = packed_sdsa_block_size(config, FP8_TOKEN, MAMBA_PAGE, ALIGNMENT)
    assert block == 1088
    assert 10 * block * FP8_TOKEN >= 14 * MAMBA_PAGE


class _ModelWithLayout:
    @classmethod
    def get_hisparse_kv_cache_layout(cls, vllm_config):
        return "BLHNC"


@pytest.mark.parametrize(
    ("model_cls", "use_mla", "expected"),
    [
        (object, True, "BLHNC"),
        (object, False, "BLNHC"),
        # A one-head model that is not MLA names its layout.
        (_ModelWithLayout, False, "BLHNC"),
    ],
)
def test_hisparse_kv_cache_layout(model_cls, use_mla, expected):
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=["Arch"],
            use_mla=use_mla,
            registry=SimpleNamespace(
                resolve_model_cls=lambda architectures, model_config: (
                    model_cls,
                    architectures[0],
                )
            ),
        )
    )
    assert get_hisparse_kv_cache_layout(config) == expected
