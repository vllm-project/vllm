# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Config-only DFlash behavior.

`dflash_has_any_non_causal` decides pre-build whether the draft needs a
non-causal-capable backend, so its branch table (explicit override, SWA-derived
per-layer causality, and the no-`layer_types` fallback) is worth pinning.
"""

from types import SimpleNamespace

import pytest

from vllm.model_executor.models.qwen3_dflash import (
    _dflash_layer_causal,
    _get_dflash_fc_input_size,
    _resolve_layer_attention,
    dflash_has_any_non_causal,
    dflash_has_any_sliding,
)
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    get_eagle3_aux_layers_from_config,
)


def _config(num_hidden_layers, layer_types=None, causal_override=None, is_causal=None):
    dflash_config = None if causal_override is None else {"causal": causal_override}
    return SimpleNamespace(
        num_hidden_layers=num_hidden_layers,
        layer_types=layer_types,
        dflash_config=dflash_config,
        is_causal=is_causal,
    )


@pytest.mark.parametrize(
    "config,expected",
    [
        # Override forces causality on every layer, ignoring layer_types.
        (_config(2, layer_types=["full_attention"] * 2, causal_override=True), False),
        # Override forces non-causal on every layer.
        (
            _config(2, layer_types=["sliding_attention"] * 2, causal_override=False),
            True,
        ),
        # DFlash2 stores the explicit attention semantics at the top level.
        (
            _config(
                2,
                layer_types=["sliding_attention"] * 2,
                is_causal=False,
            ),
            True,
        ),
        (
            _config(2, layer_types=["full_attention"] * 2, is_causal=True),
            False,
        ),
        # SWA-derived: full-attention layers are non-causal.
        (_config(2, layer_types=["sliding_attention", "full_attention"]), True),
        # SWA-derived: all-sliding is fully causal.
        (_config(2, layer_types=["sliding_attention", "sliding_attention"]), False),
        # No layer_types -> non-causal fallback.
        (_config(2, layer_types=None), True),
        (_config(2, layer_types=[]), True),
    ],
)
def test_dflash_has_any_non_causal(config, expected):
    assert dflash_has_any_non_causal(config) is expected


def _window_config(layer_types=None, windows=None, max_positions=32768):
    return SimpleNamespace(
        num_hidden_layers=len(windows or layer_types or [None] * 5),
        layer_types=layer_types,
        dflash_config={"draft_layer_context_windows": windows}
        if windows is not None
        else {},
        max_position_embeddings=max_positions,
    )


def test_layer_window_from_layer_types():
    config = _window_config(
        layer_types=["sliding_attention", "full_attention"],
        max_positions=32768,
    )
    config.dflash_config["swa_window_size"] = 2048
    assert _resolve_layer_attention(config, 0)[0] == 2048
    assert _resolve_layer_attention(config, 1)[0] is None


def test_layer_window_from_per_layer_context_windows():
    """Qwen3.8-27B-DMTP states the window per layer and leaves `layer_types` at
    full attention; the layer still runs with the window it was trained with."""
    config = _window_config(layer_types=["full_attention"] * 5, windows=[2048] * 5)
    assert dflash_has_any_sliding(config) is True
    assert [_resolve_layer_attention(config, i)[0] for i in range(5)] == [2048] * 5


def test_per_layer_window_wider_than_context_is_full_attention():
    """Qwen3.6-27B-DMTP records a 4096 window for a 3072-token model, so the
    window never binds and the layers stay full attention."""
    config = _window_config(
        layer_types=["full_attention"] * 5,
        windows=[4096] * 5,
        max_positions=3072,
    )
    assert dflash_has_any_sliding(config) is False
    assert _resolve_layer_attention(config, 0)[0] is None


def test_layer_types_win_over_per_layer_windows():
    config = _window_config(layer_types=["sliding_attention"] * 2, windows=[512, 512])
    config.dflash_config["swa_window_size"] = 2048
    assert _resolve_layer_attention(config, 0)[0] == 2048


def test_dflash_layer_causal_is_per_layer():
    config = _config(2, layer_types=["sliding_attention", "full_attention"])
    assert _dflash_layer_causal(config, 0) is True
    assert _dflash_layer_causal(config, 1) is False


def test_dflash_layer_causal_honors_top_level_override():
    config = _config(
        2,
        layer_types=["sliding_attention", "full_attention"],
        is_causal=False,
    )
    assert _dflash_layer_causal(config, 0) is False
    assert _dflash_layer_causal(config, 1) is False


def _vllm_config(**draft_config):
    config = SimpleNamespace(**draft_config)
    return SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config=config)
        )
    )


def test_dflash_fc_uses_aux_layer_count():
    vllm_config = _vllm_config(
        num_hidden_layers=5,
        hidden_size=4096,
        target_hidden_size=None,
        target_layer_ids=[1, 17, 32],
    )

    assert _get_dflash_fc_input_size(vllm_config) == 3 * 4096


def test_dflash_target_layers_map_to_post_layer_boundaries():
    vllm_config = _vllm_config(
        dflash_config={"target_layer_ids": [0, 16, 31]},
    )

    assert get_eagle3_aux_layers_from_config(vllm_config.speculative_config) == (
        1,
        17,
        32,
    )


@pytest.mark.parametrize("config_name", ["dflash_config", "eagle_config"])
def test_eagle_aux_layers_preserves_legacy_layer_ids(config_name):
    layer_ids = [1, 17, 32]
    vllm_config = _vllm_config(
        **{config_name: {"layer_ids": layer_ids}},
    )

    assert get_eagle3_aux_layers_from_config(vllm_config.speculative_config) == tuple(
        layer_ids
    )
