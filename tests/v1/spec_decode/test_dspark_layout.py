# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only layout-resolution tests for DSpark draft configs.

`sample_from_anchor` selects the draft block layout: False is the fill-in
(1 + N) layout (the anchor is the bonus token), True is anchor-first (N
queries, the anchor predicts the first token). DSpark resolves the flag like
DFlash -- read `dflash_config` first, fall back to the top level, raise when
the two disagree -- but defaults to True (anchor-first) when neither sets it.
No GPU/NPU or weights are needed.
"""

from types import SimpleNamespace

import pytest

from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig


def _spec(nested, top, num_spec=7):
    dflash = {}
    if nested is not None:
        dflash["sample_from_anchor"] = nested
    hf_config = SimpleNamespace(dflash_config=dflash)
    if top is not None:
        hf_config.sample_from_anchor = top
    draft = SimpleNamespace(hf_config=hf_config)
    return SimpleNamespace(draft_model_config=draft, num_speculative_tokens=num_spec)


@pytest.mark.parametrize(
    "nested,top,expected",
    [
        (None, None, True),  # DSpark default is anchor-first
        (False, None, False),  # nested only
        (None, False, False),  # top level only
        (False, False, False),  # both agree
        (True, None, True),  # nested only
        (None, True, True),  # top level only
        (True, True, True),  # both agree
    ],
)
def test_dspark_resolves_layout(nested, top, expected):
    """`dflash_config` wins over the top level; missing means anchor-first."""
    cfg = DSparkSpeculatorConfig(_spec(nested, top))
    assert cfg.sample_from_anchor is expected
    # Query width follows the layout: 1 + N for fill-in, N for anchor-first.
    assert cfg.num_query_tokens == (7 if expected else 8)


@pytest.mark.parametrize("nested,top", [(True, False), (False, True)])
def test_dspark_conflicting_layout_raises(nested, top):
    """Contradictory nested and top-level flags must not resolve silently."""
    cfg = DSparkSpeculatorConfig(_spec(nested, top))
    with pytest.raises(ValueError, match="Conflicting sample_from_anchor"):
        _ = cfg.sample_from_anchor


@pytest.mark.parametrize(
    "config_cls,expected",
    [(DFlashSpeculatorConfig, False), (DSparkSpeculatorConfig, True)],
)
def test_family_default_sample_from_anchor(config_cls, expected):
    """Each family keeps its own default when the checkpoint sets no flag."""
    cfg = config_cls(_spec(None, None))
    assert cfg.sample_from_anchor is expected
