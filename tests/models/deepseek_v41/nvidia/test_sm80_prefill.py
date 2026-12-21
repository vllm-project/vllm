# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routing tests. These need neither a model checkpoint nor a CUDA device."""

import pytest
import torch

from vllm.models.deepseek_v41.nvidia.sm80_prefill import (
    layer_scope,
    requested_ops,
    step_ops,
    use_compact,
    use_grouped_mqa,
    use_marlin,
    use_mhc,
)
from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

_ALL = frozenset(("compact", "mqa", "mhc", "marlin"))


def _active():
    return use_compact(), use_grouped_mqa(), use_mhc(), use_marlin()


def test_prefill_opt_in():
    assert not requested_ops({})
    assert not requested_ops({"other_key": True})
    assert requested_ops({"sm80_prefill": ["mqa", "marlin"]}) == {"mqa", "marlin"}
    for invalid in ("all", None, [True], ["mqa", "unknown"], [{}]):
        with pytest.raises(ValueError, match="sm80_prefill"):
            requested_ops({"sm80_prefill": invalid})


@pytest.mark.parametrize(
    "prefill,decode,capturing,expected",
    [
        (4096, 0, False, _ALL),
        (2048, 6, False, {"compact"}),
        (0, 6, False, set()),
        (4096, 0, True, set()),
        (0, 0, False, set()),
    ],
)
def test_prefill_steps(prefill, decode, capturing, expected):
    meta = DeepseekSparseSWAMetadata(
        block_table=torch.empty((0, 0), dtype=torch.int32),
        slot_mapping=torch.empty(0, dtype=torch.int64),
        block_size=64,
        num_prefill_tokens=prefill,
        num_decode_tokens=decode,
    )
    assert step_ops(_ALL, meta, capturing=capturing) == expected
    assert not step_ops(_ALL, None, capturing=capturing)
    assert not step_ops(frozenset(), meta, capturing=capturing)


def test_prefill_layer_lifetime():
    assert not any(_active())
    for i in range(40):
        with layer_scope(_ALL, i):
            assert use_compact()
            assert use_grouped_mqa() == (i in (2, 8, 14))
            assert use_mhc() == (i <= 20)
            assert use_marlin() == (i < 20)
            outer = _active()
            with pytest.raises(ArithmeticError), layer_scope(frozenset(("mhc",)), 8):
                assert _active() == (False, False, True, False)
                raise ArithmeticError
            assert _active() == outer
        assert not any(_active())
