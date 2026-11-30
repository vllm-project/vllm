# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The skip-rearrange decision behind `EPLBConfig.min_rearrange_gain`.

Pure host arithmetic; no GPU or process group required.
"""

import pytest
import torch
from pydantic import ValidationError

from vllm.config.parallel import EPLBConfig
from vllm.distributed.eplb.eplb_state import (
    _rank_load_imbalance,
    _should_skip_rearrange,
)

EP_SIZE = 2


def _map(*experts: int) -> torch.Tensor:
    # One layer; physical expert i (rank i // 2) holds logical expert experts[i].
    return torch.tensor([list(experts)], dtype=torch.long)


def _loads(*loads: float) -> torch.Tensor:
    return torch.tensor([list(loads)], dtype=torch.float32)


def test_rank_load_imbalance():
    loads = _loads(10, 1, 10, 1)
    # rank 0: experts 0, 2 -> 20; rank 1: experts 1, 3 -> 2
    assert _rank_load_imbalance(_map(0, 2, 1, 3), loads, EP_SIZE) == pytest.approx(
        20 / 11
    )
    assert _rank_load_imbalance(_map(0, 1, 2, 3), loads, EP_SIZE) == pytest.approx(1.0)
    assert _rank_load_imbalance(_map(0, 1, 2, 3), _loads(0, 0, 0, 0), EP_SIZE) == 1.0


def test_rank_load_imbalance_splits_replicas():
    # Logical expert 0 has two replicas, one per rank: its load is split evenly.
    loads = _loads(10, 2, 2)
    mapping = torch.tensor([[0, 1, 0, 2]], dtype=torch.long)
    assert _rank_load_imbalance(mapping, loads, EP_SIZE) == pytest.approx(1.0)


# 1.05 -> 1.00 is a 4.8% gain; 1.82 -> 1.00 is a 45% gain.
SMALL_GAIN = (_map(0, 1, 2, 3), _map(0, 2, 1, 3), _loads(10, 9, 10, 11))
LARGE_GAIN = (_map(0, 2, 1, 3), _map(0, 1, 2, 3), _loads(10, 1, 10, 1))
NO_GAIN = (_map(0, 1, 2, 3), _map(2, 3, 0, 1), _loads(10, 9, 10, 11))


@pytest.mark.parametrize(
    "case, min_gain, expected_skip",
    [
        (SMALL_GAIN, 0.05, True),  # default: below the threshold
        (LARGE_GAIN, 0.05, False),  # default: above the threshold
        (NO_GAIN, 0.05, True),
        (SMALL_GAIN, 0.0, False),  # 0: always apply
        (LARGE_GAIN, 0.0, False),
        (NO_GAIN, 0.0, False),
        (SMALL_GAIN, 0.04, False),  # threshold just below the gain
    ],
)
def test_should_skip_rearrange(case, min_gain, expected_skip):
    old, new, loads = case
    skip, current, proposed = _should_skip_rearrange(old, new, loads, EP_SIZE, min_gain)
    assert skip is expected_skip
    assert current == pytest.approx(_rank_load_imbalance(old, loads, EP_SIZE))
    assert proposed == pytest.approx(_rank_load_imbalance(new, loads, EP_SIZE))


def test_min_rearrange_gain_config():
    assert EPLBConfig().min_rearrange_gain == 0.05
    assert EPLBConfig(min_rearrange_gain=0).min_rearrange_gain == 0
    for bad in (-0.1, 1.0):
        with pytest.raises(ValidationError):
            EPLBConfig(min_rearrange_gain=bad)
