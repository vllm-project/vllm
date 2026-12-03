# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm.model_executor.layers.quantization.online.lm_head import (
    _DRAFT_SOURCES,
    check_lm_head_weight_reload,
)
from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils
from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
    _should_share,
    share_target_lm_head,
)


class _UnquantizedHead(torch.nn.Module):
    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)


class _QuantizedHead(torch.nn.Module):
    """A head whose quant method packs the weights, leaving no `weight`."""

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.weight_packed = torch.nn.Parameter(
            weight.to(torch.int8), requires_grad=False
        )
        self.weight_scale = torch.nn.Parameter(
            torch.ones(weight.shape[0]), requires_grad=False
        )


def _eagle(has_own: bool = True):
    return SimpleNamespace(has_own_lm_head=has_own)


def test_quantized_draft_head_is_not_shared():
    """A quantized draft head cannot be compared, so it must keep its own copy.

    Reading `.weight` off a quantized ParallelLMHead raises AttributeError and
    used to abort engine startup for eagle3 drafts with an int8 lm_head.
    """
    weight = torch.ones(4, 8)
    shared = _should_share(
        _eagle(), "has_own_lm_head", _QuantizedHead(weight), _UnquantizedHead(weight)
    )
    assert shared is False


def test_quantized_target_head_is_not_shared():
    weight = torch.ones(4, 8)
    shared = _should_share(
        _eagle(), "has_own_lm_head", _UnquantizedHead(weight), _QuantizedHead(weight)
    )
    assert shared is False


def test_identical_unquantized_heads_are_shared():
    weight = torch.ones(4, 8)
    shared = _should_share(
        _eagle(), "has_own_lm_head", _UnquantizedHead(weight), _UnquantizedHead(weight)
    )
    assert shared is True


def test_distinct_unquantized_heads_are_not_shared():
    shared = _should_share(
        _eagle(),
        "has_own_lm_head",
        _UnquantizedHead(torch.ones(4, 8)),
        _UnquantizedHead(torch.zeros(4, 8)),
    )
    assert shared is False


def test_draft_without_own_head_is_shared():
    """The draft carries no head of its own, so the target's is adopted."""
    shared = _should_share(
        _eagle(has_own=False),
        "has_own_lm_head",
        None,
        _UnquantizedHead(torch.ones(4, 8)),
    )
    assert shared is True


def _drafter():
    drafter = torch.nn.Module()
    drafter.has_own_lm_head = False
    return drafter


@pytest.mark.parametrize("mode", ["copy", "shared", "bf16-source"])
def test_share_target_lm_head_installs_expected_head(monkeypatch, mode):
    weight = torch.ones(4, 8, dtype=torch.bfloat16)
    target, drafter = torch.nn.Module(), _drafter()
    target.lm_head = expected = _UnquantizedHead(weight)
    spec = None
    if mode == "copy":
        spec, expected = object(), object()
    elif mode == "bf16-source":
        target.lm_head = _QuantizedHead(weight)
        monkeypatch.setitem(_DRAFT_SOURCES, target.lm_head, expected)
    build_copy = Mock(return_value=expected)
    monkeypatch.setattr(eagle_utils, "quantized_lm_head_copy", build_copy)

    assert share_target_lm_head(drafter, target.lm_head, spec) is expected
    assert drafter.lm_head is expected
    if mode == "copy":
        build_copy.assert_called_once_with(target.lm_head, spec, retain_source=True)
    else:
        build_copy.assert_not_called()
    if mode == "bf16-source":
        assert target.lm_head not in _DRAFT_SOURCES
        for model in (target, drafter):
            with pytest.raises(NotImplementedError, match="separate draft source"):
                check_lm_head_weight_reload(model)


def test_share_target_lm_head_rejects_a_copy_without_sharing():
    """A quantized copy only exists for a drafter that shares the target head,
    e.g. not one with its own vocabulary (can_share False in DSpark)."""
    with pytest.raises(ValueError, match="needs a drafter that shares"):
        share_target_lm_head(
            _drafter(), _UnquantizedHead(torch.ones(4, 8)), object(), can_share=False
        )
    assert (
        share_target_lm_head(
            _drafter(), _UnquantizedHead(torch.ones(4, 8)), None, can_share=False
        )
        is None
    )


def _record_equal_device(monkeypatch, draft_w, target_w):
    """Run `_should_share` and report which device torch.equal compared on."""
    seen = []

    def fake_equal(a, b):
        seen.append(a.device.type)
        return True

    monkeypatch.setattr(torch, "equal", fake_equal)
    shared = _should_share(
        _eagle(),
        "has_own_lm_head",
        _UnquantizedHead(draft_w),
        _UnquantizedHead(target_w),
    )
    assert shared is True
    return seen


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_should_share_compares_on_gpu_with_plenty_of_headroom(monkeypatch):
    weight = torch.ones(4, 8, device="cuda")
    with patch(
        "vllm.v1.worker.gpu.spec_decode.eagle.utils.device_memory_info",
        return_value=(1 << 40, 1 << 40),
    ):
        assert _record_equal_device(monkeypatch, weight, weight) == ["cuda"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_should_share_compares_on_cpu_when_headroom_is_low(monkeypatch):
    """On UMA the raw `cudaMemGetInfo` free figure understates headroom, so the
    check has to read the corrected one instead of falling back to CPU."""
    weight = torch.ones(4, 8, device="cuda")
    with patch(
        "vllm.v1.worker.gpu.spec_decode.eagle.utils.device_memory_info",
        return_value=(0, 0),
    ):
        assert _record_equal_device(monkeypatch, weight, weight) == ["cpu"]
