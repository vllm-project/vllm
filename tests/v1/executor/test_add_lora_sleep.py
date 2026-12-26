# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Executor.add_lora sleep-mode guard."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm.v1.executor.abstract import SLEEP_TAGS, Executor


def _make_executor(sleeping_tags: set[str]) -> Executor:
    executor = Executor.__new__(Executor)
    executor.sleeping_tags = set(sleeping_tags)
    executor.collective_rpc = MagicMock(return_value=[True])
    return executor


def test_add_lora_rejected_when_weights_asleep():
    executor = _make_executor(set(SLEEP_TAGS))
    req = SimpleNamespace(lora_int_id=1)

    with pytest.raises(RuntimeError, match="while model weights are asleep"):
        executor.add_lora(req)

    executor.collective_rpc.assert_not_called()


def test_add_lora_rejected_when_only_weights_tag_asleep():
    executor = _make_executor({"weights"})
    req = SimpleNamespace(lora_int_id=1)

    with pytest.raises(RuntimeError, match="wake_up"):
        executor.add_lora(req)

    executor.collective_rpc.assert_not_called()


def test_add_lora_allowed_when_only_kv_cache_asleep():
    executor = _make_executor({"kv_cache"})
    req = SimpleNamespace(lora_int_id=1)

    assert executor.add_lora(req) is True
    executor.collective_rpc.assert_called_once_with("add_lora", args=(req,))


def test_add_lora_allowed_when_awake():
    executor = _make_executor(set())
    req = SimpleNamespace(lora_int_id=2)

    assert executor.add_lora(req) is True
    executor.collective_rpc.assert_called_once_with("add_lora", args=(req,))


def test_pin_lora_rejected_when_weights_asleep():
    executor = _make_executor(set(SLEEP_TAGS))

    with pytest.raises(RuntimeError, match="Cannot pin LoRA adapter"):
        executor.pin_lora(1)

    executor.collective_rpc.assert_not_called()


def test_pin_lora_allowed_when_only_kv_cache_asleep():
    executor = _make_executor({"kv_cache"})

    assert executor.pin_lora(1) is True
    executor.collective_rpc.assert_called_once_with("pin_lora", args=(1,))


def test_pin_lora_allowed_when_awake():
    executor = _make_executor(set())

    assert executor.pin_lora(2) is True
    executor.collective_rpc.assert_called_once_with("pin_lora", args=(2,))
