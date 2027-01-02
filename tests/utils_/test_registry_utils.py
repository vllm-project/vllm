# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.utils.registry import ExtensionManager


def test_register_and_load():
    manager = ExtensionManager()

    @manager.register("dummy")
    class Dummy:
        def __init__(self, value: int, *, scale: int = 1) -> None:
            self.value = value * scale

    instance = manager.load("dummy", 2, scale=3)

    assert instance.value == 6


def test_load_unknown_name_fails():
    manager = ExtensionManager()

    with pytest.raises(AssertionError, match="Extension class missing not found"):
        manager.load("missing")
