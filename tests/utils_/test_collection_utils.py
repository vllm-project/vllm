# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from vllm.utils.collection_utils import (
    LazyDict,
    common_prefix,
    is_list_of_numbers,
)


@pytest.mark.parametrize(
    "value,expected",
    [
        ([], True),
        ([1, -2, 2**1024], True),
        ([1, 0.5], True),
        ([1, True], False),
        ([1, float("nan")], False),
        ([1, float("inf")], False),
        ([1, -float("inf")], False),
        ([1, "2"], False),
        ([[1]], False),
        ((1, 2), False),
        (None, False),
    ],
)
def test_is_list_of_numbers_checks_all_finite_non_boolean_items(value, expected):
    assert is_list_of_numbers(value) is expected


@pytest.mark.parametrize(
    ("inputs", "expected_output"),
    [
        ([""], ""),
        (["a"], "a"),
        (["a", "b"], ""),
        (["a", "ab"], "a"),
        (["a", "ab", "b"], ""),
        (["abc", "a", "ab"], "a"),
        (["aba", "abc", "ab"], "ab"),
    ],
)
def test_common_prefix(inputs, expected_output):
    assert common_prefix(inputs) == expected_output


def test_lazy_dict_is_lazy_and_caches():
    calls = []

    def factory():
        calls.append(1)
        return "value"

    d = LazyDict({"k": factory})
    assert calls == []  # not evaluated until accessed
    assert d["k"] == "value"
    assert d["k"] == "value"
    assert len(calls) == 1  # evaluated once, then cached


def test_lazy_dict_setitem_replaces_cached_value():
    """Overwriting a key must drop the value the old factory produced."""
    d = LazyDict({"k": lambda: "first"})
    assert d["k"] == "first"
    d["k"] = lambda: "second"
    assert d["k"] == "second"


def test_lazy_dict_setitem_before_access():
    d = LazyDict({"k": lambda: "first"})
    d["k"] = lambda: "second"
    assert d["k"] == "second"


def test_lazy_dict_new_key_and_missing_key():
    d = LazyDict({})
    d["new"] = lambda: "x"
    assert d["new"] == "x"
    assert len(d) == 1
    assert list(d) == ["new"]
    with pytest.raises(KeyError):
        d["missing"]
