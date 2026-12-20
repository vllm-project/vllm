# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from .mrcr_eval import score_mrcr

pytestmark = pytest.mark.skip_global_cleanup


def test_score_mrcr_exact_match_with_prefix_on_both():
    prefix = "abc1234567"
    body = "hello world"
    assert score_mrcr(prefix + body, prefix + body, prefix) == 1.0


def test_score_mrcr_missing_prefix_returns_zero():
    prefix = "abc1234567"
    body = "hello world"
    assert score_mrcr(body, prefix + body, prefix) == 0.0
    assert score_mrcr("wrong" + body, prefix + body, prefix) == 0.0


def test_score_mrcr_answer_without_prefix():
    prefix = "abc1234567"
    body = "hello world"
    assert score_mrcr(prefix + body, body, prefix) == 1.0


def test_score_mrcr_partial_match_compares_stripped_bodies():
    prefix = "abc1234567"
    assert score_mrcr(prefix + "abef", prefix + "abcd", prefix) == pytest.approx(0.5)


def test_score_mrcr_empty_prefix():
    assert score_mrcr("hello world", "hello world", "") == 1.0
    assert score_mrcr("abef", "abcd", "") == pytest.approx(0.5)
