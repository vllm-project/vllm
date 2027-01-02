# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from decimal import Decimal

import pytest

from . import gsm8k_eval


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("The answer is 5.0.", Decimal("5")),
        ("We started at 30.\n#### -10", Decimal("-10")),
        ("The balance is −10.", Decimal("-10")),
        ("The total is $+1,234.50.", Decimal("1234.5")),
        ("The balance is −$1,234.50.", Decimal("-1234.50")),
        ("$7-$2", Decimal("2")),
        ("Final: -.75", Decimal("-0.75")),
        ("#### −0.00", Decimal("0")),
        ("#### 0005", Decimal("5")),
        ("#### 10\nA later figure is 1,234.", Decimal("1234")),
        ("7-2", Decimal("2")),
        ("No answer", None),
        ("The first guess was 5. Final: 1e3", None),
        ("The first guess was 5. Final: 1/2", None),
        ("Final: 1..2", None),
        ("Final: 12,34", None),
        ("Final: --5", None),
        ("Final: 1_000", None),
    ],
)
def test_get_answer_value(response: str, expected: Decimal | None) -> None:
    assert gsm8k_eval.get_answer_value(response) == expected


@pytest.mark.parametrize(
    ("response", "label", "accuracy", "invalid_rate"),
    [
        ("#### 5.00", "5", 1.0, 0.0),
        ("#### -5", "5", 0.0, 0.0),
        ("The balance is -$5.00", "-5", 1.0, 0.0),
        ("The balance is -$5.00", "5", 0.0, 0.0),
        ("#### 10", "-10", 0.0, 0.0),
        ("#### 5.7", "7", 0.0, 0.0),
        ("#### 9007199254740992.0000000001", "9007199254740992", 0.0, 0.0),
        ("#### -9999999", "-9999999", 1.0, 0.0),
        ("No answer", "-9999999", 0.0, 1.0),
    ],
)
def test_score_uses_exact_values_and_tracks_invalid_answers(
    response: str, label: str, accuracy: float, invalid_rate: float
) -> None:
    result = gsm8k_eval._score_gsm8k([response], [1], [Decimal(label)], 0, 32, 1.0)
    assert result["accuracy"] == accuracy
    assert result["invalid_rate"] == invalid_rate


def test_score_uses_same_normalization_for_dataset_labels(monkeypatch) -> None:
    test_data = [
        {"question": "A", "answer": "Earlier value: 50.\n#### -10"},
        {"question": "B", "answer": "#### 1,234.50"},
    ]
    monkeypatch.setattr(gsm8k_eval, "load_gsm8k_data", lambda: ([], test_data))
    _, labels = gsm8k_eval._build_gsm8k_prompts(num_questions=2, num_shots=0)
    result = gsm8k_eval._score_gsm8k(["-10.00", "$1234.5"], [1, 1], labels, 0, 32, 1.0)
    assert labels == [Decimal("-10"), Decimal("1234.50")]
    assert result["accuracy"] == 1.0
    assert result["invalid_rate"] == 0.0
