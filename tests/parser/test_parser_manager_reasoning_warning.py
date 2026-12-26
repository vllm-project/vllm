# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm.parser import parser_manager
from vllm.parser.parser_manager import ParserManager


def _make_tokenizer(special_tokens: list[object]) -> SimpleNamespace:
    return SimpleNamespace(all_special_tokens=special_tokens)


@pytest.mark.parametrize(
    ("special_tokens", "expected_tokens"),
    [
        (["<|im_end|>", "<think>", "</think>"], ("<think>", "</think>")),
        (
            [
                SimpleNamespace(content="<|endoftext|>"),
                SimpleNamespace(content="</think>"),
            ],
            ("</think>",),
        ),
        (["<|thought|>", "<|end_of_thought|>"], ("<|thought|>", "<|end_of_thought|>")),
    ],
)
def test_warns_when_special_reasoning_tokens_lack_reasoning_parser(
    special_tokens: list[object],
    expected_tokens: tuple[str, ...],
) -> None:
    tok = _make_tokenizer(special_tokens)
    with patch.object(parser_manager.logger, "warning_once") as warn_once:
        cls = ParserManager.get_parser(
            model_name="example/thinking-model",
            tokenizer=tok,  # type: ignore[arg-type]
        )
    assert cls is None
    warn_once.assert_called_once()
    msg, model_desc, matched = warn_once.call_args.args
    assert "--reasoning-parser" in msg
    assert "skip_special_tokens=True" in msg
    assert "example/thinking-model" in model_desc
    for token in expected_tokens:
        assert token in matched


def test_no_warning_for_ordinary_special_tokens_or_none_tokenizer() -> None:
    tok = _make_tokenizer(["<|endoftext|>", "<|im_start|>", "<|im_end|>"])
    with patch.object(parser_manager.logger, "warning_once") as warn_once:
        assert ParserManager.get_parser(tokenizer=tok) is None  # type: ignore[arg-type]
        assert ParserManager.get_parser(tokenizer=None) is None
    warn_once.assert_not_called()


def test_no_warning_when_reasoning_parser_is_configured() -> None:
    tok = _make_tokenizer(["<think>", "</think>"])
    fake_parser_cls = SimpleNamespace(
        reasoning_parser_cls=object,
        tool_parser_cls=None,
    )
    with (
        patch.object(ParserManager, "_compose_parser", return_value=fake_parser_cls),
        patch.object(ParserManager, "validate_parser_tokenizer"),
        patch.object(parser_manager.logger, "warning_once") as warn_once,
    ):
        cls = ParserManager.get_parser(
            reasoning_parser_name="qwen3",
            tokenizer=tok,  # type: ignore[arg-type]
        )
    assert cls is fake_parser_cls
    warn_once.assert_not_called()


def test_warns_when_only_tool_parser_is_configured() -> None:
    tok = _make_tokenizer(["<think>", "</think>"])
    fake_parser_cls = SimpleNamespace(
        reasoning_parser_cls=None,
        tool_parser_cls=object,
    )
    with (
        patch.object(ParserManager, "_compose_parser", return_value=fake_parser_cls),
        patch.object(ParserManager, "validate_parser_tokenizer"),
        patch.object(parser_manager.logger, "warning_once") as warn_once,
    ):
        cls = ParserManager.get_parser(
            tool_parser_name="hermes",
            enable_auto_tools=True,
            tokenizer=tok,  # type: ignore[arg-type]
        )
    assert cls is fake_parser_cls
    warn_once.assert_called_once()
