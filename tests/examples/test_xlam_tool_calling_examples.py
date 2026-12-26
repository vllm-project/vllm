# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for xLAM tool-calling example safe expression handling."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

# Pure module tests that start no vLLM engine.
pytestmark = pytest.mark.skip_global_cleanup

EXAMPLES_DIR = Path(__file__).parents[2] / "examples" / "tool_calling"
XLAM_SCRIPTS = [
    pytest.param(
        "openai_chat_completion_client_with_tools_xlam.py", id="non-streaming"
    ),
    pytest.param(
        "openai_chat_completion_client_with_tools_xlam_streaming.py", id="streaming"
    ),
]


def _load_example_module(filename: str):
    path = EXAMPLES_DIR / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("filename", XLAM_SCRIPTS)
@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("25 * 17 + 31", "456"),
        ("(10 + 5) / 3", "5.0"),
        ("-4 + 2 ** 3", "4"),
        ("17 // 3", "5"),
        ("17 % 5", "2"),
        ("+3.5 * 2", "7.0"),
    ],
)
def test_calculate_expression_evaluates_benign_arithmetic(
    filename: str, expression: str, expected: str
):
    module = _load_example_module(filename)
    result = module.calculate_expression(expression)
    assert result == f"The result of {expression} is {expected}"


@pytest.mark.parametrize("filename", XLAM_SCRIPTS)
@pytest.mark.parametrize(
    "payload",
    [
        "__import__('os').name",
        "__import__('builtins').pow(2, 3)",
        "(lambda: 123)()",
        "open('nonexistent_file')",
        "().__class__.__base__.__subclasses__()",
        "True + 1",
        "9 ** 9 ** 9",
        "2 ** 1000",
        "((((2 ** 100) ** 2) ** 2) ** 2)",
        "1 + " * 100 + "1",
    ],
)
def test_calculate_expression_rejects_unsafe_or_oversized_payloads(
    filename: str, payload: str
):
    module = _load_example_module(filename)
    result = module.calculate_expression(payload)
    assert result.startswith(f"Could not calculate {payload}: ")


@pytest.mark.parametrize("filename", XLAM_SCRIPTS)
def test_calculate_expression_blocks_side_effects(filename: str, tmp_path: Path):
    module = _load_example_module(filename)
    canary = tmp_path / "pwned.txt"
    payload = f"__import__('pathlib').Path({str(canary)!r}).write_text('pwned')"
    result = module.calculate_expression(payload)
    assert result.startswith("Could not calculate ")
    assert not canary.exists()


def test_non_streaming_process_response_rejects_unknown_tool_and_non_object_args():
    module = _load_example_module("openai_chat_completion_client_with_tools_xlam.py")
    called = []

    class FakeClient:
        models = SimpleNamespace(
            list=lambda: SimpleNamespace(data=[SimpleNamespace(id="test-model")])
        )
        chat = SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: (
                    called.append(kwargs),
                    SimpleNamespace(
                        choices=[
                            SimpleNamespace(message=SimpleNamespace(content="done"))
                        ]
                    ),
                )[1]
            )
        )

    module.client = FakeClient()
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    tool_calls=[
                        SimpleNamespace(
                            id="call-1",
                            function=SimpleNamespace(
                                name="unknown_tool",
                                arguments=json.dumps({"expression": "1+1"}),
                            ),
                        ),
                        SimpleNamespace(
                            id="call-2",
                            function=SimpleNamespace(
                                name="calculate_expression",
                                arguments=json.dumps(["1+1"]),
                            ),
                        ),
                    ],
                )
            )
        ]
    )

    module.process_response(response, module.tool_functions, "test")
    assert len(called) == 1
    assert called[0]["messages"][1]["tool_calls"] == []


def test_streaming_process_stream_rejects_unknown_tool_and_non_object_args():
    module = _load_example_module(
        "openai_chat_completion_client_with_tools_xlam_streaming.py"
    )
    chunks = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                id="call-1",
                                function=SimpleNamespace(
                                    name="unknown_tool",
                                    arguments=json.dumps({"x": 1}),
                                ),
                            )
                        ],
                    )
                )
            ]
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                id="call-2",
                                function=SimpleNamespace(
                                    name="calculate_expression",
                                    arguments=json.dumps(["1+1"]),
                                ),
                            )
                        ],
                    )
                )
            ]
        ),
    ]

    # If either call raises outside the try/except or succeeds unexpectedly,
    # client.models.list() would fail (client is not set) or an exception escapes.
    module.process_stream(chunks, module.tool_functions, "test")
