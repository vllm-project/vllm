# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pin `FinishReason` across its copies in the engine-core protocol.

`FinishReason` crosses the engine-core protocol as an integer. The Rust
engine-core client mirrors it as `EngineCoreFinishReason` (`RUST_MIRROR`), and
the client's protocol fixture (`RUST_FIXTURE`) copies it by hand. A client
whose copy lacks a member cannot decode a batch that holds it, so the three
copies change together.
"""

import ast
from pathlib import Path
from typing import cast

import msgspec
import pytest
import regex as re

from tests.v1.core.test_persistent_state_scheduler import INPUT_COMPLETE
from vllm.v1.engine import (
    FINISH_REASON_STRINGS,
    EngineCoreOutput,
    EngineCoreOutputs,
    FinishReason,
)
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

pytestmark = pytest.mark.cpu_test

CLIENT_SRC = Path(__file__).resolve().parents[3] / "rust/src/engine-core-client/src"
RUST_MIRROR = CLIENT_SRC / "protocol" / "output.rs"
RUST_FIXTURE = CLIENT_SRC / "tests" / "python_compat.py"


def _rust_mirror_members(source: str) -> dict[str, int]:
    """The variants of `EngineCoreFinishReason` in `source`, named as Python
    names them (`InputComplete` is `INPUT_COMPLETE`)."""
    enum = re.search(r"pub enum EngineCoreFinishReason \{(.*?)\n\}", source, re.S)
    assert enum is not None, "EngineCoreFinishReason not found"
    return {
        re.sub(r"(?<!^)(?=[A-Z])", "_", name).upper(): int(value)
        for name, value in re.findall(r"^\s*(\w+) = (\d+),", enum[1], re.M)
    }


def _fixture_members(source: str) -> dict[str, int]:
    """The members of the `FinishReason` class in `source`.

    The fixture is parsed rather than imported: it prints its fixtures when it
    runs and needs `msgpack`, which vLLM does not install.
    """
    (enum,) = (
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.ClassDef) and node.name == "FinishReason"
    )
    return {
        cast(ast.Name, statement.targets[0]).id: ast.literal_eval(statement.value)
        for statement in enum.body
        if isinstance(statement, ast.Assign)
    }


def test_input_complete_crosses_the_engine_core_protocol_as_five():
    """The decoder accepts the value 5 and the encoder writes it back."""
    index = EngineCoreOutput.__struct_fields__.index("finish_reason")
    output = ["req", [7], *[None] * (index - 2), INPUT_COMPLETE]
    wire = [0, [output]]
    outputs = MsgpackDecoder(EngineCoreOutputs).decode(msgspec.msgpack.encode(wire))

    (frame,) = MsgpackEncoder().encode(outputs)

    assert msgspec.msgpack.decode(frame)[1][0][index] == INPUT_COMPLETE
    assert outputs.outputs[0].finish_reason is FinishReason.INPUT_COMPLETE


def test_input_complete_has_no_public_string_of_its_own():
    """It shows as "stop", and the public finish reasons stay the five."""
    assert FINISH_REASON_STRINGS == ("stop", "length", "abort", "error", "repetition")
    assert str(FinishReason(INPUT_COMPLETE)) == "stop"


def test_rust_mirror_and_fixture_copy_python_finish_reason():
    """Both Rust copies hold Python's members with Python's values."""
    python = {reason.name: reason.value for reason in FinishReason}

    assert _rust_mirror_members(RUST_MIRROR.read_text()) == python
    assert _fixture_members(RUST_FIXTURE.read_text()) == python
