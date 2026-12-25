# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from vllm.exceptions import VLLMValidationError
from vllm.renderers.constitution import (
    apply_constitution,
    constitution_sha256,
    load_constitution,
    merge_with_constitution,
)

CONSTITUTION = "# Constitution\nBe honest. Be safe."


def test_load_constitution_reads_file(tmp_path):
    f = tmp_path / "constitution.md"
    f.write_text(CONSTITUTION)
    assert load_constitution(str(f)) == CONSTITUTION


def test_load_constitution_literal_passthrough():
    assert load_constitution(CONSTITUTION) == CONSTITUTION


def test_load_constitution_rejects_empty():
    with pytest.raises(VLLMValidationError):
        load_constitution("   ")


def test_load_constitution_none():
    assert load_constitution(None) is None


def test_apply_constitution_no_constitution_passthrough():
    msgs = [{"role": "user", "content": "hi"}]
    assert apply_constitution(msgs, None) == msgs


def test_apply_constitution_prepends_when_no_system():
    msgs = [{"role": "user", "content": "hi"}]
    out = apply_constitution(msgs, CONSTITUTION, "auto")
    assert out[0] == {"role": "system", "content": CONSTITUTION}
    assert out[1] is msgs[0]


def test_apply_constitution_auto_merges_into_leading_system_string_content():
    msgs = [
        {"role": "system", "content": "You are the bank assistant."},
        {"role": "user", "content": "hi"},
    ]
    out = apply_constitution(msgs, CONSTITUTION, "auto")
    assert out[0]["content"] == CONSTITUTION + "\n\nYou are the bank assistant."
    assert out[0]["role"] == "system"
    assert out[1] == msgs[1]


def test_apply_constitution_auto_merges_into_list_content():
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": "You are the bank."}]},
        {"role": "user", "content": "hi"},
    ]
    out = apply_constitution(msgs, CONSTITUTION, "auto")
    assert out[0]["content"][0] == {
        "type": "text",
        "text": CONSTITUTION + "\n\n",
    }
    assert out[0]["content"][1] == {"type": "text", "text": "You are the bank."}


def test_apply_constitution_prepend_mode_adds_separate_message():
    msgs = [
        {"role": "system", "content": "You are the bank assistant."},
        {"role": "user", "content": "hi"},
    ]
    out = apply_constitution(msgs, CONSTITUTION, "prepend")
    assert [m["role"] for m in out] == ["system", "system", "user"]
    assert out[0]["content"] == CONSTITUTION
    assert out[1]["content"] == "You are the bank assistant."


def test_apply_constitution_empty_conversation():
    out = apply_constitution([], CONSTITUTION, "auto")
    assert out == [{"role": "system", "content": CONSTITUTION}]


def test_merge_with_constitution():
    assert merge_with_constitution(None, "a") == "a"
    assert merge_with_constitution(CONSTITUTION, None) == CONSTITUTION
    assert merge_with_constitution(CONSTITUTION, "a") == CONSTITUTION + "\n\na"


def test_constitution_sha256_stable():
    assert constitution_sha256("x") == constitution_sha256("x")
    assert constitution_sha256("x") != constitution_sha256("y")
