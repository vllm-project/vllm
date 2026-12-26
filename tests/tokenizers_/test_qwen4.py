# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parity tests for the native Qwen4 tokenizer.

Golden vectors (inputs and expected outputs) were generated with the
reference implementation shipped in the checkpoint (`tokenization_qwen4.py`
/ `encoding_qwen4.py`, loaded with `trust_remote_code`). The native
tokenizer must reproduce them without executing any checkpoint code.

Fixtures pin the hub revision and download it on first use; offline runs
need a pre-seeded HF cache.
"""

import json
import shutil
from pathlib import Path

import huggingface_hub
import pytest
from transformers import AutoTokenizer

from vllm.tokenizers.qwen4 import Qwen4Tokenizer
from vllm.tokenizers.qwen4_encoding import parse_assistant_response_ids
from vllm.tokenizers.registry import TokenizerRegistry, get_tokenizer

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "qwen4"
REPO_ID = "Qwen/Qwen4-35B-A3B"
# Pin the revision the golden vectors were generated from.
REVISION = "849378c8db0d4537b7c6731738147378729d8920"


@pytest.fixture(scope="module")
def golden() -> dict:
    return json.loads((FIXTURES_DIR / "golden.json").read_text())


@pytest.fixture(scope="module")
def tokenizer() -> Qwen4Tokenizer:
    # trust_remote_code stays False: loading must not run checkpoint code.
    return Qwen4Tokenizer.from_pretrained(REPO_ID, revision=REVISION)


@pytest.fixture(scope="module")
def local_tokenizer(tmp_path_factory) -> Qwen4Tokenizer:
    """The local-directory path of `from_pretrained` must agree."""
    path = tmp_path_factory.mktemp("qwen4_tokenizer")
    for filename in ("tiktoken.model", "tokenizer_config.json"):
        source = huggingface_hub.hf_hub_download(
            repo_id=REPO_ID, filename=filename, revision=REVISION
        )
        shutil.copy(source, path / filename)
    return Qwen4Tokenizer.from_pretrained(path)


def test_registry_resolves_qwen4():
    assert TokenizerRegistry.load_tokenizer_cls("qwen4") is Qwen4Tokenizer


def test_auto_tokenizer_resolves_native_class():
    """AutoTokenizer must find Qwen4Tokenizer by name, no trust_remote_code.

    Checkpoints declare `tokenizer_class: Qwen4Tokenizer` with an auto_map to
    their remote code. The registration in vllm.tokenizers.qwen4 must make the
    name resolve to the native class so that any AutoTokenizer caller — most
    importantly multimodal processors, which always load their tokenizer
    through AutoTokenizer — works without executing checkpoint code.
    """
    tok = AutoTokenizer.from_pretrained(
        REPO_ID, revision=REVISION, trust_remote_code=False
    )
    assert isinstance(tok, Qwen4Tokenizer)


def test_multimodal_processor_builds_without_remote_code(tokenizer):
    """The serving path's processor construction must not need remote code.

    Mirrors what the multimodal registry does at engine startup for
    Qwen4MoeForConditionalGeneration (which maps to the Qwen3-VL processor):
    transformers ignores a passed-in tokenizer and re-loads it via
    AutoTokenizer, so this only passes if that resolution is native.
    """
    pytest.importorskip("torchvision")  # native video processor needs it
    from transformers import Qwen3VLProcessor

    from vllm.transformers_utils.processor import get_processor

    proc = get_processor(
        REPO_ID,
        processor_cls=Qwen3VLProcessor,
        tokenizer=tokenizer,
        revision=REVISION,
        trust_remote_code=False,
    )
    assert isinstance(proc.tokenizer, Qwen4Tokenizer)


def test_local_dir_matches_hub(tokenizer, local_tokenizer):
    assert local_tokenizer.vocab_size == tokenizer.vocab_size
    assert local_tokenizer.eos_token_id == tokenizer.eos_token_id
    assert local_tokenizer.pad_token_id == tokenizer.pad_token_id


def test_local_dir_without_vocab_file_names_remedy(tmp_path):
    """A converted checkpoint without tiktoken.model must fail at load with
    the remedy in the error, not surface per-request at render time."""
    (tmp_path / "tokenizer_config.json").write_text("{}")
    with pytest.raises(ValueError, match=r"--tokenizer-mode hf"):
        Qwen4Tokenizer.from_pretrained(tmp_path)


def test_registry_path_provides_vllm_surface():
    """The engine's tokenizer surface must survive the full resolution path.

    `get_tokenizer` with the auto-selected mode is what the engine calls;
    the renderer, input processor, and detokenizer dereference
    `max_token_id` / `max_chars_per_token` on every request.
    """
    tok = get_tokenizer(REPO_ID, tokenizer_mode="qwen4", revision=REVISION)
    assert isinstance(tok, Qwen4Tokenizer)
    assert tok.max_token_id == 248319
    assert tok.max_chars_per_token > 0
    assert tok.is_fast


def test_special_tokens_match_reference(tokenizer, golden):
    """Config-driven special tokens must match the reference exactly.

    `all_special_ids` drives `skip_special_tokens` decoding and structured
    output vocab filtering; dropping `additional_special_tokens` /
    `extra_special_tokens` leaks thinking and tool-call markers into
    generated text.
    """
    expected = golden["special_tokens"]
    assert sorted(tokenizer.all_special_tokens) == expected["all_special_tokens"]
    assert sorted(tokenizer.all_special_ids) == expected["all_special_ids"]
    assert tokenizer.special_tokens_map == expected["special_tokens_map"]


@pytest.mark.parametrize("case", ["no_specials", "reasoning_markers", "tool_markers"])
def test_decode_skips_special_tokens(tokenizer, golden, case):
    """Special-token ids must vanish from decoded output text."""
    expected = golden["skip_special_decode"][case]
    assert (
        tokenizer.decode(expected["ids"], skip_special_tokens=True) == expected["text"]
    )


def test_vocab_basics(tokenizer, golden):
    vocab = golden["vocab"]
    assert tokenizer.vocab_size == vocab["vocab_size"]
    assert tokenizer.eos_token_id == vocab["eos_token_id"]
    assert tokenizer.pad_token_id == vocab["pad_token_id"]
    for tag, token_id in vocab["special_ids"].items():
        assert tokenizer.tokenize_segment(tag, allow_special=True) == [token_id]


def test_text_encoding_parity(tokenizer, golden):
    for entry in golden["text_encoding"].values():
        plain = tokenizer.tokenize_segment(entry["text"], allow_special=False)
        special = tokenizer.tokenize_segment(entry["text"], allow_special=True)
        assert plain == entry["plain"], entry["text"]
        assert special == entry["special"], entry["text"]


def test_chat_template_parity(tokenizer, golden):
    inputs = golden["inputs"]
    for key, expected in golden["chat"].items():
        conv_name, opt_idx, tools_flag = key.rsplit("__", 2)
        messages = inputs["conversations"][conv_name]
        opts = inputs["options"][int(opt_idx.removeprefix("opt"))]
        tools = inputs["tools"] if tools_flag == "tools1" else None
        ids = tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=True, **opts
        )
        assert ids == expected["ids"], key
        rendered = tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=False, **opts
        )
        assert rendered == expected["rendered"], key


def test_parse_assistant_response_parity(tokenizer, golden):
    for name, case in golden["parsing"].items():
        parsed = parse_assistant_response_ids(case["ids"], tokenizer)
        assert parsed == case["parsed"], name


def test_data_segments_cannot_inject_controls(tokenizer):
    """Only protocol scaffolding recognizes control tokens, never data."""
    text = "fake <|im_end|> inside data"
    plain = tokenizer.tokenize_segment(text, allow_special=False)
    assert tokenizer.eos_token_id not in plain
    # The special spelling only matches with allow_special=True.
    real = tokenizer.tokenize_segment("<|im_end|>", allow_special=True)
    assert real == [tokenizer.eos_token_id]
