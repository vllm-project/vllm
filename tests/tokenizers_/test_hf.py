# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import pickle
from copy import deepcopy

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import AutoTokenizer, TokenizersBackend

from vllm.tokenizers import TokenizerLike, get_tokenizer
from vllm.tokenizers.hf import (
    CachedHfTokenizer,
    ThreadSafeHFTokenizerMixin,
    encode_with_special_tokens_mask,
    get_cached_tokenizer,
    maybe_make_thread_pool,
)
from vllm.transformers_utils.processor import get_processor
from vllm.transformers_utils.processors.lfm3_vl import Lfm3VlProcessor
from vllm.transformers_utils.processors.moondream3 import Moondream3Processor
from vllm.transformers_utils.tokenizer import InvalidTokenizerConfig


@pytest.fixture
def local_tokenizer_dir(tmp_path):
    tokenizer = TokenizersBackend(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
        unk_token="[UNK]",
    )
    tokenizer.save_pretrained(tmp_path)
    return tmp_path


@pytest.mark.parametrize(
    "override",
    [
        {"init_inputs": ["../unused.txt"]},
        {"init_inputs": "invalid"},
        {"init_inputs": {"unused": 0}},
        {"vocab": "unused.txt"},
        {"merges": "../unused.txt"},
        {"vocab_file": "unused.txt"},
        {"merges_file": "unused.txt"},
        {"tokenizer_file": "unused.json"},
        {"gguf_file": "unused.gguf"},
    ],
)
def test_tokenizer_config_rejects_file_arguments(local_tokenizer_dir, override):
    (local_tokenizer_dir / "config.json").write_text('{"model_type": "llama"}')
    config = local_tokenizer_dir / "tokenizer_config.json"
    config.write_text(json.dumps(json.loads(config.read_text()) | override))

    with pytest.raises(InvalidTokenizerConfig, match="tokenizer_config.json"):
        get_tokenizer(local_tokenizer_dir, tokenizer_mode="hf")


def test_tokenizer_config_allows_inline_data(tmp_path):
    config = {
        "tokenizer_class": "GPT2Tokenizer",
        "init_inputs": [],
        "vocab": {"x": 0, "y": 1},
        "merges": [],
        "tokenizer_file": None,
    }
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config))

    tokenizer = CachedHfTokenizer.from_pretrained(tmp_path)
    assert tokenizer.encode("yx") == [1, 0]


def test_tokenizer_config_backend_override(local_tokenizer_dir):
    (local_tokenizer_dir / "tokenizer_config.json").write_text(
        '{"vocab": "unused.txt"}'
    )

    with pytest.raises(InvalidTokenizerConfig, match="tokenizer_config.json"):
        get_tokenizer(local_tokenizer_dir, tokenizer_cls=TokenizersBackend)


def test_tokenizer_config_validation_is_scoped_to_vllm(local_tokenizer_dir):
    config = local_tokenizer_dir / "tokenizer_config.json"
    data = json.loads(config.read_text())
    data["tokenizer_file"] = str(local_tokenizer_dir / "tokenizer.json")
    config.write_text(json.dumps(data))

    with pytest.raises(InvalidTokenizerConfig, match="tokenizer_file"):
        CachedHfTokenizer.from_pretrained(local_tokenizer_dir)

    tokenizer = AutoTokenizer.from_pretrained(local_tokenizer_dir)
    assert tokenizer.decode([0]) == "[UNK]"


@pytest.mark.parametrize(
    "load_processor",
    [
        get_processor,
        Lfm3VlProcessor.from_pretrained,
        Moondream3Processor.from_pretrained,
    ],
    ids=["auto", "lfm3_vl", "moondream3"],
)
def test_processor_rejects_tokenizer_config_file_argument(
    local_tokenizer_dir, load_processor
):
    (local_tokenizer_dir / "config.json").write_text('{"model_type": "llama"}')
    (local_tokenizer_dir / "tokenizer_config.json").write_text(
        '{"vocab": "unused.txt"}'
    )

    with pytest.raises(InvalidTokenizerConfig, match="tokenizer_config.json"):
        load_processor(str(local_tokenizer_dir), local_files_only=True)


def test_tokenizer_config_separate_tokenizer(local_tokenizer_dir, vllm_runner):
    config = local_tokenizer_dir / "tokenizer_config.json"
    data = json.loads(config.read_text())
    data["vocab"] = str(local_tokenizer_dir.parent / "unused.txt")
    config.write_text(json.dumps(data))

    with pytest.raises(ValueError, match="tokenizer_config.json"):
        vllm_runner(
            "vllm/tiny-random-LlamaForCausalLM",
            tokenizer_name=str(local_tokenizer_dir),
            enforce_eager=True,
        )


def test_cached_tokenizer_ignores_unrelated_jinja(local_tokenizer_dir):
    template = "{{ messages[0].content }}"
    (local_tokenizer_dir / "custom_chat.jinja").write_text(template)

    tokenizer = CachedHfTokenizer.from_pretrained(local_tokenizer_dir)
    assert tokenizer.chat_template is None


def test_cached_tokenizer_preserves_standard_chat_template(local_tokenizer_dir):
    (local_tokenizer_dir / "chat_template.jinja").write_text("standard")
    (local_tokenizer_dir / "custom_chat.jinja").write_text("fallback")

    tokenizer = CachedHfTokenizer.from_pretrained(local_tokenizer_dir)
    assert tokenizer.chat_template == "standard"


@pytest.mark.parametrize("wrapper", ["cached", "pooled", "recached"])
def test_special_tokens_mask_survives_wrapping_and_pickle(local_tokenizer_dir, wrapper):
    tokenizer = CachedHfTokenizer.from_pretrained(
        local_tokenizer_dir, bos_token="[BOS]", add_bos_token=True
    )
    if wrapper == "pooled":
        tokenizer = maybe_make_thread_pool(tokenizer, copies=2)
    elif wrapper == "recached":
        tokenizer = get_cached_tokenizer(tokenizer)

    expected_ids = tokenizer.encode("prompt")
    for candidate in (tokenizer, pickle.loads(pickle.dumps(tokenizer))):
        encoding = encode_with_special_tokens_mask(candidate, "prompt")
        assert encoding["input_ids"] == expected_ids
        assert encoding["special_tokens_mask"] == [1, 0]


@pytest.mark.parametrize(
    ("model_id", "trust_remote_code"),
    [("openai-community/gpt2", False), ("zai-org/chatglm3-6b", True)],
)
def test_cached_tokenizer(model_id: str, trust_remote_code: bool):
    reference_tokenizer = AutoTokenizer.from_pretrained(
        model_id, trust_remote_code=trust_remote_code
    )
    reference_tokenizer.add_special_tokens({"cls_token": "<CLS>"})
    reference_tokenizer.add_special_tokens({"additional_special_tokens": ["<SEP>"]})

    cached_tokenizer = get_cached_tokenizer(deepcopy(reference_tokenizer))
    _check_consistency(cached_tokenizer, reference_tokenizer)

    pickled_tokenizer = pickle.dumps(cached_tokenizer)
    unpickled_tokenizer = pickle.loads(pickled_tokenizer)
    _check_consistency(unpickled_tokenizer, reference_tokenizer)


def test_mask_request_preserves_legacy_proxy_encoding(local_tokenizer_dir):
    class LegacyTokenizer:
        def __init__(self, tokenizer):
            self.tokenizer = tokenizer

        def __getattr__(self, name):
            return getattr(self.tokenizer, name)

        def __call__(self, text):
            return self.tokenizer(text)

    tokenizer = CachedHfTokenizer.from_pretrained(local_tokenizer_dir)
    encoding = encode_with_special_tokens_mask(LegacyTokenizer(tokenizer), "prompt")
    assert encoding == tokenizer("prompt")
    assert "special_tokens_mask" not in encoding


def _check_consistency(target: TokenizerLike, expected: TokenizerLike):
    assert isinstance(target, type(expected))

    # Cached attributes
    assert target.all_special_ids == expected.all_special_ids
    assert target.all_special_tokens == expected.all_special_tokens
    assert target.get_vocab() == expected.get_vocab()
    assert len(target) == len(expected)

    # Other attributes
    assert getattr(target, "padding_side", None) == getattr(
        expected, "padding_side", None
    )

    assert target.encode("prompt") == expected.encode("prompt")


@pytest.mark.parametrize("model_id", ["openai-community/gpt2"])
def test_thread_pool_tokenizer_pickle(model_id: str):
    """Regression test for issue #45433: the thread-pool tokenizer wrapper
    reconstructs through maybe_make_thread_pool on unpickling, which used to
    fall off the end and return None."""
    reference_tokenizer = AutoTokenizer.from_pretrained(model_id)

    pooled_tokenizer = maybe_make_thread_pool(deepcopy(reference_tokenizer))
    assert pooled_tokenizer is not None
    assert isinstance(pooled_tokenizer, ThreadSafeHFTokenizerMixin)

    unpickled_tokenizer = pickle.loads(pickle.dumps(pooled_tokenizer))
    assert unpickled_tokenizer is not None
    assert isinstance(unpickled_tokenizer, ThreadSafeHFTokenizerMixin)
    assert unpickled_tokenizer.encode("prompt") == reference_tokenizer.encode("prompt")  # type: ignore[attr-defined]

    # Idempotence: wrapping an already-pooled tokenizer returns it unchanged.
    assert maybe_make_thread_pool(pooled_tokenizer) is pooled_tokenizer  # type: ignore[type-var]


@pytest.mark.parametrize("model_id", ["openai-community/gpt2"])
def test_cached_tokenizer_max_token_id_is_a_valid_id(model_id: str):
    """max_token_id is the largest valid id, one less than vocab_size."""
    reference_tokenizer = AutoTokenizer.from_pretrained(model_id)
    cached_tokenizer = get_cached_tokenizer(deepcopy(reference_tokenizer))

    expected = max(
        max(reference_tokenizer.get_vocab().values()),
        reference_tokenizer.vocab_size - 1,
    )
    assert cached_tokenizer.max_token_id == expected
    assert cached_tokenizer.max_token_id == max(
        reference_tokenizer.get_vocab().values()
    )
