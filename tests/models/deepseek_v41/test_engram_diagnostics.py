# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the Engram compressed-vocab mismatch diagnostics.

The scenario mirrors the on-site failure that motivated the diagnostic:
a tokenizer backend whose size over-reports the reachable ids (a shim's
capacity-style count), so the built compressed map carries one extra key
from unreachable trailing ids.
"""

from types import SimpleNamespace

from vllm.models.deepseek_v41.common.engram import (
    _compressed_vocab_mismatch_message,
)


class _FakeBackend:
    """Stands in for a tokenizers backend: ids absent from `vocab` decode
    to empty strings and resolve to None, like the shim's unreachable
    trailing ids."""

    def __init__(self, vocab: dict[int, str | None]):
        self._vocab = vocab

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self._vocab.get(i) or "" for i in ids)

    def id_to_token(self, token_id):
        return self._vocab.get(token_id)


class _FakeTokenizer:
    def __init__(self, backend, added_vocab: dict, length: int):
        self.backend_tokenizer = backend
        self.get_added_vocab = lambda: added_vocab
        self.name_or_path = "<model_dir>/tokenizer"
        self._length = length

    def __len__(self):
        return self._length


def _build_mismatch_scenario():
    """len(tokenizer)=103 while only ids 0..99 are reachable: raw ids
    100/101/102 are unreachable and decode to the same empty string, so
    they share compressed id 100 -- built=101 vs expected=100."""
    vocab = {i: f"tok{i}" for i in range(100)}
    vocab[100] = vocab[101] = vocab[102] = None
    backend = _FakeBackend(vocab)
    tokenizer = _FakeTokenizer(
        backend,
        added_vocab={"<|special_a|>": 100, "<|special_b|>": 101, "<|special_c|>": 102},
        length=103,
    )
    token_map = list(range(100)) + [100, 100, 100]
    model_config = SimpleNamespace(
        tokenizer="<model_dir>/tokenizer",
        revision=None,
        tokenizer_revision=None,
        trust_remote_code=True,
        hf_config_path=None,
        model="deepseek_v41",
    )
    return tokenizer, token_map, 101, 100, model_config


def test_message_reports_versions_sizes_and_config():
    tokenizer, token_map, built, expected, model_config = _build_mismatch_scenario()
    msg = _compressed_vocab_mismatch_message(
        tokenizer, token_map, built, expected, model_config
    )
    assert f"built {built} from the tokenizer, config expects {expected}" in msg
    assert "[engram-diag] tokenizers=" in msg
    assert "transformers=" in msg
    assert "len(tokenizer)=103" in msg
    assert "len(added_vocab)=3" in msg
    assert "trust_remote_code=True" in msg
    assert "model_config.tokenizer='<model_dir>/tokenizer'" in msg


def test_message_samples_highest_compressed_ids():
    tokenizer, token_map, built, expected, model_config = _build_mismatch_scenario()
    msg = _compressed_vocab_mismatch_message(
        tokenizer, token_map, built, expected, model_config
    )
    # The unreachable trailing ids are the extra key: sampled under the
    # highest compressed id with id_to_token=None and an empty decode.
    assert "compressed=100 raw_id=100 id_to_token=None decoded=''" in msg
    assert "compressed=100 raw_id=101 id_to_token=None decoded=''" in msg
    # At most 2 raw ids are sampled per compressed id.
    assert "raw_id=102" not in msg
    # The highest reachable token stays visible for P-vs-D comparison.
    assert "id_to_token='tok99'" in msg
