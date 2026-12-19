# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for skipping unreachable token ids in build_compressed_token_map.

The scenario mirrors the field failure that motivated the skip: a tokenizer
backend swap (e.g. the fastokens shim) whose size over-reports the reachable
ids -- trailing ids decode to the empty string with id_to_token() == None,
and keying them adds a phantom compressed id.
"""

from vllm.models.deepseek_v41.common.engram import build_compressed_token_map


class _FakeBackend:
    """Stands in for a tokenizers backend: ids absent from `vocab` decode
    to the empty string and resolve to None, matching the shim's trailing
    ids. Ids whose token is a partial UTF-8 byte sequence decode with the
    U+FFFD replacement char and are keyed by their raw form."""

    def __init__(self, vocab: dict[int, str | None]):
        self._vocab = vocab

    def decode(self, ids, skip_special_tokens=False):
        parts = []
        for i in ids:
            if self._vocab.get(i) is None:
                parts.append("")
            elif i in self._partial_byte_ids:
                parts.append("\ufffd")
            else:
                parts.append(self._vocab[i])
        return "".join(parts)

    def id_to_token(self, token_id):
        if token_id in self._partial_byte_ids:
            return self._vocab[token_id]
        return self._vocab.get(token_id)

    _partial_byte_ids: set[int] = set()


class _FakeTokenizer:
    def __init__(self, backend, length: int):
        self.backend_tokenizer = backend
        self._length = length

    def __len__(self):
        return self._length


def test_skips_unreachable_trailing_ids():
    """len(tokenizer)=103 while only ids 0..99 are reachable: the 3 trailing
    ids are skipped instead of keyed, so the built size stays at 100 and the
    startup check against engram_compressed_vocab_size passes."""
    vocab = {i: f"tok{i}" for i in range(100)}
    vocab[100] = vocab[101] = vocab[102] = None
    tokenizer = _FakeTokenizer(_FakeBackend(vocab), length=103)

    lookup, built = build_compressed_token_map(tokenizer)

    assert built == 100
    assert lookup[:100] == list(range(100))
    # Skipped ids keep the initializer value; they never appear in input_ids.
    assert lookup[100:] == [0, 0, 0]


def test_native_backend_without_unreachable_ids_is_unchanged():
    """A backend whose full reported range is reachable produces a
    one-to-one map, same as before the skip existed."""
    vocab = {i: f"tok{i}" for i in range(100)}
    tokenizer = _FakeTokenizer(_FakeBackend(vocab), length=100)

    lookup, built = build_compressed_token_map(tokenizer)

    assert built == 100
    assert lookup == list(range(100))


def test_partial_byte_tokens_are_still_keyed_by_raw_form():
    """Ids that decode with the U+FFFD replacement char (partial UTF-8 byte
    tokens) are keyed by id_to_token's raw form, and the skip must not
    swallow them."""
    vocab = {i: f"tok{i}" for i in range(100)}
    vocab[50] = "tok50-bytes"  # decodes with U+FFFD, keyed by raw form
    backend = _FakeBackend(vocab)
    backend._partial_byte_ids = {50}
    tokenizer = _FakeTokenizer(backend, length=100)

    lookup, built = build_compressed_token_map(tokenizer)

    assert built == 100
    assert lookup[50] == 50  # keyed by its raw form "tok50-bytes"
    assert lookup[1] == 1
    assert len(set(lookup)) == 100  # every id keeps its own key
