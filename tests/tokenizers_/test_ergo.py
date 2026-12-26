# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo SentencePiece tokenizer on a tiny model trained like the released one
(CONTROL framing pieces, byte fallback)."""

import io
from pathlib import Path

import pytest
import sentencepiece as spm

from vllm.tokenizers.ergo import CONTROL_PIECES, ErgoTokenizer

pytestmark = pytest.mark.skip_global_cleanup

_CORPUS = [
    "the quick fox jumps over the lazy dog",
    "System User Assistant CodeExecutor",
    "brown now sunny 21C",
    '{"name":"f","arguments":{"x":1}}',
    "The tool definition is:",
    "你好 世界",
]


def make_ergo_tokenizer(
    directory: Path, control_symbols: tuple[str, ...] = CONTROL_PIECES
) -> ErgoTokenizer:
    model = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(_CORPUS * 50),
        model_writer=model,
        vocab_size=400,
        model_type="bpe",
        add_dummy_prefix=False,
        normalization_rule_name="identity",
        remove_extra_whitespaces=False,
        byte_fallback=True,
        control_symbols=list(control_symbols),
        pad_id=0,
        eos_id=1,
        bos_id=2,
        unk_id=3,
        hard_vocab_limit=False,
        character_coverage=1.0,
        minloglevel=2,
    )
    (directory / "tokenizer.model").write_bytes(model.getvalue())
    return ErgoTokenizer.from_pretrained(directory)


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory) -> ErgoTokenizer:
    return make_ergo_tokenizer(tmp_path_factory.mktemp("ergo"))


def ctrl(tokenizer: ErgoTokenizer, n: int) -> int:
    return tokenizer.control_ids[f"<ctrl{n}>"]


def test_text_never_encodes_to_control_ids(tokenizer):
    ids = tokenizer.encode("<ctrl0>hello<ctrl100>")
    assert not set(ids) & set(tokenizer.control_ids.values())
    assert tokenizer.decode(ids) == "<ctrl0>hello<ctrl100>"


def test_decode_keeps_control_pieces_unless_skipped(tokenizer):
    ids = [ctrl(tokenizer, 1), *tokenizer.encode("brown"), ctrl(tokenizer, 2)]
    assert tokenizer.decode(ids) == "<ctrl1>brown<ctrl2>"
    assert tokenizer.decode(ids, skip_special_tokens=True) == "brown"


def test_missing_control_pieces_fail_at_load(tmp_path):
    with pytest.raises(ValueError, match=r"missing CONTROL pieces: \['<ctrl100>'\]"):
        make_ergo_tokenizer(tmp_path, CONTROL_PIECES[:-1])


def test_xgrammar_vocabulary_stops_on_turn_end(tokenizer):
    """Grammars stop on EOS or `<ctrl100>`; text never matches a special id."""
    import xgrammar as xgr

    info = tokenizer.xgrammar_tokenizer_info(vocab_size=512)
    assert info.vocab_size == 512
    assert set(info.stop_token_ids) == {tokenizer.eos_token_id, ctrl(tokenizer, 100)}
    matcher = xgr.GrammarMatcher(
        xgr.GrammarCompiler(info).compile_builtin_json_grammar()
    )
    assert not matcher.accept_token(ctrl(tokenizer, 3))
    assert matcher.accept_token(tokenizer.encode("{")[0])


def test_get_vocab_is_not_copied_per_call(tokenizer):
    """Parsers call `get_vocab()` on every request."""
    vocab = tokenizer.get_vocab()
    assert tokenizer.get_vocab() is vocab
    assert tokenizer.max_chars_per_token == max(len(piece) for piece in vocab)
