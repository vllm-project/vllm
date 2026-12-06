# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import argparse
import json
import math

import pytest
import torch
from safetensors.torch import save_file

from vllm.benchmarks.draft_coverage import (
    char_start_ids,
    coverage_report,
    draft_target_ids,
    is_char_start,
    load_draft,
    main,
    oracle_tokens_per_step,
    token_bytes,
)

TAMIL_TA = "த".encode()  # one Tamil letter, 3 bytes: e0 ae a4


def test_token_bytes_byte_level_and_sentencepiece():
    assert token_bytes("Ġthe", byte_level=True) == b" the"
    assert token_bytes("▁the", byte_level=False) == b" the"
    assert token_bytes("<0xE0>", byte_level=False) == b"\xe0"


@pytest.mark.parametrize(
    "token,expected",
    [
        (b" the", False),  # ASCII word
        (b".", False),  # punctuation
        (TAMIL_TA, True),  # whole character
        (b" " + TAMIL_TA[:2], True),  # fragment that opens a character
        (TAMIL_TA[1:], False),  # fragment that completes a character
        (b"\xc0", False),  # never valid in UTF-8
        (b"", False),
    ],
)
def test_is_char_start(token, expected):
    assert is_char_start(token) is expected


def test_char_start_ids_byte_level_vocab():
    # GPT-2 alphabet: 0x20 -> "Ġ", 0xe0 -> "à", 0xae -> "®", 0xa4 -> "¤"
    vocab = {"Ġthe": 0, "à®": 1, "¤": 2, "à®¤": 3, ".": 4}
    assert char_start_ids(vocab) == {1, 3}


def test_draft_target_ids_from_offsets():
    assert draft_target_ids([0, 5, 5]) == {0, 6, 7}


def test_oracle_tokens_per_step():
    assert oracle_tokens_per_step([True] * 8, k=3) == 4.0
    # run of 1 then a miss (2 tokens), then a run of 3 plus the bonus token (4)
    assert oracle_tokens_per_step([True, False, True, True, True, True], k=3) == 3.0
    assert oracle_tokens_per_step([True, True], k=3) == 2.0  # last step cut short
    assert oracle_tokens_per_step([False] * 4, k=3) == 1.0


def test_coverage_report_ratio():
    seqs = [[1, 2, 1, 2, 1, 2, 1, 2]]
    r = coverage_report(seqs, draft_ids={1}, starts={2}, k=3)
    assert r["token_coverage"] == 0.5
    assert r["char_start_coverage"] == 0.0
    assert r["ceiling"] == 2.0 and r["full_vocab_ceiling"] == 4.0
    assert r["ceiling_ratio"] == 0.5
    assert math.isnan(coverage_report(seqs, {1}, set(), 3)["char_start_coverage"])


def test_load_draft_reads_d2t_and_languages(tmp_path):
    save_file({"d2t": torch.tensor([0, 2, 2])}, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(
        json.dumps({"speculators_config": {"languages": ["en"]}})
    )
    draft = load_draft(str(tmp_path))
    assert draft["draft_ids"] == {0, 3, 4}
    assert draft["languages"] == ["en"]


def test_main_flags_language_the_draft_cannot_draft(tmp_path, capsys):
    tokenizers = pytest.importorskip("tokenizers")
    from transformers import PreTrainedTokenizerFast

    en = "the cat sat on the mat and the dog sat on the log"
    ta = "தமிழ் ஒரு மொழி தமிழ் ஒரு மொழி"
    tok = tokenizers.Tokenizer(tokenizers.models.BPE())
    tok.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = tokenizers.decoders.ByteLevel()
    trainer = tokenizers.trainers.BpeTrainer(
        vocab_size=300,
        initial_alphabet=tokenizers.pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator([en, ta], trainer)
    target_dir = tmp_path / "target"
    PreTrainedTokenizerFast(tokenizer_object=tok).save_pretrained(target_dir)

    # Draft vocabulary: only tokens that occur in the English text.
    english_ids = sorted(set(tok.encode(en).ids))
    d2t = [tid - i for i, tid in enumerate(english_ids)]
    draft_dir = tmp_path / "draft"
    draft_dir.mkdir()
    save_file({"d2t": torch.tensor(d2t)}, str(draft_dir / "model.safetensors"))
    (draft_dir / "config.json").write_text(
        json.dumps({"speculators_config": {"languages": ["en"]}})
    )
    (tmp_path / "en.txt").write_text(en + "\n", encoding="utf-8")
    (tmp_path / "ta.txt").write_text(ta + "\n", encoding="utf-8")
    out = tmp_path / "out.json"

    args = argparse.Namespace(
        model=str(target_dir),
        revision=None,
        draft=str(draft_dir),
        draft_revision=None,
        text=[f"en={tmp_path / 'en.txt'}", f"ta={tmp_path / 'ta.txt'}"],
        num_speculative_tokens=3,
        warn_ratio=0.5,
        output_json=str(out),
    )
    main(args)

    results = json.loads(out.read_text())["results"]
    assert results["en"]["token_coverage"] == 1.0
    assert results["en"]["flags"] == []
    assert results["ta"]["ceiling_ratio"] < 0.5
    assert any("cannot draft" in f for f in results["ta"]["flags"])
    assert any("not a declared language" in f for f in results["ta"]["flags"])
    assert "Declared languages: ['en']" in capsys.readouterr().out
