# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import math

import pytest
import torch
from safetensors.torch import save_file

from vllm.benchmarks.draft_coverage import (
    add_cli_args,
    coverage_report,
    declared_languages,
    draft_target_ids,
    is_char_start,
    is_declared,
    load_draft,
    main,
    oracle_tokens_per_step,
    token_bytes,
    vocab_bytes,
)
from vllm.utils.argparse_utils import FlexibleArgumentParser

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


def test_vocab_bytes_detects_byte_level_vocab():
    # GPT-2 alphabet: 0x20 -> "Ġ", 0xe0 -> "à", 0xae -> "®", 0xa4 -> "¤"
    vocab = {"Ġthe": 0, "à®": 1, "¤": 2, "à®¤": 3, ".": 4}
    raw = vocab_bytes(vocab)
    assert raw[0] == b" the" and raw[3] == TAMIL_TA
    assert {i for i, b in raw.items() if is_char_start(b)} == {1, 3}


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
    r = coverage_report(seqs, draft_ids={1}, starts={2}, single_bytes=set(), k=3)
    assert r["token_coverage"] == 0.5
    assert r["char_start_coverage"] == 0.0
    assert r["ceiling"] == 2.0 and r["full_vocab_ceiling"] == 4.0
    assert r["ceiling_ratio"] == 0.5
    assert math.isnan(
        coverage_report(seqs, {1}, set(), set(), 3)["char_start_coverage"]
    )


def test_coverage_report_token_cost():
    # A ratio of 1 can hide text the target splits into single bytes.
    r = coverage_report([[7, 7, 7, 8], [7, 7]], {7, 8}, set(), single_bytes={7}, k=3)
    assert r["ceiling_ratio"] == 1.0
    assert r["tokens_per_unit"] == 3.0
    assert r["single_byte_share"] == 5 / 6


@pytest.mark.parametrize(
    "config,expected",
    [
        ({"speculators_config": {"languages": ["en", "zh-Hans"]}}, ["en", "zh-Hans"]),
        ({"speculators_config": {}}, None),  # missing: unknown, not English
        ({}, None),
        ({"speculators_config": {"languages": "en"}}, None),  # malformed
        ({"speculators_config": {"languages": ["en", 3]}}, None),
        ({"speculators_config": {"languages": []}}, None),  # empty: unknown
        ({"speculators_config": {"languages": ["en", " "]}}, None),  # blank tag
        ({"speculators_config": {"languages": [" en "]}}, ["en"]),  # stripped
    ],
)
def test_declared_languages(config, expected):
    assert declared_languages(config) == expected


def test_is_declared_ignores_case():
    assert is_declared("zh-hans", ["en", "zh-Hans"])
    assert not is_declared("zh-Hant", ["en", "zh-Hans"])


def test_load_draft_reads_d2t_and_languages(tmp_path):
    save_file({"d2t": torch.tensor([0, 2, 2])}, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(
        json.dumps({"speculators_config": {"languages": ["en"]}})
    )
    draft = load_draft(str(tmp_path))
    assert draft["draft_ids"] == {0, 3, 4}
    assert draft["languages"] == ["en"]


def test_load_draft_reads_d2t_from_pytorch_bin(tmp_path):
    # older EAGLE-3 heads ship pytorch_model.bin instead of safetensors
    torch.save({"d2t": torch.tensor([0, 2, 2])}, tmp_path / "pytorch_model.bin")
    (tmp_path / "config.json").write_text("{}")
    assert load_draft(str(tmp_path))["draft_ids"] == {0, 3, 4}


@pytest.mark.parametrize(
    "d2t,match",
    [
        (torch.tensor([0, 2, 2], dtype=torch.bfloat16), "1-D integer"),  # rounded
        (torch.tensor([[0, 2, 2]]), "1-D integer"),
        (torch.tensor([1, 0, 2]), "same target id"),  # 0 + 1 == 1 + 0
    ],
)
def test_load_draft_rejects_malformed_d2t(tmp_path, d2t, match):
    save_file({"d2t": d2t}, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match=match):
        load_draft(str(tmp_path))


EN = "the cat sat on the mat and the dog sat on the log"
TA = "தமிழ் ஒரு மொழி தமிழ் ஒரு மொழி"


@pytest.fixture
def tiny_target(tmp_path):
    """A byte-level BPE tokenizer trained on one English and one Tamil line."""
    tokenizers = pytest.importorskip("tokenizers")
    from transformers import PreTrainedTokenizerFast

    tok = tokenizers.Tokenizer(tokenizers.models.BPE())
    tok.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = tokenizers.decoders.ByteLevel()
    trainer = tokenizers.trainers.BpeTrainer(
        vocab_size=300,
        initial_alphabet=tokenizers.pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator([EN, TA], trainer)
    target_dir = tmp_path / "target"
    PreTrainedTokenizerFast(tokenizer_object=tok).save_pretrained(target_dir)
    # blank and whitespace-only lines must be skipped
    (tmp_path / "en.txt").write_text(EN + "\n\n   \n", encoding="utf-8")
    (tmp_path / "ta.txt").write_text(TA + "\n", encoding="utf-8")
    return target_dir, tok


def _write_draft(path, tensors, config):
    path.mkdir()
    save_file(tensors, str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps(config))


def _parse(argv):
    parser = FlexibleArgumentParser()
    add_cli_args(parser)
    return parser.parse_args(argv)


def test_cli_args_defaults_and_text_forms():
    base = ["--model", "m", "--draft", "d"]
    args = _parse(base + ["--text", "en=a.txt", "ta=b.txt"])
    assert args.text == ["en=a.txt", "ta=b.txt"]
    repeated = _parse(base + ["--text", "en=a.txt", "--text", "ta=b.txt"])
    assert repeated.text == ["en=a.txt", "ta=b.txt"]
    assert args.num_speculative_tokens == 3
    assert args.warn_ratio == 0.5
    assert args.output_json is None


def test_text_spec_must_be_lang_equals_file(tmp_path):
    with pytest.raises(ValueError, match="LANG=FILE"):
        main(_parse(["--model", "m", "--draft", "d", "--text", "en.txt"]))


@pytest.mark.parametrize(
    "case,match",
    [
        ("pruned config without d2t", "has no d2t"),
        ("d2t beyond the target vocabulary", "outside the target"),
        ("language file without text", "no non-blank lines"),
        ("same language twice", "more than once"),
        ("zero draft tokens", "at least 1"),
    ],
)
def test_main_rejects_inputs_that_would_give_wrong_numbers(
    tmp_path, tiny_target, case, match
):
    target_dir, _ = tiny_target
    tensors, config = {"d2t": torch.tensor([0, 0])}, {}
    texts = [f"en={tmp_path / 'en.txt'}"]
    extra = []
    if case == "pruned config without d2t":
        tensors, config = {"fc.weight": torch.zeros(2, 2)}, {"draft_vocab_size": 2}
    elif case == "d2t beyond the target vocabulary":
        tensors = {"d2t": torch.tensor([0, 100_000])}
    elif case == "language file without text":
        (tmp_path / "blank.txt").write_text("\n  \n", encoding="utf-8")
        texts.append(f"ta={tmp_path / 'blank.txt'}")
    elif case == "same language twice":
        texts.append(f"en={tmp_path / 'ta.txt'}")
    else:
        extra = ["--num-speculative-tokens", "0"]
    _write_draft(tmp_path / "draft", tensors, config)
    argv = ["--model", str(target_dir), "--draft", str(tmp_path / "draft")]
    with pytest.raises(ValueError, match=match):
        main(_parse(argv + extra + ["--text", *texts]))


def test_main_flags_language_the_draft_cannot_draft(tmp_path, capsys, tiny_target):
    target_dir, tok = tiny_target
    # Draft vocabulary: only tokens that occur in the English text.
    english_ids = sorted(set(tok.encode(EN).ids))
    d2t = [tid - i for i, tid in enumerate(english_ids)]
    _write_draft(
        tmp_path / "draft",
        {"d2t": torch.tensor(d2t)},
        {"speculators_config": {"languages": ["EN"]}},  # tags are case-insensitive
    )
    out = tmp_path / "out.json"
    main(
        _parse(
            [
                "--model", str(target_dir),
                "--draft", str(tmp_path / "draft"),
                "--text", f"en={tmp_path / 'en.txt'}", f"ta={tmp_path / 'ta.txt'}",
                "--output-json", str(out),
            ]
        )
    )  # fmt: skip

    # strict JSON: an undefined metric must be null, not the non-standard NaN
    def reject(constant):
        raise ValueError(f"non-standard JSON constant {constant}")

    results = json.loads(out.read_text(), parse_constant=reject)["results"]
    assert results["en"]["char_start_coverage"] is None  # ASCII-only text
    assert results["en"]["token_coverage"] == 1.0
    assert results["en"]["flags"] == []
    assert results["ta"]["ceiling_ratio"] < 0.5
    assert any("cannot draft" in f for f in results["ta"]["flags"])
    assert any("not a declared language" in f for f in results["ta"]["flags"])
    assert "Declared languages: ['EN']" in capsys.readouterr().out


def test_main_full_vocabulary_draft(tmp_path, capsys, tiny_target):
    target_dir, _ = tiny_target
    _write_draft(tmp_path / "draft", {"fc.weight": torch.zeros(2, 2)}, {})
    out = tmp_path / "out.json"
    main(
        _parse(
            [
                "--model", str(target_dir),
                "--draft", str(tmp_path / "draft"),
                "--text", f"ta={tmp_path / 'ta.txt'}",
                "--output-json", str(out),
            ]
        )
    )  # fmt: skip

    printed = capsys.readouterr().out
    assert "full target vocabulary" in printed
    assert "not declared (unknown)" in printed
    ta = json.loads(out.read_text())["results"]["ta"]
    assert ta["token_coverage"] == 1.0 and ta["ceiling_ratio"] == 1.0
    assert ta["flags"] == []
