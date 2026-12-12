# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check whether an EAGLE-3 draft vocabulary can draft the languages you serve.

EAGLE-3 heads usually draft over a pruned vocabulary (`d2t`, e.g. 32k of a 152k
target vocabulary). A drafter can only propose tokens in it, so if a language's
text needs tokens outside it, every accepted run ends at the first such token,
whatever the draft length. For many non-Latin scripts the missing tokens are
the ones that start a character, which can cap acceptance below two tokens per
step.

For each language this reports, on text you provide:

- token coverage: share of the text's target tokens in the draft vocabulary;
- character-start coverage: share of the tokens that start a non-ASCII
  character (whole characters, or byte fragments that open one) that are in it;
- the oracle ceiling ratio: tokens per verification step of a perfect drafter
  restricted to the draft vocabulary, divided by the same with the full
  vocabulary. The ratio does not depend on the length of the text units;
- token cost: mean tokens per text unit and the share of single-byte tokens.
  The ratio compares against the same tokenizer, so text split into single
  bytes can reach a ratio of 1 while costing many tokens.

A low ratio proves the head cannot draft the language. A high ratio does not
prove that it will: acceptance also depends on what the head was trained on.
If the draft declares its languages (`speculators_config.languages`, BCP 47
tags), languages not in that list are flagged; a draft without the field has
unknown languages, not English.
"""

import argparse
import json
import math
import unicodedata
from collections.abc import Iterable, Sequence
from functools import cache
from pathlib import Path
from typing import Any

from vllm.utils.argparse_utils import FlexibleArgumentParser


@cache
def _byte_level_decoder() -> dict[str, int]:
    """Inverse of the GPT-2 byte-to-unicode table used by byte-level BPE."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def token_bytes(token: str, byte_level: bool) -> bytes:
    """Raw bytes of a vocabulary entry.

    Handles byte-level BPE tokens (GPT-2 style alphabet) and SentencePiece
    tokens, including byte-fallback tokens such as `<0xE0>`.
    """
    if len(token) == 6 and token.startswith("<0x") and token.endswith(">"):
        try:
            return bytes([int(token[3:5], 16)])
        except ValueError:
            pass
    if byte_level:
        decoder = _byte_level_decoder()
        if all(c in decoder for c in token):
            return bytes(decoder[c] for c in token)
    return token.replace("▁", " ").encode("utf-8")


def _is_ascii_or_punct(c: str) -> bool:
    return ord(c) < 128 or unicodedata.category(c)[0] in "PS"


def is_char_start(b: bytes) -> bool:
    """Whether a token starts a non-ASCII character.

    True for valid UTF-8 containing a non-ASCII character that is not
    punctuation or a symbol (whole characters), and for invalid UTF-8 that
    starts on a character boundary and ends with an incomplete multi-byte
    sequence (a fragment that opens a character a later token completes).
    ASCII words and punctuation are not character starts.
    """
    if not b or 0x80 <= b[0] <= 0xBF:
        return False  # empty, or starts with a continuation byte
    try:
        text = b.decode("utf-8")
    except UnicodeDecodeError:
        # The token ends inside a character: find where that character starts.
        for cut in range(1, min(3, len(b)) + 1):
            try:
                b[:-cut].decode("utf-8")
            except UnicodeDecodeError:
                continue
            # an opening lead byte (0xC2-0xF4), completed by a later token
            return 0xC2 <= b[-cut] <= 0xF4
        return False
    return any(not c.isspace() and not _is_ascii_or_punct(c) for c in text)


def vocab_bytes(vocab: dict[str, int]) -> dict[int, bytes]:
    """Raw bytes of every vocabulary entry, keyed by token id."""
    decoder = _byte_level_decoder()
    byte_level = "Ġ" in "".join(vocab) and (
        sum(all(c in decoder for c in t) for t in vocab) > 0.9 * len(vocab)
    )
    return {i: token_bytes(t, byte_level) for t, i in vocab.items()}


def declared_languages(config: dict[str, Any]) -> list[str] | None:
    """The draft's declared training languages, or None if unknown.

    Reads `speculators_config.languages`; a missing or malformed field (not a
    non-empty list of non-blank strings) means the languages are unknown.
    Surrounding whitespace is stripped.
    """
    languages = (config.get("speculators_config") or {}).get("languages")
    if (
        isinstance(languages, list)
        and languages
        and all(isinstance(x, str) and x.strip() for x in languages)
    ):
        return [x.strip() for x in languages]
    return None


def is_declared(lang: str, declared: Sequence[str]) -> bool:
    """Whether `lang` is a declared language; BCP 47 tags are case-insensitive."""
    return lang.casefold() in {d.casefold() for d in declared}


def draft_target_ids(d2t: Sequence[int]) -> set[int]:
    """Target ids of the draft vocabulary; `d2t` stores offsets (target - draft)."""
    return {i + int(off) for i, off in enumerate(d2t)}


def oracle_tokens_per_step(in_draft: Sequence[bool], k: int) -> float:
    """Mean tokens per verification step of a perfect chain drafter.

    Each step accepts the run of up to `k` next tokens that are in the draft
    vocabulary, plus the target's own token. The last step of a sequence can be
    shorter, which is why the absolute value depends on the text length.
    """
    steps = []
    i, n = 0, len(in_draft)
    while i < n:
        run = 0
        while run < k and i + run < n and in_draft[i + run]:
            run += 1
        emitted = min(run + 1, n - i)
        steps.append(emitted)
        i += emitted
    return sum(steps) / len(steps) if steps else float("nan")


def coverage_report(
    sequences: Iterable[Sequence[int]],
    draft_ids: set[int],
    starts: set[int],
    single_bytes: set[int],
    k: int,
) -> dict[str, float]:
    """Coverage, oracle-ceiling ratio and token cost of one language's sequences.

    The ratio does not see token cost: text that the target splits into single
    bytes can reach a ratio of 1 while costing many tokens per text unit.
    """
    seqs = [s for s in sequences if s]
    tokens = [t for s in seqs for t in s]
    start_tokens = [t for t in tokens if t in starts]
    ceil = [oracle_tokens_per_step([t in draft_ids for t in s], k) for s in seqs]
    full = [oracle_tokens_per_step([True] * len(s), k) for s in seqs]
    mean_ceil = sum(ceil) / len(ceil) if ceil else float("nan")
    mean_full = sum(full) / len(full) if full else float("nan")
    return {
        "token_coverage": sum(t in draft_ids for t in tokens) / max(1, len(tokens)),
        "char_start_coverage": (
            sum(t in draft_ids for t in start_tokens) / len(start_tokens)
            if start_tokens
            else float("nan")
        ),
        "ceiling": mean_ceil,
        "full_vocab_ceiling": mean_full,
        "ceiling_ratio": mean_ceil / mean_full,
        "tokens_per_unit": len(tokens) / max(1, len(seqs)),
        "single_byte_share": sum(t in single_bytes for t in tokens)
        / max(1, len(tokens)),
    }


def _resolve_dir(name_or_path: str, revision: str | None, patterns: list[str]) -> Path:
    path = Path(name_or_path).expanduser()
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(name_or_path, revision=revision, allow_patterns=patterns)
    )


def _find_d2t(path: Path) -> Any:
    """The `d2t` tensor of a draft checkpoint (safetensors or pytorch_model.bin)."""
    import torch
    from safetensors import safe_open

    for file in sorted(path.glob("*.safetensors")):
        with safe_open(file, framework="pt") as f:
            names = list(f.keys())
            key = next((n for n in names if n.split(".")[-1] == "d2t"), None)
            if key is not None:
                return f.get_tensor(key)
    for file in sorted(path.glob("pytorch_model*.bin")):
        state = torch.load(file, map_location="cpu", weights_only=True)
        key = next((n for n in state if n.split(".")[-1] == "d2t"), None)
        if key is not None:
            return state[key]
    return None


def load_draft(name_or_path: str, revision: str | None = None) -> dict[str, Any]:
    """Draft vocabulary (target ids) and declared languages of a draft head.

    Returns `draft_ids=None` when the head has no `d2t`, i.e. drafts over the
    full target vocabulary. Raises ValueError for a malformed `d2t`.
    """
    path = _resolve_dir(name_or_path, revision, ["*.json", "*.safetensors"])
    d2t = _find_d2t(path)
    if d2t is None and not Path(name_or_path).expanduser().is_dir():
        # older EAGLE-3 heads ship pytorch_model.bin instead of safetensors
        d2t = _find_d2t(_resolve_dir(name_or_path, revision, ["pytorch_model*.bin"]))
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    draft_ids = None
    if d2t is not None:
        if d2t.dim() != 1 or d2t.is_floating_point():
            raise ValueError(
                f"d2t must be a 1-D integer tensor, got {d2t.dtype} with shape "
                f"{tuple(d2t.shape)}"
            )
        offsets = d2t.tolist()
        draft_ids = draft_target_ids(offsets)
        if len(draft_ids) != len(offsets):
            raise ValueError("d2t maps several draft ids to the same target id")
    return {
        "draft_ids": draft_ids,
        "draft_vocab_size": config.get("draft_vocab_size"),
        "languages": declared_languages(config),
    }


def _read_texts(specs: Sequence[str]) -> dict[str, list[str]]:
    texts: dict[str, list[str]] = {}
    for spec in specs:
        lang, sep, file = spec.partition("=")
        if not sep or not lang or not file:
            raise ValueError(f"--text expects LANG=FILE, got {spec!r}")
        if lang in texts:
            raise ValueError(f"--text gives language {lang!r} more than once")
        lines = Path(file).expanduser().read_text(encoding="utf-8").splitlines()
        texts[lang] = [line for line in lines if line.strip()]
        if not texts[lang]:
            raise ValueError(f"--text {spec!r}: the file has no non-blank lines")
    return texts


def add_cli_args(parser: FlexibleArgumentParser) -> None:
    parser.add_argument(
        "--model", required=True, help="Target model (name or path) for its tokenizer."
    )
    parser.add_argument(
        "--draft", required=True, help="EAGLE-3 draft head (name or path)."
    )
    parser.add_argument("--draft-revision", default=None)
    parser.add_argument("--revision", default=None, help="Target model revision.")
    parser.add_argument(
        "--text",
        action="extend",
        nargs="+",
        required=True,
        metavar="LANG=FILE",
        help="UTF-8 text per language, one text unit per line, e.g. "
        "--text en=en.txt ta=ta.txt.",
    )
    parser.add_argument(
        "--num-speculative-tokens",
        type=int,
        default=3,
        help="Draft length k used for the oracle ceiling.",
    )
    parser.add_argument(
        "--warn-ratio",
        type=float,
        default=0.5,
        help="Warn when ceiling / full-vocabulary ceiling is below this.",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Also write the results to this file as strict JSON; undefined "
        "metrics, such as character-start coverage of ASCII-only text, are null.",
    )


def main(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    if args.num_speculative_tokens < 1:
        raise ValueError("--num-speculative-tokens must be at least 1")
    texts = _read_texts(args.text)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    draft = load_draft(args.draft, args.draft_revision)
    draft_ids = draft["draft_ids"]
    declared = draft["languages"]
    vocab = tokenizer.get_vocab()
    if draft_ids is None:
        size = draft["draft_vocab_size"]
        if size is not None and size < len(vocab):
            raise ValueError(
                f"config.json gives draft_vocab_size {size}, smaller than the "
                f"target's {len(vocab)} tokens, but the draft has no d2t"
            )
        print("The draft has no d2t: it drafts over the full target vocabulary.")
        draft_ids = set(vocab.values())
    else:
        if min(draft_ids) < 0 or max(draft_ids) >= len(vocab):
            raise ValueError(
                f"d2t maps to ids outside the target's {len(vocab)} tokens; "
                "is --model the draft's target model?"
            )
        print(f"Draft vocabulary: {len(draft_ids)} of {len(vocab)} target tokens.")
    print(f"Declared languages: {declared if declared else 'not declared (unknown)'}")
    raw = vocab_bytes(vocab)
    starts = {i for i, b in raw.items() if is_char_start(b)}
    single_bytes = {i for i, b in raw.items() if len(b) == 1}
    k = args.num_speculative_tokens

    results: dict[str, dict[str, Any]] = {}
    print("lang  tokens  char-starts  ceiling (full)  ratio  tokens/unit  bytes")
    for lang, lines in texts.items():
        seqs = [tokenizer.encode(line, add_special_tokens=False) for line in lines]
        r = coverage_report(seqs, draft_ids, starts, single_bytes, k)
        flags: list[str] = []
        if r["ceiling_ratio"] < args.warn_ratio:
            flags.append("WARN: the draft vocabulary cannot draft this language")
        if declared and not is_declared(lang, declared):
            flags.append("not a declared language of the draft")
        results[lang] = {**r, "flags": flags}
        print(
            f"{lang:5} {r['token_coverage']:6.1%}  {r['char_start_coverage']:11.1%}"
            f"  {r['ceiling']:4.2f} ({r['full_vocab_ceiling']:4.2f})"
            f"  {r['ceiling_ratio']:5.2f}  {r['tokens_per_unit']:11.1f}"
            f"  {r['single_byte_share']:5.1%}  {'; '.join(flags)}"
        )
    if args.output_json:
        report = {"k": k, "declared_languages": declared, "results": results}
        Path(args.output_json).write_text(
            json.dumps(_json_safe(report), indent=2, allow_nan=False),
            encoding="utf-8",
        )


def _json_safe(value: Any) -> Any:
    """Copy of `value` with undefined metrics (NaN) as None, for strict JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value
