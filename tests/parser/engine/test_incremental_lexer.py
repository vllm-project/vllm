# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit and differential equivalence tests for `IncrementalLexer`."""

from __future__ import annotations

import random

import pytest

from vllm.parser.engine.incremental_lexer import (
    CONTENT_TERMINAL,
    IncrementalLexer,
    LexerShape,
    LexToken,
    TerminalDef,
)


class _ReferenceLexer:
    """Minimal reference specification of `IncrementalLexer` for differential
    verification against the optimized implementation."""

    def __init__(self, terminals: list[TerminalDef]) -> None:
        self.literals = [(t.literal, t.name) for t in terminals]
        self.max_len = max((len(lit) for lit, _ in self.literals), default=0)
        self.first_chars = frozenset(lit[0] for lit, _ in self.literals if lit)
        self.prefix_set = frozenset(
            lit[:i] for lit, _ in self.literals for i in range(1, len(lit))
        )
        self.buffer = ""
        self.counts: list[int] = []

    def feed(
        self,
        text: str,
        token_texts: tuple[str, ...] = (),
        token_count: int = 0,
    ) -> list[LexToken]:
        c = IncrementalLexer._char_token_counts(text, token_texts, token_count)
        if (
            not self.buffer
            and self.first_chars
            and all(ch not in self.first_chars for ch in text)
        ):
            return [LexToken(CONTENT_TERMINAL, text, sum(c))]
        self.buffer += text
        self.counts.extend(c)
        return self._drain(final=False)

    def flush(self) -> list[LexToken]:
        out: list[LexToken] = []
        if self.buffer:
            out.extend(self._drain(final=True))
        if self.buffer:
            out.append(LexToken(CONTENT_TERMINAL, self.buffer, sum(self.counts)))
            self.buffer = ""
            self.counts.clear()
        return out

    def _drain(self, *, final: bool) -> list[LexToken]:
        out: list[LexToken] = []
        buf, counts, n, pos = self.buffer, self.counts, len(self.buffer), 0
        while pos < n:
            if self.first_chars and all(
                buf[i] not in self.first_chars for i in range(pos, n)
            ):
                out.append(LexToken(CONTENT_TERMINAL, buf[pos:n], sum(counts[pos:n])))
                pos = n
                break
            best: tuple[str, str, int] | None = None
            for lit, name in self.literals:
                if (
                    lit
                    and buf.startswith(lit, pos)
                    and (best is None or len(lit) > best[2])
                ):
                    best = (name, lit, len(lit))
            if not final and n - pos < self.max_len and buf[pos:] in self.prefix_set:
                break
            if best is not None:
                end = pos + best[2]
                out.append(LexToken(best[0], best[1], sum(counts[pos:end])))
                pos = end
            else:
                end = n
                for i in range(pos + 1, n):
                    if buf[i] not in self.first_chars:
                        continue
                    rem = n - i
                    if any(
                        buf[i : i + min(rem, len(lit))] == lit[: min(rem, len(lit))]
                        for lit, _ in self.literals
                    ):
                        end = i
                        break
                out.append(
                    LexToken(CONTENT_TERMINAL, buf[pos:end], sum(counts[pos:end]))
                )
                pos = end
        self.buffer = buf[pos:]
        del counts[:pos]
        return out


def _assert_matches_reference(
    terminals: list[TerminalDef],
    feeds: list[tuple[str, tuple[str, ...], int]],
) -> None:
    opt = IncrementalLexer(terminals)
    ref = _ReferenceLexer(terminals)
    for text, token_texts, token_count in feeds:
        got = opt.feed(text, token_texts=token_texts, token_count=token_count)
        exp = ref.feed(text, token_texts=token_texts, token_count=token_count)
        assert got == exp, f"Mismatch on feed({text!r}): {got!r} != {exp!r}"
        assert opt.buffer == ref.buffer
    assert opt.flush() == ref.flush()
    assert opt.buffer == ""


def test_independent_golden_semantics():
    """Independent expected-output assertions for subtle lexer contracts."""
    # 1. Duplicate literals: first declaration wins & literals_by_first preserves
    # original declaration order (including shorter literal before longer one).
    dup_shape = LexerShape(
        [
            TerminalDef("SHORT", "<a"),
            TerminalDef("FIRST", "<dup>"),
            TerminalDef("SECOND", "<dup>"),
        ]
    )
    assert dup_shape.literals_by_first["<"] == [
        ("<a", "SHORT"),
        ("<dup>", "FIRST"),
        ("<dup>", "SECOND"),
    ]
    assert IncrementalLexer(dup_shape).feed("<dup>") == [LexToken("FIRST", "<dup>", 0)]

    # 2. Single-char literal overlapping longer prefix: buffers until flush.
    lx = IncrementalLexer([TerminalDef("LT", "<"), TerminalDef("ABC", "<abc>")])
    assert lx.feed("<") == []
    assert lx.buffer == "<"
    assert lx.flush() == [LexToken("LT", "<", 0)]

    # 3. Degenerate empty literal splits content at trigger-char boundaries.
    lx_empty = IncrementalLexer([TerminalDef("EMPTY", ""), TerminalDef("T", "<tag>")])
    assert lx_empty.feed("abc<bad>") == [
        LexToken(CONTENT_TERMINAL, "abc", 0),
        LexToken(CONTENT_TERMINAL, "<bad>", 0),
    ]

    # 4. Fast-path token_texts counting when token_count < len(token_texts).
    lx_cnt = IncrementalLexer([TerminalDef("T", "<tag>")])
    assert lx_cnt.feed("ab", token_texts=("a", "b"), token_count=0) == [
        LexToken(CONTENT_TERMINAL, "ab", 2)
    ]
    assert lx_cnt.feed("ab", token_texts=("missing", ""), token_count=0) == [
        LexToken(CONTENT_TERMINAL, "ab", 0)
    ]

    # 5. Counted prefix followed by zero-count suffix keeps count on terminal.
    lx_split = IncrementalLexer([TerminalDef("TC", "<tool_call>")])
    assert lx_split.feed("<tool_", token_count=2) == []
    assert lx_split.feed("call>", token_count=0) == [LexToken("TC", "<tool_call>", 2)]

    # 6. Reset followed by an actual terminal has no stale count state.
    assert lx_split.feed("<tool_", token_count=5) == []
    lx_split.reset()
    assert lx_split.buffer == ""
    assert lx_split.feed("<tool_call>", token_count=0) == [
        LexToken("TC", "<tool_call>", 0)
    ]


def test_single_and_multi_first_char_boundaries_and_metachars():
    terms = [
        TerminalDef("BRACK", "[TOOL_CALLS]"),
        TerminalDef("RBRACK", "]END"),
        TerminalDef("CARET", "^START"),
        TerminalDef("DASH", "-OPT-"),
        TerminalDef("BSLASH", "\\cmd"),
        TerminalDef("SINGLE_NL", "\n"),
        TerminalDef("THINK", "<think>"),
        TerminalDef("THINK_END", "</think>"),
    ]
    text = (
        "plain [not] ]no ^no -no \\no <div class='a'>\n"
        '[TOOL_CALLS]{"a": 1}]END ^START -OPT- \\cmd <think>hi</think>'
    )
    for chunk_size in (1, 2, 3, 5, 11, len(text)):
        chunks = [
            (text[i : i + chunk_size], (), 1) for i in range(0, len(text), chunk_size)
        ]
        _assert_matches_reference(terms, chunks)


def test_overlapping_prefixes_and_empty_configs():
    terms = [
        TerminalDef("LT", "<"),
        TerminalDef("INVOKE_SHORT", "<invoke name="),
        TerminalDef("INVOKE_QUOTED", '<invoke name="'),
        TerminalDef("AB", "<ab"),
        TerminalDef("ABC", "<abc>"),
    ]
    for sample in (
        "<",
        "<a",
        "<ab",
        "<abc>",
        "<abx",
        '<invoke name="foo">',
        "<invoke name=bar>",
    ):
        for step in (1, 2, 4, len(sample)):
            feeds = [
                (sample[i : i + step], (), i % 2) for i in range(0, len(sample), step)
            ]
            _assert_matches_reference(terms, feeds)

    _assert_matches_reference([], [("hello <world>", (), 3), ("", (), 0)])
    _assert_matches_reference(
        [TerminalDef("TC", "<tool_call>"), TerminalDef("TE", "</tool_call>")],
        [
            ("hello ", (), 0),
            ("<tool_", (), 0),
            ("call>", ("call>",), 1),
            ("body", ("bo", "dy"), 0),
            (" plain", (" ", "plain"), 2),
            ("</tool_", (), 0),
            ("call>", (), 1),
            ("", (), 5),
        ],
    )


@pytest.mark.parametrize("mode", ["single_first_char", "multi_first_char"])
def test_differential_fuzz_matches_reference_exact(mode: str):
    """Randomized differential test across realistic special-token sets,
    false-positive HTML/code/JSON triggers, and arbitrary chunk boundaries."""
    rng = random.Random(20261230 if mode == "single_first_char" else 20261231)
    terms = [
        TerminalDef("THINK_S", "<think>"),
        TerminalDef("THINK_E", "</think>"),
        TerminalDef("TOOL_S", "<tool_call>"),
        TerminalDef("TOOL_E", "</tool_call>"),
        TerminalDef("INVOKE", "<invoke name="),
        TerminalDef("INVOKE_Q", '<invoke name="'),
    ] + [TerminalDef("__DROP__", f"<|sp_{i}|>") for i in range(40)]
    if mode == "multi_first_char":
        terms.extend(
            [
                TerminalDef("M_TC", "[TOOL_CALLS]"),
                TerminalDef("NL", "\n"),
                TerminalDef("BR", "]end"),
                TerminalDef("CR", "^hat"),
            ]
        )

    atoms = [
        "hello ",
        "a < b ",
        "<div>",
        "</div>",
        "<tool_",
        "<tool_box>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<invoke name=",
        '<invoke name="',
        "<|sp_0|>",
        "<|sp_39|>",
        "<|not_special|>",
        "[TOOL_CALLS]",
        "[1, 2]",
        "]end",
        "]x",
        "^hat",
        "^x",
        "\n",
        "xyz",
    ]
    for _ in range(150):
        text = "".join(rng.choices(atoms, k=rng.randint(1, 14)))
        feeds: list[tuple[str, tuple[str, ...], int]] = []
        i = 0
        while i < len(text):
            sz = rng.choice([0, 1, 2, 3, 5, 9, len(text) - i])
            chunk = text[i : i + sz]
            i += sz
            tc = rng.choice([0, 0, 1, 2])
            if chunk and rng.random() < 0.25:
                mid = len(chunk) // 2
                tt = tuple(p for p in (chunk[:mid], chunk[mid:]) if p)
            else:
                tt = ()
            feeds.append((chunk, tt, tc))
        _assert_matches_reference(terms, feeds)
