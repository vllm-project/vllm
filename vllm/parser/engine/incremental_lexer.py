# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Incremental text lexer that converts text chunks into terminal
tokens, with prefix-match buffering for ambiguous boundaries."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

CONTENT_TERMINAL = "__CONTENT__"


@dataclass(slots=True)
class TerminalDef:
    name: str
    literal: str


@dataclass(slots=True)
class LexToken:
    terminal: str
    value: str
    token_count: int = 0


class LexerShape:
    """Immutable pre-computed data derived from terminal definitions.

    Created once per `ParserEngineConfig` and shared across all
    `IncrementalLexer` instances that use the same config.
    """

    __slots__ = (
        "literal_strings",
        "max_literal_len",
        "literal_first_chars",
        "prefix_set",
        "literals_by_first",
        "single_char_literals",
        "literals_by_first2",
        "single_first_char",
        "first_char_re",
        "has_empty_literal",
    )

    def __init__(self, terminals: list[TerminalDef]) -> None:
        literal_strings = [(t.literal, t.name) for t in terminals]
        self.literal_strings = literal_strings
        max_len = 0
        has_empty_literal = False
        for lit, _ in literal_strings:
            lit_len = len(lit)
            if lit_len == 0:
                has_empty_literal = True
            elif lit_len > max_len:
                max_len = lit_len
        self.max_literal_len = max_len
        self.has_empty_literal = has_empty_literal
        self.literal_first_chars = frozenset(
            lit[0] for lit, _ in literal_strings if lit
        )

        prefix_set: set[str] = set()
        for lit, _ in literal_strings:
            for i in range(1, len(lit)):
                prefix_set.add(lit[:i])
        self.prefix_set = frozenset(prefix_set)

        by_first: dict[str, list[tuple[str, str]]] = {}
        single_char_literals: dict[str, str] = {}
        by_first2: dict[str, list[tuple[str, str]]] = {}
        for lit, name in literal_strings:
            if not lit:
                continue
            by_first.setdefault(lit[0], []).append((lit, name))
            if len(lit) == 1:
                single_char_literals.setdefault(lit, name)
            else:
                by_first2.setdefault(lit[:2], []).append((lit, name))
        # Sort 2-char buckets descending by length (stable sort preserves
        # first-seen tie order) so the first matching candidate is longest.
        for items in by_first2.values():
            items.sort(key=lambda pair: -len(pair[0]))
        self.literals_by_first = by_first
        self.single_char_literals = single_char_literals
        self.literals_by_first2 = by_first2

        if len(self.literal_first_chars) == 1:
            self.single_first_char: str | None = next(iter(self.literal_first_chars))
            self.first_char_re: re.Pattern[str] | None = None
        elif self.literal_first_chars:
            self.single_first_char = None
            escaped = "".join(re.escape(ch) for ch in sorted(self.literal_first_chars))
            self.first_char_re = re.compile(f"[{escaped}]")
        else:
            self.single_first_char = None
            self.first_char_re = None


class IncrementalLexer:
    """Converts streaming text into terminal tokens.

    The key feature is **prefix-match buffering**: when the text in the
    buffer could be the start of a multi-character terminal (e.g.
    `"<tool_"` that could become `"<tool_call>"`), the lexer holds
    the text rather than emitting it.  When the next chunk arrives, it
    either completes the terminal or flushes the buffered text as
    content. The longest matching terminal wins.
    """

    def __init__(
        self,
        terminals: list[TerminalDef] | LexerShape,
        content_terminal: str = CONTENT_TERMINAL,
    ) -> None:
        if isinstance(terminals, LexerShape):
            shape = terminals
        else:
            shape = LexerShape(terminals)
        self._shape = shape
        self.content_terminal = content_terminal
        self.buffer = ""
        # None represents implicit all-zero per-character token counts.
        self._token_counts: list[int] | None = None

        self._max_literal_len = shape.max_literal_len
        self._literal_first_chars = shape.literal_first_chars
        self._prefix_set = shape.prefix_set
        self._single_char_literals = shape.single_char_literals
        self._literals_by_first2 = shape.literals_by_first2
        self._single_first_char = shape.single_first_char
        self._first_char_re = shape.first_char_re
        self._has_empty_literal = shape.has_empty_literal

    def reset(self) -> None:
        self.buffer = ""
        self._token_counts = None

    def feed(
        self,
        text: str,
        token_texts: tuple[str, ...] = (),
        token_count: int = 0,
    ) -> list[LexToken]:
        if not self.buffer and self._literal_first_chars:
            sfc = self._single_first_char
            if (sfc is not None and sfc not in text) or (
                sfc is None and self._literal_first_chars.isdisjoint(text)
            ):
                if not text:
                    return [LexToken(self.content_terminal, "", 0)]
                if not token_texts or token_count >= len(token_texts):
                    return [LexToken(self.content_terminal, text, token_count)]
                return [
                    LexToken(
                        self.content_terminal,
                        text,
                        sum(self._char_token_counts(text, token_texts, token_count)),
                    )
                ]
        if token_count or token_texts:
            if self._token_counts is None:
                self._token_counts = [0] * len(self.buffer)
            self._token_counts.extend(
                self._char_token_counts(text, token_texts, token_count)
            )
        elif self._token_counts is not None:
            self._token_counts.extend([0] * len(text))
        self.buffer += text
        return self._drain()

    def flush(self) -> list[LexToken]:
        tokens: list[LexToken] = []
        if self.buffer:
            tokens.extend(self._drain(final=True))
        if self.buffer:
            tokens.append(
                LexToken(
                    self.content_terminal,
                    self.buffer,
                    sum(self._token_counts) if self._token_counts is not None else 0,
                )
            )
            self.buffer = ""
            self._token_counts = None
        return tokens

    @staticmethod
    def _char_token_counts(
        text: str,
        token_texts: tuple[str, ...],
        token_count: int,
    ) -> list[int]:
        counts = [0] * len(text)
        if not text:
            return counts
        if token_texts:
            pos = 0
            assigned = 0
            for token_text in token_texts:
                if not token_text:
                    continue
                found = text.find(token_text, pos)
                if found < 0:
                    continue
                counts[found] += 1
                assigned += 1
                pos = found + len(token_text)
            missing = token_count - assigned
            if missing > 0:
                counts[0] += missing
        elif token_count:
            counts[0] = token_count
        return counts

    def _drain(self, *, final: bool = False) -> list[LexToken]:
        # Walk an index through the buffer and trim it once at the end, so
        # draining a long buffer costs time linear in its length.
        tokens: list[LexToken] = []
        content_terminal = self.content_terminal
        first_chars = self._literal_first_chars
        literals_by_first2 = self._literals_by_first2
        single_char_literals = self._single_char_literals
        prefix_set = self._prefix_set
        max_literal_len = self._max_literal_len
        buf = self.buffer
        counts = self._token_counts
        n = len(buf)
        pos = 0

        def emit(terminal: str, end: int, value: str | None = None) -> None:
            nonlocal pos
            tokens.append(
                LexToken(
                    terminal,
                    buf[pos:end] if value is None else value,
                    sum(counts[pos:end]) if counts is not None else 0,
                )
            )
            pos = end

        while pos < n:
            ch = buf[pos]
            if ch in first_chars:
                rem = n - pos
                # If the remaining suffix is a proper prefix of any terminal,
                # wait for the next chunk (even if a shorter prefix already
                # matches, e.g. "<invoke name=" before '<invoke name="').
                if not final and rem < max_literal_len and buf[pos:] in prefix_set:
                    break

                best_match: tuple[str, str, int] | None = None
                if rem >= 2:
                    cands2 = literals_by_first2.get(buf[pos : pos + 2])
                    if cands2 is not None:
                        for lit, name in cands2:
                            if buf.startswith(lit, pos):
                                best_match = (name, lit, len(lit))
                                break
                if best_match is None:
                    sc_name = single_char_literals.get(ch)
                    if sc_name is not None:
                        best_match = (sc_name, ch, 1)
                if best_match is not None:
                    emit(best_match[0], pos + best_match[2], best_match[1])
                    continue

            emit(content_terminal, self._find_content_boundary(buf, pos))

        self.buffer = buf[pos:]
        if counts is not None:
            if pos == n:
                self._token_counts = None
            elif pos:
                del counts[:pos]
        return tokens

    def _find_content_boundary(self, buf: str, start: int) -> int:
        n = len(buf)
        literals_by_first2 = self._literals_by_first2
        single_char_literals = self._single_char_literals
        prefix_set = self._prefix_set
        max_literal_len = self._max_literal_len
        has_empty_literal = self._has_empty_literal

        sfc = self._single_first_char
        if sfc is not None:
            always_stop = has_empty_literal or sfc in single_char_literals
            i = buf.find(sfc, start + 1)
            while i >= 0:
                if always_stop:
                    return i
                if n - i < max_literal_len and buf[i:] in prefix_set:
                    return i
                cands2 = literals_by_first2.get(buf[i : i + 2])
                if cands2 is not None:
                    for lit, _ in cands2:
                        if buf.startswith(lit, i):
                            return i
                i = buf.find(sfc, i + 1)
            return n

        first_char_re = self._first_char_re
        if first_char_re is None:
            return n
        search = first_char_re.search
        m = search(buf, start + 1)
        while m is not None:
            i = m.start()
            if has_empty_literal or buf[i] in single_char_literals:
                return i
            if n - i < max_literal_len and buf[i:] in prefix_set:
                return i
            cands2 = literals_by_first2.get(buf[i : i + 2])
            if cands2 is not None:
                for lit, _ in cands2:
                    if buf.startswith(lit, i):
                        return i
            m = search(buf, i + 1)
        return n


def terminals_from_literals(
    literals: Mapping[str, str | tuple[str, ...]],
) -> list[TerminalDef]:
    return [
        TerminalDef(name, lit)
        for name, value in literals.items()
        for lit in ((value,) if isinstance(value, str) else value)
    ]
