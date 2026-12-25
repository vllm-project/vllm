# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ast
import json
from collections.abc import Sequence

import regex as re

import vllm.envs as envs
from vllm.entrypoints.generate.base.protocol import (
    DeltaMessage,
    ExtractedToolCallInformation,
)
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.logger import init_logger
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers.abstract_tool_parser import (
    Tool,
    ToolParser,
)
from vllm.tool_parsers.utils import (
    UnexpectedAstError,
    compute_tool_delta,
    contains_broken_string_literal,
    escape_ctrl_chars_in_strings,
    escape_nested_quotes_in_strings,
    handle_single_tool,
    make_valid_python,
    normalize_leading_zero_ints,
    rename_reserved_kwargs,
    restore_reserved_kwarg_names,
)

logger = init_logger(__name__)

TOOL_CALL_START = "<|tool_call_start|>"
TOOL_CALL_END = "<|tool_call_end|>"
_STRING_CLOSER_FOLLOWERS = frozenset({",", ")", "]", "}", ":"})


class Lfm2ToolParser(ToolParser):
    """Tool call parser for LiquidAI LFM2/LFM2.5 models that produce pythonic
    tool calls wrapped in <|tool_call_start|> and <|tool_call_end|> tokens.

    Example model output:
        <|tool_call_start|>[get_weather(location="Paris")]<|tool_call_end|>
        The weather in Paris is sunny.

    Used when --enable-auto-tool-choice --tool-call-parser lfm2 are all set.
    """

    TOOL_CALL_REGEX = re.compile(r"\[.*\]$", re.DOTALL)

    def __init__(
        self,
        tokenizer: TokenizerLike,
        tools: list[Tool] | None = None,
    ):
        super().__init__(tokenizer, tools)

        self.tool_call_start_token_id = self.vocab.get(TOOL_CALL_START)
        self.tool_call_end_token_id = self.vocab.get(TOOL_CALL_END)

        if self.tool_call_start_token_id is None or self.tool_call_end_token_id is None:
            raise RuntimeError(
                "LFM2 tool parser could not locate "
                "<|tool_call_start|>/<|tool_call_end|> tokens in the "
                "tokenizer!"
            )

        # Trailing content already emitted to the client. Used by the
        # streaming path to suppress LFM2's frequent echo of the tool
        # call body after the first <|tool_call_end|> while still
        # allowing legitimate post-call prose through.
        self._trailing_emitted: str = ""
        # Incremental scanner state for streaming <|tool_call_end|> detection
        # so long argument values containing <|tool_call_end|> are never
        # re-scanned from the beginning on every delta.
        self._stream_scan_text: str = ""
        self._stream_scan_body_start: int = -1
        self._stream_scan_pos: int = 0
        self._stream_scan_quote: str | None = None
        self._stream_scan_depths: tuple[int, int] = (0, 0)
        self._stream_end_idx: int = -1

    def adjust_request(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> ChatCompletionRequest | ResponsesRequest:
        request = super().adjust_request(request)
        if request.tools and request.tool_choice != "none":
            # The <|tool_call_start|>/<|tool_call_end|> sentinels are
            # registered as special tokens in the LFM2/LFM2.5 tokenizer.
            # With the default ``skip_special_tokens=True`` they are
            # stripped from the decoded text before reaching this parser,
            # so the tool block becomes invisible. Force the engine to
            # preserve them when tool calling is enabled.
            request.skip_special_tokens = False
        return request

    # Rename for readability. This is NOT a tool id.
    @property
    def current_tool_index(self) -> int:
        return self.current_tool_id

    @current_tool_index.setter
    def current_tool_index(self, value: int) -> None:
        self.current_tool_id = value

    @staticmethod
    def _restore_reserved(tool_call):
        """Restore parameter names renamed by `rename_reserved_kwargs`."""
        arguments = json.loads(tool_call.function.arguments)
        restored = restore_reserved_kwarg_names(arguments)
        if restored != arguments:
            tool_call.function.arguments = json.dumps(restored, ensure_ascii=False)
        return tool_call

    @staticmethod
    def _advance_end_scan(
        text: str,
        pos: int,
        quote: str | None,
        depths: tuple[int, int] = (0, 0),
        *,
        final: bool,
    ) -> tuple[int, str | None, tuple[int, int], int]:
        """Advance quote-aware scan for ``<|tool_call_end|>`` from ``(pos, quote)``.

        Tracks ``(paren_depth, container_depth)`` outside string literals (where
        ``container_depth`` counts nested ``[...]``/``{...}`` inside a call,
        excluding the outer ``[...]`` wrapper). When ``final=False`` (live
        streaming), stops before any ambiguous trailing token/quote prefix at
        the end of ``text`` so the returned checkpoint can be resumed in O(1)
        when more text arrives.
        """
        n = len(text)
        paren_depth, container_depth = depths
        while pos < n:
            if quote is not None:
                q_char = quote[0]
                next_q = text.find(q_char, pos)
                next_bs = text.find("\\", pos)
                if next_bs != -1 and (next_q == -1 or next_bs < next_q):
                    if not final and next_bs + 1 >= n:
                        pos = next_bs
                        break
                    pos = next_bs + 2
                    continue
                if next_q == -1:
                    pos = n
                    break
                pos = next_q
                if len(quote) == 3:
                    if text.startswith(quote, pos):
                        quote = None
                        pos += 3
                        continue
                    if not final and pos + 3 > n and quote.startswith(text[pos:]):
                        break
                    pos += 1
                    continue
                # Single-character quote: require a syntactic closer follower
                # (matching escape_nested_quotes_in_strings) so unescaped inner
                # apostrophes/quotes do not toggle quote state.
                k = pos + 1
                while k < n and text[k].isspace():
                    k += 1
                if k >= n:
                    if not final:
                        break
                    quote = None
                    pos += 1
                    continue
                follower = text[k]
                if follower in _STRING_CLOSER_FOLLOWERS:
                    # If closing the string here would immediately close the
                    # top-level call `func(...)` via `)`, the outer `[...]`
                    # list grammar requires `,` or `]` after that `)`. This
                    # prevents nested inner `')` (e.g. `mul_symbol='\,'))"`)
                    # from falsely closing the outer string.
                    if follower == ")" and paren_depth == 1 and container_depth == 0:
                        m = k + 1
                        while m < n and text[m].isspace():
                            m += 1
                        if m >= n:
                            if not final:
                                break
                            quote = None
                        elif text[m] in (",", "]"):
                            quote = None
                    else:
                        quote = None
                pos += 1
                continue

            ch = text[pos]
            if ch == "<":
                if text.startswith(TOOL_CALL_END, pos):
                    return pos, None, (paren_depth, container_depth), pos
                if (
                    not final
                    and pos + len(TOOL_CALL_END) > n
                    and TOOL_CALL_END.startswith(text[pos:])
                ):
                    break
                pos += 1
                continue
            if ch in ("'", '"'):
                if text.startswith(ch * 3, pos):
                    quote = ch * 3
                    pos += 3
                    continue
                if not final and pos + 3 > n and (ch * 3).startswith(text[pos:]):
                    break
                quote = ch
                pos += 1
                continue
            if ch == "(":
                paren_depth += 1
                pos += 1
                continue
            if ch == ")":
                if paren_depth > 0:
                    paren_depth -= 1
                pos += 1
                continue
            if ch in ("[", "{"):
                if paren_depth > 0:
                    container_depth += 1
                pos += 1
                continue
            if ch in ("]", "}"):
                if paren_depth > 0 and container_depth > 0:
                    container_depth -= 1
                pos += 1
                continue

            pos += 1

        return pos, quote, (paren_depth, container_depth), -1

    @classmethod
    def _find_tool_call_end(cls, text: str, start: int = 0) -> int:
        """Find the first `<|tool_call_end|>` at or after `start` that lies
        outside any Python string literal."""
        first_marker = text.find(TOOL_CALL_END, start)
        if first_marker == -1:
            return -1
        lstripped = text[start:].lstrip()
        if lstripped and not lstripped.startswith("["):
            return first_marker
        _, _, _, found = cls._advance_end_scan(text, start, None, (0, 0), final=True)
        return found

    def _find_tool_call_end_streaming(
        self,
        previous_text: str,
        current_text: str,
        body_start: int,
    ) -> tuple[int, bool]:
        """Incrementally locate the closing ``<|tool_call_end|>`` during
        streaming in O(len(delta_text)) amortized time."""
        lstripped = current_text[body_start:].lstrip()
        if lstripped and not lstripped.startswith("["):
            end_idx = current_text.find(TOOL_CALL_END, body_start)
            has_prev = end_idx != -1 and len(previous_text) >= end_idx + len(
                TOOL_CALL_END
            )
            return end_idx, has_prev

        if self._stream_scan_body_start != body_start or not current_text.startswith(
            self._stream_scan_text
        ):
            self._stream_scan_text = ""
            self._stream_scan_body_start = body_start
            self._stream_scan_pos = body_start
            self._stream_scan_quote = None
            self._stream_scan_depths = (0, 0)
            self._stream_end_idx = -1

        if self._stream_end_idx == -1:
            pos, quote, depths, found = self._advance_end_scan(
                current_text,
                self._stream_scan_pos,
                self._stream_scan_quote,
                self._stream_scan_depths,
                final=False,
            )
            self._stream_scan_pos = pos
            self._stream_scan_quote = quote
            self._stream_scan_depths = depths
            self._stream_end_idx = found

        self._stream_scan_text = current_text
        end_idx = self._stream_end_idx
        has_end_in_previous = end_idx != -1 and len(previous_text) >= end_idx + len(
            TOOL_CALL_END
        )
        return end_idx, has_end_in_previous

    @classmethod
    def _strip_echo(cls, raw_after: str) -> str:
        """Drop any orphan <|tool_call_end|> (and the preceding text) from
        trailing content. LFM2 occasionally echoes the call body after the
        first end token and caps it with a second end token; everything
        through the last such orphan is model garbage, not user content."""
        if raw_after.lstrip().startswith("["):
            pos = 0
            last_unquoted = -1
            while True:
                found = cls._find_tool_call_end(raw_after, pos)
                if found == -1:
                    break
                last_unquoted = found
                pos = found + len(TOOL_CALL_END)
            if last_unquoted != -1:
                return raw_after[last_unquoted + len(TOOL_CALL_END) :]
            return raw_after
        last_orphan = raw_after.rfind(TOOL_CALL_END)
        if last_orphan != -1:
            return raw_after[last_orphan + len(TOOL_CALL_END) :]
        return raw_after

    @classmethod
    def _extract_tool_call_text(
        cls, model_output: str
    ) -> tuple[str | None, str | None]:
        """Extract the pythonic call text and surrounding content.

        Returns (tool_text, content) where tool_text is the text between
        the sentinel tokens and content is everything outside them.
        """
        start_idx = model_output.find(TOOL_CALL_START)
        if start_idx == -1:
            return None, model_output

        body_start = start_idx + len(TOOL_CALL_START)
        end_idx = cls._find_tool_call_end(model_output, body_start)
        if end_idx == -1:
            # Incomplete — treat entire text after start as tool call
            tool_text = model_output[body_start:]
            content_before = model_output[:start_idx].strip()
            content = content_before or None
            return tool_text, content

        tool_text = model_output[body_start:end_idx]
        content_before = model_output[:start_idx].strip()
        content_after = cls._strip_echo(
            model_output[end_idx + len(TOOL_CALL_END) :]
        ).strip()

        content_parts = []
        if content_before:
            content_parts.append(content_before)
        if content_after:
            content_parts.append(content_after)
        content = "\n".join(content_parts) if content_parts else None

        return tool_text, content

    def extract_tool_calls(
        self, model_output: str, request: ChatCompletionRequest
    ) -> ExtractedToolCallInformation:
        tool_text, content = self._extract_tool_call_text(model_output)

        if tool_text is None:
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )

        tool_text = tool_text.strip()

        is_tool_call_pattern = False
        try:
            is_tool_call_pattern = (
                self.TOOL_CALL_REGEX.match(
                    tool_text,
                    timeout=envs.VLLM_TOOL_PARSE_REGEX_TIMEOUT_SECONDS,
                )
                is not None
            )
        except TimeoutError:
            logger.warning("Regex timeout occurred when matching tool call pattern.")

        if not is_tool_call_pattern:
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )

        try:
            kw_renamed = False
            try:
                module = ast.parse(tool_text)
            except (SyntaxError, ValueError):
                # Progressive rewrites, each a no-op on already-valid text:
                # escape raw control chars / NUL bytes inside string literals,
                # strip leading zeros from int literals (month=07), close
                # unambiguous nested quotes (command='sed -n '1,9p' f.py'),
                # and rename reserved-keyword parameters (from=1; restored
                # below). The first rewrite whose result parses wins.
                escaped = escape_ctrl_chars_in_strings(
                    normalize_leading_zero_ints(tool_text)
                )
                candidates = [escaped]
                requoted, requote_changed = escape_nested_quotes_in_strings(escaped)
                if requote_changed:
                    # Requoting can move raw control chars (newlines beyond
                    # the phantom close) inside the string; escape again.
                    candidates.append(escape_ctrl_chars_in_strings(requoted))
                renamed, kw_renamed = rename_reserved_kwargs(candidates[-1])
                if kw_renamed:
                    candidates.append(renamed)
                for candidate in candidates:
                    try:
                        module = ast.parse(candidate)
                        break
                    except (SyntaxError, ValueError):
                        continue
                else:
                    raise
            parsed = getattr(module.body[0], "value", None)
            # An empty block ([]) must not report tools_called=True with zero
            # calls, so require at least one element.
            if (
                isinstance(parsed, ast.List)
                and parsed.elts
                and all(isinstance(e, ast.Call) for e in parsed.elts)
            ):
                tool_calls = [handle_single_tool(e) for e in parsed.elts]
                if kw_renamed:
                    tool_calls = [self._restore_reserved(tc) for tc in tool_calls]
                return ExtractedToolCallInformation(
                    tools_called=True,
                    tool_calls=tool_calls,
                    content=content,
                )
            else:
                raise UnexpectedAstError("Tool output must be a list of function calls")
        except Exception:
            logger.exception("Error in extracting tool call from response.")
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request: ChatCompletionRequest,
    ) -> DeltaMessage | None:
        # If the tool call start token hasn't appeared yet, stream as content.
        if TOOL_CALL_START not in current_text:
            return DeltaMessage(content=delta_text)

        # Compute leading content (before <|tool_call_start|>) that arrived
        # in this delta and hasn't been streamed yet. Without this, when the
        # prefix and the start token land in the same delta the prefix is
        # silently dropped — token-by-token streaming masked the bug because
        # the prefix tokens always arrived in earlier deltas.
        start_idx = current_text.find(TOOL_CALL_START)
        body_start = start_idx + len(TOOL_CALL_START)
        leading_content = ""
        if TOOL_CALL_START not in previous_text:
            # previous_text contained no start token, so it has already been
            # streamed via the no-start-token branch above.
            leading_content = current_text[len(previous_text) : start_idx]

        end_idx, has_end_in_previous = self._find_tool_call_end_streaming(
            previous_text, current_text, body_start
        )
        has_end_in_current = end_idx != -1

        # Compute trailing content (after <|tool_call_end|>) not yet
        # streamed. LFM2 frequently echoes the tool call body again
        # after the first end token, capped with a second end token.
        # Suppress that echo:
        #   - If a second <|tool_call_end|> has appeared, treat
        #     everything through the last one as garbage.
        #   - If the trailing starts with `[` or `<` (potential echo
        #     body or another sentinel) and no second end token has
        #     arrived yet, buffer it instead of emitting.
        trailing_content = ""
        if has_end_in_current:
            full_trailing = current_text[end_idx + len(TOOL_CALL_END) :]
            stripped_trailing = self._strip_echo(full_trailing)
            if stripped_trailing == full_trailing:
                # No second end token yet — possibly mid-echo.
                lstripped = full_trailing.lstrip()
                if lstripped.startswith("[") or lstripped.startswith("<"):
                    # Suspect echo; hold off until resolved.
                    final_trailing = self._trailing_emitted
                else:
                    final_trailing = full_trailing
            else:
                final_trailing = stripped_trailing
            if final_trailing.startswith(self._trailing_emitted):
                trailing_content = final_trailing[len(self._trailing_emitted) :]
            self._trailing_emitted = final_trailing

        # If tools were already parsed in a prior delta, just stream any
        # newly arrived trailing content.
        if has_end_in_current and self.prev_tool_call_arr and has_end_in_previous:
            if trailing_content:
                return DeltaMessage(content=trailing_content)
            return DeltaMessage(content="")

        # Extract the pythonic text between start and end tokens.
        tool_text = (
            current_text[body_start:end_idx]
            if has_end_in_current
            else current_text[body_start:]
        )
        # Leading whitespace after the start token would make every completion
        # candidate an IndentationError (the non-streaming path strips it too).
        tool_text = tool_text.lstrip()

        def _content_only_or_none() -> DeltaMessage | None:
            """Return a content-only delta if any content arrived in this
            chunk, otherwise None. Used on incremental-parse failure paths
            so leading/trailing content is never silently dropped.
            """
            combined = leading_content + trailing_content
            return DeltaMessage(content=combined) if combined else None

        try:
            # A raw control char inside a string argument would make every
            # completion candidate a SyntaxError; escape them here rather than
            # inside make_valid_python so the shared helper keeps its upstream
            # behavior for the other pythonic parsers. Leading zeros in int
            # literals (month=07) and parameters named after Python keywords
            # (`from=1`) can never parse; rewrite those too. All rewrites are
            # deterministic, so successive chunks stay consistent; keyword
            # names are restored after decoding.
            tool_text = escape_ctrl_chars_in_strings(
                normalize_leading_zero_ints(tool_text)
            )
            if has_end_in_current:
                # Nested-quote recovery needs the final text (which quote
                # closes a partial string is not stable across chunks) and
                # must never touch text that already parses.
                try:
                    ast.parse(tool_text)
                except (SyntaxError, ValueError):
                    requoted_text, requote_changed = escape_nested_quotes_in_strings(
                        tool_text
                    )
                    if requote_changed:
                        tool_text = escape_ctrl_chars_in_strings(requoted_text)
            renamed_tool_text, kw_renamed = rename_reserved_kwargs(tool_text)
            if kw_renamed:
                tool_text = renamed_tool_text

            # A broken string (its first closing quote cannot close it —
            # nested-quote text mid-arrival) makes every completion-based
            # partial parse an implicit-concatenation misreading whose
            # streamed prefix could never be retracted. Withhold deltas
            # until the requote recovery above has produced sane text.
            if contains_broken_string_literal(tool_text):
                return _content_only_or_none()

            valid_and_added_text = make_valid_python(tool_text)
            if valid_and_added_text is None:
                return _content_only_or_none()
            valid_text, added_text = valid_and_added_text

            module = ast.parse(valid_text)
            parsed = getattr(module.body[0], "value", None)
            if not isinstance(parsed, ast.List) or not all(
                isinstance(e, ast.Call) for e in parsed.elts
            ):
                raise UnexpectedAstError("Tool output must be a list of function calls")
            tool_calls = [handle_single_tool(e) for e in parsed.elts]
            if kw_renamed:
                tool_calls = [self._restore_reserved(tc) for tc in tool_calls]

            tool_deltas = []
            for index, new_call in enumerate(tool_calls):
                if index < self.current_tool_index:
                    continue

                self.current_tool_index = index
                if len(self.streamed_args_for_tool) == index:
                    self.streamed_args_for_tool.append("")

                new_call_complete = (
                    index < len(tool_calls) - 1 or ")]" not in added_text
                )
                if new_call_complete:
                    self.current_tool_index += 1

                withheld_suffix = added_text[:-2] if not new_call_complete else ""
                if not new_call_complete and added_text[-2] == ")":
                    withheld_suffix = withheld_suffix + "}"
                withheld_suffix = withheld_suffix.replace("'", '"')
                delta = compute_tool_delta(
                    self.streamed_args_for_tool[index],
                    new_call,
                    index,
                    withheld_suffix,
                )

                if delta is not None:
                    tool_deltas.append(delta)
                    if (
                        delta.function is not None
                        and delta.function.arguments is not None
                    ):
                        self.streamed_args_for_tool[index] += delta.function.arguments

            if tool_deltas and not self.prev_tool_call_arr:
                self.prev_tool_call_arr = [{"arguments": {}}]

            combined_content = leading_content + trailing_content

            if tool_deltas or combined_content:
                return DeltaMessage(
                    content=combined_content if combined_content else None,
                    tool_calls=tool_deltas,
                )
            elif not added_text and self.current_tool_id > 0:
                return DeltaMessage(content="")
            else:
                return None
        except Exception:
            logger.exception("Error trying to handle streaming tool call.")
            logger.debug(
                "Skipping chunk as a result of tool streaming extraction error"
            )
            return _content_only_or_none()
