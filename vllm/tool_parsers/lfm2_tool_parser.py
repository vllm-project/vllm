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
        # Cached streaming end-marker state so repeated chunks never rescan
        # already-checked prefixes or re-validate embedded markers.
        self._tool_call_end_idx: int = -1
        self._end_search_pos: int = 0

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

    @classmethod
    def _strip_echo(cls, raw_after: str) -> str:
        """Drop any orphan <|tool_call_end|> (and the preceding text) from
        trailing content. LFM2 occasionally echoes the call body after the
        first end token and caps it with a second end token; everything
        through the last such orphan outside string literals is model garbage,
        not user content."""
        if TOOL_CALL_END not in raw_after:
            return raw_after
        last_orphan = -1
        pos = 0
        while True:
            idx = cls._find_tool_call_end(raw_after, pos)
            if idx == -1:
                break
            last_orphan = idx
            pos = idx + len(TOOL_CALL_END)
        if last_orphan != -1:
            return raw_after[last_orphan + len(TOOL_CALL_END) :]
        return raw_after

    @staticmethod
    def _scan_quote_state(text: str, start: int, end: int) -> str | None:
        """Return the active opening quote delimiter at `end` (one of `'`,
        `"`, `'''`, `\"\"\"`), or `None` if `end` is outside string literals."""
        quote: str | None = None
        i = start
        while i < end:
            ch = text[i]
            if quote is not None:
                if ch == "\\" and i + 1 < end:
                    i += 2
                    continue
                if len(quote) == 3:
                    if i + 3 <= end and text.startswith(quote, i):
                        i += 3
                        quote = None
                        continue
                elif ch == quote:
                    i += 1
                    quote = None
                    continue
                i += 1
                continue
            if ch in ("'", '"'):
                if i + 3 <= end and text[i : i + 3] == ch * 3:
                    quote = ch * 3
                    i += 3
                else:
                    quote = ch
                    i += 1
                continue
            i += 1
        return quote

    @staticmethod
    def _has_balanced_brackets(text: str) -> bool:
        """Whether `([{` and `)]}` balance to depth 0 ignoring quotes."""
        depth = 0
        for ch in text:
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
                if depth < 0:
                    return False
        return depth == 0

    @staticmethod
    def _spans_subsequent_block(candidate: str) -> bool:
        """Whether `candidate` contains an end marker followed by another
        start marker (indicating it bridges two separate tool-call blocks)."""
        end_idx = candidate.find(TOOL_CALL_END)
        return (
            end_idx != -1
            and TOOL_CALL_START in candidate[end_idx + len(TOOL_CALL_END) :]
        )

    @classmethod
    def _parse_tool_call_module(
        cls, tool_text: str, *, allow_empty: bool = False
    ) -> tuple[ast.Module, bool] | None:
        """Parse a pythonic tool-call list `[fn(...), ...]`, applying the
        progressive recovery rewrites when needed.

        Returns `(module, kw_renamed)` if `tool_text` parses to a valid list
        of `ast.Call` nodes (requiring at least one call unless `allow_empty`
        is True), or `None` otherwise.
        """
        stripped = tool_text.strip()
        if not stripped:
            return None

        def _is_valid_call_list(mod: ast.Module) -> bool:
            parsed = getattr(mod.body[0], "value", None) if mod.body else None
            return (
                isinstance(parsed, ast.List)
                and (allow_empty or bool(parsed.elts))
                and all(isinstance(e, ast.Call) for e in parsed.elts)
            )

        try:
            mod = ast.parse(stripped)
            if _is_valid_call_list(mod):
                return mod, False
        except (SyntaxError, ValueError):
            pass

        # Progressive rewrites, each a no-op on already-valid text:
        # escape raw control chars / NUL bytes inside string literals,
        # strip leading zeros from int literals (month=07), close
        # unambiguous nested quotes (command='sed -n '1,9p' f.py'),
        # and rename reserved-keyword parameters (from=1; restored
        # later). Skip single-quote nested-quote recovery while a
        # triple-quoted string is still open so an embedded
        # `")]<|tool_call_end|>` inside `"""..."""` is never misread as a
        # broken single-quote string.
        has_open_triple = cls._scan_quote_state(stripped, 0, len(stripped)) in (
            "'''",
            '"""',
        )
        # Never run nested-quote recovery across a prior
        # `<|tool_call_end|>...<|tool_call_start|>` boundary (which would
        # merge two separate blocks); a literal `<|tool_call_start|>` with no
        # preceding `<|tool_call_end|>` stays eligible for quote recovery.
        allow_nested_quote = not has_open_triple and not cls._spans_subsequent_block(
            stripped
        )
        escaped = escape_ctrl_chars_in_strings(normalize_leading_zero_ints(stripped))
        candidates: list[tuple[str, bool]] = [(escaped, False)]
        if allow_nested_quote:
            requoted, requote_changed = escape_nested_quotes_in_strings(escaped)
            if requote_changed:
                # Requoting can move raw control chars (newlines beyond
                # the phantom close) inside the string; escape again.
                candidates.append((escape_ctrl_chars_in_strings(requoted), False))
        for text_cand, _ in list(candidates):
            renamed, kw_renamed = rename_reserved_kwargs(text_cand)
            if kw_renamed:
                candidates.append((renamed, True))
                if allow_nested_quote:
                    requoted_after, requote_after_changed = (
                        escape_nested_quotes_in_strings(renamed)
                    )
                    if requote_after_changed:
                        candidates.append(
                            (escape_ctrl_chars_in_strings(requoted_after), True)
                        )
        for candidate, kw_renamed in candidates:
            try:
                mod = ast.parse(candidate)
            except (SyntaxError, ValueError):
                continue
            if _is_valid_call_list(mod):
                return mod, kw_renamed
        return None

    @classmethod
    def _find_tool_call_end(
        cls, text: str, start: int = 0, *, search_from: int | None = None
    ) -> int:
        """Return the index of the first `<|tool_call_end|>` at or after
        `start` that closes a tool-call block (including blocks needing
        nested-quote recovery) or sits outside any valid or broken string
        literal, or -1 if none."""
        scan_pos = start if search_from is None else max(start, search_from)
        pos = text.find(TOOL_CALL_END, scan_pos)
        while pos != -1:
            candidate = text[start:pos]
            if cls._parse_tool_call_module(candidate, allow_empty=True) is not None:
                return pos
            quote_state = cls._scan_quote_state(text, start, pos)
            if quote_state is None and not contains_broken_string_literal(candidate):
                return pos
            # An unrecoverable broken-quote call (e.g. an unescaped apostrophe
            # in a non-final argument) cannot parse, but once its outer
            # brackets balance and close with `]` before <|tool_call_end|>
            # (with no open triple-quoted string), accept this marker so
            # streaming still emits trailing prose instead of hanging.
            stripped = candidate.strip()
            if (
                not cls._spans_subsequent_block(candidate)
                and quote_state not in ("'''", '"""')
                and contains_broken_string_literal(candidate)
                and stripped.endswith("]")
                and cls._has_balanced_brackets(stripped)
            ):
                return pos
            pos = text.find(TOOL_CALL_END, pos + len(TOOL_CALL_END))
        return -1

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
            # Fall back to raw marker lookup when an unbalanced nested quote
            # inside the call leaves the string scanner open at EOF so
            # downstream nested-quote recovery can still repair the call.
            end_idx = model_output.find(TOOL_CALL_END, body_start)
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
            parsed_mod = self._parse_tool_call_module(tool_text, allow_empty=False)
            if parsed_mod is None:
                raise UnexpectedAstError("Tool output must be a list of function calls")
            module, kw_renamed = parsed_mod
            parsed = module.body[0].value
            tool_calls = [handle_single_tool(e) for e in parsed.elts]
            if kw_renamed:
                tool_calls = [self._restore_reserved(tc) for tc in tool_calls]
            return ExtractedToolCallInformation(
                tools_called=True,
                tool_calls=tool_calls,
                content=content,
            )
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
        prev_start_idx = previous_text.find(TOOL_CALL_START)

        leading_content = ""
        if prev_start_idx == -1:
            # previous_text contained no start token, so it has already been
            # streamed via the no-start-token branch above.
            leading_content = current_text[len(previous_text) : start_idx]

        had_end_before = (
            self._tool_call_end_idx >= body_start
            and current_text.startswith(TOOL_CALL_END, self._tool_call_end_idx)
        )
        if had_end_before:
            current_end_idx = self._tool_call_end_idx
        else:
            search_from = max(body_start, self._end_search_pos)
            current_end_idx = self._find_tool_call_end(
                current_text, body_start, search_from=search_from
            )
            if current_end_idx != -1:
                self._tool_call_end_idx = current_end_idx
            else:
                self._end_search_pos = max(
                    search_from, len(current_text) - len(TOOL_CALL_END) + 1
                )
        has_end_in_current = current_end_idx != -1
        has_end_in_previous = had_end_before or (
            has_end_in_current
            and current_end_idx + len(TOOL_CALL_END) <= len(previous_text)
        )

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
            end_idx = current_end_idx + len(TOOL_CALL_END)
            full_trailing = current_text[end_idx:]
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
            current_text[body_start:current_end_idx]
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
            module: ast.Module | None = None
            kw_renamed = False
            added_text = ""
            if has_end_in_current:
                parsed_mod = self._parse_tool_call_module(tool_text, allow_empty=True)
                if parsed_mod is not None:
                    module, kw_renamed = parsed_mod

            if module is None:
                # A raw control char inside a string argument would make every
                # completion candidate a SyntaxError; escape them here rather
                # than inside make_valid_python so the shared helper keeps its
                # upstream behavior for the other pythonic parsers. Leading
                # zeros in int literals (month=07) and parameters named after
                # Python keywords (`from=1`) can never parse; rewrite those
                # too. All rewrites are deterministic, so successive chunks
                # stay consistent; keyword names are restored after decoding.
                tool_text = escape_ctrl_chars_in_strings(
                    normalize_leading_zero_ints(tool_text)
                )
                renamed_tool_text, kw_renamed = rename_reserved_kwargs(tool_text)
                if kw_renamed:
                    tool_text = renamed_tool_text

                # A broken string (its first closing quote cannot close it —
                # nested-quote text mid-arrival) makes every completion-based
                # partial parse an implicit-concatenation misreading whose
                # streamed prefix could never be retracted. Withhold deltas
                # until the complete block arrives and recovery parses it above.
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
