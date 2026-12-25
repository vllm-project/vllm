# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ast
import json
from collections.abc import Sequence

import regex as re
from transformers import PreTrainedTokenizerBase

import vllm.envs as envs
from vllm.entrypoints.generate.base.protocol import (
    DeltaMessage,
    ExtractedToolCallInformation,
    ToolCall,
)
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
)
from vllm.logger import init_logger
from vllm.tool_parsers.abstract_tool_parser import (
    Tool,
    ToolParser,
)
from vllm.tool_parsers.utils import (
    UnexpectedAstError,
    compute_tool_delta,
    handle_single_tool,
    make_valid_python,
)

logger = init_logger(__name__)


def _rewrite_special_names(text: str) -> tuple[str, dict[str, str]]:
    """Replace hyphenated or dotted tool and keyword-arg names with identifiers.

    Scans outside string literals and only rewrites names containing `-` or `.` in
    top-level call position (followed by `(`) or keyword-argument position
    (inside `(...)`, after `(` or `,`, followed by a single `=`), so strings,
    numbers, and arithmetic expressions are untouched.

    Returns:
        A tuple of `(rewritten_text, placeholder_to_original_name)`.

    """
    if "-" not in text and "." not in text:
        return text, {}

    prefix = "vllmname"
    while prefix in text:
        prefix += "x"

    out: list[str] = []
    name_map: dict[str, str] = {}
    reverse_map: dict[str, str] = {}
    stack: list[str] = []
    quote: str | None = None
    last_sig = ""
    saw_newline = True
    index, length = 0, len(text)
    while index < length:
        char = text[index]
        if quote is not None:
            if char == "\\" and index + 1 < length:
                out.append(text[index : index + 2])
                index += 2
                continue
            if text.startswith(quote, index):
                out.append(quote)
                last_sig = quote[-1]
                saw_newline = False
                index += len(quote)
                quote = None
                continue
            out.append(char)
            index += 1
            continue
        if char in {"'", '"'}:
            if text.startswith(char * 3, index):
                quote = char * 3
                out.append(quote)
                index += 3
            else:
                quote = char
                out.append(char)
                index += 1
            last_sig = char
            saw_newline = False
            continue
        if char.isalnum() or char == "_":
            end = index
            while end < length and (
                text[end].isalnum() or text[end] in {"_", "-", "."}
            ):
                end += 1
            name = text[index:end]
            look = end
            while look < length and text[look].isspace():
                look += 1
            follower = text[look] if look < length else ""
            is_call_name = (
                follower == "(" and not stack and (last_sig in {"", ","} or saw_newline)
            )
            is_kwarg_name = (
                follower == "="
                and (look + 1 >= length or text[look + 1] != "=")
                and bool(stack)
                and stack[-1] == "("
                and last_sig in {"(", ","}
            )
            if ("-" in name or "." in name) and (is_call_name or is_kwarg_name):
                placeholder = reverse_map.get(name)
                if placeholder is None:
                    placeholder = f"{prefix}{len(name_map)}"
                    reverse_map[name] = placeholder
                    name_map[placeholder] = name
                out.append(placeholder)
            else:
                out.append(name)
            last_sig = name[-1]
            saw_newline = False
            index = end
            continue
        out.append(char)
        if char in {"(", "[", "{"}:
            stack.append(char)
            last_sig = char
            saw_newline = False
        elif char in {")", "]", "}"}:
            if stack:
                stack.pop()
            last_sig = char
            saw_newline = False
        elif char == "\n":
            saw_newline = True
        elif not char.isspace():
            last_sig = char
            saw_newline = False
        index += 1
    return "".join(out), name_map


def _restore_tool_call(tool_call: ToolCall, name_map: dict[str, str]) -> ToolCall:
    if not name_map:
        return tool_call
    tool_call.function.name = name_map.get(
        tool_call.function.name, tool_call.function.name
    )
    arguments = json.loads(tool_call.function.arguments)
    if isinstance(arguments, dict) and any(k in name_map for k in arguments):
        restored = {name_map.get(k, k): v for k, v in arguments.items()}
        tool_call.function.arguments = json.dumps(restored, ensure_ascii=False)
    return tool_call


class Olmo3PythonicToolParser(ToolParser):
    """Tool call parser for Olmo 3 models that produce tool calls as
    newline-separated pythonic strings.
    Used when --enable-auto-tool-choice --tool-call-parser pythonic are all set
    Code copied from pythonic_tool_parser.py and updated to handle
    - newline separated pythonic tool calls.
    - argument values being null/true/false instead of Pythonic literals.
    """

    # TODO(mdepinet): Possible future improvements:
    #   1. Support text + tools separated by either <|python_tag|> or \n\n
    #   2. Support tools outside of a list (or separated by a semicolon).
    #      This depends on item 1 for consistent streaming.
    # Neither of these are necessary for e.g. ToolACE, but both would help make
    # Llama3.2 models more reliable.

    TOOL_CALL_REGEX = re.compile(
        r"\[([a-zA-Z]+\w*\(([a-zA-Z]+\w*=.*,\s*)*([a-zA-Z]+\w*=.*\s)?\),\s*)*([a-zA-Z]+\w*\(([a-zA-Z]+\w*=.*,\s*)*([a-zA-Z]+\w*=.*\s*)?\)\s*)+\]",
        re.DOTALL,
    )

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        tools: list[Tool] | None = None,
    ):
        super().__init__(tokenizer, tools)

    # Rename for readability. This is NOT a tool id.
    @property
    def current_tool_index(self) -> int:
        return self.current_tool_id

    @current_tool_index.setter
    def current_tool_index(self, value: int) -> None:
        self.current_tool_id = value

    def extract_tool_calls(
        self, model_output: str, request: ChatCompletionRequest
    ) -> ExtractedToolCallInformation:
        """Extract the tool calls from a complete model response."""
        original_model_output = model_output
        name_map: dict[str, str] = {}
        # Remove xml tags.
        match = re.search(
            r"<function_calls>(.*?)</function_calls>", model_output, re.DOTALL
        )
        if match:
            # Untagged text may be a plain expression such as `a-b()`.
            model_output, name_map = _rewrite_special_names(match.group(1).strip())
        # Make the newline separated function calls into a list.
        model_output = ", ".join(
            [line.strip() for line in model_output.splitlines() if line.strip()]
        )
        model_output = f"[{model_output}]"

        is_tool_call_pattern = False
        try:
            is_tool_call_pattern = (
                self.TOOL_CALL_REGEX.match(
                    model_output, timeout=envs.VLLM_TOOL_PARSE_REGEX_TIMEOUT_SECONDS
                )
                is not None
            )
        except TimeoutError:
            logger.warning("Regex timeout occurred when matching tool call pattern.")
            logger.debug(
                "Regex timeout occurred when matching user input: %s", model_output
            )

        if not is_tool_call_pattern:
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=original_model_output
            )

        try:
            module = ast.parse(model_output)
            parsed = getattr(module.body[0], "value", None)
            if isinstance(parsed, ast.List) and all(
                isinstance(e, ast.Call) for e in parsed.elts
            ):
                return ExtractedToolCallInformation(
                    tools_called=True,
                    tool_calls=[
                        _restore_tool_call(handle_single_tool(e), name_map)
                        for e in parsed.elts
                    ],
                    content=None,
                )
            else:
                raise UnexpectedAstError("Tool output must be a list of function calls")
        except Exception:
            logger.exception("Error in extracting tool call from response.")
            # Treat as regular text
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=original_model_output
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
        # All function calls start with the <function_calls> tag.
        # But since this is streaming, we may have seen only part of the tag.
        start_tag = "<function_calls>"
        if start_tag.startswith(current_text):
            return None
        if not current_text.startswith(start_tag):
            # Release text withheld while it could still have been the tag.
            if start_tag.startswith(previous_text):
                return DeltaMessage(content=current_text)
            return DeltaMessage(content=delta_text)

        try:
            # Remove xml tags.
            if current_text.startswith("<function_calls>"):
                current_text = current_text[len("<function_calls>") :]
            if current_text.endswith("</function_calls>"):
                current_text = current_text[: -len("</function_calls>")]

            current_text, name_map = _rewrite_special_names(current_text)

            valid_and_added_text = make_valid_python(current_text)
            if valid_and_added_text is None:
                return None
            valid_text, added_text = valid_and_added_text

            # Make the newline separated function calls into a list.
            valid_text = ", ".join(
                [line.strip() for line in valid_text.splitlines() if line.strip()]
            )
            valid_text = f"[{valid_text}]"
            module = ast.parse(valid_text)
            parsed = getattr(module.body[0], "value", None)
            if not isinstance(parsed, ast.List) or not all(
                isinstance(e, ast.Call) for e in parsed.elts
            ):
                raise UnexpectedAstError(
                    "Tool output must be a sequence of newline-separated calls"
                )
            tool_calls = [
                _restore_tool_call(handle_single_tool(e), name_map) for e in parsed.elts
            ]

            tool_deltas = []
            for index, new_call in enumerate(tool_calls):
                if index < self.current_tool_index:
                    continue

                self.current_tool_index = index
                if len(self.streamed_args_for_tool) == index:
                    self.streamed_args_for_tool.append("")

                new_call_complete = index < len(tool_calls) - 1 or ")" not in added_text
                if new_call_complete:
                    self.current_tool_index += 1

                withheld_suffix = added_text[:-1] if not new_call_complete else ""
                if not new_call_complete and added_text[-1] == ")":
                    # Function call is incomplete. Withhold the closing bracket.
                    withheld_suffix = withheld_suffix + "}"
                # Strings get single quotes in the model-produced string.
                # JSON requires double quotes.
                withheld_suffix = withheld_suffix.replace("'", '"')
                delta = compute_tool_delta(
                    self.streamed_args_for_tool[index], new_call, index, withheld_suffix
                )

                if delta is not None:
                    tool_deltas.append(delta)
                    if (
                        delta.function is not None
                        and delta.function.arguments is not None
                    ):
                        self.streamed_args_for_tool[index] += delta.function.arguments

            # HACK: serving_chat.py inspects the internal state of tool parsers
            # when determining its final streaming delta, automatically
            # adding autocompleted JSON.
            # These two lines avoid that nonsense while ensuring finish_reason
            # is set to tool_calls when at least one tool is called.
            if tool_deltas and not self.prev_tool_call_arr:
                self.prev_tool_call_arr = [{"arguments": {}}]

            if tool_deltas:
                return DeltaMessage(tool_calls=tool_deltas)
            elif not added_text and self.current_tool_id > 0:
                # Return an empty DeltaMessage once the tool calls are all done
                # so that finish_reason gets set.
                return DeltaMessage(content="")
            else:
                return None
        except Exception:
            logger.exception("Error trying to handle streaming tool call.")
            logger.debug(
                "Skipping chunk as a result of tool streaming extraction error"
            )
            return None
