# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Sequence

import regex as re

from vllm.entrypoints.generate.base.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
)
from vllm.logger import init_logger
from vllm.renderers.chat_utils import make_tool_call_id
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers.abstract_tool_parser import Tool, ToolParser

logger = init_logger(__name__)


class DeepSeekV31ToolParser(ToolParser):
    structural_tag_model = "deepseek_v3_1"

    def __init__(self, tokenizer: TokenizerLike, tools: list[Tool] | None = None):
        super().__init__(tokenizer, tools)

        self.current_tool_name_sent: bool = False
        self.prev_tool_call_arr: list[dict] = []
        self.current_tool_id: int = -1
        self.streamed_args_for_tool: list[
            str
        ] = []  # map what has been streamed for each tool so far to a list
        self._current_tool_call_start_offset: int | None = None

        self.tool_calls_start_token: str = "<｜tool▁calls▁begin｜>"
        self.tool_calls_end_token: str = "<｜tool▁calls▁end｜>"

        self.tool_call_start_token: str = "<｜tool▁call▁begin｜>"
        self.tool_call_end_token: str = "<｜tool▁call▁end｜>"
        self.tool_call_sep_token: str = "<｜tool▁sep｜>"

        # The arguments may be pretty-printed over several lines.
        self.tool_call_regex = re.compile(
            r"<｜tool▁call▁begin｜>(?P<function_name>.*?)<｜tool▁sep｜>(?P<function_arguments>[\s\S]*?)<｜tool▁call▁end｜>"
        )

        self.stream_tool_call_portion_regex = re.compile(
            r"(?P<function_name>.*?)<｜tool▁sep｜>(?P<function_arguments>[\s\S]*)"
        )

        self.stream_tool_call_name_regex = re.compile(
            r"(?P<function_name>.*?)<｜tool▁sep｜>"
        )

        if not self.model_tokenizer:
            raise ValueError(
                "The model tokenizer must be passed to the ToolParser "
                "constructor during construction."
            )
        self.tool_calls_start_token_id = self.vocab.get(self.tool_calls_start_token)
        self.tool_calls_end_token_id = self.vocab.get(self.tool_calls_end_token)

        self.tool_call_start_token_id = self.vocab.get(self.tool_call_start_token)
        self.tool_call_end_token_id = self.vocab.get(self.tool_call_end_token)
        self.tool_call_sep_token_id = self.vocab.get(self.tool_call_sep_token)

        if (
            self.tool_calls_start_token_id is None
            or self.tool_calls_end_token_id is None
        ):
            raise RuntimeError(
                "DeepSeek-V3.1 Tool parser could not locate tool call "
                "start/end tokens in the tokenizer!"
            )

        self._delimiter_token_id_to_str: dict[int, str] = {
            token_id: token_str
            for token_id, token_str in (
                (self.tool_calls_start_token_id, self.tool_calls_start_token),
                (self.tool_calls_end_token_id, self.tool_calls_end_token),
                (self.tool_call_start_token_id, self.tool_call_start_token),
                (self.tool_call_end_token_id, self.tool_call_end_token),
            )
            if token_id is not None
        }

    def extract_tool_calls(
        self,
        model_output: str,
        request: ChatCompletionRequest,
    ) -> ExtractedToolCallInformation:
        # sanity check; avoid unnecessary processing
        if self.tool_calls_start_token not in model_output:
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )

        else:
            try:
                # there are two possible captures - between tags, or between a
                # tag and end-of-string so the result of
                # findall is an array of tuples where one is a function call and
                # the other is None
                function_call_tuples = self.tool_call_regex.findall(model_output)

                tool_calls = []
                for match in function_call_tuples:
                    function_name, function_args = match
                    tool_calls.append(
                        ToolCall(
                            type="function",
                            function=FunctionCall(
                                name=function_name, arguments=function_args
                            ),
                        )
                    )

                content = model_output[: model_output.find(self.tool_calls_start_token)]
                return ExtractedToolCallInformation(
                    tools_called=True,
                    tool_calls=tool_calls,
                    content=content if content else None,
                )

            except Exception:
                logger.exception("Error in extracting tool call from response.")
                return ExtractedToolCallInformation(
                    tools_called=False, tool_calls=[], content=model_output
                )

    def _ensure_prev_tool_call_slot(self, tool_id: int) -> None:
        while len(self.prev_tool_call_arr) <= tool_id:
            self.prev_tool_call_arr.append({})

    def _get_current_tool_call_portion(self, text: str) -> str | None:
        if self._current_tool_call_start_offset is not None:
            return text[self._current_tool_call_start_offset :]
        if self.tool_call_start_token in text:
            return text.split(self.tool_call_start_token)[-1]
        return None

    def _decode_non_special_run(self, token_ids: Sequence[int]) -> str | None:
        decode = getattr(self.model_tokenizer, "decode", None)
        if callable(decode):
            ids_list = list(token_ids)
            try:
                return decode(
                    ids_list,
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
            except TypeError:
                try:
                    return decode(ids_list, skip_special_tokens=False)
                except TypeError:
                    try:
                        return decode(ids_list)
                    except Exception:
                        return None
            except Exception:
                return None

        # Fallback for mock tokenizers exposing get_vocab() without decode().
        vocab = self.model_tokenizer.get_vocab()
        id_to_token = {tid: tok for tok, tid in vocab.items()}
        pieces: list[str] = []
        for tid in token_ids:
            piece = id_to_token.get(tid)
            if piece is None:
                return None
            pieces.append(piece)
        return "".join(pieces)

    def _align_runs_to_delta_text(
        self,
        delta_text: str,
        token_runs: list[tuple[bool, list[int]]],
        *,
        include_special_text: bool,
    ) -> list[tuple[str, list[int]]] | None:
        special_ids = self._delimiter_token_id_to_str
        start_idx = 1 if not token_runs[0][0] else 0
        tail_runs = token_runs[start_idx:]

        decoded_tail: list[str] = []
        last_run_candidates: list[str] | None = None

        for offset, (is_special, ids) in enumerate(tail_runs):
            if is_special:
                decoded_tail.append(special_ids[ids[0]] if include_special_text else "")
                continue

            decoded = self._decode_non_special_run(ids)
            if decoded is None:
                return None

            is_last_run = offset == len(tail_runs) - 1
            if is_last_run and decoded.endswith("\ufffd"):
                # Incremental detokenizers hold incomplete trailing UTF-8 bytes
                # without emitting them yet, while standalone decode emits U+FFFD.
                candidates = [decoded]
                for trim in range(1, min(4, len(ids) + 1)):
                    trimmed = (
                        ""
                        if trim == len(ids)
                        else self._decode_non_special_run(ids[:-trim])
                    )
                    if trimmed is not None and trimmed not in candidates:
                        candidates.append(trimmed)
                last_run_candidates = candidates
                decoded_tail.append("")
            else:
                decoded_tail.append(decoded)

        if last_run_candidates is None:
            candidate_tails = [decoded_tail]
        else:
            candidate_tails = [
                [*decoded_tail[:-1], cand] for cand in last_run_candidates
            ]

        for pieces in candidate_tails:
            tail = "".join(pieces)
            if not delta_text.endswith(tail):
                continue

            prefix = delta_text[: len(delta_text) - len(tail)]
            if not include_special_text:
                if start_idx == 0:
                    if prefix:
                        continue
                else:
                    run0_decoded = self._decode_non_special_run(token_runs[0][1])
                    if run0_decoded != prefix and any(
                        special_ids[ids[0]] in delta_text
                        for is_special, ids in token_runs
                        if is_special
                    ):
                        continue

            segments: list[tuple[str, list[int]]] = []
            if start_idx == 1:
                segments.append((prefix, token_runs[0][1]))
            elif prefix:
                segments.append((prefix, []))
            for piece, (_, ids) in zip(pieces, tail_runs):
                segments.append((piece, ids))
            return segments

        return None

    def _find_special_token_offset(
        self,
        delta_text: str,
        pos: int,
        tok_str: str,
        token_runs: list[tuple[bool, list[int]]],
        run_idx: int,
        has_preceding_non_special: bool,
    ) -> int:
        idx = delta_text.find(tok_str, pos)
        if idx == -1 or not has_preceding_non_special:
            return idx

        # When all remaining runs are special tokens, anchor against the
        # trailing suffix so a literal occurrence of tok_str inside preceding
        # text/arguments cannot misalign the split.
        if all(is_special for is_special, _ in token_runs[run_idx:]):
            suffix = "".join(
                self._delimiter_token_id_to_str[ids[0]]
                for _, ids in token_runs[run_idx:]
            )
            suffix_pos = len(delta_text) - len(suffix)
            if delta_text.endswith(suffix) and suffix_pos >= pos:
                return suffix_pos

        return idx

    def _split_delta_on_special_tokens(
        self,
        delta_text: str,
        delta_token_ids: Sequence[int],
    ) -> list[tuple[str, list[int]]]:
        """Split a multi-token delta on DeepSeek special delimiter token IDs."""
        special_ids = self._delimiter_token_id_to_str
        if not any(tid in special_ids for tid in delta_token_ids):
            return [(delta_text, list(delta_token_ids))]

        if len(delta_token_ids) == 1:
            tid = delta_token_ids[0]
            tok_str = special_ids[tid]
            if delta_text in (tok_str, ""):
                return [(delta_text, [tid])]
            if delta_text.endswith(tok_str):
                return [(delta_text[: -len(tok_str)], []), (tok_str, [tid])]
            return [(delta_text, [tid])]

        token_runs: list[tuple[bool, list[int]]] = []
        non_special_run: list[int] = []
        for tid in delta_token_ids:
            if tid in special_ids:
                if non_special_run:
                    token_runs.append((False, non_special_run))
                    non_special_run = []
                token_runs.append((True, [tid]))
            else:
                non_special_run.append(tid)
        if non_special_run:
            token_runs.append((False, non_special_run))

        aligned = self._align_runs_to_delta_text(
            delta_text, token_runs, include_special_text=True
        )
        if aligned is not None:
            return aligned

        aligned = self._align_runs_to_delta_text(
            delta_text, token_runs, include_special_text=False
        )
        if aligned is not None:
            return aligned

        segments: list[tuple[str, list[int]]] = []
        pos = 0
        pending_ids: list[int] | None = None

        for run_idx, (is_special, ids) in enumerate(token_runs):
            if not is_special:
                pending_ids = ids
                continue

            tok_str = special_ids[ids[0]]
            idx = self._find_special_token_offset(
                delta_text,
                pos,
                tok_str,
                token_runs,
                run_idx,
                pending_ids is not None,
            )
            if idx == -1:
                if pending_ids is not None:
                    if all(is_sp for is_sp, _ in token_runs[run_idx:]):
                        segments.append((delta_text[pos:], pending_ids))
                        pos = len(delta_text)
                    else:
                        segments.append(("", pending_ids))
                    pending_ids = None
                segments.append(("", ids))
                continue

            if pending_ids is not None:
                segments.append((delta_text[pos:idx], pending_ids))
                pending_ids = None
            elif idx > pos:
                segments.append((delta_text[pos:idx], []))

            segments.append((tok_str, ids))
            pos = idx + len(tok_str)

        if pending_ids is not None:
            segments.append((delta_text[pos:], pending_ids))
        elif pos < len(delta_text):
            segments.append((delta_text[pos:], []))

        return segments

    @staticmethod
    def _merge_delta_messages(deltas: list[DeltaMessage]) -> DeltaMessage | None:
        if not deltas:
            return None
        if len(deltas) == 1:
            return deltas[0]

        content_parts: list[str] = []
        merged_tool_calls: list[DeltaToolCall] = []
        tool_calls_by_index: dict[int, DeltaToolCall] = {}

        for delta in deltas:
            if delta.content:
                content_parts.append(delta.content)
            for tc in delta.tool_calls:
                existing = tool_calls_by_index.get(tc.index)
                if existing is None:
                    merged_tc = tc.model_copy(deep=True)
                    tool_calls_by_index[tc.index] = merged_tc
                    merged_tool_calls.append(merged_tc)
                    continue

                if tc.id is not None and existing.id is None:
                    existing.id = tc.id
                if tc.type is not None and existing.type is None:
                    existing.type = tc.type
                if tc.function is not None:
                    if existing.function is None:
                        existing.function = tc.function.model_copy(deep=True)
                    else:
                        if tc.function.name is not None:
                            existing.function.name = (
                                existing.function.name or ""
                            ) + tc.function.name
                        if tc.function.arguments is not None:
                            existing.function.arguments = (
                                existing.function.arguments or ""
                            ) + tc.function.arguments

        content = "".join(content_parts) if content_parts else None
        if content is None and not merged_tool_calls:
            return None
        return DeltaMessage(content=content, tool_calls=merged_tool_calls)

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
        segments = self._split_delta_on_special_tokens(delta_text, delta_token_ids)
        if len(segments) <= 1:
            return self._extract_tool_calls_streaming_single(
                previous_text,
                current_text,
                delta_text,
                previous_token_ids,
                current_token_ids,
                delta_token_ids,
                request,
            )

        seg_prev_text = previous_text
        seg_prev_ids = list(previous_token_ids)
        deltas: list[DeltaMessage] = []
        for seg_text, seg_ids in segments:
            seg_curr_text = seg_prev_text + seg_text
            seg_curr_ids = seg_prev_ids + seg_ids
            delta = self._extract_tool_calls_streaming_single(
                seg_prev_text,
                seg_curr_text,
                seg_text,
                seg_prev_ids,
                seg_curr_ids,
                seg_ids,
                request,
            )
            if delta is not None and (delta.content or delta.tool_calls):
                deltas.append(delta)
            seg_prev_text = seg_curr_text
            seg_prev_ids = seg_curr_ids

        return self._merge_delta_messages(deltas)

    def _extract_tool_calls_streaming_single(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request: ChatCompletionRequest,
    ) -> DeltaMessage | None:
        logger.debug("delta_text: %s", delta_text)
        logger.debug("delta_token_ids: %s", delta_token_ids)
        # check to see if we should be streaming a tool call - is there a
        if self.tool_calls_start_token_id not in current_token_ids:
            logger.debug("No tool call tokens found!")
            return DeltaMessage(content=delta_text)
        if len(delta_token_ids) == 1 and delta_token_ids[0] in (
            self.tool_calls_start_token_id,
            self.tool_calls_end_token_id,
        ):
            return None
        if self.tool_calls_start_token_id in delta_token_ids:
            delta_text = delta_text.replace(self.tool_calls_start_token, "")
        if self.tool_calls_end_token_id in delta_token_ids:
            delta_text = delta_text.replace(self.tool_calls_end_token, "")
        try:
            # figure out where we are in the parsing by counting tool call
            # start & end tags
            prev_tool_start_count = previous_token_ids.count(
                self.tool_call_start_token_id
            )
            prev_tool_end_count = previous_token_ids.count(self.tool_call_end_token_id)
            cur_tool_start_count = current_token_ids.count(
                self.tool_call_start_token_id
            )
            cur_tool_end_count = current_token_ids.count(self.tool_call_end_token_id)
            tool_call_portion = None
            text_portion = None

            # case: if we're generating text outside an active tool call
            if (
                cur_tool_start_count == cur_tool_end_count
                and prev_tool_end_count == cur_tool_end_count
            ):
                logger.debug("Generating text content! skipping tool parsing.")
                return DeltaMessage(content=delta_text) if delta_text else None

            # case -- we're starting a new tool call
            if (
                cur_tool_start_count > cur_tool_end_count
                and cur_tool_start_count > prev_tool_start_count
            ):
                if (
                    len(delta_token_ids) == 1
                    and delta_token_ids[0] == self.tool_call_start_token_id
                ):
                    self._current_tool_call_start_offset = len(current_text)
                    tool_call_portion = None
                else:
                    start_in_delta = delta_text.find(self.tool_call_start_token)
                    if start_in_delta != -1:
                        self._current_tool_call_start_offset = (
                            len(previous_text)
                            + start_in_delta
                            + len(self.tool_call_start_token)
                        )
                    else:
                        self._current_tool_call_start_offset = len(previous_text)
                    tool_call_portion = current_text[
                        self._current_tool_call_start_offset :
                    ]

                text_portion = None

                # set cursors and state appropriately
                self.current_tool_id += 1
                self.current_tool_name_sent = False
                self.streamed_args_for_tool.append("")
                logger.debug("Starting on a new tool %s", self.current_tool_id)

            # case -- we're updating an existing tool call
            elif (
                cur_tool_start_count > cur_tool_end_count
                and cur_tool_start_count == prev_tool_start_count
                and cur_tool_end_count == prev_tool_end_count
            ):
                tool_call_portion = self._get_current_tool_call_portion(current_text)
                text_portion = None

            # case -- the current tool call is being closed.
            elif cur_tool_end_count > prev_tool_end_count and (
                cur_tool_start_count == cur_tool_end_count
                or self._current_tool_call_start_offset is not None
            ):
                if self.current_tool_id < 0 or self.current_tool_id >= len(
                    self.streamed_args_for_tool
                ):
                    logger.debug("attempting to close tool call, but no tool call")
                    self._current_tool_call_start_offset = None
                    return None
                if (
                    len(delta_token_ids) == 1
                    and delta_token_ids[0] == self.tool_call_end_token_id
                ):
                    pre_end_text = previous_text
                else:
                    end_in_delta = delta_text.rfind(self.tool_call_end_token)
                    pre_end_text = previous_text + (
                        delta_text[:end_in_delta] if end_in_delta != -1 else delta_text
                    )
                tool_call_portion = self._get_current_tool_call_portion(pre_end_text)
                self._current_tool_call_start_offset = None
                if not tool_call_portion:
                    return None
                closed_match = self.stream_tool_call_portion_regex.match(
                    tool_call_portion
                )
                if not closed_match:
                    return None
                tool_name, final_args = closed_match.groups()
                self._ensure_prev_tool_call_slot(self.current_tool_id)
                if not self.current_tool_name_sent:
                    if not tool_name:
                        return None
                    self.current_tool_name_sent = True
                    self.prev_tool_call_arr[self.current_tool_id] = {
                        "name": tool_name,
                        "arguments": final_args,
                    }
                    self.streamed_args_for_tool[self.current_tool_id] = final_args
                    return DeltaMessage(
                        tool_calls=[
                            DeltaToolCall(
                                index=self.current_tool_id,
                                type="function",
                                id=make_tool_call_id(),
                                function=DeltaFunctionCall(
                                    name=tool_name,
                                    arguments=final_args or None,
                                ).model_dump(exclude_none=True),
                            )
                        ]
                    )

                streamed_args = self.streamed_args_for_tool[self.current_tool_id]
                if (
                    final_args
                    and len(final_args) > len(streamed_args)
                    and final_args.startswith(streamed_args)
                ):
                    diff = final_args[len(streamed_args) :]
                    logger.debug(
                        "Finishing tool and found diff that had not "
                        "been streamed yet: %s",
                        diff,
                    )
                    self.streamed_args_for_tool[self.current_tool_id] = final_args
                    self.prev_tool_call_arr[self.current_tool_id] = {
                        "name": tool_name,
                        "arguments": final_args,
                    }
                    return DeltaMessage(
                        tool_calls=[
                            DeltaToolCall(
                                index=self.current_tool_id,
                                function=DeltaFunctionCall(arguments=diff).model_dump(
                                    exclude_none=True
                                ),
                            )
                        ]
                    )
                return None

            # case -- otherwise we're just generating text
            else:
                text = delta_text
                if self.tool_call_start_token_id in delta_token_ids:
                    text = text.replace(self.tool_call_start_token, "")
                if self.tool_call_end_token_id in delta_token_ids:
                    text = text.replace(self.tool_call_end_token, "")
                return DeltaMessage(tool_calls=[], content=text) if text else None

            current_tool_call: dict[str, str] = {}
            if tool_call_portion:
                current_tool_call_matches = self.stream_tool_call_portion_regex.match(
                    tool_call_portion
                )
                if current_tool_call_matches:
                    tool_name, tool_args = current_tool_call_matches.groups()
                    current_tool_call["name"] = tool_name
                    current_tool_call["arguments"] = tool_args
                else:
                    current_tool_call_name_matches = (
                        self.stream_tool_call_name_regex.match(tool_call_portion)
                    )
                    if current_tool_call_name_matches:
                        tool_name = current_tool_call_name_matches.group(
                            "function_name"
                        )
                        current_tool_call["name"] = tool_name
                        current_tool_call["arguments"] = ""
                    else:
                        logger.debug("Not enough token")
                        return None

            # case - we haven't sent the tool name yet. If it's available, send
            #   it. otherwise, wait until it's available.
            if not self.current_tool_name_sent:
                if current_tool_call is None:
                    return None
                function_name: str | None = current_tool_call.get("name")
                if function_name:
                    self.current_tool_name_sent = True
                    cur_arguments = current_tool_call.get("arguments", "")
                    self._ensure_prev_tool_call_slot(self.current_tool_id)
                    self.prev_tool_call_arr[self.current_tool_id] = {
                        "name": function_name,
                        "arguments": cur_arguments,
                    }
                    self.streamed_args_for_tool[self.current_tool_id] = cur_arguments
                    return DeltaMessage(
                        tool_calls=[
                            DeltaToolCall(
                                index=self.current_tool_id,
                                type="function",
                                id=make_tool_call_id(),
                                function=DeltaFunctionCall(
                                    name=function_name,
                                    arguments=cur_arguments or None,
                                ).model_dump(exclude_none=True),
                            )
                        ]
                    )
                else:
                    return None

            # case -- otherwise, send the tool call delta

            # if the tool call portion is None, send the delta as text
            if tool_call_portion is None:
                # if there's text but not tool calls, send that -
                # otherwise None to skip chunk
                delta = (
                    DeltaMessage(content=delta_text)
                    if text_portion is not None and delta_text
                    else None
                )
                return delta

            # now, the nitty-gritty of tool calls
            # now we have the portion to parse as tool call.

            logger.debug(
                "Trying to parse current tool call with ID %s", self.current_tool_id
            )

            # if we're starting a new tool call, push an empty object in as
            #   a placeholder for the arguments
            self._ensure_prev_tool_call_slot(self.current_tool_id)

            # main logic for tool parsing here - compare prev. partially-parsed
            #   JSON to the current partially-parsed JSON
            prev_arguments = self.prev_tool_call_arr[self.current_tool_id].get(
                "arguments"
            )
            cur_arguments = current_tool_call.get("arguments")

            logger.debug("diffing old arguments: %s", prev_arguments)
            logger.debug("against new ones: %s", cur_arguments)

            # case -- no arguments have been created yet. skip sending a delta.
            if not cur_arguments and not prev_arguments:
                logger.debug("Skipping text %s - no arguments", delta_text)
                delta = None

            # case -- prev arguments are defined, but non are now.
            #   probably impossible, but not a fatal error - just keep going
            elif not cur_arguments and prev_arguments:
                logger.error(
                    "should be impossible to have arguments reset "
                    "mid-call. skipping streaming anything."
                )
                delta = None

            # case -- we now have the first info about arguments available from
            #   autocompleting the JSON
            elif cur_arguments and not prev_arguments:
                delta = DeltaMessage(
                    tool_calls=[
                        DeltaToolCall(
                            index=self.current_tool_id,
                            function=DeltaFunctionCall(
                                arguments=cur_arguments
                            ).model_dump(exclude_none=True),
                        )
                    ]
                )
                self.streamed_args_for_tool[self.current_tool_id] = cur_arguments

            # last case -- we have an update to existing arguments.
            elif cur_arguments and prev_arguments:
                if (
                    isinstance(delta_text, str)
                    and cur_arguments != prev_arguments
                    and len(cur_arguments) > len(prev_arguments)
                    and cur_arguments.startswith(prev_arguments)
                ):
                    delta_arguments = cur_arguments[len(prev_arguments) :]
                    logger.debug("got diff %s", delta_text)

                    delta = DeltaMessage(
                        tool_calls=[
                            DeltaToolCall(
                                index=self.current_tool_id,
                                function=DeltaFunctionCall(
                                    arguments=delta_arguments
                                ).model_dump(exclude_none=True),
                            )
                        ]
                    )
                    self.streamed_args_for_tool[self.current_tool_id] = cur_arguments
                else:
                    delta = None

            # handle saving the state for the current tool into
            # the "prev" list for use in diffing for the next iteration
            self.prev_tool_call_arr[self.current_tool_id] = current_tool_call

            return delta

        except Exception:
            logger.exception("Error trying to handle streaming tool call.")
            return None  # do not stream a delta. skip this token ID.
