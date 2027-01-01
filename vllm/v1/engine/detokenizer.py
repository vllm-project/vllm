# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import sys
from abc import ABC, abstractmethod
from bisect import bisect_left
from collections.abc import Sequence
from typing import TYPE_CHECKING

import tokenizers.decoders
from tokenizers import Tokenizer
from transformers import TokenizersBackend

from vllm.logger import init_logger
from vllm.tokenizers import TokenizerLike
from vllm.tokenizers.detokenizer_utils import (
    INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET,
    convert_prompt_ids_to_tokens,
    detokenize_incrementally,
)
from vllm.utils import length_from_prompt_token_ids_or_embeds
from vllm.utils.gc_utils import gc_untrack, untracked_list
from vllm.v1.engine import EngineCoreRequest

if TYPE_CHECKING:
    from vllm.reasoning import ReasoningParser

logger = init_logger(__name__)

# Error string from https://github.com/huggingface/tokenizers/blob/909fdde2a4ffedd9295206f705eb612be2a91b12/tokenizers/src/tokenizer/mod.rs#L1042
INVALID_PREFIX_ERR_MSG = "Invalid prefix encountered"

# A UTF-8 character spans at most 4 bytes and byte-level / byte-fallback tokens
# carry at least one byte each, so a window starting inside a character reaches
# the character's first byte within 3 more tokens.
_MAX_UTF8_SEED_EXTENSION = 3
# Bounds the walk over prompt tokens that decode to no text (e.g. long runs of
# skipped special tokens); such prompts are seeded with the full prompt.
_MAX_SEED_WINDOW = 256


def get_decode_stream_seed(
    tokenizer: Tokenizer,
    prompt_token_ids: list[int] | None,
    skip_special_tokens: bool,
) -> list[int] | None:
    """Return a prompt tail that primes a `DecodeStream` like the full prompt.

    The seed only shapes the first delta, so a short tail avoids an O(prompt)
    decode. The tail holds `INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET` tokens
    that decode to text on their own (decoders like Metaspace treat the start
    of the text specially), extended if its text ends in U+FFFD. Falls back to
    the full prompt if the prompt's own text ends in U+FFFD.
    """
    if not prompt_token_ids:
        return prompt_token_ids
    start = len(prompt_token_ids)
    min_start = max(0, start - _MAX_SEED_WINDOW)
    needed = INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET
    for _ in range(_MAX_UTF8_SEED_EXTENSION + 1):
        while start > min_start and needed > 0:
            start -= 1
            if tokenizer.decode(
                [prompt_token_ids[start]], skip_special_tokens=skip_special_tokens
            ):
                needed -= 1
        if needed > 0:
            break
        window = prompt_token_ids[start:]
        text = tokenizer.decode(window, skip_special_tokens=skip_special_tokens)
        if not text.endswith("\ufffd"):
            return window
        needed = 1
    return prompt_token_ids


def uses_fast_detokenizer(tokenizer: TokenizerLike) -> bool:
    """Whether the engine detokenizes with `FastIncrementalDetokenizer`."""
    return isinstance(tokenizer, TokenizersBackend)


class ReasoningEndFinder:
    """Finds where a request's reasoning ends in its streamed output tokens."""

    def __init__(self, reasoner: "ReasoningParser", prompt_token_ids: Sequence[int]):
        from vllm.parser.engine.adapters import ParserEngineReasoningAdapter

        self._reasoner = reasoner
        self._find_reasoning_end = (
            reasoner.find_reasoning_end
            if isinstance(reasoner, ParserEngineReasoningAdapter)
            and reasoner.reasoning_end_token_ids
            else None
        )
        # Legacy parsers check the end against the whole sequence so far.
        self._token_ids = (
            [] if self._find_reasoning_end is not None else list(prompt_token_ids)
        )

    def find_content_start(self, new_token_ids: Sequence[int]) -> int | None:
        """Index in `new_token_ids` of the first content token (possibly
        `len(new_token_ids)`), or None if reasoning has not ended."""
        if self._find_reasoning_end is not None:
            end = self._find_reasoning_end(new_token_ids)
            if end is None or end.offset == len(new_token_ids):
                return None
            # An implicit end token, e.g. a tool-call start, is itself content.
            return end.offset if end.implicit else end.offset + 1
        for i, token_id in enumerate(new_token_ids):
            self._token_ids.append(token_id)
            if self._reasoner.is_reasoning_end_streaming(self._token_ids, (token_id,)):
                return i + 1
        return None


class IncrementalDetokenizer:
    def __init__(self):
        # The request's output token ids, only ever modified in place.
        self.token_ids: list[int] = untracked_list()

    @property
    def output_token_ids(self) -> list[int]:
        return self.token_ids

    def num_output_tokens(self) -> int:
        return len(self.token_ids)

    def update(self, new_token_ids: list[int], stop_terminated: bool) -> str | None:
        self.token_ids.extend(new_token_ids)
        return None

    def get_next_output_text(self, finished: bool, delta: bool) -> str:
        return ""

    def restart_after_prompt(self, prompt_token_ids: list[int]) -> None:
        """Decode the next output tokens as a continuation of this prompt."""

    @classmethod
    def from_new_request(
        cls,
        tokenizer: TokenizerLike | None,
        request: EngineCoreRequest,
        reasoning_parser_cls: type["ReasoningParser"] | None = None,
    ) -> "IncrementalDetokenizer":
        assert request.sampling_params is not None

        if tokenizer is None:
            # No tokenizer => skipping detokenization.
            return IncrementalDetokenizer()

        # Stop strings apply to the response, not the reasoning, so they stay
        # dormant until reasoning ends when the prompt leaves the model in it.
        reasoning_end_finder = None
        if (
            request.sampling_params.stop
            and request.reasoning_ended is False
            and reasoning_parser_cls is not None
        ):
            reasoner = reasoning_parser_cls(
                tokenizer, **(request.reasoning_parser_kwargs or {})
            )
            reasoning_end_finder = ReasoningEndFinder(
                reasoner, request.prompt_token_ids or []
            )

        if uses_fast_detokenizer(tokenizer):
            # Fast tokenizer => use tokenizers library DecodeStream.
            return FastIncrementalDetokenizer(
                tokenizer, request, reasoning_end_finder=reasoning_end_finder
            )

        # Fall back to slow python-based incremental detokenization.
        return SlowIncrementalDetokenizer(
            tokenizer, request, reasoning_end_finder=reasoning_end_finder
        )


class BaseIncrementalDetokenizer(IncrementalDetokenizer, ABC):
    def __init__(
        self,
        request: EngineCoreRequest,
        reasoning_end_finder: ReasoningEndFinder | None = None,
    ):
        super().__init__()

        # Stop strings
        params = request.sampling_params
        assert params is not None
        if params.stop is None:
            self.stop = []
        elif isinstance(params.stop, str):
            self.stop = [params.stop]
        else:
            self.stop = params.stop
        self.min_tokens = params.min_tokens
        self.include_stop_str_in_output = params.include_stop_str_in_output
        self._reasoning_end_finder = reasoning_end_finder
        # Stop strings may only start at or after this output text offset.
        self._stop_search_start = 0

        # Number of chars to hold back when stop strings are to be excluded
        # from streamed output.
        if self.stop and not self.include_stop_str_in_output:
            self.stop_buffer_length = max(len(s) for s in self.stop) - 1
        else:
            self.stop_buffer_length = 0
        self._last_output_text_offset: int = 0

        # Generation data
        self.output_text = ""

    def update(self, new_token_ids: list[int], stop_terminated: bool) -> str | None:
        """Update RequestState for the request_id by:
            1) Detokenize the new token ids incrementally.
            2) Evaluate stop criteria.

        Return matched stop string or None.
        """
        if not new_token_ids:
            # Skip detokenization if no new token ids.
            return None

        if stop_terminated and not self.include_stop_str_in_output:
            # If stop-terminated, exclude last token from detokenization
            # based on include_stop_str_in_output parameter.
            skipped_stop_token_id = new_token_ids[-1]
            new_token_ids = new_token_ids[:-1]
        else:
            skipped_stop_token_id = None

        # 1) Detokenize the new token ids incrementally.
        num_prev_tokens = self.num_output_tokens()
        first_new_token_index = len(self.token_ids)
        # Output text offsets at the boundaries of the new tokens.
        token_offsets = [len(self.output_text)] if self.stop else None
        if len(new_token_ids) == 1:
            new_token_id = new_token_ids[0]
            self.token_ids.append(new_token_id)
            self.output_text += self.decode_next(new_token_id)
            if token_offsets is not None:
                token_offsets.append(len(self.output_text))
        else:
            new_texts = []
            for new_token_id in new_token_ids:
                self.token_ids.append(new_token_id)
                new_text = self.decode_next(new_token_id)
                new_texts.append(new_text)
                if token_offsets is not None:
                    token_offsets.append(token_offsets[-1] + len(new_text))
            self.output_text += "".join(new_texts)

        if skipped_stop_token_id is not None:
            # Cleanup after skipping detokenization.
            self.token_ids.append(skipped_stop_token_id)
            if token_offsets is not None:
                token_offsets.append(len(self.output_text))

        # 2) Evaluate stop strings.
        stop_string = None
        if token_offsets is not None and self._reasoning_end_finder is not None:
            content_start = self._reasoning_end_finder.find_content_start(new_token_ids)
            if content_start is None:
                return None
            self._reasoning_end_finder = None
            self._stop_search_start = token_offsets[content_start]

        if token_offsets is not None and self.num_output_tokens() > self.min_tokens:
            # Support min_tokens, see https://github.com/vllm-project/vllm/pull/22014
            stop_check_offset = max(
                token_offsets[max(self.min_tokens - num_prev_tokens, 0)],
                self._stop_search_start,
            )
            stop = check_stop_strings(
                output_text=self.output_text,
                new_char_count=len(self.output_text) - stop_check_offset,
                stop=self.stop,
                include_in_output=self.include_stop_str_in_output,
                search_start=self._stop_search_start,
            )
            if stop is not None:
                stop_string, truncate_to = stop
                stop_end = len(self.output_text) if truncate_to == -1 else truncate_to
                if not self.include_stop_str_in_output:
                    stop_end += len(stop_string)
                # Drop tokens generated after the one completing the stop string
                # (possible when multiple tokens are appended in one step).
                num_kept = bisect_left(token_offsets, stop_end, lo=1)
                del self.token_ids[first_new_token_index + num_kept :]
                if truncate_to != -1:
                    self.output_text = self.output_text[:truncate_to]

        return stop_string

    @abstractmethod
    def decode_next(self, next_token_id: int) -> str:
        raise NotImplementedError

    def _reset_decode_state(self) -> None:
        raise NotImplementedError

    def _decode_token(self, token_id: int) -> str:
        raise NotImplementedError

    def restart_after_prompt(self, prompt_token_ids: list[int]) -> None:
        # Skip tokens without text, which `DecodeStream` would re-decode at every
        # step. Start the tail at a token that is not inside a character.
        tail: list[int] = []
        for token_id in reversed(prompt_token_ids):
            if text := self._decode_token(token_id):
                tail.append(token_id)
                if (
                    len(tail) >= INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET
                    and "\ufffd" not in text
                ):
                    break

        # Step rather than seed, so output can complete a character cut by the prompt.
        self._reset_decode_state()
        for token_id in reversed(tail):
            self.decode_next(token_id)

    def get_next_output_text(self, finished: bool, delta: bool) -> str:
        """If delta is True, only new text since the last call to
        this method is returned"""
        # We return the full output text if the sequence is finished.
        buffer_length = 0 if finished else self.stop_buffer_length
        if not delta:
            if not buffer_length:
                return self.output_text
            return self.output_text[:-buffer_length]

        length = len(self.output_text) - buffer_length
        last_offset = self._last_output_text_offset
        if last_offset < length:
            self._last_output_text_offset = length
            return self.output_text[last_offset:length]
        return ""


class FastIncrementalDetokenizer(BaseIncrementalDetokenizer):
    def __init__(
        self,
        tokenizer: TokenizersBackend,
        request: EngineCoreRequest,
        reasoning_end_finder: ReasoningEndFinder | None = None,
    ):
        super().__init__(request, reasoning_end_finder)

        sampling_params = request.sampling_params
        assert sampling_params is not None

        self.request_id = request.request_id
        self.skip_special_tokens = sampling_params.skip_special_tokens

        self.tokenizer: Tokenizer = tokenizer._tokenizer

        # Use native prefill to prime the decode stream with the prompt tail.
        # Look up DecodeStream on the module so backend patches (e.g. the
        # fastokens shim that replaces ``tokenizers.decoders.DecodeStream``)
        # are honored regardless of import order.
        self.stream = tokenizers.decoders.DecodeStream(
            ids=get_decode_stream_seed(
                self.tokenizer, request.prompt_token_ids, self.skip_special_tokens
            ),
            skip_special_tokens=self.skip_special_tokens,
        )

        self.spaces_between_special_tokens = (
            sampling_params.skip_special_tokens
            or sampling_params.spaces_between_special_tokens
        )

        if not self.spaces_between_special_tokens:
            # Store dict of added token ids so that we can suppress
            # the spaces between them.
            added_token_ids = getattr(self.tokenizer, "added_token_ids", None)
            if added_token_ids is None:
                self.tokenizer.added_token_ids = added_token_ids = {
                    tid: tok.content
                    for tid, tok in self.tokenizer.get_added_tokens_decoder().items()
                }

            if added_token_ids:
                self.last_special = False
                self.added_token_ids = added_token_ids
            else:
                # No added tokens.
                self.spaces_between_special_tokens = True

    def decode_next(self, next_token_id: int) -> str:
        token = self._protected_step(next_token_id)

        if not self.spaces_between_special_tokens:
            special_token = self.added_token_ids.get(next_token_id)
            is_special = special_token is not None
            if is_special and self.last_special:
                # Return raw token string without any prefixed spaces.
                token = special_token
            self.last_special = is_special

        return token or ""

    def _reset_decode_state(self) -> None:
        self.stream = tokenizers.decoders.DecodeStream(
            skip_special_tokens=self.skip_special_tokens
        )

    def _decode_token(self, token_id: int) -> str:
        return self.tokenizer.decode(
            [token_id], skip_special_tokens=self.skip_special_tokens
        )

    def _protected_step(self, next_token_id: int) -> str | None:
        try:
            token = self.stream.step(self.tokenizer, next_token_id)
        except (OverflowError, TypeError):
            # Handle rare observed overflow, still to be diagnosed.
            # See https://github.com/vllm-project/vllm/issues/21951.
            logger.exception("Encountered invalid token id: %r", next_token_id)
            token = None
        except Exception as e:
            if not str(e).startswith(INVALID_PREFIX_ERR_MSG):
                raise e
            # Recover from edge case where tokenizer can produce non-monotonic,
            # invalid UTF-8 output, which breaks the internal state of
            # tokenizers' DecodeStream.
            # See https://github.com/vllm-project/vllm/issues/17448.
            logger.warning(
                "Encountered invalid prefix detokenization error"
                " for request %s, resetting decode stream.",
                self.request_id,
            )
            self._reset_decode_state()
            token = self.stream.step(self.tokenizer, next_token_id)
        return token


class SlowIncrementalDetokenizer(BaseIncrementalDetokenizer):
    def __init__(
        self,
        tokenizer: TokenizerLike,
        request: EngineCoreRequest,
        reasoning_end_finder: ReasoningEndFinder | None = None,
    ):
        super().__init__(request, reasoning_end_finder)

        self.tokenizer = tokenizer
        params = request.sampling_params
        assert params is not None

        self.prompt_len = length_from_prompt_token_ids_or_embeds(
            request.prompt_token_ids, request.prompt_embeds
        )

        # Metadata for incremental detokenization.
        if request.prompt_token_ids is not None:
            self.tokens, self.prefix_offset, self.read_offset = (
                convert_prompt_ids_to_tokens(
                    tokenizer=tokenizer,
                    prompt_ids=request.prompt_token_ids,
                    skip_special_tokens=params.skip_special_tokens,
                )
            )
        else:
            # Prompt embedding requests cannot be detokenized, in general.
            self.tokens = [""] * self.prompt_len
            self.prefix_offset = 0
            self.read_offset = 0
        # Grows by one string per output token, in place.
        gc_untrack(self.tokens)

        self.token_ids.extend(request.prompt_token_ids or [0] * self.prompt_len)

        self.skip_special_tokens = params.skip_special_tokens
        self.spaces_between_special_tokens = params.spaces_between_special_tokens

    @property
    def output_token_ids(self) -> list[int]:
        if self.prompt_len:
            return self.token_ids[self.prompt_len :]
        return self.token_ids

    def num_output_tokens(self) -> int:
        return len(self.token_ids) - self.prompt_len

    def decode_next(self, next_token_id: int) -> str:
        new_tokens, decoded_text, prefix_offset, read_offset = detokenize_incrementally(
            tokenizer=self.tokenizer,
            # Given prev_tokens, only the last id (the new token) is read.
            all_input_ids=[next_token_id],
            prev_tokens=self.tokens,
            prefix_offset=self.prefix_offset,
            read_offset=self.read_offset,
            skip_special_tokens=self.skip_special_tokens,
            spaces_between_special_tokens=self.spaces_between_special_tokens,
        )

        self.tokens.extend(new_tokens)
        self.prefix_offset = prefix_offset
        self.read_offset = read_offset

        return decoded_text

    def _reset_decode_state(self) -> None:
        self.tokens = untracked_list()
        self.prefix_offset = 0
        self.read_offset = 0

    def _decode_token(self, token_id: int) -> str:
        if not 0 <= token_id < len(self.tokenizer):
            return ""
        return self.tokenizer.decode(
            [token_id], skip_special_tokens=self.skip_special_tokens
        )


def check_stop_strings(
    output_text: str,
    new_char_count: int,
    stop: list[str],
    include_in_output: bool,
    search_start: int = 0,
) -> tuple[str, int] | None:
    """Check if any stop strings are matched and truncate sequence
    output text accordingly.

    Returns tuple (stop_string, offset) if matched or else None.

    Where stop_string is the matched stop string and offset is the
    length to which output_text should be truncated, or -1 for no
    truncation.

    When several stop strings match within the newly generated text (for
    example when speculative decoding appends multiple tokens in a single
    step), the stop string that completes earliest in the text is selected,
    so the result matches appending one token at a time. Ties are broken by
    stop-list order. Matches must start at or after `search_start`.
    """
    if not new_char_count or not stop:
        return None

    best_stop_str: str | None = None
    best_stop_index = 0
    best_end = sys.maxsize
    for stop_str in stop:
        stop_string_len = len(stop_str)
        # Avoid searching already-searched text.
        stop_index = output_text.find(
            stop_str,
            max(
                len(output_text) + 1 - new_char_count - stop_string_len,
                search_start,
            ),
        )
        if stop_index == -1:
            continue

        # Prefer the stop string that completes earliest in the text.
        end = stop_index + stop_string_len
        if end < best_end:
            best_stop_str = stop_str
            best_stop_index = stop_index
            best_end = end

    if best_stop_str is None:
        return None

    if include_in_output:
        # Truncate to end of stop string.
        if best_end >= len(output_text):
            # No truncation required.
            return best_stop_str, -1
        return best_stop_str, best_end

    # Truncate the output text to the beginning of the stop string.
    return best_stop_str, best_stop_index
