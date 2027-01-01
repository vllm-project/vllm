# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import codecs
import sys
from abc import ABC, abstractmethod
from bisect import bisect_left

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


def uses_tekken_detokenizer(tokenizer: TokenizerLike) -> bool:
    """Whether the engine detokenizes with `TekkenIncrementalDetokenizer`."""
    return getattr(tokenizer, "is_tekken", False) is True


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
    ) -> "IncrementalDetokenizer":
        assert request.sampling_params is not None

        if tokenizer is None:
            # No tokenizer => skipping detokenization.
            return IncrementalDetokenizer()

        if uses_fast_detokenizer(tokenizer):
            # Fast tokenizer => use tokenizers library DecodeStream.
            return FastIncrementalDetokenizer(tokenizer, request)

        if uses_tekken_detokenizer(tokenizer):
            # Tekken tokens are raw UTF-8 bytes => no window re-decode needed.
            return TekkenIncrementalDetokenizer(tokenizer, request)

        # Fall back to slow python-based incremental detokenization.
        return SlowIncrementalDetokenizer(tokenizer, request)


class BaseIncrementalDetokenizer(IncrementalDetokenizer, ABC):
    def __init__(self, request: EngineCoreRequest):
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
        if token_offsets is not None and self.num_output_tokens() > self.min_tokens:
            # Support min_tokens, see https://github.com/vllm-project/vllm/pull/22014
            stop_check_offset = token_offsets[max(self.min_tokens - num_prev_tokens, 0)]
            stop = check_stop_strings(
                output_text=self.output_text,
                new_char_count=len(self.output_text) - stop_check_offset,
                stop=self.stop,
                include_in_output=self.include_stop_str_in_output,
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
    def __init__(self, tokenizer: TokenizersBackend, request: EngineCoreRequest):
        super().__init__(request)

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
    def __init__(self, tokenizer: TokenizerLike, request: EngineCoreRequest):
        super().__init__(request)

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


# A UTF-8 character spans at most 4 bytes and every Tekken token carries at
# least one byte, so the prompt's last 8 tokens always contain the start of
# any character the prompt ends inside of.
_TEKKEN_PROMPT_SEED_TOKENS = 8


def _tekken_kept_special_ids(tokenizer) -> frozenset[int]:
    """Special token ids that `convert_ids_to_tokens` keeps when skipping.

    Mirrors `MistralTokenizer.convert_ids_to_tokens`: tool-call and reasoning
    markers stay in the output so that they can be parsed downstream.
    """
    from mistral_common.tokens.tokenizers.base import SpecialTokens

    tekken = tokenizer.tokenizer
    kept: set[int] = {tekken.get_special_token(SpecialTokens.tool_calls)}
    for name in (
        SpecialTokens.args,
        SpecialTokens.begin_think,
        SpecialTokens.end_think,
    ):
        if tekken.is_special(name):
            kept.add(tekken.get_special_token(name))
    return frozenset(kept)


class TekkenIncrementalDetokenizer(BaseIncrementalDetokenizer):
    """Incremental detokenizer for Mistral Tekken tokenizers.

    Every Tekken token is a raw UTF-8 byte string, so the streamed text is
    the UTF-8 decoding of the concatenated bytes. Feeding each token's bytes
    to an incremental UTF-8 decoder avoids re-decoding a window of previous
    tokens on every step, which the slow path does to support tokenizers
    whose decoding depends on the surrounding tokens.

    A prompt that ends inside a multi-byte character (for example a prompt
    sent as token ids that was truncated mid-emoji) is handled as well: the
    decoder is primed with the prompt tail, so the character is emitted once
    the generated tokens complete it.
    """

    def __init__(self, tokenizer: TokenizerLike, request: EngineCoreRequest):
        super().__init__(request)

        assert getattr(tokenizer, "is_tekken", False), type(tokenizer)
        self.tokenizer = tokenizer
        params = request.sampling_params
        assert params is not None

        self.prompt_len = length_from_prompt_token_ids_or_embeds(
            request.prompt_token_ids, request.prompt_embeds
        )
        self.skip_special_tokens = params.skip_special_tokens

        # mistral_common is an optional dependency; only a Tekken tokenizer
        # reaches this class, and that already required it to load.
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

        self._vocab_size = len(tokenizer)
        self._special_ids = frozenset(tokenizer.all_special_ids)
        self._kept_special_ids = _tekken_kept_special_ids(tokenizer)
        self._id_to_byte_piece = tokenizer.tokenizer.id_to_byte_piece
        self._keep_special = SpecialTokenPolicy.KEEP

        # Prime the decoder with the prompt tail so that a prompt ending in
        # the middle of a character still decodes correctly.
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        if request.prompt_token_ids:
            tail = request.prompt_token_ids[-_TEKKEN_PROMPT_SEED_TOKENS:]
            self._decoder.decode(b"".join(map(self._token_bytes, tail)))

        self.token_ids.extend(request.prompt_token_ids or [0] * self.prompt_len)

    def _token_bytes(self, token_id: int) -> bytes:
        """The bytes a token contributes to the stream (empty if skipped)."""
        if token_id in self._special_ids:
            if self.skip_special_tokens and token_id not in self._kept_special_ids:
                return b""
            return self._id_to_byte_piece(token_id, self._keep_special)
        if 0 <= token_id < self._vocab_size:
            return self._id_to_byte_piece(token_id)
        # Out-of-vocabulary id (for example with dummy weights).
        return b""

    @property
    def output_token_ids(self) -> list[int]:
        if self.prompt_len:
            return self.token_ids[self.prompt_len :]
        return self.token_ids

    def num_output_tokens(self) -> int:
        return len(self.token_ids) - self.prompt_len

    def decode_next(self, next_token_id: int) -> str:
        piece = self._token_bytes(next_token_id)
        if not piece:
            return ""
        return self._decoder.decode(piece)


def check_stop_strings(
    output_text: str,
    new_char_count: int,
    stop: list[str],
    include_in_output: bool,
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
    stop-list order.
    """
    if not new_char_count or not stop:
        return None

    best_stop_str: str | None = None
    best_stop_index = 0
    best_end = sys.maxsize
    for stop_str in stop:
        stop_string_len = len(stop_str)
        # Avoid searching already-searched text.
        stop_index = output_text.find(stop_str, 1 - new_char_count - stop_string_len)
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
