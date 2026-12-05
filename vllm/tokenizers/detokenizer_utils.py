# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import json
import os

from vllm.tokenizers import TokenizerLike


def _replace_none_with_empty(tokens: list[str | None]):
    for i, token in enumerate(tokens):
        if token is None:
            tokens[i] = ""


def _convert_tokens_to_string_with_added_encoders(
    tokenizer: TokenizerLike,
    output_tokens: list[str],
    skip_special_tokens: bool,
    spaces_between_special_tokens: bool,
) -> str:
    # Adapted from
    # https://github.com/huggingface/transformers/blob/v4.28.0/src/transformers/tokenization_utils.py#L921
    # NOTE(woosuk): The following code is slow because it runs a for loop over
    # the output_tokens. In Python, running a for loop over a list can be slow
    # even when the loop body is very simple.
    # Performance improvements: avoid repeated attribute and function lookups;
    # localize frequently used objects;

    sub_texts: list[str] = []
    current_sub_text: list[str] = []
    convert_tokens_to_string = tokenizer.convert_tokens_to_string
    added_vocab_set = set(tokenizer.get_added_vocab())
    all_special_tokens = (
        set(tokenizer.all_special_tokens) if skip_special_tokens else ()
    )

    for token in output_tokens:
        # Use precomputed set for skip-special check
        if token in all_special_tokens:
            continue
        if token in added_vocab_set:
            if current_sub_text:
                sub_texts.append(convert_tokens_to_string(current_sub_text))
                current_sub_text.clear()
            sub_texts.append(token)
        else:
            current_sub_text.append(token)
    if current_sub_text:
        sub_texts.append(convert_tokens_to_string(current_sub_text))
    if spaces_between_special_tokens:
        return " ".join(sub_texts)
    return "".join(sub_texts)


# 5 is an arbitrary value that should work for all
# tokenizers (bigger = more conservative).
INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET = 5


_CACHED_MARKER_KEY = "_vllm_space_marker_cache"
_NOT_CACHED = "__not_computed__"


# Decoder steps that keep spaces as they are.
_SPACE_KEEPING_DECODER_STEPS = ("ByteFallback", "Fuse")


def _decoder_strips_marker(config: dict, marker: str) -> bool:
    """Whether decode() turns the marker into a space and strips the first one.

    A Prepend normalizer only describes encoding, so the decoder must undo it.
    Only one layout is accepted, the one Llama-style tokenizer.json files
    use: Replace(marker -> " "), then only steps that keep spaces, then
    Strip(" ") at the start. Any other step could add or remove the space.
    """
    decoder = config.get("decoder") or {}
    steps = decoder.get("decoders", [decoder])
    if len(steps) < 2:
        return False
    first, *middle, last = steps
    return (
        first.get("type") == "Replace"
        and (first.get("pattern") or {}).get("String") == marker
        and first.get("content") == " "
        and all(step.get("type") in _SPACE_KEEPING_DECODER_STEPS for step in middle)
        and last.get("type") == "Strip"
        and last.get("content") == " "
        and last.get("start", 0) >= 1
    )


def get_leading_space_marker(tokenizer: TokenizerLike) -> str | None:
    """Read the space marker from the tokenizer's config.

    SentencePiece-based tokenizers (Llama, Mistral, T5) have a replacement
    character whose leading instance gets stripped by decode(). Newer
    tokenizer.json files declare it in a Metaspace pre_tokenizer; older
    Llama-style ones in a Prepend normalizer, whose decoder turns it back
    into a space and strips the first one. ByteLevel (GPT-2),
    BertPreTokenizer (BERT), and others do not have this issue.

    Returns the marker character, or None if decode() is safe for single
    tokens.
    """
    cached = getattr(tokenizer, _CACHED_MARKER_KEY, _NOT_CACHED)
    if cached is not _NOT_CACHED:
        return cached  # type: ignore[return-value]

    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        result = None
    else:
        result = None
        try:
            config = json.loads(backend.to_str())
        except Exception:
            pass
        else:
            pre = config.get("pre_tokenizer") or {}
            pre_type = pre.get("type")
            if pre_type == "Metaspace":
                result = pre.get("replacement", "▁")
            elif pre_type == "Sequence":
                for sub in pre.get("pretokenizers", []):
                    if sub.get("type") == "Metaspace":
                        result = sub.get("replacement", "▁")
                        break
            if result is None:
                norm = config.get("normalizer") or {}
                for sub in norm.get("normalizers", [norm]):
                    if sub.get("type") == "Prepend":
                        marker = sub.get("prepend")
                        if marker and _decoder_strips_marker(config, marker):
                            result = marker
                        break

    setattr(tokenizer, _CACHED_MARKER_KEY, result)
    return result


def _restore_leading_spaces(raw_token: str, token_str: str, marker: str) -> str:
    """Restore leading spaces that decode() stripped from a raw vocab piece."""
    num_markers = 0
    for ch in raw_token:
        if ch != marker:
            break
        num_markers += 1
    if num_markers == 0:
        return token_str
    existing = len(token_str) - len(token_str.lstrip(" "))
    missing = num_markers - existing
    return " " * missing + token_str if missing > 0 else token_str


def convert_prompt_ids_to_tokens(
    tokenizer: TokenizerLike,
    prompt_ids: list[int],
    skip_special_tokens: bool = False,
) -> tuple[list[str], int, int]:
    """Converts the prompt ids to tokens and returns the tokens and offsets
    for incremental detokenization.

    Note that not all tokens are converted to strings. Only the tokens that
    are necessary for incremental detokenization are converted to strings.
    """
    # We do not need to convert the whole prompt to tokens.
    # Offset a little more in case we have special tokens.
    new_tokens = tokenizer.convert_ids_to_tokens(
        prompt_ids[-INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET - 2 :],
        skip_special_tokens=skip_special_tokens,
    )
    read_offset = len(new_tokens)
    prefix_offset = max(read_offset - INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET, 0)
    # This is required to guard against out-of-vocab prompt token ids
    _replace_none_with_empty(new_tokens)  # type: ignore[arg-type]
    return new_tokens, prefix_offset, read_offset


def convert_ids_list_to_tokens(
    tokenizer: TokenizerLike,
    token_ids: list[int],
) -> list[str]:
    """Detokenize the input ids individually.

    Uses decode() for human-readable output, then checks the raw vocab
    piece via convert_ids_to_tokens() to restore any leading spaces that
    decode() stripped (SentencePiece add_dummy_prefix inverse).

    Args:
      tokenizer: tokenizer used by model under test
      token_ids: convert these tokens (Python list form)

    Returns:
      Python list of token string representations

    """
    if not token_ids:
        return []
    marker = get_leading_space_marker(tokenizer)
    if marker is None:
        return [tokenizer.decode([tid]) or "" for tid in token_ids]
    raw_tokens = tokenizer.convert_ids_to_tokens(token_ids)
    tokens = []
    for tid, raw in zip(token_ids, raw_tokens):
        token_str = tokenizer.decode([tid]) or ""
        # An id outside the tokenizer's vocabulary has no raw piece.
        if raw is not None:
            token_str = _restore_leading_spaces(raw, token_str, marker)
        tokens.append(token_str)
    return tokens


# Based on
# https://github.com/huggingface/text-generation-inference/blob/v0.9.4/server/text_generation_server/models/model.py#L62C9-L62C15
# under Apache 2.0 license
def detokenize_incrementally(
    tokenizer: TokenizerLike,
    all_input_ids: list[int],
    prev_tokens: list[str] | None,
    prefix_offset: int,
    read_offset: int,
    skip_special_tokens: bool = False,
    spaces_between_special_tokens: bool = True,
) -> tuple[list[str], str, int, int]:
    """Detokenizes the input ids incrementally and returns the new tokens
    and the new text.

    If `prev_tokens` is None, this function will convert the input ids to
    tokens and return the tokens and the new text. Otherwise, it will return the
    new tokens and the new text.

    This function will also return the new prefix offset and the new read
    offset to be used in the next iteration.

    The offsets are necessary to defeat cleanup algorithms in the decode which
    decide to add a space or not depending on the surrounding ids.

    Args:
        tokenizer: The tokenizer to use.
        all_input_ids: The input ids. The last id is the new token id.
        prev_tokens: The previous tokens. If None, this function will convert
            the input ids to tokens and return the tokens and the new text.
        prefix_offset: The prefix offset.
        read_offset: The read offset.
        skip_special_tokens: Whether to skip special tokens.
        spaces_between_special_tokens: Whether to add spaces between special
            tokens.

    """
    new_token_id = all_input_ids[-1]
    # This is the first iteration for this sequence
    is_first_iter = prev_tokens is None
    if is_first_iter:
        (prev_tokens, prefix_offset, read_offset) = convert_prompt_ids_to_tokens(
            tokenizer, all_input_ids[:-1], skip_special_tokens=skip_special_tokens
        )
    assert prev_tokens is not None

    # If the new token id is out of bounds, return an empty string.
    if 0 <= new_token_id < len(tokenizer):
        # Put new_token_id in a list so skip_special_tokens is respected
        new_tokens = tokenizer.convert_ids_to_tokens(
            [new_token_id], skip_special_tokens=skip_special_tokens
        )
        if isinstance(new_tokens, str):
            new_tokens = [new_tokens]
        else:
            # This is required to guard against out-of-vocab prompt token ids
            # (for example when using dummy weights)
            _replace_none_with_empty(new_tokens)  # type: ignore[arg-type]
    else:
        new_tokens = [""]
    output_token_count = len(prev_tokens) + len(new_tokens)
    window_start = (
        0 if is_first_iter else min(prefix_offset, read_offset, len(prev_tokens))
    )
    output_tokens = (
        prev_tokens[window_start:] if window_start else prev_tokens
    ) + new_tokens

    # If this is the first iteration, return all tokens.
    if is_first_iter:
        new_tokens = output_tokens

    # The prefix text is necessary only to defeat cleanup algorithms in
    # the decode which decide to add a space or not depending on the
    # surrounding ids.
    if tokenizer.is_fast or not tokenizer.get_added_vocab():
        prefix_text = tokenizer.convert_tokens_to_string(
            output_tokens[prefix_offset - window_start : read_offset - window_start]
        )
        new_text = tokenizer.convert_tokens_to_string(
            output_tokens[prefix_offset - window_start :]
        )
    else:
        prefix_text = _convert_tokens_to_string_with_added_encoders(
            tokenizer,
            output_tokens[prefix_offset - window_start : read_offset - window_start],
            skip_special_tokens=skip_special_tokens,
            spaces_between_special_tokens=spaces_between_special_tokens,
        )
        new_text = _convert_tokens_to_string_with_added_encoders(
            tokenizer,
            output_tokens[prefix_offset - window_start :],
            skip_special_tokens=skip_special_tokens,
            spaces_between_special_tokens=spaces_between_special_tokens,
        )

    # A prefix ending mid-character (e.g. a token-id prompt) decodes to a
    # trailing U+FFFD run that new_text replaces with the completed character.
    straddles = prefix_text.endswith("�") and not new_text.startswith(prefix_text)
    prefix_len = (
        _straddled_prefix_len(prefix_text, new_text) if straddles else len(prefix_text)
    )

    if len(new_text) <= prefix_len or new_text.endswith("�"):
        # utf-8 char at the end means it's a potential unfinished byte sequence
        # from byte fallback tokenization.
        # If it's in the middle, it's probably a real invalid id generated
        # by the model
        return new_tokens, "", prefix_offset, read_offset

    new_text = new_text[prefix_len:]
    # read_offset is mid-character, so keep the next window starting before it.
    next_prefix_offset = prefix_offset if straddles else read_offset
    return new_tokens, new_text, next_prefix_offset, output_token_count


def _straddled_prefix_len(prefix_text: str, new_text: str) -> int:
    """Return the length of the part of `new_text` that `prefix_text` covers
    when `prefix_text` ends in the bytes of an incomplete character.

    Byte-level BPE renders an incomplete sequence as a single U+FFFD, but
    byte-fallback decoders (SentencePiece `<0xNN>` tokens) render every byte
    of a run that fails to decode as its own U+FFFD. Counting the trailing
    U+FFFD run as bytes handles both. The character those bytes start is
    skipped, as when it straddles a byte-level token boundary.
    """
    start = min(
        len(os.path.commonprefix((prefix_text, new_text))),
        len(prefix_text.rstrip("�")),
    )
    dangling_bytes = len(prefix_text) - start
    for end, char in enumerate(new_text[start:], start + 1):
        dangling_bytes -= 1 if char == "�" else len(char.encode())
        if dangling_bytes <= 0:
            return end
    return len(new_text)
