# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import string
import unicodedata
from collections.abc import Iterable
from itertools import groupby
from typing import Any, cast

import regex as re
import torch

from vllm import PromptType, TextPrompt
from vllm.config import ModelConfig
from vllm.exceptions import VLLMValidationError
from vllm.inputs import MultiModalDataDict, MultiModalUUIDDict
from vllm.renderers.chat_utils import (
    BaseMultiModalItemTracker,
    ChatCompletionContentPartParam,
    ChatCompletionContentPartTextParam,
    ChatTemplateContentFormat,
    ConversationMessage,
    MultiModalItemTracker,
    parse_chat_message_content_parts,
)
from vllm.utils.mistral import is_mistral_tokenizer

from .types import (
    ScoreContentPartParam,
    ScoreData,
    ScoreInput,
    ScoringData,
)


def get_num_special_tokens_for_pair(tokenizer) -> int:
    """Get number of special tokens added for a text pair encoding."""
    method = getattr(tokenizer, "num_special_tokens_to_add", None)
    if method is not None:
        try:
            return method(pair=True)
        except TypeError:
            pass
    # Fallback: compute by tokenizing empty strings
    empty_encoding = tokenizer("", text_pair="", add_special_tokens=True)
    return len(empty_encoding["input_ids"])


def truncate_text_to_tokens(
    text: str,
    tokenizer,
    max_tokens: int,
) -> str:
    """Truncate text to a maximum number of content tokens."""
    return _truncate_text_to_tokens(text, tokenizer, max_tokens)[0]


_NON_WHITESPACE_RE = re.compile(r"\S+")
# Bounded right-to-left rescue window for non-monotonic slow-tokenizer spans.
_FALLBACK_SCAN_LIMIT = 32


def _normalize_for_alignment(text: str) -> str:
    if text.isascii():
        return "".join(text.lower().split())
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text).casefold() if not ch.isspace()
    )


def _is_skippable_punctuation(ch: str) -> bool:
    return ch in string.punctuation or unicodedata.category(ch).startswith("P")


def _align_decoded_prefix(text: str, prefix: str) -> int | None:
    """Map a decoded prefix back to an end index in `text`, tolerating
    whitespace folding, case folding, NFKD normalization, and stripped
    punctuation."""
    if not prefix:
        return None
    if text.startswith(prefix):
        return len(prefix)

    target = _normalize_for_alignment(prefix)
    if not target:
        return None

    pos = 0
    target_len = len(target)
    for idx, ch in enumerate(text):
        if ch.isspace():
            continue
        norm = ch.lower() if ch.isascii() else _normalize_for_alignment(ch)
        if not norm:
            continue
        if target.startswith(norm, pos):
            pos += len(norm)
            if pos == target_len:
                return idx + 1
        elif _is_skippable_punctuation(ch):
            continue
        else:
            return None

    return None


def _trim_zero_token_trailing_whitespace(
    text: str,
    token_ids: list[int],
    tokenizer,
) -> tuple[str, int]:
    """Drop trailing whitespace only when doing so preserves the exact token
    IDs, matching `offset_mapping` cut points without silently altering merged
    whitespace tokens."""
    trimmed = text.rstrip()
    if len(trimmed) < len(text):
        trimmed_ids = tokenizer.encode(trimmed, add_special_tokens=False)
        if trimmed_ids == token_ids:
            return trimmed, len(trimmed_ids)
    return text, len(token_ids)


def _truncate_text_without_offsets(
    text: str,
    tokenizer,
    max_tokens: int,
) -> tuple[str, int]:
    """Truncate text without `offset_mapping`, returning `(prefix, num_tokens)`.

    Always returns an exact prefix of `text` whose `encode` length is
    `<= max_tokens`, preserving token IDs when trimming trailing whitespace, in
    `O(log len(text))` `encode` calls (avoiding linear `O(N)` rescans on long
    unspaced strings). Verified matches to `token_ids[:max_tokens]` are
    preferred over longer character slices that retokenize differently.

    The bounded fallback (`_FALLBACK_SCAN_LIMIT`) is best-effort for arbitrary
    non-monotonic slow tokenizers: if decoded-prefix alignment misses and a
    shorter over-budget probe already starts with `token_ids[:max_tokens]`
    before a longer non-monotonic merge outside the bounded scan window, this
    helper may underfill the token budget (returning as little as `("", 0)` in
    pathological cases) rather than falling back to an `O(N)` scan.
    """
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    num_tokens = len(token_ids)
    if num_tokens <= max_tokens:
        return text, num_tokens

    target_ids = token_ids[:max_tokens]
    low = 0
    high = len(text)
    exact_match: tuple[int, list[int]] | None = None
    best_fit: tuple[int, list[int]] = (0, [])

    # First align the decoded prefix back to `text` (handling exact matches as
    # well as whitespace/case/NFKD folding from slow tokenizers like SigLIP and
    # ESM) so most inputs land on the exact cut in O(1) encodes. Only early-
    # return on a verified `target_ids` match and only advance `low` on a true
    # prefix of `target_ids`, so a divergent slice never hides an earlier exact
    # match. On a miss (`len(guess_ids) > max_tokens`), do not narrow `high`:
    # token counts can be non-monotonic when a partial word splits into more
    # tokens than the full word.
    prefix = tokenizer.decode(target_ids, skip_special_tokens=True)
    guess = _align_decoded_prefix(text, prefix)
    if guess is not None and 0 < guess < high:
        guess_ids = tokenizer.encode(text[:guess], add_special_tokens=False)
        if guess_ids == target_ids:
            return _trim_zero_token_trailing_whitespace(
                text[:guess], guess_ids, tokenizer
            )
        if len(guess_ids) <= max_tokens:
            best_fit = (guess, guess_ids)
            if (
                len(guess_ids) < max_tokens
                and guess_ids == target_ids[: len(guess_ids)]
            ):
                low = guess

    # Binary search over word-end boundaries before character-level refinement
    # so mid-word token spikes (e.g. `"   breakf"` taking 2 tokens while
    # `"   breakfast"` takes 1) do not shrink `high` past a valid whole-word cut.
    # Only advance `low` on true prefixes of `target_ids` and only narrow `high`
    # once `target_ids` has already been passed; divergent word boundaries are
    # recorded in `best_fit` (if they fit) without discarding earlier exact cuts.
    word_ends = [
        m.end()
        for m in _NON_WHITESPACE_RE.finditer(text, low, high)
        if low < m.end() < high
    ]
    if word_ends:
        w_low = -1
        w_high = len(word_ends)
        while w_low + 1 < w_high:
            w_mid = (w_low + w_high) // 2
            pos = word_ends[w_mid]
            pos_ids = tokenizer.encode(text[:pos], add_special_tokens=False)
            if pos_ids == target_ids:
                return _trim_zero_token_trailing_whitespace(
                    text[:pos], pos_ids, tokenizer
                )
            if len(pos_ids) < max_tokens and pos_ids == target_ids[: len(pos_ids)]:
                if pos > best_fit[0]:
                    best_fit = (pos, pos_ids)
                w_low = w_mid
                low = pos
            elif len(pos_ids) > max_tokens and pos_ids[:max_tokens] == target_ids:
                w_high = w_mid
                high = pos
            else:
                if len(pos_ids) <= max_tokens and pos > best_fit[0]:
                    best_fit = (pos, pos_ids)
                w_high = w_mid

    # Refine within the remaining span `[low, high)`. Only advance `low` on
    # true prefixes of `target_ids` and only narrow `search_high` when
    # `text[:mid]` has already reproduced `target_ids`; divergent probes record
    # into `best_fit` (when `<= max_tokens`) without discarding earlier cuts.
    span_high = high
    search_low = low
    search_high = span_high
    while search_low + 1 < search_high:
        mid = (search_low + search_high) // 2
        mid_ids = tokenizer.encode(text[:mid], add_special_tokens=False)
        if mid_ids == target_ids:
            exact_match = (mid, mid_ids)
            break
        if len(mid_ids) < max_tokens and mid_ids == target_ids[: len(mid_ids)]:
            if mid > best_fit[0]:
                best_fit = (mid, mid_ids)
            low = mid
            search_low = mid
        elif len(mid_ids) > max_tokens and mid_ids[:max_tokens] == target_ids:
            search_high = mid
        else:
            if len(mid_ids) <= max_tokens and mid > best_fit[0]:
                best_fit = (mid, mid_ids)
            search_low = mid

    if exact_match is None and low + 1 < span_high:
        # Target-prefix search did not land directly on `target_ids` (e.g.
        # boundary re-segmentation or a divergent slice that retokenized into
        # fewer tokens). Narrow if needed and scan a bounded window right-to-
        # left so an earlier exact `target_ids` match is preferred over a
        # longer divergent slice, while staying O(log N). Longer merges beyond
        # `_FALLBACK_SCAN_LIMIT` intentionally underfill rather than scanning
        # linearly.
        scan_low = low
        if search_low - low > _FALLBACK_SCAN_LIMIT:
            scan_high = search_low
            while scan_high - scan_low > _FALLBACK_SCAN_LIMIT:
                mid = (scan_low + scan_high) // 2
                mid_ids = tokenizer.encode(text[:mid], add_special_tokens=False)
                if mid_ids == target_ids:
                    exact_match = (mid, mid_ids)
                    break
                if len(mid_ids) <= max_tokens:
                    if mid > best_fit[0]:
                        best_fit = (mid, mid_ids)
                    scan_low = mid
                else:
                    scan_high = mid
        else:
            scan_high = min(span_high, low + _FALLBACK_SCAN_LIMIT + 1)

        if exact_match is None:
            for pos in range(scan_high - 1, scan_low, -1):
                pos_ids = tokenizer.encode(text[:pos], add_special_tokens=False)
                if pos_ids == target_ids:
                    exact_match = (pos, pos_ids)
                    break
                if len(pos_ids) <= max_tokens and pos > best_fit[0]:
                    best_fit = (pos, pos_ids)

    cut, cut_ids = exact_match if exact_match is not None else best_fit
    return _trim_zero_token_trailing_whitespace(text[:cut], cut_ids, tokenizer)


def _truncate_text_to_tokens(
    text: str,
    tokenizer,
    max_tokens: int,
) -> tuple[str, int]:
    """Return truncated text and its validated content-token count.

    Uses `offset_mapping` to slice the original text at the exact character
    boundary, avoiding lossy encode→decode round-trips that can shift
    the token count due to BPE merge boundary changes. `MistralTokenizer` has
    no `offset_mapping`, so its boundary comes from the decoded token prefix;
    slow HF tokenizers (`not tokenizer.is_fast`) use
    `_truncate_text_without_offsets`. The token count of the sliced text is
    re-checked either way.
    """
    if max_tokens <= 0:
        return "", 0

    is_mistral = is_mistral_tokenizer(tokenizer)
    if not is_mistral and not getattr(tokenizer, "is_fast", False):
        return _truncate_text_without_offsets(text, tokenizer, max_tokens)
    while text:
        if is_mistral:
            token_ids = tokenizer.encode(text, add_special_tokens=False)
            num_tokens = len(token_ids)
            if num_tokens <= max_tokens:
                return text, num_tokens

            # Unless special tokens are skipped, SentencePiece pieces such as
            # "▁" and "<0x0A>" are decoded verbatim.
            prefix = tokenizer.decode(token_ids[:max_tokens], skip_special_tokens=True)
            char_end = len(prefix)
        else:
            encoding = tokenizer(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            offsets = encoding["offset_mapping"]
            num_tokens = len(encoding["input_ids"])
            if num_tokens <= max_tokens:
                return text, num_tokens

            char_end = min(offsets[max_tokens - 1][1], offsets[max_tokens][0])

        if char_end >= len(text):
            char_end = len(text) - 1
        text = text[:char_end]

    return "", 0


def compute_maxsim_score(q_emb: torch.Tensor, d_emb: torch.Tensor) -> torch.Tensor:
    """Compute ColBERT MaxSim score.

    Args:
        q_emb: Query token embeddings [query_len, dim]
        d_emb: Document token embeddings [doc_len, dim]

    Returns:
        MaxSim score (sum over query tokens of max similarity to any doc token)

    """
    # compute in float32 for numerical stability
    # [query_len, doc_len]
    token_scores = torch.matmul(q_emb.float(), d_emb.float().T)
    # Max over document tokens, sum over query tokens
    return token_scores.amax(dim=-1).sum()


def _validate_mm_score_input(
    data: list[ScoreInput],
    is_multimodal_model: bool,
    architecture: str,
) -> list[ScoreData]:
    out: list[ScoreData] = []
    for d in data:
        if isinstance(d, str):
            out.append(d)
        else:
            if not is_multimodal_model:
                raise VLLMValidationError(
                    f"MultiModalParam is not supported for {architecture}"
                )
            content = cast(list[ScoreContentPartParam], d.get("content", []))
            out.append(content)
    return out


def _validate_score_input_lens(
    data_1: list[ScoreData],
    data_2: list[ScoreData],
):
    len_1 = len(data_1)
    len_2 = len(data_2)

    if len_1 > 1 and len_1 != len_2:
        raise VLLMValidationError("Input lengths must be either 1:1, 1:N or N:N")
    if len_1 == 0:
        raise VLLMValidationError("At least one text element must be given")
    if len_2 == 0:
        raise VLLMValidationError("At least one text_pair element must be given")


def validate_score_input(
    data_1: ScoreInput | list[ScoreInput],
    data_2: ScoreInput | list[ScoreInput],
    is_multimodal_model: bool,
    architecture: str,
) -> ScoringData:
    if not isinstance(data_1, list):
        data_1 = [data_1]

    if not isinstance(data_2, list):
        data_2 = [data_2]

    score_input_1 = _validate_mm_score_input(data_1, is_multimodal_model, architecture)
    score_input_2 = _validate_mm_score_input(data_2, is_multimodal_model, architecture)
    _validate_score_input_lens(score_input_1, score_input_2)
    return ScoringData(data_1=score_input_1, data_2=score_input_2)


def score_data_to_prompts(
    data_list: list[ScoreData],
    role: str,
    model_config: ModelConfig,
    media_io_kwargs: dict[str, dict[str, Any]] | None = None,
) -> list[PromptType]:
    """Convert a list of ScoreData into PromptType objects.

    For plain text inputs, returns the string directly.
    For multimodal inputs (list of content parts), parses them into
    a `TextPrompt` with attached `multi_modal_data` /
    `multi_modal_uuids`.

    This is used by late-interaction scoring where each query/document
    is encoded independently.
    """
    prompts: list[PromptType] = []
    for data in data_list:
        if isinstance(data, str):
            prompts.append(data)
        else:
            text, mm_data, mm_uuids = parse_score_data_single(
                data, role, model_config, media_io_kwargs
            )
            prompt: TextPrompt = TextPrompt(prompt=text)
            if mm_data is not None:
                prompt["multi_modal_data"] = mm_data
            if mm_uuids is not None:
                prompt["multi_modal_uuids"] = mm_uuids
            prompts.append(prompt)
    return prompts


def _ensure_str(content: list[ConversationMessage]) -> str:
    """Extract a single string prompt from parsed conversation content."""
    assert len(content) == 1
    prompt = content[0]["content"]
    if prompt is not None and isinstance(prompt, str):
        return cast(str, prompt)
    raise ValueError(f"Only string content is supported, but got {content}.")


def _parse_score_content(
    role: str,
    data: ScoreData,
    mm_tracker: BaseMultiModalItemTracker,
    content_format: ChatTemplateContentFormat = "string",
) -> list[ConversationMessage]:
    parts: Iterable[ChatCompletionContentPartParam]
    if isinstance(data, str):
        parts = [ChatCompletionContentPartTextParam(type="text", text=data)]
    else:
        parts = cast(Iterable[ChatCompletionContentPartParam], data)

    return parse_chat_message_content_parts(
        role=role,
        parts=parts,
        mm_tracker=mm_tracker,
        wrap_dicts=(content_format == "openai"),
        interleave_strings=False,
        multimodal_content_part_separator="",
    )


def parse_score_data_single(
    data: ScoreData,
    role: str,
    model_config: ModelConfig,
    media_io_kwargs: dict[str, dict[str, Any]] | None = None,
) -> tuple[str, MultiModalDataDict | None, MultiModalUUIDDict | None]:
    """Parse **one** ScoreData into a text prompt and its own multi-modal
    data.

    Unlike `parse_score_messages`, each call creates an **independent**
    `MultiModalItemTracker` so multi-modal items are kept separate.
    This is the correct behaviour for late-interaction scoring, where
    query and document are encoded independently.
    """
    mm_tracker = MultiModalItemTracker(model_config, media_io_kwargs)
    content = _parse_score_content(role, data, mm_tracker)

    prompt = _ensure_str(content)
    mm_items, mm_uuids = mm_tracker.resolve_items()
    return prompt, mm_items, mm_uuids


def parse_score_messages(
    data_1: ScoreData,
    data_2: ScoreData,
    model_config: ModelConfig,
    content_format: ChatTemplateContentFormat = "string",
    media_io_kwargs: dict[str, dict[str, Any]] | None = None,
) -> tuple[
    list[ConversationMessage], MultiModalDataDict | None, MultiModalUUIDDict | None
]:
    """Parse a scoring pair, retaining content blocks for OpenAI-format templates."""
    mm_tracker = MultiModalItemTracker(model_config, media_io_kwargs)
    conversation = _parse_score_content("query", data_1, mm_tracker, content_format)
    conversation += _parse_score_content("document", data_2, mm_tracker, content_format)
    mm_items, mm_uuids = mm_tracker.resolve_items()
    return conversation, mm_items, mm_uuids


def truncate_score_content(
    content: str | list[dict[str, str]],
    tokenizer,
    max_tokens: int,
) -> str | list[dict[str, str]]:
    """Limit text tokens across content blocks without dropping media blocks."""
    if isinstance(content, str):
        return truncate_text_to_tokens(content, tokenizer, max_tokens)

    result = []
    for is_text, group in groupby(content, key=lambda part: part["type"] == "text"):
        parts = list(group)
        if not is_text:
            result.extend(parts)
            continue

        # Tokenize adjacent text together: token counts are not additive.
        text, num_tokens = _truncate_text_to_tokens(
            "".join(part["text"] for part in parts), tokenizer, max_tokens
        )
        max_tokens -= num_tokens
        for part in parts:
            length = len(part["text"])
            result.append({**part, "text": text[:length]})
            text = text[length:]
    return result


def compress_token_type_ids(token_type_ids: list[int]) -> tuple[int, int]:
    """Return the half-open range containing token type 1.

    Right padding uses the tokenizer's padding token type, which is commonly
    zero. Therefore, a padded query-document pair can contain zeros followed
    by ones followed by trailing zeros.
    """
    first_one = len(token_type_ids)
    first_zero_after_one = len(token_type_ids)
    err_msg = (
        "Token type ids are expected to be a sequence"
        " of zeros followed by ones and optional trailing zeros"
    )
    for i, type_id in enumerate(token_type_ids):
        if type_id not in (0, 1):
            raise ValueError(err_msg)
        if type_id == 1:
            if first_zero_after_one < len(token_type_ids):
                raise ValueError(err_msg)
            if first_one == len(token_type_ids):
                first_one = i
        elif first_one < len(token_type_ids) and first_zero_after_one == len(
            token_type_ids
        ):
            first_zero_after_one = i

    return first_one, first_zero_after_one
