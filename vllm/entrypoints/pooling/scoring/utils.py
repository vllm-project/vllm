# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import string
import unicodedata
from collections.abc import Iterable
from itertools import groupby
from typing import Any, cast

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
    *,
    is_mistral: bool = False,
) -> str:
    """Truncate text to a maximum number of content tokens."""
    return _truncate_text_to_tokens(text, tokenizer, max_tokens, is_mistral=is_mistral)[
        0
    ]


_FALLBACK_SCAN_LIMIT = 32


def _normalize_for_alignment(text: str) -> str:
    return "".join(unicodedata.normalize("NFKD", text).casefold().split())


def _align_decoded_prefix(text: str, prefix: str) -> int | None:
    if not prefix or text.startswith(prefix):
        return len(prefix) or None
    target = _normalize_for_alignment(prefix)
    if not target:
        return None
    pos = 0
    for idx, ch in enumerate(text):
        norm = ch.lower() if ch.isascii() else _normalize_for_alignment(ch)
        if not norm or norm.isspace():
            continue
        if target.startswith(norm, pos):
            pos += len(norm)
            if pos == len(target):
                return idx + 1
        elif ch not in string.punctuation and unicodedata.category(ch)[0] != "P":
            return None
    return None


def _truncate_text_without_offsets(
    text: str, tokenizer, max_tokens: int
) -> tuple[str, int]:
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) <= max_tokens:
        return text, len(token_ids)

    target_ids = token_ids[:max_tokens]
    low, high = 0, len(text)
    exact_match: tuple[int, list[int]] | None = None
    best_fit: tuple[int, list[int]] = (0, [])
    cache: dict[int, list[int]] = {}

    def probe(pos: int) -> list[int]:
        nonlocal low, exact_match, best_fit
        if pos in cache:
            return cache[pos]
        ids = cache[pos] = tokenizer.encode(text[:pos], add_special_tokens=False)
        if ids == target_ids:
            exact_match = (pos, ids)
        elif len(ids) <= max_tokens:
            if pos > best_fit[0]:
                best_fit = (pos, ids)
            if pos > low and ids == target_ids[: len(ids)]:
                low = pos
        return ids

    guess = _align_decoded_prefix(
        text, tokenizer.decode(target_ids, skip_special_tokens=True)
    )
    if guess is not None and 0 < guess < high:
        probe(guess)

    search_low, search_high = low, high
    while exact_match is None and search_low + 1 < search_high:
        mid = (search_low + search_high) // 2
        mid_ids = probe(mid)
        if len(mid_ids) > max_tokens and mid_ids[:max_tokens] == target_ids:
            search_high = mid
        else:
            search_low = mid

    if exact_match is None and low + 1 < high:
        scan_low, scan_high = low, search_high
        if scan_high == high and high - low > _FALLBACK_SCAN_LIMIT:
            while exact_match is None and scan_high - scan_low > _FALLBACK_SCAN_LIMIT:
                mid = (scan_low + scan_high) // 2
                if len(probe(mid)) <= max_tokens:
                    scan_low = mid
                else:
                    scan_high = mid
        elif scan_high - low <= _FALLBACK_SCAN_LIMIT:
            scan_high = min(high, low + _FALLBACK_SCAN_LIMIT + 1)
        else:
            scan_low = scan_high - _FALLBACK_SCAN_LIMIT - 1
        for pos in range(scan_high - 1, scan_low, -1):
            if exact_match is not None:
                break
            probe(pos)

    cut, cut_ids = exact_match or best_fit
    truncated = text[:cut]
    trimmed = truncated.rstrip()
    if trimmed != truncated and probe(len(trimmed)) == cut_ids:
        return trimmed, len(cut_ids)
    return truncated, len(cut_ids)


def _truncate_text_to_tokens(
    text: str,
    tokenizer,
    max_tokens: int,
    *,
    is_mistral: bool = False,
) -> tuple[str, int]:
    """Return truncated text and its validated content-token count.

    Uses offset_mapping to slice the original text at the exact character
    boundary, avoiding lossy encode→decode round-trips that can shift
    the token count due to BPE merge boundary changes. MistralTokenizer has
    no offset_mapping, so its boundary comes from the decoded token prefix;
    slow HF tokenizers use _truncate_text_without_offsets. The token count
    of the sliced text is re-checked either way.
    """
    if max_tokens <= 0:
        return "", 0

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
        return prompt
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
    *,
    is_mistral: bool = False,
) -> str | list[dict[str, str]]:
    """Limit text tokens across content blocks without dropping media blocks."""
    if isinstance(content, str):
        return truncate_text_to_tokens(
            content, tokenizer, max_tokens, is_mistral=is_mistral
        )

    result = []
    for is_text, group in groupby(content, key=lambda part: part["type"] == "text"):
        parts = list(group)
        if not is_text:
            result.extend(parts)
            continue

        # Tokenize adjacent text together: token counts are not additive.
        text, num_tokens = _truncate_text_to_tokens(
            "".join(part["text"] for part in parts),
            tokenizer,
            max_tokens,
            is_mistral=is_mistral,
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
