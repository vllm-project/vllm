# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
from collections import deque
from typing import TYPE_CHECKING, NamedTuple

import msgspec

from vllm.v1.engine import FinishReason

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.tokenizers import TokenizerLike
    from vllm.v1.engine.output_processor import RequestState


def get_suffix_corpus_capacity(config: "VllmConfig") -> int:
    spec = config.speculative_config
    if (
        spec is None
        or spec.method != "suffix"
        or spec.suffix_decoding_max_cached_requests == 0
        or spec.suffix_decoding_max_tree_depth < 2
    ):
        return 0
    return max(0, spec.suffix_decoding_corpus_tokens - 1)


class SuffixCorpusKey(NamedTuple):
    cache_salt: str | None
    lora_name: str | None
    lora_path: str | None

    def namespace(self) -> int:
        if not self.cache_salt and self.lora_name is None:
            return 0
        key = (self.cache_salt or None, self.lora_name, self.lora_path)
        digest = hashlib.blake2b(repr(key).encode(), digest_size=8).digest()
        return int.from_bytes(digest, "little", signed=True) or 1


SuffixCorpusDocument = tuple[list[int], SuffixCorpusKey]


class SuffixCorpusEntry(NamedTuple):
    token_ids: list[int]
    namespace: int


class SuffixCorpusOutput:
    """Select visible token spans from finalized Python frontend output."""

    def __init__(self, tokenizer: "TokenizerLike", capacity: int):
        self.tokenizer = tokenizer
        self.capacity = capacity
        self.special_ids = frozenset(tokenizer.all_special_ids)

    def get_entry(
        self,
        req_state: "RequestState",
        finish_reason: FinishReason | None,
        stop_reason: int | str | None,
    ) -> SuffixCorpusDocument | None:
        detokenizer = req_state.detokenizer
        if (
            detokenizer is None
            or req_state.input_chunk_queue is not None
            or req_state.parent_req is not None
            or finish_reason not in (FinishReason.LENGTH, FinishReason.STOP)
            or isinstance(stop_reason, str)
        ):
            return None

        end = detokenizer.num_output_tokens()
        if finish_reason == FinishReason.STOP:
            end -= 1  # The detokenizer can retain a stop token it did not display.
        if end <= 0 or (
            req_state.max_tokens_param is not None and end > req_state.max_tokens_param
        ):
            return None

        tokens = detokenizer.output_token_ids[max(0, end - self.capacity) : end]
        for i in range(len(tokens) - 1, -1, -1):
            if tokens[i] in self.special_ids:
                tokens = tokens[i + 1 :]
                break

        visible_text = detokenizer.get_next_output_text(finished=True, delta=False)
        # A corpus draft needs at least two context tokens and a continuation.
        if len(tokens) < 3 or not visible_text:
            return None

        # Reject tokens whose text was buffered, normalized, or decoded away.
        try:
            text = self.tokenizer.decode(tokens)
            if (
                text
                and visible_text.endswith(text)
                and self.tokenizer.encode(text, add_special_tokens=False) == tokens
            ):
                lora = req_state.lora_request
                return tokens, SuffixCorpusKey(
                    req_state.cache_salt,
                    req_state.lora_name,
                    lora.lora_path if lora else None,
                )
        except (OverflowError, RuntimeError, TypeError, ValueError):
            pass
        return None


class SuffixCorpusUpdates:
    """Bound the approved responses waiting for a worker step."""

    def __init__(self, capacity: int, max_model_len: int, max_num_seqs: int):
        self.capacity = capacity
        self.max_entry_tokens = min(capacity, max_model_len)
        self.max_num_seqs = max_num_seqs
        self.entries: deque[SuffixCorpusEntry] = deque()
        self.used = 0

    def append(self, entries: object) -> None:
        if not isinstance(entries, list):
            return
        for entry in entries[-self.max_num_seqs :]:
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                continue
            token_ids, raw_key = entry
            if not isinstance(token_ids, list) or not token_ids:
                continue
            try:
                key = msgspec.convert(raw_key, SuffixCorpusKey)
            except msgspec.ValidationError:
                continue
            if (key.lora_name is None) != (key.lora_path is None):
                continue
            tokens = token_ids[-self.max_entry_tokens :]
            if any(
                type(token) is not int or not 0 <= token < 2**31 for token in tokens
            ):
                continue
            size = len(tokens) + 1
            while self.entries and (
                len(self.entries) >= self.max_num_seqs
                or self.used + size > self.capacity + 1
            ):
                self.used -= len(self.entries.popleft().token_ids) + 1
            self.entries.append(SuffixCorpusEntry(tokens, key.namespace()))
            self.used += size

    def take(self) -> list[SuffixCorpusEntry] | None:
        if not self.entries:
            return None
        entries = list(self.entries)
        self.entries.clear()
        self.used = 0
        return entries
