# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefix caching for PrefixLM requests, which send their prefix length in
`extra_args["prefix_lm_len"]`: salts each prefix's blocks by its digest, as the KV
of every prefix token depends on the whole prefix, and caps hits at the prefix.
The model turns chunked prefill off, so the rest of the prompt is prefilled in
one step."""

import copy
import hashlib
from collections.abc import Sequence
from typing import ClassVar

import numpy as np

from vllm.logger import init_logger
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request

logger = init_logger(__name__)

PREFIX_LM_LEN = "prefix_lm_len"
"""`SamplingParams.extra_args` key of the length of a prompt's PrefixLM prefix."""

PREFIX_LM_SALT = "prefix-lm:"
"""Start of the `cache_salt` of every PrefixLM request, and of no other."""


PREFIX_LM_SET = "prefix_lm_set"
"""`SamplingParams.extra_args` key of a whole-prompt PrefixLM request packed as
a question set: `{"state_len": S, "questions": [[start, end], ...]}`, inclusive
ranges that tile the prompt after its first S tokens."""

MAX_SET_QUESTIONS = 128
"""The most questions one `PREFIX_LM_SET` pack holds."""


def prefix_lm_set(
    params: SamplingParams | None, prompt_token_ids: Sequence[int] | None
) -> tuple[int, list[tuple[int, int]]] | None:
    """The valid question set a request sends, as its state length and question
    ranges, else None."""
    extra_args = params.extra_args if params is not None else None
    value = extra_args.get(PREFIX_LM_SET) if extra_args else None
    if not isinstance(value, dict) or prompt_token_ids is None:
        return None
    state_len, questions = value.get("state_len"), value.get("questions")
    if (
        type(state_len) is not int
        or state_len <= 0
        or not isinstance(questions, list)
        or len(questions) > MAX_SET_QUESTIONS
    ):
        return None
    ranges: list[tuple[int, int]] = []
    start = state_len
    for question in questions:
        if (
            not isinstance(question, (list, tuple))
            or len(question) != 2
            or any(type(i) is not int for i in question)
            or question[0] != start
            or question[1] <= start
        ):
            return None
        ranges.append((question[0], question[1]))
        start = question[1] + 1
    if not ranges or start != len(prompt_token_ids):
        return None
    return state_len, ranges


def prefix_lm_len(
    params: SamplingParams | None, prompt_token_ids: Sequence[int] | None
) -> int | None:
    """The valid PrefixLM prefix length a request sends, else None."""
    extra_args = params.extra_args if params is not None else None
    prefix_len = extra_args.get(PREFIX_LM_LEN) if extra_args else None
    if (
        type(prefix_len) is int
        and prompt_token_ids is not None
        and 0 < prefix_len <= len(prompt_token_ids)
    ):
        return prefix_len
    return None


def prefix_lm_salt(
    prefix_token_ids: Sequence[int],
    cache_salt: str | None,
    question_set: tuple[int, list[tuple[int, int]]] | None = None,
) -> str:
    """PrefixLM `cache_salt`: namespace, digest of the prefix and of its
    question set if any, then the caller's salt."""
    digest = hashlib.sha256(np.asarray(prefix_token_ids, dtype="<i8").tobytes())
    if question_set is not None:
        digest.update(repr(question_set).encode())
    salt = PREFIX_LM_SALT + digest.hexdigest()
    return f"{salt}:{cache_salt}" if cache_salt else salt


def _request_prefix_lm_len(request: Request) -> int | None:
    return prefix_lm_len(request.sampling_params, request.prompt_token_ids)


class PrefixLMScheduler(Scheduler):
    keeps_media_prefix: ClassVar[bool] = False
    """Whether requests with multimodal inputs keep their prefix length. Only
    for models that read such prompts both ways; with chunked prefill off, the
    base scheduler never splits them."""

    def __new__(cls, *args, **kwargs):
        # Model hooks pick this class before async scheduling is decided, so
        # build the async twin here when the engine runs async.
        vllm_config = kwargs["vllm_config"] if "vllm_config" in kwargs else args[0]
        if vllm_config.scheduler_config.async_scheduling:
            cls = _ASYNC_TWINS.get(cls, cls)
        return super().__new__(cls)

    def add_request(self, request: Request) -> None:
        params = request.sampling_params
        if (
            (request.resumable or (request.mm_features and not self.keeps_media_prefix))
            and params is not None
            and PREFIX_LM_LEN in (params.extra_args or {})
        ):
            # Later inputs and encoder budgets can cut such a prompt short.
            logger.warning_once(
                "Requests with streamed or multimodal inputs ignore %s",
                PREFIX_LM_LEN,
            )
            request.sampling_params = params = copy.copy(params)
            params.extra_args = dict(params.extra_args or {})
            del params.extra_args[PREFIX_LM_LEN]
            params.extra_args.pop(PREFIX_LM_SET, None)
        # A streaming update re-adds an existing request.
        if request.request_id not in self.requests:
            self._salt_by_kind(request)
        super().add_request(request)

    def _salt_by_kind(self, request: Request) -> None:
        """Salt PrefixLM requests by prefix; keep causal requests out."""
        prefix_len = _request_prefix_lm_len(request)
        salt = request.cache_salt
        if prefix_len is None:
            if not (salt and salt.startswith(PREFIX_LM_SALT)):
                return
            salt = f"causal:{salt}"
        else:
            assert request.prompt_token_ids is not None
            own = prefix_lm_salt(
                request.prompt_token_ids[:prefix_len],
                None,
                prefix_lm_set(request.sampling_params, request.prompt_token_ids),
            )
            if salt == own or (salt and salt.startswith(f"{own}:")):
                return
            salt = f"{own}:{salt}" if salt else own
        request.cache_salt = salt
        request.block_hashes.clear()
        request.update_block_hashes()

    def _get_local_prefix_cache_hit(
        self, request: Request, max_cache_hit_length: int | None = None
    ) -> tuple[KVCacheBlocks, int, int, bool]:
        prefix_len = _request_prefix_lm_len(request)
        if prefix_len is None:
            return super()._get_local_prefix_cache_hit(request, max_cache_hit_length)
        # KV past the prefix depends on the rest of the prompt, and a hit keeps
        # the last prompt token to compute.
        cap = min(prefix_len, request.num_tokens - 1)
        if max_cache_hit_length is not None:
            cap = min(cap, max_cache_hit_length)
        blocks, num_tokens, _, diverged = super()._get_local_prefix_cache_hit(
            request, cap
        )
        # Pin the prefix end, where hits stop, so sparse retention keeps the
        # sliding-window blocks before it; Mamba alignment would end a step there.
        junction = 0 if self.has_mamba_layers else prefix_len
        return blocks, num_tokens, junction, diverged


class PrefixLMAsyncScheduler(PrefixLMScheduler, AsyncScheduler): ...


class PrefixLMMediaScheduler(PrefixLMScheduler):
    keeps_media_prefix = True


class PrefixLMMediaAsyncScheduler(PrefixLMMediaScheduler, AsyncScheduler): ...


_ASYNC_TWINS: dict[type[PrefixLMScheduler], type[PrefixLMScheduler]] = {
    PrefixLMScheduler: PrefixLMAsyncScheduler,
    PrefixLMMediaScheduler: PrefixLMMediaAsyncScheduler,
}
