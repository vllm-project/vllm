# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefix caching for PrefixLM requests, which send their prefix length in
`prefix_lm_len` of `SamplingParams.extra_args` or `PoolingParams.extra_kwargs`:
salts each prefix's blocks by its digest, as the KV of every prefix token depends
on the whole prefix, and caps hits at the prefix. The model turns chunked prefill
off, so the rest of the prompt is prefilled in one step."""

import copy
import hashlib
from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np

from vllm.logger import init_logger
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.pooling_params import PoolingParams
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request

logger = init_logger(__name__)

PREFIX_LM_LEN = "prefix_lm_len"
"""Key of the length of a prompt's PrefixLM prefix in `SamplingParams.extra_args`
or `PoolingParams.extra_kwargs`."""

PREFIX_LM_SALT = "prefix-lm:"
"""Start of the `cache_salt` of every PrefixLM request, and of no other."""


def _extra(params: SamplingParams | PoolingParams | None) -> dict[str, Any] | None:
    if isinstance(params, PoolingParams):
        return params.extra_kwargs
    return params.extra_args if params is not None else None


def prefix_lm_len(
    params: SamplingParams | PoolingParams | None,
    prompt_token_ids: Sequence[int] | None,
) -> int | None:
    """The valid PrefixLM prefix length a request sends, else None."""
    extra = _extra(params)
    prefix_len = extra.get(PREFIX_LM_LEN) if extra else None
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
    mm_features: Sequence[MultiModalFeatureSpec] = (),
) -> str:
    """PrefixLM `cache_salt`: namespace, prefix digest, then the caller's salt.
    The digest also covers each multimodal item that starts in the prefix, which
    its placeholder ids do not identify."""
    digest = hashlib.sha256(np.asarray(prefix_token_ids, dtype="<i8").tobytes())
    for feature in mm_features:
        position = feature.mm_position
        if position.offset < len(prefix_token_ids):
            identifier = feature.identifier.encode()
            # -1 cannot be a token id, so it ends the token ids unambiguously.
            fields = [-1, position.offset, position.length, len(identifier)]
            digest.update(np.asarray(fields, dtype="<i8").tobytes() + identifier)
    salt = PREFIX_LM_SALT + digest.hexdigest()
    return f"{salt}:{cache_salt}" if cache_salt else salt


def _request_prefix_lm_len(request: Request) -> int | None:
    params = request.sampling_params or request.pooling_params
    return prefix_lm_len(params, request.prompt_token_ids)


class PrefixLMScheduler(Scheduler):
    keeps_media_prefix: ClassVar[bool] = False
    """Whether requests with multimodal inputs keep their prefix length, for
    models that read such prompts under the mask; see `PrefixLMMediaScheduler`."""

    def __new__(cls, *args, **kwargs):
        # Model hooks pick this class before async scheduling is decided, so
        # build the async twin here when the engine runs async.
        vllm_config = kwargs["vllm_config"] if "vllm_config" in kwargs else args[0]
        if vllm_config.scheduler_config.async_scheduling:
            cls = _ASYNC_TWINS.get(cls, cls)
        return super().__new__(cls)

    def add_request(self, request: Request) -> None:
        params = request.sampling_params or request.pooling_params
        if (
            (request.resumable or (request.mm_features and not self.keeps_media_prefix))
            and params is not None
            and PREFIX_LM_LEN in (_extra(params) or {})
        ):
            # Later inputs can extend a streamed prompt, and only models that
            # opt in read prompts with media under the mask.
            logger.warning_once(
                "Requests with streamed or multimodal inputs ignore %s",
                PREFIX_LM_LEN,
            )
            params = copy.copy(params)
            extra = dict(_extra(params) or {})
            del extra[PREFIX_LM_LEN]
            if isinstance(params, PoolingParams):
                request.pooling_params = params
                params.extra_kwargs = extra
            else:
                request.sampling_params = params
                params.extra_args = extra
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
            # Earlier blocks depend on later embeddings that the token digest misses.
            if request.prompt_embeds is not None:
                request.prefix_cache_hit_limit = 0
            own = prefix_lm_salt(
                request.prompt_token_ids[:prefix_len], None, request.mm_features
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
    """For models that read prompts with media under the mask. Chunked prefill
    is off, so the base scheduler prefills such a prompt from its cache hit in
    one step or defers it, and the salt covers the media in the prefix."""

    keeps_media_prefix = True


class PrefixLMMediaAsyncScheduler(PrefixLMMediaScheduler, AsyncScheduler): ...


_ASYNC_TWINS: dict[type[PrefixLMScheduler], type[PrefixLMScheduler]] = {
    PrefixLMScheduler: PrefixLMAsyncScheduler,
    PrefixLMMediaScheduler: PrefixLMMediaAsyncScheduler,
}
