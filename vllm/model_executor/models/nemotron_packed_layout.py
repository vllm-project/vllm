# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The layout of a packed read of NemotronForDecision: the questions of one
request in one bidirectional forward.

A packed prompt contains the shared template header and state tokens, then
what is left of each question's prompt. The shared tokens attend to
themselves. Each question attends to the shared tokens and to itself, never to
another question, at the positions it has in its own prompt.

A packed read is not the same computation as one read per question: there the
shared tokens also attend to the question."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.sample.logits_processor import LogitsProcessor

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.sample.logits_processor import LogitsContext

SEGMENT_LENGTHS = "segment_lengths"
"""`SamplingParams.extra_args` key of a packed read: the number of shared
tokens, then of each question's tokens."""

MAX_KEY_ROWS = 1 << 20
"""Most key rows one attention call gathers, and one packed read in all (see
`key_rows`). With the Ministral 3 default of 8 key-value heads of 128
dimensions in bfloat16, that is 2 GiB of keys and 2 GiB of values."""

ATTENTION_LAYOUT = "decision_attention_layout"
"""How the state attends: `OWN_QUESTION` or `NO_QUESTIONS`. A request names it
in `read_kwargs`. The HF config attribute, in the checkpoint's `config.json`
or in `--hf-overrides`, is the layout of a request that names none:
`OWN_QUESTION` without the attribute."""

OWN_QUESTION = "state_sees_own_question"
"""Each question is one read of its own prompt, in which the state and the
question attend to each other."""

NO_QUESTIONS = "state_sees_no_questions"
"""A packed read: the questions of a request share one state, which attends
only to itself. Each question attends to the state and to itself."""

ALL_QUESTIONS = "state_sees_all_questions"
"""Named by the checkpoint format and not served yet."""

STATE_END_TOKEN_ID = "state_end_token_id"
"""HF config attribute with the id of the token the prompt writes right after
the state value. The shared tokens of a packed read end with it."""


def attention_layout(hf_config: object) -> str:
    """The layout of a request that names none: the checkpoint's, or
    `OWN_QUESTION` for a checkpoint that does not name one."""
    value = getattr(hf_config, ATTENTION_LAYOUT, OWN_QUESTION)
    if value == ALL_QUESTIONS:
        raise ValueError(
            f"NemotronForDecision does not serve {ATTENTION_LAYOUT} {ALL_QUESTIONS} "
            f"yet. Use {OWN_QUESTION} or {NO_QUESTIONS}."
        )
    if value not in (OWN_QUESTION, NO_QUESTIONS):
        raise ValueError(
            f"NemotronForDecision takes {ATTENTION_LAYOUT} {OWN_QUESTION} or "
            f"{NO_QUESTIONS}, not {value!r}."
        )
    return value


def packed_read(hf_config: object) -> bool:
    """Whether a request that names no layout is read packed."""
    return attention_layout(hf_config) == NO_QUESTIONS


def state_end_token_id(hf_config: object) -> int | None:
    """The id of the token that closes the state in the prompt. None for a
    checkpoint without one, whose prompt is the plain JSON object."""
    value = getattr(hf_config, STATE_END_TOKEN_ID, None)
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise ValueError(
            f"NemotronForDecision takes {STATE_END_TOKEN_ID} as a token id, not "
            f"{value!r} ({type(value).__name__})."
        )
    return value


def check_read_keys(hf_config: object) -> None:
    """Refuse a key that is a read key but for its case or a hyphen, which
    would be ignored, and packed reads of a prompt without a state-end token,
    which has no place to split."""
    for name in sorted(vars(hf_config)):
        for key in (ATTENTION_LAYOUT, STATE_END_TOKEN_ID):
            if name != key and name.lower().replace("-", "_") == key:
                raise ValueError(
                    f"NemotronForDecision reads {key}, so {name!r} would be ignored. "
                    f"Spell the key {key} in --hf-overrides and in the "
                    "checkpoint's config.json."
                )
    state_end = state_end_token_id(hf_config)
    if packed_read(hf_config) and state_end is None:
        raise ValueError(
            f"NemotronForDecision reads {ATTENTION_LAYOUT} {NO_QUESTIONS} only from "
            f"a checkpoint whose prompt closes the state with a token: its "
            f"config.json has no {STATE_END_TOKEN_ID}."
        )


def key_rows(lengths: Sequence[int]) -> int:
    """The key rows the attention gathers for a packed read: the shared tokens
    for themselves and once more for every question, and each question's own."""
    return lengths[0] * len(lengths) + sum(lengths[1:])


def cannot_pack(vllm_config: "VllmConfig") -> str | None:
    """Why this server cannot run packed reads, or None when it can: they split
    the prompt at the state-end token and run on the model's FlashAttention
    backend, which then is the backend of every read."""
    from vllm.config import set_current_vllm_config
    from vllm.v1.attention.backends.fa_utils import (
        get_flash_attn_version,
        is_flash_attn_varlen_func_available,
    )
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.kv_cache_interface import KVCacheSpecKind

    model_config = vllm_config.model_config
    hf_config = model_config.hf_config
    if state_end_token_id(hf_config) is None:
        return (
            "they split the prompt at a state-end token, and the checkpoint's "
            f"config.json has no {STATE_END_TOKEN_ID}"
        )
    # The backend the selector resolves for the layers: their kind's first.
    attention_config = vllm_config.attention_config
    backend = attention_config.backend_per_kind.get(
        KVCacheSpecKind.ENCODER_ONLY_ATTENTION.value, attention_config.backend
    )
    if backend is not None and backend != AttentionBackendEnum.FLASH_ATTN:
        return (
            "they run on FLASH_ATTN, and the attention backend of the "
            f"encoder-only layers is set to {backend.name}"
        )
    if model_config.dtype not in (torch.float16, torch.bfloat16):
        return (
            "they run on FLASH_ATTN, which takes float16 and bfloat16, not "
            f"{model_config.dtype}"
        )
    if not is_flash_attn_varlen_func_available():
        return "they need FlashAttention, which is not available on this platform"
    # The attention calls assert a version, which the config can choose.
    with set_current_vllm_config(vllm_config):
        version = get_flash_attn_version()
    if version is None:
        return "they need a FlashAttention version that this platform runs"
    return None


def check_segment_lengths(lengths: object) -> list[int]:
    """The segment lengths of a packed read. Raises ValueError for anything
    else a request sends under `SEGMENT_LENGTHS`."""
    if not (
        isinstance(lengths, list)
        and len(lengths) >= 2
        and all(type(n) is int and n > 0 for n in lengths)
    ):
        raise ValueError(
            f"{SEGMENT_LENGTHS} takes two or more positive integers: the number "
            "of shared tokens, then of each question's tokens."
        )
    if (rows := key_rows(lengths)) > MAX_KEY_ROWS:
        raise ValueError(
            f"{SEGMENT_LENGTHS} asks for {rows} key rows, and a packed read "
            f"gathers at most {MAX_KEY_ROWS}."
        )
    return lengths


def segment_lengths(
    params: SamplingParams | None, prompt_token_ids: Sequence[int] | None
) -> list[int] | None:
    """The segment lengths of a request that is read packed, else None. The
    engine cannot refuse a request, so `NemotronPackedReadValidator` refuses
    one with other lengths when it is admitted."""
    extra_args = params.extra_args if params is not None else None
    if not extra_args or SEGMENT_LENGTHS not in extra_args:
        return None
    try:
        lengths = check_segment_lengths(extra_args[SEGMENT_LENGTHS])
    except ValueError:
        return None
    if prompt_token_ids is None or sum(lengths) != len(prompt_token_ids):
        return None
    return lengths


class NemotronPackedReadValidator(LogitsProcessor):
    """Refuses a request whose `SEGMENT_LENGTHS` are not those of a packed
    read. The config hook registers it on a server that runs packed reads. It
    only checks requests when they are admitted and leaves logits unchanged."""

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        extra_args = sampling_params.extra_args
        if extra_args and SEGMENT_LENGTHS in extra_args:
            check_segment_lengths(extra_args[SEGMENT_LENGTHS])

    @classmethod
    def validate_prompt(cls, sampling_params: SamplingParams, prompt_len: int) -> None:
        lengths = (sampling_params.extra_args or {}).get(SEGMENT_LENGTHS)
        if lengths is not None and (total := sum(lengths)) != prompt_len:
            raise ValueError(
                f"{SEGMENT_LENGTHS} sums to {total}, and the prompt has "
                f"{prompt_len} tokens."
            )

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        return False

    def apply(self, logits: torch.Tensor, ctx: "LogitsContext") -> torch.Tensor:
        return logits


class NemotronPlainReadValidator(NemotronPackedReadValidator):
    """Refuses a request with `SEGMENT_LENGTHS` on a server that cannot run
    packed reads, which would read its prompt as one plain sequence."""

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        if SEGMENT_LENGTHS in (sampling_params.extra_args or {}):
            raise ValueError(
                f"{SEGMENT_LENGTHS}: this server does not run packed reads; its "
                "startup log says why."
            )


def segment_positions(lengths: Sequence[int]) -> torch.Tensor:
    """The position of every token: each question restarts after the shared
    tokens."""
    shared = lengths[0]
    return torch.cat(
        [torch.arange(shared)] + [torch.arange(shared, shared + n) for n in lengths[1:]]
    )


def packed_sequences(
    query_start_loc: Sequence[int], layouts: Sequence[Sequence[int] | None]
) -> tuple[list[int], list[int], np.ndarray]:
    """The query length, key length and key rows of each attention sequence.

    A request without a layout is one sequence over its rows. A packed read is
    one sequence for its shared tokens and one per question, whose keys are the
    shared rows followed by the question's own. The sequences' queries are the
    step's rows in order."""
    q_lens: list[int] = []
    k_lens: list[int] = []
    kv_rows: list[np.ndarray] = []
    for start, end, lengths in zip(query_start_loc, query_start_loc[1:], layouts):
        if lengths is None:
            q_lens.append(end - start)
            k_lens.append(end - start)
            kv_rows.append(np.arange(start, end))
            continue
        shared = np.arange(start, start + lengths[0])
        q_lens.append(lengths[0])
        k_lens.append(lengths[0])
        kv_rows.append(shared)
        start += lengths[0]
        for n in lengths[1:]:
            q_lens.append(n)
            k_lens.append(lengths[0] + n)
            kv_rows += [shared, np.arange(start, start + n)]
            start += n
    return q_lens, k_lens, np.concatenate(kv_rows)


def sequence_groups(k_lens: Sequence[int], max_key_rows: int) -> list[tuple[int, int]]:
    """Consecutive sequences `[first, last)` for one attention call each, so
    that a call gathers at most `max_key_rows` key rows (or one sequence)."""
    groups: list[tuple[int, int]] = []
    first = rows = 0
    for i, k_len in enumerate(k_lens):
        if i > first and rows + k_len > max_key_rows:
            groups.append((first, i))
            first, rows = i, 0
        rows += k_len
    groups.append((first, len(k_lens)))
    return groups
