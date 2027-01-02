# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layout of a NemotronForDecision packed read: a request's questions in one forward."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.sample.logits_processor import LogitsProcessor

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.sample.logits_processor import LogitsContext

#: `extra_args` key of a packed read: the shared token count, then each question's.
SEGMENT_LENGTHS = "segment_lengths"
#: Most key rows one attention call gathers, and one packed read in all.
MAX_KEY_ROWS = 1 << 20
#: Key rows per shared page when packed reads use paged attention.
SHARED_PAGE_SIZE = 128
#: `read_kwargs` and HF config key of the layout: `OWN_QUESTION` when absent.
ATTENTION_LAYOUT = "decision_attention_layout"
#: One read per question: the state and the question attend to each other.
OWN_QUESTION = "state_sees_own_question"
#: A packed read: the state attends to itself, each question to the state and itself.
NO_QUESTIONS = "state_sees_no_questions"
#: Named by the checkpoint format and not served yet.
ALL_QUESTIONS = "state_sees_all_questions"
#: HF config key: the id of the token that ends the shared tokens of a packed read.
STATE_END_TOKEN_ID = "state_end_token_id"


def attention_layout(hf_config: object) -> str:
    """The layout of a request that names none."""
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
    """The id of the token that closes the state in the prompt, if it has one."""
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
    """Refuse a misspelled read key, and a packed layout without a state-end token."""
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
    """Key rows of a packed read: the shared tokens per sequence, and each question."""
    return lengths[0] * len(lengths) + sum(lengths[1:])


def cannot_pack(vllm_config: "VllmConfig") -> str | None:
    """Why this server cannot run packed reads, or None when it can."""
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
    # With packed reads the model's backend runs every read, and applies no window.
    if getattr(hf_config, "sliding_window", None) is not None:
        return (
            "they attend without a sliding window, and the checkpoint sets "
            "sliding_window"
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
    """The segment lengths of a packed read; ValueError for anything else."""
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
    """The lengths of a request the engine reads packed, else None: a plain read."""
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
    """Refuses, at admission, `SEGMENT_LENGTHS` that are not those of a packed read."""

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        extra_args = sampling_params.extra_args
        if extra_args and SEGMENT_LENGTHS in extra_args:
            check_segment_lengths(extra_args[SEGMENT_LENGTHS])

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        return False

    def apply(self, logits: torch.Tensor, ctx: "LogitsContext") -> torch.Tensor:
        return logits


class NemotronPlainReadValidator(NemotronPackedReadValidator):
    """Refuses `SEGMENT_LENGTHS` on a server that cannot run packed reads."""

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        if SEGMENT_LENGTHS in (sampling_params.extra_args or {}):
            raise ValueError(
                f"{SEGMENT_LENGTHS}: this server does not run packed reads; its "
                "startup log says why."
            )


def segment_positions(lengths: Sequence[int]) -> torch.Tensor:
    """Token positions: each question restarts after the shared tokens."""
    shared = lengths[0]
    return torch.cat(
        [torch.arange(shared)] + [torch.arange(shared, shared + n) for n in lengths[1:]]
    )


def packed_sequences(
    query_start_loc: Sequence[int], layouts: Sequence[Sequence[int] | None]
) -> tuple[list[int], list[int], np.ndarray]:
    """Query length, key length and key rows of each attention sequence: one per
    plain request, and for a packed read one for the shared tokens and one per
    question, whose keys are the shared rows followed by its own."""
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
    """Consecutive sequences `[first, last)` per attention call: at most
    `max_key_rows` key rows, or one sequence."""
    groups: list[tuple[int, int]] = []
    first = rows = 0
    for i, k_len in enumerate(k_lens):
        if i > first and rows + k_len > max_key_rows:
            groups.append((first, i))
            first, rows = i, 0
        rows += k_len
    groups.append((first, len(k_lens)))
    return groups


def shared_kv_pages(
    q_lens: Sequence[int],
    k_lens: Sequence[int],
    kv_rows: np.ndarray,
    max_key_rows: int = MAX_KEY_ROWS,
    page_size: int = SHARED_PAGE_SIZE,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Paged `(kv_rows, block_table)` sharing each packed request's full state
    pages across its questions, or `None` when sharing does not at least halve
    the staged rows within `max_key_rows`."""
    if not k_lens or page_size <= 0:
        return None
    dense_rows = int(kv_rows.size)
    row_limit = min(max_key_rows, dense_rows // 2)
    if sum(q_lens) > row_limit:
        return None
    width = (max(k_lens) + page_size - 1) // page_size
    if width * len(k_lens) > dense_rows:
        return None

    rows: list[np.ndarray] = []
    table = np.zeros((len(k_lens), width), dtype=np.int32)
    pad_fill = kv_rows[:1]
    state_page = next_page = start = 0
    for i, (q_len, k_len) in enumerate(zip(q_lens, k_lens)):
        shared = k_len - q_len
        if shared == 0:
            state_page = next_page
        reuse = shared // page_size
        count = (k_len + page_size - 1) // page_size
        end_page = next_page + count - reuse
        if end_page * page_size > row_limit:
            return None
        if reuse:
            table[i, :reuse] = np.arange(state_page, state_page + reuse, dtype=np.int32)
        table[i, reuse:count] = np.arange(next_page, end_page, dtype=np.int32)
        next_page = end_page
        rows.append(kv_rows[start + reuse * page_size : start + k_len])
        if padding := -k_len % page_size:
            # seqused_k masks padding; keep every gather index in bounds.
            rows.append(np.broadcast_to(pad_fill, (padding,)))
        start += k_len
    return np.concatenate(rows), table
