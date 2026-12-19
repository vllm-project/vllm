# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
from collections.abc import Sequence

from vllm.sampling_params import RepetitionDetectionParams
from vllm.v1.request import Request, RequestStatus
from vllm.v1.utils import ConstantList


def _has_repeating_pattern_z(
    seq: list[int] | tuple[int, ...] | ConstantList[int],
    end: int,
    min_pattern_size: int,
    max_pattern_size: int,
    min_count: int,
) -> bool:
    """Linear-time Z-algorithm check for a repeating tail pattern."""
    n = max_pattern_size * min_count
    rev = seq[end - 1 : end - n - 1 : -1] if end > n else seq[end - 1 :: -1]
    z = [0] * (max_pattern_size + 1)
    left = right = 0
    needed_mult = min_count - 1
    for i in range(1, max_pattern_size + 1):
        if i < right and z[i - left] < right - i:
            zi = z[i - left]
        else:
            zi = right - i if i < right else 0
            while i + zi < n and rev[zi] == rev[i + zi]:
                zi += 1
            if i + zi > right:
                left = i
                right = i + zi
        if i >= min_pattern_size and zi >= i * needed_mult:
            return True
        z[i] = zi
    return False


def check_sequence_repetition(
    token_ids: Sequence[int],
    params: RepetitionDetectionParams,
) -> bool:
    """Check if a sequence of token IDs has a repetition pattern.

    Args:
        token_ids: List of token IDs
        params: Repetition detection parameters.

    Returns:
        True if a repetition pattern is found, False otherwise.

    """
    max_pattern_size = params.max_pattern_size
    min_pattern_size = params.min_pattern_size
    min_count = params.min_count

    if min_pattern_size <= 0:
        min_pattern_size = 1

    if max_pattern_size <= 0 or min_count < 2 or min_pattern_size > max_pattern_size:
        return False

    seq_len = len(token_ids)
    eff_max = min(max_pattern_size, seq_len // min_count)
    if eff_max < min_pattern_size:
        return False

    window = eff_max * min_count
    seq: list[int] | tuple[int, ...] | ConstantList[int] = (
        token_ids
        if isinstance(token_ids, (list, tuple, ConstantList))
        else [token_ids[i] for i in range(seq_len - window, seq_len)]
    )

    end = len(seq)
    last = seq[end - 1]
    pos = end - 1 - eff_max
    hi = end - min_pattern_size
    needed_mult = min_count - 1
    budget = window

    while pos < hi:
        try:
            pos = seq.index(last, pos, hi)
        except ValueError:
            return False
        p = end - 1 - pos
        pos += 1
        if (min_count > 2 and seq[end - 1 - p * needed_mult] != last) or (
            seq[end - 2 * p] != seq[end - p]
        ):
            continue
        span = p * needed_mult
        budget -= span
        if budget < 0:
            return _has_repeating_pattern_z(seq, end, min_pattern_size, p, min_count)
        if seq[end - p * min_count : end - p] == seq[end - span : end]:
            return True

    return False


def remove_all(lst: list, items_to_remove: set) -> list:
    """Remove all items from a list that are in the items_to_remove set.

    This method optimizes for the common case of removing a single item,
    falling back to list comprehension for multiple items.

    Args:
        lst: The list to remove items from
        items_to_remove: Set of items to remove

    Returns:
        Either the modified original list (for single item removal) or
        a new list (for multiple item removal). Callers should use the
        returned value.

    Note:
        For single item removal, this modifies the original list in-place
        and returns it. For multiple items, it creates and returns a new list.

    """
    if not items_to_remove:
        return lst

    if len(items_to_remove) == 1:
        # Fast path for single item removal (most common case)
        item = next(iter(items_to_remove))
        with contextlib.suppress(ValueError):
            lst.remove(item)
        return lst
    # For multiple items, use list comprehension
    return [item for item in lst if item not in items_to_remove]


def check_stop(request: Request, max_model_len: int) -> bool:
    assert not request.pooling_params

    sampling_params = request.sampling_params
    assert sampling_params is not None

    last_token_id = request.output_token_ids[-1]
    if last_token_id == sampling_params.eos_token_id:
        request.status = RequestStatus.FINISHED_STOPPED
        return True

    if last_token_id in sampling_params.stop_token_ids_set:
        request.status = RequestStatus.FINISHED_STOPPED
        request.stop_reason = last_token_id
        return True

    if (
        request.num_tokens >= max_model_len
        or request.num_output_tokens >= request.max_tokens
    ):
        request.status = RequestStatus.FINISHED_LENGTH_CAPPED
        return True

    # Note(arpera):
    # Order of checks is important for min_tokens
    # If you decide to change the order, first look at these PRs please:
    # 47489, 49521, and 51299
    # These PRs show some reasoning about the order of checks
    if request.num_output_tokens < sampling_params.min_tokens:
        return False

    repetition_detection = sampling_params.repetition_detection
    if repetition_detection is not None and (
        check_sequence_repetition(
            request.output_token_ids,
            repetition_detection,
        )
    ):
        request.status = RequestStatus.FINISHED_REPETITION
        request.stop_reason = "repetition_detected"
        return True

    return False
