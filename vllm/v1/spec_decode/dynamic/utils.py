# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

DynamicSDSchedule = list[tuple[int, int, int]]
DynamicKVSchedule = list[tuple[float, float, int]]

# 0.1% occupancy granularity (indices 0..1000) for O(1) scheduler lookups.
KV_USAGE_LOOKUP_RESOLUTION = 1000


def validate_and_normalize_dynamic_sd_schedule(
    num_speculative_tokens_per_batch_size: object,
) -> DynamicSDSchedule:
    """Validate and normalize a Dynamic SD batch-size schedule.

    The schedule is expressed as a list of inclusive ranges:

    `[(range_start, range_end, num_speculative_tokens), ...]`
    """
    if num_speculative_tokens_per_batch_size is None:
        raise ValueError(
            "num_speculative_tokens_per_batch_size is required for "
            "dynamic speculative decoding."
        )
    if not isinstance(num_speculative_tokens_per_batch_size, list):
        raise ValueError(
            "num_speculative_tokens_per_batch_size must be a non-empty list of "
            "(range_start, range_end, num_speculative_tokens) entries."
        )
    if not num_speculative_tokens_per_batch_size:
        raise ValueError("num_speculative_tokens_per_batch_size must not be empty.")

    parsed_schedule: DynamicSDSchedule = []
    for entry in num_speculative_tokens_per_batch_size:
        if not isinstance(entry, list | tuple) or len(entry) != 3:
            raise ValueError(
                "Each num_speculative_tokens_per_batch_size entry must be a "
                "3-item sequence: (range_start, range_end, num_speculative_tokens)."
            )

        range_start, range_end, num_speculative_tokens = (
            int(entry[0]),
            int(entry[1]),
            int(entry[2]),
        )

        if range_start <= 0 or range_end <= 0:
            raise ValueError(
                f"Batch-size range ({range_start}, {range_end}) must be positive."
            )
        if range_start > range_end:
            raise ValueError(
                "Batch-size range start must be <= end for "
                f"({range_start}, {range_end}, {num_speculative_tokens})."
            )
        if num_speculative_tokens < 0:
            raise ValueError(
                "num_speculative_tokens_per_batch_size values must be >= 0."
            )

        parsed_schedule.append((range_start, range_end, num_speculative_tokens))

    parsed_schedule.sort(key=lambda entry: entry[0])

    previous_end = 0
    for range_start, range_end, _ in parsed_schedule:
        if range_start <= previous_end:
            raise ValueError("Batch-size ranges must be non-overlapping and sorted.")
        previous_end = range_end

    first_range_start = parsed_schedule[0][0]
    if first_range_start != 1:
        raise ValueError(
            "The first batch-size range must start at 1 so every runtime "
            "batch size has a defined schedule."
        )

    return parsed_schedule


def build_dynamic_sd_schedule_lookup(
    num_speculative_tokens_per_batch_size: object,
    vllm_max_batch_size: int,
    vllm_num_speculative_tokens: int,
) -> list[int]:
    """Expand the configured schedule into a dense batch_size -> K lookup.

    "dense_schedule" means a 1-indexed lookup table where index `batch_size`
    stores the exact K to use for that runtime batch size. This lets the
    scheduler do a simple array lookup instead of searching the configured
    ranges on every scheduling step.
    """
    if vllm_max_batch_size <= 0:
        raise ValueError("vllm_max_batch_size must be > 0.")
    if vllm_num_speculative_tokens <= 0:
        raise ValueError("vllm_num_speculative_tokens must be > 0.")

    parsed_schedule = validate_and_normalize_dynamic_sd_schedule(
        num_speculative_tokens_per_batch_size
    )

    # Index 0 is intentionally unused so that valid runtime batch sizes can be
    # looked up directly as dense_schedule[batch_size].
    dense_schedule = [0] * (vllm_max_batch_size + 1)
    next_batch_size = 1
    last_num_speculative_tokens: int | None = None

    for range_start, range_end, num_speculative_tokens in parsed_schedule:
        if range_start > next_batch_size and last_num_speculative_tokens is not None:
            # Fill any gap before the next configured range by carrying forward
            # the previous K. For example, [(1, 16, 3), (32, 128, 2)] should map
            # batch sizes 17-31 to K=3.
            for batch_size in range(
                next_batch_size,
                min(range_start, vllm_max_batch_size + 1),
            ):
                dense_schedule[batch_size] = min(
                    vllm_num_speculative_tokens,
                    last_num_speculative_tokens,
                )

        # Fill the current configured inclusive range with its K value.
        for batch_size in range(
            max(range_start, next_batch_size),
            min(range_end, vllm_max_batch_size) + 1,
        ):
            dense_schedule[batch_size] = min(
                vllm_num_speculative_tokens,
                num_speculative_tokens,
            )

        next_batch_size = max(next_batch_size, range_end + 1)
        last_num_speculative_tokens = num_speculative_tokens

        if next_batch_size > vllm_max_batch_size:
            break

    if last_num_speculative_tokens is None:
        raise ValueError(
            "num_speculative_tokens_per_batch_size must contain at least "
            "one valid batch-size range."
        )

    # Fill the tail after the final configured range by carrying forward the
    # last K through vllm_max_batch_size.
    for batch_size in range(next_batch_size, vllm_max_batch_size + 1):
        dense_schedule[batch_size] = min(
            vllm_num_speculative_tokens,
            last_num_speculative_tokens,
        )

    return dense_schedule


def validate_and_normalize_dynamic_kv_schedule(
    num_speculative_tokens_per_kv_usage: object,
) -> DynamicKVSchedule:
    """Validate and normalize a Dynamic SD KV-cache usage schedule.

    The schedule is expressed as a list of KV-cache occupancy ranges in
    `[0.0, 1.0]`:

    `[(usage_start, usage_end, num_speculative_tokens), ...]`

    At a shared boundary, the later range takes effect.
    """
    if num_speculative_tokens_per_kv_usage is None:
        raise ValueError(
            "num_speculative_tokens_per_kv_usage is required for "
            "KV-aware dynamic speculative decoding."
        )
    if not isinstance(num_speculative_tokens_per_kv_usage, list):
        raise ValueError(
            "num_speculative_tokens_per_kv_usage must be a non-empty list of "
            "(usage_start, usage_end, num_speculative_tokens) entries."
        )
    if not num_speculative_tokens_per_kv_usage:
        raise ValueError("num_speculative_tokens_per_kv_usage must not be empty.")

    parsed_schedule: DynamicKVSchedule = []
    for entry in num_speculative_tokens_per_kv_usage:
        if not isinstance(entry, list | tuple) or len(entry) != 3:
            raise ValueError(
                "Each num_speculative_tokens_per_kv_usage entry must be a "
                "3-item sequence: (usage_start, usage_end, "
                "num_speculative_tokens)."
            )
        raw_start, raw_end, raw_k = entry
        if isinstance(raw_start, bool) or isinstance(raw_end, bool):
            raise ValueError(
                "KV-usage range endpoints must be numeric values in [0.0, 1.0]."
            )
        usage_start = float(raw_start)
        usage_end = float(raw_end)
        num_speculative_tokens = int(raw_k)

        if not (math.isfinite(usage_start) and math.isfinite(usage_end)):
            raise ValueError(
                f"KV-usage range ({usage_start}, {usage_end}) must be finite."
            )
        if usage_start < 0.0 or usage_end > 1.0:
            raise ValueError(
                f"KV-usage range ({usage_start}, {usage_end}) must be within "
                "[0.0, 1.0]."
            )
        if usage_start > usage_end:
            raise ValueError(
                "KV-usage range start must be <= end for "
                f"({usage_start}, {usage_end}, {num_speculative_tokens})."
            )
        if num_speculative_tokens < 0:
            raise ValueError(
                "num_speculative_tokens_per_kv_usage values must be >= 0."
            )

        parsed_schedule.append((usage_start, usage_end, num_speculative_tokens))

    parsed_schedule.sort(key=lambda entry: (entry[0], entry[1]))

    previous_end = 0.0
    for idx, (usage_start, usage_end, _) in enumerate(parsed_schedule):
        if idx > 0 and usage_start < previous_end:
            raise ValueError("KV-usage ranges must be non-overlapping and sorted.")
        previous_end = usage_end

    if parsed_schedule[0][0] != 0.0:
        raise ValueError(
            "The first KV-usage range must start at 0.0 so every runtime "
            "KV-cache usage level has a defined schedule."
        )

    return parsed_schedule


def build_dynamic_kv_schedule_lookup(
    num_speculative_tokens_per_kv_usage: object,
    vllm_num_speculative_tokens: int,
    *,
    resolution: int = KV_USAGE_LOOKUP_RESOLUTION,
) -> list[int]:
    """Expand a KV-usage schedule into a dense O(1) lookup table.

    The returned list has `resolution + 1` entries covering `[0.0, 1.0]` at
    `1 / resolution` granularity (0.1% by default). Gaps and any tail past the
    final configured `usage_end` carry forward the preceding K value.
    """
    if vllm_num_speculative_tokens <= 0:
        raise ValueError("vllm_num_speculative_tokens must be > 0.")
    if resolution <= 0:
        raise ValueError("resolution must be > 0.")

    parsed_schedule = validate_and_normalize_dynamic_kv_schedule(
        num_speculative_tokens_per_kv_usage
    )

    # Each cap applies until the next range starts, including any gap.
    end = resolution + 1
    dense_schedule = [0] * end
    for usage_start, _, k in reversed(parsed_schedule):
        start = round(usage_start * resolution)
        cap = min(vllm_num_speculative_tokens, k)
        dense_schedule[start:end] = [cap] * (end - start)
        end = start
    return dense_schedule


def lookup_dynamic_kv_k(kv_lookup: list[int], kv_usage: float) -> int:
    """Look up the dynamic K cap for `kv_usage` in `[0.0, 1.0]` in O(1)."""
    max_idx = len(kv_lookup) - 1
    idx = int(kv_usage * max_idx + 1e-9)
    if idx < 0:
        idx = 0
    elif idx > max_idx:
        idx = max_idx
    return kv_lookup[idx]


def get_dynamic_sd_k_to_max_batch_size(
    *,
    num_speculative_tokens_per_batch_size: object | None,
    num_speculative_tokens_per_kv_usage: object | None,
    vllm_max_batch_size: int,
    vllm_num_speculative_tokens: int,
) -> dict[int, int]:
    """Return `{k: widest_batch_size}` across active batch-size and KV schedules.

    When both schedules are configured, the scheduler executes `min(k_batch, k_kv)`
    at runtime, so any `k` reachable from the KV schedule at batch size `b`
    (i.e. `min(k_batch[b], k_kv)`) keeps its widest reachable batch size for
    CUDA-graph capture.
    """
    if num_speculative_tokens_per_batch_size is not None:
        batch_lookup = build_dynamic_sd_schedule_lookup(
            num_speculative_tokens_per_batch_size,
            vllm_max_batch_size=vllm_max_batch_size,
            vllm_num_speculative_tokens=vllm_num_speculative_tokens,
        )
    else:
        batch_lookup = [0] + [vllm_num_speculative_tokens] * vllm_max_batch_size

    if num_speculative_tokens_per_kv_usage is not None:
        kv_caps = set(
            build_dynamic_kv_schedule_lookup(
                num_speculative_tokens_per_kv_usage,
                vllm_num_speculative_tokens=vllm_num_speculative_tokens,
            )
        )
    else:
        kv_caps = {vllm_num_speculative_tokens}

    # Ascending batch sizes leave the widest reachable batch for each K.
    return {
        min(k_batch, k_kv): batch_size
        for batch_size, k_batch in enumerate(batch_lookup)
        if batch_size > 0
        for k_kv in kv_caps
    }
