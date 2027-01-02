# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCM_AITER_FA defects this suite found that are not fixed yet.

Every test matching a defect's patterns is marked `xfail(strict=True)`: it
fails today, and the PR that fixes the defect deletes the entry, so the same
tests must then pass. A defect whose failure depends on memory contents is
marked non-strict instead. Patterns are pytest node ids in which `*`
matches any text; everything else, brackets included, is literal.
"""

from dataclasses import dataclass

import pytest
import regex as re


@dataclass(frozen=True)
class Defect:
    reason: str
    tests: tuple[str, ...]
    # False only where the failure depends on memory contents and so does not
    # show on every run.
    strict: bool = True


_FA = "tests/v1/attention/backends/rocm_aiter_fa/"
_CAP = _FA + "test_capabilities.py::"
_DISPATCH = _FA + "test_dispatch.py::"
_BUILDER = _FA + "test_metadata_builder.py::"
_KV_CACHE = _FA + "test_kv_cache.py::"
_FEATURE = _DISPATCH + "test_feature_in_every_phase"
_ENGINE = "tests/v1/e2e/attention/test_rocm_aiter_fa_runtime.py::"

KNOWN_DEFECTS: dict[str, Defect] = {}

KNOWN_DEFECTS["prefill-features"] = Defect(
    "AITER varlen prefill/extend drops the logits soft cap, and ALiBi "
    "positions restart in each context chunk.",
    (
        _FEATURE + "[*softcap-prefill]",
        _FEATURE + "[*softcap-extend]",
        _FEATURE + "[*softcap-mixed]",
        _FEATURE + "[*-alibi-extend]",
        _FEATURE + "[*-alibi-mixed]",
        _DISPATCH + "test_logits_soft_cap_every_phase[prefill]",
        _DISPATCH + "test_logits_soft_cap_every_phase[extend]",
        _DISPATCH + "test_logits_soft_cap_every_phase[extend-swa]",
    ),
)

KNOWN_DEFECTS["non-causal"] = Defect(
    "Non-causal extend runs with causal=True, and non-causal decode with an "
    "fp8 cache passes a bf16 query to mha_v3 (Mixed FP8 and non-FP8 tensors).",
    (
        _DISPATCH + "test_dispatch_row[fp8-D6-decode-noncausal]",
        _DISPATCH + "test_non_causal_in_every_phase[auto-extend]",
        _DISPATCH + "test_non_causal_in_every_phase[auto-mixed]",
        _DISPATCH + "test_non_causal_in_every_phase[fp8-decode]",
        _DISPATCH + "test_non_causal_in_every_phase[fp8-extend]",
        _DISPATCH + "test_non_causal_in_every_phase[fp8-mixed]",
    ),
)

KNOWN_DEFECTS["shuffle-unsupported-features"] = Defect(
    "The shuffle KV layout accepts sliding window, sinks, soft cap, ALiBi "
    "and multi-token decode, then asserts or computes wrong results at the "
    "first decode instead of refusing the config.",
    (
        _CAP + "test_shuffle_layout_rejects_window_and_sinks[shuffle-*]",
        _DISPATCH + "test_shuffle_refuses_features_it_cannot_decode[*]",
        _BUILDER + "test_shuffle_layout_refuses_multi_token_decode",
        _ENGINE + "test_shuffle_layout_refuses_sliding_window_model",
    ),
)

KNOWN_DEFECTS["shuffle-lbhnc-layout"] = Defect(
    "Under shuffle the backend lists LBHNC, but shuffle decode needs K and V "
    "as dense planes (LHBNC).",
    (
        _CAP + "test_kv_cache_layouts[shuffle]",
        _KV_CACHE + "test_every_listed_layout_gives_identical_attention[shuffle]",
    ),
)

KNOWN_DEFECTS["fp8-e5m2-declared"] = Defect(
    "fp8_e5m2 is declared, but ROCm reshape_and_cache_flash rejects it at "
    "the first KV write.",
    (
        _CAP + "test_declarations_match_flagship_model_needs",
        _CAP + "test_selector_rejects_undeclared[overrides4-kv_cache_dtype]",
    ),
)

KNOWN_DEFECTS["kv-update-bypass-frozen"] = Defect(
    "supports_kv_cache_update_bypass is computed once at import and goes "
    "stale when the shuffle toggle changes.",
    (_CAP + "test_kv_update_bypass_follows_the_shuffle_toggle",),
)

KNOWN_DEFECTS["zero-query-rows"] = Defect(
    "Rows with no query tokens (FULL CUDA graph padding, or requests an async "
    "KV connector is loading) are run as real rows: decode kernels compute "
    "them at the query/output row their query_start_loc points at, and the "
    "extend chunk planner and sliding-window gather give them context, "
    "adding chunks no real row needs.",
    (
        _DISPATCH + "test_zero_query_rows_after_real_rows[full-decode-kv-load]",
        _DISPATCH + "test_zero_query_rows_after_real_rows[sliding-decode-*]",
        _BUILDER + "test_chunk_planner_skips_rows_without_queries[*-kv-load]",
        _BUILDER + "test_sliding_window_extend_skips_rows_without_queries[kv-load]",
    ),
)

KNOWN_DEFECTS["zero-query-rows-pad-extend"] = Defect(
    "After an extend, the batch splitter counts trailing padding as a "
    "prefill with no tokens. The backend passes empty tensors to varlen "
    "attention (vllm-project/vllm#63640 B8, related to #63770).",
    tuple(
        _DISPATCH + f"test_zero_query_rows_after_real_rows[{window}-{rows}-pad-seq0]"
        for window in ("full", "sliding")
        for rows in ("under-one-chunk", "exactly-one-chunk", "many-chunks")
    ),
)

KNOWN_DEFECTS["zero-query-rows-pad-decode"] = Defect(
    "As zero-query-rows, for full-attention decode with seq_len-0 padding "
    "rows: whether the stray write lands in the checked rows depends on what "
    "the allocator left there, so the test passes on some runs.",
    (_DISPATCH + "test_zero_query_rows_after_real_rows[full-decode-pad-seq0]",),
    strict=False,
)

_MARKED = pytest.StashKey[bool]()


def _matches(nodeid: str, pattern: str) -> bool:
    regex = ".*".join(re.escape(part) for part in pattern.split("*"))
    return re.fullmatch(regex, nodeid) is not None


def mark_known_defects(items: list[pytest.Item]) -> None:
    # Called from more than one conftest, and pytest passes every collected
    # item to each of them, so mark an item at most once.
    for item in items:
        if item.stash.get(_MARKED, False):
            continue
        for defect in KNOWN_DEFECTS.values():
            if any(_matches(item.nodeid, pattern) for pattern in defect.tests):
                item.add_marker(
                    pytest.mark.xfail(strict=defect.strict, reason=defect.reason)
                )
                item.stash[_MARKED] = True
                break
