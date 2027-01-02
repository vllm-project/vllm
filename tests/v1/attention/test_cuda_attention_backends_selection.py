# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for the CUDA non-MLA attention backend candidate list.

"ultraquant_4bit" is an accepted kv cache dtype and
UltraQuantAttentionBackend declares support for it, but neither non-MLA
candidate list in `_get_backend_priorities` contained
`AttentionBackendEnum.ULTRAQUANT`, so CUDA backend selection found zero
valid backends for `--kv-cache-dtype ultraquant_4bit`. These tests pin the
selection contract (no GPU required), mirroring the TURBOQUANT fix #40060:

* ULTRAQUANT is a candidate for every non-MLA capability bucket, causal and
  non-causal;
* the candidate list is dtype-independent (dtype filtering happens later in
  get_valid_backends), and TURBOQUANT remains directly before ULTRAQUANT;
* the MLA candidate lists are untouched.
"""

import pytest

try:
    from vllm.platforms.cuda import _get_backend_priorities
    from vllm.platforms.interface import DeviceCapability
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
except ImportError as e:  # pragma: no cover - depends on host
    pytest.skip(
        f"vLLM platform modules unavailable on this host: {e}",
        allow_module_level=True,
    )

ULTRAQUANT = AttentionBackendEnum.ULTRAQUANT
TURBOQUANT = AttentionBackendEnum.TURBOQUANT

SM89 = DeviceCapability(8, 9)
SM90 = DeviceCapability(9, 0)
SM100 = DeviceCapability(10, 0)
SM120 = DeviceCapability(12, 0)


def _non_mla_priorities(
    capability: DeviceCapability,
    kv_cache_dtype: str | None = None,
    use_non_causal: bool = False,
) -> list[AttentionBackendEnum]:
    return _get_backend_priorities(
        use_mla=False,
        device_capability=capability,
        kv_cache_dtype=kv_cache_dtype,
        use_non_causal=use_non_causal,
    )


@pytest.mark.parametrize(
    "capability", [SM89, SM90, SM100, SM120], ids=["sm89", "sm90", "sm100", "sm120"]
)
@pytest.mark.parametrize("use_non_causal", [False, True], ids=["causal", "non-causal"])
def test_ultraquant_is_candidate_for_ultraquant_4bit(capability, use_non_causal):
    priorities = _non_mla_priorities(
        capability, kv_cache_dtype="ultraquant_4bit", use_non_causal=use_non_causal
    )
    assert ULTRAQUANT in priorities


@pytest.mark.parametrize("capability", [SM89, SM100], ids=["sm89", "sm100"])
def test_candidate_list_is_dtype_independent(capability):
    """The non-MLA candidate list must not depend on kv_cache_dtype.

    The candidate list is dtype-independent: dtype filtering happens later
    in get_valid_backends. The list for "ultraquant_4bit" must therefore be
    identical to the lists for "auto" and None (the fix appends ULTRAQUANT
    unconditionally, exactly like TURBOQUANT in #40060), and TURBOQUANT
    keeps its place directly before ULTRAQUANT.
    """
    priorities_uq = _non_mla_priorities(capability, kv_cache_dtype="ultraquant_4bit")
    priorities_auto = _non_mla_priorities(capability, kv_cache_dtype="auto")
    priorities_none = _non_mla_priorities(capability, kv_cache_dtype=None)
    assert priorities_auto == priorities_none
    assert priorities_uq == priorities_auto
    assert priorities_uq.index(TURBOQUANT) == priorities_uq.index(ULTRAQUANT) - 1, (
        priorities_uq
    )


@pytest.mark.parametrize(
    "capability,head_size",
    [(SM90, 576), (SM100, 512)],
    ids=["sm90-head576", "sm100-head512"],
)
def test_mla_lists_do_not_include_ultraquant(capability, head_size):
    priorities = _get_backend_priorities(
        use_mla=True,
        device_capability=capability,
        num_heads=32,
        kv_cache_dtype=None,
        head_size=head_size,
    )
    assert ULTRAQUANT not in priorities


@pytest.mark.parametrize("capability", [SM89, SM100], ids=["sm89", "sm100"])
@pytest.mark.parametrize("use_non_causal", [False, True], ids=["causal", "non-causal"])
def test_ultraquant_is_lowest_priority(capability, use_non_causal):
    priorities = _non_mla_priorities(
        capability, kv_cache_dtype="ultraquant_4bit", use_non_causal=use_non_causal
    )
    # Lowest priority: last element, with TURBOQUANT directly before it,
    # like TURBOQUANT in #40060.
    assert priorities[-1] == ULTRAQUANT
    assert priorities[-2] == TURBOQUANT
