# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash KDA prefill through AITER FlashKDA on ROCm. Nothing here
needs a GPU: the platform and the AITER probe are faked."""

import pytest
import torch

from vllm._aiter_ops import rocm_aiter_ops
from vllm.models.glm5next.common import kda
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata


def test_rocm_flashkda_resolves_to_aiter(monkeypatch):
    """`--kda-prefill-backend flashkda` selects AITER FlashKDA on ROCm
    instead of being rejected."""
    monkeypatch.setattr(kda.current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(
        rocm_aiter_ops, "is_kda_flashkda_prefill_available", lambda: True
    )
    backend = kda._resolve_kda_prefill_backend(
        "flashkda",
        head_dim=128,
        dtype=torch.bfloat16,
        lower_bound=-5.0,
        state_dtype=torch.float32,
    )
    assert backend == "aiter_flashkda"


_AITER_0_1_31 = {"state_cache", "out", "checkpoint_offsets", "cu_seqlens_cpu"}


@pytest.mark.parametrize(
    ("arch", "params", "available"),
    [
        ("gfx950", _AITER_0_1_31, True),
        ("gfx942", _AITER_0_1_31, True),
        ("gfx90a", _AITER_0_1_31, False),
        ("gfx950", {"state_cache", "out"}, False),
        ("gfx950", set(), False),
    ],
    ids=["gfx950", "gfx942", "gfx90a", "aiter-0.1.30", "no-paged-entry"],
)
def test_rocm_flashkda_requires_gfx942_or_gfx950_and_aiter_0_1_31(
    monkeypatch, arch, params, available
):
    """`flashkda` on ROCm resolves to AITER on gfx942 and gfx950 with AITER
    v0.1.31 or later (host sequence bounds), and otherwise raises naming the
    requirement."""
    import vllm._aiter_ops as aiter_ops
    import vllm.platforms.rocm as rocm_platform

    monkeypatch.setattr(kda.current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(aiter_ops, "is_aiter_found_and_supported", lambda: True)
    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", True)
    monkeypatch.setattr(rocm_platform, "on_gfx950", lambda: arch == "gfx950")
    monkeypatch.setattr(rocm_platform, "on_gfx942", lambda: arch == "gfx942")
    monkeypatch.setattr(
        rocm_aiter_ops,
        "_kda_flashkda_prefill_params",
        staticmethod(lambda: frozenset(params)),
    )

    def resolve():
        return kda._resolve_kda_prefill_backend(
            "flashkda",
            head_dim=128,
            dtype=torch.bfloat16,
            lower_bound=-5.0,
            state_dtype=torch.float32,
        )

    if available:
        assert resolve() == "aiter_flashkda"
    else:
        with pytest.raises(RuntimeError, match="AITER >= v0.1.31"):
            resolve()


@pytest.mark.parametrize("num_spec_decodes", [0, 1], ids=["no-spec", "spec"])
def test_aiter_flashkda_runs_prefill_of_spec_steps(num_spec_decodes):
    """The prefill rows of a step with speculative-decode tokens run AITER too."""
    spec_tokens = 4 * num_spec_decodes
    metadata = GDNAttentionMetadata(
        num_prefills=2,
        num_prefill_tokens=74,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=num_spec_decodes,
        num_spec_decode_tokens=spec_tokens,
        num_actual_tokens=74 + spec_tokens,
        spec_sequence_masks=(
            torch.tensor([True] * num_spec_decodes + [False] * 2)
            if num_spec_decodes
            else None
        ),
    )
    assert kda._aiter_flashkda_runs_prefill("aiter_flashkda", metadata)
