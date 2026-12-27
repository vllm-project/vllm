# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash KDA prefill through AITER FlashKDA on ROCm. Nothing here
needs a GPU: the platform and the AITER probe are faked."""

import importlib.metadata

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


@pytest.mark.parametrize(
    ("arch", "aiter_version", "available"),
    [
        ("gfx950", "0.1.34", True),
        ("gfx942", "0.1.34", True),
        ("gfx90a", "0.1.34", False),
        ("gfx950", "0.1.35.dev3+g1234567", True),
        ("gfx950", "0.1.100", True),
        ("gfx950", "0.1.33", False),
        ("gfx950", None, False),
    ],
    ids=[
        "gfx950",
        "gfx942",
        "gfx90a",
        "newer-build",
        "three-digit-patch",
        "aiter-0.1.33",
        "no-aiter",
    ],
)
def test_rocm_flashkda_requires_gfx942_or_gfx950_and_aiter_0_1_34(
    request, monkeypatch, arch, aiter_version, available
):
    """`flashkda` on ROCm resolves to AITER on gfx942 and gfx950 with AITER
    v0.1.34 or later (ROCm/aiter#9838, gfx950's long-prefill fix), and
    otherwise raises naming the requirement."""
    import vllm._aiter_ops as aiter_ops
    import vllm.platforms.rocm as rocm_platform

    monkeypatch.setattr(kda.current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(aiter_ops, "is_aiter_found_and_supported", lambda: True)
    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", True)
    monkeypatch.setattr(rocm_platform, "on_gfx950", lambda: arch == "gfx950")
    monkeypatch.setattr(rocm_platform, "on_gfx942", lambda: arch == "gfx942")

    def version(name):
        assert name == "amd-aiter"
        if aiter_version is None:
            raise importlib.metadata.PackageNotFoundError(name)
        return aiter_version

    monkeypatch.setattr(aiter_ops.importlib.metadata, "version", version)
    has_fix = rocm_aiter_ops._aiter_has_kda_flashkda_long_prefill_fix
    has_fix.cache_clear()
    request.addfinalizer(has_fix.cache_clear)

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
        with pytest.raises(RuntimeError, match="AITER >= v0.1.34"):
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
