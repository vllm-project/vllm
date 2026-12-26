# SPDX-License-Identifier: Apache-2.0
"""Check KDA output projection dispatch without compiling a GPU kernel."""

import pytest


def test_paired_activation_staging(monkeypatch):
    pytest.importorskip("cutlass")
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.oproj import prepared

    monkeypatch.setattr(prepared, "_compile_producer", lambda *args: args[-1])
    monkeypatch.setattr(prepared.torch.cuda, "get_device_capability", lambda: (10, 3))
    shape = dict(
        kind="producer",
        k=1536,
        batch=12,
        tp=8,
        nb=1,
        has_delta=False,
        mla=False,
        standalone=True,
    )
    assert prepared.compile_oproj(**shape)
    for override in (
        dict(k=768),
        dict(tp=16),
        dict(batch=11),
        dict(batch=13),
        dict(mla=True),
        dict(standalone=False),
        dict(twoshot=True),
        dict(kind="producer_umma"),
    ):
        assert not prepared.compile_oproj(**(shape | override))
    monkeypatch.setattr(prepared.torch.cuda, "get_device_capability", lambda: (10, 0))
    assert not prepared.compile_oproj(**shape)
