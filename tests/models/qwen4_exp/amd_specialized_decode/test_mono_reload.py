# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""--monokernel across weight reloads: a reload refills the views packed at build
in place (captured CUDA graphs keep their addresses), and the launches compile in
a daemonic process (an engine worker started by a Ray actor)."""

import multiprocessing

import pytest
import torch

from vllm.models.qwen4_exp.amd.specialized_decode import runtime


def test_refill_keeps_addresses():
    param = torch.zeros(4)
    old = {"fmt": "bf16", "w": torch.zeros(2, 3), "p": param, "rows": [torch.zeros(5)]}
    new = {"fmt": "bf16", "w": torch.ones(2, 3), "p": param, "rows": [torch.ones(5)]}
    ptrs = [old["w"].data_ptr(), old["rows"][0].data_ptr()]

    # `p` aliases the same storage, so only `w` and `rows[0]` are copied
    assert runtime._refill(old, new, "views") == (6 + 5) * 4
    assert [old["w"].data_ptr(), old["rows"][0].data_ptr()] == ptrs
    assert torch.equal(old["w"], new["w"])
    assert torch.equal(old["rows"][0], new["rows"][0])


@pytest.mark.parametrize(
    "new, match",
    [
        ({"w": torch.ones(3, 2), "fmt": "bf16"}, r"views\.w changed layout"),
        ({"w": torch.ones(2, 3, dtype=torch.float16), "fmt": "bf16"}, "layout"),
        ({"w": torch.ones(2, 3)}, "keys changed"),
        ({"w": torch.ones(2, 3), "fmt": "mxfp4"}, r"views\.fmt changed"),
    ],
)
def test_refill_rejects_a_changed_layout(new, match):
    old = {"w": torch.zeros(2, 3), "fmt": "bf16"}
    with pytest.raises(ValueError, match=match):
        runtime._refill(old, new, "views")


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName,
    reason="gfx950 only",
)
def test_precompile_in_a_daemonic_process():
    pytest.importorskip("flydsl")
    from vllm.models.qwen4_exp.amd.specialized_decode.mono.config import MonoBuild

    key = MonoBuild(plan="gdn", nreq=1, ntok=1, moe="bf16")
    proc = multiprocessing.get_context("spawn").Process(
        target=runtime.precompile, args=([key],), daemon=True
    )
    proc.start()
    proc.join(timeout=600)
    assert proc.exitcode == 0
