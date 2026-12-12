# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side rules of the specialized decode's GEMM family (CPU, no kernel launch):

* `DecodeProjection` validates every row's tactic at build and refuses a missing row,
  an unknown kind, a split-K tactic the reduction length cannot take and (strict) an
  unpacked weight; the torch kinds run `torch.mm` / the stock beta-add;
* `tp_tactics` / `tp_projection` keep the TP and hybrid steps' rule: warp split-K up
  to 16 rows on a packed weight, the caller's cluster split-K tactic up to 64 rows,
  cuBLAS past them; an unpacked weight takes no warp row;
* the SP tables (`sp_policy`) cover every captured R and refuse non-SP contexts;
* the pinned cuBLASLt table (`ltpin`) is consistent;
* the shared-memory budget beside an AttnRes CTA (`BESIDE_SMEM`)."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("cutlass")
pytest.importorskip("flashinfer")

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm import (  # noqa: E402
    decode,
    ltpin,
    sp_policy,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm.warp_splitk import (  # noqa: E402
    SmemLimits,
    WarpSplitKTactic,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.shapes import (  # noqa: E402
    Context,
    Unsupported,
)

# GB300 / VR200-like limits: opt-in per CTA and per SM (bytes).
LIMITS = SmemLimits(cta=232448, sm=233472)


@pytest.fixture
def cpu_device(monkeypatch):
    """Device queries answered on the CPU (152 SMs, `LIMITS`)."""
    props = SimpleNamespace(multi_processor_count=152)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a, **k: props)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(decode, "smem_limits", lambda index: LIMITS)
    monkeypatch.setattr(sp_policy, "smem_limits", lambda index: LIMITS)


def weight(n, k):
    return torch.randn(n, k).bfloat16()


def test_split_k_problem():
    assert decode.split_k_problem((64, 64, 1, 6), 7168) is None
    assert decode.split_k_problem((128, 32, 2, 5), 7168) is None
    assert "tiles" in decode.split_k_problem((32, 64, 1, 6), 7168)
    assert "multiple" in decode.split_k_problem((64, 64, 3, 6), 7168)
    assert "shared memory" in decode.split_k_problem((128, 96, 2, 16), 7168)
    assert "not (M tile" in decode.split_k_problem((64, 64), 7168)
    # Rubin tensor-memory tactics (5+ fields) are checked by their compile.
    assert decode.split_k_problem((128, 16, 4, 4, 8), 7168) is None


def test_decode_projection_torch_kinds(cpu_device):
    w = weight(64, 256)
    tactics = {1: ("cublas", None), 4: ("cublas", None)}
    projection = decode.DecodeProjection(w, (4, 1), tactics, family="t")
    assert projection.rows == (1, 4)
    assert [projection.engine(r) for r in projection.rows] == ["cublas"] * 2
    x = torch.randn(4, 256).bfloat16()
    out = torch.empty(4, 64, dtype=torch.bfloat16)
    projection.run(x, out)
    assert torch.equal(out, torch.mm(x, w.t()))
    residual = torch.randn(4, 64).bfloat16()
    expected = residual.clone().addmm_(x, w.t())
    assert torch.equal(projection.run(x, residual=residual), expected)
    with pytest.raises(Unsupported, match="not prepared"):
        projection.run(torch.randn(2, 256).bfloat16(), out[:2])


@pytest.mark.parametrize(
    "tactics,match",
    [
        ({1: ("cublas", None)}, "no tactic"),
        ({1: ("cublas", None), 4: ("magic", None)}, "kinds"),
        ({1: ("cublas", None), 4: ("cublas", 3)}, "takes no tactic"),
        ({1: ("cublas", None), 4: ("split_k", (64, 64, 3, 6))}, "multiple"),
        ({1: ("cublas", None), 4: ("warp", (32, 8, 256, 4, 2))}, "warp tactic"),
    ],
)
def test_decode_projection_refuses(cpu_device, tactics, match):
    with pytest.raises(Unsupported, match=match):
        decode.DecodeProjection(weight(64, 7168), (1, 4), tactics)


def test_decode_projection_unpacked_weight(cpu_device):
    w = weight(64, 512)[:, :256]  # row pitch 512: not packed
    tactics = {1: ("cublas", None)}
    with pytest.raises(Unsupported, match="packed rows"):
        decode.DecodeProjection(w, (1,), tactics)
    projection = decode.DecodeProjection(w, (1,), tactics, strict=False)
    x = torch.randn(1, 256).bfloat16()
    out = torch.empty(1, 64, dtype=torch.bfloat16)
    assert torch.equal(projection.run(x, out), torch.mm(x, w.t()))
    warp = {1: ("warp", WarpSplitKTactic(16, 8, 128, 2, 2))}
    with pytest.raises(Unsupported, match="packed rows"):
        decode.DecodeProjection(w, (1,), warp, strict=False)


def test_tp_tactics(cpu_device):
    """The TP / hybrid steps' rule (the former `DecodeProjection(weight, batches,
    policies)` engine choice)."""
    n, k = 3808, 7168
    rows = (1, 8, 16, 20, 64, 65, 320)
    policies = {20: (128, 32, 2, 5), 64: (64, 64, 1, 6), 320: (64, 64, 1, 6)}
    tactics = decode.tp_tactics(torch.empty(n, k, dtype=torch.bfloat16), rows, policies)
    kinds = {r: t[0] for r, t in tactics.items()}
    assert kinds == {
        1: "warp", 8: "warp", 16: "warp", 20: "split_k", 64: "split_k",
        65: "cublas", 320: "cublas",
    }  # fmt: skip
    assert tactics[1][1] == decode.warp_tactic(1, n, k, 152)
    assert tactics[20] == ("split_k", policies[20])
    unpacked = torch.empty(n, k + 64, dtype=torch.bfloat16)[:, :k]
    kinds = {r: t[0] for r, t in decode.tp_tactics(unpacked, rows, policies).items()}
    assert kinds[1] == kinds[16] == "cublas" and kinds[20] == "split_k"
    # A warp-ineligible weight (K > 8192) skips the warp rows too.
    wide_k = torch.empty(64, 16384, dtype=torch.bfloat16)
    assert decode.tp_tactics(wide_k, (1,), {})[1] == ("cublas", None)


def sp_context(**kw):
    fields = dict(
        arch="rubin", tp=4, rank=0, dcp=4, sms=212, q=4, max_rows=512,
        max_context=131072, bf16_state=False, dp=4, ep=16, sequence_parallel=True,
        heads_per_rank=24,
    )  # fmt: skip
    fields.update(kw)
    return Context(**fields)


@pytest.mark.parametrize("kind", ["dsa_in", "q_b", "wq_b", "latent_up", "shared_gu"])
def test_sp_tactics_cover_rows(cpu_device, kind):
    shapes = {
        "dsa_in": (5344, 7168), "q_b": (4608, 1536), "wq_b": (4096, 1536),
        "latent_up": (7168, 3584), "shared_gu": (12288, 7168),
    }  # fmt: skip
    n, k = shapes[kind]
    rows = tuple(range(4, 513, 4))
    tactics = sp_policy.sp_projection_tactics(kind, n, k, rows, sp_context())
    assert sorted(tactics) == list(rows)
    for r, (name, tactic) in tactics.items():
        assert name in decode.KINDS, (r, name)
        if name == "split_k":
            assert decode.split_k_problem(tactic, k) is None, (r, tactic)
        if kind in sp_policy.TORCH_ONLY:
            assert name in decode.TORCH_KINDS, (r, name)


def test_sp_tactics_refuse(cpu_device):
    with pytest.raises(Unsupported, match="sequence parallelism"):
        sp_policy.sp_projection_tactics(
            "dsa_in", 5344, 7168, (4,), sp_context(tp=8, sequence_parallel=False)
        )
    with pytest.raises(Unsupported, match="no SP projection policy"):
        sp_policy.sp_projection_tactics("nope", 64, 64, (4,), sp_context())


def test_ltpin_table():
    for (name, rows), (hexdesc, ws) in ltpin.PINS.items():
        assert name in ltpin.SHAPES.values(), name
        assert len(hexdesc) == 128 and ws >= 0 and rows > 0, (name, rows)
    assert ltpin.DECODE_PIN_ROWS <= set(ltpin.PINS)
    assert ltpin.shape_name(5344, 7168, "bf16") == "dsa_in"
    assert ltpin.shape_name(7168, 3584, "bf16", beta=True) == "latent_up"
    assert ltpin.shape_name(7168, 3584, "bf16") is None
    measured, _ = ltpin.pin_for("q_b", 200)
    assert measured == 256  # the nearest measured rows (ties: the larger)


def test_beside_smem():
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.attn_res import kernel

    assert kernel.BESIDE_SMEM % 1024 == 0
    assert kernel.BESIDE_SMEM + kernel.SMEM_BYTES + 2 * 1024 <= 228 * 1024
    assert kernel.BESIDE_SMEM + 1024 + kernel.SMEM_BYTES + 2 * 1024 > 228 * 1024
