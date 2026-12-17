# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Chunked GDN prefill kernels and their FLA dispatch."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from vllm.model_executor.layers.mamba.ops import gdn_chunk
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops import (
    chunk_delta_h,
    chunk_scaled_dot_kkt,
)
from vllm.third_party.flash_linear_attention.ops.chunk import (
    chunk_gated_delta_rule,
)
from vllm.third_party.flash_linear_attention.ops.chunk_o import chunk_fwd_o
from vllm.third_party.flash_linear_attention.ops.chunk_scaled_dot_kkt import (
    chunk_scaled_dot_kkt_fwd,
)
from vllm.third_party.flash_linear_attention.ops.index import (
    prepare_chunk_indices,
    prepare_chunk_offsets,
)
from vllm.third_party.flash_linear_attention.ops.solve_tril import solve_tril
from vllm.third_party.flash_linear_attention.ops.wy_fast import recompute_w_u_fwd

CHUNK_SIZE = 64
GDN_CHUNK_OPS = (
    "gdn_kkt_fwd",
    "gdn_recompute_wu",
    "gdn_chunk_o",
    "gdn_delta_h",
)


def _gdn_chunk_target_platform() -> bool:
    try:
        return bool(
            current_platform.is_cuda()
            and current_platform.has_device_capability((7, 5))
        )
    except Exception:
        return False


def _gdn_chunk_ready() -> bool:
    if not _gdn_chunk_target_platform():
        return False
    try:
        device_index = torch.accelerator.current_device_index()
        return bool(
            gdn_chunk._gdn_chunk_ops_available()
            and hasattr(torch.ops._C, "gdn_chunk_kernel_supported")
            and gdn_chunk.gdn_chunk_available(device_index)
        )
    except Exception:
        return False


GDN_CHUNK_TARGET_PLATFORM = _gdn_chunk_target_platform()
GDN_CHUNK_READY = _gdn_chunk_ready()
requires_gdn_chunk = pytest.mark.skipif(
    not GDN_CHUNK_READY,
    reason="needs a supported CUDA device with the native GDN chunk ops built",
)


# VLLM_GDN_CHUNK_FORCE_SCALAR only switches the bfloat16 kernels to the scalar
# fallback; float16 always uses its WMMA path.
_GDN_FORCE_SCALAR_CASES = (
    pytest.param(torch.float16, False, id="float16"),
    pytest.param(torch.bfloat16, False, id="bfloat16"),
    pytest.param(torch.bfloat16, True, id="bfloat16-force-scalar"),
)


def _set_force_scalar_env(monkeypatch: pytest.MonkeyPatch, force_scalar: bool) -> None:
    if force_scalar:
        monkeypatch.setenv("VLLM_GDN_CHUNK_FORCE_SCALAR", "1")
    else:
        monkeypatch.delenv("VLLM_GDN_CHUNK_FORCE_SCALAR", raising=False)


class _FakePlatform:
    def __init__(self, capability: tuple[int, int], is_cuda: bool = True) -> None:
        self.capability = capability
        self._is_cuda = is_cuda

    def is_cuda(self) -> bool:
        return self._is_cuda

    def get_device_capability(self, device_id: int = 0) -> tuple[int, int]:
        return self.capability

    def has_device_capability(
        self, capability: tuple[int, int] | int, device_id: int = 0
    ) -> bool:
        required = (
            capability
            if isinstance(capability, tuple)
            else (capability // 10, capability % 10)
        )
        return self.capability >= required


def _chunk_cumsum(
    g: torch.Tensor, cu_seqlens: torch.Tensor, chunk_size: int = CHUNK_SIZE
) -> torch.Tensor:
    out = torch.empty_like(g)
    for start, end in zip(
        cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist(), strict=True
    ):
        for chunk_start in range(start, end, chunk_size):
            chunk_end = min(chunk_start + chunk_size, end)
            out[:, chunk_start:chunk_end] = g[:, chunk_start:chunk_end].cumsum(dim=1)
    return out


def _make_ctx(
    seq_lens: list[int],
    *,
    num_v_heads: int = 2,
    num_k_heads: int = 1,
    head_k: int = 128,
    head_v: int = 128,
    dtype: torch.dtype = torch.float16,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    device = torch.device("cuda")
    torch.manual_seed(seed)
    num_tokens = sum(seq_lens)
    starts = [0, *torch.tensor(seq_lens).cumsum(0).tolist()]
    cu_seqlens = torch.tensor(starts, dtype=torch.int32, device=device)
    chunk_indices = prepare_chunk_indices(cu_seqlens, CHUNK_SIZE)
    chunk_offsets = prepare_chunk_offsets(cu_seqlens, CHUNK_SIZE)
    chunks = chunk_indices.shape[0]
    q = F.normalize(
        torch.randn(1, num_tokens, num_k_heads, head_k, device=device),
        dim=-1,
    ).to(dtype)
    k = F.normalize(
        torch.randn(1, num_tokens, num_k_heads, head_k, device=device),
        dim=-1,
    ).to(dtype)
    v = torch.randn(1, num_tokens, num_v_heads, head_v, device=device).to(dtype)
    g = F.logsigmoid(torch.randn(1, num_tokens, num_v_heads, device=device)).float()
    beta = torch.sigmoid(torch.randn(1, num_tokens, num_v_heads, device=device)).float()
    return {
        "q": q,
        "k": k,
        "v": v,
        "g": g,
        "g_cum": _chunk_cumsum(g, cu_seqlens),
        "beta": beta,
        "cu_seqlens": cu_seqlens,
        "chunk_indices": chunk_indices,
        "chunk_offsets": chunk_offsets,
        "A": torch.empty(
            1, num_tokens, num_v_heads, CHUNK_SIZE, dtype=torch.float32, device=device
        ),
        "A_inv": torch.empty(
            1, num_tokens, num_v_heads, CHUNK_SIZE, dtype=dtype, device=device
        ),
        "w": torch.empty(
            1, num_tokens, num_v_heads, head_k, dtype=dtype, device=device
        ),
        "u": torch.empty(
            1, num_tokens, num_v_heads, head_v, dtype=dtype, device=device
        ),
        "h": torch.empty(
            1,
            chunks,
            num_v_heads,
            head_v,
            head_k,
            dtype=dtype,
            device=device,
        ),
        "v_new": torch.empty(
            1, num_tokens, num_v_heads, head_v, dtype=dtype, device=device
        ),
        "h0": torch.randn(
            len(seq_lens),
            num_v_heads,
            head_v,
            head_k,
            dtype=torch.float32,
            device=device,
        ),
        "ht": torch.empty(
            len(seq_lens),
            num_v_heads,
            head_v,
            head_k,
            dtype=torch.float32,
            device=device,
        ),
        "o": torch.empty(
            1, num_tokens, num_v_heads, head_v, dtype=dtype, device=device
        ),
    }


def _noncontiguous(t: torch.Tensor) -> torch.Tensor:
    buf = torch.empty(*t.shape[:-1], t.shape[-1] * 2, dtype=t.dtype, device=t.device)
    out = buf[..., ::2]
    out.copy_(t)
    return out


def _misaligned(t: torch.Tensor) -> torch.Tensor:
    buf = torch.empty(t.numel() + 8, dtype=t.dtype, device=t.device)
    out = buf[1 : 1 + t.numel()].view_as(t)
    out.copy_(t)
    return out


def _run_e2e(
    ctx: dict[str, torch.Tensor],
    *,
    initial_state: torch.Tensor | None,
    output_final_state: bool = True,
    scale: float = 128**-0.5,
):
    with torch.inference_mode():
        return chunk_gated_delta_rule(
            ctx["q"],
            ctx["k"],
            ctx["v"],
            ctx["g"],
            ctx["beta"],
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=ctx["cu_seqlens"],
        )


def test_gdn_chunk_available_checks_capability_and_ops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if GDN_CHUNK_TARGET_PLATFORM:
        missing = [op for op in GDN_CHUNK_OPS if not hasattr(torch.ops._C, op)]
        if not missing:
            assert hasattr(torch.ops._C, "gdn_chunk_kernel_supported")
            device_index = torch.accelerator.current_device_index()
            assert gdn_chunk._gdn_chunk_kernels_loaded(device_index) == bool(
                torch.ops._C.gdn_chunk_kernel_supported(device_index)
            )
            assert not torch.ops._C.gdn_chunk_kernel_supported(-1)
            assert not torch.ops._C.gdn_chunk_kernel_supported(1 << 20)
        else:
            assert not gdn_chunk.gdn_chunk_available()

    for capability in ((6, 1), (7, 0)):
        monkeypatch.setattr(gdn_chunk, "current_platform", _FakePlatform(capability))
        monkeypatch.setattr(gdn_chunk, "_gdn_chunk_ops_available", lambda: True)
        monkeypatch.setattr(
            gdn_chunk, "_gdn_chunk_kernels_loaded", lambda device_id: True
        )
        assert not gdn_chunk.gdn_chunk_available()
    for capability in ((7, 5), (8, 0), (9, 0)):
        monkeypatch.setattr(gdn_chunk, "current_platform", _FakePlatform(capability))
        monkeypatch.setattr(gdn_chunk, "_gdn_chunk_ops_available", lambda: True)
        monkeypatch.setattr(
            gdn_chunk, "_gdn_chunk_kernels_loaded", lambda device_id: True
        )
        assert gdn_chunk.gdn_chunk_available()
        monkeypatch.setattr(gdn_chunk, "_gdn_chunk_ops_available", lambda: False)
        assert not gdn_chunk.gdn_chunk_available()
        monkeypatch.setattr(gdn_chunk, "_gdn_chunk_ops_available", lambda: True)
        monkeypatch.setattr(
            gdn_chunk, "_gdn_chunk_kernels_loaded", lambda device_id: False
        )
        assert not gdn_chunk.gdn_chunk_available()
    monkeypatch.setattr(gdn_chunk, "_gdn_chunk_ops_available", lambda: True)
    monkeypatch.setattr(gdn_chunk, "_gdn_chunk_kernels_loaded", lambda device_id: True)
    monkeypatch.setattr(
        gdn_chunk,
        "current_platform",
        _FakePlatform((8, 0), is_cuda=False),
    )
    assert not gdn_chunk.gdn_chunk_available()


def test_gdn_chunk_force_scalar_env_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm import envs

    for value in ("1", "true", "TRUE", "True"):
        monkeypatch.setenv("VLLM_GDN_CHUNK_FORCE_SCALAR", value)
        assert envs.VLLM_GDN_CHUNK_FORCE_SCALAR is True
    for value in ("0", "false", "False", "", "invalid"):
        monkeypatch.setenv("VLLM_GDN_CHUNK_FORCE_SCALAR", value)
        assert envs.VLLM_GDN_CHUNK_FORCE_SCALAR is False
    monkeypatch.delenv("VLLM_GDN_CHUNK_FORCE_SCALAR", raising=False)
    assert envs.VLLM_GDN_CHUNK_FORCE_SCALAR is False


@requires_gdn_chunk
def test_bfloat16_force_scalar_env_selects_scalar_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_GDN_CHUNK_FORCE_SCALAR", "true")
    ctx = _make_ctx([65], num_v_heads=2, num_k_heads=1, dtype=torch.bfloat16)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        gdn_chunk.kkt(
            ctx["k"],
            ctx["beta"],
            ctx["g_cum"],
            ctx["A"],
            ctx["cu_seqlens"],
            ctx["chunk_indices"],
        )
        torch.accelerator.synchronize()
    names = [event.key for event in prof.key_averages()]
    assert any("gdn_kkt_fwd_bfloat16_kernel" in name for name in names)
    assert not any("gdn_kkt_fwd_bfloat16_wmma_kernel" in name for name in names)


def test_supported_rejects_non_cuda_inputs_without_ops() -> None:
    # CPU tensors must be rejected before querying device capability.
    q = torch.zeros(1, 64, 1, 128, dtype=torch.float16)
    k = torch.zeros_like(q)
    v = torch.zeros(1, 64, 2, 128, dtype=torch.float16)
    g = torch.zeros(1, 64, 2, dtype=torch.float32)
    beta = torch.zeros_like(g)
    A = torch.zeros(2, 64, 2, 64, dtype=torch.float32)
    h = torch.zeros(1, 1, 2, 128, 128, dtype=torch.float16)
    o = torch.zeros_like(v)
    w = torch.zeros(1, 64, 2, 128, dtype=torch.float16)
    u = torch.zeros_like(w)
    v_new = torch.zeros_like(v)
    cu = torch.tensor([0, 64], dtype=torch.int32)
    ci = torch.tensor([[0, 0]], dtype=torch.int32)
    co = torch.tensor([0, 1], dtype=torch.int32)
    h0 = torch.zeros(1, 2, 128, 128, dtype=torch.float32)
    ht = torch.empty_like(h0)
    assert not gdn_chunk.kkt_supported(k, beta, g, A, cu, ci)
    assert not gdn_chunk.recompute_wu_supported(k, v, beta, g, A.half(), w, u, cu, ci)
    assert not gdn_chunk.chunk_fwd_o_supported(q, k, v, h, g, o, cu, ci)
    assert not gdn_chunk.delta_h_supported(k, w, u, g, h, v_new, h0, ht, cu, co, ci)


@requires_gdn_chunk
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_supported_accepts_valid_qwen4_layout(dtype: torch.dtype) -> None:
    ctx = _make_ctx([65, 137], num_v_heads=16, num_k_heads=8, dtype=dtype)
    kkt_args = (
        ctx["k"],
        ctx["beta"],
        ctx["g_cum"],
        ctx["A"],
        ctx["cu_seqlens"],
        ctx["chunk_indices"],
    )
    assert gdn_chunk.kkt_supported(*kkt_args)
    gdn_chunk.kkt(*kkt_args)
    assert gdn_chunk.recompute_wu_supported(
        ctx["k"],
        ctx["v"],
        ctx["beta"],
        ctx["g_cum"],
        ctx["A_inv"],
        ctx["w"],
        ctx["u"],
        ctx["cu_seqlens"],
        ctx["chunk_indices"],
    )
    assert gdn_chunk.delta_h_supported(
        ctx["k"],
        ctx["w"],
        ctx["u"],
        ctx["g_cum"],
        ctx["h"],
        ctx["v_new"],
        ctx["h0"],
        ctx["ht"],
        ctx["cu_seqlens"],
        ctx["chunk_offsets"],
        ctx["chunk_indices"],
    )
    assert gdn_chunk.delta_h_supported(
        ctx["k"],
        ctx["w"],
        ctx["u"],
        ctx["g_cum"],
        ctx["h"],
        ctx["v_new"],
        None,
        None,
        ctx["cu_seqlens"],
        ctx["chunk_offsets"].to(torch.int64),
        ctx["chunk_indices"],
    )
    assert gdn_chunk.chunk_fwd_o_supported(
        ctx["q"],
        ctx["k"],
        ctx["v"],
        ctx["h"],
        ctx["g_cum"],
        ctx["o"],
        ctx["cu_seqlens"],
        ctx["chunk_indices"],
    )


@requires_gdn_chunk
def test_kkt_rejects_unsupported_inputs() -> None:
    ctx = _make_ctx([65], num_v_heads=2, num_k_heads=1)
    valid = [
        ctx["k"],
        ctx["beta"],
        ctx["g_cum"],
        ctx["A"],
        ctx["cu_seqlens"],
        ctx["chunk_indices"],
    ]
    ctx64 = _make_ctx([65], num_v_heads=2, num_k_heads=1, head_k=64, head_v=64)
    ctx_bad_heads = _make_ctx([65], num_v_heads=3, num_k_heads=2)
    cases = [
        [ctx["k"].float(), *valid[1:]],
        [valid[0], ctx["beta"].half(), *valid[2:]],
        [valid[0], valid[1], valid[2].half(), *valid[3:]],
        [valid[0], valid[1], valid[2], ctx["A"].half(), *valid[4:]],
        [ctx["k"].clone().requires_grad_(True), *valid[1:]],
        [_noncontiguous(ctx["k"]), *valid[1:]],
        [_misaligned(ctx["k"]), *valid[1:]],
        [ctx["k"].cpu(), *valid[1:]],
        [*valid[:4], ctx["cu_seqlens"].to(torch.int64), valid[5]],
        [*valid[:5], torch.zeros(2, 3, dtype=torch.int32, device="cuda")],
        [
            ctx64["k"],
            ctx64["beta"],
            ctx64["g_cum"],
            ctx64["A"],
            ctx64["cu_seqlens"],
            ctx64["chunk_indices"],
        ],
        [
            ctx_bad_heads["k"],
            ctx_bad_heads["beta"],
            ctx_bad_heads["g_cum"],
            ctx_bad_heads["A"],
            ctx_bad_heads["cu_seqlens"],
            ctx_bad_heads["chunk_indices"],
        ],
        [valid[0], valid[1][:, :-1], *valid[2:]],
        [valid[0], valid[1], valid[2][:, :-1], *valid[3:]],
        [
            valid[0],
            valid[1],
            valid[2],
            torch.empty(1, 65, 2, 32, dtype=torch.float32, device="cuda"),
            *valid[4:],
        ],
    ]
    for i, args in enumerate(cases):
        assert not gdn_chunk.kkt_supported(*args), f"case {i}"
        with pytest.raises(ValueError, match="unsupported"):
            gdn_chunk.kkt(*args)


@requires_gdn_chunk
def test_recompute_wu_rejects_unsupported_inputs() -> None:
    ctx = _make_ctx([65], num_v_heads=2, num_k_heads=1)
    valid = [
        ctx["k"],
        ctx["v"],
        ctx["beta"],
        ctx["g_cum"],
        ctx["A_inv"],
        ctx["w"],
        ctx["u"],
        ctx["cu_seqlens"],
        ctx["chunk_indices"],
    ]
    ctx64 = _make_ctx([65], num_v_heads=2, num_k_heads=1, head_k=64, head_v=64)
    ctx_bad_heads = _make_ctx([65], num_v_heads=3, num_k_heads=2)
    ctx_bf16 = _make_ctx([65], num_v_heads=2, num_k_heads=1, dtype=torch.bfloat16)
    bf16_valid = [
        ctx_bf16["k"],
        ctx_bf16["v"],
        ctx_bf16["beta"],
        ctx_bf16["g_cum"],
        ctx_bf16["A_inv"],
        ctx_bf16["w"],
        ctx_bf16["u"],
        ctx_bf16["cu_seqlens"],
        ctx_bf16["chunk_indices"],
    ]
    assert gdn_chunk.recompute_wu_supported(*bf16_valid)
    cases = [
        [ctx["k"].float(), *valid[1:]],
        [valid[0], ctx["v"].float(), *valid[2:]],
        [bf16_valid[0], valid[1], *bf16_valid[2:]],
        [*bf16_valid[:4], valid[4], *bf16_valid[5:]],
        [*bf16_valid[:6], valid[6], *bf16_valid[7:]],
        [valid[0], valid[1], ctx["beta"].half(), *valid[3:]],
        [valid[0], valid[1], valid[2], valid[3].half(), *valid[4:]],
        [*valid[:4], ctx["A"].float(), *valid[5:]],
        [
            *valid[:4],
            torch.empty(1, 65, 2, 32, dtype=ctx["A_inv"].dtype, device="cuda"),
            *valid[5:],
        ],
        [*valid[:5], ctx["w"].float(), *valid[6:]],
        [*valid[:6], ctx["u"].float(), *valid[7:]],
        [*valid[:4], ctx["A_inv"], valid[5][:, :-1], valid[6], *valid[7:]],
        [*valid[:4], ctx["A_inv"], valid[5], valid[6][:, :-1], *valid[7:]],
        [valid[0], _misaligned(ctx["v"]), *valid[2:]],
        [valid[0], _noncontiguous(ctx["v"]), *valid[2:]],
        [*valid[:4], ctx["A_inv"].clone().requires_grad_(True), *valid[5:]],
        [*valid[:7], ctx["cu_seqlens"].to(torch.int64), valid[8]],
        [
            ctx64["k"],
            ctx64["v"],
            ctx64["beta"],
            ctx64["g_cum"],
            ctx64["A_inv"],
            ctx64["w"],
            ctx64["u"],
            ctx64["cu_seqlens"],
            ctx64["chunk_indices"],
        ],
        [
            ctx_bad_heads["k"],
            ctx_bad_heads["v"],
            ctx_bad_heads["beta"],
            ctx_bad_heads["g_cum"],
            ctx_bad_heads["A_inv"],
            ctx_bad_heads["w"],
            ctx_bad_heads["u"],
            ctx_bad_heads["cu_seqlens"],
            ctx_bad_heads["chunk_indices"],
        ],
    ]
    for i, args in enumerate(cases):
        assert not gdn_chunk.recompute_wu_supported(*args), f"case {i}"
        with pytest.raises(ValueError, match="unsupported"):
            gdn_chunk.recompute_wu(*args)


@requires_gdn_chunk
def test_chunk_o_rejects_unsupported_inputs() -> None:
    ctx = _make_ctx([65], num_v_heads=2, num_k_heads=1)
    valid = [
        ctx["q"],
        ctx["k"],
        ctx["v"],
        ctx["h"],
        ctx["g_cum"],
        ctx["o"],
        ctx["cu_seqlens"],
        ctx["chunk_indices"],
    ]
    ctx64 = _make_ctx([65], num_v_heads=2, num_k_heads=1, head_k=64, head_v=64)
    ctx_bad_heads = _make_ctx([65], num_v_heads=3, num_k_heads=2)
    ctx_bf16 = _make_ctx([65], num_v_heads=2, num_k_heads=1, dtype=torch.bfloat16)
    bf16_valid = [
        ctx_bf16["q"],
        ctx_bf16["k"],
        ctx_bf16["v"],
        ctx_bf16["h"],
        ctx_bf16["g_cum"],
        ctx_bf16["o"],
        ctx_bf16["cu_seqlens"],
        ctx_bf16["chunk_indices"],
    ]
    assert gdn_chunk.chunk_fwd_o_supported(*bf16_valid)
    cases = [
        [ctx["q"].float(), *valid[1:]],
        [valid[0], ctx["k"].float(), *valid[2:]],
        [bf16_valid[0], valid[1], *bf16_valid[2:]],
        [bf16_valid[0], bf16_valid[1], valid[2], *bf16_valid[3:]],
        [*bf16_valid[:3], valid[3], *bf16_valid[4:]],
        [*bf16_valid[:5], valid[5], *bf16_valid[6:]],
        [valid[0], valid[1], ctx["v"].float(), *valid[3:]],
        [valid[0], valid[1], valid[2], ctx["h"].float(), *valid[4:]],
        [*valid[:4], ctx["g_cum"].half(), *valid[5:]],
        [*valid[:5], ctx["o"].float(), *valid[6:]],
        [
            ctx["q"].clone().requires_grad_(True),
            *valid[1:],
        ],
        [_noncontiguous(ctx["q"]), *valid[1:]],
        [*valid[:5], _misaligned(ctx["o"]), *valid[6:]],
        [valid[0], valid[1], valid[2], valid[3][:, :-1], *valid[4:]],
        [*valid[:4], ctx["g_cum"][:, :-1], *valid[5:]],
        [
            *valid[:5],
            torch.empty(1, 65, 2, 64, dtype=torch.float16, device="cuda"),
            *valid[6:],
        ],
        [*valid[:6], ctx["cu_seqlens"].to(torch.int64), valid[7]],
        [*valid[:7], torch.zeros(2, 3, dtype=torch.int32, device="cuda")],
        [
            ctx64["q"],
            ctx64["k"],
            ctx64["v"],
            ctx64["h"],
            ctx64["g_cum"],
            ctx64["o"],
            ctx64["cu_seqlens"],
            ctx64["chunk_indices"],
        ],
        [
            ctx_bad_heads["q"],
            ctx_bad_heads["k"],
            ctx_bad_heads["v"],
            ctx_bad_heads["h"],
            ctx_bad_heads["g_cum"],
            ctx_bad_heads["o"],
            ctx_bad_heads["cu_seqlens"],
            ctx_bad_heads["chunk_indices"],
        ],
        [ctx["q"].cpu(), *valid[1:]],
    ]
    for i, args in enumerate(cases):
        assert not gdn_chunk.chunk_fwd_o_supported(*args), f"case {i}"
        with pytest.raises(ValueError, match="unsupported"):
            gdn_chunk.chunk_fwd_o(*args, 128**-0.5)
    assert not gdn_chunk.chunk_fwd_o_supported(*valid, chunk_size=32)
    with pytest.raises(ValueError, match="unsupported"):
        gdn_chunk.chunk_fwd_o(*valid, 128**-0.5, chunk_size=32)


@requires_gdn_chunk
def test_delta_h_rejects_unsupported_inputs() -> None:
    ctx = _make_ctx([65], num_v_heads=2, num_k_heads=1)
    valid = [
        ctx["k"],
        ctx["w"],
        ctx["u"],
        ctx["g_cum"],
        ctx["h"],
        ctx["v_new"],
        ctx["h0"],
        ctx["ht"],
        ctx["cu_seqlens"],
        ctx["chunk_offsets"],
        ctx["chunk_indices"],
    ]
    ctx64 = _make_ctx([65], num_v_heads=2, num_k_heads=1, head_k=64, head_v=64)
    ctx_bad_heads = _make_ctx([65], num_v_heads=3, num_k_heads=2)
    ctx_bf16 = _make_ctx([65], num_v_heads=2, num_k_heads=1, dtype=torch.bfloat16)
    bf16_valid = [
        ctx_bf16["k"],
        ctx_bf16["w"],
        ctx_bf16["u"],
        ctx_bf16["g_cum"],
        ctx_bf16["h"],
        ctx_bf16["v_new"],
        ctx_bf16["h0"],
        ctx_bf16["ht"],
        ctx_bf16["cu_seqlens"],
        ctx_bf16["chunk_offsets"],
        ctx_bf16["chunk_indices"],
    ]
    assert gdn_chunk.delta_h_supported(*bf16_valid)
    assert gdn_chunk.delta_h_supported(
        *bf16_valid[:6],
        ctx_bf16["h0"].to(torch.bfloat16),
        *bf16_valid[7:],
    )
    assert gdn_chunk.delta_h_supported(*bf16_valid[:6], None, None, *bf16_valid[8:])
    assert gdn_chunk.delta_h_supported(
        *bf16_valid[:6],
        ctx_bf16["h0"].to(torch.float16),
        *bf16_valid[7:],
    )
    assert not gdn_chunk.delta_h_supported(
        *bf16_valid[:6],
        ctx_bf16["h0"].to(torch.float64),
        *bf16_valid[7:],
    )
    for kwargs in (
        {"save_new_value": False},
        {"gk": ctx["g"]},
        {"use_exp2": True},
    ):
        assert not gdn_chunk.delta_h_supported(*valid, **kwargs)

    checkpoint_state = torch.zeros_like(ctx["h0"])
    checkpoint_offsets = torch.tensor([64], dtype=torch.int32, device="cuda")
    assert gdn_chunk.delta_h_supported(
        *valid,
        checkpoint_state=checkpoint_state,
        checkpoint_offsets=checkpoint_offsets,
    )
    assert gdn_chunk.delta_h_supported(
        *valid,
        checkpoint_state=checkpoint_state.to(torch.float16),
        checkpoint_offsets=checkpoint_offsets,
    )
    assert gdn_chunk.delta_h_supported(
        *valid,
        checkpoint_state=checkpoint_state,
        checkpoint_offsets=checkpoint_offsets.to(torch.int64),
    )
    for kwargs in (
        {"checkpoint_state": checkpoint_state},
        {"checkpoint_offsets": checkpoint_offsets},
        {
            "checkpoint_state": checkpoint_state.to(torch.float64),
            "checkpoint_offsets": checkpoint_offsets,
        },
        {
            "checkpoint_state": checkpoint_state.transpose(-1, -2),
            "checkpoint_offsets": checkpoint_offsets,
        },
        {
            "checkpoint_state": checkpoint_state.clone().requires_grad_(True),
            "checkpoint_offsets": checkpoint_offsets,
        },
        {
            "checkpoint_state": checkpoint_state[:, :1],
            "checkpoint_offsets": checkpoint_offsets,
        },
        {
            "checkpoint_state": checkpoint_state,
            "checkpoint_offsets": checkpoint_offsets.to(torch.int16),
        },
        {
            "checkpoint_state": checkpoint_state,
            "checkpoint_offsets": checkpoint_offsets.repeat(2),
        },
    ):
        assert not gdn_chunk.delta_h_supported(*valid, **kwargs)
        with pytest.raises(ValueError, match="unsupported"):
            gdn_chunk.delta_h(*valid, **kwargs)

    cases = [
        [ctx["k"].float(), *valid[1:]],
        [valid[0], ctx["w"].float(), *valid[2:]],
        [valid[0], valid[1], ctx["u"].float(), *valid[3:]],
        [bf16_valid[0], valid[1], *bf16_valid[2:]],
        [bf16_valid[0], bf16_valid[1], valid[2], *bf16_valid[3:]],
        [*bf16_valid[:4], valid[4], *bf16_valid[5:]],
        [*bf16_valid[:5], valid[5], *bf16_valid[6:]],
        [*bf16_valid[:6], valid[6].to(torch.float64), *bf16_valid[7:]],
        [*valid[:3], ctx["g_cum"].half(), *valid[4:]],
        [*valid[:4], ctx["h"].float(), *valid[5:]],
        [*valid[:4], valid[4][:, :-1], *valid[5:]],
        [*valid[:4], _misaligned(ctx["h"]), *valid[5:]],
        [*valid[:5], ctx["v_new"].float(), *valid[6:]],
        [*valid[:5], None, *valid[6:]],
        [*valid[:5], _misaligned(ctx["v_new"]), *valid[6:]],
        [*valid[:6], ctx["h0"].to(torch.float64), *valid[7:]],
        [*valid[:6], ctx["h0"][:-1], *valid[7:]],
        [*valid[:6], _noncontiguous(ctx["h0"]), *valid[7:]],
        [*valid[:6], ctx["h0"].clone().requires_grad_(True), *valid[7:]],
        [*valid[:7], ctx["ht"].half(), *valid[8:]],
        [*valid[:7], ctx["ht"][:-1], *valid[8:]],
        [*valid[:7], _noncontiguous(ctx["ht"]), *valid[8:]],
        [*valid[:7], ctx["ht"].clone().requires_grad_(True), *valid[8:]],
        [*valid[:8], ctx["cu_seqlens"].to(torch.int64), *valid[9:]],
        [*valid[:9], ctx["chunk_offsets"].float(), valid[10]],
        [*valid[:9], ctx["chunk_offsets"][:-1], valid[10]],
        [*valid[:10], ctx["chunk_indices"].to(torch.int64)],
        [
            *valid[:10],
            torch.zeros(2, 3, dtype=torch.int32, device="cuda"),
        ],
        [*valid[:10], ctx["chunk_indices"][:1]],
        [
            *valid[:4],
            torch.empty(
                1,
                0,
                ctx["h"].shape[2],
                128,
                128,
                dtype=ctx["h"].dtype,
                device="cuda",
            ),
            *valid[5:10],
            torch.empty(0, 2, dtype=torch.int32, device="cuda"),
        ],
        [*valid[:2], valid[2].clone().requires_grad_(True), *valid[3:]],
        [_noncontiguous(ctx["k"]), *valid[1:]],
        [valid[0], _misaligned(ctx["w"]), *valid[2:]],
        [
            ctx64["k"],
            ctx64["w"],
            ctx64["u"],
            ctx64["g_cum"],
            ctx64["h"],
            ctx64["v_new"],
            ctx64["h0"],
            ctx64["ht"],
            ctx64["cu_seqlens"],
            ctx64["chunk_offsets"],
            ctx64["chunk_indices"],
        ],
        [
            ctx_bad_heads["k"],
            ctx_bad_heads["w"],
            ctx_bad_heads["u"],
            ctx_bad_heads["g_cum"],
            ctx_bad_heads["h"],
            ctx_bad_heads["v_new"],
            ctx_bad_heads["h0"],
            ctx_bad_heads["ht"],
            ctx_bad_heads["cu_seqlens"],
            ctx_bad_heads["chunk_offsets"],
            ctx_bad_heads["chunk_indices"],
        ],
    ]
    for i, args in enumerate(cases):
        assert not gdn_chunk.delta_h_supported(*args), f"case {i}"
        with pytest.raises(ValueError, match="unsupported"):
            gdn_chunk.delta_h(*args)
    assert not gdn_chunk.delta_h_supported(*valid, chunk_size=32)
    with pytest.raises(ValueError, match="unsupported"):
        gdn_chunk.delta_h(*valid, chunk_size=32)


@requires_gdn_chunk
def test_native_ops_reject_mixed_dtypes() -> None:
    ctx = _make_ctx([65], num_v_heads=2, num_k_heads=1)
    bf16 = _make_ctx([65], num_v_heads=2, num_k_heads=1, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        torch.ops._C.gdn_chunk_o(
            bf16["o"],
            bf16["q"],
            ctx["k"],
            bf16["v"],
            bf16["h"],
            bf16["g_cum"],
            bf16["cu_seqlens"],
            bf16["chunk_indices"],
            1.0,
        )
    with pytest.raises(RuntimeError):
        torch.ops._C.gdn_kkt_fwd(
            bf16["A"],
            bf16["k"].float(),
            bf16["beta"],
            bf16["g_cum"],
            bf16["cu_seqlens"],
            bf16["chunk_indices"],
        )
    with pytest.raises(RuntimeError):
        torch.ops._C.gdn_recompute_wu(
            bf16["w"],
            ctx["u"],
            bf16["k"],
            bf16["v"],
            bf16["beta"],
            bf16["g_cum"],
            bf16["A_inv"],
            bf16["cu_seqlens"],
            bf16["chunk_indices"],
        )
    with pytest.raises(RuntimeError):
        torch.ops._C.gdn_delta_h(
            bf16["h"],
            bf16["v_new"],
            bf16["h0"].to(torch.float64),
            bf16["ht"],
            bf16["k"],
            bf16["w"],
            bf16["u"],
            bf16["g_cum"],
            bf16["cu_seqlens"],
            bf16["chunk_offsets"],
            bf16["chunk_indices"],
            None,
            None,
        )
    with pytest.raises(RuntimeError):
        torch.ops._C.gdn_delta_h(
            bf16["h"],
            bf16["v_new"],
            bf16["h0"],
            bf16["ht"],
            bf16["k"],
            ctx["w"],
            bf16["u"],
            bf16["g_cum"],
            bf16["cu_seqlens"],
            bf16["chunk_offsets"],
            bf16["chunk_indices"],
            None,
            None,
        )


@requires_gdn_chunk
def test_native_delta_h_rejects_chunk_slot_mismatch() -> None:
    ctx = _make_ctx([65, 64], num_v_heads=2, num_k_heads=1)
    with pytest.raises(RuntimeError):
        torch.ops._C.gdn_delta_h(
            ctx["h"],
            ctx["v_new"],
            ctx["h0"],
            ctx["ht"],
            ctx["k"],
            ctx["w"],
            ctx["u"],
            ctx["g_cum"],
            ctx["cu_seqlens"],
            ctx["chunk_offsets"],
            ctx["chunk_indices"][:1],
            None,
            None,
        )


@requires_gdn_chunk
def test_native_delta_h_rejects_invalid_checkpoints() -> None:
    ctx = _make_ctx([65], num_v_heads=2, num_k_heads=1)
    args = (
        ctx["h"],
        ctx["v_new"],
        ctx["h0"],
        ctx["ht"],
        ctx["k"],
        ctx["w"],
        ctx["u"],
        ctx["g_cum"],
        ctx["cu_seqlens"],
        ctx["chunk_offsets"],
        ctx["chunk_indices"],
    )
    offsets = torch.tensor([64], dtype=torch.int32, device="cuda")
    with pytest.raises(RuntimeError):
        torch.ops._C.gdn_delta_h(*args, ctx["h0"], None)
    with pytest.raises(RuntimeError):
        torch.ops._C.gdn_delta_h(*args, None, offsets)
    with pytest.raises(RuntimeError):
        torch.ops._C.gdn_delta_h(*args, ctx["h0"][:, :1], offsets)
    with pytest.raises(RuntimeError):
        torch.ops._C.gdn_delta_h(*args, ctx["h0"].to(torch.float64), offsets)
    with pytest.raises(RuntimeError):
        torch.ops._C.gdn_delta_h(*args, ctx["h0"], offsets.repeat(2))


@requires_gdn_chunk
@pytest.mark.parametrize(("dtype", "force_scalar"), _GDN_FORCE_SCALAR_CASES)
@pytest.mark.parametrize(
    "seq_lens",
    [[137, 64], [1, 17, 63, 17, 64]],
    ids=["multi_chunk", "tail_chunks"],
)
def test_direct_kernels_match_triton(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    force_scalar: bool,
    seq_lens: list[int],
) -> None:
    _set_force_scalar_env(monkeypatch, force_scalar)
    ctx = _make_ctx(seq_lens, num_v_heads=4, num_k_heads=2, dtype=dtype)
    q, k, v = ctx["q"], ctx["k"], ctx["v"]
    beta, g_cum = ctx["beta"], ctx["g_cum"]
    cu, ci, co = (
        ctx["cu_seqlens"],
        ctx["chunk_indices"],
        ctx["chunk_offsets"],
    )
    scale = 128**-0.5

    A = ctx["A"]
    gdn_chunk.kkt(k, beta, g_cum, A, cu, ci)
    A_inv = solve_tril(A=A, cu_seqlens=cu, chunk_indices=ci, output_dtype=dtype)
    w = ctx["w"]
    u = ctx["u"]
    gdn_chunk.recompute_wu(k, v, beta, g_cum, A_inv, w, u, cu, ci)
    h = ctx["h"]
    v_new = ctx["v_new"]
    ht = ctx["ht"]
    gdn_chunk.delta_h(k, w, u, g_cum, h, v_new, ctx["h0"], ht, cu, co, ci)
    o = ctx["o"]
    gdn_chunk.chunk_fwd_o(q, k, v_new, h, g_cum, o, cu, ci, scale)
    torch.accelerator.synchronize()

    monkeypatch.setattr(gdn_chunk, "gdn_chunk_available", lambda device_id=0: False)
    A_ref = chunk_scaled_dot_kkt_fwd(
        k=k,
        g=g_cum,
        beta=beta,
        cu_seqlens=cu,
        chunk_indices=ci,
        output_dtype=torch.float32,
    )
    A_inv_ref = solve_tril(A=A_ref, cu_seqlens=cu, chunk_indices=ci, output_dtype=dtype)
    w_ref, u_ref = recompute_w_u_fwd(
        k=k,
        v=v,
        beta=beta,
        g_cumsum=g_cum,
        A=A_inv_ref,
        cu_seqlens=cu,
        chunk_indices=ci,
    )
    h_ref, v_new_ref, ht_ref = chunk_delta_h.chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w_ref,
        u=u_ref,
        g=g_cum,
        initial_state=ctx["h0"],
        output_final_state=True,
        cu_seqlens=cu,
        chunk_indices=ci,
        chunk_offsets=co,
    )
    o_ref = chunk_fwd_o(
        q=q,
        k=k,
        v=v_new_ref,
        h=h_ref,
        g=g_cum,
        scale=scale,
        cu_seqlens=cu,
        chunk_indices=ci,
    )
    torch.accelerator.synchronize()

    torch.testing.assert_close(A, A_ref, atol=2e-4, rtol=2e-3)
    torch.testing.assert_close(w, w_ref, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(u, u_ref, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(h, h_ref, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(v_new, v_new_ref, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(ht, ht_ref, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(o, o_ref, atol=2e-3, rtol=2e-2)


@requires_gdn_chunk
@pytest.mark.parametrize(("dtype", "force_scalar"), _GDN_FORCE_SCALAR_CASES)
def test_delta_h_int64_offsets_and_optional_states(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, force_scalar: bool
) -> None:
    _set_force_scalar_env(monkeypatch, force_scalar)
    ctx = _make_ctx([137, 64], num_v_heads=4, num_k_heads=2, dtype=dtype)
    k, w, u, g = ctx["k"], ctx["w"], ctx["u"], ctx["g_cum"]
    w.copy_(torch.randn_like(w) * 0.05)
    u.copy_(torch.randn_like(u) * 0.05)
    h = ctx["h"]
    v_new = ctx["v_new"]
    ht32 = ctx["ht"]
    ht64 = torch.empty_like(ht32)
    cu, co, ci = (
        ctx["cu_seqlens"],
        ctx["chunk_offsets"],
        ctx["chunk_indices"],
    )

    gdn_chunk.delta_h(k, w, u, g, h, v_new, ctx["h0"], ht32, cu, co.to(torch.int32), ci)
    h64 = torch.empty_like(h)
    v64 = torch.empty_like(v_new)
    gdn_chunk.delta_h(k, w, u, g, h64, v64, ctx["h0"], ht64, cu, co.to(torch.int64), ci)
    torch.accelerator.synchronize()
    assert torch.equal(h, h64)
    assert torch.equal(v_new, v64)
    assert torch.equal(ht32, ht64)

    # Offsets above 2^32 must not truncate to a valid-looking int32 slot.
    big_co = co.to(torch.int64) + (1 << 32)
    h_big = torch.full_like(h, 3.0)
    v_big = torch.empty_like(v_new)
    ht_big = torch.empty_like(ht32)
    gdn_chunk.delta_h(k, w, u, g, h_big, v_big, ctx["h0"], ht_big, cu, big_co, ci)
    torch.accelerator.synchronize()
    assert torch.equal(h_big, torch.full_like(h, 3.0))
    assert torch.equal(v_big, v_new)
    assert torch.equal(ht_big, ht32)

    # With no initial/final state, the traversal must match a zero initial
    # state and left-untouched final state slot.
    h_none = torch.empty_like(h)
    v_none = torch.empty_like(v_new)
    gdn_chunk.delta_h(k, w, u, g, h_none, v_none, None, None, cu, co, ci)
    h_zero = torch.empty_like(h)
    v_zero = torch.empty_like(v_new)
    zero_h0 = torch.zeros_like(ctx["h0"])
    ht_zero = torch.empty_like(ht32)
    gdn_chunk.delta_h(k, w, u, g, h_zero, v_zero, zero_h0, ht_zero, cu, co, ci)
    torch.accelerator.synchronize()
    assert torch.equal(h_none, h_zero)
    assert torch.equal(v_none, v_zero)


@requires_gdn_chunk
@pytest.mark.parametrize(("dtype", "force_scalar"), _GDN_FORCE_SCALAR_CASES)
@pytest.mark.parametrize(
    "state_dtype",
    [torch.float32, torch.float16, torch.bfloat16],
)
@pytest.mark.parametrize("offset_dtype", [torch.int32, torch.int64])
def test_delta_h_checkpoints(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    force_scalar: bool,
    state_dtype: torch.dtype,
    offset_dtype: torch.dtype,
) -> None:
    _set_force_scalar_env(monkeypatch, force_scalar)
    # The last request checks a checkpoint at the start of a partial tail
    # chunk (offset 128 in a 137-token sequence).
    seq_lens = [137, 192, 137]
    offsets = [64, 128, 128]
    ctx = _make_ctx(seq_lens, num_v_heads=4, num_k_heads=2, dtype=dtype)
    k, w, u, g = ctx["k"], ctx["w"], ctx["u"], ctx["g_cum"]
    w.copy_(torch.randn_like(w) * 0.05)
    u.copy_(torch.randn_like(u) * 0.05)
    h = torch.empty_like(ctx["h"])
    v_new = torch.empty_like(ctx["v_new"])
    ht = torch.empty_like(ctx["ht"])
    cu, co, ci = ctx["cu_seqlens"], ctx["chunk_offsets"], ctx["chunk_indices"]
    gdn_chunk.delta_h(k, w, u, g, h, v_new, ctx["h0"], ht, cu, co, ci)

    snapshots = torch.full_like(ctx["h0"], 7.0, dtype=state_dtype)
    checkpoint_offsets = torch.tensor(offsets, dtype=offset_dtype, device="cuda")
    h_cp = torch.empty_like(h)
    v_cp = torch.empty_like(v_new)
    ht_cp = torch.empty_like(ht)
    gdn_chunk.delta_h(
        k,
        w,
        u,
        g,
        h_cp,
        v_cp,
        ctx["h0"],
        ht_cp,
        cu,
        co,
        ci,
        checkpoint_state=snapshots,
        checkpoint_offsets=checkpoint_offsets,
    )
    torch.accelerator.synchronize()
    assert torch.equal(h, h_cp)
    assert torch.equal(v_new, v_cp)
    assert torch.equal(ht, ht_cp)

    starts = [0, *torch.tensor(seq_lens).cumsum(0).tolist()]
    num_v_heads = ctx["v"].shape[2]
    head_k = k.shape[3]
    for i, offset in enumerate(offsets):
        start = starts[i]
        end = start + offset
        chunks = offset // CHUNK_SIZE
        k_p = k[:, start:end].contiguous()
        w_p = w[:, start:end].contiguous()
        u_p = u[:, start:end].contiguous()
        g_p = g[:, start:end].contiguous()
        h_p = torch.empty(
            (1, chunks, num_v_heads, 128, head_k),
            dtype=k.dtype,
            device="cuda",
        )
        v_p = torch.empty_like(u_p)
        ht_p = torch.empty(
            (1, num_v_heads, 128, head_k),
            dtype=torch.float32,
            device="cuda",
        )
        cu_p = torch.tensor([0, offset], dtype=torch.int32, device="cuda")
        co_p = torch.tensor([0, chunks], dtype=torch.int32, device="cuda")
        ci_p = torch.stack(
            (
                torch.zeros(chunks, dtype=torch.int32, device="cuda"),
                torch.arange(chunks, dtype=torch.int32, device="cuda"),
            ),
            dim=1,
        )
        gdn_chunk.delta_h(
            k_p,
            w_p,
            u_p,
            g_p,
            h_p,
            v_p,
            ctx["h0"][i : i + 1].contiguous(),
            ht_p,
            cu_p,
            co_p,
            ci_p,
        )
        torch.accelerator.synchronize()
        torch.testing.assert_close(
            snapshots[i], ht_p[0].to(state_dtype), atol=0, rtol=0
        )

    # Invalid offsets (zero, not chunk-aligned, or at/after the sequence end)
    # must leave their snapshot row untouched.
    sentinel = torch.full_like(ctx["h0"], 7.0, dtype=state_dtype)
    for invalid_offsets in (
        [0, 0, 0],
        [32, 100, 129],
        [137, 192, 137],
        [256, 256, 192],
    ):
        snapshots_invalid = sentinel.clone()
        co_invalid = torch.tensor(invalid_offsets, dtype=offset_dtype, device="cuda")
        h_inv = torch.empty_like(h)
        v_inv = torch.empty_like(v_new)
        ht_inv = torch.empty_like(ht)
        gdn_chunk.delta_h(
            k,
            w,
            u,
            g,
            h_inv,
            v_inv,
            ctx["h0"],
            ht_inv,
            cu,
            co,
            ci,
            checkpoint_state=snapshots_invalid,
            checkpoint_offsets=co_invalid,
        )
        torch.accelerator.synchronize()
        assert torch.equal(h_inv, h)
        assert torch.equal(v_inv, v_new)
        assert torch.equal(ht_inv, ht)
        assert torch.equal(snapshots_invalid, sentinel)

    # Mixed valid and invalid offsets only update the valid row.
    snapshots_mixed = sentinel.clone()
    co_mixed = torch.tensor([0, 128, 129], dtype=offset_dtype, device="cuda")
    h_mix = torch.empty_like(h)
    v_mix = torch.empty_like(v_new)
    ht_mix = torch.empty_like(ht)
    gdn_chunk.delta_h(
        k,
        w,
        u,
        g,
        h_mix,
        v_mix,
        ctx["h0"],
        ht_mix,
        cu,
        co,
        ci,
        checkpoint_state=snapshots_mixed,
        checkpoint_offsets=co_mixed,
    )
    torch.accelerator.synchronize()
    assert torch.equal(h_mix, h)
    assert torch.equal(v_mix, v_new)
    assert torch.equal(ht_mix, ht)
    assert torch.equal(snapshots_mixed[0], sentinel[0])
    assert torch.equal(snapshots_mixed[1], snapshots[1])
    assert torch.equal(snapshots_mixed[2], sentinel[2])


@requires_gdn_chunk
@pytest.mark.parametrize(("dtype", "force_scalar"), _GDN_FORCE_SCALAR_CASES)
def test_end_to_end_matches_triton(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, force_scalar: bool
) -> None:
    _set_force_scalar_env(monkeypatch, force_scalar)
    ctx = _make_ctx([137, 64], num_v_heads=4, num_k_heads=2, dtype=dtype)
    o_sm, ht_sm = _run_e2e(ctx, initial_state=ctx["h0"])
    torch.accelerator.synchronize()
    monkeypatch.setattr(gdn_chunk, "gdn_chunk_available", lambda device_id=0: False)
    o_ref, ht_ref = _run_e2e(ctx, initial_state=ctx["h0"])
    torch.accelerator.synchronize()
    torch.testing.assert_close(o_sm, o_ref, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(ht_sm, ht_ref, atol=2e-3, rtol=2e-2)


@requires_gdn_chunk
@pytest.mark.parametrize(("dtype", "force_scalar"), _GDN_FORCE_SCALAR_CASES)
def test_end_to_end_qwen4_head_layout(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, force_scalar: bool
) -> None:
    _set_force_scalar_env(monkeypatch, force_scalar)
    ctx = _make_ctx([137, 64, 391], num_v_heads=16, num_k_heads=8, dtype=dtype)
    o_sm, ht_sm = _run_e2e(ctx, initial_state=ctx["h0"])
    torch.accelerator.synchronize()
    monkeypatch.setattr(gdn_chunk, "gdn_chunk_available", lambda device_id=0: False)
    o_ref, ht_ref = _run_e2e(ctx, initial_state=ctx["h0"])
    torch.accelerator.synchronize()
    torch.testing.assert_close(o_sm, o_ref, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(ht_sm, ht_ref, atol=2e-3, rtol=2e-2)


@requires_gdn_chunk
def test_end_to_end_optional_states_and_fp16_initial_state() -> None:
    ctx = _make_ctx([137, 64], num_v_heads=4, num_k_heads=2)
    h0 = ctx["h0"]
    o, ht = _run_e2e(ctx, initial_state=h0)
    torch.accelerator.synchronize()

    # output_final_state=False leaves final_state unset and does not alter o.
    o_no_final, ht_no_final = _run_e2e(ctx, initial_state=h0, output_final_state=False)
    assert ht_no_final is None
    torch.testing.assert_close(o_no_final, o, atol=0, rtol=0)

    # initial_state=None behaves like an all-zero initial state.
    o_none, ht_none = _run_e2e(ctx, initial_state=None)
    o_zero, ht_zero = _run_e2e(ctx, initial_state=torch.zeros_like(h0))
    torch.testing.assert_close(o_none, o_zero, atol=0, rtol=0)
    torch.testing.assert_close(ht_none, ht_zero, atol=0, rtol=0)

    # fp16 and bf16 initial_state are accepted and converted like their fp32
    # equivalents.
    for state_dtype in (torch.float16, torch.bfloat16):
        h0_low = torch.randn_like(h0).to(state_dtype)
        o_low, ht_low = _run_e2e(ctx, initial_state=h0_low)
        o_low32, ht_low32 = _run_e2e(ctx, initial_state=h0_low.float())
        torch.testing.assert_close(o_low, o_low32, atol=2e-3, rtol=2e-2)
        torch.testing.assert_close(ht_low, ht_low32, atol=2e-3, rtol=2e-2)


@requires_gdn_chunk
def test_bfloat16_initial_state_matches_float32() -> None:
    ctx = _make_ctx([137, 64], num_v_heads=4, num_k_heads=2, dtype=torch.bfloat16)
    h0 = ctx["h0"].to(torch.bfloat16)
    o, ht = _run_e2e(ctx, initial_state=h0)
    o32, ht32 = _run_e2e(ctx, initial_state=h0.float())
    torch.accelerator.synchronize()
    torch.testing.assert_close(o, o32, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(ht, ht32, atol=2e-2, rtol=2e-2)

    h0_fp16 = ctx["h0"].to(torch.float16)
    o16, ht16 = _run_e2e(ctx, initial_state=h0_fp16)
    o16_32, ht16_32 = _run_e2e(ctx, initial_state=h0_fp16.float())
    torch.accelerator.synchronize()
    torch.testing.assert_close(o16, o16_32, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(ht16, ht16_32, atol=2e-2, rtol=2e-2)


@requires_gdn_chunk
def test_dispatch_calls_chunk_ops_and_non_native_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _make_ctx([137, 64], num_v_heads=4, num_k_heads=2)
    o_sm, ht_sm = _run_e2e(ctx, initial_state=ctx["h0"])
    torch.accelerator.synchronize()

    called: list[str] = []
    for name in (
        "kkt",
        "recompute_wu",
        "chunk_fwd_o",
        "delta_h",
    ):
        orig = getattr(gdn_chunk, name)

        def spy(*args, _name=name, _orig=orig, **kwargs):
            called.append(_name)
            return _orig(*args, **kwargs)

        monkeypatch.setattr(gdn_chunk, name, spy)
    o, ht = _run_e2e(ctx, initial_state=ctx["h0"])
    torch.accelerator.synchronize()
    assert sorted(called) == sorted(["kkt", "recompute_wu", "chunk_fwd_o", "delta_h"])
    torch.testing.assert_close(o, o_sm, atol=0, rtol=0)
    torch.testing.assert_close(ht, ht_sm, atol=0, rtol=0)

    called.clear()
    monkeypatch.setattr(gdn_chunk, "current_platform", _FakePlatform((7, 0)))
    assert not gdn_chunk.gdn_chunk_available()
    o_fb, ht_fb = _run_e2e(ctx, initial_state=ctx["h0"])
    torch.accelerator.synchronize()
    assert called == []
    torch.testing.assert_close(o_fb, o_sm, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(ht_fb, ht_sm, atol=2e-3, rtol=2e-2)


@requires_gdn_chunk
@pytest.mark.parametrize(("dtype", "force_scalar"), _GDN_FORCE_SCALAR_CASES)
def test_checkpoint_state_uses_native_delta_h(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, force_scalar: bool
) -> None:
    _set_force_scalar_env(monkeypatch, force_scalar)
    ctx = _make_ctx([128], num_v_heads=4, num_k_heads=2, dtype=dtype)
    o_ref, ht_ref = _run_e2e(ctx, initial_state=ctx["h0"])
    torch.accelerator.synchronize()

    called: list[str] = []
    orig = gdn_chunk.delta_h

    def spy(*args, **kwargs):
        called.append("delta_h")
        return orig(*args, **kwargs)

    monkeypatch.setattr(gdn_chunk, "delta_h", spy)
    snapshots = torch.full_like(ctx["h0"], 7.0)
    offsets = torch.tensor([64], dtype=torch.int32, device="cuda")
    with torch.inference_mode():
        o, ht = chunk_gated_delta_rule(
            ctx["q"],
            ctx["k"],
            ctx["v"],
            ctx["g"],
            ctx["beta"],
            scale=128**-0.5,
            initial_state=ctx["h0"],
            output_final_state=True,
            cu_seqlens=ctx["cu_seqlens"],
            checkpoint_state=snapshots,
            checkpoint_offsets=offsets,
        )
    torch.accelerator.synchronize()
    assert called == ["delta_h"]
    torch.testing.assert_close(o, o_ref, atol=0, rtol=0)
    torch.testing.assert_close(ht, ht_ref, atol=0, rtol=0)
    assert not torch.equal(snapshots, torch.full_like(snapshots, 7.0))

    # Native delta_h ignores invalid checkpoint offsets (zero, not chunk
    # aligned, or at/after the sequence end).
    for invalid_offset in (0, 32, 128, 192):
        called.clear()
        snapshots_invalid = torch.full_like(ctx["h0"], 7.0)
        offsets_invalid = torch.tensor(
            [invalid_offset], dtype=torch.int32, device="cuda"
        )
        with torch.inference_mode():
            o_inv, ht_inv = chunk_gated_delta_rule(
                ctx["q"],
                ctx["k"],
                ctx["v"],
                ctx["g"],
                ctx["beta"],
                scale=128**-0.5,
                initial_state=ctx["h0"],
                output_final_state=True,
                cu_seqlens=ctx["cu_seqlens"],
                checkpoint_state=snapshots_invalid,
                checkpoint_offsets=offsets_invalid,
            )
        torch.accelerator.synchronize()
        assert called == ["delta_h"]
        torch.testing.assert_close(o_inv, o_ref, atol=0, rtol=0)
        torch.testing.assert_close(ht_inv, ht_ref, atol=0, rtol=0)
        assert torch.equal(snapshots_invalid, torch.full_like(snapshots_invalid, 7.0))

    # Without the native kernels the Triton fallback still stores checkpoints.
    monkeypatch.setattr(gdn_chunk, "gdn_chunk_available", lambda device_id=0: False)
    called.clear()
    snapshots_fb = torch.full_like(ctx["h0"], 7.0)
    with torch.inference_mode():
        o_fb, ht_fb = chunk_gated_delta_rule(
            ctx["q"],
            ctx["k"],
            ctx["v"],
            ctx["g"],
            ctx["beta"],
            scale=128**-0.5,
            initial_state=ctx["h0"],
            output_final_state=True,
            cu_seqlens=ctx["cu_seqlens"],
            checkpoint_state=snapshots_fb,
            checkpoint_offsets=offsets,
        )
    torch.accelerator.synchronize()
    assert called == []
    torch.testing.assert_close(o_fb, o_ref, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(ht_fb, ht_ref, atol=2e-3, rtol=2e-2)
    assert not torch.equal(snapshots_fb, torch.full_like(snapshots_fb, 7.0))

    # The Triton fallback likewise ignores invalid checkpoint offsets.
    snapshots_invalid_fb = torch.full_like(ctx["h0"], 7.0)
    offsets_invalid = torch.tensor([0], dtype=torch.int32, device="cuda")
    with torch.inference_mode():
        o_inv_fb, ht_inv_fb = chunk_gated_delta_rule(
            ctx["q"],
            ctx["k"],
            ctx["v"],
            ctx["g"],
            ctx["beta"],
            scale=128**-0.5,
            initial_state=ctx["h0"],
            output_final_state=True,
            cu_seqlens=ctx["cu_seqlens"],
            checkpoint_state=snapshots_invalid_fb,
            checkpoint_offsets=offsets_invalid,
        )
    torch.accelerator.synchronize()
    assert called == []
    torch.testing.assert_close(o_inv_fb, o_ref, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(ht_inv_fb, ht_ref, atol=2e-3, rtol=2e-2)
    assert torch.equal(snapshots_invalid_fb, torch.full_like(snapshots_invalid_fb, 7.0))


@pytest.mark.parametrize(
    ("max_shared_mem", "low"),
    [
        (65536, True),
        (98304, True),
        (101376, False),
        (102400, False),
        (166912, False),
        (-1, False),
    ],
)
def test_is_low_shared_mem_threshold(
    monkeypatch: pytest.MonkeyPatch, max_shared_mem: int, low: bool
) -> None:
    from vllm.third_party.flash_linear_attention.ops import utils as fla_utils

    monkeypatch.setattr(fla_utils, "is_amd", False)
    monkeypatch.setattr(fla_utils, "get_all_max_shared_mem", lambda: [max_shared_mem])
    fla_utils.is_low_shared_mem.cache_clear()
    try:
        assert fla_utils.is_low_shared_mem() is low
    finally:
        fla_utils.is_low_shared_mem.cache_clear()


def test_delta_h_config_prune_low_smem_and_other(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "DEVICE_INDEX" in (
        chunk_delta_h.chunk_gated_delta_rule_fwd_kernel_h_blockdim64.fn.keys
    )
    configs = chunk_delta_h._build_configs()
    if torch.version.hip:
        assert not any(chunk_delta_h._is_low_smem_config(c) for c in configs)
        return
    low_smem_configs = [c for c in configs if chunk_delta_h._is_low_smem_config(c)]
    assert len(low_smem_configs) == 1
    assert low_smem_configs[0].kwargs == {"BV": 16}
    assert low_smem_configs[0].num_warps == 8
    assert low_smem_configs[0].num_stages == 2

    shape = {"K": 128, "V": 128, "BT": 64, "H": 4}
    seen_tensor_idx: list[int | None] = []

    def low_smem(*args, **kwargs):
        seen_tensor_idx.append(kwargs.get("tensor_idx"))
        return True

    monkeypatch.setattr(chunk_delta_h, "current_platform", _FakePlatform((7, 5)))
    monkeypatch.setattr(chunk_delta_h, "is_low_shared_mem", low_smem)
    pruned = chunk_delta_h._prune_configs(configs, shape)
    assert pruned == low_smem_configs
    assert seen_tensor_idx and all(idx == 0 for idx in seen_tensor_idx)

    monkeypatch.setattr(chunk_delta_h, "current_platform", _FakePlatform((8, 0)))
    monkeypatch.setattr(chunk_delta_h, "is_low_shared_mem", lambda *a, **k: False)
    pruned = chunk_delta_h._prune_configs(configs, shape)
    assert pruned
    assert all(not chunk_delta_h._is_low_smem_config(c) for c in pruned)
    assert not any(c.num_warps == 2 and c.kwargs["BV"] == 64 for c in pruned)

    # K <= 64 keeps the 2-warp BV=64 tile.
    small_k = {"K": 64, "V": 128, "BT": 64, "H": 4}
    pruned = chunk_delta_h._prune_configs(configs, small_k)
    assert any(c.num_warps == 2 and c.kwargs["BV"] == 64 for c in pruned)

    # The low-smem heuristic only applies to the 128x128x64 layout.
    monkeypatch.setattr(chunk_delta_h, "current_platform", _FakePlatform((7, 5)))
    monkeypatch.setattr(chunk_delta_h, "is_low_shared_mem", lambda *a, **k: True)
    for other in (
        {"K": 64, "V": 128, "BT": 64, "H": 4},
        {"K": 128, "V": 64, "BT": 64, "H": 4},
        {"K": 128, "V": 128, "BT": 32, "H": 4},
    ):
        pruned = chunk_delta_h._prune_configs(configs, other)
        assert all(not chunk_delta_h._is_low_smem_config(c) for c in pruned)

    # Batch invariance keeps the 4-warp stock configs even on low-smem devices.
    monkeypatch.setattr(chunk_delta_h.envs, "VLLM_BATCH_INVARIANT", True)
    pruned = chunk_delta_h._prune_configs(configs, shape)
    assert pruned
    assert all(c.num_warps == 4 for c in pruned)
    assert all(not chunk_delta_h._is_low_smem_config(c) for c in pruned)

    if GDN_CHUNK_TARGET_PLATFORM:
        monkeypatch.setattr(chunk_delta_h.envs, "VLLM_BATCH_INVARIANT", False)
        device_index = 1 if torch.accelerator.device_count() > 1 else 0
        tensor = torch.empty(1, device=torch.device("cuda", device_index))
        seen_tensor_idx.clear()
        monkeypatch.setattr(chunk_delta_h, "is_low_shared_mem", low_smem)
        # Triton passes positional args separately from keyword args.
        chunk_delta_h._prune_configs(configs, {}, **shape, k=tensor)
        assert seen_tensor_idx == [device_index]


def test_kkt_config_prune_low_smem_and_other(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert (
        "DEVICE_INDEX" in chunk_scaled_dot_kkt.chunk_scaled_dot_kkt_fwd_kernel.fn.keys
    )
    configs = list(chunk_scaled_dot_kkt._KKT_CONFIGS)
    shape = {"H": 4, "K": 128, "BT": 64}
    seen_tensor_idx: list[int | None] = []

    def low_smem(*args, **kwargs):
        seen_tensor_idx.append(kwargs.get("tensor_idx"))
        return True

    monkeypatch.setattr(chunk_scaled_dot_kkt, "current_platform", _FakePlatform((7, 5)))
    if torch.version.hip:
        monkeypatch.setattr(chunk_scaled_dot_kkt, "is_low_shared_mem", low_smem)
        assert chunk_scaled_dot_kkt._prune_configs(configs, shape) == configs
        assert seen_tensor_idx == []
        return
    monkeypatch.setattr(chunk_scaled_dot_kkt, "is_low_shared_mem", low_smem)
    pruned = chunk_scaled_dot_kkt._prune_configs(configs, shape)
    assert len(pruned) == 1
    assert pruned[0].kwargs["BK"] == 32
    assert pruned[0].num_warps == 8
    assert pruned[0].num_stages == 2
    assert seen_tensor_idx == [0]

    monkeypatch.setattr(chunk_scaled_dot_kkt, "current_platform", _FakePlatform((8, 0)))
    monkeypatch.setattr(
        chunk_scaled_dot_kkt, "is_low_shared_mem", lambda *a, **k: False
    )
    pruned = chunk_scaled_dot_kkt._prune_configs(configs, shape)
    assert pruned == configs

    monkeypatch.setattr(chunk_scaled_dot_kkt, "current_platform", _FakePlatform((7, 5)))
    monkeypatch.setattr(chunk_scaled_dot_kkt, "is_low_shared_mem", lambda *a, **k: True)
    for other in ({"H": 4, "K": 64, "BT": 64}, {"H": 4, "K": 128, "BT": 32}):
        assert chunk_scaled_dot_kkt._prune_configs(configs, other) == configs

    if GDN_CHUNK_TARGET_PLATFORM:
        device_index = 1 if torch.accelerator.device_count() > 1 else 0
        tensor = torch.empty(1, device=torch.device("cuda", device_index))
        seen_tensor_idx.clear()
        monkeypatch.setattr(chunk_scaled_dot_kkt, "is_low_shared_mem", low_smem)
        # Triton passes positional args separately from keyword args.
        chunk_scaled_dot_kkt._prune_configs(configs, {}, **shape, k=tensor)
        assert seen_tensor_idx == [device_index]


@requires_gdn_chunk
def test_warmup_launches_all_kernels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called: list[str] = []
    for name in (
        "kkt",
        "recompute_wu",
        "chunk_fwd_o",
        "delta_h",
    ):
        orig = getattr(gdn_chunk, name)

        def spy(*args, _name=name, _orig=orig, **kwargs):
            called.append(_name)
            return _orig(*args, **kwargs)

        monkeypatch.setattr(gdn_chunk, name, spy)
    gdn_chunk.warmup_gdn_chunk(num_v_heads=4, num_k_heads=2, device_index=0)
    assert sorted(called) == sorted(
        ["kkt", "recompute_wu", "chunk_fwd_o", "delta_h"] * 2
    )


@requires_gdn_chunk
def test_warmup_handles_multiple_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[str] = []
    for name in (
        "kkt",
        "recompute_wu",
        "chunk_fwd_o",
        "delta_h",
    ):
        orig = getattr(gdn_chunk, name)

        def spy(*args, _name=name, _orig=orig, **kwargs):
            called.append(_name)
            return _orig(*args, **kwargs)

        monkeypatch.setattr(gdn_chunk, name, spy)
    gdn_chunk.warmup_gdn_chunk(
        num_v_heads=4, num_k_heads=2, num_tokens=129, device_index=0
    )
    assert sorted(called) == sorted(
        ["kkt", "recompute_wu", "chunk_fwd_o", "delta_h"] * 2
    )


def test_warmup_noop_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gdn_chunk, "current_platform", _FakePlatform((7, 0)))
    called: list[str] = []
    for name in (
        "kkt",
        "recompute_wu",
        "chunk_fwd_o",
        "delta_h",
    ):
        monkeypatch.setattr(
            gdn_chunk,
            name,
            lambda *args, _name=name, **kwargs: called.append(_name),
        )
    gdn_chunk.warmup_gdn_chunk(device_index=0)
    assert called == []


def test_warmup_noop_when_kernels_unloaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gdn_chunk, "current_platform", _FakePlatform((8, 0)))
    monkeypatch.setattr(gdn_chunk, "_gdn_chunk_ops_available", lambda: True)
    monkeypatch.setattr(gdn_chunk, "_gdn_chunk_kernels_loaded", lambda device_id: False)
    called: list[str] = []
    for name in (
        "kkt",
        "recompute_wu",
        "chunk_fwd_o",
        "delta_h",
    ):
        monkeypatch.setattr(
            gdn_chunk,
            name,
            lambda *args, _name=name, **kwargs: called.append(_name),
        )
    gdn_chunk.warmup_gdn_chunk(device_index=0)
    assert called == []


def test_warmup_default_device_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called: list[str] = []
    for name in (
        "kkt",
        "recompute_wu",
        "chunk_fwd_o",
        "delta_h",
    ):
        monkeypatch.setattr(
            gdn_chunk,
            name,
            lambda *args, _name=name, **kwargs: called.append(_name),
        )

    def fail_device_index() -> int:
        raise AssertionError(
            "device index must not be queried before the platform check"
        )

    monkeypatch.setattr(
        gdn_chunk, "current_platform", _FakePlatform((7, 5), is_cuda=False)
    )
    monkeypatch.setattr(torch.accelerator, "current_device_index", fail_device_index)
    gdn_chunk.warmup_gdn_chunk(num_v_heads=4, num_k_heads=2)
    assert called == []

    def no_accelerator() -> int:
        raise RuntimeError("accelerator unavailable")

    monkeypatch.setattr(gdn_chunk, "current_platform", _FakePlatform((7, 5)))
    monkeypatch.setattr(torch.accelerator, "current_device_index", no_accelerator)
    gdn_chunk.warmup_gdn_chunk(num_v_heads=4, num_k_heads=2)
    assert called == []


def test_kernel_warmup_calls_gdn_chunk_warmup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import SimpleNamespace

    from vllm.model_executor.warmup import kernel_warmup

    called: list[int | None] = []
    monkeypatch.setattr(
        gdn_chunk,
        "warmup_gdn_chunk",
        lambda device_index=None: called.append(device_index),
    )
    model_module = "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"
    monkeypatch.delitem(sys.modules, model_module, raising=False)
    monkeypatch.setattr(kernel_warmup.current_platform, "is_cuda", lambda: False)
    kernel_warmup._warmup_gdn_chunk(SimpleNamespace(device=torch.device("cuda", 1)))
    assert called == []

    monkeypatch.setattr(kernel_warmup.current_platform, "is_cuda", lambda: True)
    kernel_warmup._warmup_gdn_chunk(SimpleNamespace(device=torch.device("cuda", 1)))
    assert called == []

    monkeypatch.setitem(sys.modules, model_module, SimpleNamespace())
    kernel_warmup._warmup_gdn_chunk(SimpleNamespace(device=torch.device("cuda", 1)))
    assert called == [1]

    kernel_warmup._warmup_gdn_chunk(SimpleNamespace(device=torch.device("cpu")))
    assert called == [1, None]


@requires_gdn_chunk
def test_non_varlen_and_non_native_shapes_fall_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _make_ctx([137], num_v_heads=4, num_k_heads=2)
    with torch.inference_mode():
        o_var, ht_var = chunk_gated_delta_rule(
            ctx["q"],
            ctx["k"],
            ctx["v"],
            ctx["g"],
            ctx["beta"],
            scale=128**-0.5,
            initial_state=ctx["h0"],
            output_final_state=True,
            cu_seqlens=ctx["cu_seqlens"],
        )
    A_ref = chunk_scaled_dot_kkt_fwd(
        k=ctx["k"],
        g=ctx["g_cum"],
        beta=ctx["beta"],
        cu_seqlens=ctx["cu_seqlens"],
        chunk_indices=ctx["chunk_indices"],
        output_dtype=torch.float32,
    )
    torch.accelerator.synchronize()

    called: list[str] = []
    for name in (
        "kkt",
        "recompute_wu",
        "chunk_fwd_o",
        "delta_h",
    ):
        orig = getattr(gdn_chunk, name)

        def spy(*args, _name=name, _orig=orig, **kwargs):
            called.append(_name)
            return _orig(*args, **kwargs)

        monkeypatch.setattr(gdn_chunk, name, spy)

    with torch.inference_mode():
        o_nv, ht_nv = chunk_gated_delta_rule(
            ctx["q"],
            ctx["k"],
            ctx["v"],
            ctx["g"],
            ctx["beta"],
            scale=128**-0.5,
            initial_state=ctx["h0"],
            output_final_state=True,
        )
    A_nv = chunk_scaled_dot_kkt_fwd(
        k=ctx["k"],
        g=ctx["g_cum"],
        beta=ctx["beta"],
        output_dtype=torch.float32,
    )
    torch.accelerator.synchronize()
    assert called == []
    torch.testing.assert_close(o_nv, o_var, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(ht_nv, ht_var, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(A_nv, A_ref, atol=2e-4, rtol=2e-3)


@requires_gdn_chunk
def test_head_dim_not_128_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = _make_ctx(
        [65],
        num_v_heads=4,
        num_k_heads=2,
        head_k=64,
        head_v=64,
    )
    called: list[str] = []
    for name in (
        "kkt",
        "recompute_wu",
        "chunk_fwd_o",
        "delta_h",
    ):
        orig = getattr(gdn_chunk, name)

        def spy(*args, _name=name, _orig=orig, **kwargs):
            called.append(_name)
            return _orig(*args, **kwargs)

        monkeypatch.setattr(gdn_chunk, name, spy)
    o, ht = _run_e2e(ctx, initial_state=ctx["h0"])
    torch.accelerator.synchronize()
    assert called == []
    assert o.shape == ctx["v"].shape
    assert ht.shape == ctx["h0"].shape
    assert torch.isfinite(o).all()
    assert torch.isfinite(ht).all()


@requires_gdn_chunk
def test_chunk_size_not_64_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = _make_ctx([64], num_v_heads=2, num_k_heads=1)
    called: list[str] = []
    orig = gdn_chunk.kkt

    def spy(*args, **kwargs):
        called.append("kkt")
        return orig(*args, **kwargs)

    monkeypatch.setattr(gdn_chunk, "kkt", spy)
    A = chunk_scaled_dot_kkt_fwd(
        k=ctx["k"],
        g=None,
        beta=ctx["beta"],
        cu_seqlens=ctx["cu_seqlens"],
        chunk_size=32,
        output_dtype=torch.float32,
    )
    torch.accelerator.synchronize()
    assert called == []
    assert A.shape == (1, 64, 2, 32)
    assert torch.isfinite(A).all()


@requires_gdn_chunk
def test_delta_h_gk_and_use_exp2_keep_triton(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _make_ctx([137, 64], num_v_heads=4, num_k_heads=2)
    ctx["w"].copy_(torch.randn_like(ctx["w"]) * 0.05)
    ctx["u"].copy_(torch.randn_like(ctx["u"]) * 0.05)
    gk = torch.zeros(
        1,
        ctx["k"].shape[1],
        ctx["u"].shape[2],
        ctx["k"].shape[-1],
        dtype=torch.float32,
        device="cuda",
    )
    called: list[str] = []
    orig = gdn_chunk.delta_h

    def spy(*args, **kwargs):
        called.append("delta_h")
        return orig(*args, **kwargs)

    monkeypatch.setattr(gdn_chunk, "delta_h", spy)
    for extra in ({"gk": gk}, {"use_exp2": True}):
        called.clear()
        h, v_new, ht = chunk_delta_h.chunk_gated_delta_rule_fwd_h(
            k=ctx["k"],
            w=ctx["w"],
            u=ctx["u"],
            g=ctx["g_cum"],
            initial_state=ctx["h0"],
            output_final_state=True,
            cu_seqlens=ctx["cu_seqlens"],
            chunk_indices=ctx["chunk_indices"],
            chunk_offsets=ctx["chunk_offsets"],
            **extra,
        )
        torch.accelerator.synchronize()
        assert called == []
        assert torch.isfinite(h).all()
        assert torch.isfinite(v_new).all()
        assert torch.isfinite(ht).all()


@requires_gdn_chunk
@pytest.mark.parametrize(
    "seq_lens,manual_indices",
    [([65, 0], None), ([0, 65], [[1, 0], [1, 1]])],
)
def test_zero_length_sequences_are_preserved(
    monkeypatch: pytest.MonkeyPatch,
    seq_lens: list[int],
    manual_indices: list[list[int]] | None,
) -> None:
    ctx = _make_ctx(seq_lens, num_v_heads=2, num_k_heads=1)
    if manual_indices is not None:
        ctx["chunk_indices"] = torch.tensor(
            manual_indices, dtype=torch.int32, device="cuda"
        )
    ctx["w"].copy_(torch.randn_like(ctx["w"]) * 0.05)
    ctx["u"].copy_(torch.randn_like(ctx["u"]) * 0.05)
    cu, co, ci = ctx["cu_seqlens"], ctx["chunk_offsets"], ctx["chunk_indices"]
    assert ci.shape[0] == ctx["h"].shape[1]
    assert gdn_chunk.delta_h_supported(
        ctx["k"],
        ctx["w"],
        ctx["u"],
        ctx["g_cum"],
        ctx["h"],
        ctx["v_new"],
        ctx["h0"],
        ctx["ht"],
        cu,
        co,
        ci,
    )
    h_native = torch.empty_like(ctx["h"])
    v_native = torch.empty_like(ctx["v_new"])
    ht_native = torch.empty_like(ctx["ht"])
    gdn_chunk.delta_h(
        ctx["k"],
        ctx["w"],
        ctx["u"],
        ctx["g_cum"],
        h_native,
        v_native,
        ctx["h0"],
        ht_native,
        cu,
        co,
        ci,
    )
    torch.accelerator.synchronize()

    monkeypatch.setattr(gdn_chunk, "delta_h_supported", lambda *a, **k: False)
    h_ref, v_ref, ht_ref = chunk_delta_h.chunk_gated_delta_rule_fwd_h(
        k=ctx["k"],
        w=ctx["w"],
        u=ctx["u"],
        g=ctx["g_cum"],
        initial_state=ctx["h0"],
        output_final_state=True,
        cu_seqlens=cu,
        chunk_indices=ci,
        chunk_offsets=co,
    )
    torch.accelerator.synchronize()
    torch.testing.assert_close(h_native, h_ref, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(v_native, v_ref, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(ht_native, ht_ref, atol=2e-3, rtol=2e-2)
    empty_seq = 0 if seq_lens[0] == 0 else 1
    torch.testing.assert_close(
        ht_native[empty_seq], ctx["h0"][empty_seq], atol=0, rtol=0
    )


@requires_gdn_chunk
def test_supported_rejects_empty_sequences() -> None:
    device = "cuda"
    cu = torch.tensor([0, 0], dtype=torch.int32, device=device)
    co = torch.tensor([0, 0], dtype=torch.int32, device=device)
    ci = torch.empty(0, 2, dtype=torch.int32, device=device)
    k = torch.empty(1, 0, 1, 128, dtype=torch.float16, device=device)
    v = torch.empty(1, 0, 2, 128, dtype=torch.float16, device=device)
    beta = torch.empty(1, 0, 2, dtype=torch.float32, device=device)
    g = torch.empty(1, 0, 2, dtype=torch.float32, device=device)
    A = torch.empty(1, 0, 2, 64, dtype=torch.float32, device=device)
    A_inv = torch.empty(1, 0, 2, 64, dtype=torch.float16, device=device)
    w = torch.empty(1, 0, 2, 128, dtype=torch.float16, device=device)
    u = torch.empty_like(v)
    h = torch.empty(1, 0, 2, 128, 128, dtype=torch.float16, device=device)
    o = torch.empty_like(v)
    assert not gdn_chunk.kkt_supported(k, beta, g, A, cu, ci)
    assert not gdn_chunk.recompute_wu_supported(k, v, beta, g, A_inv, w, u, cu, ci)
    assert not gdn_chunk.chunk_fwd_o_supported(k, k, v, h, g, o, cu, ci)
    assert not gdn_chunk.delta_h_supported(
        k, w, u, g, h, u.clone(), None, None, cu, co, ci
    )


@requires_gdn_chunk
def test_chunk_fwd_o_writes_provided_core_attn_out_buffer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _make_ctx([137, 64], num_v_heads=4, num_k_heads=2)
    q, k, v, h, g = ctx["q"], ctx["k"], ctx["v"], ctx["h"].normal_(), ctx["g_cum"]
    cu, ci = ctx["cu_seqlens"], ctx["chunk_indices"]
    scale = 128**-0.5
    buffer = torch.full((v.numel() + 8,), 7.0, dtype=v.dtype, device="cuda")
    o = chunk_fwd_o(
        q,
        k,
        v,
        h,
        g,
        scale=scale,
        cu_seqlens=cu,
        chunk_indices=ci,
        core_attn_out=buffer,
    )
    torch.accelerator.synchronize()
    assert o.data_ptr() == buffer.data_ptr()
    assert torch.equal(o, buffer[: v.numel()].view_as(v))
    assert (buffer[v.numel() :] == 7.0).all()

    monkeypatch.setattr(gdn_chunk, "chunk_fwd_o_supported", lambda *a, **k: False)
    ref = chunk_fwd_o(q, k, v, h, g, scale=scale, cu_seqlens=cu, chunk_indices=ci)
    torch.accelerator.synchronize()
    torch.testing.assert_close(o, ref, atol=2e-3, rtol=2e-2)


@requires_gdn_chunk
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_direct_kernels_cuda_graph_capture_and_replay(
    dtype: torch.dtype,
) -> None:
    ctx = _make_ctx([137, 64], num_v_heads=4, num_k_heads=2, dtype=dtype)
    k, v, beta, g = ctx["k"], ctx["v"], ctx["beta"], ctx["g_cum"]
    q, cu, ci, co = (
        ctx["q"],
        ctx["cu_seqlens"],
        ctx["chunk_indices"],
        ctx["chunk_offsets"],
    )
    h0 = ctx["h0"]
    scale = 128**-0.5

    # Warmup must configure dynamic shared memory attributes before capture.
    gdn_chunk.warmup_gdn_chunk(num_v_heads=4, num_k_heads=2)
    torch.accelerator.synchronize()

    A = torch.empty_like(ctx["A"])
    A_inv = torch.empty_like(ctx["A_inv"])
    w = torch.empty_like(ctx["w"])
    u = torch.empty_like(ctx["u"])
    h = torch.empty_like(ctx["h"])
    v_new = torch.empty_like(ctx["v_new"])
    ht = torch.empty_like(ctx["ht"])
    o = torch.empty_like(ctx["o"])

    def chain():
        gdn_chunk.kkt(k, beta, g, A, cu, ci)
        A_inv.copy_(A)
        gdn_chunk.recompute_wu(k, v, beta, g, A_inv, w, u, cu, ci)
        gdn_chunk.delta_h(k, w, u, g, h, v_new, h0, ht, cu, co, ci)
        gdn_chunk.chunk_fwd_o(q, k, v_new, h, g, o, cu, ci, scale)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        chain()
    graph.replay()
    torch.accelerator.synchronize()
    o_first = o.clone()
    ht_first = ht.clone()

    # New inputs via copy_ into the static tensors should flow into replay.
    new_ctx = _make_ctx([137, 64], num_v_heads=4, num_k_heads=2, seed=1, dtype=dtype)
    for dst, src in (
        (q, new_ctx["q"]),
        (k, new_ctx["k"]),
        (v, new_ctx["v"]),
        (beta, new_ctx["beta"]),
        (g, new_ctx["g_cum"]),
        (h0, new_ctx["h0"]),
    ):
        dst.copy_(src)
    graph.replay()
    torch.accelerator.synchronize()
    o_replay = o.clone()
    ht_replay = ht.clone()

    # Compare against an eager launch with the same updated inputs.
    ref_A = torch.empty_like(A)
    ref_A_inv = torch.empty_like(A_inv)
    ref_w = torch.empty_like(w)
    ref_u = torch.empty_like(u)
    ref_h = torch.empty_like(h)
    ref_v_new = torch.empty_like(v_new)
    ref_ht = torch.empty_like(ht)
    ref_o = torch.empty_like(o)
    gdn_chunk.kkt(k, beta, g, ref_A, cu, ci)
    ref_A_inv.copy_(ref_A)
    gdn_chunk.recompute_wu(k, v, beta, g, ref_A_inv, ref_w, ref_u, cu, ci)
    gdn_chunk.delta_h(k, ref_w, ref_u, g, ref_h, ref_v_new, h0, ref_ht, cu, co, ci)
    gdn_chunk.chunk_fwd_o(q, k, ref_v_new, ref_h, g, ref_o, cu, ci, scale)
    torch.accelerator.synchronize()
    torch.testing.assert_close(o_replay, ref_o, atol=0, rtol=0)
    torch.testing.assert_close(ht_replay, ref_ht, atol=0, rtol=0)
    torch.testing.assert_close(v_new, ref_v_new, atol=0, rtol=0)
    assert not torch.equal(o_first, o_replay)
    assert not torch.equal(ht_first, ht_replay)
