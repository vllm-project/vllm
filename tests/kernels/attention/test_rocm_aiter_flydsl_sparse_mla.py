# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_ROCM_USE_AITER_FLYDSL_SPARSE_MLA: rocm_aiter_ops.triton_sparse_mla_fwd
on the in-tree FlyDSL sparse MLA must match the Triton kernel on the Kimi-K3.1
fp8_ds_mla call shapes, and fall back to it whenever FlyDSL cannot take a call."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm-only aiter path"
)

KV_LORA_RANK, ROPE_DIM, TOPK = 512, 64, 2048
# fp8_ds_mla record: 512 fp8 latent, 4 fp32 per-128 scales, 64 bf16 rope.
ROW_BYTES = KV_LORA_RANK + 4 * 4 + ROPE_DIM * 2


@pytest.fixture
def flydsl_ops(monkeypatch):
    """rocm_aiter_ops with the FlyDSL flag on; yields the FlyDSL launch log."""
    from vllm.platforms.rocm import get_cdna_version

    if get_cdna_version() not in (3, 4):
        pytest.skip("FlyDSL sparse MLA is gfx942 / gfx950-only")
    flydsl = pytest.importorskip("vllm.models.kimi_k3.amd.ops.flydsl_sparse_mla")
    pytest.importorskip("aiter.ops.triton.attention.sparse_mla")
    from vllm._aiter_ops import rocm_aiter_ops

    launches: list[tuple[int, bool, bool]] = []

    def fwd(q, *args, has_invalid=False, return_lse=False, **kwargs):
        launches.append((q.shape[1], has_invalid, return_lse))
        return flydsl.flydsl_sparse_mla_fp8ds_fwd(
            q, *args, has_invalid=has_invalid, return_lse=return_lse, **kwargs
        )

    flydsl_ops = rocm_aiter_ops._flydsl_sparse_mla_ops()
    assert flydsl_ops is not None
    supported, _, min_tokens = flydsl_ops
    monkeypatch.setattr(
        rocm_aiter_ops,
        "_flydsl_sparse_mla_ops",
        staticmethod(lambda: (supported, fwd, min_tokens)),
    )
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_FLYDSL_SPARSE_MLA", "1")
    # Exercise FlyDSL on small batches too; the gate has its own test.
    monkeypatch.setenv("VLLM_ROCM_AITER_FLYDSL_SPARSE_MLA_MIN_TOKENS", "1")
    # Keep aiter's own FlyDSL route off so the Triton reference is Gluon.
    monkeypatch.delenv("AITER_FLYDSL_SPARSE_MLA", raising=False)
    rocm_aiter_ops.refresh_env_variables()
    try:
        yield rocm_aiter_ops, launches
    finally:
        monkeypatch.undo()
        rocm_aiter_ops.refresh_env_variables()


def _fp8_ds_mla_cache(num_slots: int, gen: torch.Generator) -> torch.Tensor:
    """Records in the device's native e4m3 (fnuz on gfx942), pow2 scales, as
    vLLM's fp8_ds_mla writer stores them."""
    latent = (torch.randn(num_slots, KV_LORA_RANK, generator=gen) * 0.3).to(
        current_platform.fp8_dtype()
    )
    scales = torch.exp2(torch.randint(-6, 1, (num_slots, 4), generator=gen).float())
    rope = (torch.randn(num_slots, ROPE_DIM, generator=gen) * 0.5).to(torch.bfloat16)
    cache = torch.cat(
        [latent.view(torch.uint8), scales.view(torch.uint8), rope.view(torch.uint8)],
        dim=1,
    )
    assert cache.shape[1] == ROW_BYTES
    return cache.cuda()


def _indices(case: str, num_tokens: int, num_slots: int, gen: torch.Generator):
    """(indptr, indices, has_invalid) as the K3.1 fp8_ds_mla call sites build them.

    fixed: DCP non-compact prefill, TOPK per row, -1 past the valid count.
    ragged: non-DCP / compact DCP prefill, min(pos + 1, TOPK) valid slots per row.
    holes: fixed, plus rows with no valid slot, rows shorter than one 64-key
    tile, and -1 entries inside the valid prefix (has_invalid masks any < 0).
    """
    positions = torch.randint(0, 3 * TOPK, (num_tokens,), generator=gen)
    edges = torch.tensor([0, 1, TOPK - 1, TOPK])[:num_tokens]
    positions[: len(edges)] = edges
    lens = torch.clamp(positions + 1, max=TOPK)
    if case == "holes":
        edges = torch.tensor([0, 1, 63, 64, 65, TOPK - 1, TOPK, 0])[:num_tokens]
        lens = torch.randint(0, TOPK + 1, (num_tokens,), generator=gen)
        lens[: len(edges)] = edges
        indices = torch.full((num_tokens, TOPK), -1, dtype=torch.int32)
        for row, n in enumerate(lens.tolist()):
            indices[row, :n] = torch.randint(0, num_slots, (n,), generator=gen)
        holes = torch.rand(num_tokens, TOPK, generator=gen) < 0.1
        holes[: len(edges)] = False
        indices[holes] = -1
        indptr = torch.arange(num_tokens + 1, dtype=torch.int32) * TOPK
        return indptr.cuda(), indices.flatten().cuda(), True
    if case == "fixed":
        indices = torch.full((num_tokens, TOPK), -1, dtype=torch.int32)
        for row, n in enumerate(lens.tolist()):
            indices[row, :n] = torch.randint(0, num_slots, (n,), generator=gen)
        indptr = torch.arange(num_tokens + 1, dtype=torch.int32) * TOPK
        return indptr.cuda(), indices.flatten().cuda(), True
    indptr = torch.zeros(num_tokens + 1, dtype=torch.int32)
    indptr[1:] = lens.cumsum(0)
    indices = torch.randint(
        0, num_slots, (int(indptr[-1]),), generator=gen, dtype=torch.int32
    )
    return indptr.cuda(), indices.cuda(), False


def _run(ops, q, kv, indptr, indices, has_invalid, return_lse, scale):
    out = torch.empty(
        (q.shape[0], q.shape[1], KV_LORA_RANK), dtype=torch.bfloat16, device=q.device
    )
    lse = ops.triton_sparse_mla_fwd(
        q,
        kv,
        out,
        scale,
        indptr,
        indices,
        kv_lora_rank=KV_LORA_RANK,
        qk_rope_head_dim=ROPE_DIM,
        has_invalid=has_invalid,
        return_lse=return_lse,
    )
    return out, lse


def _dequant(cache):
    """[N, 656] records -> (f32 [N, 576] latent | rope, f32 [N, 4] scales)."""
    n = cache.shape[0]
    latent = cache[:, :KV_LORA_RANK].contiguous().view(current_platform.fp8_dtype())
    scales = cache[:, KV_LORA_RANK : KV_LORA_RANK + 16].contiguous().view(torch.float32)
    rope = cache[:, KV_LORA_RANK + 16 :].contiguous().view(torch.bfloat16)
    latent = latent.float().view(n, 4, -1) * scales.view(n, 4, 1)
    return torch.cat([latent.view(n, KV_LORA_RANK), rope.float()], dim=1), scales


def _torch_reference(q, cache, indptr, indices, scale):
    """f32 (out, natural-log lse) over each row's entries >= 0; a row with none
    gives out 0 and lse -inf."""
    kv, _ = _dequant(cache)
    num_tokens, num_heads, _ = q.shape
    out = torch.zeros(num_tokens, num_heads, KV_LORA_RANK, device=q.device)
    lse = torch.full((num_tokens, num_heads), float("-inf"), device=q.device)
    bounds = indptr.tolist()
    for row in range(num_tokens):
        sel = indices[bounds[row] : bounds[row + 1]]
        k = kv[sel[sel >= 0].long()]
        if k.shape[0] == 0:
            continue
        s = (q[row].float() @ k.T) * scale
        lse[row] = torch.logsumexp(s, dim=-1)
        out[row] = torch.softmax(s, dim=-1) @ k[:, :KV_LORA_RANK]
    return out, lse


def _live_rows(indptr, indices):
    """Rows with at least one entry >= 0 (the Triton kernel gives NaN on the
    others)."""
    bounds = indptr.tolist()
    return torch.tensor(
        [
            bool((indices[bounds[r] : bounds[r + 1]] >= 0).any())
            for r in range(len(bounds) - 1)
        ],
        device=indices.device,
    )


def _assert_close(out, ref, atol=1e-3):
    """Element-wise at the output's scale (RMS ~1e-2 for a near-uniform
    softmax), plus a float64 relative error over the whole tensor, which also
    catches a gain error that a cosine ignores."""
    out, ref = out.double(), ref.double()
    torch.testing.assert_close(out, ref, atol=atol, rtol=2e-2)
    if ref.any():  # no scale to compare to otherwise
        assert (out - ref).norm() / ref.norm() < 1e-2


def _assert_close_to_triton(out, ref):
    # The Triton (Gluon) kernel is itself up to ~1.2e-3 off the f32 reference.
    _assert_close(out, ref, atol=2e-3)


def _check(ops, launches, q, cache, indptr, indices, has_invalid, return_lse, scale):
    """FlyDSL against Gluon and the torch reference over [N, 656] records."""
    # As forward_mqa hands it over: one row per page.
    kv = cache.unsqueeze(1)
    out, lse = _run(ops, q, kv, indptr, indices, has_invalid, return_lse, scale)
    assert launches == [(q.shape[1], has_invalid, return_lse)]
    ops._FLYDSL_SPARSE_MLA = False
    ref_out, ref_lse = _run(ops, q, kv, indptr, indices, has_invalid, return_lse, scale)
    assert len(launches) == 1
    t_out, t_lse = _torch_reference(q, cache, indptr, indices, scale)

    assert not out.isnan().any()
    live = _live_rows(indptr, indices)
    _assert_close_to_triton(out[live], ref_out[live])
    _assert_close(out, t_out)
    assert not out[~live].any()
    if return_lse:
        assert lse is not None and ref_lse is not None
        torch.testing.assert_close(
            lse[live], ref_lse.view_as(lse)[live], atol=1e-3, rtol=1e-4
        )
        torch.testing.assert_close(lse, t_lse, atol=1e-3, rtol=1e-4)
    else:
        assert lse is None


def _q(num_tokens, num_heads, q_gain, gen):
    """bf16 q. At q_gain 1 the scores have std ~0.1 and the softmax is nearly
    uniform; at 30 it is sharp, so a missed rescale or a lost Q residual
    shows in the output."""
    q = torch.randn(num_tokens, num_heads, KV_LORA_RANK + ROPE_DIM, generator=gen)
    return (q * 0.5 * q_gain).to("cuda", torch.bfloat16)


@pytest.mark.parametrize("q_gain", [1.0, 30.0])
@pytest.mark.parametrize("case", ["fixed", "ragged", "holes"])
@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize(
    "num_heads,num_tokens", [(12, 300), (16, 37), (8, 160), (1, 70), (4, 1)]
)
@torch.inference_mode()
def test_flydsl_matches_triton(
    flydsl_ops,
    q_gain: float,
    case: str,
    return_lse: bool,
    num_heads: int,
    num_tokens: int,
) -> None:
    ops, launches = flydsl_ops
    gen = torch.Generator().manual_seed(num_heads * 1000 + num_tokens)
    num_slots = 3 * TOPK
    cache = _fp8_ds_mla_cache(num_slots, gen)
    indptr, indices, has_invalid = _indices(case, num_tokens, num_slots, gen)
    q = _q(num_tokens, num_heads, q_gain, gen)
    scale = (KV_LORA_RANK + ROPE_DIM) ** -0.5
    _check(ops, launches, q, cache, indptr, indices, has_invalid, return_lse, scale)


@pytest.mark.parametrize("q_gain", [1.0, 30.0])
@torch.inference_mode()
def test_flydsl_on_written_cache(flydsl_ops, q_gain: float) -> None:
    """Records written by concat_and_cache_mla("fp8_ds_mla"), i.e. the device's
    native e4m3 bytes (fnuz on gfx942) and the writer's pow2 scales (from the
    /224 divisor on gfx942, /448 on gfx950), which the kernel cannot check."""
    if not hasattr(torch.ops._C_cache_ops, "concat_and_cache_mla"):
        pytest.skip("needs vLLM's compiled cache ops")
    from vllm import _custom_ops as vllm_ops

    ops, launches = flydsl_ops
    gen = torch.Generator().manual_seed(4)
    num_slots, num_tokens, num_heads = 3 * TOPK, 96, 16
    # A different magnitude per 128-dim block, so the scales vary; overall
    # about _fp8_ds_mla_cache's, so the output has the same ~1e-2 scale.
    gain = torch.exp2(torch.randint(-8, -1, (num_slots, 4, 1), generator=gen).float())
    kv_c = (torch.randn(num_slots, 4, 128, generator=gen) * gain).view(num_slots, -1)
    kv_c = kv_c.to("cuda", torch.bfloat16)
    k_pe = (torch.randn(num_slots, ROPE_DIM, generator=gen) * 0.5).to(
        "cuda", torch.bfloat16
    )
    cache = torch.zeros(num_slots, 1, ROW_BYTES, dtype=torch.uint8, device="cuda")
    slots = torch.arange(num_slots, dtype=torch.long, device="cuda")
    one = torch.tensor(1.0, device="cuda")
    vllm_ops.concat_and_cache_mla(kv_c, k_pe, cache, slots, "fp8_ds_mla", one)
    cache = cache.squeeze(1)

    deq, scales = _dequant(cache)
    assert (torch.frexp(scales).mantissa == 0.5).all()
    assert scales.max() <= 2**7
    # Read as the native e4m3, the bytes give back kv_c to e4m3 precision
    # (2^-4 relative, plus 2^-10 of the block scale for subnormals).
    latent = kv_c.float().view(num_slots, 4, 128)
    err = (deq[:, :KV_LORA_RANK].view(num_slots, 4, 128) - latent).abs()
    assert (err <= latent.abs() * 2**-4 + scales.view(-1, 4, 1) * 2**-10).all()
    torch.testing.assert_close(deq[:, KV_LORA_RANK:], k_pe.float(), atol=0, rtol=0)

    indptr, indices, has_invalid = _indices("holes", num_tokens, num_slots, gen)
    q = _q(num_tokens, num_heads, q_gain, gen)
    scale = (KV_LORA_RANK + ROPE_DIM) ** -0.5
    _check(ops, launches, q, cache, indptr, indices, has_invalid, True, scale)


@torch.inference_mode()
def test_flydsl_cache_past_4gib(flydsl_ops) -> None:
    """The non-DCP K3.1 call hands FlyDSL its whole packed block-row space,
    which spans more than 4 GiB on a real server: slots past the 2 GiB and
    4 GiB lines must be addressed in 64 bits (latent, scale and rope reads
    alike)."""
    ops, launches = flydsl_ops
    span = 5 * 2**30
    num_slots = span // ROW_BYTES
    free, _ = torch.accelerator.get_memory_info()
    if free < span + 2**30:
        pytest.skip("needs 6 GiB of free device memory")
    gen = torch.Generator().manual_seed(3)
    num_tokens, num_heads = 64, 16
    small = _fp8_ds_mla_cache(3 * TOPK, gen)
    n = small.shape[0]
    # The rows that get read: below 2 GiB, between 2 and 4 GiB, past 4 GiB.
    lines = [0, 2**31 // ROW_BYTES + 1, 2**32 // ROW_BYTES + 1, num_slots]
    counts = [n // 3, n // 3, n - 2 * (n // 3)]
    slots = torch.cat(
        [
            lo + torch.randperm(hi - lo, generator=gen)[:c]
            for lo, hi, c in zip(lines[:-1], lines[1:], counts)
        ]
    ).to("cuda", torch.int64)
    big = torch.empty(num_slots, ROW_BYTES, dtype=torch.uint8, device="cuda")
    big[slots] = small
    indptr, local, has_invalid = _indices("ragged", num_tokens, n, gen)
    indices = slots[local.long()].to(torch.int32)
    offsets = indices.long() * ROW_BYTES
    assert int(offsets.max()) > 2**32
    assert bool(((offsets > 2**31) & (offsets < 2**32)).any())
    q = (
        torch.randn(num_tokens, num_heads, KV_LORA_RANK + ROPE_DIM, generator=gen) * 0.5
    ).to("cuda", torch.bfloat16)
    scale = (KV_LORA_RANK + ROPE_DIM) ** -0.5

    out, lse = _run(ops, q, big.unsqueeze(1), indptr, indices, has_invalid, True, scale)
    assert launches == [(num_heads, has_invalid, True)]
    # The same kernel over the compact cache with local ids is the same work
    # in the same order, so it is bit-exact.
    out_s, lse_s = _run(
        ops, q, small.unsqueeze(1), indptr, local, has_invalid, True, scale
    )
    assert torch.equal(out, out_s) and torch.equal(lse, lse_s)
    # The Triton kernel gathers with 64-bit offsets, so it is a reference too.
    ops._FLYDSL_SPARSE_MLA = False
    ref_out, ref_lse = _run(
        ops, q, big.unsqueeze(1), indptr, indices, has_invalid, True, scale
    )
    assert len(launches) == 2
    assert not out.isnan().any()
    _assert_close_to_triton(out, ref_out)
    torch.testing.assert_close(lse, ref_lse.view_as(lse), atol=1e-3, rtol=1e-4)
    t_out, t_lse = _torch_reference(q, small, indptr, local, scale)
    _assert_close(out, t_out)
    torch.testing.assert_close(lse, t_lse, atol=1e-3, rtol=1e-4)


@torch.inference_mode()
def test_flydsl_falls_back_to_triton(flydsl_ops, monkeypatch) -> None:
    ops, launches = flydsl_ops
    gen = torch.Generator().manual_seed(0)
    cache = _fp8_ds_mla_cache(TOPK, gen)
    indptr, indices, _ = _indices("ragged", 8, TOPK, gen)
    q = torch.randn(8, 16, KV_LORA_RANK + ROPE_DIM, generator=gen).to(
        "cuda", torch.bfloat16
    )

    def run():
        return _run(ops, q, cache.unsqueeze(1), indptr, indices, False, True, 0.04)

    ops._FLYDSL_SPARSE_MLA = False
    ref_out, ref_lse = run()
    ops._FLYDSL_SPARSE_MLA = True

    # aiter without the FlyDSL op.
    with monkeypatch.context() as m:
        m.setattr(ops, "_flydsl_sparse_mla_ops", staticmethod(lambda: None))
        out, lse = run()
    assert torch.equal(out, ref_out) and torch.equal(lse, ref_lse)
    assert not launches

    # A config that never ran eagerly is not compiled mid CUDA-graph capture.
    ops._FLYDSL_SPARSE_MLA_COMPILED.discard((16, False, True))
    with monkeypatch.context() as m:
        m.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        out, lse = run()
    assert torch.equal(out, ref_out) and torch.equal(lse, ref_lse)
    assert not launches
    run()
    assert launches == [(16, False, True)]
    with monkeypatch.context() as m:
        m.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        run()
    assert len(launches) == 2


def _run_sink(ops, q, kv, indptr, indices, scale, sink):
    out = torch.empty(
        (q.shape[0], q.shape[1], KV_LORA_RANK), dtype=torch.bfloat16, device=q.device
    )
    ops.triton_sparse_mla_fwd(
        q,
        kv,
        out,
        scale,
        indptr,
        indices,
        has_invalid=False,
        attn_sink=sink,
        return_lse=True,
    )
    return out


@torch.inference_mode()
def test_flydsl_rejects_unsupported_calls(flydsl_ops) -> None:
    """Calls FlyDSL cannot take (attention sink here) stay on Triton."""
    ops, launches = flydsl_ops
    gen = torch.Generator().manual_seed(1)
    cache = _fp8_ds_mla_cache(TOPK, gen)
    indptr, indices, _ = _indices("ragged", 8, TOPK, gen)
    q = torch.randn(8, 16, KV_LORA_RANK + ROPE_DIM, generator=gen).to(
        "cuda", torch.bfloat16
    )
    sink = torch.zeros(16, device="cuda")
    out = _run_sink(ops, q, cache.unsqueeze(1), indptr, indices, 0.04, sink)
    assert not launches
    ops._FLYDSL_SPARSE_MLA = False
    ref = _run_sink(ops, q, cache.unsqueeze(1), indptr, indices, 0.04, sink)
    assert torch.equal(out, ref)


IN_TREE_MODULE = "vllm.models.kimi_k3.amd.ops.flydsl_sparse_mla"
AITER_MODULE = "aiter.ops.flydsl.sparse_mla"


def _resolve(monkeypatch, broken: tuple[str, ...]):
    """_flydsl_sparse_mla_ops() with the named modules failing to import."""
    import importlib

    from vllm._aiter_ops import rocm_aiter_ops

    real = importlib.import_module

    def fake(name, *args, **kwargs):
        if name in broken:
            raise ImportError(f"no {name}")
        return real(name, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(importlib, "import_module", fake)
        rocm_aiter_ops._flydsl_sparse_mla_ops.cache_clear()
        try:
            return rocm_aiter_ops._flydsl_sparse_mla_ops()
        finally:
            rocm_aiter_ops._flydsl_sparse_mla_ops.cache_clear()


def test_flydsl_ops_prefer_in_tree(monkeypatch) -> None:
    """The lookup takes vLLM's own FlyDSL kernel over aiter's copy."""
    from vllm.platforms.rocm import get_cdna_version

    in_tree = pytest.importorskip(IN_TREE_MODULE)

    ops = _resolve(monkeypatch, ())
    assert ops is not None
    assert ops == (
        in_tree.flydsl_sparse_mla_fp8ds_supported,
        in_tree.flydsl_sparse_mla_fp8ds_fwd,
        in_tree.MIN_TOKENS.get(get_cdna_version(), 0),
    )


def test_flydsl_ops_fall_back_to_aiter(monkeypatch) -> None:
    """Without the in-tree kernel the lookup still finds aiter's copy."""
    aiter_flydsl = pytest.importorskip(AITER_MODULE)

    ops = _resolve(monkeypatch, (IN_TREE_MODULE,))
    assert ops is not None
    assert ops[:2] == (
        aiter_flydsl.flydsl_sparse_mla_fp8ds_supported,
        aiter_flydsl.flydsl_sparse_mla_fp8ds_fwd,
    )


def test_flydsl_ops_none_without_flydsl(monkeypatch) -> None:
    """A box with no FlyDSL at all keeps running on the Triton kernel.

    The lookup must report absence instead of raising; triton_sparse_mla_fwd
    treats None as "not handled" and falls through. Needs no FlyDSL install,
    so it runs wherever the ROCm kernel suite runs.
    """
    assert _resolve(monkeypatch, (IN_TREE_MODULE, AITER_MODULE)) is None


@torch.inference_mode()
def test_flydsl_min_tokens_gate(flydsl_ops, monkeypatch) -> None:
    """Batches below the min-tokens gate (decode) stay on Triton. The env var
    sets the gate; unset, it is the kernel module's MIN_TOKENS for this arch."""
    from vllm.platforms.rocm import get_cdna_version

    flydsl = pytest.importorskip(IN_TREE_MODULE)
    ops, launches = flydsl_ops
    gen = torch.Generator().manual_seed(2)
    cache = _fp8_ds_mla_cache(TOPK, gen)

    def run(num_tokens):
        q = torch.randn(num_tokens, 12, KV_LORA_RANK + ROPE_DIM, generator=gen)
        indptr, indices, _ = _indices("ragged", num_tokens, TOPK, gen)
        _run(
            ops,
            q.to("cuda", torch.bfloat16),
            cache.unsqueeze(1),
            indptr,
            indices,
            False,
            True,
            0.04,
        )

    monkeypatch.setenv("VLLM_ROCM_AITER_FLYDSL_SPARSE_MLA_MIN_TOKENS", "65")
    ops.refresh_env_variables()
    run(64)
    assert not launches
    monkeypatch.setenv("VLLM_ROCM_AITER_FLYDSL_SPARSE_MLA_MIN_TOKENS", "64")
    ops.refresh_env_variables()
    run(64)
    assert launches == [(12, False, True)]

    monkeypatch.delenv("VLLM_ROCM_AITER_FLYDSL_SPARSE_MLA_MIN_TOKENS")
    ops.refresh_env_variables()
    default = flydsl.MIN_TOKENS[get_cdna_version()]
    run(default - 1)
    assert len(launches) == 1
    run(default)
    assert len(launches) == 2
