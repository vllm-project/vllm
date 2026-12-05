# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused ROCm KDA chunk kernel must match the Triton chunk path.

The fused kernel reassociates nothing, but it keeps the chunk states in
registers and rounds them to bfloat16 only where the Triton path does, so the
outputs agree to bfloat16 rounding and the final states nearly exactly.
"""

import pytest
import torch

from vllm.platforms import current_platform


def _fused_chunk_available() -> bool:
    if not (current_platform.is_rocm() and torch.cuda.is_available()):
        return False
    from vllm.models.kimi_k3.amd.ops.kda_chunk import is_fused_kda_chunk_supported

    return is_fused_kda_chunk_supported()


pytestmark = pytest.mark.skipif(
    not _fused_chunk_available(),
    reason="The fused KDA chunk kernel needs a gfx950 build that includes it",
)

HEAD_DIM = 128
NUM_HEADS = 12
LOWER_BOUND = -5.0


def _requires_kernel() -> None:
    if not hasattr(torch.ops._C, "fused_kda_chunk"):
        pytest.skip("vLLM was built without the fused KDA chunk kernel")


def _inputs(seqlens: list[int], seed: int) -> dict:
    torch.manual_seed(seed)
    dev, dtype = "cuda", torch.bfloat16
    total = sum(seqlens)
    cu = torch.tensor(
        [0] + torch.tensor(seqlens).cumsum(0).tolist(), device=dev, dtype=torch.int32
    )
    shape = (1, total, NUM_HEADS, HEAD_DIM)
    return dict(
        q=torch.randn(shape, device=dev, dtype=dtype) * 0.5,
        k=torch.randn(shape, device=dev, dtype=dtype) * 0.5,
        v=torch.randn(shape, device=dev, dtype=dtype) * 0.5,
        raw_g=torch.randn(shape, device=dev, dtype=dtype),
        raw_beta=torch.randn(1, total, NUM_HEADS, device=dev, dtype=dtype),
        A_log=torch.randn(NUM_HEADS, device=dev, dtype=torch.float32) * 0.5,
        dt_bias=torch.randn(NUM_HEADS * HEAD_DIM, device=dev, dtype=torch.float32)
        * 0.5,
        h0=torch.randn(
            len(seqlens), NUM_HEADS, HEAD_DIM, HEAD_DIM, device=dev, dtype=torch.float32
        )
        * 0.1,
        cu=cu,
    )


def _run(inp: dict, use_fused: bool, out: torch.Tensor | None = None, **kw):
    from vllm.models.kimi_k3.amd.ops.kda_prefill import chunk_kda_prefill

    return chunk_kda_prefill(
        q=inp["q"].clone(),
        k=inp["k"].clone(),
        v=inp["v"].clone(),
        raw_g=inp["raw_g"].clone(),
        raw_beta=inp["raw_beta"],
        A_log=inp["A_log"],
        g_bias=inp["dt_bias"],
        lower_bound=LOWER_BOUND,
        initial_state=inp["h0"].clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=inp["cu"],
        backend=kw.pop("backend", "fused" if use_fused else "triton"),
        out=out,
        **kw,
    )


def _force_groups(monkeypatch, groups: int) -> None:
    """Pin the group count, which is otherwise a function of the device."""
    import vllm.models.kimi_k3.amd.ops.kda_chunk as kda_chunk

    monkeypatch.setattr(kda_chunk, "_chunk_groups", lambda *_: groups)


@pytest.mark.parametrize(
    "seqlens",
    [
        [1],  # shorter than a chunk
        [64],  # exactly one chunk
        [1024],
        [4096],  # many chunks, one sequence
        [513, 64, 1, 1200],  # ragged, including a partial tail chunk
        [512] * 6,
    ],
)
def test_fused_chunk_matches_triton(seqlens: list[int]) -> None:
    _requires_kernel()

    inp = _inputs(seqlens, seed=len(seqlens))
    o_ref, state_ref = _run(inp, use_fused=False)
    o_fused, state_fused = _run(inp, use_fused=True)

    torch.testing.assert_close(o_fused.float(), o_ref.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(state_fused, state_ref, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize(
    "seqlens",
    [[1], [64], [1024], [4096], [513, 64, 1, 1200], [512] * 6],
)
def test_gluon_chunk_matches_triton(seqlens: list[int]) -> None:
    """AITER's Gluon chunk_kda must match the Triton chunk path too."""
    from vllm._aiter_ops import rocm_aiter_ops

    if not rocm_aiter_ops.is_kda_gluon_prefill_available():
        pytest.skip("AITER Gluon chunk_kda is not available here")

    inp = _inputs(seqlens, seed=len(seqlens))
    o_ref, state_ref = _run(inp, use_fused=False)
    o_gluon, state_gluon = _run(inp, use_fused=False, backend="gluon")

    torch.testing.assert_close(o_gluon.float(), o_ref.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(state_gluon, state_ref, rtol=5e-3, atol=5e-3)
    state_rel = (state_gluon - state_ref).norm() / state_ref.norm()
    assert state_rel < 5e-3, f"final state relative L2 error {state_rel:.2e}"


@pytest.mark.parametrize("use_fused", [False, True])
def test_out_argument_receives_the_result(use_fused: bool) -> None:
    """`out` is a promise about where the result lands.

    The layer passes a slice of its own output buffer so neither path has to
    copy afterwards, and it then skips the copy based on the returned tensor
    aliasing that buffer. Both must hold for the fused path and for the Triton
    fallback, which allocates its own buffer internally.
    """
    if use_fused:
        _requires_kernel()

    seqlens = [321, 64, 700]
    inp = _inputs(seqlens, seed=13)
    o_ref, _ = _run(inp, use_fused=use_fused)

    # A non-zero offset into a larger buffer, as the layer produces when a
    # mixed batch puts decode tokens first.
    total = sum(seqlens)
    buf = torch.empty(
        1, total + 8, NUM_HEADS, HEAD_DIM, device="cuda", dtype=o_ref.dtype
    )
    view = buf[:, 8:]
    o_got, _ = _run(inp, use_fused=use_fused, out=view)

    assert o_got.data_ptr() == view.data_ptr()
    torch.testing.assert_close(view.float(), o_ref.float(), rtol=2e-2, atol=2e-2)


def test_fused_chunk_accepts_projection_views() -> None:
    """`beta` and `g` arrive as last-dim slices of the fused QKVGFAB projection.

    Those views carry the projection's row stride, so a kernel that indexes them
    densely reads the wrong elements or rejects the tensor outright. Build the
    inputs the way the layer does rather than as standalone tensors.
    """
    _requires_kernel()

    seqlens = [777, 64, 391]
    inp = _inputs(seqlens, seed=7)
    total = sum(seqlens)

    # One wide projection, split on the last dim exactly like KimiK3DeltaAttention.
    qkv_width = 3 * NUM_HEADS * HEAD_DIM
    projection = torch.randn(
        total, qkv_width + NUM_HEADS, device="cuda", dtype=torch.bfloat16
    )
    beta_view = projection.split([qkv_width, NUM_HEADS], dim=-1)[1].unsqueeze(0)
    assert not beta_view.is_contiguous()

    inp["raw_beta"] = beta_view.contiguous()
    o_ref, state_ref = _run(inp, use_fused=False)

    inp["raw_beta"] = beta_view
    o_fused, state_fused = _run(inp, use_fused=True)

    torch.testing.assert_close(o_fused.float(), o_ref.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(state_fused, state_ref, rtol=1e-3, atol=1e-3)


def test_fused_chunk_survives_correlated_keys_and_real_gate_bias() -> None:
    """The input regime the served model actually produces.

    This is what forces the intra-chunk inverse to keep fp32 MFMA operands: at
    bf16 the Neumann doubling's intermediate powers cancel catastrophically
    here, diverging by orders of magnitude and driving the final state to inf.

    Three properties of real traffic combine here and in none of the tests
    above, all measured from tensors captured off a live TP8 server:

    * repetitive text gives near-duplicate L2-normalized keys, so `k_i . k_j`
      approaches 1 and the Neumann terms stop shrinking;
    * the checkpoint's `dt_bias` lies in `[-7.8, -1.4]`, which makes the
      within-chunk gate cumsum span ~300 powers of two;
    * `beta` saturates near 0.95.

    `_inputs` draws all three from `randn`, landing in the benign regime.
    """
    _requires_kernel()

    torch.manual_seed(11)
    dev, dtype = "cuda", torch.bfloat16
    total = 1088
    shape = (1, total, NUM_HEADS, HEAD_DIM)
    base = torch.randn(1, 1, NUM_HEADS, HEAD_DIM, device=dev, dtype=dtype)

    def correlated():
        return (base + torch.randn(shape, device=dev, dtype=dtype) * 0.02).contiguous()

    inp = dict(
        q=correlated(),
        k=correlated(),
        v=torch.randn(shape, device=dev, dtype=dtype) * 0.5,
        raw_g=torch.randn(shape, device=dev, dtype=dtype),
        raw_beta=torch.full((1, total, NUM_HEADS), 3.0, device=dev, dtype=dtype),
        A_log=torch.rand(NUM_HEADS, device=dev, dtype=torch.float32) * 0.6 - 0.42,
        dt_bias=torch.rand(NUM_HEADS * HEAD_DIM, device=dev, dtype=torch.float32) * 6.4
        - 7.8,
        h0=torch.zeros(
            1, NUM_HEADS, HEAD_DIM, HEAD_DIM, device=dev, dtype=torch.float32
        ),
        cu=torch.tensor([0, total], device=dev, dtype=torch.int32),
    )

    o_ref, state_ref = _run(inp, use_fused=False)
    o_fused, state_fused = _run(inp, use_fused=True)

    # Looser than the tests above: near-identical keys plus a saturated beta
    # are past anything real text produces, and the inverse is rounded to bf16
    # before the w/u GEMMs. The tolerance still catches divergence, which in
    # this regime is orders of magnitude rather than a few times the bound.
    torch.testing.assert_close(o_fused.float(), o_ref.float(), rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(state_fused, state_ref, rtol=5e-2, atol=5e-2)


@pytest.mark.parametrize(
    "seqlens",
    [
        [1],  # every conv tap comes from the cache
        [2],  # cache and batch both contribute
        [64],
        [1024],
        [513, 64, 1, 1200],  # ragged, tail chunk shorter than the conv width
    ],
)
@pytest.mark.parametrize("has_state", [False, True])
def test_fused_conv_matches_reference_conv(seqlens: list[int], has_state: bool) -> None:
    """The prologue's optional fused convolution must match a separate conv.

    The layer does not use this path -- recomputing the conv once per load
    phase costs more than the `causal_conv1d_fn` launches it saves -- so it
    is driven through the ops directly rather than through
    `chunk_kda_prefill`, which does not expose it.

    The reference is computed in torch rather than with `causal_conv1d_fn`,
    which is not self-consistent for these shapes on ROCm (it leaves part of
    its output unwritten, so repeated identical calls disagree).

    The cases that matter are the ones touching the sequence boundary, where
    the fused path takes taps from the conv cache instead of the batch:
    sequences shorter than the kernel width, and a cache that is or is not
    populated. The rolled-forward cache is checked too, since a wrong shift
    only shows up on the next step.
    """
    import torch.nn.functional as F

    from vllm.models.kimi_k3.amd.ops.kda_chunk import (
        fused_kda_chunk,
        fused_kda_prologue,
    )

    _requires_kernel()

    dev, dtype = "cuda", torch.bfloat16
    lp = NUM_HEADS * HEAD_DIM
    width, n = 4, len(seqlens)
    inp = _inputs(seqlens, seed=7 + len(seqlens) + int(has_state))
    total = int(inp["cu"][-1])

    torch.manual_seed(11 + int(has_state))
    # The layer hands the prologue a strided view of the QKVGFAB projection.
    projection = torch.randn(total, 3 * lp + 64, device=dev, dtype=dtype) * 0.5
    mixed = projection[:, : 3 * lp]
    # conv1d is built with bias=False and fp32 weights; the fused kernel takes
    # the width-major [qkv, width, channel] mirror the decode path already
    # keeps.
    weight = torch.randn(3, width, lp, device=dev, dtype=torch.float32) * 0.3
    store = torch.zeros(n, width - 1, 3 * lp, device=dev, dtype=dtype)
    if has_state:
        store.normal_(0.0, 0.5)
    state = store.transpose(-1, -2)
    idx = torch.arange(n, device=dev, dtype=torch.int32)
    has_init = torch.full((n,), has_state, device=dev, dtype=torch.bool)

    # Reference conv, per sequence, in fp32 then rounded like a bf16 output.
    conv_ref = torch.empty(total, 3 * lp, device=dev, dtype=dtype)
    state_ref = torch.empty_like(store)
    flat_w = weight.permute(0, 2, 1).reshape(3 * lp, width)
    for i, (b, e) in enumerate(zip(inp["cu"][:-1].tolist(), inp["cu"][1:].tolist())):
        pre = (
            store[i].float()
            if has_state
            else torch.zeros(width - 1, 3 * lp, device=dev, dtype=torch.float32)
        )
        xs = torch.cat([pre, mixed[b:e].float()], 0)
        acc = torch.zeros(e - b, 3 * lp, device=dev, dtype=torch.float32)
        for w in range(width):
            acc += xs[w : w + (e - b)] * flat_w[:, w].unsqueeze(0)
        conv_ref[b:e] = F.silu(acc).to(dtype)
        state_ref[i] = xs[-(width - 1) :].to(dtype)

    def _bands(x, contiguous):
        out = [
            b.unsqueeze(0).unflatten(-1, (NUM_HEADS, HEAD_DIM))
            for b in x.split(lp, dim=-1)
        ]
        return [b.contiguous() for b in out] if contiguous else out

    # Compare through both kernels rather than the prologue workspaces: `aqk`
    # is deliberately left unwritten past each chunk's valid rows, so those
    # elements are whatever the allocator last held.
    scale = HEAD_DIM**-0.5

    def _through_kernels(q, k, v, conv: dict | None):
        ws = fused_kda_prologue(
            q=q,
            k=k,
            v=v,
            raw_g=inp["raw_g"],
            raw_beta=inp["raw_beta"],
            A_log=inp["A_log"],
            dt_bias=inp["dt_bias"],
            scale=scale,
            lower_bound=LOWER_BOUND,
            cu_seqlens=inp["cu"],
            **(conv or {}),
        )
        return fused_kda_chunk(
            qg=ws["qg"],
            w=ws["w"],
            u=ws["u"],
            kg_t=ws["kg_t"],
            aqk=ws["aqk"],
            decay=ws["decay"],
            out=torch.empty_like(ws["u"]),
            scale=scale,
            cu_seqlens=inp["cu"],
            initial_state=inp["h0"].clone(),
            output_final_state=True,
        )

    qr, kr, vr = _bands(conv_ref, True)
    o_ref, s_ref = _through_kernels(qr, kr, vr, None)

    got_state = state.clone()
    qf, kf, vf = _bands(mixed, False)
    o_got, s_got = _through_kernels(
        qf,
        kf,
        vf,
        dict(
            conv_weight=weight,
            conv_state=got_state,
            conv_state_indices=idx,
            conv_has_initial_state=has_init,
        ),
    )

    torch.testing.assert_close(o_got.float(), o_ref.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(s_got, s_ref, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(
        got_state.transpose(-1, -2).float(), state_ref.float(), rtol=0, atol=0
    )


@pytest.mark.parametrize("groups", [2, 4, 8])
@pytest.mark.parametrize("seqlens", [[64], [64, 64], [100, 64], [513, 64, 1]])
def test_chunk_group_scan_matches_serial_walk(
    groups: int, seqlens: list[int], monkeypatch
) -> None:
    """Splitting the chunk walk into parallel groups must not change the result.

    Two bugs lived here, both invisible while the path was gated to >= 128
    chunks per sequence:

    * a group with no chunks returned before writing its `B_g`, so the scan
      folded whatever the workspace last held into the final state — these
      shapes have fewer chunks than groups, so most groups are empty;
    * the second pass started every group after the first from a zero state
      instead of the one the scan composed, which only looked right because a
      strongly decaying gate makes the dropped term small.
    """
    _requires_kernel()

    inp = _inputs(seqlens, seed=5 + groups)
    _force_groups(monkeypatch, 1)
    o_ref, state_ref = _run(inp, use_fused=True)
    _force_groups(monkeypatch, groups)
    o_got, state_got = _run(inp, use_fused=True)

    torch.testing.assert_close(o_got.float(), o_ref.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(state_got, state_ref, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("seqlens", [[320], [513, 64, 1, 1200], [64, 64, 64]])
def test_accepts_chunk_metadata_from_the_attention_builder(
    seqlens: list[int],
) -> None:
    """The layer passes precomputed chunk metadata, not None.

    `KimiK3ROCmKDAMetadataBuilder` builds these on device to avoid a blocking
    device->host copy. Passing `None` instead takes a different path that
    builds them locally, so drive the op with the builder's own tensors.
    """
    _requires_kernel()

    from vllm.models.kimi_k3.amd.kda_metadata import prepare_chunk_metadata_device
    from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE

    inp = _inputs(seqlens, seed=17)
    cu = inp["cu"]
    chunk_indices, chunk_offsets = prepare_chunk_metadata_device(
        cu, cu.cpu(), FLA_CHUNK_SIZE
    )

    o_ref, state_ref = _run(inp, use_fused=True)
    o_got, state_got = _run(
        inp, use_fused=True, chunk_indices=chunk_indices, chunk_offsets=chunk_offsets
    )

    torch.testing.assert_close(o_got.float(), o_ref.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(state_got, state_ref, rtol=1e-3, atol=1e-3)


def _checkpoint_buffer(rows: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """A destination filled with NaN, so an unwritten row is unmistakable."""
    return torch.full(
        (rows, NUM_HEADS, HEAD_DIM, HEAD_DIM),
        float("nan"),
        device="cuda",
        dtype=dtype,
    )


def _prefix_inputs(inp: dict, seq: int, num_tokens: int) -> dict:
    """Sequence `seq` truncated to its first `num_tokens` tokens."""
    bos = int(inp["cu"][seq])
    tokens = slice(bos, bos + num_tokens)
    prefix = dict(inp)
    for key in ("q", "k", "v", "raw_g", "raw_beta"):
        prefix[key] = inp[key][:, tokens].contiguous()
    prefix["h0"] = inp["h0"][seq : seq + 1].contiguous()
    prefix["cu"] = torch.tensor([0, num_tokens], device="cuda", dtype=torch.int32)
    return prefix


def _run_with_checkpoints(
    inp: dict,
    offsets: list[int],
    rows: int | None = None,
    dtype: torch.dtype = torch.float32,
    **kw,
) -> tuple[torch.Tensor, tuple]:
    ckpt = _checkpoint_buffer(len(offsets) if rows is None else rows, dtype)
    result = _run(
        inp,
        use_fused=True,
        checkpoint_state=ckpt,
        checkpoint_offsets=torch.tensor(offsets, device="cuda", dtype=torch.int32),
        **kw,
    )
    return ckpt, result


@pytest.mark.parametrize(
    "seqlens,offsets",
    [
        ([256], [64]),  # the first interior boundary
        ([256], [192]),  # the last one
        ([1024], [512]),
        ([320, 320], [64, 256]),  # every sequence checkpoints
        ([513, 64, 1, 1200], [448, 0, 0, 640]),  # ragged, most opted out
    ],
)
def test_checkpoint_matches_a_prefill_that_stops_at_the_offset(
    seqlens: list[int], offsets: list[int], monkeypatch
) -> None:
    """A checkpoint is only useful if resuming from it is indistinguishable.

    The scheduler serves the exported state on a later prefix-cache hit as if
    the prompt had been prefilled up to that block and no further, so the
    kernel has to hand back exactly what a prefill truncated there produces --
    not merely something close. The walk passes through that state anyway, so
    equality is bit-exact and the test asserts it as such.

    Sequences with offset 0 opt out, and their rows must stay untouched.
    """
    _requires_kernel()
    _force_groups(monkeypatch, 1)

    inp = _inputs(seqlens, seed=23 + len(seqlens))
    ckpt, _ = _run_with_checkpoints(inp, offsets)

    for i, offset in enumerate(offsets):
        if offset == 0:
            assert ckpt[i].isnan().all()
            continue
        _, truncated = _run(_prefix_inputs(inp, i, offset), use_fused=True)
        torch.testing.assert_close(ckpt[i], truncated[0], rtol=0, atol=0)


def test_checkpoint_leaves_the_output_and_final_state_alone() -> None:
    """Exporting a checkpoint must not perturb the walk it is taken from."""
    _requires_kernel()

    seqlens = [768, 320]
    inp = _inputs(seqlens, seed=29)
    o_ref, state_ref = _run(inp, use_fused=True)
    _, (o_got, state_got) = _run_with_checkpoints(inp, [512, 128])

    torch.testing.assert_close(o_got.float(), o_ref.float(), rtol=0, atol=0)
    torch.testing.assert_close(state_got, state_ref, rtol=0, atol=0)


def _slice_inputs(inp: dict, start: int, end: int, h0: torch.Tensor) -> dict:
    """Tokens `[start, end)` of a one-sequence fixture, resumed from `h0`."""
    part = dict(inp)
    for key in ("q", "k", "v", "raw_g", "raw_beta"):
        part[key] = inp[key][:, start:end].contiguous()
    part["h0"] = h0
    part["cu"] = torch.tensor([0, end - start], device="cuda", dtype=torch.int32)
    return part


def test_gluon_prefill_is_unavailable_with_flash_kda_disabled(monkeypatch) -> None:
    from vllm._aiter_ops import rocm_aiter_ops

    if not rocm_aiter_ops.is_kda_gluon_prefill_available():
        pytest.skip("AITER FlashKDA is not available here")
    from aiter.ops.triton._triton_kernels.kimi_delta_attn import flash_kda

    importable = rocm_aiter_ops._kda_gluon_prefill_importable
    monkeypatch.setattr(flash_kda, "AITER_FDA_ENABLE", False)
    importable.cache_clear()
    try:
        assert not rocm_aiter_ops.is_kda_gluon_prefill_available()
    finally:
        monkeypatch.undo()
        importable.cache_clear()


def test_gluon_exports_the_checkpoint() -> None:
    from vllm._aiter_ops import rocm_aiter_ops

    if not rocm_aiter_ops.is_kda_gluon_prefill_available():
        pytest.skip("AITER FlashKDA is not available here")

    inp = _inputs([1024], seed=31)
    o_ref, state_ref = _run(inp, use_fused=False)
    _, ckpt_ref = _run(_prefix_inputs(inp, 0, 512), use_fused=False)

    cache, idx, warm = _paged_cache(inp, [True], [3], slots=8)
    ckpt = _checkpoint_buffer(2)
    o, _ = _run_paged(
        inp,
        cache,
        idx,
        warm,
        use_fused=False,
        backend="gluon",
        checkpoint_state=ckpt,
        checkpoint_offsets=torch.tensor([512], device="cuda", dtype=torch.int32),
        checkpoint_state_indices=torch.ones(1, device="cuda", dtype=torch.int32),
    )
    torch.testing.assert_close(o.float(), o_ref.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(cache[3], state_ref[0], rtol=5e-3, atol=5e-3)
    torch.testing.assert_close(ckpt[1], ckpt_ref[0], rtol=5e-3, atol=5e-3)

    o_tail, state_tail = _run(
        _slice_inputs(inp, 512, 1024, ckpt[1:2].clone()), False, backend="gluon"
    )
    torch.testing.assert_close(
        o_tail.float(), o_ref[:, 512:].float(), rtol=2e-2, atol=2e-2
    )
    torch.testing.assert_close(state_tail, state_ref, rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("offset", [100, 63, 65, 1024])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_unusable_checkpoint_offsets_write_nothing(
    offset: int, dtype: torch.dtype
) -> None:
    """Offsets the walk never reaches must leave the destination untouched.

    The recurrent state only exists at chunk boundaries, so an offset that is
    not a multiple of `KDA_CHECKPOINT_ALIGNMENT` -- or that lies past the end
    of the sequence -- cannot be honoured. Rounding it to a nearby boundary
    would hand the scheduler a state for the wrong token count, so the kernel
    stores nothing and leaves the caller to filter these out before the block
    is hashed.
    """
    _requires_kernel()

    from vllm.models.kimi_k3.amd.ops.kda_chunk import KDA_CHECKPOINT_ALIGNMENT

    assert offset % KDA_CHECKPOINT_ALIGNMENT != 0 or offset > 512
    inp = _inputs([512], seed=31)
    ckpt, _ = _run_with_checkpoints(inp, [offset], dtype=dtype)

    assert ckpt.isnan().all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_checkpoint_state_indices_pick_the_destination_row(dtype: torch.dtype) -> None:
    """With indices the export lands straight in the paged state cache.

    FlashKDA writes one row per sequence into a staging buffer that the caller
    then scatters. The ROCm walk holds the state in registers already, so it
    can be told which cache block each sequence owns and skip the staging
    buffer and its scatter launch entirely. A negative row opts a sequence out,
    the same way a zero offset does.
    """
    _requires_kernel()

    seqlens = [256, 256, 256]
    rows = 8
    inp = _inputs(seqlens, seed=37)
    indices = [5, -1, 2]
    ckpt, _ = _run_with_checkpoints(
        inp,
        [64, 64, 128],
        rows=rows,
        dtype=dtype,
        checkpoint_state_indices=torch.tensor(
            indices, device="cuda", dtype=torch.int32
        ),
    )

    written = {5: (0, 64), 2: (2, 128)}
    for row in range(rows):
        if row not in written:
            assert ckpt[row].isnan().all(), f"row {row} was written"
            continue
        seq, offset = written[row]
        _, truncated = _run(_prefix_inputs(inp, seq, offset), use_fused=True)
        torch.testing.assert_close(ckpt[row], truncated[0].to(dtype), rtol=0, atol=0)


@pytest.mark.parametrize("groups", [2, 4])
def test_checkpoint_survives_the_group_split(groups: int, monkeypatch) -> None:
    """The split walks each group from a composed state, not from zero.

    Only the second pass holds the true state at an interior boundary, so a
    checkpoint taken from the first pass would be the group-local state and
    silently wrong.
    """
    _requires_kernel()

    inp = _inputs([1024], seed=41)
    _force_groups(monkeypatch, 1)
    _, serial = _run(_prefix_inputs(inp, 0, 512), use_fused=True)
    _force_groups(monkeypatch, groups)
    ckpt, _ = _run_with_checkpoints(inp, [512])

    torch.testing.assert_close(ckpt[0], serial[0], rtol=1e-3, atol=1e-3)


def test_triton_fallback_refuses_a_checkpoint_export() -> None:
    """Dropping the export silently would serve an unwritten state.

    The scheduler allocates and hashes the checkpoint block on the strength of
    the layer opting in, so a backend that cannot write it has to say so rather
    than return a plausible output.
    """
    inp = _inputs([256], seed=43)
    with pytest.raises(NotImplementedError):
        _run(
            inp,
            use_fused=False,
            checkpoint_state=_checkpoint_buffer(1),
            checkpoint_offsets=torch.tensor([64], device="cuda", dtype=torch.int32),
        )


# ---------------------------------------------------------------------------
# Paged recurrent state
#
# Each sequence reads its initial state from a row of the paged cache and
# writes its final state back to the same row. These check that the result
# matches the dense initial_state/final_state pair, that a sequence marked
# cold starts from zeros rather than from whatever its row held, and that rows
# no sequence owns are left untouched.
# ---------------------------------------------------------------------------


def _paged_cache(
    inp: dict, warm: list[bool], rows: list[int], slots: int, dtype=torch.float32
):
    """A cache holding each sequence's h0 at its row, a fill pattern elsewhere."""
    cache = torch.full(
        (slots, NUM_HEADS, HEAD_DIM, HEAD_DIM),
        -7.0,
        device="cuda",
        dtype=dtype,
    )
    idx = torch.tensor(rows, device="cuda", dtype=torch.int32)
    for n, row in enumerate(rows):
        # A cold row keeps its fill pattern, which must not reach the walk.
        if warm[n]:
            cache[row] = inp["h0"][n]
    return cache, idx, torch.tensor(warm, device="cuda", dtype=torch.bool)


def _run_paged(inp: dict, cache, idx, warm, use_fused: bool, **kw):
    from vllm.models.kimi_k3.amd.ops.kda_prefill import chunk_kda_prefill

    return chunk_kda_prefill(
        q=inp["q"].clone(),
        k=inp["k"].clone(),
        v=inp["v"].clone(),
        raw_g=inp["raw_g"].clone(),
        raw_beta=inp["raw_beta"],
        A_log=inp["A_log"],
        g_bias=inp["dt_bias"],
        lower_bound=LOWER_BOUND,
        state_cache=cache,
        state_indices=idx,
        has_initial_state=warm,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=inp["cu"],
        backend=kw.pop("backend", "fused" if use_fused else "triton"),
        **kw,
    )


@pytest.mark.parametrize("use_fused", [False, True])
@pytest.mark.parametrize("seqlens", [[512], [2048], [320, 64], [513, 64, 1]])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_paged_state_matches_the_dense_pair(
    use_fused: bool, seqlens: list[int], dtype: torch.dtype
) -> None:
    """A paged cache must give the same result as the dense pair."""
    _requires_kernel()
    inp = _inputs(seqlens, seed=11)
    inp["h0"] = inp["h0"].to(dtype).float()
    n = len(seqlens)
    rows = [3 * i + 5 for i in range(n)]
    cache, idx, warm = _paged_cache(
        inp, [True] * n, rows, slots=3 * n + 12, dtype=dtype
    )
    before = cache.clone()

    o_ref, ht_ref = _run(inp, use_fused=use_fused)
    o_got, ht_got = _run_paged(inp, cache, idx, warm, use_fused=use_fused)

    assert ht_got is None, "the final state is in the cache, not returned"
    torch.testing.assert_close(o_got, o_ref, rtol=5e-3, atol=5e-3)
    torch.testing.assert_close(
        cache[idx.long()], ht_ref.to(dtype), rtol=5e-3, atol=5e-3
    )

    untouched = torch.ones(cache.shape[0], dtype=torch.bool, device="cuda")
    untouched[idx.long()] = False
    assert torch.equal(cache[untouched], before[untouched]), (
        "a row no sequence owns was written"
    )


@pytest.mark.parametrize("use_fused", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cold_rows_start_from_zero_not_from_cache_junk(
    use_fused: bool, dtype: torch.dtype
) -> None:
    """`has_initial_state=False` must ignore whatever the row already holds."""
    _requires_kernel()
    seqlens = [256, 256, 256]
    inp = _inputs(seqlens, seed=12)
    inp["h0"] = inp["h0"].to(dtype).float()
    warm = [True, False, True]
    rows = [4, 9, 1]
    cache, idx, warm_t = _paged_cache(inp, warm, rows, slots=16, dtype=dtype)

    # The dense reference zeroes exactly the cold sequences' initial states.
    ref = dict(inp)
    ref["h0"] = inp["h0"].clone()
    ref["h0"][1] = 0.0
    o_ref, ht_ref = _run(ref, use_fused=use_fused)
    o_got, _ = _run_paged(inp, cache, idx, warm_t, use_fused=use_fused)

    torch.testing.assert_close(o_got, o_ref, rtol=5e-3, atol=5e-3)
    torch.testing.assert_close(cache[idx.long()].float(), ht_ref, rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("use_fused", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_state_indices_accept_a_block_table_column(
    use_fused: bool, dtype: torch.dtype
) -> None:
    # The layer passes block_table[:, 0], which is contiguous only while the
    # table has one column. Speculative decoding reserves a state page per
    # draft token, so the table widens and that column becomes strided.
    _requires_kernel()
    seqlens = [512, 320, 64]
    inp = _inputs(seqlens, seed=43)
    n = len(seqlens)
    rows = [3 * i + 5 for i in range(n)]
    cache, idx, warm = _paged_cache(
        inp, [True] * n, rows, slots=3 * n + 12, dtype=dtype
    )
    ref_cache = cache.clone()

    table = torch.zeros(n, 9, dtype=torch.int32, device="cuda")
    table[:, 0] = idx
    column = table[:, 0]
    assert not column.is_contiguous()

    o_ref, _ = _run_paged(inp, ref_cache, idx, warm, use_fused=use_fused)
    o_got, _ = _run_paged(inp, cache, column, warm, use_fused=use_fused)

    torch.testing.assert_close(o_got, o_ref)
    torch.testing.assert_close(cache, ref_cache)


@pytest.mark.parametrize("use_fused", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_padded_zero_length_sequence_is_inert(
    use_fused: bool, dtype: torch.dtype, monkeypatch
) -> None:
    # A batch carrying speculative decodes pads its non-spec group with
    # zero-length sequences whose cache row still belongs to a request, so
    # consuming no tokens has to mean writing nothing and perturbing nobody.
    _requires_kernel()
    live = [200, 1, 128]
    # _inputs draws h0 last, so the padded batch's live rows are the same draw
    # as the unpadded one's and the two runs compare elementwise.
    padded, unpadded = _inputs([*live, 0], seed=41), _inputs(live, seed=41)
    rows = [3 * i + 5 for i in range(4)]

    cache, idx, warm = _paged_cache(padded, [True] * 4, rows, slots=24, dtype=dtype)
    before = cache.clone()
    # Poison unwritten outputs rather than relying on allocator contents.
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    monkeypatch.setattr(torch.utils.deterministic, "fill_uninitialized_memory", True)
    try:
        torch.use_deterministic_algorithms(True)
        _run_paged(padded, cache, idx, warm, use_fused=use_fused)
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)

    ref_cache, ref_idx, ref_warm = _paged_cache(
        unpadded, [True] * 3, rows[:3], 24, dtype=dtype
    )
    _run_paged(unpadded, ref_cache, ref_idx, ref_warm, use_fused=use_fused)

    assert torch.equal(cache[rows[3]], before[rows[3]]), (
        "the padded sequence's cache row was written"
    )
    torch.testing.assert_close(cache[ref_idx.long()], ref_cache[ref_idx.long()])


@pytest.mark.parametrize("groups", [2, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_paged_state_survives_the_group_split(
    groups: int, dtype: torch.dtype, monkeypatch
) -> None:
    """At G>1 the read and the write are different blocks of one launch."""
    _requires_kernel()
    _force_groups(monkeypatch, groups)
    inp = _inputs([1024, 512], seed=13)
    inp["h0"] = inp["h0"].to(dtype).float()
    rows = [6, 2]
    cache, idx, warm = _paged_cache(inp, [True, True], rows, slots=12, dtype=dtype)

    o_ref, ht_ref = _run(inp, use_fused=True)
    o_got, _ = _run_paged(inp, cache, idx, warm, use_fused=True)

    torch.testing.assert_close(o_got, o_ref, rtol=5e-3, atol=5e-3)
    torch.testing.assert_close(cache[idx.long()].float(), ht_ref, rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_paged_state_and_checkpoint_export_together(dtype: torch.dtype) -> None:
    """The checkpoint lands in its own row while the walk owns the state row."""
    _requires_kernel()
    inp = _inputs([1024], seed=14)
    inp["h0"] = inp["h0"].to(dtype).float()
    cache, idx, warm = _paged_cache(inp, [True], [3], slots=12)
    cache = cache.to(dtype)
    ckidx = torch.tensor([8], device="cuda", dtype=torch.int32)

    o_ref, ht_ref = _run(inp, use_fused=True)
    prefix = _prefix_inputs(inp, 0, 512)
    _, ck_ref = _run(prefix, use_fused=True)

    o_got, _ = _run_paged(
        inp,
        cache,
        idx,
        warm,
        use_fused=True,
        checkpoint_state=cache,
        checkpoint_offsets=torch.tensor([512], device="cuda", dtype=torch.int32),
        checkpoint_state_indices=ckidx,
    )
    torch.testing.assert_close(o_got, o_ref, rtol=5e-3, atol=5e-3)
    torch.testing.assert_close(cache[idx.long()].float(), ht_ref, rtol=5e-3, atol=5e-3)
    torch.testing.assert_close(
        cache[ckidx.long()].float(), ck_ref, rtol=5e-3, atol=5e-3
    )


def test_paged_state_rejects_a_dense_initial_state() -> None:
    """The two ways of passing the state are mutually exclusive."""
    _requires_kernel()
    inp = _inputs([256], seed=15)
    cache, idx, warm = _paged_cache(inp, [True], [1], slots=4)
    with pytest.raises(ValueError, match="replaces initial_state"):
        _run_paged(
            inp,
            cache,
            idx,
            warm,
            use_fused=True,
            initial_state=inp["h0"].clone(),
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("groups", [1, 2, 4])
def test_paged_checkpoint_can_resume_with_graph_replay(
    dtype: torch.dtype, groups: int, monkeypatch
) -> None:
    """Resume from a stored checkpoint, including cold zero-token padding."""
    _requires_kernel()
    _force_groups(monkeypatch, groups)
    inp = _inputs([1024], seed=47)
    cache, idx, warm = _paged_cache(inp, [True], [3], slots=12, dtype=dtype)
    ckidx = torch.tensor([8], device="cuda", dtype=torch.int32)
    _run_paged(
        inp,
        cache,
        idx,
        warm,
        use_fused=True,
        checkpoint_state=cache,
        checkpoint_offsets=torch.tensor([512], device="cuda", dtype=torch.int32),
        checkpoint_state_indices=ckidx,
    )

    # Compare against the same rounded checkpoint, not an uninterrupted FP32 walk.
    tail = dict(inp)
    for key in ("q", "k", "v", "raw_g", "raw_beta"):
        tail[key] = inp[key][:, 512:].contiguous()
    tail["cu"] = torch.tensor([0, 512], device="cuda", dtype=torch.int32)
    tail["h0"] = cache[ckidx.long()].float()
    o_ref, ht_ref = _run(tail, use_fused=True)

    tail["cu"] = torch.tensor([0, 512, 512], device="cuda", dtype=torch.int32)
    resume_idx = torch.tensor([8, 10], device="cuda", dtype=torch.int32)
    resume_warm = torch.tensor([True, False], device="cuda", dtype=torch.bool)
    before = cache.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _run_paged(tail, cache, resume_idx, resume_warm, use_fused=True)
    torch.cuda.current_stream().wait_stream(stream)
    cache.copy_(before)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        o_got, ht_got = _run_paged(tail, cache, resume_idx, resume_warm, use_fused=True)
    for _ in range(2):
        cache.copy_(before)
        graph.replay()
        assert ht_got is None
        torch.testing.assert_close(o_got, o_ref, rtol=5e-3, atol=5e-3)
        torch.testing.assert_close(
            cache[ckidx.long()].float(), ht_ref, rtol=5e-3, atol=5e-3
        )
        untouched = torch.arange(cache.shape[0], device="cuda") != 8
        assert torch.equal(cache[untouched], before[untouched])


@pytest.mark.parametrize("use_fused", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_padded_cache_stride_is_honoured(use_fused: bool, dtype: torch.dtype) -> None:
    """A mamba page may pad stride(0); only each state row is dense.

    The real `recurrent_state` is not a contiguous tensor, so a kernel that
    assumes a packed `H * V * K` row stride addresses the wrong rows. The
    other cases in this file all build a contiguous cache, which cannot
    exercise that.
    """
    _requires_kernel()
    seqlens = [1024, 512]
    inp = _inputs(seqlens, seed=21)
    inp["h0"] = inp["h0"].to(dtype).float()
    n = len(seqlens)
    row = NUM_HEADS * HEAD_DIM * HEAD_DIM
    # An odd BF16 row stride exercises unaligned vector loads and stores.
    slots, pad = 16, 513 if dtype == torch.bfloat16 else 512
    raw = torch.full((slots, row + pad), -7.0, device="cuda", dtype=dtype)
    cache = raw.as_strided(
        (slots, NUM_HEADS, HEAD_DIM, HEAD_DIM),
        (row + pad, HEAD_DIM * HEAD_DIM, HEAD_DIM, 1),
    )
    assert not cache.is_contiguous() and cache[0].is_contiguous()

    rows = [11, 3]
    idx = torch.tensor(rows, device="cuda", dtype=torch.int32)
    warm = torch.ones(n, dtype=torch.bool, device="cuda")
    for i, r in enumerate(rows):
        cache[r] = inp["h0"][i]
    before = raw.clone()

    o_ref, ht_ref = _run(inp, use_fused=use_fused)
    o_got, ht_got = _run_paged(inp, cache, idx, warm, use_fused=use_fused)

    assert ht_got is None
    torch.testing.assert_close(o_got, o_ref, rtol=5e-3, atol=5e-3)
    torch.testing.assert_close(cache[idx.long()].float(), ht_ref, rtol=5e-3, atol=5e-3)

    # The padding between rows, and every unowned row, must be untouched.
    untouched = torch.ones(slots, dtype=torch.bool, device="cuda")
    untouched[idx.long()] = False
    assert torch.equal(raw[untouched], before[untouched])
    assert torch.equal(raw[idx.long(), row:], before[idx.long(), row:]), (
        "the kernel wrote into the inter-row padding"
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_padded_checkpoint_stride_is_honoured(dtype: torch.dtype) -> None:
    """The checkpoint destination is the paged cache, which pads stride(0).

    Every other checkpoint case here builds a contiguous buffer, so none of
    them would catch a kernel that assumes a packed `H * V * K` row stride
    and writes the snapshot into a neighbouring block.
    """
    _requires_kernel()
    seqlens = [1024]
    inp = _inputs(seqlens, seed=31)
    inp["h0"] = inp["h0"].to(dtype).float()
    row = NUM_HEADS * HEAD_DIM * HEAD_DIM
    slots, pad = 16, 512
    raw = torch.full((slots, row + pad), -7.0, device="cuda", dtype=dtype)
    cache = raw.as_strided(
        (slots, NUM_HEADS, HEAD_DIM, HEAD_DIM),
        (row + pad, HEAD_DIM * HEAD_DIM, HEAD_DIM, 1),
    )
    assert not cache.is_contiguous()

    state_rows = [11]
    idx = torch.tensor(state_rows, device="cuda", dtype=torch.int32)
    warm = torch.ones(1, dtype=torch.bool, device="cuda")
    cache[state_rows[0]] = inp["h0"][0]
    ck_rows = [4]
    before = raw.clone()

    prefix = _prefix_inputs(inp, 0, 512)
    _, ck_ref = _run(prefix, use_fused=True)
    o_ref, ht_ref = _run(inp, use_fused=True)

    o_got, _ = _run_paged(
        inp,
        cache,
        idx,
        warm,
        use_fused=True,
        checkpoint_state=cache,
        checkpoint_offsets=torch.tensor([512], device="cuda", dtype=torch.int32),
        checkpoint_state_indices=torch.tensor(
            ck_rows, device="cuda", dtype=torch.int32
        ),
    )

    torch.testing.assert_close(o_got, o_ref, rtol=5e-3, atol=5e-3)
    torch.testing.assert_close(cache[idx.long()].float(), ht_ref, rtol=5e-3, atol=5e-3)
    torch.testing.assert_close(
        cache[ck_rows[0]].float(), ck_ref[0], rtol=5e-3, atol=5e-3
    )

    touched = torch.zeros(slots, dtype=torch.bool, device="cuda")
    touched[state_rows + ck_rows] = True
    assert torch.equal(raw[~touched], before[~touched])
    assert torch.equal(raw[touched, row:], before[touched, row:]), (
        "the kernel wrote into the inter-row padding"
    )


@pytest.mark.parametrize("seqlens", [[64], [4096], [513, 64, 1, 1200]])
def test_gluon_fused_norm_matches_separate_norm(
    seqlens: list[int], default_vllm_config
) -> None:
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated

    if not rocm_aiter_ops.is_kda_gluon_prefill_available():
        pytest.skip("AITER FlashKDA is not available here")

    inp = _inputs(seqlens, seed=len(seqlens))
    gate = torch.randn_like(inp["q"])
    norm = FusedRMSNormGated(HEAD_DIM, activation="sigmoid", device="cuda")
    torch.nn.init.normal_(norm.weight)

    o_ref, _ = _run(inp, use_fused=False, backend="gluon")
    o_ref = norm.forward_native(o_ref, gate)
    o_fused, _ = _run(
        inp,
        use_fused=False,
        backend="gluon",
        out_gate=gate,
        norm_weight=norm.weight,
        norm_eps=norm.eps,
    )

    torch.testing.assert_close(o_fused.float(), o_ref.float(), rtol=2e-2, atol=2e-2)
