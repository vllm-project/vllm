# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The mixed steps' host-time levers give the plain path's bits: the GDP
prefill gates kernel against PyTorch's eager ops, and the prebuilt SDSA FMHA
and CAKE MTP launches against FlashInfer's own calls, which their first-call
checks compare them with."""

import pytest
import torch
import torch.nn.functional as F

import vllm.utils.gpu_sync_debug as gsd
from vllm.models.nemotron_shortcut.nvidia import mixed_fast
from vllm.models.nemotron_shortcut.nvidia.gdp import missing_gdp_kernels
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA")


@pytest.mark.parametrize("num_tokens", [1, 7, 300])
@pytest.mark.parametrize("heads,num_householder", [(4, 1), (6, 3)])
@pytest.mark.parametrize("strided", [False, True])
def test_gdp_gates_match_eager(num_tokens, heads, num_householder, strided):
    gen = torch.Generator(device="cuda").manual_seed(num_tokens * heads)
    width = heads * (1 + num_householder) + (5 if strided else 0)
    ab = torch.randn(num_tokens, width, device="cuda", generator=gen) * 4
    ab = ab.to(torch.bfloat16)
    a = ab[:, :heads]
    b = ab[:, heads : heads * (1 + num_householder)]
    if not strided:
        a, b = a.contiguous(), b.contiguous()
    dt_bias = torch.randn(heads, device="cuda", generator=gen)
    neg_exp_a = -torch.rand(heads, device="cuda", generator=gen).exp()

    gates = mixed_fast.gdp_gates(a, b, dt_bias, neg_exp_a, num_householder)
    assert gates is not None
    g, beta = gates
    ref_g = (neg_exp_a * F.softplus(a + dt_bias)).exp()
    ref_beta = b.reshape(num_tokens, num_householder, heads).sigmoid().float()
    assert torch.equal(g, ref_g)
    assert torch.equal(beta, ref_beta)


def test_gdp_gates_decline_other_layouts():
    a = torch.zeros(4, 4, device="cuda", dtype=torch.float32)
    b = torch.zeros(4, 4, device="cuda", dtype=torch.bfloat16)
    dt_bias = torch.zeros(4, device="cuda")
    assert mixed_fast.gdp_gates(a, b, dt_bias, dt_bias, 1) is None


def _fmha_inputs(rows: int, heads: int = 32, top_k: int = 2048):
    """One SDSA `converted_attention` call's operands: FP8 [K | V] rows of
    page size 1, each decode row's K and V lists over them (`top_k` slots, the
    first `lengths` live), an FP8 query, and the FMHA's workspace and zeroed
    split-KV counters."""
    from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

    from vllm.models.nemotron_shortcut.nvidia.sdsa import backend
    from vllm.utils.platform_utils import num_compute_units

    gen = torch.Generator(device="cuda").manual_seed(rows)
    e4m3, head = torch.float8_e4m3fn, 256
    rows_kv = torch.randn(rows * top_k, 1, 1, 2 * head, device="cuda", generator=gen)
    keys, values = rows_kv.to(e4m3).chunk(2, dim=-1)
    slots = torch.arange(rows * top_k, device="cuda", dtype=torch.int32)
    tables = slots.view(rows, 1, top_k).expand(rows, 2, top_k).contiguous()
    lengths = torch.randint(
        1, top_k + 1, (rows,), device="cuda", dtype=torch.int32, generator=gen
    )
    query = torch.randn(rows, heads, head, device="cuda", generator=gen).to(e4m3)
    workspace = torch.zeros(128 << 20, dtype=torch.uint8, device="cuda")
    counters = torch.zeros(
        get_trtllm_gen_multi_ctas_kv_counter_bytes(
            backend._CORE_MAX_ROWS, heads, num_compute_units(query.device.index)
        ),
        dtype=torch.uint8,
        device="cuda",
    )
    return keys, values, tables, lengths, query, workspace, counters


def _sync_checked(monkeypatch):
    """`with_gpu_sync_check` as a forward after warm-up runs under CI's
    VLLM_GPU_SYNC_CHECK=error: torch's sync debug mode is on inside the
    decorated call, and a host wait for the GPU there raises."""
    monkeypatch.setattr(gsd, "_SYNC_CHECK_MODE", "error")
    monkeypatch.setattr(gsd, "_sync_check_enabled", False)
    gsd.enable_gpu_sync_check()
    return gsd.with_gpu_sync_check


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="needs trtllm-gen's SM10x token-sparse FMHA",
)
@torch.inference_mode()
def test_sparse_decode_launcher_checks_against_the_wrapper(monkeypatch):
    """The process's first launch runs FlashInfer's wrapper and the prebuilt
    argument list into separate outputs, and the direct launches turn on only
    when the two agree bit for bit. Under the sync check, as here, that waits
    until the comparison has reached the host. Under a CUDA graph capture the
    wrapper runs and the check waits for an eager launch; an argument the
    wrapper would not pass fails the check, and the wrapper's output stays
    the result."""
    rows, top_k, bmm1, bmm2 = 6, 2048, 0.0625 * 0.7, 1.3
    keys, values, tables, lengths, query, workspace, counters = _fmha_inputs(rows)

    def launcher():
        return mixed_fast.SparseDecodeLauncher(
            keys, values, workspace, counters, top_k, bmm1, bmm2
        )

    expected = torch.zeros(rows, 32, 256, dtype=torch.bfloat16, device="cuda")
    launcher()._wrapper(query, expected, tables, lengths)
    assert expected.abs().sum() > 0

    monkeypatch.setitem(mixed_fast._FMHA_CHECK, "state", None)
    monkeypatch.setitem(mixed_fast._FMHA_CHECK, "check", None)
    captured, out = launcher(), torch.zeros_like(expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured(query, out, tables, lengths)
    graph.replay()
    torch.accelerator.synchronize()
    assert mixed_fast._FMHA_CHECK["state"] is None
    assert mixed_fast._FMHA_CHECK["check"] is None
    assert torch.equal(out, expected)

    checked = _sync_checked(monkeypatch)

    @checked
    def launch_all():
        launcher().launch_all(query, out, tables, lengths, 4)

    @checked
    def launch():
        launcher()(query, out, tables, lengths)

    # The checked launches, the ones that read the comparison, then the
    # direct ones alone.
    for _ in range(3):
        out.zero_()
        launch_all()
        assert torch.equal(out, expected)
        torch.accelerator.synchronize()  # the comparison reaches the host
    assert mixed_fast._FMHA_CHECK["state"] is True

    args = mixed_fast.SparseDecodeLauncher.args

    def wrong_scale(self, *a, **kw):
        listed = args(self, *a, **kw)
        listed[11] *= 2  # bmm1_scale
        return listed

    monkeypatch.setattr(mixed_fast.SparseDecodeLauncher, "args", wrong_scale)
    monkeypatch.setitem(mixed_fast._FMHA_CHECK, "state", None)
    for _ in range(2):  # the checked launch, then the one that reads it
        out.zero_()
        launch()
        assert torch.equal(out, expected)
        torch.accelerator.synchronize()
    assert mixed_fast._FMHA_CHECK["state"] is False


def _cake_case(width: int):
    """`call(fn, pool)`, one CAKE MTP call of `fn` (FlashInfer's function or a
    launcher) on a state pool into a new output that it returns, and the pool
    to copy for it: a decode that writes its state back in place (width 1) or
    a verify window that scatters a state per token."""
    batch, heads, n, key, value = 3, 8, 2, 128, 64
    gen = torch.Generator(device="cuda").manual_seed(width)

    def randn(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device="cuda", generator=gen).to(dtype)

    q, a = randn(batch, width, heads, key), randn(batch, width, heads)
    k, v = randn(batch, width, n, heads, key), randn(batch, width, n, heads, value)
    b = randn(batch, width, n, heads)
    A_log, dt_bias = (
        randn(heads, dtype=torch.float32),
        randn(heads, dtype=torch.float32),
    )
    pool = randn(batch * (width + 1) + 1, heads, value, key, dtype=torch.float32)
    read = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
    read[1] = -1  # a padding row: no read, no output, no write
    if width == 1:  # the mixer's decode: the new state back into its slot
        slots = read[:, None].clone()
    else:
        slots = torch.arange(
            batch + 1, batch * (width + 1) + 1, device="cuda", dtype=torch.int32
        ).view(batch, width)

    def call(fn, pool):
        out = torch.full((batch, width, heads, value), 7.0, device="cuda")
        out = out.bfloat16()
        result, _ = fn(
            q=q,
            k=k,
            v=v,
            initial_state=pool,
            initial_state_indices=read,
            A_log=A_log,
            a=a,
            dt_bias=dt_bias,
            b=b,
            ssm_state_indices=slots,
            disable_state_update=False,
            use_qk_l2norm=True,
            output=out,
        )
        assert result is out
        return out

    return call, pool


@pytest.mark.skipif(
    not any(current_platform.is_device_capability(cap) for cap in (90, 100, 103))
    or bool(missing_gdp_kernels()),
    reason="needs FlashInfer's CAKE GDP kernels on SM90 or SM10x",
)
@pytest.mark.parametrize("width", [1, 4], ids=["decode_in_place", "verify"])
@torch.inference_mode()
def test_cake_mtp_launcher_checks_against_the_wrapper(width, monkeypatch):
    """A call signature's first call runs the prebuilt launch with no state
    writes into a copy of the output, then FlashInfer's wrapper, and keeps the
    direct launch only if both outputs agree bit for bit; under the sync
    check, as here, once that comparison has reached the host. Output and
    state pool equal the wrapper's alone on those calls and on a direct one,
    for a decode that writes its state back in place and for a verify window
    that scatters a state per token; an argument the wrapper would not pass
    keeps the wrapper."""
    from flashinfer.cake_gdp import cake_gated_delta_product_mtp

    call, pool = _cake_case(width)
    expected_pool = pool.clone()
    expected = call(cake_gated_delta_product_mtp, expected_pool)
    checked_call = _sync_checked(monkeypatch)(call)
    launcher = mixed_fast.CakeMtpLauncher()
    # The checked call, the one that reads the comparison, then a direct one.
    for _ in range(3):
        state = pool.clone()
        assert torch.equal(checked_call(launcher, state), expected)
        assert torch.equal(state, expected_pool)
        torch.accelerator.synchronize()  # the comparison reaches the host
    (entry,) = launcher.entries.values()
    assert entry

    values = mixed_fast.CakeMtpLauncher._values

    def wrong_scale(*args):
        named = values(*args)
        named["scale"] *= 2
        return named

    monkeypatch.setattr(
        mixed_fast.CakeMtpLauncher, "_values", staticmethod(wrong_scale)
    )
    launcher = mixed_fast.CakeMtpLauncher()
    for _ in range(2):  # the checked call, then the one that reads it
        state = pool.clone()
        assert torch.equal(checked_call(launcher, state), expected)
        assert torch.equal(state, expected_pool)
        torch.accelerator.synchronize()
    assert list(launcher.entries.values()) == [False]


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100)
    or bool(missing_gdp_kernels()),
    reason="needs trtllm-gen's SM10x token-sparse FMHA and the CAKE GDP kernels",
)
@torch.inference_mode()
def test_first_call_checks_do_not_sync(monkeypatch):
    """CI runs the model under VLLM_GPU_SYNC_CHECK=error, which fails a
    forward that waits for the GPU. Both launchers' first-call checks run
    under that check, as a forward after warm-up makes them, and still turn
    the direct launches on: the host reads each comparison only once it has
    landed."""
    from flashinfer.cake_gdp import cake_gated_delta_product_mtp

    keys, values, tables, lengths, query, workspace, counters = _fmha_inputs(6)

    def sdsa():
        return mixed_fast.SparseDecodeLauncher(
            keys, values, workspace, counters, 2048, 0.0625 * 0.7, 1.3
        )

    call, pool = _cake_case(4)
    cake = mixed_fast.CakeMtpLauncher()
    # The plain calls load the kernels' modules, as warm-up does.
    expected = torch.zeros(6, 32, 256, dtype=torch.bfloat16, device="cuda")
    sdsa()._wrapper(query, expected, tables, lengths)
    expected_cake = call(cake_gated_delta_product_mtp, pool.clone())

    monkeypatch.setitem(mixed_fast._FMHA_CHECK, "state", None)
    monkeypatch.setitem(mixed_fast._FMHA_CHECK, "check", None)
    out = torch.zeros_like(expected)

    @_sync_checked(monkeypatch)
    def forward():
        sdsa().launch_all(query, out, tables, lengths, 4)
        return call(cake, pool.clone())

    # The checked calls, the ones that read the comparisons, then direct ones.
    for _ in range(3):
        got = forward()
        assert torch.equal(out, expected)  # outside the checked forward
        assert torch.equal(got, expected_cake)
    assert mixed_fast._FMHA_CHECK["state"] is True
    (entry,) = cake.entries.values()
    assert entry


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100)
    or bool(missing_gdp_kernels()),
    reason="needs trtllm-gen's SM10x token-sparse FMHA and the CAKE GDP kernels",
)
@torch.inference_mode()
def test_first_call_checks_decide_at_once_without_the_sync_check(monkeypatch):
    """Outside the sync check (warm-up, the eager run before each CUDA graph
    capture, serving without VLLM_GPU_SYNC_CHECK) both launchers compare on
    the host and decide on their first call, so a graph captured right after
    holds the direct launches, not FlashInfer's wrappers."""
    from flashinfer.cake_gdp import cake_gated_delta_product_mtp

    keys, values, tables, lengths, query, workspace, counters = _fmha_inputs(6)

    def sdsa():
        return mixed_fast.SparseDecodeLauncher(
            keys, values, workspace, counters, 2048, 0.0625 * 0.7, 1.3
        )

    call, pool = _cake_case(4)
    cake = mixed_fast.CakeMtpLauncher()
    expected = torch.zeros(6, 32, 256, dtype=torch.bfloat16, device="cuda")
    sdsa()._wrapper(query, expected, tables, lengths)
    expected_cake = call(cake_gated_delta_product_mtp, pool.clone())

    wrapper_calls = {"sdsa": 0, "cake": 0}

    def counted(name, fn):
        def counting(*args, **kwargs):
            wrapper_calls[name] += 1
            return fn(*args, **kwargs)

        return counting

    sdsa_wrapper = mixed_fast.SparseDecodeLauncher._wrapper
    monkeypatch.setattr(
        mixed_fast.SparseDecodeLauncher, "_wrapper", counted("sdsa", sdsa_wrapper)
    )
    monkeypatch.setattr(cake, "wrapper", counted("cake", cake.wrapper))
    monkeypatch.setitem(mixed_fast._FMHA_CHECK, "state", None)
    monkeypatch.setitem(mixed_fast._FMHA_CHECK, "check", None)
    out = torch.zeros_like(expected)

    def forward():
        sdsa().launch_all(query, out, tables, lengths, 4)
        return call(cake, pool.clone())

    assert torch.cuda.get_sync_debug_mode() == 0
    assert torch.equal(forward(), expected_cake)
    assert torch.equal(out, expected)
    # Decided on the first call: the SDSA launches' second part went direct.
    assert mixed_fast._FMHA_CHECK["state"] is True
    (entry,) = cake.entries.values()
    assert entry
    assert wrapper_calls == {"sdsa": 1, "cake": 1}

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = forward()
    out.zero_()
    graph.replay()
    torch.accelerator.synchronize()
    assert wrapper_calls == {"sdsa": 1, "cake": 1}
    assert torch.equal(out, expected)
    assert torch.equal(got, expected_cake)
