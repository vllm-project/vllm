# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The mixed steps' host-time levers give the plain path's bits: the GDP
prefill gates kernel against PyTorch's eager ops, and the prebuilt SDSA FMHA
and CAKE MTP launches against FlashInfer's own calls, and their one-time
checks against those calls, which raise on a mismatch."""

import pytest
import torch
import torch.nn.functional as F

import vllm.utils.gpu_sync_debug as gsd
from tests.models.nemotron_shortcut.utils import make_config, save_checkpoint_config
from vllm import SamplingParams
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


def _decode_wrapper(keys, values, workspace, counters, top_k, bmm1, bmm2, *call):
    """FlashInfer's own call that SparseDecodeLauncher replaces."""
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache

    query, out, tables, lengths = call
    trtllm_batch_decode_with_kv_cache(
        query,
        (keys, values),
        workspace,
        tables,
        lengths,
        top_k,
        bmm1_scale=bmm1,
        bmm2_scale=bmm2,
        out=out,
        backend="trtllm-gen",
        uses_shared_paged_kv_idx=False,
        multi_ctas_kv_counter_buffer=counters,
        sparse_top_k=top_k,
    )


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="needs trtllm-gen's SM10x token-sparse FMHA",
)
@torch.inference_mode()
def test_sparse_decode_launcher_matches_the_wrapper(monkeypatch):
    """The prebuilt argument list gives FlashInfer's wrapper's output bit for
    bit: one launch over all rows, launches of 4 rows, in a CUDA graph and
    under CI's sync check (no host wait), once the one-time check has run
    (the next test checks it); a wrong argument (a doubled BMM1 scale) shows
    in the output."""
    monkeypatch.setattr(mixed_fast, "_FMHA_CHECKED", [True])
    rows, top_k, bmm1, bmm2 = 6, 2048, 0.0625 * 0.7, 1.3
    keys, values, tables, lengths, query, workspace, counters = _fmha_inputs(rows)
    operands = (keys, values, workspace, counters, top_k, bmm1, bmm2)

    def launcher():
        return mixed_fast.SparseDecodeLauncher(*operands)

    expected = torch.zeros(rows, 32, 256, dtype=torch.bfloat16, device="cuda")
    _decode_wrapper(*operands, query, expected, tables, lengths)
    assert expected.abs().sum() > 0

    out = torch.zeros_like(expected)
    launcher()(query, out, tables, lengths)
    assert torch.equal(out, expected)

    captured = launcher()
    out.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured.launch_all(query, out, tables, lengths, 4)
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(out, expected)

    @_sync_checked(monkeypatch)
    def launch_all():
        launcher().launch_all(query, out, tables, lengths, 4)

    out.zero_()
    launch_all()
    assert torch.equal(out, expected)

    args = mixed_fast.SparseDecodeLauncher.args

    def wrong_scale(self, *a, **kw):
        listed = args(self, *a, **kw)
        listed[11] *= 2  # bmm1_scale
        return listed

    monkeypatch.setattr(mixed_fast.SparseDecodeLauncher, "args", wrong_scale)
    out.zero_()
    launcher()(query, out, tables, lengths)
    assert not torch.equal(out, expected)


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="needs trtllm-gen's SM10x token-sparse FMHA",
)
@torch.inference_mode()
def test_sparse_decode_launcher_checks_once_and_raises_on_a_mismatch(monkeypatch):
    """The process's first launch where the host may wait runs FlashInfer's
    call and the prebuilt argument list and compares them bit for bit: equal
    outputs pass once, a wrong argument (a doubled BMM1 scale) raises. Under
    CI's sync check the check waits and the launch goes direct."""
    rows, top_k, bmm1, bmm2 = 6, 2048, 0.0625 * 0.7, 1.3
    keys, values, tables, lengths, query, workspace, counters = _fmha_inputs(rows)
    operands = (keys, values, workspace, counters, top_k, bmm1, bmm2)

    def launcher():
        return mixed_fast.SparseDecodeLauncher(*operands)

    expected = torch.zeros(rows, 32, 256, dtype=torch.bfloat16, device="cuda")
    _decode_wrapper(*operands, query, expected, tables, lengths)
    monkeypatch.setattr(mixed_fast, "_FMHA_CHECKED", [False])
    out = torch.zeros_like(expected)

    @_sync_checked(monkeypatch)
    def checked_launch():
        launcher()(query, out, tables, lengths)

    checked_launch()
    assert mixed_fast._FMHA_CHECKED[0] is False
    assert torch.equal(out, expected)
    out.zero_()
    launcher().launch_all(query, out, tables, lengths, 4)
    assert mixed_fast._FMHA_CHECKED[0] is True
    assert torch.equal(out, expected)

    args = mixed_fast.SparseDecodeLauncher.args

    def wrong_scale(self, *a, **kw):
        listed = args(self, *a, **kw)
        listed[11] *= 2  # bmm1_scale
        return listed

    monkeypatch.setattr(mixed_fast.SparseDecodeLauncher, "args", wrong_scale)
    monkeypatch.setattr(mixed_fast, "_FMHA_CHECKED", [False])
    with pytest.raises(RuntimeError, match="bit for bit"):
        launcher()(query, torch.zeros_like(expected), tables, lengths)


def _cake_case(width: int, shared_slot: bool = False, batch: int = 3):
    """`call(fn, pool)`, one CAKE MTP call of `fn` (FlashInfer's function or a
    launcher) on a state pool into a new output that it returns, and the pool
    to copy for it: a decode that writes its state back in place (width 1) or
    a verify window that scatters a state per token, for `batch` rows.
    `shared_slot` puts every row on one read slot."""
    heads, n, key, value = 8, 2, 128, 64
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
    if shared_slot:  # as CUDA graph warm-up batches: every row on one slot
        read.fill_(1)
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
def test_cake_mtp_launcher_matches_the_wrapper(width, monkeypatch):
    """The prebuilt launch gives FlashInfer's wrapper's output and state pool
    bit for bit, on a call signature's first call and after, under CI's sync
    check (no host wait, so no one-time check), for a decode that writes its
    state back in place and for a verify window that scatters a state per
    token. Outside the sync check a signature's first call is checked against
    FlashInfer's call: equal outputs pass, a wrong argument (a doubled scale)
    raises."""
    from flashinfer.cake_gdp import cake_gated_delta_product_mtp

    call, pool = _cake_case(width)
    expected_pool = pool.clone()
    expected = call(cake_gated_delta_product_mtp, expected_pool)
    checked_call = _sync_checked(monkeypatch)(call)
    launcher = mixed_fast.CakeMtpLauncher()
    for _ in range(2):  # the call that builds the launch, then one that reuses it
        state = pool.clone()
        assert torch.equal(checked_call(launcher, state), expected)
        assert torch.equal(state, expected_pool)
    assert len(launcher.entries) == 1

    values = mixed_fast.CakeMtpLauncher._values

    def wrong_scale(*args):
        named = values(*args)
        named["scale"] *= 2
        return named

    state = pool.clone()  # checked first call, outside the sync check
    assert torch.equal(call(mixed_fast.CakeMtpLauncher(), state), expected)
    assert torch.equal(state, expected_pool)
    monkeypatch.setattr(
        mixed_fast.CakeMtpLauncher, "_values", staticmethod(wrong_scale)
    )
    wrong = checked_call(mixed_fast.CakeMtpLauncher(), pool.clone())
    assert not torch.equal(wrong, expected)
    with pytest.raises(RuntimeError, match="bit for bit"):
        call(mixed_fast.CakeMtpLauncher(), pool.clone())


@pytest.mark.skipif(
    not any(current_platform.is_device_capability(cap) for cap in (90, 100, 103))
    or bool(missing_gdp_kernels()),
    reason="needs FlashInfer's CAKE GDP kernels on SM90 or SM10x",
)
@torch.inference_mode()
def test_cake_mtp_launcher_skips_the_wrapper(monkeypatch):
    """Inside the launcher's rules the wrapper runs once, as the checked
    first call of a signature, and not again: not on later calls, and not in
    a CUDA graph captured after it, which replays the direct launch."""
    from flashinfer.cake_gdp import cake_gated_delta_product_mtp

    call, pool = _cake_case(4)
    expected_pool = pool.clone()
    expected = call(cake_gated_delta_product_mtp, expected_pool)
    launcher = mixed_fast.CakeMtpLauncher()
    wrapper, wrapper_calls = launcher.wrapper, []

    def counted(**kwargs):
        wrapper_calls.append(1)
        return wrapper(**kwargs)

    monkeypatch.setattr(launcher, "wrapper", counted)
    assert torch.equal(call(launcher, pool.clone()), expected)
    assert wrapper_calls == [1]
    assert torch.equal(call(launcher, pool.clone()), expected)
    state = pool.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = call(launcher, state)
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(got, expected)
    assert torch.equal(state, expected_pool)
    assert wrapper_calls == [1]


@pytest.mark.skipif(
    not any(current_platform.is_device_capability(cap) for cap in (90, 100, 103))
    or bool(missing_gdp_kernels()),
    reason="needs FlashInfer's CAKE GDP kernels on SM90 or SM10x",
)
@pytest.mark.parametrize("batch", [3, 512], ids=["three_rows", "warmup_batch"])
@torch.inference_mode()
def test_cake_mtp_launcher_defers_the_check_when_rows_share_a_slot(batch):
    """A first call whose rows share a state slot (FlashInfer's output is then
    undefined) goes through the wrapper without the check; the next call of
    the same key, with a slot per row, is checked and builds the launch. With
    512 rows on one slot, as in CUDA graph warm-up batches, FlashInfer's rows
    race on that slot, so a check of that first call could fail."""
    launcher = mixed_fast.CakeMtpLauncher()
    shared, pool = _cake_case(1, shared_slot=True, batch=batch)
    shared(launcher, pool.clone())
    assert not launcher.entries
    call, pool = _cake_case(1, batch=batch)
    expected_pool = pool.clone()
    expected = call(launcher.wrapper, expected_pool)
    state = pool.clone()
    assert torch.equal(call(launcher, state), expected)
    assert torch.equal(state, expected_pool)
    assert len(launcher.entries) == 1


@pytest.mark.skipif(
    not any(current_platform.is_device_capability(cap) for cap in (90, 100, 103))
    or bool(missing_gdp_kernels()),
    reason="needs FlashInfer's CAKE GDP kernels on SM90 or SM10x",
)
def test_engine_starts_with_large_decode_graphs(tmp_path, vllm_runner):
    """Startup profiles the two largest decode CUDA graphs with a GDP state
    slot per row. Before capturing each graph, it runs the graph's batch
    eagerly with every row on one slot. With 256 rows, FlashInfer's rows race
    on that slot, so the CAKE MTP first-call check must not stop engine
    startup. No MTP, so decodes reach that launcher."""
    vocab = 32
    text = make_config(
        layer_types=["linear_attention", "mlp", "full_attention"],
        vocab_size=vocab,
        hidden_size=1024,
        num_attention_heads=8,
        head_dim=128,
        # GDP's kernels take 64-dim heads and 128-dim keys.
        gdp_num_heads=8,
        gdp_num_groups=8,
        gdp_head_dim=64,
        gdp_key_head_dim=128,
        max_position_embeddings=1024,
        tie_word_embeddings=False,
    )
    # The last token id is the image token, so the prompts do not use it.
    save_checkpoint_config(tmp_path, text, image_token_id=vocab - 1)
    with vllm_runner(
        str(tmp_path),
        trust_remote_code=True,  # the checkpoint's config is remote code
        load_format="dummy",
        skip_tokenizer_init=True,
        dtype="bfloat16",
        block_size=None,  # the hybrid model picks it
        max_num_seqs=512,
        compilation_config={"cudagraph_capture_sizes": [256, 384, 512]},
        limit_mm_per_prompt={"image": 0, "video": 0},
    ) as vllm:
        outputs = vllm.llm.generate(
            [{"prompt_token_ids": [1, 2, 3]}, {"prompt_token_ids": [4, 5]}],
            SamplingParams(temperature=0, max_tokens=8, ignore_eos=True),
        )
    assert [len(output.outputs[0].token_ids) for output in outputs] == [8, 8]
