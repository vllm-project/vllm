# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP replay on B200 / B300 with FlashInfer's op: decode continuing the
regular prefill against an FP32 prefill over the whole sequence, a mixed spec
+ prefill step's in-place and gathered paths, the bookkeeping kernels against
their PyTorch references (`gdp_replay_reference.py`), and a prefix-cache hit
that prefills from a published block. Needs FlashInfer with
`gdp_conv_replay_decode`.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.config import CacheConfig, get_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointMetadata
from vllm.models.nemotron_shortcut.nvidia.gdp import (
    NemotronShortcutGDPMixer,
    gdp_replay_state_dtype,
    gdp_replay_state_shape,
)
from vllm.models.nemotron_shortcut.nvidia.gdp_replay import (
    GdpReplayPage,
    GdpReplayPlanner,
    _plan_step_kernel,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.worker.replayssm_utils import (
    ReplaySSMModelContext,
    _postprocess_replayssm_kernel,
)

from .gdp_replay_reference import ReferencePlanner
from .utils import make_config, run_replay, triton_compiles

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="gdp_conv_replay runs on sm_100a / sm_103a",
)

HEADS, NUM_SPEC, BATCH = 6, 3, 4
TOKENS = NUM_SPEC + 1


@pytest.fixture
def forward_context(dist_init):
    pytest.importorskip("flashinfer.gdp_conv_replay_decode")
    with torch.inference_mode(), set_forward_context(None, get_current_vllm_config()):
        yield


def _mixer(
    replay: bool,
    prefix: str,
    heads: int = HEADS,
    g_clamp: float | None = None,
    ssm_dtype="auto",
) -> NemotronShortcutGDPMixer:
    config = make_config(
        hidden_size=64,
        layer_types=["linear_attention"],
        gdp_num_heads=heads,
        gdp_num_groups=heads,
        gdp_head_dim=64,
        gdp_key_head_dim=128,
        gdp_num_householder=3,
        gdp_conv_kernel=4,
        gdp_norm_eps=1e-5,
        gdp_g_clamp_value=g_clamp,
    )
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        mixer = NemotronShortcutGDPMixer(
            config,
            cache_config=CacheConfig(
                use_replayssm=replay, mamba_ssm_cache_dtype=ssm_dtype
            ),
            prefix=prefix,
        )
    mixer.num_spec = NUM_SPEC
    mixer.replay_capture_sizes = []
    return mixer


def _page(
    num_blocks: int, heads: int = HEADS, *, ssm_dtype="auto"
) -> GdpReplayPage[torch.Tensor]:
    shapes = gdp_replay_state_shape(1, heads, heads, 128, 64, 4, 3, NUM_SPEC)
    dtypes = gdp_replay_state_dtype(torch.bfloat16, "auto", ssm_dtype)
    return GdpReplayPage._make(
        torch.zeros(num_blocks, *shape, dtype=dtype, device="cuda")
        for shape, dtype in zip(shapes, dtypes, strict=True)
    )


def _metadata(blocks: torch.Tensor, num_accepted: torch.Tensor) -> SimpleNamespace:
    """Uniform verify windows of TOKENS tokens; `blocks` is [batch, TOKENS]."""
    batch = blocks.size(0)
    tokens = batch * TOKENS
    return SimpleNamespace(
        num_actual_tokens=tokens,
        spec_sequence_masks=torch.ones(batch, dtype=torch.bool, device="cuda"),
        num_prefills=0,
        num_decodes=0,
        num_spec_decodes=batch,
        num_spec_decode_tokens=tokens,
        spec_sequence_masks_cpu=torch.ones(batch, dtype=torch.bool),
        spec_token_indx=torch.arange(tokens, device="cuda"),
        non_spec_token_indx=torch.empty(0, dtype=torch.long, device="cuda"),
        spec_state_indices_tensor=blocks,
        spec_query_start_loc=torch.arange(
            0, tokens + 1, TOKENS, dtype=torch.int32, device="cuda"
        ),
        num_accepted_tokens=num_accepted,
    )


def _returning(metadata: SimpleNamespace):
    return lambda: metadata


def _norm_weight(heads: int) -> torch.Tensor:
    return (1 + 0.5 * torch.randn(heads * 64, device="cuda")).to(torch.bfloat16)


def _normed(
    mixer: NemotronShortcutGDPMixer, core: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    """The layer's RMSNormGated of GDP outputs `core`, gated by the leading
    columns of their in_proj `rows`; the replay path's output."""
    num_tokens = core.size(0)
    flat = core.reshape(num_tokens, mixer.value_dim)
    normed = mixer.norm(flat, rows[:, : mixer.value_dim])
    return normed.view(num_tokens, mixer.num_heads, 64)


# Decays below -2 are common in these tests' inputs, so a clamp at 2 bites.
CLAMP = 2.0


# ---------------------------------------------------------------------------
# Prefill -> replay handoff, on one rank and across a prefill / decode TP change.

PROMPT_LENS = (2, 5, 17, 33)  # 2 < conv taps: the prompt's missing taps are 0
HANDOFF_STEPS = 8


def _width(heads: int) -> int:
    """One in_proj row: z | conv (V3 | K3 | Q) | b | a."""
    return heads * (64 + 704 + 4)


def _shared_weights(heads: int) -> dict[str, torch.Tensor]:
    conv_dim = heads * 704
    return {
        "conv": torch.randn(conv_dim, 1, 4, device="cuda") * 0.3,
        "a_log": torch.log(torch.empty(heads, device="cuda").uniform_(1, 16)),
        "dt_bias": torch.randn(heads, device="cuda") * 0.5,
        "norm": _norm_weight(heads),
    }


def _load(mixer: NemotronShortcutGDPMixer, weights: dict[str, torch.Tensor]) -> None:
    mixer.conv1d.weight.data.copy_(weights["conv"])
    mixer.A_log.data.copy_(weights["a_log"])
    mixer.dt_bias.data.copy_(weights["dt_bias"])
    mixer.norm.weight.data.copy_(weights["norm"])


def _sequences(heads: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Per-request prompts, and per-step verify windows of TOKENS tokens."""

    def rows(n: int) -> torch.Tensor:
        return torch.randn(n, _width(heads), device="cuda").to(torch.bfloat16)

    prompts = [rows(n) for n in PROMPT_LENS]
    steps = [rows(len(PROMPT_LENS) * TOKENS) for _ in range(HANDOFF_STEPS)]
    return prompts, steps


def _loc(lens) -> torch.Tensor:
    loc = torch.zeros(len(lens) + 1, dtype=torch.int32, device="cuda")
    loc[1:] = torch.tensor(lens, device="cuda").cumsum(0)
    return loc


def _split_row(mixer: NemotronShortcutGDPMixer, rows: torch.Tensor):
    _, conv, b, a = rows.split(
        [mixer.value_dim, mixer.conv_dim, 3 * mixer.num_heads, mixer.num_heads],
        dim=-1,
    )
    return conv, b, a


def _reference(
    tag: str, heads: int, weights, prompts, steps, g_clamp: float | None = None
) -> list[list[torch.Tensor]]:
    """FP32-state prefill over each request's whole sequence (prompt, then every
    window fully accepted), with g clamped in FP32 if `g_clamp`, then the
    layer's gated norm: the outputs every step's window must reproduce."""
    ref = _mixer(False, f"gdp_ref_{tag}", heads)
    _load(ref, weights)
    batch = len(prompts)
    seqs = [
        torch.cat([p] + [s[r * TOKENS : (r + 1) * TOKENS] for s in steps])
        for r, p in enumerate(prompts)
    ]
    seq_rows = torch.cat(seqs)
    conv, b, a = _split_row(ref, seq_rows)
    out = ref._prefill(
        conv.contiguous(),
        b.contiguous(),
        a.contiguous(),
        ref.conv1d.weight.view(ref.conv_dim, 4),
        _page(1 + batch, heads, ssm_dtype="float32"),
        _loc([len(s) for s in seqs]),
        1 + torch.arange(batch, dtype=torch.int32, device="cuda"),
        torch.zeros(batch, dtype=torch.bool, device="cuda"),
        None,
        g_clamp=g_clamp,
    )
    out = _normed(ref, out.view(-1, heads, 64), seq_rows)
    loc = _loc([len(s) for s in seqs]).tolist()
    windows = []
    for step in range(len(steps)):
        windows.append(
            [
                out[
                    loc[r] + len(p) + step * TOKENS : loc[r]
                    + len(p)
                    + (step + 1) * TOKENS
                ]
                for r, p in enumerate(prompts)
            ]
        )
    return windows


def _replay_mixer(
    heads: int,
    prefix: str,
    weights,
    batch: int,
    g_clamp: float | None = None,
    ssm_dtype="auto",
) -> NemotronShortcutGDPMixer:
    name = f"model.layers.0.{prefix}"
    mixer = _mixer(True, name, heads, g_clamp, ssm_dtype)
    _load(mixer, weights)
    mixer.kv_cache = _page(1 + batch, heads, ssm_dtype=ssm_dtype)
    assert mixer.gdp_replay_planner is not None
    mixer.gdp_replay_planner.bind(mixer.kv_cache.trackers)
    return mixer


def _worker(mixer, table, block_size=16, publish=False):
    page = mixer.kv_cache
    spec = MambaSpec(
        block_size=block_size,
        shapes=tuple(t.shape[1:] for t in page),
        dtypes=tuple(t.dtype for t in page),
    )
    return ReplaySSMModelContext.create(
        [([mixer], spec, table)], table.size(0), materialize_prefixes=publish
    )


def _commit(worker, accepted, *, query=None, computed=None, prefill=None, live=None):
    worker.postprocess(
        idx_mapping=None,
        query_metadata=accepted.clone() if query is None else query,
        query_metadata_is_cumulative=False,
        num_computed_tokens=accepted.clone() if computed is None else computed,
        num_computed_is_post_step=True,
        num_accepted_tokens=accepted,
        is_prefilling=torch.zeros_like(accepted, dtype=torch.bool)
        if prefill is None
        else prefill,
        live_cols=live,
        num_reqs=accepted.numel(),
    )


def _decode(mixer: NemotronShortcutGDPMixer, steps) -> tuple[list[torch.Tensor], int]:
    """Run every window through the replay op, all tokens accepted. Also
    returns how often block 1 flushed (its ring bank switched)."""
    batch = len(PROMPT_LENS)
    blocks = 1 + torch.arange(batch, dtype=torch.int32, device="cuda")
    blocks = blocks.unsqueeze(1).repeat(1, TOKENS)
    accepted = torch.full((batch,), TOKENS, dtype=torch.int32, device="cuda")
    outs, flushes, bank = [], 0, 0
    worker = _worker(mixer, blocks)
    for rows in steps:
        out = torch.zeros(batch * TOKENS, mixer.num_heads, 64, dtype=torch.bfloat16)
        out = out.cuda()
        mixer._gdn_metadata = _returning(_metadata(blocks, accepted))
        run_replay(mixer, rows.clone(), out)
        _commit(worker, accepted)
        outs.append(out)
        flushes += int(mixer.kv_cache.trackers[1, 2]) != bank
        bank = int(mixer.kv_cache.trackers[1, 2])
    return outs, flushes


def _assert_windows_match(outs, windows, heads_slice=slice(None)) -> None:
    for step, (out, ref) in enumerate(zip(outs, windows)):
        expected = torch.cat(ref)[:, heads_slice].float()
        error = (out.float() - expected).norm()
        assert error <= 3e-2 * expected.norm(), f"step {step}: {error}"


@pytest.mark.parametrize("g_clamp", [None, CLAMP])
@pytest.mark.parametrize("ssm_dtype", ["auto", "float16", "bfloat16", "float32"])
def test_replay_continues_a_real_prefill(forward_context, g_clamp, ssm_dtype):
    """The regular prefill leaves the last three prompt inputs in conv rows
    0..2 and the post-prompt checkpoint; replay must continue from exactly
    that, across several flushes. With the decay clamp, both the prefill and
    the op clamp g."""
    torch.manual_seed(1)
    batch = len(PROMPT_LENS)
    weights = _shared_weights(HEADS)
    prompts, steps = _sequences(HEADS)
    tag = "clamp" if g_clamp else "plain"
    windows = _reference(f"handoff_{tag}", HEADS, weights, prompts, steps, g_clamp)

    replay = _replay_mixer(
        HEADS, f"gdp_handoff_{tag}", weights, batch, g_clamp, ssm_dtype
    )
    replay._replay_prefill(
        torch.cat(prompts).clone(),
        _loc(PROMPT_LENS),
        1 + torch.arange(batch, dtype=torch.int32, device="cuda"),
        torch.zeros(batch, dtype=torch.bool, device="cuda"),
        None,
    )

    outs, flushes = _decode(replay, steps)
    _assert_windows_match(outs, windows)
    # 8 windows of 4 tokens, flushing at hist_len >= 9.
    assert flushes >= 2
    if g_clamp:  # the clamp bites: an unclamped reference does not match
        unclamped = _reference("handoff_unclamped", HEADS, weights, prompts, steps)
        with pytest.raises(AssertionError):
            _assert_windows_match(outs, unclamped)


@pytest.mark.parametrize("capture", [False, True])
def test_indexed_prefill_workspace_growth(forward_context, monkeypatch, capture):
    """A small launch must not write to retired scratch after a larger batch."""
    from vllm.models.nemotron_shortcut.nvidia import gdp_prefill_fast, gdp_series

    monkeypatch.setattr(gdp_prefill_fast, "_REPLAYS", {})
    monkeypatch.setattr(gdp_prefill_fast, "_SEEN", set())
    monkeypatch.setattr(gdp_series, "_WS", {})
    torch.manual_seed(37)

    def batch(n):
        h = 40
        q = torch.randn(n, h, 128, dtype=torch.bfloat16, device="cuda")
        k = torch.nn.functional.normalize(
            torch.randn(3 * n, h, 128, device="cuda"), dim=-1
        ).bfloat16()
        v = torch.randn(3 * n, h, 64, dtype=q.dtype, device="cuda")
        g = torch.full((n, h), 0.98, device="cuda")
        beta = torch.rand(3 * n, h, device="cuda")
        state = torch.empty(2, h, 64, 128, dtype=torch.float16, device="cuda")
        slots = torch.tensor([1], device="cuda", dtype=torch.int32)
        cu = _loc([n])
        out = torch.empty_like(v[:n])

        def run():
            state.zero_()
            gdp_prefill_fast.gdp_prefill(
                q, k, v, g, beta, 3, state, cu, out, slots=slots
            )

        return run, out, state

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        small, out, state = batch(2048)
        large, _, _ = batch(5120)
        for _ in range(3):
            small()  # Build, record and reuse the indexed launch.
        expected = out.clone(), state.clone()
        if capture:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                small()

        key = (out.device.index, stream.cuda_stream)
        retired = gdp_series._WS[key]
        large()
        assert gdp_series._WS[key].numel() > retired.numel()
        retired.fill_(53)
        if capture:
            graph.replay()
        else:
            small()
        assert (retired == 53).all()
        torch.testing.assert_close((out, state), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_indexed_prefill_overwrites_only_live_slots(forward_context, dtype):
    """A reused slot must ignore its old state. A resumed slot must read it."""
    from flashinfer.gdp_prefill import chunk_gated_delta_product

    from vllm.models.nemotron_shortcut.nvidia import gdp_prefill_fast
    from vllm.models.nemotron_shortcut.nvidia.gdp_replay import prefill_gates

    torch.manual_seed(0)
    h, n, t = HEADS, 3, 73
    rows = torch.randn(t, h * (n + 1), dtype=torch.bfloat16, device="cuda")
    a, b = rows.split([h, n * h], dim=-1)
    bias = torch.randn(h, device="cuda")
    neg = -torch.rand(h, device="cuda")
    raw = torch.randn(7, h + 1, 64, 128, dtype=dtype, device="cuda")
    pool = raw[:, 1:]
    pool[4].fill_(float("nan"))
    before = raw.clone()
    slots = torch.tensor([[4, 0], [1, 0]], dtype=torch.int32, device="cuda")[:, 0]
    resume = torch.tensor([False, False, True, False], device="cuda")[::2]
    cu = _loc([37, 36])

    def rand(t, d):
        return torch.randn(t, h, d, dtype=torch.bfloat16, device="cuda")

    q = torch.nn.functional.normalize(rand(t, 128).float(), dim=-1).bfloat16()
    k = torch.nn.functional.normalize(rand(t * n, 128).float(), dim=-1).bfloat16()
    v = rand(t * n, 64)
    out = torch.empty(t, h, 64, dtype=q.dtype, device=q.device)
    g, beta, indices = prefill_gates(a, b, bias, neg, CLAMP, pool, slots, resume)
    expected_g = (
        (neg * torch.nn.functional.softplus(a.float() + bias)).clamp_min(-CLAMP).exp()
    )
    torch.testing.assert_close(g, expected_g)
    torch.testing.assert_close(beta, b.sigmoid().view(-1, h).float())
    assert torch.equal(indices, slots) and indices.is_contiguous()
    initial = before[slots, 1:]
    initial[0].zero_()
    torch.testing.assert_close(pool[slots], initial, rtol=0, atol=0)
    ref, final = chunk_gated_delta_product(
        q,
        k,
        v,
        g,
        beta,
        num_householder=n,
        initial_state=initial,
        cu_seqlens=cu,
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
        backend="cudnn",
    )
    # Build, record, then reuse the launch with a new pool and different
    # indices. A stale pointer would write the first batch's state.
    fast = gdp_prefill_fast.STATS["fast"]
    for shift in (0, 1, 2):
        live = raw.roll(shift, 0)
        live_slots = indices + shift
        _, result = gdp_prefill_fast.gdp_prefill(
            q, k, v, g, beta, n, live[:, 1:], cu, out, slots=live_slots
        )
        assert result.data_ptr() == live[:, 1:].data_ptr()
        expected = before.roll(shift, 0)
        expected[live_slots, 1:] = final
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
        torch.testing.assert_close(live, expected, rtol=0, atol=0)
        out.fill_(float("nan"))
    assert gdp_prefill_fast.STATS["fast"] > fast


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize(
    "lengths,offsets,fused",
    [
        ([33], [32], True),
        ([41, 27, 48], [32, 0, 32], True),
        ([41, 27, 48], [32, 0, 32], False),
    ],
)
def test_replay_prompt_checkpoint(forward_context, dtype, lengths, offsets, fused):
    """One forward must preserve the prefix and finish each live slot exactly."""
    torch.manual_seed(27)
    weights = _shared_weights(HEADS)
    mixer = _replay_mixer(HEADS, "export", weights, 9, g_clamp=CLAMP, ssm_dtype=dtype)
    page = mixer.kv_cache
    rows = torch.randn(sum(lengths), _width(HEADS), device="cuda", dtype=torch.bfloat16)

    def ids(xs):
        return torch.tensor(xs, dtype=torch.int32, device="cuda")

    def prefill(x, lens, slots, resume=False, checkpoint=None):
        initial = torch.full((len(lens),), resume, device="cuda")
        md = None
        if fused and checkpoint is not None:
            nums, ptr, offset = compute_causal_conv1d_metadata(
                _loc(lens).cpu(), device=x.device
            )
            md = GDNAttentionMetadata(
                num_prefills=len(lens),
                num_prefill_tokens=len(x),
                num_decodes=0,
                num_decode_tokens=0,
                num_spec_decodes=0,
                num_spec_decode_tokens=0,
                num_actual_tokens=len(x),
                has_initial_state=initial,
                nums_dict=nums,
                batch_ptr=ptr,
                token_chunk_offset_ptr=offset,
                checkpoint=checkpoint,
            )
        return mixer._replay_prefill(
            x, _loc(lens), ids(slots), initial, md, checkpoint=checkpoint
        )

    slots = [3, 1, 2][: len(lengths)]
    dest = [s + 3 if n else 0 for s, n in zip(slots, offsets)]
    checkpoint = MambaPrefillCheckpointMetadata(
        ids(offsets), ids(dest), offsets, lengths
    )
    page.trackers[4:7].fill_(7)
    page.checkpoint[4:7].fill_(float("nan"))
    actual = prefill(rows, lengths, slots, checkpoint=checkpoint)
    expected = []
    for i, (x, slot, offset) in enumerate(zip(rows.split(lengths), slots, offsets)):
        ref = slot + 6
        prefix = offset or len(x)
        expected.append(prefill(x[:prefix], [prefix], [ref]))
        if offset:
            assert not page.trackers[dest[i]].any()
            assert torch.equal(page.checkpoint[dest[i]], page.checkpoint[ref])
            assert torch.equal(page.conv[dest[i], :3], page.conv[ref, :3])
            expected.append(prefill(x[offset:], [len(x) - offset], [ref], True))
        assert torch.equal(page.checkpoint[slot], page.checkpoint[ref])
        assert torch.equal(page.conv[slot, :3], page.conv[ref, :3])
    assert torch.equal(actual, torch.cat(expected))
    assert torch.isnan(page.checkpoint[4]).all()
    assert (page.trackers[4] == 7).all()


def _ragged_dst(loc: torch.Tensor, tokens: int) -> list[int]:
    """Each scheduled token's row in the op's batch x tokens rectangle."""
    return [
        r * tokens + t
        for r in range(loc.numel() - 1)
        for t in range(int(loc[r + 1] - loc[r]))
    ]


@pytest.mark.parametrize("num_groups", [1, 11])
@pytest.mark.parametrize("tokens,padded", [(4, 5), (1, 7)])
def test_plan_and_commit_kernels_match_the_reference(
    forward_context, num_groups, tokens, padded
):
    """The plan kernel and the commit after sampling against the CPU
    reference over many steps with flushes, ragged windows and padding rows:
    the cursors at the first group's blocks, every group's slots read as a
    block-table column, the ragged-window map, a fresh seed per GDP layer
    every step (11 groups in the one launch), and two batch rows that
    stand for prefill rows: trailing, or on some steps among the plan's rows,
    as when a decode that drafted nothing sorts after a prefill chunk."""
    generator = torch.Generator().manual_seed(tokens)
    num_layers, batch = 6, min(padded, 3)
    num_blocks = 1 + num_groups * batch
    kernel, reference = GdpReplayPlanner(), ReferencePlanner()
    for layer in range(num_layers):
        kernel.register(f"layer{layer}")
        reference.register(f"layer{layer}")
    mixer = _replay_mixer(2, "plan", _shared_weights(2), num_blocks - 1)
    conv_rows = mixer.kv_cache.conv.size(1)
    table = torch.zeros((batch + 2, 1), device="cuda", dtype=torch.int32)
    worker = _worker(mixer, table)
    kernel.bind(mixer.kv_cache.trackers)
    reference.bind(torch.zeros(num_blocks, 4, dtype=torch.int32))
    assert reference.trackers is not None
    # Group g holds blocks 1 + g * batch + r; the cursors live at group 0's.
    slots = [
        torch.arange(1 + g * batch, 1 + (g + 1) * batch, dtype=torch.int32)
        for g in range(num_groups)
    ]

    # The spec block tables' first columns, as the layers pass them: strided.
    # Every other step the last group's table starts one element in, which
    # must not compile the plan again.
    def column(group_slots: torch.Tensor, offset: int) -> torch.Tensor:
        table = torch.zeros(offset + batch * (tokens + 1), dtype=torch.int32)
        table[offset:] = group_slots.unsqueeze(1).repeat(1, tokens + 1).flatten()
        return table.cuda()[offset:].view(batch, tokens + 1)[:, 0]

    seen_seeds: set[int] = set()
    for step_index in range(64):
        columns = [
            column(s, int(g == num_groups - 1) * (step_index % 2))
            for g, s in enumerate(slots)
        ]
        valid = torch.randint(1, tokens + 1, (batch,), generator=generator)
        kept = torch.minimum(
            torch.randint(1, tokens + 1, (batch,), generator=generator), valid
        )
        loc = torch.zeros(batch + 1, dtype=torch.int32)
        loc[1:] = valid.cumsum(0)
        num_rows = int(loc[-1])
        groups = [SimpleNamespace() for _ in range(num_groups)]
        batch_rows = None
        if step_index % 4 >= 2:
            batch_rows = torch.randperm(batch + 2, generator=generator)[:batch]
            batch_rows = batch_rows.sort().values.to(torch.int32)
        steps = kernel.plan_step(
            groups,
            columns,
            loc.cuda(),
            tokens,
            padded,
            num_rows,
        )
        expected = reference.plan_step(groups, slots, loc, tokens, padded, num_rows)
        for step, want in zip(steps, expected):
            for name in ("slots", "valid_len", "base", "hist_len", "ring_bank"):
                assert torch.equal(getattr(step, name).cpu(), getattr(want, name))
        if num_rows == batch * tokens:
            assert steps[0].dst is None
        else:
            assert steps[0].dst is not None
            assert steps[0].dst.cpu().tolist() == _ragged_dst(loc, tokens)
        sampled = torch.full((batch + 2,), 7, dtype=torch.int32)
        sampled[torch.arange(batch) if batch_rows is None else batch_rows.long()] = (
            kept.to(torch.int32)
        )
        # Every other step from a view one element in, which must not compile
        # the commit again.
        offset = step_index % 2
        buffer = torch.zeros(batch + 2 + offset, dtype=torch.int32, device="cuda")
        buffer[offset:] = sampled
        at = torch.arange(batch) if batch_rows is None else batch_rows.long()
        table.zero_()
        table[at, 0] = columns[0]
        _commit(worker, buffer[offset:], prefill=table[:, 0] == 0)
        for slot, count in zip(slots[0], kept):
            cursor = reference.trackers[slot]
            if cursor[1] >= 9:
                cursor[0] = (cursor[0] + cursor[1]) % conv_rows
                cursor[1] = 0
                cursor[2] ^= 1
            cursor[1] += count
        torch.testing.assert_close(kernel.trackers.cpu(), reference.trackers)
        now = [
            triton_compiles(k)
            for k in (_plan_step_kernel, _postprocess_replayssm_kernel)
        ]
        if step_index == 0:
            compiles = now
        assert now == compiles, "an unaligned view compiled a kernel again"
        drawn = kernel.seeds[:, 0].cpu().tolist()
        assert all(0 <= s < 2**32 for s in drawn)
        assert len(set(drawn)) == num_layers and not set(drawn) & seen_seeds
        seen_seeds |= set(drawn)
        # Each seed has its own 16-B slot; the second half stays untouched.
        assert not kernel.seeds[:, 1].any()
        assert all(kernel.seed(i).data_ptr() % 16 == 0 for i in range(num_layers))


def _mixed_metadata(batch: int, prompt: int, accepted: torch.Tensor):
    """`batch` spec requests (blocks 1..batch) followed by a fresh `prompt`-token
    prefill (block batch + 1), as the batch reorder lays out a mixed step."""
    md = _metadata(
        (1 + torch.arange(batch, dtype=torch.int32, device="cuda"))
        .unsqueeze(1)
        .repeat(1, TOKENS),
        accepted,
    )
    spec_tokens = batch * TOKENS
    masks = torch.ones(batch + 1, dtype=torch.bool)
    masks[-1] = False
    loc = torch.tensor([0, prompt], dtype=torch.int32)
    nums_dict, batch_ptr, offsets = compute_causal_conv1d_metadata(
        loc, device=torch.device("cuda")
    )
    md.__dict__.update(
        num_actual_tokens=spec_tokens + prompt,
        checkpoint=None,
        num_prefills=1,
        num_prefill_tokens=prompt,
        num_decode_tokens=0,
        spec_sequence_masks=masks.cuda(),
        spec_sequence_masks_cpu=masks,
        non_spec_token_indx=torch.arange(
            spec_tokens, spec_tokens + prompt, device="cuda"
        ),
        non_spec_query_start_loc=loc.cuda(),
        non_spec_state_indices_tensor=torch.tensor(
            [batch + 1], dtype=torch.int32, device="cuda"
        ),
        has_initial_state=torch.zeros(1, dtype=torch.bool, device="cuda"),
        nums_dict=nums_dict,
        batch_ptr=batch_ptr,
        token_chunk_offset_ptr=offsets,
    )
    return md


@pytest.mark.parametrize("ssm_dtype", ["auto", "float16", "bfloat16", "float32"])
def test_a_mixed_step_in_place_matches_the_gathered_one(forward_context, ssm_dtype):
    """A spec + prefill step with the spec requests first reads views of its
    rows, writes its outputs in place, and pads the op's batch with the
    prefill's rows. It must give the bytes of the gather / scatter path, which
    pads with zero rows: the op does not read a padding request's rows. The
    gathered step's sampled counts are in its batch order (the prefill first),
    so each spec request must commit its own."""
    torch.manual_seed(0)
    prompt, steps = 37, 3
    weights = _shared_weights(HEADS)
    checkpoint = (torch.randn(BATCH, HEADS, 64, 128, device="cuda") * 0.05).half()
    taps = torch.randn(BATCH, 3, HEADS * 704, device="cuda").to(torch.bfloat16)
    rows = [
        torch.randn(BATCH * TOKENS + prompt + 5, _width(HEADS), device="cuda")
        .mul(4)
        .to(torch.bfloat16)
        for _ in range(steps)
    ]
    accepted = [
        torch.randint(1, TOKENS + 1, (BATCH,), dtype=torch.int32, device="cuda")
        for _ in range(steps)
    ]
    runs = []
    for in_place in (True, False):
        mixer = _replay_mixer(
            HEADS, f"mixed_{in_place}", weights, BATCH + 1, ssm_dtype=ssm_dtype
        )
        # 8 requests' rows: the op pads the 4 spec requests with 4 more.
        mixer.replay_capture_sizes = [8 * TOKENS]
        blocks = 1 + torch.arange(BATCH, device="cuda")
        mixer.kv_cache[1][blocks] = checkpoint.to(mixer.kv_cache[1].dtype)
        mixer.kv_cache[0][blocks, :3] = taps
        table = torch.arange(1, BATCH + 2, dtype=torch.int32, device="cuda")
        if not in_place:
            table = table.roll(1)
        worker = _worker(mixer, table[:, None])
        outs = []
        for step in range(steps):
            md = _mixed_metadata(BATCH, prompt, accepted[step])
            md.is_spec_prefix_contiguous = in_place
            if not in_place:
                # As if a prefill chunk sorted first: the replay rows no longer lead.
                md.spec_sequence_masks_cpu = md.spec_sequence_masks_cpu.roll(1)
            mixer._gdn_metadata = _returning(md)
            out = torch.full(
                (rows[step].size(0), HEADS, 64), float("nan"), dtype=torch.bfloat16
            ).cuda()
            projected = rows[step].clone()
            # A mixed step runs eagerly; a device sync in it would stall every
            # layer behind the GPU. (The first step compiles kernels.)
            torch.cuda.set_sync_debug_mode("error" if step else 0)
            try:
                run_replay(mixer, projected, out)
            finally:
                torch.cuda.set_sync_debug_mode(0)
            # The prefill row samples its prompt's next token.
            prefill = torch.ones(1, dtype=torch.int32, device="cuda")
            sampled = (
                (accepted[step], prefill) if in_place else (prefill, accepted[step])
            )
            _commit(worker, torch.cat(sampled), prefill=table == BATCH + 1)
            outs.append(out)
        runs.append((outs, [t.clone() for t in mixer.kv_cache]))
    (in_place_outs, in_place_cache), (gathered_outs, gathered_cache) = runs
    for step, (a, b) in enumerate(zip(in_place_outs, gathered_outs)):
        assert torch.equal(a, b), f"step {step}"
        assert not a[BATCH * TOKENS + prompt :].any()
    for a, b in zip(in_place_cache, gathered_cache):
        assert torch.equal(a, b)


# ---------------------------------------------------------------------------
# Prefix caching: the publish after sampling.


@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("shuffled", [False, True])
def test_worker_publishes_banked_prefixes(forward_context, seed, shuffled):
    """Independent group slots, shared logical cursors, and shuffled requests."""
    generator = torch.Generator().manual_seed(seed)
    batch, block, groups = 300, 16, 3
    rows = torch.arange(batch)
    mapping = torch.randperm(batch, generator=generator) if shuffled else rows
    valid = torch.randint(1, 9, (batch,), generator=generator)
    kept = torch.randint(1, 9, (batch,), generator=generator).minimum(valid)
    # Include exact in-place folds, crossings, unallocated destinations,
    # inactive requests, partial in-place folds and rows that stay in a block.
    distance = torch.randint(1, 10, (batch,), generator=generator)
    exact = rows % 4 == 0
    distance[exact] = kept[exact]
    live = (valid > distance).long()
    live[exact | (rows % 7 == 1)] = 0
    computed = block - distance + kept
    publish = (computed >= block) & ((live == 1) | (computed == block))
    inactive = rows % 17 == 0
    publish &= ~inactive
    cursors = torch.stack(
        [
            torch.randint(0, 12, (batch,), generator=generator),
            torch.randint(0, 13, (batch,), generator=generator),
            torch.randint(0, 2, (batch,), generator=generator),
            torch.zeros(batch, dtype=torch.int32),
        ],
        dim=1,
    ).int()
    grouped = []
    for group in range(groups):
        table = 1 + torch.randperm(2 * batch, generator=generator).view(batch, 2).int()
        table[(rows % 5 == group) & (live == 1), 0] = 0
        layers = [
            _replay_mixer(2, f"publish_{group}_{i}", _shared_weights(2), 2 * batch)
            for i in range(2)
        ]
        for mixer in layers:
            mixer.kv_cache.trackers.fill_(-7)
            mixer.kv_cache.trackers[table[rows, live].long()] = cursors.cuda()
        page = layers[0].kv_cache
        spec = MambaSpec(
            block_size=block,
            shapes=tuple(t.shape[1:] for t in page),
            dtypes=tuple(t.dtype for t in page),
        )
        grouped.append((layers, spec, table.cuda()))
    worker = ReplaySSMModelContext.create(grouped, batch + 4, True)
    # Check the launch inputs before materialization. A separate test runs
    # the actual FlashInfer fold and consumes its checkpoint.
    worker.materialize = lambda _: None

    def request_order(x):
        result = torch.empty(batch, dtype=torch.int32)
        result[mapping] = x.int()
        return result.cuda()

    idx = mapping.int()
    idx[inactive] = -1
    worker.postprocess(
        idx_mapping=idx.cuda(),
        query_metadata=valid.int().cuda(),
        query_metadata_is_cumulative=False,
        num_computed_tokens=request_order(computed),
        num_computed_is_post_step=True,
        num_accepted_tokens=request_order(kept),
        is_prefilling=torch.zeros(batch, dtype=torch.bool, device="cuda"),
        live_cols=request_order(live),
        num_reqs=batch,
    )
    active = rows[publish]
    assert 40 < active.numel() < batch
    assert worker.active_request_indices.tolist() == active.tolist() + [-1] * (
        batch + 4 - len(active)
    )
    folded = cursors[:, 1] >= 9
    updated = cursors.clone()
    conv_rows = page.conv.size(1)
    updated[folded, 0] = cursors[folded, :2].sum(1).int() % conv_rows
    updated[folded, 1] = 0
    updated[folded, 2] ^= 1
    updated[:, 1] += kept.int()
    assert worker.plan_ring_start.cpu()[active].tolist() == updated[active, 0].tolist()
    assert worker.ring_bank.cpu()[active].tolist() == updated[active, 2].tolist()
    assert (
        worker.plan_flush_count.cpu()[active].tolist()
        == (updated[:, 1] - kept + distance)[active].tolist()
    )
    for group, (layers, _, table_gpu) in enumerate(grouped):
        table = table_gpu.cpu()
        src = table[rows, live]
        dst = table[:, 0]
        materialize = publish & (dst != 0)
        expected = torch.full_like(layers[0].kv_cache.trackers.cpu(), -7)
        expected[src.long()] = cursors
        expected[src[~inactive].long()] = updated[~inactive]
        expected[dst[materialize].long()] = 0
        for i, mixer in enumerate(layers):
            torch.testing.assert_close(mixer.kv_cache.trackers.cpu(), expected)
            layer = group * 2 + i
            assert (
                worker.src_slots[layer, :batch].tolist()
                == torch.where(materialize, src, 0).tolist()
            )
            assert (
                worker.dst_slots[layer, :batch].tolist()
                == torch.where(materialize, dst, 0).tolist()
            )


def test_partial_hit_copies_cursors_with_the_page(forward_context):
    """The generic block copy includes the cursor, even after a cache shrink."""
    from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
    from vllm.v1.worker.utils import copy_kv_cache_blocks_inplace

    mixer = _mixer(True, "model.layers.0.hit", heads=2)
    mixer.model_config = SimpleNamespace(dtype=torch.bfloat16)
    page_size = sum(t[0].nbytes for t in _page(1, 2))
    pages = torch.zeros((8, 1, 1, page_size + 16), device="cuda", dtype=torch.int8)
    mixer.bind_kv_cache(pages)
    mixer.bind_kv_cache(pages[:6])
    trackers = mixer.kv_cache.trackers
    trackers.fill_(-1)
    trackers[1] = torch.arange(4, device="cuda", dtype=torch.int32)
    before = trackers.clone()
    copy_kv_cache_blocks_inplace([pages[:6]], 6, [KVCacheBlockCopy(1, 4)])
    before[4].copy_(before[1])
    assert torch.equal(trackers, before)
    assert torch.equal(pages[4], pages[1])


def _prefilled(tag: str, weights, sequence: torch.Tensor) -> torch.Tensor:
    """The layer's outputs over one whole `sequence` of in_proj rows: an FP32
    state prefill from zero, then the layer's gated norm."""
    ref = _mixer(False, f"gdp_ref_{tag}")
    _load(ref, weights)
    conv, b, a = _split_row(ref, sequence)
    out = ref._prefill(
        conv.contiguous(),
        b.contiguous(),
        a.contiguous(),
        ref.conv1d.weight.view(ref.conv_dim, 4),
        _page(2, ssm_dtype="float32"),
        _loc([sequence.size(0)]),
        torch.ones(1, dtype=torch.int32, device="cuda"),
        torch.zeros(1, dtype=torch.bool, device="cuda"),
        None,
    )
    return _normed(ref, out.view(-1, HEADS, 64), sequence)


def _assert_rows_match(outputs, expected: torch.Tensor) -> None:
    """Each of `outputs` against its rows of `expected`, in order."""
    start = 0
    for part, out in enumerate(outputs):
        ref = expected[start : start + out.size(0)].float()
        error = (out.float() - ref).norm()
        assert error <= 3e-2 * ref.norm(), f"part {part}: {error}"
        start += out.size(0)


@pytest.mark.parametrize("ssm_dtype", ["float16", "bfloat16", "float32"])
def test_rejected_drafts_and_zero_draft_steps(forward_context, ssm_dtype):
    """Only the kept rows may affect subsequent windows, including after folds."""
    torch.manual_seed(14)
    weights = _shared_weights(HEADS)
    mixer = _replay_mixer(HEADS, "accept", weights, 2, ssm_dtype=ssm_dtype)
    slot = torch.ones(1, dtype=torch.int32, device="cuda")
    blocks = slot[:, None].repeat(1, TOKENS)
    accepted = torch.ones_like(slot)
    # A fresh prompt reuses the slot of a cancelled request.
    for state in mixer.kv_cache:
        state[2].fill_(7)
    worker = _worker(mixer, blocks)
    mixer.kv_cache.trackers[1].fill_(3)
    worker.reset_new_slots(
        idx_mapping=None, src_cols=-slot, dst_cols=slot - 1, num_reqs=1
    )
    assert not mixer.kv_cache.trackers[1].any()

    def rows(n):
        return torch.randn(n, _width(HEADS), device="cuda", dtype=torch.bfloat16)

    prompt = rows(35)
    mixer._replay_prefill(
        prompt.clone(), _loc([len(prompt)]), slot, torch.zeros_like(slot).bool(), None
    )
    inputs, outputs = [], []
    for width, keep in [(TOKENS, 1), (TOKENS, 2), (1, 1), (TOKENS, TOKENS)] * 4:
        window = rows(width)
        if width == 1:
            md = SimpleNamespace(
                num_actual_tokens=1,
                spec_sequence_masks=None,
                num_decodes=1,
                num_decode_tokens=1,
                non_spec_state_indices_tensor=slot,
            )
        else:
            md = _metadata(blocks, accepted)
        mixer._gdn_metadata = _returning(md)
        out = window.new_empty((width, HEADS, 64))
        run_replay(mixer, window, out)
        accepted.fill_(keep)
        _commit(worker, accepted, query=torch.full_like(slot, width))
        inputs.append(window[:keep])
        outputs.append(out[:keep])
    ref = _prefilled("accept", weights, torch.cat([prompt, *inputs]))
    _assert_rows_match(outputs, ref[len(prompt) :])
    for state in mixer.kv_cache:
        assert (state[2] == 7).all()


@pytest.mark.parametrize("ssm_dtype", ["float16", "bfloat16", "float32"])
def test_chunked_prefill_reuses_a_recycled_page(forward_context, ssm_dtype):
    """A new request inherits neither the old checkpoint nor the old conv taps."""
    torch.manual_seed(42)
    weights = _shared_weights(HEADS)
    mixer = _replay_mixer(HEADS, "recycle", weights, 2, ssm_dtype=ssm_dtype)
    sequence = torch.randn(135, _width(HEADS), device="cuda", dtype=torch.bfloat16)
    slot = torch.ones(1, dtype=torch.int32, device="cuda")
    for state in mixer.kv_cache:
        if state.is_floating_point():
            state[1].fill_(float("nan"))
        state[2].fill_(7)
    outputs = []
    for start, end in [(0, 2), (2, 67), (67, 134), (134, 135)]:
        part = sequence[start:end].clone()
        result = mixer._replay_prefill(
            part,
            _loc([end - start]),
            slot,
            torch.tensor([start > 0], device="cuda"),
            None,
        )
        outputs.append(result.view(-1, HEADS, 64))
    _assert_rows_match(outputs, _prefilled("recycle", weights, sequence))
    for state in mixer.kv_cache:
        assert (state[2] == 7).all()


@pytest.mark.parametrize("ssm_dtype", ["float16", "bfloat16", "float32"])
def test_prefill_boundary_after_dummy_decode(forward_context, ssm_dtype):
    """An idle DP rank runs a dummy decode without a sampling commit."""
    torch.manual_seed(17)
    mixer = _replay_mixer(
        HEADS, "dummy_then_prefill", _shared_weights(HEADS), 1, ssm_dtype=ssm_dtype
    )
    page = mixer.kv_cache

    def ints(*values):
        return torch.tensor(values, device="cuda", dtype=torch.int32)

    # The dummy request owns no block and never reaches postprocess.
    dummy = _metadata(ints(0).expand(1, TOKENS), ints(1))
    mixer._gdn_metadata = _returning(dummy)
    mixer.plan_replay_step()

    # Finish a page of a resumed prompt. Only the checkpoint and conv taps
    # are initialized. Publishing replay history here would corrupt the page.
    page.trackers[1].fill_(3)
    for ring in (page.k_ring, page.u_ring, page.g_ring):
        ring[1].fill_(float("nan"))
    md = _mixed_metadata(0, 16, ints(1))
    md.spec_sequence_masks = None
    md.has_initial_state.fill_(True)
    mixer._gdn_metadata = _returning(md)
    rows = torch.randn(16, _width(HEADS), device="cuda", dtype=torch.bfloat16)
    run_replay(mixer, rows, rows.new_empty(16, HEADS, 64))
    state = page.checkpoint[1].clone()
    taps = page.conv[1, :3].clone()
    assert torch.isfinite(state).all()
    worker = _worker(mixer, ints(1).view(1, 1), block_size=32, publish=True)
    _commit(
        worker,
        ints(0),
        query=ints(16),
        computed=ints(32),
        prefill=ints(1).bool(),
        live=ints(0),
    )
    assert not page.trackers[1].any()
    torch.testing.assert_close(page.checkpoint[1], state, rtol=0, atol=0)
    torch.testing.assert_close(page.conv[1, :3], taps, rtol=0, atol=0)
    assert worker.active_request_indices.tolist() == [-1]


@pytest.mark.parametrize("ssm_dtype", ["float16", "bfloat16", "float32"])
def test_a_hit_prefills_from_the_published_block(forward_context, ssm_dtype):
    """The whole hit on the real op, FlashInfer's materialize and the regular
    prefill. A request prefills 5 prompt rows into block 1 and decodes
    windows, keeping 4, 4, 2 and 4 tokens; the fourth window flushes and
    crosses 16 tokens, which publishes its state at 16 into block 2. A new
    request hits block 2: the migration copies it into the hit's block 3,
    where it prefills 11 more rows (from the published checkpoint and conv
    rows) and decodes two windows. Its outputs must match an FP32 prefill over
    the first request's 16 tokens and its own rows, within the checkpoint's
    tolerance; a prefill over 17 of the first request's tokens must not. The
    published block stays as published."""
    torch.manual_seed(9)
    weights = _shared_weights(HEADS)
    mixer = _replay_mixer(HEADS, "gdp_hit", weights, 3, ssm_dtype=ssm_dtype)
    page = mixer.kv_cache
    width = _width(HEADS)

    def rows(n: int) -> torch.Tensor:
        return torch.randn(n, width, device="cuda").to(torch.bfloat16)

    def ints(*values: int) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    def decode(block: int, window: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(TOKENS, HEADS, 64, dtype=torch.bfloat16, device="cuda")
        blocks = torch.full((1, TOKENS), block, dtype=torch.int32, device="cuda")
        mixer._gdn_metadata = _returning(_metadata(blocks, ints(1)))
        run_replay(mixer, window.clone(), out)
        return out

    prompt = rows(5)
    no_state = torch.zeros(1, dtype=torch.bool, device="cuda")
    mixer._replay_prefill(prompt.clone(), _loc([5]), ints(1), no_state, None)
    table = ints(1, 0).view(1, 2)
    worker = _worker(mixer, table, publish=True)
    kept, position = [], 5
    for keep in (4, 4, 2, 4):
        window = rows(TOKENS)
        bank = int(mixer.kv_cache.trackers[1, 2])
        decode(1, window)
        col = (position + TOKENS - 1) // 16
        if col == 1:
            table[0] = ints(2, 1)
        _commit(
            worker,
            ints(keep),
            query=ints(TOKENS),
            computed=ints(position + keep),
            live=ints(col),
        )
        kept.append(window[:keep])
        position += keep
    assert int(mixer.kv_cache.trackers[1, 2]) != bank, "the crossing window flushed"
    assert page.trackers[2].tolist() == [0, 0, 0, 0]
    assert int(page.trackers[1, 1]) > 0
    published = [state[2].clone() for state in mixer.kv_cache]

    # The hit was new, so its last block column is that of its 16th token.
    from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
    from vllm.v1.worker.utils import copy_kv_cache_blocks_inplace

    copy_kv_cache_blocks_inplace(list(page), 4, [KVCacheBlockCopy(2, 3)])
    worker = _worker(mixer, ints(3).view(1, 1))
    assert page.trackers[3].tolist() == [0, 0, 0, 0]
    suffix = rows(11)
    has_state = torch.ones(1, dtype=torch.bool, device="cuda")
    out = mixer._replay_prefill(suffix.clone(), _loc([11]), ints(3), has_state, None)
    outputs = [out.view(-1, HEADS, 64)]
    windows = [rows(TOKENS) for _ in range(2)]
    for window in windows:
        outputs.append(decode(3, window))
        _commit(worker, ints(TOKENS))
    torch.accelerator.synchronize()

    history = torch.cat([prompt, *kept])
    own = [suffix, *windows]
    _assert_rows_match(
        outputs, _prefilled("hit", weights, torch.cat([history[:16], *own]))[16:]
    )
    # The test sees one token's difference in the hit's starting point.
    late = _prefilled("hit_late", weights, torch.cat([history[:17], *own]))
    with pytest.raises(AssertionError):
        _assert_rows_match(outputs, late[17:])
    for state, (ours, theirs) in enumerate(zip(mixer.kv_cache, published)):
        assert torch.equal(ours[2], theirs), f"state {state}"
