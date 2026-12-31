# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP replay on B200 / B300 with FlashInfer's op: decode continuing the
regular prefill against an FP32 prefill over the whole sequence, a mixed spec
+ prefill step's in-place and gathered paths, the bookkeeping kernels against
their PyTorch references (`gdp_replay_reference.py`), and a prefix-cache hit
that prefills from a published block. Needs FlashInfer with
`gdp_conv_replay_decode`.
"""

import math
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
    missing_gdp_kernels,
)
from vllm.models.nemotron_shortcut.nvidia.gdp_replay import (
    GdpReplayPage,
    GdpReplayTrackers,
    _commit_sampled_kernel,
    _plan_step_kernel,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.worker.mamba_utils import PrefixCachePublish

from .gdp_replay_reference import ReferenceTrackers
from .utils import make_config, make_kv_cache_config, run_replay, triton_compiles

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
) -> tuple[torch.Tensor, ...]:
    shapes = gdp_replay_state_shape(
        1, heads, heads, 128, 64, 4, 3, NUM_SPEC, fp8=ssm_dtype == "fp8"
    )
    dtypes = gdp_replay_state_dtype(torch.bfloat16, "auto", ssm_dtype)
    if ssm_dtype == "fp8":
        spec = MambaSpec(block_size=1, shapes=shapes, dtypes=dtypes)
        packed = torch.zeros(
            num_blocks, 1, 1, spec.page_size_bytes, dtype=torch.uint8, device="cuda"
        )
        return spec.split_states(packed)
    return tuple(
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
        GdpReplayPage._make(_page(1 + batch, heads, ssm_dtype="float32")),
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
    mixer.kv_cache = tuple(_page(1 + batch, heads, ssm_dtype=ssm_dtype))
    trackers = mixer.gdp_replay_trackers
    assert trackers is not None
    page = trackers.bind_pools(mixer.gdp_replay_layer, mixer.kv_cache)
    trackers.bind(page.conv)
    return mixer


def _decode(mixer: NemotronShortcutGDPMixer, steps) -> tuple[list[torch.Tensor], int]:
    """Run every window through the replay op, all tokens accepted. Also
    returns how often block 1 flushed (its ring bank switched)."""
    batch = len(PROMPT_LENS)
    blocks = 1 + torch.arange(batch, dtype=torch.int32, device="cuda")
    blocks = blocks.unsqueeze(1).repeat(1, TOKENS)
    accepted = torch.full((batch,), TOKENS, dtype=torch.int32, device="cuda")
    outs, flushes, bank = [], 0, 0
    trackers = mixer.gdp_replay_trackers
    assert trackers is not None
    for rows in steps:
        out = torch.zeros(batch * TOKENS, mixer.num_heads, 64, dtype=torch.bfloat16)
        out = out.cuda()
        mixer._gdn_metadata = _returning(_metadata(blocks, accepted))
        run_replay(mixer, rows.clone(), out)
        trackers.commit_sampled(accepted, batch)
        outs.append(out)
        flushes += int(trackers.ring_bank[1]) != bank
        bank = int(trackers.ring_bank[1])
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
    trackers = replay.gdp_replay_trackers
    assert trackers is not None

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
    assert mixer.gdp_replay_trackers is not None
    page = mixer.gdp_replay_trackers.pools[0].page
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
    page.checkpoint[4:7].fill_(float("nan"))
    actual = prefill(rows, lengths, slots, checkpoint=checkpoint)
    expected = []
    for i, (x, slot, offset) in enumerate(zip(rows.split(lengths), slots, offsets)):
        ref = slot + 6
        prefix = offset or len(x)
        expected.append(prefill(x[:prefix], [prefix], [ref]))
        if offset:
            assert torch.equal(page.checkpoint[dest[i]], page.checkpoint[ref])
            assert torch.equal(page.conv[dest[i], :3], page.conv[ref, :3])
            expected.append(prefill(x[offset:], [len(x) - offset], [ref], True))
        assert torch.equal(page.checkpoint[slot], page.checkpoint[ref])
        assert torch.equal(page.conv[slot, :3], page.conv[ref, :3])
    assert torch.equal(actual, torch.cat(expected))
    assert torch.isnan(page.checkpoint[4]).all()


def _ragged_dst(loc: torch.Tensor, tokens: int) -> list[int]:
    """Each scheduled token's row in the op's batch x tokens rectangle."""
    return [
        r * tokens + t
        for r in range(loc.numel() - 1)
        for t in range(int(loc[r + 1] - loc[r]))
    ]


@pytest.mark.parametrize("num_groups", [1, 11])
@pytest.mark.parametrize("tokens,padded", [(4, 5), (1, 7)])
def test_plan_and_commit_kernels_match_the_reference(num_groups, tokens, padded):
    """The plan kernel and the commit after sampling against the CPU
    reference over many steps with flushes, ragged windows and padding rows:
    the cursors at the first group's blocks, every group's slots read as a
    block-table column, the ragged-window map, a fresh seed per GDP layer
    every step (11 groups in the one launch), and two batch rows that
    stand for prefill rows: trailing, or on some steps among the plan's rows,
    as when a decode that drafted nothing sorts after a prefill chunk."""
    generator = torch.Generator().manual_seed(tokens)
    num_layers, conv_rows, batch = 6, 12, min(padded, 3)
    num_blocks = 1 + num_groups * batch
    kernel, reference = GdpReplayTrackers(), ReferenceTrackers()
    for layer in range(num_layers):
        kernel.register(f"layer{layer}")
        reference.register(f"layer{layer}")
    kernel.bind(torch.zeros(num_blocks, conv_rows, 1, device="cuda"))
    reference.bind(torch.zeros(num_blocks, conv_rows, 1))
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
            None if batch_rows is None else batch_rows.cuda(),
        )
        expected = reference.plan_step(
            groups, slots, loc, tokens, padded, num_rows, batch_rows
        )
        assert steps[0].rows_lead == (batch_rows is None)
        assert torch.equal(kernel.step_rows[:batch].cpu(), reference.step_rows[:batch])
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
        kernel.commit_sampled(buffer[offset:], batch + 2)
        reference.commit_sampled(sampled, batch + 2)
        torch.testing.assert_close(kernel.trackers.cpu(), reference.trackers)
        now = [triton_compiles(k) for k in (_plan_step_kernel, _commit_sampled_kernel)]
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
        outs = []
        for step in range(steps):
            md = _mixed_metadata(BATCH, prompt, accepted[step])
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
            assert mixer.gdp_replay_trackers is not None
            # The prefill row samples its prompt's next token.
            prefill = torch.ones(1, dtype=torch.int32, device="cuda")
            sampled = (
                (accepted[step], prefill) if in_place else (prefill, accepted[step])
            )
            mixer.gdp_replay_trackers.commit_sampled(torch.cat(sampled), BATCH + 1)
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


def _six_layers_in_three_groups():
    """Layers 0 to 5, two per GDP group, after an attention group."""
    return make_kv_cache_config(
        ["attn"], ["layer0", "layer1"], ["layer2", "layer3"], ["layer4", "layer5"]
    )


def _with_an_attention_table(tables: list[torch.Tensor]) -> list[torch.Tensor]:
    """The step's tables of every group: the attention group's, of another
    width, then the GDP groups'."""
    attention = torch.zeros_like(tables[0][:, :3])
    return [attention, *tables]


def _publish_case(seed: int, device: str, shuffled: bool = False):
    """A planned step of 300 decode rows (three 128-row chunks of the one
    program), the last 20 past the plan and some uncommitted, six GDP layers
    in three KV-cache groups, 8-token windows over blocks of 16 tokens.
    Cursors are random at every block, so zeroed ones show; a fifth of the
    boundary blocks are unallocated; a quarter of the rows land exactly on a
    boundary in their live block (an in-place publish). `shuffled` puts plan
    row r at a random batch row, with its sampled count, request and block
    table row there; the step is otherwise the same."""
    generator = torch.Generator().manual_seed(seed)

    def ints(low, high, size):
        return torch.randint(low, high, size, generator=generator)

    batch, cols, block_size, tokens, conv_rows = 300, 8, 16, 8, 12
    num_blocks = 1 + 3 * batch * cols
    valid = ints(1, tokens + 1, (batch,))
    accepted = torch.minimum(ints(1, tokens + 1, (batch,)), valid)
    # Most rows end the step just past a boundary.
    before = block_size * ints(1, cols - 1, (batch,)) - ints(1, tokens + 1, (batch,))
    exact = torch.rand(batch, generator=generator) < 0.25
    accepted = torch.where(exact, valid, accepted)
    before = torch.where(
        exact, block_size * ints(1, cols - 1, (batch,)) - valid, before
    )
    live_col = (before + valid + block_size - 1) // block_size - 1
    rows = torch.arange(batch)
    full = 1 + torch.randperm(3 * batch * cols, generator=generator)
    full = full.view(3, batch, cols).to(torch.int32)
    ids = torch.where(torch.rand(3, batch, cols, generator=generator) < 0.2, 0, full)
    ids[:, rows, live_col] = full[:, rows, live_col]

    trackers = ReferenceTrackers() if device == "cpu" else GdpReplayTrackers()
    for layer in range(6):
        trackers.register(f"layer{layer}")
    trackers.bind(torch.zeros(num_blocks, conv_rows, 1, device=device))
    trackers.initialize_kv_cache(_six_layers_in_three_groups())
    trackers.trackers.copy_(
        torch.stack(
            [
                ints(0, conv_rows, (num_blocks,)),
                ints(0, 17, (num_blocks,)),
                ints(0, 2, (num_blocks,)),
                ints(0, 9, (num_blocks,)),
            ],
            dim=1,
        )
    )
    slots = ids[0, rows, live_col]
    committed = torch.rand(batch, generator=generator) < 0.9
    trackers.prev_query_len[slots.long()] = (
        torch.where(committed, valid, 0).to(torch.int32).to(device)
    )
    trackers.step_slots[:batch] = slots.to(device)
    trackers.step_batch[0] = batch - 20
    idx_mapping = torch.randperm(batch, generator=generator).to(torch.int32)
    # Batch row of each plan row.
    at = torch.randperm(batch, generator=torch.Generator().manual_seed(seed + 1))
    at = at if shuffled else rows
    trackers.step_rows[:batch] = at.to(torch.int32).to(device)
    in_batch_order = torch.empty_like(ids)
    in_batch_order[:, at] = ids
    batch_idx_mapping = torch.empty_like(idx_mapping)
    batch_idx_mapping[at] = idx_mapping
    batch_accepted = torch.empty_like(accepted)
    batch_accepted[at] = accepted
    computed = torch.zeros(batch, dtype=torch.int32)
    live_cols = torch.zeros(batch, dtype=torch.int32)
    computed[idx_mapping.long()] = (before + accepted).to(torch.int32)
    live_cols[idx_mapping.long()] = live_col.to(torch.int32)
    idx_mapping = batch_idx_mapping
    if device == "cuda" and seed % 2:
        # A view one element in: an unaligned pointer.
        buffer = torch.zeros(batch + 1, dtype=torch.int32)
        buffer[1:] = idx_mapping
        idx_mapping = buffer.to(device)[1:]
    tables = [in_batch_order[g].to(device) for g in range(3)]
    publish = PrefixCachePublish(
        idx_mapping=idx_mapping.to(device),
        num_computed_tokens=computed.to(device),
        live_cols=live_cols.to(device),
        block_tables=_with_an_attention_table(tables),
        block_size=block_size,
    )
    return trackers, publish, batch_accepted.to(torch.int32).to(device), batch


@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("shuffled", [False, True])
def test_the_publish_kernel_matches_the_reference(seed, shuffled, monkeypatch):
    """The commit kernel's publish plan against the CPU reference: the
    trackers (commits, and the zeroed boundary blocks), the rows to publish in
    plan order and their count, cursors, prefix lengths, and each layer's
    block ids. With the plan's rows at shuffled batch rows, each row still
    commits and publishes its own request: the result is the in-order step's.
    FlashInfer's materialize is not run here."""
    kernel, publish, num_sampled, batch = _publish_case(seed, "cuda", shuffled)
    reference, cpu_publish, cpu_sampled, _ = _publish_case(seed, "cpu")
    monkeypatch.setattr(kernel, "_materialize", lambda: None)

    kernel.commit_sampled(num_sampled, batch, publish)
    reference.commit_sampled(cpu_sampled, batch, cpu_publish)

    torch.testing.assert_close(kernel.trackers.cpu(), reference.trackers)
    ours, theirs = kernel._publish_metadata(), reference._publish_metadata()
    count = int(theirs["num_active"][0])
    assert int(ours["num_active"][0]) == count
    active = theirs["active"][:count]
    assert ours["active"][:count].cpu().tolist() == active.tolist()
    rows = active.long()
    for name in ("ring_start", "prefix", "ring_bank"):
        assert ours[name].cpu()[rows].tolist() == theirs[name][rows].tolist()
    for name in ("src", "dst"):
        assert ours[name].cpu()[:, rows].tolist() == theirs[name][:, rows].tolist()
    # The case covers what it claims: many publishes, in-place ones among them,
    # flushes among them, and prefix lengths within materialize's bound.
    in_place = (theirs["src"][0, rows] == theirs["dst"][0, rows]).sum()
    assert count > 40 and 0 < in_place < count
    prefix = theirs["prefix"][rows]
    assert bool((prefix >= 1).all()) and bool((prefix <= 16).all())


# ---------------------------------------------------------------------------
# Prefix caching: the migration before the forward.

_PAGE_BYTES = 640
# A replay page's five states, of the op's dtypes and odd natural sizes,
# packed 8-byte aligned into a block stride longer than they need, as the
# cache packs a layer's states.
_PAGE_LAYOUT = [
    ((5, 7), torch.bfloat16),
    ((2, 3, 4), torch.float32),
    ((2, 4, 3, 2), torch.bfloat16),
    ((2, 4, 3, 1), torch.bfloat16),
    ((2, 4), torch.float32),
]


def _packed_page(num_blocks: int, generator: torch.Generator, device: str, layout):
    """A layer's packed page of random bytes, finite values in its states,
    and the states as views into it."""
    starts, offset = [], 0
    for shape, dtype in layout:
        starts.append(offset // dtype.itemsize)
        offset = -(-(offset + math.prod(shape) * dtype.itemsize) // 8) * 8

    def states(raw: torch.Tensor) -> list[torch.Tensor]:
        return [
            torch.as_strided(
                raw.view(-1).view(dtype),
                (num_blocks, *shape),
                (_PAGE_BYTES // dtype.itemsize, *torch.empty(shape).stride()),
                start,
            )
            for (shape, dtype), start in zip(layout, starts)
        ]

    raw = torch.randint(
        0, 256, (num_blocks, _PAGE_BYTES), dtype=torch.uint8, generator=generator
    )
    for state in states(raw):
        state.copy_(torch.randn(state.shape, generator=generator))
    raw = raw.to(device)
    return raw, states(raw)


def test_partial_hit_copies_cursors_with_the_page():
    """A private copy inherits all four cursors, including after a cache shrink."""
    from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
    from vllm.v1.worker.utils import copy_kv_cache_blocks_inplace

    trackers = GdpReplayTrackers()
    pages = torch.arange(8 * 32, device="cuda").view(8, 8, 4)
    trackers.bind(pages)
    trackers.bind(pages[:6])
    trackers.trackers.fill_(-1)
    trackers.trackers[1] = torch.arange(4, device="cuda", dtype=torch.int32)
    before = trackers.trackers.clone()
    copy_kv_cache_blocks_inplace(
        [pages[:6], *trackers.block_copy_tensors()], 6, [KVCacheBlockCopy(1, 4)]
    )
    before[4].copy_(before[1])
    assert torch.equal(trackers.trackers, before)
    assert torch.equal(pages[4], pages[1])


def _migrate_case(seed: int, device: str, *, scaled: bool = False):
    """A step of 300 batch rows (three 128-row chunks of the select kernel's
    one program), the last 12 padding, over 8 columns of six GDP layers in
    three KV-cache groups after an attention group. A request moves a column
    forward or back, stays, or is new; some blocks are not allocated; a tenth
    of the requests come from a prefix-cache hit, one block per group that
    they share. Trackers and pages are random. Also returns how many rows
    carry a page."""
    generator = torch.Generator().manual_seed(seed)

    def ints(low, high, size):
        return torch.randint(low, high, size, generator=generator)

    batch, padding, cols, groups = 300, 12, 8, 3
    owned = groups * batch * cols
    num_blocks = 1 + owned + groups
    ids = 1 + torch.randperm(owned, generator=generator).view(groups, batch, cols)
    unallocated = torch.rand(groups, batch, cols, generator=generator) < 0.15
    ids = torch.where(unallocated, 0, ids).to(torch.int32)
    src_col = ints(-1, cols, (batch,))
    dst_col = (src_col.clamp_min(0) + ints(-1, 2, (batch,))).clamp(0, cols - 1)
    hit = (torch.rand(batch, generator=generator) < 0.1) & (src_col >= 0)
    rows = torch.arange(batch)
    for group in range(groups):
        ids[group, rows[hit], src_col[hit]] = 1 + owned + group
    request = torch.randperm(batch, generator=generator)
    idx_mapping = request.to(torch.int32)
    idx_mapping[-padding:] = -1
    src_cols = torch.zeros(batch, dtype=torch.int32)
    dst_cols = torch.zeros(batch, dtype=torch.int32)
    src_cols[request] = src_col.to(torch.int32)
    dst_cols[request] = dst_col.to(torch.int32)

    trackers = ReferenceTrackers() if device == "cpu" else GdpReplayTrackers()
    for layer in range(6):
        trackers.register(f"layer{layer}")
    trackers.bind(torch.zeros(num_blocks, 12, 1, device=device))
    trackers.initialize_kv_cache(_six_layers_in_three_groups())
    trackers.trackers.copy_(ints(0, 50, (num_blocks, 4)))
    layout = _PAGE_LAYOUT.copy()
    if scaled:
        # One-byte payload and separate per-row scales. No FP8 arithmetic.
        layout[1] = ((2, 3, 5), torch.uint8)
        layout.append(((2, 3), torch.float32))
    pages = []
    for layer in range(6):
        raw, states = _packed_page(num_blocks, generator, device, layout)
        trackers.bind_pools(layer, states[:5], checkpoint_metadata=tuple(states[5:]))
        pages.append(raw)
    if device == "cuda" and seed % 2:
        # A view one element in: an unaligned pointer.
        buffer = torch.zeros(batch + 1, dtype=torch.int32)
        buffer[1:] = idx_mapping
        idx_mapping = buffer.to(device)[1:]
    step = (
        idx_mapping.to(device),
        src_cols.to(device),
        dst_cols.to(device),
        _with_an_attention_table([ids[g].to(device) for g in range(groups)]),
        batch,
    )
    src = torch.where(src_col >= 0, ids[0, rows, src_col.clamp_min(0)], 0)
    dst = ids[0, rows, dst_col]
    live = rows < batch - padding
    carried = int((live & (src != 0) & (dst != 0) & (src != dst)).sum())
    return trackers, pages, step, carried


@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("scaled", [False, True])
def test_the_migration_kernels_match_the_reference(seed, scaled):
    """The migration's kernels against the CPU reference: the cursors (moved,
    or zeroed for new requests) and every byte of every layer's packed page,
    padding included; and the rows listed to carry a page."""
    kernel, pages, step, carried = _migrate_case(seed, "cuda", scaled=scaled)
    reference, reference_pages, reference_step, _ = _migrate_case(
        seed, "cpu", scaled=scaled
    )

    kernel.migrate(*step)
    reference.migrate(*reference_step)

    assert int(kernel._migrate_metadata()["count"][0]) == carried
    assert carried > 50
    torch.testing.assert_close(kernel.trackers.cpu(), reference.trackers)
    for layer, (ours, theirs) in enumerate(zip(pages, reference_pages)):
        assert torch.equal(ours.cpu(), theirs), f"layer {layer}"


# ---------------------------------------------------------------------------
# Prefix caching: a request that hits a published block.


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
        GdpReplayPage._make(_page(2, ssm_dtype="float32")),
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
    trackers = mixer.gdp_replay_trackers
    assert trackers is not None
    slot = torch.ones(1, dtype=torch.int32, device="cuda")
    blocks = slot[:, None].repeat(1, TOKENS)
    accepted = torch.ones_like(slot)
    # A fresh prompt reuses the slot of a cancelled request.
    for state in mixer.kv_cache:
        state[2].fill_(7)
    trackers.trackers[1].fill_(3)
    trackers.reset(slot)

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
        trackers.commit_sampled(accepted, 1)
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


def test_fp8_chunked_prefill_writes_the_replay_checkpoint(forward_context):
    if missing_gdp_kernels(replay=True, fp8=True):
        pytest.skip("FlashInfer build lacks FP8 GDP replay")
    torch.manual_seed(42)
    weights = _shared_weights(HEADS)
    mixer = _replay_mixer(HEADS, "fp8", weights, BATCH, ssm_dtype="fp8")
    reference = _replay_mixer(HEADS, "fp8_reference", weights, BATCH)
    checkpoint, state_scale, u_scale = (
        mixer.kv_cache[1],
        mixer.kv_cache[-2],
        mixer.kv_cache[-1],
    )
    checkpoint.view(torch.uint8).fill_(127)  # NaN, including in recycled slots.
    state_scale.fill_(float("nan"))
    ref_checkpoint = reference.kv_cache[1]
    prompt_chunks: list[list[torch.Tensor]] = [[] for _ in range(BATCH)]
    for slot_ids, lengths, resumes in [
        ([3, 1], [2, 5], [False, False]),
        ([4, 3, 2, 1, 0], [33, 4, 17, 1, 0], [False, True, False, True, False]),
    ]:
        rows = torch.randn(
            sum(lengths), _width(HEADS), device="cuda", dtype=torch.bfloat16
        )
        slots = torch.tensor(slot_ids, dtype=torch.int32, device="cuda")
        has_state = torch.tensor(resumes, device="cuda")
        starts = _loc(lengths)
        for slot, chunk in zip(slot_ids, rows.split(lengths), strict=True):
            if slot != 0:
                prompt_chunks[slot - 1].append(chunk)
        actual = mixer._replay_prefill(rows.clone(), starts, slots, has_state, None)
        expected = reference._replay_prefill(
            rows.clone(), starts, slots, has_state, None
        )
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

        live = [slot for slot in slot_ids if slot != 0]
        x = ref_checkpoint[live].float()
        amax = x.abs().amax(dim=-1).clamp_min(448.0 * 2.0**-117)
        y = x * (torch.full_like(amax, 448.0) / amax)[..., None]
        codes = y.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        q = codes.double()
        q2 = q.square().sum(dim=-1)
        fit = torch.where(q2 > 0, (y.double() * q).sum(dim=-1) / q2, 1)
        scales = ((amax / 448.0).double() * fit).float()
        torch.testing.assert_close(
            checkpoint.view(torch.uint8)[live], codes.view(torch.uint8), atol=0, rtol=0
        )
        torch.testing.assert_close(state_scale[live], scales, atol=0, rtol=1e-6)
        # The next cuDNN call in the reference starts from the stored values.
        ref_checkpoint[live] = (codes.float() * state_scale[live, ..., None]).to(
            ref_checkpoint.dtype
        )

    assert torch.all(checkpoint.view(torch.uint8)[0] == 127)
    assert torch.isnan(state_scale[0]).all()
    assert not u_scale.any()
    _, steps = _sequences(HEADS)
    prompts = [torch.cat(chunks) for chunks in prompt_chunks]
    windows = _reference("fp8_chunked", HEADS, weights, prompts, steps)
    outs, flushes = _decode(mixer, steps)
    # Match FlashInfer's aggregate FP8 smoke-test bound. Decode rounds K,
    # Q, U and the checkpoint to E4M3, in addition to the prefill stores.
    for step, (out, window) in enumerate(zip(outs, windows, strict=True)):
        expected = torch.cat(window).float()
        relative_error = (out.float() - expected).norm() / expected.norm()
        assert relative_error <= 2.0**-4, f"FP8 step {step}: {relative_error}"
    assert flushes >= 2
    assert torch.isfinite(state_scale[1:]).all()
    assert u_scale[1:].any()


@pytest.mark.parametrize("ssm_dtype", ["float16", "bfloat16", "float32"])
def test_prefill_boundary_after_dummy_decode(forward_context, ssm_dtype):
    """An idle DP rank runs a dummy decode without a sampling commit."""
    torch.manual_seed(17)
    mixer = _replay_mixer(
        HEADS, "dummy_then_prefill", _shared_weights(HEADS), 1, ssm_dtype=ssm_dtype
    )
    trackers = mixer.gdp_replay_trackers
    assert trackers is not None
    trackers.initialize_kv_cache(make_kv_cache_config([mixer.prefix]))

    def ints(*values):
        return torch.tensor(values, device="cuda", dtype=torch.int32)

    # The dummy request owns no block and never reaches commit_sampled.
    dummy = _metadata(ints(0).expand(1, TOKENS), ints(1))
    mixer._gdn_metadata = _returning(dummy)
    mixer.plan_replay_step()

    # Finish a page of a resumed prompt. Only the checkpoint and conv taps
    # are initialized. Publishing replay history here would corrupt the page.
    page = trackers.pools[0].page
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
    publish = PrefixCachePublish(
        idx_mapping=ints(0),
        num_computed_tokens=ints(32),
        live_cols=ints(0),
        block_tables=[ints(1).view(1, 1)],
        block_size=32,
    )
    trackers.commit_sampled(ints(0), 1, publish)
    torch.testing.assert_close(page.checkpoint[1], state, rtol=0, atol=0)
    torch.testing.assert_close(page.conv[1, :3], taps, rtol=0, atol=0)
    assert trackers._publish_metadata()["num_active"].item() == 0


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
    trackers = mixer.gdp_replay_trackers
    assert trackers is not None
    trackers.initialize_kv_cache(make_kv_cache_config([mixer.prefix]))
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
    kept, position = [], 5
    for keep in (4, 4, 2, 4):
        window = rows(TOKENS)
        bank = int(trackers.ring_bank[1])
        decode(1, window)
        crossing = (position + keep) // 16 > position // 16
        publish = PrefixCachePublish(
            idx_mapping=ints(0),
            num_computed_tokens=ints(position + keep),
            live_cols=ints((position + TOKENS + 15) // 16 - 1),
            # Only the crossing window's boundary block is allocated.
            block_tables=[ints(*([2, 1] if crossing else [0, 0])).unsqueeze(0)],
            block_size=16,
        )
        trackers.commit_sampled(ints(keep), 1, publish)
        kept.append(window[:keep])
        position += keep
    assert int(trackers.ring_bank[1]) != bank, "the crossing window flushed"
    assert trackers.trackers[2].tolist() == [0, 0, 0, 0]
    assert int(trackers.hist_len[1]) > 0
    published = [state[2].clone() for state in mixer.kv_cache]

    # The hit was new, so its last block column is that of its 16th token.
    trackers.migrate(ints(0), ints(0), ints(1), [ints(2, 3).unsqueeze(0)], 1)
    assert trackers.trackers[3].tolist() == [0, 0, 0, 0]
    suffix = rows(11)
    has_state = torch.ones(1, dtype=torch.bool, device="cuda")
    out = mixer._replay_prefill(suffix.clone(), _loc([11]), ints(3), has_state, None)
    outputs = [out.view(-1, HEADS, 64)]
    windows = [rows(TOKENS) for _ in range(2)]
    for window in windows:
        outputs.append(decode(3, window))
        trackers.commit_sampled(ints(TOKENS), 1)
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
