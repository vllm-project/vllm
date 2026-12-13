# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP replay vs the existing CAKE decode path on B200 / B300.

Both paths start from the same post-prefill state (checkpoint and conv taps)
and run the same MTP verify windows with random acceptance, enough steps for
several checkpoint flushes. Each step's output after the gated norm must match
within the FP16 checkpoint's tolerance. Two more tests start replay from the
real prefill, on one rank and from a TP1 prefill into TP2 decode ranks, against
an FP32 prefill over the whole sequence. Replay's gated norm (FlashInfer's) is
checked against the layer's RMSNormGated. Needs FlashInfer with
`gdp_conv_replay_decode` and `cake_gdp`.
"""

import math
import sys
from types import SimpleNamespace

import pytest
import torch

from vllm.config import CacheConfig, get_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.models.nemotron_shortcut.nvidia.gdp import (
    NemotronShortcutGDPMixer,
    gdp_replay_state_dtype,
    gdp_replay_state_shape,
    gdp_state_dtype,
    gdp_state_shape,
)
from vllm.models.nemotron_shortcut.nvidia.gdp_replay import (
    GdpReplayTrackers,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata
from vllm.v1.worker.mamba_utils import PrefixCachePublish

from .utils import make_config, make_kv_cache_config

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="gdp_conv_replay runs on sm_100a / sm_103a",
)

HEADS, NUM_SPEC, BATCH, STEPS = 6, 3, 4, 32
TOKENS = NUM_SPEC + 1


@pytest.fixture
def forward_context(dist_init):
    pytest.importorskip("flashinfer.gdp_conv_replay_decode")
    pytest.importorskip("flashinfer.cake_gdp")
    with torch.inference_mode(), set_forward_context(None, get_current_vllm_config()):
        yield


def _mixer(
    replay: bool, prefix: str, heads: int = HEADS, g_clamp: float | None = None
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
            config, cache_config=CacheConfig(use_replayssm=replay), prefix=prefix
        )
    mixer.num_spec = NUM_SPEC
    mixer.replay_capture_sizes = []
    return mixer


def _caches(
    replay: bool, num_blocks: int, heads: int = HEADS
) -> tuple[torch.Tensor, ...]:
    args = (1, heads, heads, 128, 64, 4, 3, NUM_SPEC)
    if replay:
        shapes = gdp_replay_state_shape(*args)
        dtypes = gdp_replay_state_dtype(torch.bfloat16, "auto")
    else:
        shapes = gdp_state_shape(*args)
        dtypes = gdp_state_dtype(torch.bfloat16, "auto")
    return tuple(
        torch.zeros(num_blocks, *shape, dtype=dtype, device="cuda")
        for shape, dtype in zip(shapes, dtypes)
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


@pytest.mark.parametrize("g_clamp", [None, CLAMP])
def test_replay_matches_the_cake_decode_path(forward_context, g_clamp):
    """With the decay clamp, CAKE clamps the logits it is given (as the layer
    does) and replay clamps g in the op."""
    torch.manual_seed(0)
    tag = "clamp" if g_clamp else "plain"
    cake = _mixer(False, f"gdp_cake_{tag}", g_clamp=g_clamp)
    replay = _mixer(True, f"model.layers.0.gdp_{tag}", g_clamp=g_clamp)
    conv_weight = torch.randn_like(cake.conv1d.weight) * 0.3
    a_log = torch.log(torch.empty(HEADS, device="cuda").uniform_(1, 16))
    dt_bias = torch.randn(HEADS, device="cuda") * 0.5
    norm_weight = _norm_weight(HEADS)
    for mixer in (cake, replay):
        mixer.conv1d.weight.data.copy_(conv_weight)
        mixer.A_log.data.copy_(a_log)
        mixer.dt_bias.data.copy_(dt_bias)
        mixer.norm.weight.data.copy_(norm_weight)

    # CAKE keeps one block per window token; replay one block per request.
    cake_blocks = 1 + torch.arange(BATCH * TOKENS, dtype=torch.int32, device="cuda")
    cake_blocks = cake_blocks.view(BATCH, TOKENS)
    replay_blocks = 1 + torch.arange(BATCH, dtype=torch.int32, device="cuda")
    replay_blocks = replay_blocks.unsqueeze(1).repeat(1, TOKENS)
    cake.kv_cache = _caches(False, 1 + BATCH * TOKENS)
    replay.kv_cache = _caches(True, 1 + BATCH)
    assert replay.gdp_replay_trackers is not None
    replay.gdp_replay_trackers.bind(replay.kv_cache[0])

    # The post-prefill state both paths start from.
    checkpoint = (torch.randn(BATCH, HEADS, 64, 128, device="cuda") * 0.05).half()
    taps = torch.randn(BATCH, 3, cake.conv_dim, device="cuda").to(torch.bfloat16)
    cake.kv_cache[1][cake_blocks[:, 0].long()] = checkpoint.float()
    cake.kv_cache[0][cake_blocks[:, 0].long(), :3] = taps
    replay.kv_cache[1][replay_blocks[:, 0].long()] = checkpoint
    replay.kv_cache[0][replay_blocks[:, 0].long(), :3] = taps

    width = HEADS * (64 + 704 + 4)
    num_accepted = torch.ones(BATCH, dtype=torch.int32, device="cuda")
    trackers = replay.gdp_replay_trackers
    assert trackers is not None
    flushes, bank = 0, 0
    for step in range(STEPS):
        projected = torch.randn(BATCH * TOKENS, width, device="cuda").to(torch.bfloat16)
        _, mixed_vkq, b, a = projected.split(
            [cake.value_dim, cake.conv_dim, 3 * HEADS, HEADS], dim=-1
        )
        cake_out = torch.zeros(BATCH * TOKENS, HEADS, 64, dtype=torch.bfloat16)
        cake_out = cake_out.cuda()
        replay_out = torch.zeros_like(cake_out)

        cake_md = _metadata(cake_blocks, num_accepted)
        cake._gdn_metadata = _returning(cake_md)
        # The conv update writes its output into its input, so CAKE gets its own
        # copy of the conv columns: `projected` is replay's input too.
        cake_a = cake.clamp_decay_input(a) if g_clamp else a.clone()
        cake._forward(mixed_vkq.clone(), b.clone(), cake_a, cake_out)
        cake_out = _normed(cake, cake_out, projected)
        replay_md = _metadata(replay_blocks, num_accepted)
        replay._gdn_metadata = _returning(replay_md)
        replay._forward_replay(projected, replay_out)

        error = (replay_out.float() - cake_out.float()).norm()
        assert error <= 3e-2 * cake_out.float().norm(), f"step {step}: {error}"
        num_accepted = torch.randint(
            1, TOKENS + 1, (BATCH,), dtype=torch.int32, device="cuda"
        )
        # A flush moves the history to the other bank.
        flushes += int(trackers.ring_bank[1]) != bank
        bank = int(trackers.ring_bank[1])

    assert flushes >= 3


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


def _head_conv_channels(heads: int, lo: int, hi: int) -> torch.Tensor:
    """Conv channels of heads [lo, hi) in the householder-major order
    V [3, H, 64] | K [3, H, 128] | Q [H, 128]: seven runs, as the head-wise
    in_proj loader gives a TP rank and FlashInfer reads a head."""
    runs = [((u * heads + lo) * 64, (u * heads + hi) * 64) for u in range(3)]
    k0 = 3 * 64 * heads
    runs += [
        (k0 + (u * heads + lo) * 128, k0 + (u * heads + hi) * 128) for u in range(3)
    ]
    q0 = k0 + 3 * 128 * heads
    runs.append((q0 + lo * 128, q0 + hi * 128))
    return torch.cat([torch.arange(a, b) for a, b in runs]).cuda()


def _head_row_columns(heads: int, lo: int, hi: int) -> torch.Tensor:
    """In_proj row columns a TP rank holding heads [lo, hi) computes."""
    value_dim, conv_dim = heads * 64, heads * 704
    gates = value_dim + conv_dim
    parts = [
        torch.arange(lo * 64, hi * 64, device="cuda"),
        value_dim + _head_conv_channels(heads, lo, hi),
    ]
    parts += [
        torch.arange(gates + u * heads + lo, gates + u * heads + hi, device="cuda")
        for u in range(3)
    ]
    parts.append(
        torch.arange(gates + 3 * heads + lo, gates + 3 * heads + hi, device="cuda")
    )
    return torch.cat(parts)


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
    ref.kv_cache = _caches(False, 1 + batch, heads)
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
        ref.kv_cache[0].transpose(-1, -2),
        ref.kv_cache[1],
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
    heads: int, prefix: str, weights, batch: int, g_clamp: float | None = None
) -> NemotronShortcutGDPMixer:
    name = f"model.layers.0.{prefix}"
    mixer = _mixer(True, name, heads, g_clamp)
    _load(mixer, weights)
    mixer.kv_cache = _caches(True, 1 + batch, heads)
    assert mixer.gdp_replay_trackers is not None
    mixer.gdp_replay_trackers.bind(mixer.kv_cache[0])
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
        mixer._forward_replay(rows.clone(), out)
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
def test_replay_continues_a_real_prefill(forward_context, g_clamp):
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

    replay = _replay_mixer(HEADS, f"gdp_handoff_{tag}", weights, batch, g_clamp)
    replay._replay_prefill(
        torch.cat(prompts).clone(),
        _loc(PROMPT_LENS),
        1 + torch.arange(batch, dtype=torch.int32, device="cuda"),
        torch.zeros(batch, dtype=torch.bool, device="cuda"),
        None,
        resets=True,
    )
    trackers = replay.gdp_replay_trackers
    assert trackers is not None
    assert trackers.hist_len[1 : 1 + batch].tolist() == [0] * batch

    outs, flushes = _decode(replay, steps)
    _assert_windows_match(outs, windows)
    # 8 windows of 4 tokens, flushing at hist_len >= 9.
    assert flushes >= 2
    if g_clamp:  # the clamp bites: an unclamped reference does not match
        unclamped = _reference("handoff_unclamped", HEADS, weights, prompts, steps)
        with pytest.raises(AssertionError):
            _assert_windows_match(outs, unclamped)


@pytest.mark.parametrize("naive_cut", [False, True])
def test_replay_decodes_a_prefill_from_a_different_tp(forward_context, naive_cut):
    """P/D with prefill at TP1 and decode at TP2. A decode rank must receive its
    heads' conv channels: seven runs of the householder-major layout, not one
    contiguous slice. The checkpoint splits by heads. Each decode rank starts
    with zeroed replay trackers, as a freshly prefilled block does."""
    torch.manual_seed(2)
    heads, ranks, batch = 4, 2, len(PROMPT_LENS)  # 2 heads per decode rank
    local = heads // ranks
    weights = _shared_weights(heads)
    prompts, steps = _sequences(heads)
    tag = "naive" if naive_cut else "heads"
    windows = _reference(tag, heads, weights, prompts, steps)

    prefill = _replay_mixer(heads, f"gdp_prefill_tp1_{tag}", weights, batch)
    blocks = 1 + torch.arange(batch, dtype=torch.int32, device="cuda")
    prefill._replay_prefill(
        torch.cat(prompts).clone(),
        _loc(PROMPT_LENS),
        blocks,
        torch.zeros(batch, dtype=torch.bool, device="cuda"),
        None,
        resets=True,
    )
    taps = prefill.kv_cache[0][blocks.long(), :3]  # [batch, 3, 704 * heads]
    checkpoint = prefill.kv_cache[1][blocks.long()]  # [batch, heads, 64, 128]

    for rank in range(ranks):
        lo, hi = rank * local, (rank + 1) * local
        channels = _head_conv_channels(heads, lo, hi)
        rank_weights = {
            "conv": weights["conv"][channels],
            "a_log": weights["a_log"][lo:hi],
            "dt_bias": weights["dt_bias"][lo:hi],
            "norm": weights["norm"][lo * 64 : hi * 64],
        }
        decode = _replay_mixer(local, f"gdp_decode_r{rank}_{tag}", rank_weights, batch)
        sent = channels
        if naive_cut:
            width = local * 704
            sent = torch.arange(rank * width, (rank + 1) * width, device="cuda")
        # Only rows 0..2 are sent. Poison the rest of the decode ring: the op
        # must write those rows before it reads them.
        decode.kv_cache[0][blocks.long(), 3:] = float("nan")
        decode.kv_cache[0][blocks.long(), :3] = taps[:, :, sent]
        decode.kv_cache[1][blocks.long()] = checkpoint[:, lo:hi]

        columns = _head_row_columns(heads, lo, hi)
        outs, _ = _decode(decode, [s[:, columns] for s in steps])
        if naive_cut:
            with pytest.raises(AssertionError):
                _assert_windows_match(outs, windows, slice(lo, hi))
        else:
            _assert_windows_match(outs, windows, slice(lo, hi))


def _ragged_dst(loc: torch.Tensor, tokens: int) -> list[int]:
    """Each scheduled token's row in the op's batch x tokens rectangle."""
    return [
        r * tokens + t
        for r in range(loc.numel() - 1)
        for t in range(int(loc[r + 1] - loc[r]))
    ]


@pytest.fixture(autouse=True)
def _commit_in_the_forward(monkeypatch):
    """These tests run layers step after step with no model runner, so the
    forward commits; the kernel test below also covers the after-sampling
    commit."""
    monkeypatch.setenv("VLLM_GDP_REPLAY_COMMIT", "forward")


@pytest.mark.parametrize("after_sampling", [False, True], ids=["forward", "sampled"])
@pytest.mark.parametrize("num_groups", [1, 4, 11])
@pytest.mark.parametrize("tokens,padded", [(4, 5), (8, 3), (1, 7)])
def test_commit_step_kernel_matches_the_reference(
    num_groups, tokens, padded, after_sampling
):
    """The commit-and-plan kernel against `GdpReplayTrackers.commit` over many
    steps with flushes, ragged windows and padding rows: the cursors at the
    first group's blocks, every group's slots read as a block-table column,
    the ragged-window map, and a fresh seed per GDP layer every step (11
    groups take a second launch). With the commit after sampling, the plan
    kernel only plans and `_commit_sampled_kernel` commits each step (two
    trailing batch rows stand for prefill rows); the plans must not change."""
    generator = torch.Generator().manual_seed(tokens)
    num_layers, conv_rows, batch = 6, 12, min(padded, 3)
    num_blocks = 1 + num_groups * batch
    kernel, reference = GdpReplayTrackers(), GdpReplayTrackers()
    kernel.commit_after_sampling = after_sampling
    for layer in range(num_layers):
        kernel.register(f"layer{layer}")
    kernel.bind(torch.zeros(num_blocks, conv_rows, 1, device="cuda"))
    reference.bind(torch.zeros(num_blocks, conv_rows, 1))
    # Group g holds blocks 1 + g * batch + r; the cursors live at group 0's.
    slots = [
        torch.arange(1 + g * batch, 1 + (g + 1) * batch, dtype=torch.int32)
        for g in range(num_groups)
    ]
    # The spec block tables' first columns, as the layers pass them: strided.
    columns = [s.unsqueeze(1).repeat(1, tokens + 1).cuda()[:, 0] for s in slots]
    # Each step's windows, and what the next step commits for them.
    valids, accepteds = [], []
    prev = torch.zeros(batch, dtype=torch.int64)
    for _ in range(65):
        valids.append(torch.randint(1, tokens + 1, (batch,), generator=generator))
        accepteds.append(
            torch.minimum(
                torch.randint(1, tokens + 1, (batch,), generator=generator),
                prev.clamp(min=1),
            ).to(torch.int32)
        )
        prev = valids[-1].to(torch.int64)
    seen_seeds: set[int] = set()
    for step_index in range(64):
        valid, accepted = valids[step_index], accepteds[step_index]
        loc = torch.zeros(batch + 1, dtype=torch.int32)
        loc[1:] = valid.cumsum(0)
        num_rows = int(loc[-1])
        steps = kernel.commit_step(
            [SimpleNamespace() for _ in range(num_groups)],
            columns,
            loc.cuda(),
            accepted.cuda(),
            tokens,
            padded,
            num_rows,
        )
        if after_sampling:
            sampled = torch.cat([accepteds[step_index + 1], torch.full((2,), 7)])
            # Every other step from a view one element in: the kernel is
            # compiled once and must not assume an aligned `num_sampled`.
            offset = step_index % 2
            buffer = torch.zeros(batch + 2 + offset, dtype=torch.int32, device="cuda")
            buffer[offset:] = sampled.to(torch.int32)
            kernel.commit_sampled(buffer[offset:], batch + 2)
        base, hist_len, bank = reference.commit(
            slots[0], accepted, valid.to(torch.int32)
        )
        live = slice(0, batch)
        for group_slots, step in zip(slots, steps):
            assert step.slots[live].cpu().tolist() == group_slots.tolist()
            assert step.valid_len[live].cpu().tolist() == valid.tolist()
            assert step.base[live].cpu().tolist() == base.tolist()
            assert step.hist_len[live].cpu().tolist() == hist_len.tolist()
            assert step.ring_bank[live].cpu().tolist() == bank.tolist()
            # Padding rows: the null block, nothing to run.
            assert not step.slots[batch:].any() and not step.valid_len[batch:].any()
        if num_rows == batch * tokens:
            assert steps[0].dst is None
        else:
            assert steps[0].dst is not None
            assert steps[0].dst.cpu().tolist() == _ragged_dst(loc, tokens)
        if after_sampling:
            # One step ahead of the reference, which commits at the next plan.
            ahead = GdpReplayTrackers()
            ahead.bind(torch.zeros(num_blocks, conv_rows, 1))
            ahead.trackers.copy_(reference.trackers)
            ahead.commit(slots[0], accepteds[step_index + 1], valid.to(torch.int32))
            ahead.prev_query_len[slots[0].long()] = 0
            names = ("base", "hist_len", "ring_bank", "prev_query_len")
            for name in names:
                torch.testing.assert_close(
                    getattr(kernel, name).cpu(), getattr(ahead, name)
                )
        else:
            for name in ("base", "hist_len", "ring_bank", "prev_query_len"):
                torch.testing.assert_close(
                    getattr(kernel, name).cpu(), getattr(reference, name)
                )
        if after_sampling:
            compiled = kernel._compiled
            assert compiled and all(compiled.values()), "the commit took the JIT launch"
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


def test_a_mixed_step_in_place_matches_the_gathered_one(forward_context):
    """A spec + prefill step with the spec requests first reads views of its
    rows, writes its outputs in place, and pads the op's batch with the
    prefill's rows. It must give the bytes of the gather / scatter path, which
    pads with zero rows: the op does not read a padding request's rows."""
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
        mixer = _replay_mixer(HEADS, f"mixed_{in_place}", weights, BATCH + 1)
        # 8 requests' rows: the op pads the 4 spec requests with 4 more.
        mixer.replay_capture_sizes = [8 * TOKENS]
        blocks = 1 + torch.arange(BATCH, device="cuda")
        mixer.kv_cache[1][blocks] = checkpoint
        mixer.kv_cache[0][blocks, :3] = taps
        outs = []
        for step in range(steps):
            md = _mixed_metadata(BATCH, prompt, accepted[step])
            if not in_place:
                md._gdp_spec_rows_lead = False
            mixer._gdn_metadata = _returning(md)
            out = torch.full(
                (rows[step].size(0), HEADS, 64), float("nan"), dtype=torch.bfloat16
            ).cuda()
            projected = rows[step].clone()
            # A mixed step runs eagerly; a device sync in it would stall every
            # layer behind the GPU. (The first step compiles kernels.)
            torch.cuda.set_sync_debug_mode("error" if step else 0)
            try:
                mixer._forward_replay(projected, out)
            finally:
                torch.cuda.set_sync_debug_mode(0)
            outs.append(out)
        runs.append((outs, [t.clone() for t in mixer.kv_cache]))
    (in_place_outs, in_place_cache), (gathered_outs, gathered_cache) = runs
    for step, (a, b) in enumerate(zip(in_place_outs, gathered_outs)):
        assert torch.equal(a, b), f"step {step}"
        assert not a[BATCH * TOKENS + prompt :].any()
    for a, b in zip(in_place_cache, gathered_cache):
        assert torch.equal(a, b)


def _bf16_steps(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """How many BF16 values apart `a` and `b` are, elementwise."""

    def ordered(t: torch.Tensor) -> torch.Tensor:
        bits = t.view(torch.int16).int()
        return torch.where(bits < 0, -(bits & 0x7FFF), bits)

    return (ordered(a) - ordered(b)).abs()


def test_flashinfers_norm_matches_the_layers_norm(forward_context, monkeypatch):
    """Under replay the gated norm is FlashInfer's: the op's own on spec rows,
    `gated_rmsnorm` on prefill rows, and the layer hands the result to out_proj
    as is. Against the op and the prefill without it followed by the layer's
    RMSNormGated (eager, Inductor-compiled as vLLM compiles the model, and
    FLA's Triton kernel), every value is within one BF16 step and at most 1 %
    differ: the same arithmetic in another order."""
    import flashinfer.gdp_conv_replay_decode as fi

    torch.manual_seed(3)
    prompt = 37
    weights = _shared_weights(HEADS)
    checkpoint = (torch.randn(BATCH, HEADS, 64, 128, device="cuda") * 0.05).half()
    taps = torch.randn(BATCH, 3, HEADS * 704, device="cuda").to(torch.bfloat16)
    tokens = BATCH * TOKENS + prompt
    rows = torch.randn(tokens, _width(HEADS), device="cuda").mul(4).to(torch.bfloat16)
    gate = rows[:, : HEADS * 64]
    gate.copy_(torch.randn_like(gate, dtype=torch.float32).mul(2))
    gate[:, ::97] = -100.0  # SiLU underflows
    accepted = torch.full((BATCH,), TOKENS, dtype=torch.int32, device="cuda")

    def mixer(tag: str) -> NemotronShortcutGDPMixer:
        m = _replay_mixer(HEADS, f"norm_{tag}", weights, BATCH + 1, CLAMP)
        blocks = 1 + torch.arange(BATCH, device="cuda")
        m.kv_cache[1][blocks] = checkpoint
        m.kv_cache[0][blocks, :3] = taps
        m._gdn_metadata = _returning(_mixed_metadata(BATCH, prompt, accepted))
        return m

    fused = mixer("fused")
    out_proj_inputs: list[torch.Tensor] = []

    def out_proj(x: torch.Tensor):
        out_proj_inputs.append(x.clone())
        return x, None

    monkeypatch.setattr(fused.out_proj, "forward", out_proj)
    fused_rows = rows.clone()
    fused.forward_projected(fused_rows)
    (normed,) = out_proj_inputs
    # The op clamps the decay itself: the decay logits stay as projected.
    assert torch.equal(fused_rows[:, -HEADS:], rows[:, -HEADS:])

    plain = mixer("plain")
    op = fi.gdp_conv_replay

    def op_without_norm(*args, gated_norm=None, **kwargs):
        return op(*args, **kwargs)

    monkeypatch.setattr(fi, "gdp_conv_replay", op_without_norm)
    monkeypatch.setattr(
        fi, "gated_rmsnorm", lambda x, z, w, eps, out, enable_pdl=False: out
    )
    core = torch.zeros(tokens, HEADS, 64, dtype=torch.bfloat16, device="cuda")
    plain._forward_replay(rows.clone(), core)
    for a, b in zip(fused.kv_cache, plain.kv_cache):
        assert torch.equal(a, b)

    core = core.view(tokens, HEADS * 64)
    norm = plain.norm
    references = {
        "eager": norm.forward_native(core, gate),
        "inductor": torch.compile(norm.forward_native)(core, gate),
        "triton": norm.forward_cuda(core, gate),
    }
    for name, ref in references.items():
        steps = _bf16_steps(normed, ref)
        differing = float((steps > 0).float().mean())
        print(f"{name}: max {int(steps.max())} BF16 steps, {differing:.4%} differ")
        assert int(steps.max()) <= 1, name
        assert differing <= 0.01, name


@pytest.mark.parametrize("compiled", [False, True])
def test_the_model_plans_the_step_before_any_layer(forward_context, compiled):
    """The model's planning op commits the previous step and plans this one
    before any layer runs, also inside a compiled graph, where it returns
    nothing and mutates no argument: the graph must keep it."""
    weights = _shared_weights(HEADS)
    mixer = _replay_mixer(HEADS, f"plan_first_{compiled}", weights, BATCH)
    blocks = (1 + torch.arange(BATCH, dtype=torch.int32, device="cuda")).unsqueeze(1)
    accepted = torch.ones(BATCH, dtype=torch.int32, device="cuda")
    md = _metadata(blocks.repeat(1, TOKENS), accepted)
    mixer._gdn_metadata = _returning(md)
    trackers = mixer.gdp_replay_trackers
    assert trackers is not None and trackers.step_of(md) is None

    def forward(x: torch.Tensor) -> torch.Tensor:
        torch.ops.vllm.nemotron_shortcut_gdp_plan(x, mixer.prefix)
        return x + 1

    if compiled:
        forward = torch.compile(forward, backend="inductor", fullgraph=True)
    forward(torch.zeros(4, device="cuda"))
    step = trackers.step_of(md)
    assert step is not None and step.tokens == TOKENS and step.batch == BATCH


def _compiled_variants(kernel) -> int | None:
    """Triton's compiled variants of `kernel` on every device, or None where
    this Triton does not expose them."""
    caches = getattr(kernel, "device_caches", None)
    if not caches:
        return None
    return sum(len(entry[0]) for entry in caches.values())


def test_commit_step_kernel_compiles_once_for_every_batch():
    """Row counts, strides and the window layout are not specialized: an eager
    step whose batch or ragged windows warmup's captured steps did not cover
    must not compile mid-serving."""
    from vllm.models.nemotron_shortcut.nvidia.gdp_replay import _commit_step_kernel

    trackers = GdpReplayTrackers()
    trackers.register("layer0")
    trackers.bind(torch.zeros(80, 12, 1, device="cuda"))

    def step(batch: int, padded: int, ragged: bool) -> None:
        lens = torch.full((batch,), TOKENS, dtype=torch.int32)
        if ragged:
            lens[-1] = 1
        loc = torch.zeros(batch + 1, dtype=torch.int32)
        loc[1:] = lens.cumsum(0)
        slots = [
            torch.arange(1 + g * batch, 1 + (g + 1) * batch, dtype=torch.int32)
            .unsqueeze(1)
            .repeat(1, TOKENS)
            .cuda()[:, 0]
            for g in range(2)
        ]
        accepted = torch.ones(batch, dtype=torch.int32, device="cuda")
        trackers.commit_step(
            [SimpleNamespace(), SimpleNamespace()],
            slots,
            loc.cuda(),
            accepted,
            TOKENS,
            padded,
            int(loc[-1]),
        )

    step(16, 16, ragged=False)
    before = _compiled_variants(_commit_step_kernel)
    if before is None:
        pytest.skip("this Triton does not expose its compile cache")
    for batch, padded, ragged in (
        (1, 1, False),
        (3, 5, True),
        (17, 32, False),
        (2, 2, True),
        (16, 16, True),
    ):
        step(batch, padded, ragged)
    assert _compiled_variants(_commit_step_kernel) == before


def _compiled_replay_kernels() -> int | None:
    """Kernels gdp_conv_replay has compiled so far, over every compile cache in
    its package (fused, separate pair, conv, GDP), or None where this
    FlashInfer keeps none."""
    import flashinfer.gdp_conv_replay_kernels  # noqa: F401

    caches = [
        module._COMPILED
        for name, module in list(sys.modules.items())
        if name.startswith("flashinfer.gdp_conv_replay_kernels.")
        and isinstance(getattr(module, "_COMPILED", None), dict)
    ]
    return sum(len(cache) for cache in caches) if caches else None


def test_a_rebind_to_the_committed_prefix_compiles_nothing(forward_context):
    """An extensible KV cache binds the pools at capacity for CUDA graph
    capture, then rebinds the committed prefix, and the layer takes the new
    views. gdp_conv_replay reads the pool's slot count at run time, so an eager
    step on the smaller pool compiles nothing."""
    from flashinfer.gdp_conv_replay_decode import gdp_conv_replay  # noqa: F401

    mixer = _mixer(True, "model.layers.0.rebind_compiles_nothing")
    capacity = _caches(True, 1 + 4 * BATCH)
    mixer.kv_cache = capacity
    assert mixer.gdp_replay_trackers is not None
    mixer.gdp_replay_trackers.bind(mixer.kv_cache[0])
    blocks = 1 + torch.arange(BATCH, dtype=torch.int32, device="cuda")
    blocks = blocks.unsqueeze(1).repeat(1, TOKENS)
    accepted = torch.ones(BATCH, dtype=torch.int32, device="cuda")
    width = mixer.value_dim + mixer.conv_dim + 4 * mixer.num_heads

    def step() -> None:
        mixer._gdn_metadata = _returning(_metadata(blocks, accepted))
        rows = torch.randn(BATCH * TOKENS, width, device="cuda").to(torch.bfloat16)
        out = torch.zeros(BATCH * TOKENS, mixer.num_heads, 64, device="cuda")
        mixer._forward_replay(rows, out.to(torch.bfloat16))

    step()
    compiled = _compiled_replay_kernels()
    if compiled is None:
        pytest.skip("this FlashInfer does not expose its compile caches")
    mixer.kv_cache = tuple(pool[: 1 + BATCH] for pool in capacity)
    step()
    torch.cuda.synchronize()
    assert _compiled_replay_kernels() == compiled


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


def _publish_case(seed: int, device: str):
    """A planned step of 300 decode rows (three 128-row chunks of the one
    program), the last 20 past the plan and some uncommitted, six GDP layers
    in three KV-cache groups, 8-token windows over blocks of 16 tokens.
    Cursors are random at every block, so zeroed ones show; a fifth of the
    boundary blocks are unallocated; a quarter of the rows land exactly on a
    boundary in their live block (an in-place publish)."""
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

    trackers = GdpReplayTrackers()
    trackers.commit_after_sampling = True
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
            ]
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
    computed = torch.zeros(batch, dtype=torch.int32)
    live_cols = torch.zeros(batch, dtype=torch.int32)
    computed[idx_mapping.long()] = (before + accepted).to(torch.int32)
    live_cols[idx_mapping.long()] = live_col.to(torch.int32)
    if device == "cuda" and seed % 2:
        # A view one element in: the compiled kernel must not assume alignment.
        buffer = torch.zeros(batch + 1, dtype=torch.int32)
        buffer[1:] = idx_mapping
        idx_mapping = buffer.to(device)[1:]
    publish = PrefixCachePublish(
        idx_mapping=idx_mapping.to(device),
        num_computed_tokens=computed.to(device),
        live_cols=live_cols.to(device),
        block_tables=_with_an_attention_table([ids[g].to(device) for g in range(3)]),
        block_size=block_size,
    )
    return trackers, publish, accepted.to(torch.int32).to(device), batch


@pytest.mark.parametrize("seed", range(4))
def test_the_publish_kernel_matches_the_reference(seed, monkeypatch):
    """The commit kernel's publish plan against the CPU reference: the
    trackers (commits, and the zeroed boundary blocks), the rows to publish in
    batch order and their count, cursors, prefix lengths, and each layer's
    block ids. FlashInfer's materialize is not run here."""
    kernel, publish, num_sampled, batch = _publish_case(seed, "cuda")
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
    compiled = [v for k, v in kernel._compiled.items() if k[0] == "publish"]
    assert compiled and all(compiled), "the publish took Triton's JIT launch"


def test_a_published_block_continues_like_the_live_request(forward_context):
    """The real op and FlashInfer's materialize. Three families of requests
    start from the same post-prefill state and run the same windows; in each,
    a publishing request reaches a block boundary of 16 tokens mid-window, and
    a reference twin keeps exactly the tokens up to the boundary and publishes
    nothing (its block table is unallocated):
    - F1 crosses 16 at its third step, without a flush, into another block;
    - F2 crosses it at its fourth step, which flushes, into another block;
    - F3 lands on 16 exactly in its live block (in place), at a flush.
    From then on the published block, with zero trackers, and the reference,
    with live ones, run the same windows; their outputs must agree within the
    checkpoint's tolerance (the publish folds in another order than a
    flush)."""
    torch.manual_seed(5)
    weights = _shared_weights(HEADS)
    # Blocks: publishers 1 / 3 / 5, references 2 / 4 / 6, destinations 7 / 8.
    mixer = _replay_mixer(HEADS, "gdp_publish", weights, 8)
    trackers = mixer.gdp_replay_trackers
    assert trackers is not None
    trackers.commit_after_sampling = True
    trackers.bind_pools(mixer.gdp_replay_layer, mixer.kv_cache)
    trackers.initialize_kv_cache(make_kv_cache_config([mixer.prefix]))
    checkpoint = (torch.randn(HEADS, 64, 128, device="cuda") * 0.05).half()
    taps = torch.randn(3, mixer.conv_dim, device="cuda").to(torch.bfloat16)
    for block in range(1, 7):
        mixer.kv_cache[1][block] = checkpoint
        mixer.kv_cache[0][block, :3] = taps

    # Per family: tokens before its first step, and kept tokens per step for
    # the publisher and the reference (the same but at the crossing step).
    families = [
        (9, [3, 3, 3], [3, 3, 1]),
        (6, [3, 3, 3, 3], [3, 3, 3, 1]),
        (0, [4, 4, 4, 4], [4, 4, 4, 4]),
    ]
    destinations = [7, 8, None]
    width = _width(HEADS)
    steps, follow = 4, 5
    live = [[1, 2], [3, 4], [5, 6]]  # [publisher, reference] blocks
    position = [[start, start] for start, _, _ in families]
    for step in range(steps + follow):
        blocks, tables, computed, live_cols, kept = [], [], [], [], []
        windows = []
        for family, (_, publisher_kept, reference_kept) in enumerate(families):
            window = torch.randn(TOKENS, width, device="cuda").to(torch.bfloat16)
            crossing = step == len(publisher_kept) - 1
            # After the crossing both members keep the same tokens.
            same = int(torch.randint(1, TOKENS + 1, ()))
            for member in range(2):
                if step < len(publisher_kept):
                    keep = (publisher_kept, reference_kept)[member][step]
                else:
                    keep = same
                before = position[family][member]
                block = live[family][member]
                table = [0, 0]
                column = (before + TOKENS + 15) // 16 - 1
                if crossing and member == 0:
                    if destinations[family] is None:
                        table[column] = block  # in place: the live block
                    else:
                        table = [destinations[family], block]
                blocks.append(block)
                tables.append(table)
                computed.append(before + keep)
                live_cols.append(min(column, 1))
                kept.append(keep)
                windows.append(window)
                position[family][member] = before + keep
        batch = len(blocks)
        slots = torch.tensor(blocks, dtype=torch.int32, device="cuda")
        out = torch.zeros(
            batch * TOKENS, HEADS, 64, dtype=torch.bfloat16, device="cuda"
        )
        md = _metadata(slots.unsqueeze(1).repeat(1, TOKENS), torch.ones_like(slots))
        mixer._gdn_metadata = _returning(md)
        mixer._forward_replay(torch.cat(windows), out)
        outputs = out.view(batch, TOKENS, HEADS, 64).float()
        for family, (_, publisher_kept, _) in enumerate(families):
            if step >= len(publisher_kept):
                ours, theirs = outputs[2 * family], outputs[2 * family + 1]
                error = (ours - theirs).norm()
                assert error <= 3e-2 * theirs.norm(), f"F{family + 1} step {step}"
        publish = PrefixCachePublish(
            idx_mapping=torch.arange(batch, dtype=torch.int32, device="cuda"),
            num_computed_tokens=torch.tensor(
                computed, dtype=torch.int32, device="cuda"
            ),
            live_cols=torch.tensor(live_cols, dtype=torch.int32, device="cuda"),
            block_tables=[torch.tensor(tables, dtype=torch.int32, device="cuda")],
            block_size=16,
        )
        trackers.commit_sampled(
            torch.tensor(kept, dtype=torch.int32, device="cuda"), batch, publish
        )
        for family, (_, publisher_kept, _) in enumerate(families):
            if step != len(publisher_kept) - 1:
                continue
            # The published block takes the publisher's place, at the
            # reference's position, with zero trackers.
            target = destinations[family] or live[family][0]
            assert trackers.trackers[:, target].tolist() == [0, 0, 0, 0]
            reference = live[family][1]
            assert int(trackers.hist_len[reference]) > 0
            live[family][0] = target
            position[family][0] = position[family][1]
            assert position[family][0] == 16
    torch.cuda.synchronize()
    # Every step after the first replayed the captured materialize launch.
    assert trackers._materialize_graph, "materialize was not captured"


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


def _packed_page(num_blocks: int, generator: torch.Generator, device: str):
    """A layer's packed page of random bytes, finite values in its states,
    and the states as views into it."""
    starts, offset = [], 0
    for shape, dtype in _PAGE_LAYOUT:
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
            for (shape, dtype), start in zip(_PAGE_LAYOUT, starts)
        ]

    raw = torch.randint(
        0, 256, (num_blocks, _PAGE_BYTES), dtype=torch.uint8, generator=generator
    )
    for state in states(raw):
        state.copy_(torch.randn(state.shape, generator=generator))
    raw = raw.to(device)
    return raw, states(raw)


def _migrate_case(seed: int, device: str):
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

    trackers = GdpReplayTrackers()
    trackers.commit_after_sampling = True
    for layer in range(6):
        trackers.register(f"layer{layer}")
    trackers.bind(torch.zeros(num_blocks, 12, 1, device=device))
    trackers.initialize_kv_cache(_six_layers_in_three_groups())
    trackers.trackers.copy_(ints(0, 50, (4, num_blocks)))
    pages = []
    for layer in range(6):
        raw, states = _packed_page(num_blocks, generator, device)
        trackers.bind_pools(layer, states)
        pages.append(raw)
    if device == "cuda" and seed % 2:
        # A view one element in: the compiled kernel must not assume alignment.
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


@pytest.mark.parametrize("seed", range(4))
def test_the_migration_kernels_match_the_reference(seed):
    """The migration's kernels against the CPU reference: the cursors (moved,
    or zeroed for new requests) and every byte of every layer's packed page,
    padding included; and the rows listed to carry a page."""
    kernel, pages, step, carried = _migrate_case(seed, "cuda")
    reference, reference_pages, reference_step, _ = _migrate_case(seed, "cpu")

    kernel.migrate(*step)
    reference.migrate(*reference_step)

    assert int(kernel._migrate_metadata()["count"][0]) == carried
    assert carried > 50
    torch.testing.assert_close(kernel.trackers.cpu(), reference.trackers)
    for layer, (ours, theirs) in enumerate(zip(pages, reference_pages)):
        assert torch.equal(ours.cpu(), theirs), f"layer {layer}"
    for key in [("migrate", *[torch.int32] * 3), ("copy",)]:
        assert kernel._compiled[key], f"{key[0]} took Triton's JIT launch"


def test_a_moved_request_continues_bitwise_like_one_that_stayed(forward_context):
    """The real op after the migration's copy. Two requests run the same
    windows and keep the same tokens from the same post-prefill state, each
    in its own layer and trackers with the same seeds, so their stochastic
    rounding is the same. Every other step one moves to another block (a
    column forward, back, or further) at whatever point of its history it
    is, just after a flush among them; the other stays. Their outputs, and in
    the end their pages and cursors, must match bit for bit."""
    torch.manual_seed(7)
    weights = _shared_weights(HEADS)
    stayer = _replay_mixer(HEADS, "gdp_stay", weights, 4)
    mover = _replay_mixer(HEADS, "gdp_move", weights, 4)
    checkpoint = (torch.randn(HEADS, 64, 128, device="cuda") * 0.05).half()
    taps = torch.randn(3, stayer.conv_dim, device="cuda").to(torch.bfloat16)
    for mixer in (stayer, mover):
        trackers = mixer.gdp_replay_trackers
        assert trackers is not None
        trackers.commit_after_sampling = True
        trackers.bind_pools(mixer.gdp_replay_layer, mixer.kv_cache)
        trackers.initialize_kv_cache(make_kv_cache_config([mixer.prefix]))
        mixer.kv_cache[1][1] = checkpoint
        mixer.kv_cache[0][1, :3] = taps
    stay, move = stayer.gdp_replay_trackers, mover.gdp_replay_trackers
    assert stay is not None and move is not None
    move.rng.copy_(stay.rng)
    # The mover's block of each column; it starts in column 0.
    table = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32, device="cuda")
    path = [1, 0, 2, 3, 1, 2, 0, 3]
    column, flushed, after_flush, mid_history = 0, False, 0, 0
    width = _width(HEADS)

    def ints(*values: int) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    for step in range(STEPS):
        if step % 2:
            new_column = path[(step // 2) % len(path)]
            move.migrate(ints(0), ints(column), ints(new_column), [table], 1)
            after_flush += flushed
            mid_history += not flushed
            column = new_column
        window = torch.randn(TOKENS, width, device="cuda").to(torch.bfloat16)
        keep = ints(int(torch.randint(1, TOKENS + 1, ())))
        bank = int(stay.ring_bank[1])
        outputs = []
        for mixer, block in ((stayer, 1), (mover, int(table[0, column]))):
            blocks = torch.full((1, TOKENS), block, dtype=torch.int32, device="cuda")
            mixer._gdn_metadata = _returning(_metadata(blocks, ints(1)))
            out = torch.zeros(TOKENS, HEADS, 64, dtype=torch.bfloat16, device="cuda")
            mixer._forward_replay(window.clone(), out)
            trackers = mixer.gdp_replay_trackers
            assert trackers is not None
            trackers.commit_sampled(keep, 1)
            outputs.append(out)
        assert torch.equal(outputs[0], outputs[1]), f"step {step}"
        flushed = int(stay.ring_bank[1]) != bank
    final = int(table[0, column])
    for state, (ours, theirs) in enumerate(zip(mover.kv_cache, stayer.kv_cache)):
        assert torch.equal(ours[final], theirs[1]), f"state {state}"
    assert move.trackers[:, final].tolist() == stay.trackers[:, 1].tolist()
    assert after_flush and mid_history


# ---------------------------------------------------------------------------
# Prefix caching: a request that hits a published block.


def _prefilled(tag: str, weights, sequence: torch.Tensor) -> torch.Tensor:
    """The layer's outputs over one whole `sequence` of in_proj rows: an FP32
    state prefill from zero, then the layer's gated norm."""
    ref = _mixer(False, f"gdp_ref_{tag}")
    _load(ref, weights)
    ref.kv_cache = _caches(False, 2)
    conv, b, a = _split_row(ref, sequence)
    out = ref._prefill(
        conv.contiguous(),
        b.contiguous(),
        a.contiguous(),
        ref.conv1d.weight.view(ref.conv_dim, 4),
        ref.kv_cache[0].transpose(-1, -2),
        ref.kv_cache[1],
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


def test_a_hit_prefills_from_the_published_block(forward_context):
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
    mixer = _replay_mixer(HEADS, "gdp_hit", weights, 3)
    trackers = mixer.gdp_replay_trackers
    assert trackers is not None
    trackers.commit_after_sampling = True
    trackers.bind_pools(mixer.gdp_replay_layer, mixer.kv_cache)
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
        mixer._forward_replay(window.clone(), out)
        return out

    prompt = rows(5)
    no_state = torch.zeros(1, dtype=torch.bool, device="cuda")
    mixer._replay_prefill(prompt.clone(), _loc([5]), ints(1), no_state, None, True)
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
    assert trackers.trackers[:, 2].tolist() == [0, 0, 0, 0]
    assert int(trackers.hist_len[1]) > 0
    published = [state[2].clone() for state in mixer.kv_cache]

    # The hit was new, so its last block column is that of its 16th token.
    trackers.migrate(ints(0), ints(0), ints(1), [ints(2, 3).unsqueeze(0)], 1)
    assert trackers.trackers[:, 3].tolist() == [0, 0, 0, 0]
    suffix = rows(11)
    has_state = torch.ones(1, dtype=torch.bool, device="cuda")
    out = mixer._replay_prefill(
        suffix.clone(), _loc([11]), ints(3), has_state, None, True
    )
    outputs = [out.view(-1, HEADS, 64)]
    windows = [rows(TOKENS) for _ in range(2)]
    for window in windows:
        outputs.append(decode(3, window))
        trackers.commit_sampled(ints(TOKENS), 1)
    torch.cuda.synchronize()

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
