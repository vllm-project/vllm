# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP replay (`--use-replayssm` on GDP layers) wiring, on CPU with the
FlashInfer op faked: the start-up API check, one plan per step for every
KV-cache group and layer, the planner's resets, and how eager steps pad the
op's batch. The op's arithmetic is FlashInfer's; the GPU tests run it."""

import inspect
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from vllm.config import CacheConfig, get_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointMetadata
from vllm.models.nemotron_shortcut.nvidia import gdp as gdp_module
from vllm.models.nemotron_shortcut.nvidia.gdp import (
    NemotronShortcutGDPMixer,
    gdp_replay_state_dtype,
    gdp_replay_state_shape,
)
from vllm.models.nemotron_shortcut.nvidia.gdp_replay import (
    GdpReplayTrackers,
)
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

from .gdp_replay_reference import ReferenceTrackers
from .utils import make_config, run_replay

HEADS, NUM_BLOCKS = 2, 12


def _bound_trackers(num_blocks: int, conv_rows: int) -> GdpReplayTrackers:
    trackers = ReferenceTrackers()
    trackers.bind(torch.zeros(num_blocks, conv_rows, 4))
    return trackers


def test_each_step_starts_without_the_last_steps_plans():
    """A runner may hand a later step the same metadata object; it must not
    find the last step's plan on it."""
    trackers = _bound_trackers(NUM_BLOCKS, 8)
    group = SimpleNamespace()
    loc = torch.tensor([0, 1], dtype=torch.int32)
    slots = [torch.tensor([5], dtype=torch.int32)]
    trackers.plan_step([group], slots, loc, tokens=1, padded=1, num_rows=1)
    assert trackers.step_of(group) is not None
    trackers.begin_step()
    assert trackers.step_of(group) is None


def test_a_new_cache_binds_from_scratch():
    """The memory profiler binds a small cache before the real one: a bind
    that does not fit sizes the trackers for the new cache, and a rebind that
    fits (an extensible cache's remap) keeps the buffers captured graphs hold
    and spans its blocks in the block copies."""
    trackers = _bound_trackers(4, 8)
    trackers.bind(torch.zeros(NUM_BLOCKS, 8, 4))
    assert trackers.base.numel() == trackers.step_slots.numel() == NUM_BLOCKS
    step_slots = trackers.step_slots
    trackers.bind(torch.zeros(NUM_BLOCKS - 2, 8, 4))
    assert trackers.step_slots is step_slots
    (cursors,) = trackers.block_copy_tensors()
    assert cursors.shape == (NUM_BLOCKS - 2, 4)
    assert cursors.is_contiguous()


# --- The mixer -----------------------------------------------------------


@pytest.fixture
def forward_context(dist_init, monkeypatch):
    monkeypatch.setattr(
        gdp_module, "missing_gdp_kernels", lambda replay=False, *, fp8=False: ()
    )
    with torch.inference_mode(), set_forward_context(None, get_current_vllm_config()):
        yield


def _flashinfer_gdp_conv_replay(
    x,
    ab,
    conv_weight,
    conv_state,
    conv_state_indices,
    gate_params,
    state,
    k_hist,
    u_hist,
    g_hist,
    state_indices,
    ring_start,
    hist_len,
    valid_len,
    rand_seed=None,
    *,
    scale,
    flush_min=9,
    stochastic_rounding=None,
    out=None,
    zero_inactive_out=False,
    fused=None,
    silu="tanh",
    enable_pdl=False,
    hist_layout="banked",
    hist_bank=None,
    null_block_id=-1,
    workspace=None,
    gated_norm=None,
    gated_norm_placement=None,
    launch_dependents=False,
    lower_bound=None,
):
    """FlashInfer's `gdp_conv_replay` signature, so a call the real op would
    reject fails here too."""


class _FakeOp:
    """Records each call and returns a recognizable output. Its
    `gdp_gated_rmsnorm` records its calls too and negates its input. Both take
    FlashInfer's signatures and defaults."""

    def __init__(self):
        self.calls = []
        self.norm_calls = []

    def gdp_gated_rmsnorm(self, x, z, weight, eps, out=None, enable_pdl=False):
        self.norm_calls.append((x, z, weight, eps, out, enable_pdl))
        assert out is not None
        return out.copy_(-x)

    def __call__(self, *args, **kwargs):
        inspect.signature(_flashinfer_gdp_conv_replay).bind(*args, **kwargs)
        self.calls.append((args, kwargs))
        x, out_rows = args[0], args[10]
        # The norm's gate is the leading columns of the rows x comes from.
        assert kwargs["stochastic_rounding"] == "shared_value"
        z, _, eps = kwargs["gated_norm"]
        assert z.shape == (x.size(0), HEADS * 64) and z.stride() == x.stride()
        assert x.data_ptr() - z.data_ptr() == HEADS * 64 * x.element_size()
        assert eps == 1e-5
        batch = out_rows.size(0)
        tokens = x.size(0) // batch
        values = torch.arange(batch * tokens * HEADS * 64, dtype=x.dtype)
        values = values.view(batch, tokens, HEADS, 64)
        # zero_inactive_out: padding requests (NULL_BLOCK_ID) get +0.
        values[out_rows == 0] = 0
        out = kwargs.get("out")
        if out is None:
            return values
        assert out.shape == values.shape and out.is_contiguous()
        return out.copy_(values)


def _install(monkeypatch, op, norm, materialize=None) -> None:
    module = types.ModuleType("flashinfer.gdp_conv_replay_decode")
    vars(module).update(
        gdp_conv_replay=op,
        gdp_gated_rmsnorm=norm,
        gdp_conv_replay_materialize_tables=lambda *args: (),
        gdp_conv_replay_materialize=materialize,
    )
    if "flashinfer" not in sys.modules:
        monkeypatch.setitem(sys.modules, "flashinfer", types.ModuleType("flashinfer"))
    monkeypatch.setitem(sys.modules, module.__name__, module)


@pytest.fixture
def fake_op(monkeypatch):
    op = _FakeOp()
    _install(monkeypatch, op, op.gdp_gated_rmsnorm)
    return op


def _op_without_lower_bound(*args, hist_bank=None):
    """An op without the `lower_bound` keyword."""


def _op_without_stochastic_rounding(*args, lower_bound=None, hist_bank=None):
    """An op without the `stochastic_rounding` keyword."""


@pytest.mark.parametrize(
    "op, materialize, missing",
    [
        (_flashinfer_gdp_conv_replay, _flashinfer_gdp_conv_replay, False),
        (_op_without_lower_bound, _flashinfer_gdp_conv_replay, True),
        (_op_without_stochastic_rounding, _flashinfer_gdp_conv_replay, True),
        (_flashinfer_gdp_conv_replay, _op_without_stochastic_rounding, True),
        (_flashinfer_gdp_conv_replay, None, True),
    ],
)
def test_start_up_needs_flashinfers_gdp_conv_replay_api(
    monkeypatch, op, materialize, missing
):
    """A FlashInfer build whose op lacks the keywords the layer passes fails
    at start-up, not at the first decode."""
    _install(monkeypatch, op, _FakeOp().gdp_gated_rmsnorm, materialize)
    gdp_module.missing_gdp_kernels.cache_clear()
    try:
        replay_only = set(gdp_module.missing_gdp_kernels(replay=True)) - set(
            gdp_module.missing_gdp_kernels()
        )
        assert bool(replay_only) is missing
    finally:
        gdp_module.missing_gdp_kernels.cache_clear()


def _mixer(
    num_spec: int,
    prefix: str,
    trackers: GdpReplayTrackers | None = None,
    bind: bool = True,
    g_clamp: float | None = None,
    ssm_dtype="auto",
) -> NemotronShortcutGDPMixer:
    """A GDP layer with its state pages. Layers sharing `trackers` bind after
    the last one is built (`bind=False`, then `_bind`), as the model binds its
    cache after building every layer."""
    config = make_config(
        hidden_size=32,
        layer_types=["linear_attention"],
        gdp_num_heads=HEADS,
        gdp_num_groups=HEADS,
        gdp_head_dim=64,
        gdp_key_head_dim=128,
        gdp_num_householder=3,
        gdp_conv_kernel=4,
        gdp_norm_eps=1e-5,
        gdp_g_clamp_value=g_clamp,
    )
    mixer = NemotronShortcutGDPMixer(
        config,
        cache_config=CacheConfig(use_replayssm=True, mamba_ssm_cache_dtype=ssm_dtype),
        prefix=prefix,
        gdp_replay_trackers=ReferenceTrackers() if trackers is None else trackers,
    )
    mixer.num_spec = num_spec
    mixer.replay_capture_sizes = []
    shapes = gdp_replay_state_shape(1, HEADS, HEADS, 128, 64, 4, 3, num_spec)
    dtypes = gdp_replay_state_dtype(torch.bfloat16, "auto", ssm_dtype)
    mixer.kv_cache = tuple(
        torch.zeros(NUM_BLOCKS, *shape, dtype=dtype)
        for shape, dtype in zip(shapes, dtypes, strict=True)
    )
    assert mixer.gdp_replay_trackers is not None
    if bind:
        mixer.gdp_replay_trackers.bind(mixer.kv_cache[0])
    return mixer


@pytest.mark.parametrize("unit", [None, 16])
def test_replay_uses_the_gdp_prefill_checkpoint_grid(forward_context, unit):
    """One prefill can export the checkpoint and continue across a page."""
    from vllm.model_executor.layers.mamba.abstract import (
        get_kv_cache_checkpoint_alignment,
    )

    config = get_current_vllm_config()
    config.cache_config.enable_prefix_caching = True
    config.cache_config.mamba_block_size = 1600
    config.cache_config.prefix_match_unit = unit
    _mixer(3, "model.layers.0.mixer", bind=False)
    assert get_kv_cache_checkpoint_alignment(config) == (unit or 1600)


def test_replay_binds_the_same_tensors_for_decode_and_prefill(forward_context):
    mixer = _mixer(3, "model.layers.0.mixer", bind=False)
    mixer.model_config = SimpleNamespace(dtype=torch.bfloat16)
    trackers = mixer.gdp_replay_trackers
    assert trackers is not None
    size = sum(t[0].numel() * t.element_size() for t in mixer.kv_cache)
    for blocks in (3, 5):
        raw = torch.zeros(blocks, 1, 1, size + 16, dtype=torch.int8)
        mixer.bind_kv_cache(raw)
        page = trackers.pools[mixer.gdp_replay_layer].page
        assert type(mixer.kv_cache) is tuple
        assert all(a is b for a, b in zip(page, mixer.kv_cache, strict=True))
        assert page.conv.data_ptr() == raw.data_ptr()
        assert trackers.num_blocks == blocks


def test_checkpoint_metadata_follows_the_bound_page(forward_context):
    mixer = _mixer(3, "model.layers.0.rebind")
    trackers = mixer.gdp_replay_trackers
    assert trackers is not None
    layer = mixer.gdp_replay_layer
    states = list(mixer.kv_cache)
    states[1] = torch.zeros_like(states[1], dtype=torch.uint8)
    scale = torch.ones(states[1].shape[:-1])
    trackers.bind_pools(layer, states, checkpoint_metadata=(scale,))
    assert trackers.pools[layer].tensors[-1] is scale
    with pytest.raises(ValueError, match="device and block count"):
        trackers.bind_pools(layer, states, checkpoint_metadata=(scale[:-1],))
    pages = trackers._page_metadata()
    assert pages[1, -1].item() == scale.data_ptr()
    trackers.bind_pools(layer, states, checkpoint_metadata=(scale,))
    assert trackers._page_metadata() is pages
    replacement = scale.clone()
    trackers.bind_pools(layer, states, checkpoint_metadata=(replacement,))
    updated = trackers._page_metadata()
    assert updated is not pages
    assert updated[1, -1].item() == replacement.data_ptr()
    # Reuse the address with different row widths and block strides.
    narrow = replacement.flatten(1)[:, :1]
    trackers.bind_pools(layer, states, checkpoint_metadata=(narrow,))
    assert trackers._page_metadata()[3, -1].item() == narrow.element_size()


def _bind(mixers: list[NemotronShortcutGDPMixer]) -> None:
    for mixer in mixers:
        assert mixer.gdp_replay_trackers is not None
        mixer.gdp_replay_trackers.bind(mixer.kv_cache[0])


def _replay_group(num_spec: int):
    """Two GDP layers sharing the model's trackers."""
    trackers = ReferenceTrackers()
    first, second = (
        _mixer(num_spec, f"model.layers.{i}.gdp_replay_{num_spec}", trackers, False)
        for i in (0, 1)
    )
    _bind([first, second])
    return first, second


def _run(mixer, metadata, projected):
    mixer._gdn_metadata = lambda: metadata
    core_out = torch.zeros(projected.size(0), HEADS, 64, dtype=projected.dtype)
    run_replay(mixer, projected, core_out)
    return core_out


def _projected(rows: int) -> torch.Tensor:
    width = HEADS * (64 + 704 + 4)
    return torch.randn(rows, width).to(torch.bfloat16)


def _spec_metadata(slots, query_lens, num_accepted, num_spec):
    loc = torch.zeros(len(query_lens) + 1, dtype=torch.int32)
    loc[1:] = torch.tensor(query_lens).cumsum(0)
    tokens = int(loc[-1])
    return SimpleNamespace(
        num_actual_tokens=tokens,
        spec_sequence_masks=torch.ones(len(slots), dtype=torch.bool),
        spec_sequence_masks_cpu=torch.ones(len(slots), dtype=torch.bool),
        checkpoint=None,
        num_prefills=0,
        num_decodes=0,
        num_spec_decodes=len(slots),
        num_spec_decode_tokens=tokens,
        spec_token_indx=torch.arange(tokens),
        non_spec_token_indx=torch.empty(0, dtype=torch.long),
        spec_state_indices_tensor=torch.tensor(slots, dtype=torch.int32)
        .unsqueeze(1)
        .repeat(1, num_spec + 1),
        spec_query_start_loc=loc,
        num_accepted_tokens=torch.tensor(num_accepted, dtype=torch.int32),
    )


@pytest.mark.parametrize("decode_first", [False, True])
def test_indexed_prefill_excludes_padded_null_slots(decode_first):
    offsets = [0] * int(decode_first) + [16, 0, 0]
    dest = [0] * int(decode_first) + [11, 0, 0]
    lengths = [1] * int(decode_first) + [19, 0, 0]
    md = GDNAttentionMetadata(
        num_prefills=1,
        num_prefill_tokens=19,
        num_decodes=int(decode_first),
        num_decode_tokens=int(decode_first),
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=sum(lengths),
        checkpoint=MambaPrefillCheckpointMetadata(
            torch.tensor(offsets), torch.tensor(dest), offsets, lengths
        ),
    )
    starts = torch.tensor([0, 19, 19, 19], dtype=torch.int32)
    slots = torch.tensor([9, 0, 0], dtype=torch.int32)
    initial = torch.tensor([True, False, False])
    if decode_first:
        md.prefill_query_start_loc = starts
        md.prefill_state_indices = slots
        md.prefill_has_initial_state = initial
    else:
        md.non_spec_query_start_loc = starts
        md.non_spec_state_indices_tensor = slots
        md.has_initial_state = initial

    loc, indices, resume, conv = NemotronShortcutGDPMixer._prefill_inputs(md)
    ckpt = NemotronShortcutGDPMixer._prefill_checkpoint(md)
    assert ckpt is not None and ckpt.state_indices.tolist() == [11]
    assert ckpt.offsets == [16] and ckpt.query_lens == [19]
    assert loc.tolist() == [0, 19]
    assert indices.tolist() == [9]
    assert resume.tolist() == [True]
    assert conv is (None if decode_first else md)


def test_the_planner_resets_the_blocks_a_step_prefills(forward_context):
    """A mixed step: the spec rows' blocks keep their cursors for the op, the
    prefilled block's start over from its new checkpoint."""
    first, _ = _replay_group(num_spec=3)
    trackers = first.gdp_replay_trackers
    trackers.trackers[5] = torch.tensor([1, 3, 1, 0], dtype=torch.int32)
    trackers.trackers[9] = torch.tensor([2, 6, 1, 0], dtype=torch.int32)
    metadata = _spec_metadata([5, 7], [4, 4], [1, 1], num_spec=3)
    trackers.trackers[11].fill_(3)
    metadata.checkpoint = MambaPrefillCheckpointMetadata(
        torch.tensor([16]), torch.tensor([11])
    )
    metadata.num_actual_tokens += 19
    metadata.num_prefills = 1
    metadata.non_spec_query_start_loc = torch.tensor([0, 19], dtype=torch.int32)
    metadata.non_spec_state_indices_tensor = torch.tensor([9], dtype=torch.int32)
    metadata.has_initial_state = torch.zeros(1, dtype=torch.bool)
    first._gdn_metadata = lambda: metadata

    first.plan_replay_step()

    assert trackers.trackers[11].tolist() == [0, 0, 0, 0]
    assert trackers.trackers[9].tolist() == [0, 0, 0, 0]
    assert trackers.trackers[5].tolist()[:3] == [1, 3, 1]
    step = trackers.step_of(metadata)
    assert step is not None and step.base.tolist()[:2] == [1, 0]


def test_spec_rows_behind_a_prefill_chunk_keep_their_batch_rows(forward_context):
    """A decode that drafted nothing sorts after a prefill chunk as long as a
    verify window (batch rows: spec, prefill, spec). The plan records each
    spec row's batch row, so the commit after sampling and the publish read
    that row's request, not the prefill's."""
    first, _ = _replay_group(num_spec=3)
    trackers = first.gdp_replay_trackers
    metadata = _spec_metadata([5, 7], [4, 1], [1, 1], num_spec=3)
    masks = torch.tensor([True, False, True])
    metadata.spec_sequence_masks = metadata.spec_sequence_masks_cpu = masks
    metadata.num_actual_tokens += 4
    metadata.num_prefills = 1
    metadata.non_spec_query_start_loc = torch.tensor([0, 4], dtype=torch.int32)
    metadata.non_spec_state_indices_tensor = torch.tensor([9], dtype=torch.int32)
    metadata.has_initial_state = torch.zeros(1, dtype=torch.bool)
    first._gdn_metadata = lambda: metadata

    first.plan_replay_step()

    step = trackers.step_of(metadata)
    assert step is not None and not step.rows_lead
    assert trackers.step_rows[:2].tolist() == [0, 2]
    trackers.commit_sampled(torch.tensor([3, 0, 1], dtype=torch.int32), 3)
    assert trackers.hist_len[[5, 7]].tolist() == [3, 1]


def test_ragged_windows_are_padded_for_the_op(forward_context, fake_op):
    first, _ = _replay_group(num_spec=3)
    metadata = _spec_metadata([5, 7], [4, 1], [1, 1], num_spec=3)
    projected = _projected(5)

    core_out = _run(first, metadata, projected)

    x, valid_len = fake_op.calls[0][0][0], fake_op.calls[0][0][13]
    assert x.size(0) == 8 and valid_len.tolist() == [4, 1]
    rows = HEADS * 64
    full = torch.arange(8 * rows).view(8, HEADS, 64).to(core_out)
    # Request 1's single token sits at padded row 4.
    assert torch.equal(core_out, full[[0, 1, 2, 3, 4]])


@pytest.mark.parametrize(
    "capture_sizes,num_requests,padded",
    # Captured sizes are token counts: 16 tokens hold 4 requests of 4 tokens.
    # Past the largest, a power of two, so the op compiles a few batch sizes
    # rather than one per batch.
    [([4, 16, 32], 2, 4), ([4, 8], 3, 4)],
)
def test_eager_batches_pad_to_a_compiled_batch(
    forward_context, fake_op, capture_sizes, num_requests, padded
):
    first, _ = _replay_group(num_spec=3)
    first.replay_capture_sizes = capture_sizes
    slots = [5 + 2 * r for r in range(num_requests)]
    metadata = _spec_metadata(slots, [4] * num_requests, [1] * num_requests, 3)
    live = 4 * num_requests
    projected = _projected(live)

    core_out = _run(first, metadata, projected)

    args, _ = fake_op.calls[0]
    pad = [0] * (padded - num_requests)
    assert args[0].size(0) == 4 * padded
    assert torch.equal(args[0][:live], projected[:, HEADS * 64 : HEADS * 768])
    assert not args[0][live:].any()
    assert args[4].tolist() == slots + pad
    assert args[13].tolist() == [4] * num_requests + pad
    expected = torch.arange(live * HEADS * 64).to(core_out)
    assert torch.equal(core_out.flatten(), expected)


def test_eager_steps_pad_only_to_decode_graph_batches(forward_context):
    """The op compiles in warmup's FULL decode graphs only. A captured token
    count that is a prefill graph (24 = 6 requests of 4 tokens here) is not a
    batch size the op compiled, so an eager step of 5 requests pads to 8."""
    mixer = _mixer(3, "model.layers.0.pad_batches")
    mixer.replay_capture_sizes = [4, 8, 16, 24, 32]
    mixer.replay_decode_requests = [1, 2, 4, 8]
    assert mixer._replay_batches(4) == [1, 2, 4, 8]
    # Without decode request counts, every whole-request token count.
    other = _mixer(3, "model.layers.1.pad_batches")
    other.replay_capture_sizes = [4, 8, 16, 24, 32]
    other.replay_decode_requests = None
    assert other._replay_batches(4) == [1, 2, 4, 6, 8]


class _SeedRecordingOp(_FakeOp):
    """Also records, at call time, each layer's op inputs and seed."""

    def __init__(self):
        super().__init__()
        self.inputs = []

    def __call__(self, *args, **kwargs):
        seed = args[14]
        assert seed.dtype == torch.int64 and tuple(seed.shape) == (1,)
        assert seed.data_ptr() % 16 == 0
        self.inputs.append(
            (args[4].tolist(), args[11].tolist(), args[12].tolist(), int(seed.item()))
        )
        return super().__call__(*args, **kwargs)


@pytest.mark.parametrize(
    "enabled,rounds", [(False, 0), (True, 0), (True, 5), (False, 16)]
)
def test_one_plan_per_step_serves_every_group_and_layer(
    forward_context, monkeypatch, enabled, rounds
):
    """GDP layers in KV-cache groups as vLLM lays them out (layer i in group
    i % G): the step is planned once for every group, by the model ahead of
    the first in_proj,
    each layer gets its group's blocks and the request's cursors, and every
    layer rounds with its own seed, fresh each step."""
    # Prefill options must never override shared-value replay rounding.
    config = get_current_vllm_config().mamba_config
    monkeypatch.setattr(config, "enable_stochastic_rounding", enabled)
    monkeypatch.setattr(config, "stochastic_rounding_philox_rounds", rounds)
    op = _SeedRecordingOp()
    _install(monkeypatch, op, op.gdp_gated_rmsnorm)
    num_groups, num_layers, num_spec = 4, 10, 3
    tokens = num_spec + 1
    trackers = ReferenceTrackers()
    mixers = [
        _mixer(
            num_spec,
            f"model.layers.{i}.gdp_replay_stack",
            trackers,
            False,
            ssm_dtype="float16",
        )
        for i in range(num_layers)
    ]
    _bind(mixers)
    plans = []
    real_plan_step = trackers.plan_step

    def counted(*args, **kwargs):
        plans.append(1)
        return real_plan_step(*args, **kwargs)

    monkeypatch.setattr(trackers, "plan_step", counted)
    previous_seeds: set[int] = set()
    for step in range(6):
        metadatas = [
            _spec_metadata(
                [1 + 2 * g, 2 + 2 * g],
                [tokens, tokens],
                [1, min(step + 1, 2)],
                num_spec,
            )
            for g in range(num_groups)
        ]
        context = {m.prefix: metadatas[i % num_groups] for i, m in enumerate(mixers)}
        with set_forward_context(context, get_current_vllm_config()):
            for i, m in enumerate(mixers):
                m._gdn_metadata = lambda md=metadatas[i % num_groups]: md
            # The model plans ahead of the first in_proj.
            mixers[0].plan_replay_step()
            assert len(plans) == step + 1 and not op.inputs
            for m in mixers:
                projected = _projected(2 * tokens)
                out = torch.zeros(2 * tokens, HEADS, 64, dtype=projected.dtype)
                m._forward_replay(projected, out)
        assert len(plans) == step + 1
        slots = [inputs[0] for inputs in op.inputs]
        cursors = {(tuple(inputs[1]), tuple(inputs[2])) for inputs in op.inputs}
        seeds = [inputs[3] for inputs in op.inputs]
        for i in range(num_layers):
            g = i % num_groups
            assert slots[i] == [1 + 2 * g, 2 + 2 * g]
        assert len(cursors) == 1  # the request's cursors, the same in every group
        assert len(set(seeds)) == num_layers
        assert not set(seeds) & previous_seeds
        previous_seeds = set(seeds)
        op.inputs.clear()
        op.calls.clear()
