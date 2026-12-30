# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The staged MoE overlaps the DP transport (all-gather and reduce-scatter, or
the one-sided all-to-all) with the mixer and the shared experts, without
changing the results."""

from typing import NamedTuple, cast
from unittest.mock import patch

import pytest
import torch

from vllm.config import CUDAGraphMode, get_current_vllm_config
from vllm.distributed.device_communicators.all2all import (
    FlashInferNVLinkOneSidedManager,
)
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe.prepare_finalize import (
    flashinfer_nvlink_one_sided,
    naive_dp_ep,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
    MoEPrepareAndFinalizeNaiveDPEPModular,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
    MoEPrepareAndFinalizeNoDPEPModular,
)
from vllm.models.nemotron_shortcut.nvidia.moe import (
    NemotronShortcutMoE,
    NemotronShortcutMoERunner,
)
from vllm.models.nemotron_shortcut.nvidia.moe import runner as moe_runner
from vllm.models.nemotron_shortcut.nvidia.sdsa.backend import SdsaPagesMetadata
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backend import CommonAttentionMetadata

from ..utils import build as _build
from ..utils import make_config as _config

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA")


class _FakeEPGroup:
    """Two-rank stand-in: gather duplicates rows, reduce-scatter folds them."""

    def __init__(self) -> None:
        self.streams: list[int] = []
        # GPU cycles each transfer holds its stream for.
        self.delay = 2_000_000
        # Where the one-sided transport finds its all-to-all.
        self.device_communicator = self
        self.all2all_manager = _FakeOneSided(self)

    def dispatch(self, x, topk_weights, topk_ids, is_sequence_parallel, extra_tensors):
        assert extra_tensors is None
        self.streams.append(torch.cuda.current_stream().cuda_stream)
        # Slow enough that an unjoined consumer would observe stale data.
        torch.cuda._sleep(self.delay)
        return (
            torch.cat((x, x * 2)),
            torch.cat((topk_weights, topk_weights * 2)),
            torch.cat((topk_ids, topk_ids)),
        )

    def combine_into_output(self, hidden_states, output, is_sequence_parallel):
        self.streams.append(torch.cuda.current_stream().cuda_stream)
        torch.cuda._sleep(self.delay)
        rows = output.shape[0]
        torch.add(hidden_states[:rows], hidden_states[rows:], out=output)
        return output

    def allocate_combine_input(self, shape, dtype, device, is_sequence_parallel):
        return None


class _Received(NamedTuple):
    hidden_states: torch.Tensor
    hidden_states_scale: torch.Tensor | None
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor


class _FakeAlltoAll:
    """FlashInfer's one-sided all-to-all exchanging rows like `_FakeEPGroup`,
    with one combine-input buffer that every forward reuses, as FlashInfer's
    workspace is."""

    def __init__(self, group: _FakeEPGroup) -> None:
        self.group = group
        self.received_shape: torch.Size | None = None
        self.combine_input: torch.Tensor | None = None

    def dispatch(
        self,
        hidden_states,
        topk_ids,
        topk_weights,
        *,
        hidden_states_scale,
        runtime_max_tokens_per_rank,
    ):
        assert hidden_states_scale is None
        x, weights, ids = self.group.dispatch(
            hidden_states, topk_weights, topk_ids, False, None
        )
        self.received_shape = x.shape
        return _Received(x, None, ids, weights)

    def get_combine_input_buffer(self, dtype):
        if self.combine_input is None:
            self.combine_input = torch.empty(
                self.received_shape, dtype=dtype, device="cuda"
            )
        return self.combine_input

    def combine(self, expert_output, *, output):
        return self.group.combine_into_output(expert_output, output, False)


class _FakeOneSided(FlashInferNVLinkOneSidedManager):
    def __init__(self, group: _FakeEPGroup) -> None:
        self.communication = _FakeAlltoAll(group)

    def initialize(self, *args, **kwargs) -> None:
        pass


@pytest.fixture
def group(dist_init, workspace_init, monkeypatch):
    group = _FakeEPGroup()
    monkeypatch.setattr(naive_dp_ep, "get_ep_group", lambda: group)
    monkeypatch.setattr(flashinfer_nvlink_one_sided, "get_ep_group", lambda: group)
    with torch.inference_mode(), set_forward_context(None, get_current_vllm_config()):
        yield group


def _moe(dtype: torch.dtype, one_sided: bool = False) -> NemotronShortcutMoE:
    """A layer on the all-gather/reduce-scatter or the one-sided transport,
    sized so that BF16 may select FlashInfer's experts (the
    `FusedMoEKernel.apply` path)."""
    config = _config(
        hidden_size=256,
        moe_latent_size=128,
        moe_intermediate_size=128,
        moe_shared_expert_intermediate_size=128,
    )
    with set_default_torch_dtype(dtype):
        moe = _build(lambda: NemotronShortcutMoE(config))
    kernel = moe.experts.routed_experts.quant_method.moe_kernel
    kernel.impl.prepare_finalize = (
        flashinfer_nvlink_one_sided.FlashInferNVLinkOneSidedPrepareAndFinalize(
            max_num_tokens=48, top_k=2, num_experts=8, hidden_size=128
        )
        if one_sided
        else MoEPrepareAndFinalizeNaiveDPEPModular()
    )
    return moe


def _forward(moe, routed, shared, group=None):
    """A shortcut block's stages, with a stand-in for the mixer."""
    dispatch = moe.begin_staged(routed)
    if group is not None:
        assert len(group.streams) == (2 if moe.runner.early_experts else 1)
    projection = shared * 0.5
    dispatch = moe.receive_staged(dispatch, (projection,))
    combine = moe.run_staged_experts(dispatch, projection)
    return moe.finish_staged(combine, shared)


def _synchronous(moe, routed, shared, forward=_forward):
    with patch.object(NemotronShortcutMoERunner, "overlaps_transport", False):
        return forward(moe, routed, shared).clone()


def _inputs(moe):
    torch.manual_seed(0)
    # More than 32 tokens: torch.compile cannot trace GateLinear's CuTe-DSL tier
    # below that, which vLLM never traces.
    routed = torch.randn(48, 256, device="cuda", dtype=moe.gate.weight.dtype)
    return routed, torch.randn_like(routed)


def _warm_up(moe, routed, shared):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _forward(moe, routed, shared)
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.parametrize("one_sided", [False, True])
def test_overlaps_only_the_dp_transports_without_dbo(group, one_sided):
    moe = _moe(torch.bfloat16, one_sided)
    runner = moe.experts
    assert runner.overlaps_transport
    runner.enable_dbo = True
    assert not runner.overlaps_transport
    runner.enable_dbo = False
    kernel = runner.routed_experts.quant_method.moe_kernel
    kernel.impl.prepare_finalize = MoEPrepareAndFinalizeNoDPEPModular()
    assert not runner.overlaps_transport


@pytest.mark.parametrize("one_sided", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("compiled", [False, True])
def test_overlap_matches_the_synchronous_transport(group, dtype, compiled, one_sided):
    moe = _moe(dtype, one_sided)
    routed, shared = _inputs(moe)
    forward = torch.compile(_forward, fullgraph=True) if compiled else _forward
    # The same graph: inductor rounds the code around the stages its own way.
    expected = _synchronous(moe, routed, shared, forward)
    compute_stream = torch.cuda.current_stream().cuda_stream
    group.streams.clear()

    actual = forward(moe, routed, shared)

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert len(group.streams) == 2
    assert compute_stream not in group.streams


@pytest.mark.parametrize("one_sided", [False, True])
def test_overlap_after_quantizing_matches_the_synchronous_transport(
    group, one_sided, monkeypatch
):
    """Experts that take quantized inputs quantize on the compute stream and
    send the result from the side stream (BF16 here, which quantizes to
    itself)."""
    monkeypatch.setattr(moe_runner, "_dispatch_quantizes", lambda experts: True)
    moe = _moe(torch.bfloat16, one_sided)
    routed, shared = _inputs(moe)
    expected = _synchronous(moe, routed, shared)
    group.streams.clear()

    actual = _forward(moe, routed, shared)

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert torch.cuda.current_stream().cuda_stream not in group.streams


@pytest.mark.parametrize("one_sided", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("early", [False, True])
def test_full_graph_replays_the_overlap(group, dtype, early, one_sided):
    """One capture of all stages: the experts and the finish join the side
    stream inside it."""
    moe = _moe(dtype, one_sided)
    routed, shared = _inputs(moe)
    _warm_up(moe, routed, shared)
    moe.runner.early_experts = early
    group.streams.clear()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compute = torch.cuda.current_stream().cuda_stream
        output = _forward(moe, routed, shared, group)
    gather, combine = group.streams
    assert gather == combine != compute
    routed.neg_()
    shared.mul_(-0.5)

    graph.replay()

    torch.testing.assert_close(
        output, _synchronous(moe, routed, shared), atol=0, rtol=0
    )


def test_mtp_routing_follows_rejections_on_replay(group):
    moe = _moe(torch.bfloat16)
    logits = torch.randn(304, moe.n_routed_experts, device="cuda", dtype=torch.float32)
    rows = torch.zeros(300, device="cuda", dtype=torch.long)
    moe.draft_prefill = ("draft", rows)
    table = torch.zeros((300, 1), device="cuda", dtype=torch.int32)
    slots = torch.arange(304, device="cuda")
    # The routing reads only the token counts.
    common = cast(CommonAttentionMetadata, None)
    prefill = SdsaPagesMetadata(12, 3, table, slots, common)
    decode = SdsaPagesMetadata(300, 1, table, slots, common)

    def route(x):
        return moe.route_logit_space(x, x, moe.top_k, True)

    weights, ids = route(logits)
    graph = torch.cuda.CUDAGraph()
    with set_forward_context({"draft": prefill}, get_current_vllm_config()):
        route(logits)
        with torch.cuda.graph(graph):
            masked_weights, masked_ids = route(logits)

    # Decode pads 300 requests to 304 rows. No prefill mask may survive.
    decode_graph = torch.cuda.CUDAGraph()
    with (
        set_forward_context({"draft": decode}, get_current_vllm_config()),
        torch.cuda.graph(decode_graph),
    ):
        replay_weights, replay_ids = route(logits)

    # Reject 0, 1, 2 and 0 tokens from four three-token queries.
    rows[:4].copy_(torch.tensor([2, 4, 6, 11], device="cuda"))
    graph.replay()
    unread = torch.ones(304, device="cuda", dtype=torch.bool)
    unread[rows] = False
    assert torch.equal(masked_weights, weights.masked_fill(unread[:, None], 0))
    assert torch.equal(masked_ids, ids.masked_fill(unread[:, None], -1))
    decode_graph.replay()
    assert torch.equal(replay_weights, weights)
    assert torch.equal(replay_ids, ids)


@pytest.mark.parametrize("one_sided", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("full_graph", [False, True])
def test_graph_pieces_join_the_dispatch_before_they_end(
    group, dtype, one_sided, full_graph
):
    """Piecewise capture splits the stages at the mixer's attention op, here
    between the two graphs: the first must join the dispatch it forked, or
    its capture fails. A full graph joins there too with `joins_in_full_graph`
    (DCP's NVFP4 KV compaction)."""
    moe = _moe(dtype, one_sided)
    moe.runner.joins_in_full_graph = full_graph
    routed, shared = _inputs(moe)
    _warm_up(moe, routed, shared)
    pool = torch.cuda.graph_pool_handle()
    before, after = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    mode = CUDAGraphMode.FULL if full_graph else CUDAGraphMode.PIECEWISE
    with set_forward_context(
        None, get_current_vllm_config(), cudagraph_runtime_mode=mode
    ):
        with torch.cuda.graph(before, pool=pool):
            dispatch = moe.begin_staged(routed)
            projection = shared * 0.5
            dispatch = moe.receive_staged(dispatch, (projection,))
        with torch.cuda.graph(after, pool=pool):
            combine = moe.run_staged_experts(dispatch, projection)
            output = moe.finish_staged(combine, shared)
    routed.neg_()
    shared.mul_(-0.5)

    before.replay()
    after.replay()

    torch.testing.assert_close(
        output, _synchronous(moe, routed, shared), atol=0, rtol=0
    )


@pytest.mark.parametrize("one_sided", [False, True])
def test_eager_steps_join_the_dispatch_before_the_mixer(group, one_sided):
    """Outside a full-graph capture (eager steps, including the eager warmup
    before each full-graph capture), the compute stream waits for the side
    stream's dispatch at `receive_staged`, so the two never run concurrently
    with the mixer's attention or GDP op."""
    moe = _moe(torch.bfloat16, one_sided)
    routed, shared = _inputs(moe)
    projection = shared * 0.5
    expected = _synchronous(moe, routed, shared)  # also compiles the kernels
    # Hold the dispatch far longer than the host takes to reach the check.
    group.delay = 400_000_000
    group.streams.clear()
    dispatch = moe.receive_staged(moe.begin_staged(routed), (projection,))
    received = torch.cuda.Event()
    received.record()
    received.synchronize()

    # The dispatch ran on the side stream.
    assert len(group.streams) == 1
    assert torch.cuda.current_stream().cuda_stream not in group.streams
    assert moe.experts._dispatch_done.query()

    combine = moe.run_staged_experts(dispatch, projection)
    output = moe.finish_staged(combine, shared)
    torch.testing.assert_close(output, expected, atol=0, rtol=0)


def test_split_finish_never_returns_its_input(group):
    """With TP 1 the shared output is not reduced, so the split finish must
    copy it: a custom op may not return its input's memory."""
    moe = _moe(torch.bfloat16)
    routed, shared = _inputs(moe)
    dispatch = moe.begin_staged(routed)
    projection = shared * 0.5
    dispatch = moe.receive_staged(dispatch, (projection,))
    combine = moe.run_staged_experts(dispatch, projection)
    shared_output = moe.shared_experts(shared)

    outputs = moe.experts.finish_staged_split(combine, shared, shared_output)

    memory = shared_output.untyped_storage().data_ptr()
    assert all(out.untyped_storage().data_ptr() != memory for out in outputs)
