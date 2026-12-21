# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for EvenMoE-backed L2 token routing.

Run on a single device without a process group: `static` and `dynamic`
replica policies make a local decision, so no EP collective is issued.  The
`lplb` policy does issue one and is covered by the multi-rank CUDA-graph
probe instead.

The important property under test is the accuracy-preserving invariant: EvenMoE
may only change *which physical replica* serves a token, never which logical
expert the router chose.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("evenmoe")

from vllm.distributed.eplb.eplb_communicator import EplbCommunicator  # noqa: E402
from vllm.distributed.eplb.eplb_state import (  # noqa: E402
    EplbLayerState,
    compute_logical_maps,
)
from vllm.distributed.eplb.evenmoe_runtime import (  # noqa: E402
    EvenMoeRoutingRuntime,
    reset_evenmoe_routing,
)

NUM_LAYERS = 4
NUM_LOGICAL = 32
NUM_PHYSICAL = 40  # 8 redundant replicas
EP_SIZE = 4
NUM_TOKENS = 64
TOPK = 4


@pytest.fixture(autouse=True)
def _reset():
    yield
    reset_evenmoe_routing()


def _placement() -> torch.Tensor:
    """A placement where the first 8 logical experts get a second replica."""
    rows = []
    for _ in range(NUM_LAYERS):
        row = list(range(NUM_LOGICAL)) + list(range(NUM_PHYSICAL - NUM_LOGICAL))
        rows.append(row)
    return torch.tensor(rows, dtype=torch.int64)


def _runtime(algorithm: str) -> EvenMoeRoutingRuntime:
    phy2log = _placement()
    log2phy, replica_count = compute_logical_maps(phy2log, NUM_LOGICAL)
    rt = EvenMoeRoutingRuntime(
        algorithm,
        ep_size=EP_SIZE,
        ep_rank=0,
        num_logical_experts=NUM_LOGICAL,
        num_physical_experts=NUM_PHYSICAL,
        physical_to_logical_map=phy2log,
    )
    rt.register_logical_maps(log2phy, replica_count)
    return rt


def _layer_state(rt: EvenMoeRoutingRuntime, layer_id: int = 0) -> EplbLayerState:
    state = EplbLayerState()
    state.set_layer_state(
        layer_id,
        torch.zeros(NUM_LAYERS, NUM_PHYSICAL, dtype=torch.int64),
        rt._logical_to_physical_map,
        rt._logical_replica_count,
    )
    state.should_record_tensor = torch.tensor(1, dtype=torch.int32)
    return state


def test_every_replica_policy_resolves_ids_rather_than_going_silent():
    """A policy that returned nothing here was not falling back gracefully --
    it never ran at all, and the caller silently kept its built-in choice."""
    rt = _runtime("dynamic")
    state = _layer_state(rt)
    torch.manual_seed(0)
    logical = torch.randint(0, NUM_LOGICAL, (NUM_TOKENS, TOPK), dtype=torch.int64)
    shares, ids = rt.resolve_routing(logical, torch.rand(NUM_TOKENS, TOPK), state, None)
    # Every replica policy resolves its own ids now; none hands back a share
    # table for this method to apply.
    assert shares is None
    assert ids is not None and ids.shape == logical.shape


def test_ultraep_fast_refresh_degrades_gracefully_without_a_mover():
    """The refresh makes memory match the placement it solves by moving expert
    weight with `EplbState`'s own staging buffer and P2P communicator. A
    caller that does not supply them has given the policy nothing to move
    weight with, so the fast-refresh path must stay off and leave placement and
    routing working on the slow rearrange cadence alone -- not fail, and not
    half-enable itself."""
    num_local_physical = NUM_PHYSICAL // EP_SIZE
    expert_weights = [
        [torch.zeros(num_local_physical, 8, 8), torch.zeros(num_local_physical, 8, 8)]
        for _ in range(NUM_LAYERS)
    ]

    phy2log = _placement()
    rt = EvenMoeRoutingRuntime(
        "ultraep",
        ep_size=EP_SIZE,
        ep_rank=0,
        num_logical_experts=NUM_LOGICAL,
        num_physical_experts=NUM_PHYSICAL,
        physical_to_logical_map=phy2log,
        expert_weights=expert_weights,
        # expert_buffer / communicator deliberately omitted.
    )
    assert rt._ultraep_expert_weights is None
    assert rt._ultraep_communicator is None
    assert rt._ultraep_refresh_gate is None

    # Routing must still work normally -- the fast-refresh path is purely
    # additive, so its absence must be silent, not a degraded dispatch.
    log2phy, replica_count = compute_logical_maps(phy2log, NUM_LOGICAL)
    rt.register_logical_maps(log2phy, replica_count)
    state = _layer_state(rt)
    torch.manual_seed(0)
    logical = torch.randint(0, NUM_LOGICAL, (NUM_TOKENS, TOPK), dtype=torch.int64)
    shares, ids = rt.resolve_routing(logical, torch.rand(NUM_TOKENS, TOPK), state, None)
    assert shares is None
    assert ids is not None and ids.shape == logical.shape


def test_ultraep_fast_refresh_skips_decode_batches(monkeypatch):
    """UltraEP is a prefill-time algorithm (the paper's own scoping; SGLang's
    reference should_refresh gates the same way, rejecting only its provable
    "decode" stage). A decode batch must return before touching the refresh
    gate's counter or moving any weight."""
    import vllm.distributed.eplb.evenmoe_runtime as evenmoe_runtime

    num_local_physical = NUM_PHYSICAL // EP_SIZE
    expert_weights = [
        [torch.zeros(num_local_physical, 8, 8), torch.zeros(num_local_physical, 8, 8)]
        for _ in range(NUM_LAYERS)
    ]
    phy2log = _placement()
    rt = EvenMoeRoutingRuntime(
        "ultraep",
        ep_size=EP_SIZE,
        ep_rank=0,
        num_logical_experts=NUM_LOGICAL,
        num_physical_experts=NUM_PHYSICAL,
        physical_to_logical_map=phy2log,
        expert_weights=expert_weights,
    )

    # Force the gate open -- pre-existing quota buffers, so a non-decode call
    # would proceed into real collective and weight-move work. A decode-stage
    # call must never reach it: the stub raises if it does.
    def _explode(*args, **kwargs):
        raise AssertionError("must not move weight for a decode-stage batch")

    monkeypatch.setattr(rt, "_commit_placement_weights", _explode)
    rt._ultraep_rank_quota_prefix = torch.zeros(NUM_LAYERS, NUM_LOGICAL, EP_SIZE)
    monkeypatch.setattr(evenmoe_runtime, "_current_stage", lambda: "decode")

    topk_ids = torch.randint(0, NUM_LOGICAL, (NUM_TOKENS, TOPK), dtype=torch.int64)
    rt._ultraep_fast_refresh(0, topk_ids, num_unpadded_tokens=None)


class _RowCommunicator(EplbCommunicator):
    """Posts single rows, as NCCL does: the receiver names the tensors to fill."""

    def __init__(self, weights_by_rank: list[torch.Tensor]) -> None:
        self._weights_by_rank = [w.clone() for w in weights_by_rank]
        self._old = _fixed_master_map([0, 1, 2, 3])
        self.num_executed = 0

    def add_send(self, tensors, dst_rank, expert_id):
        pass

    def add_recv(self, tensors, src_rank, expert_id):
        row = self._old.reshape(EP_SIZE, -1)[src_rank].tolist().index(expert_id)
        for tensor in tensors:
            tensor.copy_(self._weights_by_rank[src_rank][row])

    def execute(self):
        self.num_executed += 1


class _LayerCommunicator(_RowCommunicator):
    """Moves one layer at a time, as NIXL does: rows are looked up in the map it
    was given for the layer, and every rank has to join `execute`."""

    def __init__(self, weights_by_rank: list[torch.Tensor]) -> None:
        super().__init__(weights_by_rank)
        self._old = None

    def set_transfer_context(self, old_indices, layer_idx, recv_rows=None):
        self._old = old_indices

    def execute(self):
        super().execute()
        self._old = None


def _fixed_master_map(replicas: list[int]) -> np.ndarray:
    """Every rank holds its own experts in order, then two replica slots; the
    second one of each rank repeats an expert of the next rank."""
    masters = np.arange(NUM_LOGICAL).reshape(EP_SIZE, -1)
    spare = [
        [expert, int(masters[(rank + 1) % EP_SIZE, 0])]
        for rank, expert in enumerate(replicas)
    ]
    return np.concatenate([masters, np.array(spare)], axis=1).reshape(-1)


@pytest.mark.parametrize("communicator_cls", [_RowCommunicator, _LayerCommunicator])
def test_an_ultraep_refresh_moves_weights_over_any_communicator(communicator_cls):
    """NIXL is the communicator vLLM picks by itself, and it needs what the
    framework's own mover gives it: the layer's map before the first receive, and
    every rank in `execute`, also one with nothing to move. A refresh that posted
    single rows over it failed on the server's first forward."""
    num_local = NUM_PHYSICAL // EP_SIZE
    old = _fixed_master_map([0, 1, 2, 3])
    # Rank 0 gets an expert of rank 1, and rank 1 one of rank 2. Rank 3 neither
    # sends nor receives.
    new = _fixed_master_map([9, 17, 2, 3])

    def _rows(placement: np.ndarray, rank: int) -> torch.Tensor:
        experts = torch.tensor(placement.reshape(EP_SIZE, -1)[rank])
        return experts[:, None].expand(-1, 5).to(torch.float32).contiguous()

    before = [_rows(old, rank) for rank in range(EP_SIZE)]
    for rank in range(EP_SIZE):
        weight = before[rank].clone()
        communicator = communicator_cls(before)
        rt = EvenMoeRoutingRuntime(
            "ultraep",
            ep_size=EP_SIZE,
            ep_rank=rank,
            num_logical_experts=NUM_LOGICAL,
            num_physical_experts=NUM_PHYSICAL,
            physical_to_logical_map=torch.tensor(old)[None],
            expert_weights=[[weight]],
            expert_buffer=[torch.full((num_local, 5), -1.0)],
            communicator=communicator,
        )
        rt._commit_placement_weights(0, old, new)
        assert torch.equal(weight, _rows(new, rank))
        if communicator_cls is _LayerCommunicator:
            assert communicator.num_executed == 1


def test_current_stage_under_dp_ignores_this_ranks_own_decode_shape(monkeypatch):
    """Everything the refresh does past its stage check issues a collective, so
    the check has to reach the same verdict on every EP rank. Under DP it does
    not: a rank with no requests runs `_dummy_run(uniform_decode=True)` and
    looks like a textbook decode to itself while its peers run real prefill.
    Answering "decode" off this rank's own descriptor is what splits the group,
    so the DP-reduced flag wins and a locally-decode-shaped batch still reports
    "mixed" when its peers are not decoding."""
    import vllm.distributed.eplb.evenmoe_runtime as evenmoe_runtime
    from vllm.forward_context import BatchDescriptor

    class _Ctx:
        # Shaped exactly like a decode to this rank, and vLLM's cross-rank
        # reduction says not every rank agrees.
        batch_descriptor = BatchDescriptor(num_tokens=4, num_reqs=4, uniform=True)
        uniform_decode_across_dp = False
        dp_metadata = object()

    monkeypatch.setattr(
        evenmoe_runtime, "is_forward_context_available", lambda: True, raising=False
    )
    monkeypatch.setattr(
        "vllm.forward_context.is_forward_context_available", lambda: True
    )
    monkeypatch.setattr("vllm.forward_context.get_forward_context", lambda: _Ctx())
    assert evenmoe_runtime._current_stage() == "mixed"

    # And when every rank really is decoding, all of them say so together.
    _Ctx.uniform_decode_across_dp = True
    assert evenmoe_runtime._current_stage() == "decode"


def test_current_stage_reads_the_reduced_flag_without_a_descriptor(monkeypatch):
    """FULL graphs are captured with no batch descriptor. A uniform decode graph
    is replayed only on steps every DP rank decodes, and it has to be captured
    with the decode routing it will replay."""
    import vllm.distributed.eplb.evenmoe_runtime as evenmoe_runtime

    class _Ctx:
        batch_descriptor = None
        uniform_decode_across_dp = True
        dp_metadata = object()

    monkeypatch.setattr(
        "vllm.forward_context.is_forward_context_available", lambda: True
    )
    monkeypatch.setattr("vllm.forward_context.get_forward_context", lambda: _Ctx())
    assert evenmoe_runtime._current_stage() == "decode"

    _Ctx.uniform_decode_across_dp = False
    assert evenmoe_runtime._current_stage() is None


def test_dp_token_counts_reads_the_tensor_that_actually_exists():
    """The cross-rank token count is the input that makes every rank agree on
    whether a batch is worth refreshing for, so reading it has to actually
    return it.

    It lives on `DPMetadata.num_tokens_across_dp_cpu`. `set_forward_context`
    accepts an argument called `num_tokens_across_dp`, but does not keep a field
    by that name -- it is consumed into DPMetadata. Asking the context for it
    directly returned None on every rank, which silently routed this check to
    its single-rank fallback everywhere, i.e. produced precisely the per-rank
    disagreement it exists to prevent, while looking like a working fix. The
    assertion that matters here is simply that it is not None."""
    from vllm.distributed.eplb.evenmoe_runtime import _dp_token_counts
    from vllm.forward_context import DPMetadata

    counts = torch.tensor([4096, 0, 0, 0], dtype=torch.int32)

    class _Ctx:
        dp_metadata = DPMetadata(num_tokens_across_dp_cpu=counts)

    import vllm.forward_context as fc

    saved_avail, saved_get = fc.is_forward_context_available, fc.get_forward_context
    try:
        fc.is_forward_context_available = lambda: True
        fc.get_forward_context = lambda: _Ctx()
        got = _dp_token_counts()
        assert got is not None, (
            "_dp_token_counts returned None with DP metadata present -- the "
            "cross-rank check has silently degraded to a per-rank one"
        )
        assert torch.equal(got, counts)
        assert int(got.sum()) == 4096

        # No DP: nothing to read, and the caller's local fallback is correct
        # there because no peer exists to disagree with it.
        class _NoDp:
            dp_metadata = None

        fc.get_forward_context = lambda: _NoDp()
        assert _dp_token_counts() is None
    finally:
        fc.is_forward_context_available = saved_avail
        fc.get_forward_context = saved_get


def test_ultraep_fast_refresh_arms_for_composed_expressions():
    """`VLLM_EVENMOE_L2_ALGORITHM` carries a whole pipeline expression, not a bare
    policy name. UltraEP owns placement in every expression it appears as the
    placement policy of -- `ultraep` and `ultraep+waterfill` alike -- and the
    refresh has to arm for all of them.

    It used to be selected by `algorithm == "ultraep"`, so any composition
    silently disarmed it, and the failure was not graceful: `_snapshot` still
    saw an allocated quota tensor and routed through placement tables no
    refresh had ever written."""
    from vllm.distributed.eplb.evenmoe_runtime import _algorithm_places_with_ultraep

    assert _algorithm_places_with_ultraep("ultraep")
    assert _algorithm_places_with_ultraep("ultraep+waterfill")
    assert not _algorithm_places_with_ultraep("lplb")
    assert not _algorithm_places_with_ultraep("static")
    assert not _algorithm_places_with_ultraep("waterfill")
    # An unparsable expression is not UltraEP's to claim, and must not raise here.
    assert not _algorithm_places_with_ultraep("not-a-policy")


def test_snapshot_ignores_uncommitted_ultraep_tables():
    """Allocating the quota tensor and filling a layer's slice are different
    events: the bootstrap solve does the first for the whole model, a refresh
    does the second one layer at a time. Between them the EvenMoE-side tables
    describe a layout the framework never applied, so routing through them
    sends tokens to slots holding other experts. Until a layer is committed,
    the snapshot must hand back the framework's own candidates instead."""
    num_local_physical = NUM_PHYSICAL // EP_SIZE
    expert_weights = [
        [torch.zeros(num_local_physical, 8, 8), torch.zeros(num_local_physical, 8, 8)]
        for _ in range(NUM_LAYERS)
    ]
    phy2log = _placement()
    rt = EvenMoeRoutingRuntime(
        "ultraep",
        ep_size=EP_SIZE,
        ep_rank=0,
        num_logical_experts=NUM_LOGICAL,
        num_physical_experts=NUM_PHYSICAL,
        physical_to_logical_map=phy2log,
        expert_weights=expert_weights,
    )
    log2phy, replica_count = compute_logical_maps(phy2log, NUM_LOGICAL)
    rt.register_logical_maps(log2phy, replica_count)
    state = _layer_state(rt)

    # Quota allocated whole, as the bootstrap solve leaves it, and deliberately
    # inconsistent with the committed placement -- exactly the state that made
    # the real failure route 90% of tokens to the wrong expert.
    rt._ultraep_rank_quota_prefix = torch.zeros(NUM_LAYERS, NUM_LOGICAL, EP_SIZE)
    rt._ultraep_logical_to_physical = torch.zeros(
        NUM_LAYERS, NUM_LOGICAL, EP_SIZE, dtype=torch.int64
    )
    rt._ultraep_replica_counts = torch.ones(NUM_LAYERS, NUM_LOGICAL, dtype=torch.int64)
    assert rt._ultraep_committed_layers == set()

    snap = rt._snapshot(state, 0)
    assert state.logical_to_physical_map is not None
    # Uncommitted: the framework's candidates, which always agree with
    # physical_to_logical_map.
    assert torch.equal(
        snap.logical_to_physical_candidates,
        state.logical_to_physical_map[:, : rt._max_replicas],
    )

    # Committed: EvenMoE's own tables win, which is the whole point of the branch.
    rt._ultraep_committed_layers.add(0)
    snap = rt._snapshot(state, 0)
    assert torch.equal(
        snap.logical_to_physical_candidates, rt._ultraep_logical_to_physical[0]
    )


def test_synthesized_default_prefers_local_replicas():
    """VLLM keeps no per-rank dispatch table, so the adapter builds one.
    It must prefer a replica this rank owns -- that is the locality SGLang
    gets for free by collapsing its candidate list."""
    from evenmoe.adapters.vllm import nearest_replica_table

    phy2log = _placement()
    log2phy, counts = compute_logical_maps(phy2log, NUM_LOGICAL)
    slots = NUM_PHYSICAL // EP_SIZE

    for ep_rank in range(EP_SIZE):
        table = nearest_replica_table(
            log2phy[0], counts[0], ep_rank=ep_rank, num_local_physical_experts=slots
        )
        assert table.shape == (NUM_LOGICAL,)
        # Chosen slot must really hold that logical expert.
        assert torch.equal(phy2log[0][table], torch.arange(NUM_LOGICAL))
        low, high = ep_rank * slots, (ep_rank + 1) * slots
        for logical in range(NUM_LOGICAL):
            valid = log2phy[0, logical, : counts[0, logical]]
            local = valid[(valid >= low) & (valid < high)]
            if local.numel() > 0:
                assert int(table[logical]) in local.tolist(), (
                    f"expert {logical} has a replica on rank {ep_rank} "
                    "but the default table points elsewhere"
                )


def test_waterfill_is_rejected_unless_the_shared_expert_is_dispatched(monkeypatch):
    """A shared-expert decision needs somewhere to be written back, and on this
    runtime that place exists only when shared-expert fusion is on: without it
    the shared expert is a per-rank replicated MLP that never enters dispatch,
    so there is no destination rank to choose.

    The guard used to live in the id converter, which raised on any decision
    carrying a shared_expert_rank. It now lives at configuration time instead,
    which is the better place -- a pipeline that cannot work is refused before
    the server starts rather than part-way through a forward -- but the
    property being guarded is the same one: never accept the decision and then
    drop it.
    """
    from vllm.distributed.eplb.evenmoe_runtime import l2_inapplicable_reason

    monkeypatch.setenv("VLLM_EVENMOE_L1_ALGORITHM", "ultraep")
    monkeypatch.setenv("VLLM_FUSE_SHARED_EXPERTS", "0")
    import importlib

    import vllm.envs

    importlib.reload(vllm.envs)
    for expr in ("waterfill", "ultraep+waterfill"):
        reason = l2_inapplicable_reason(expr, num_redundant_experts=16)
        assert reason is not None, f"{expr} must be refused without fusion"
        assert "shared expert" in reason

    # ultraep alone routes nothing shared and is unaffected either way.
    assert l2_inapplicable_reason("ultraep", num_redundant_experts=16) is None

    monkeypatch.setenv("VLLM_FUSE_SHARED_EXPERTS", "1")
    importlib.reload(vllm.envs)
    for expr in ("waterfill", "ultraep+waterfill"):
        assert l2_inapplicable_reason(expr, num_redundant_experts=16) is None


def test_layout_preconditions_are_checked_once_the_geometry_is_known(monkeypatch):
    """The rank-local redundancy of ultraep needs the EP group, the logical
    experts and the redundant experts to split evenly across ranks. The policy
    states the precondition in its own words; this side only supplies the
    geometry it knows, and a value it does not know yet (None) skips that check
    rather than failing it, so an early answer is less complete but never wrong.
    """
    from vllm.distributed.eplb.evenmoe_runtime import l2_inapplicable_reason

    monkeypatch.setenv("VLLM_EVENMOE_L1_ALGORITHM", "ultraep")
    assert (
        l2_inapplicable_reason("ultraep", 16, ep_size=16, num_logical_experts=256)
        is None
    )
    # Geometry unknown: not refused on its account.
    assert l2_inapplicable_reason("ultraep", 16) is None

    reason = l2_inapplicable_reason("ultraep", 5, ep_size=16)
    assert reason is not None and "redundant experts" in reason
    reason = l2_inapplicable_reason("ultraep", 16, ep_size=16, num_logical_experts=250)
    assert reason is not None and "logical experts" in reason
    assert l2_inapplicable_reason("ultraep", 16, ep_size=1) is not None

    # A pipeline without a layout precondition is indifferent to the geometry.
    assert (
        l2_inapplicable_reason("lplb", 5, ep_size=16, num_logical_experts=250) is None
    )


def test_config_supplies_its_own_geometry_to_the_layout_check(monkeypatch):
    """The EP group spans TP x PCP x DP, known from the configuration alone,
    so a redundancy that cannot split across the ranks is refused before any
    model exists; the logical expert count joins the check once the model
    supplies it through compute_eplb_num_redundant_experts."""
    from vllm.config.parallel import EPLBConfig, ParallelConfig

    monkeypatch.setenv("VLLM_EVENMOE_L1_ALGORITHM", "ultraep")
    uneven = ParallelConfig(
        data_parallel_size=4,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(l2_algorithm="ultraep", num_redundant_experts=6),
    )
    assert uneven.eplb_config.l2_algorithm == ""

    even = ParallelConfig(
        data_parallel_size=4,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(l2_algorithm="ultraep", num_redundant_experts=8),
    )
    assert even.eplb_config.l2_algorithm == "ultraep"

    # 258 logical experts on 4 ranks: the minimum redundancy that makes the
    # physical count divisible is 2, which does not itself split across the
    # ranks (nor does 258), so the deferred decision switches ultraep off.
    deferred = ParallelConfig(
        data_parallel_size=4,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(l2_algorithm="ultraep"),
    )
    deferred.compute_eplb_num_redundant_experts(num_logical_experts=258)
    assert deferred.eplb_config.num_redundant_experts == 2
    assert deferred.eplb_config.l2_algorithm == ""


def test_pipeline_that_requires_a_placement_policy_needs_it_selected(monkeypatch):
    """The router of ultraep works from the quota its own planner publishes, so
    the pipeline names the planner it requires. vLLM selects L1 separately, and
    a mismatch is refused in the open rather than left to degrade silently into
    the built-in replica choice. A pipeline that requires no particular planner
    is indifferent to the selection."""
    from vllm.distributed.eplb.evenmoe_runtime import l2_inapplicable_reason

    monkeypatch.delenv("VLLM_EVENMOE_L1_ALGORITHM", raising=False)
    reason = l2_inapplicable_reason("ultraep", 16)
    assert reason is not None and "placement policy" in reason

    monkeypatch.setenv("VLLM_EVENMOE_L1_ALGORITHM", "deepseek")
    assert l2_inapplicable_reason("ultraep+waterfill", 16) is not None

    monkeypatch.setenv("VLLM_EVENMOE_L1_ALGORITHM", "ultraep")
    assert l2_inapplicable_reason("ultraep", 16) is None

    monkeypatch.delenv("VLLM_EVENMOE_L1_ALGORITHM", raising=False)
    assert l2_inapplicable_reason("lplb", 16) is None


def test_l2_applicability_is_decided_on_the_config_the_run_uses(monkeypatch):
    """Only ParallelConfig may disable L2, because only it is certainly used.

    EPLBConfig defaults l2_algorithm from the environment, so the instance
    EngineArgs builds from the field default carries an algorithm while its
    redundancy is still zero. Deciding applicability there announced a disable
    that never applied to the run -- once per engine core, in the same log that
    the workers were filling with "L2 routing enabled". The decision belongs on
    the object that ends up in the running config.
    """
    from vllm.config.parallel import EPLBConfig, ParallelConfig

    monkeypatch.setenv("VLLM_EVENMOE_L1_ALGORITHM", "ultraep")
    monkeypatch.setenv("VLLM_EVENMOE_L2_ALGORITHM", "ultraep")

    # The default instance takes the algorithm from the environment and leaves
    # it alone: its zero redundancy is a default, not a deployment.
    assert EPLBConfig().l2_algorithm == "ultraep"

    # The assembled config of a run that enables EPLB decides. Redundancy
    # is explicitly zero here, so ultraep -- which only has replicas to choose
    # between when there are redundant experts -- is switched off.
    assembled = ParallelConfig(
        data_parallel_size=2,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(l2_algorithm="ultraep", num_redundant_experts=0),
    )
    assert assembled.eplb_config.l2_algorithm == ""

    # Left at the default, the redundancy is only resolved once the model's
    # expert count is known, so the decision waits for that resolution rather
    # than reading None as zero.
    deferred = ParallelConfig(
        data_parallel_size=2,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(l2_algorithm="ultraep"),
    )
    assert deferred.eplb_config.l2_algorithm == "ultraep"
    deferred.compute_eplb_num_redundant_experts(num_logical_experts=256)
    assert deferred.eplb_config.num_redundant_experts == 0
    assert deferred.eplb_config.l2_algorithm == ""

    # A config that does not enable EPLB has no routing boundary for L2 to sit
    # in and is left alone, silently: this is also what a throwaway instance
    # built from the field defaults looks like, and it must not announce a
    # disable that never applied to any run.
    idle = ParallelConfig(eplb_config=EPLBConfig(l2_algorithm="ultraep"))
    assert idle.eplb_config.l2_algorithm == "ultraep"


def test_l2_applicability_waits_for_the_placement_plan(monkeypatch, tmp_path):
    """An `initial_placement` plan sets the redundancy, so reading it settles
    whether an L2 policy has replicas to choose between."""
    from vllm.config.parallel import EPLBConfig, ParallelConfig

    monkeypatch.setenv("VLLM_EVENMOE_L1_ALGORITHM", "ultraep")
    plan = tmp_path / "plan.npz"
    np.savez(plan, phys2log=np.arange(256)[None], layer_ids=[0], world_size=2)
    config = ParallelConfig(
        data_parallel_size=2,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(initial_placement=str(plan), l2_algorithm="ultraep"),
    )
    assert config.eplb_config.l2_algorithm == "ultraep"
    config.compute_eplb_num_redundant_experts(num_logical_experts=256)
    assert config.eplb_config.num_redundant_experts == 0
    assert config.eplb_config.l2_algorithm == ""


def _resolved_l2(algorithm: str, rebalance: bool = True, **topology) -> str:
    """The L2 expression a run with two redundant experts ends up with."""
    from vllm.config.parallel import EPLBConfig, ParallelConfig

    config = ParallelConfig(
        **topology,
        distributed_executor_backend="mp",
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(
            l2_algorithm=algorithm, num_redundant_experts=2, rebalance=rebalance
        ),
    )
    return config.eplb_config.l2_algorithm


@pytest.mark.parametrize("algorithm", ["static", "ultraep", "lplb+waterfill"])
def test_per_rank_choices_need_token_dispatch(monkeypatch, algorithm):
    """An EP group of TP ranks alone dispatches no tokens: every rank computes
    all of them and the outputs are summed. Ranks that pick different replicas
    for a token then drop or double an expert's contribution, so only a policy
    whose ranks agree may run there."""
    l1_algorithm = "ultraep" if algorithm == "ultraep" else "auto"
    monkeypatch.setenv("VLLM_EVENMOE_L1_ALGORITHM", l1_algorithm)
    monkeypatch.setenv("VLLM_FUSE_SHARED_EXPERTS", "1")

    assert _resolved_l2(algorithm, data_parallel_size=2) == algorithm
    assert _resolved_l2(algorithm, tensor_parallel_size=2) == ""
    # Every rank solves lplb from the same EP-wide load.
    assert _resolved_l2("lplb", tensor_parallel_size=2) == "lplb"


@pytest.mark.parametrize("dispatches_tokens", [True, False])
def test_shared_expert_is_fused_only_with_token_dispatch(
    monkeypatch, dispatches_tokens
):
    """Fusion puts the shared expert in a slot of every rank. Where each rank
    computes all tokens and the outputs are summed, that would count it once
    per rank, so the replicated MLP stays."""
    from vllm.model_executor.layers.fused_moe.shared_expert_fusion import (
        maybe_build_shared_expert_fusion,
    )

    monkeypatch.setenv("VLLM_FUSE_SHARED_EXPERTS", "1")
    fusion = maybe_build_shared_expert_fusion(
        n_shared_experts=1,
        num_physical_experts=NUM_PHYSICAL,
        ep_size=EP_SIZE,
        ep_rank=0,
        dispatches_tokens=dispatches_tokens,
        is_act_and_mul=True,
        shared_expert_weight=1.0,
    )
    assert (fusion is not None) == dispatches_tokens


def test_a_held_placement_has_no_ultraep_plan_to_route_by(monkeypatch):
    """`ultraep` routes by the quota its planner publishes with every placement
    it plans while serving. rebalance=False plans none, while `lplb` only needs
    the replicas to be there."""
    monkeypatch.setenv("VLLM_EVENMOE_L1_ALGORITHM", "ultraep")
    assert _resolved_l2("ultraep", data_parallel_size=2) == "ultraep"
    assert _resolved_l2("ultraep", rebalance=False, data_parallel_size=2) == ""

    monkeypatch.setenv("VLLM_EVENMOE_L1_ALGORITHM", "auto")
    assert _resolved_l2("lplb", rebalance=False, data_parallel_size=2) == "lplb"


def test_placement_commit_refreshes_policy_state():
    """A committed rearrangement must be observable without re-registration:
    vLLM updates its maps in place, and the runtime holds those tensors."""
    rt = _runtime("dynamic")
    rt.on_placement_committed()  # must not raise
    # Simulate vLLM committing a new placement in place.
    rt.physical_to_logical_map[0, NUM_LOGICAL:] = torch.arange(
        NUM_PHYSICAL - NUM_LOGICAL, dtype=torch.int64
    ).flip(0)
    new_log2phy, new_counts = compute_logical_maps(
        rt.physical_to_logical_map, NUM_LOGICAL
    )
    rt._logical_to_physical_map.copy_(new_log2phy)
    rt._logical_replica_count.copy_(new_counts)
    rt.on_placement_committed()

    state = _layer_state(rt)
    torch.manual_seed(0)
    logical = torch.randint(0, NUM_LOGICAL, (NUM_TOKENS, TOPK), dtype=torch.int64)
    # The snapshot handed to EvenMoE must reflect the committed maps, not the ones
    # captured at registration.
    snapshot = rt._snapshot(state, 0)
    assert torch.equal(
        snapshot.logical_to_physical_candidates, rt._logical_to_physical_map[0]
    )
    shares, ids = rt.resolve_routing(logical, torch.rand(NUM_TOKENS, TOPK), state, None)
    assert (shares is None) != (ids is None)


def test_cached_local_candidates_are_rewritten_in_place_on_commit():
    """The collapsed candidates are cached per layer, and a decode graph captured
    after the cache was filled holds their addresses. A commit must write the
    new placement into that storage rather than drop it, or every replay keeps
    reading tensors built for the placement the graph was captured with."""
    from evenmoe.adapters.vllm import collapse_candidates_to_local

    rt = _runtime("static")
    assert rt.requires_rank_dispatch_map
    state = _layer_state(rt)
    before = rt._snapshot(state, 0)
    cached = (
        before.logical_to_physical_candidates,
        before.logical_to_physical_count,
    )
    old_candidates = cached[0].clone()

    # Move logical expert 0's only rank-0 copy to rank 3, as a rearrangement
    # would, and commit the new maps in place the way vLLM does.
    rt.physical_to_logical_map[0, 0] = 7
    rt.physical_to_logical_map[0, NUM_PHYSICAL - 1] = 0
    new_log2phy, new_counts = compute_logical_maps(
        rt.physical_to_logical_map, NUM_LOGICAL
    )
    rt._logical_to_physical_map.copy_(new_log2phy)
    rt._logical_replica_count.copy_(new_counts)
    rt.on_placement_committed()

    after = rt._snapshot(state, 0)
    assert after.logical_to_physical_candidates.data_ptr() == cached[0].data_ptr()
    assert after.logical_to_physical_count.data_ptr() == cached[1].data_ptr()
    expected_candidates, expected_counts = collapse_candidates_to_local(
        rt._logical_to_physical_map[0][:, : rt._max_replicas],
        rt._logical_replica_count[0],
        ep_rank=0,
        num_local_physical_experts=NUM_PHYSICAL // EP_SIZE,
    )
    assert torch.equal(after.logical_to_physical_candidates, expected_candidates)
    assert torch.equal(after.logical_to_physical_count, expected_counts)
    assert not torch.equal(after.logical_to_physical_candidates, old_candidates)


def test_an_ultraep_refresh_rewrites_cached_local_candidates_in_place(monkeypatch):
    """An UltraEP refresh commits one layer outside the rearrangement path. A
    decode graph captured after the cache was filled holds its addresses, so the
    refresh must rewrite the cache in place too, not drop it."""
    from evenmoe.adapters.vllm import collapse_candidates_to_local

    rt = _runtime("static")
    state = _layer_state(rt)
    rt._snapshot(state, 0)
    _, cached_candidates, cached_counts = rt._collapsed_candidates[0]
    addresses = (cached_candidates.data_ptr(), cached_counts.data_ptr())

    # Stage a solved plan for layer 0 the way the lagged refresh does, and land
    # it without moving any weight.
    width = rt._logical_to_physical_map.shape[-1]
    rt._ultraep_logical_to_physical = torch.full(
        (NUM_LAYERS, NUM_LOGICAL, width), -1, dtype=torch.int64
    )
    rt._ultraep_replica_counts = torch.zeros(NUM_LAYERS, NUM_LOGICAL, dtype=torch.int64)
    rt._ultraep_rank_quota_prefix = torch.zeros(NUM_LAYERS, NUM_LOGICAL, EP_SIZE)
    live = rt.physical_to_logical_map[0].clone()

    class _Event:
        def synchronize(self):
            pass

    rt._ultraep_pending[0] = (
        live,
        rt._logical_to_physical_map[0].clone(),
        rt._logical_replica_count[0].clone(),
        torch.zeros(NUM_LOGICAL, EP_SIZE),
        torch.stack((live, live)),
        _Event(),
    )
    monkeypatch.setattr(rt, "_timed_commit", lambda *args: None)
    rt._ultraep_apply_pending(0)

    _, after_candidates, after_counts = rt._collapsed_candidates[0]
    assert (after_candidates.data_ptr(), after_counts.data_ptr()) == addresses
    expected_candidates, expected_counts = collapse_candidates_to_local(
        rt._logical_to_physical_map[0][:, : rt._max_replicas],
        rt._logical_replica_count[0],
        ep_rank=0,
        num_local_physical_experts=NUM_PHYSICAL // EP_SIZE,
    )
    assert torch.equal(after_candidates, expected_candidates)
    assert torch.equal(after_counts, expected_counts)


def test_the_nearest_replica_table_is_rewritten_in_place_on_commit():
    """A decode graph captured with replica routing reads this table by address.
    Allocating a new one on each commit freed the storage the graph was
    captured against, so the first replay after a real rearrangement read
    freed memory."""
    from evenmoe.adapters.vllm import nearest_replica_table

    rt = _runtime("static")
    table = rt._default_replicas
    assert table is not None
    old_table = table.clone()

    rt.physical_to_logical_map[0, 0] = 7
    rt.physical_to_logical_map[0, NUM_PHYSICAL - 1] = 0
    new_log2phy, new_counts = compute_logical_maps(
        rt.physical_to_logical_map, NUM_LOGICAL
    )
    rt._logical_to_physical_map.copy_(new_log2phy)
    rt._logical_replica_count.copy_(new_counts)
    rt.on_placement_committed()

    assert rt._default_replicas.data_ptr() == table.data_ptr()
    expected = nearest_replica_table(
        rt._logical_to_physical_map[0],
        rt._logical_replica_count[0],
        ep_rank=0,
        num_local_physical_experts=NUM_PHYSICAL // EP_SIZE,
        ep_size=EP_SIZE,
    )
    assert rt._default_replicas is not None
    assert torch.equal(rt._default_replicas[0], expected.to(table.dtype))
    assert not torch.equal(rt._default_replicas, old_table)


def test_fresh_counts_do_not_wait_for_the_lagged_count(monkeypatch):
    """The readiness flag guards the previous step's count, which fresh counts
    never read. Waiting on it left every rank routing natively until its own
    first real step: decode graphs captured before then never contained the
    policy, and the first rank to serve a request issued the per-layer count
    collective while its idle DP peers did not."""
    from vllm.distributed import parallel_state
    from vllm.distributed.eplb import evenmoe_runtime

    class _Issued(Exception):
        pass

    class _Group:
        def all_reduce(self, tensor):
            raise _Issued

    monkeypatch.setattr(parallel_state, "get_ep_group", lambda: _Group())
    # The count kernel is Triton; these tensors live on the CPU.
    monkeypatch.setattr(evenmoe_runtime, "_count_logical_into", lambda ids, out: None)
    torch.manual_seed(0)
    logical = torch.randint(0, NUM_LOGICAL, (NUM_TOKENS, TOPK), dtype=torch.int64)
    weights = torch.rand(NUM_TOKENS, TOPK)

    monkeypatch.setenv("EVENMOE_FRESH_COUNTS", "1")
    rt = _runtime("lplb")
    assert rt.consumes_global_logical_count and not rt._logical_count_ready
    with pytest.raises(_Issued):
        rt.resolve_routing(logical, weights, _layer_state(rt), None)

    # The lagged count still waits: before the first finalize there is
    # nothing to read, and no collective is issued.
    monkeypatch.setenv("EVENMOE_FRESH_COUNTS", "0")
    rt = _runtime("lplb")
    rt.resolve_routing(logical, weights, _layer_state(rt), None)


def test_capabilities_gate_the_work_the_framework_does():
    """EvenMoE declares what the framework must prepare; Glue must honour it
    instead of doing every lifecycle step for every policy."""
    dyn = _runtime("dynamic")
    # dynamic keeps no placement-derived state and needs no dispatch table.
    assert dyn.requires_post_topk_routing
    assert not dyn.requires_placement_state
    assert not dyn.requires_rank_dispatch_map
    assert dyn._default_replicas is None, (
        "the rank dispatch table was built for a policy that never reads it"
    )

    st = _runtime("static")
    assert st.requires_rank_dispatch_map
    assert st._default_replicas is not None


def test_replica_routing_sees_every_replica_not_just_the_local_one():
    """A replica-routing policy must be shown the whole candidate list.

    Narrowing each expert to its local replica is what a rank-dispatch policy
    asks for; handing the same view to LPLB decides in advance the very thing
    LPLB is there to decide, and on a rank that holds a copy of everything it
    sees it removes the redundancy entirely, so the LP is skipped. It also
    keeps the returned shares indexable by vLLM's own map, since
    `replica_shares` passes on the probabilities without the candidates.
    """
    rt = _runtime("lplb")
    assert not rt.requires_rank_dispatch_map
    snapshot = rt._snapshot(_layer_state(rt), 0)
    assert torch.equal(
        snapshot.logical_to_physical_candidates, rt._logical_to_physical_map[0]
    ), "LPLB was handed a narrowed candidate list"
    assert torch.equal(snapshot.logical_to_physical_count, rt._logical_replica_count[0])
    # The first 8 logical experts are replicated by _placement(); the choice
    # between their copies is exactly what the policy has to solve.
    assert int(snapshot.logical_to_physical_count[0]) == 2

    # `static` is the policy the collapse exists for, and it still gets it.
    st = _runtime("static")
    assert st.requires_rank_dispatch_map
    st_snapshot = st._snapshot(_layer_state(st), 0)
    assert int(st_snapshot.logical_to_physical_count[0]) == 1


def test_a_routing_policy_picks_replicas_before_megamoe_staging(monkeypatch):
    """MegaMoE picks replicas itself while it stages its inputs, by a hash. A
    routing policy has to pick them first, and staging must then leave the
    physical ids it is handed alone."""
    from vllm.model_executor.layers.fused_moe import deep_gemm_mega_moe
    from vllm.model_executor.layers.fused_moe.router import base_router

    experts = deep_gemm_mega_moe.DeepGemmMegaMoEExperts.__new__(
        deep_gemm_mega_moe.DeepGemmMegaMoEExperts
    )
    torch.nn.Module.__init__(experts)
    experts.prefix = "model.layers.3.mlp.experts"
    experts.max_num_tokens = 4
    experts.num_shared_experts = 0
    experts.shared_spec = None
    experts.weight_format = deep_gemm_mega_moe.MEGA_MOE_MXFP4
    experts.capture_fn = None
    experts._kernel_kwargs = {}
    experts._block_m_from_mean_tokens = False
    experts.eplb_state = SimpleNamespace(
        logical_to_physical_map=torch.empty(1),
        logical_replica_count=torch.empty(1),
        expert_load_view=torch.empty(1),
        should_record_tensor=torch.empty(1),
        num_unpadded_tokens_tensors=[torch.tensor(2)],
    )
    monkeypatch.setattr(experts, "_synchronize_first_launch", lambda: None)
    monkeypatch.setattr(
        experts,
        "get_symm_buffer",
        lambda: SimpleNamespace(
            x=torch.empty(4, 8),
            x_sf=torch.empty(4, 1),
            topk_idx=torch.empty(4, 2),
            topk_weights=torch.empty(4, 2),
        ),
    )
    monkeypatch.setattr("vllm.utils.deep_gemm._import_deep_gemm", SimpleNamespace)

    physical_ids = torch.tensor([[5, 6], [7, 4]])
    monkeypatch.setattr(
        "vllm.distributed.eplb.evenmoe_runtime.get_evenmoe_routing", object
    )
    monkeypatch.setattr(
        base_router,
        "eplb_map_to_physical_and_record",
        lambda topk_ids, **kwargs: physical_ids,
    )
    staged = {}

    class StagingReached(Exception):
        pass

    def stage(hidden_states, topk_weights, topk_ids, *args, eplb_state, **kwargs):
        staged.update(topk_ids=topk_ids, eplb_state=eplb_state)
        raise StagingReached

    monkeypatch.setattr(deep_gemm_mega_moe, "prepare_megamoe_inputs", stage)
    with pytest.raises(StagingReached):
        experts(torch.empty(2, 8), torch.empty(2, 2), torch.tensor([[1, 2], [3, 0]]))
    assert staged["topk_ids"] is physical_ids
    assert staged["eplb_state"] is None


def test_ultraep_quota_and_candidates_reach_the_snapshot_only_when_set():
    """The per-layer quota table and candidate table UltraEP's L1 solve
    produces have to reach L2 routing through the snapshot *together*, or the
    quota's replica columns get read against vLLM's own candidates -- rebuilt
    independently from physical_to_logical_map, not guaranteed to share EvenMoE's
    width or column ordering -- rather than the table EvenMoE solved it against.
    """
    rt = _runtime("ultraep")
    state = _layer_state(rt)

    # Before any L1 solve has run, there is nothing to thread through, and
    # the snapshot falls back to vLLM's own candidates untouched.
    baseline = rt._snapshot(state, 0)
    assert baseline.metadata.get("rank_quota_prefix") is None
    assert torch.equal(
        baseline.logical_to_physical_candidates, rt._logical_to_physical_map[0]
    )

    # A refresh stashes the whole per-layer tensors and commits the layer it
    # wrote; _snapshot() must slice each by the layer actually being routed,
    # and must prefer EvenMoE's own candidate table over vLLM's for those layers.
    #
    # Committing is a separate step from stashing on purpose: the bootstrap
    # solve allocates these tensors for the whole model before any refresh has
    # written a layer, and what it leaves in them describes a placement the
    # framework never applied. Routing through that sends tokens to slots
    # holding other experts, so an uncommitted layer falls back instead --
    # covered by test_snapshot_ignores_uncommitted_ultraep_tables.
    quota = torch.arange(NUM_LAYERS * 3 * 5, dtype=torch.int32).reshape(
        NUM_LAYERS, 3, 5
    )
    candidates = (
        torch.arange(NUM_LAYERS * 3 * 5, dtype=torch.int64).reshape(NUM_LAYERS, 3, 5)
        + 1000
    )
    counts = torch.full((NUM_LAYERS, 3), 2, dtype=torch.int64)
    rt._ultraep_rank_quota_prefix = quota
    rt._ultraep_logical_to_physical = candidates
    rt._ultraep_replica_counts = counts
    rt._ultraep_committed_layers = set(range(NUM_LAYERS))
    for layer_id in range(NUM_LAYERS):
        snapshot = rt._snapshot(state, layer_id)
        assert torch.equal(snapshot.metadata["rank_quota_prefix"], quota[layer_id])
        assert torch.equal(
            snapshot.logical_to_physical_candidates, candidates[layer_id]
        )
        assert torch.equal(snapshot.logical_to_physical_count, counts[layer_id])


def test_commit_is_skipped_for_policies_without_placement_state(monkeypatch):
    rt = _runtime("dynamic")
    calls = []
    monkeypatch.setattr(rt, "_commit_layers", lambda ids: calls.append(list(ids)))
    rt.on_placement_committed([0, 1])
    rt.announce_initial_placement()
    assert calls == [], "dynamic does not keep placement state; nothing to refresh"


def test_only_changed_layers_are_refreshed(monkeypatch):
    """Refreshing an untouched layer is pure stall: a shape-changing rebuild
    costs a JIT build plus warmup per layer."""
    rt = _runtime("static")  # any policy; we intercept the EvenMoE call
    seen = []
    monkeypatch.setattr(rt, "requires_placement_state", True)
    monkeypatch.setattr(rt, "_commit_layers", lambda ids: seen.append(list(ids)))

    rt.on_placement_committed([1, 3])
    assert seen == [[1, 3]]

    seen.clear()
    rt.on_placement_committed([])
    assert seen == [], "an empty change set must not touch any layer"

    seen.clear()
    rt.on_placement_committed(None)  # unknown -> conservative full refresh
    assert seen == [list(range(NUM_LAYERS))]


def test_graphs_plus_rearranging_placement_state_is_refused(monkeypatch):
    """LPLB replaces its solver tensors when a committed placement changes
    their layout, and a captured CUDA graph cannot follow that -- replay reads
    freed memory, observed as Xid 43 on two devices. It is intermittent (it
    needs a rearrangement that actually changes the layout), so it has to be
    refused up front rather than left to surface in a long serving run."""
    import sys
    import types

    from vllm.distributed.eplb import evenmoe_runtime

    class _Mode:
        name = "FULL_AND_PIECEWISE"

    class _Compilation:
        cudagraph_mode = _Mode()

    class _Cfg:
        compilation_config = _Compilation()

    stub = types.ModuleType("vllm.config")
    monkeypatch.setattr(stub, "get_current_vllm_config", lambda: _Cfg(), raising=False)
    monkeypatch.setitem(sys.modules, "vllm.config", stub)

    with pytest.raises(ValueError, match="freed memory|Xid 43"):
        evenmoe_runtime._reject_graphs_with_rearranging_placement_state(rearranges=True)

    # Pinned placement is the supported combination and must stay allowed --
    # that is how the reported LPLB numbers were measured.
    evenmoe_runtime._reject_graphs_with_rearranging_placement_state(rearranges=False)

    _Mode.name = "NONE"  # eager is the other escape
    evenmoe_runtime._reject_graphs_with_rearranging_placement_state(rearranges=True)


def test_initial_placement_is_announced():
    """The contract is 'after initial weight loading AND after each commit';
    skipping the first half leaves the policy to build state lazily inside the
    first forward, from whatever placement that forward happens to see."""
    rt = _runtime("static")
    seen = []
    rt.requires_placement_state = True
    rt._commit_layers = lambda ids: seen.append(list(ids))
    rt.announce_initial_placement()
    assert seen == [list(range(NUM_LAYERS))]


def _runtime_with_redundancy(num_redundant: int) -> EvenMoeRoutingRuntime:
    """A runtime whose only interesting property is whether experts repeat."""
    num_physical = NUM_LOGICAL + num_redundant
    phy2log = torch.stack(
        [torch.arange(num_physical) % NUM_LOGICAL for _ in range(NUM_LAYERS)]
    )
    return EvenMoeRoutingRuntime(
        "lplb",
        ep_size=EP_SIZE,
        ep_rank=0,
        num_logical_experts=NUM_LOGICAL,
        num_physical_experts=num_physical,
        physical_to_logical_map=phy2log,
    )


@pytest.mark.parametrize("num_redundant, allocated", [(0, False), (8, True)])
def test_count_buffers_exist_only_where_a_policy_consumes_them(
    num_redundant, allocated, monkeypatch
):
    """An LP with nothing to split must not cost a collective every step.

    Without redundant experts every logical expert holds exactly one replica,
    so LPLB returns identity dispatch and never reads the count. These buffers
    are what make vLLM run a per-layer count kernel and one EP all-reduce per
    step to produce it -- work whose result is then discarded.
    """
    monkeypatch.delenv("EVENMOE_KEEP_ZERO_REDUNDANCY_COUNTS", raising=False)
    rt = _runtime_with_redundancy(num_redundant)
    assert (rt._logical_count_local is not None) is allocated
    assert (rt._logical_count_global is not None) is allocated


def test_the_zero_redundancy_override_restores_the_buffers(monkeypatch):
    """The override exists so the skipped work has a measured size rather than
    only an argued one; a benchmark that cannot restore the old path cannot
    report what removing it bought."""
    monkeypatch.setenv("EVENMOE_KEEP_ZERO_REDUNDANCY_COUNTS", "1")
    rt = _runtime_with_redundancy(0)
    assert rt._logical_count_local is not None
    assert rt._logical_count_global is not None


def test_finalize_step_counts_is_inert_without_buffers(monkeypatch):
    """It must not reach for the EP group when there is nothing to reduce.

    These tests run with no distributed init, so an unguarded get_ep_group()
    would raise -- which is exactly the assertion.
    """
    monkeypatch.delenv("EVENMOE_KEEP_ZERO_REDUNDANCY_COUNTS", raising=False)
    _runtime_with_redundancy(0).finalize_step_counts()


def _sized_runtime(algorithm: str, num_redundant: int = 8) -> EvenMoeRoutingRuntime:
    num_physical = NUM_LOGICAL + num_redundant
    phy2log = torch.stack(
        [torch.arange(num_physical) % NUM_LOGICAL for _ in range(NUM_LAYERS)]
    )
    return EvenMoeRoutingRuntime(
        algorithm,
        ep_size=EP_SIZE,
        ep_rank=0,
        num_logical_experts=NUM_LOGICAL,
        num_physical_experts=num_physical,
        physical_to_logical_map=phy2log,
    )


@pytest.mark.parametrize(
    "algorithm, consumes",
    [("lplb", True), ("static", False), ("dynamic", False), ("ultraep", False)],
)
def test_only_policies_that_read_the_load_pay_for_gathering_it(algorithm, consumes):
    """The count machinery follows what the policy declares, not "has a
    post-TopK policy".

    A replica policy can route from placement alone. Keying the count on
    requires_post_topk_routing charged every such policy a per-layer kernel and
    one collective per step for a number it never reads.
    """
    rt = _sized_runtime(algorithm)
    assert rt.consumes_global_logical_count is consumes
    assert (rt._logical_count_local is not None) is consumes


def test_the_runtime_reports_what_the_framework_must_respect():
    """Concurrency and graph stability are declared, not inferred from LPLB.

    Both guards used to key off properties LPLB happens to have, which barred
    combinations that were never at risk of the fault being guarded against.
    """
    st = _sized_runtime("static")
    assert st.supports_concurrent_microbatches is True
    assert st.graph_stability == "stable"

    lp = _sized_runtime("lplb")
    assert lp.supports_concurrent_microbatches is False
    assert lp.graph_stability == "realloc_on_placement_change"

    # ultraep caches a per-layer state dict on every route_tokens() call, and
    # the quota tensor it caches is a fresh allocation each L1 replan rather
    # than an in-place update -- the same hazard LPLB's solver state has.
    ultraep_rt = _sized_runtime("ultraep")
    assert ultraep_rt.supports_concurrent_microbatches is False
    assert ultraep_rt.graph_stability == "realloc_on_placement_change"


def test_placement_and_routing_share_one_balancer():
    """An engine gets one balancer serving both layers.

    Two instances cannot see each other, which rules out any placement decision
    that depends on what routing observed.
    """
    from vllm.distributed.eplb.evenmoe_runtime import (
        get_evenmoe_integration,
        reset_evenmoe_routing,
    )

    reset_evenmoe_routing()
    try:
        integration = get_evenmoe_integration()
        integration.algorithm = "lplb"
        num_physical = NUM_LOGICAL + 8
        phy2log = torch.stack(
            [torch.arange(num_physical) % NUM_LOGICAL for _ in range(NUM_LAYERS)]
        )
        routing = integration.bind_routing(
            ep_size=EP_SIZE,
            ep_rank=0,
            num_logical_experts=NUM_LOGICAL,
            num_physical_experts=num_physical,
            physical_to_logical_map=phy2log,
        )
        assert integration.balancer() is routing._evenmoe
        assert get_evenmoe_integration() is integration
    finally:
        reset_evenmoe_routing()


def test_an_empty_l2_selection_reaches_evenmoe_as_no_routing():
    """The "" vLLM writes for "no L2 routing" is no longer accepted by EvenMoE.

    EvenMoE takes `None` for it and requires every string to name a policy,
    so the empty selection has to be translated where it crosses over; a
    balancer built from it then has no routing step.
    """
    from evenmoe import MoELoadBalancer
    from evenmoe.core.routing_pipeline import RoutingPipeline

    from vllm.distributed.eplb.evenmoe_runtime import (
        VllmRoutingCollectives,
        _algorithm_places_with_ultraep,
        _routing_selection,
    )

    assert _routing_selection("") is None
    assert _routing_selection("lplb") == "lplb"
    assert RoutingPipeline.from_value(_routing_selection("")).steps == ()
    assert not _algorithm_places_with_ultraep("")

    balancer = MoELoadBalancer.from_algorithm(
        _routing_selection(""),
        ep_size=EP_SIZE,
        source_rank=0,
        experts_per_rank=(NUM_LOGICAL + 8) // EP_SIZE,
        collectives=VllmRoutingCollectives(),
    )
    assert balancer.routing_pipeline.steps == ()


def test_async_placement_commits_are_delivered_on_the_main_thread():
    """The async worker commits a layer's new map without telling the policy.

    Left undelivered, a policy holding placement-derived state keeps solving
    against the layout the layer used to have. The dispatch kernel clamps to the
    live replica count and reads the committed map, so the token still reaches a
    valid replica of the right expert -- what degrades silently is the split,
    which was computed to balance a placement that no longer exists.

    Delivery is queued rather than immediate because rebuilding that state does
    GPU work and the commit runs on a worker thread.
    """
    from vllm.distributed.eplb import eplb_state as st

    st._ASYNC_COMMITTED_LAYERS.clear()
    st._ASYNC_COMMITTED_LAYERS.update({2, 0})

    rt = _runtime("lplb")
    seen: list[list[int]] = []
    rt.on_placement_committed = lambda ids: seen.append(list(ids))
    rt.finalize_step_counts = lambda: None

    # Mirror what prepare_forward does with the queue.
    if st._ASYNC_COMMITTED_LAYERS and rt.requires_placement_state:
        pending = sorted(st._ASYNC_COMMITTED_LAYERS)
        st._ASYNC_COMMITTED_LAYERS.clear()
        rt.on_placement_committed(pending)

    assert seen == [[0, 2]]
    assert not st._ASYNC_COMMITTED_LAYERS


def test_a_policy_without_placement_state_needs_no_such_delivery():
    """Static routes from the committed map directly, so there is nothing
    cached that a placement change could invalidate."""
    rt = _runtime("static")
    assert rt.requires_placement_state is False


def test_the_nearest_replica_table_is_refreshed_on_every_commit():
    """This side's derived table has to follow the placement, whatever the
    policy keeps.

    static reads this table and holds nothing else, so gating the refresh on
    requires_placement_state left it routing by the placement the run started
    with. Once experts move, most defaults are no longer in their expert's
    candidate list, the share table falls back to column 0 for them, and the
    traffic those replicas exist to spread piles onto one.
    """
    for algorithm, keeps_state in (("static", False), ("lplb", True)):
        rt = _runtime(algorithm)
        assert rt.requires_placement_state is keeps_state
        calls: list[int] = []
        rt._rebuild_default_replicas = lambda c=calls: c.append(1)
        rt._commit_layers = lambda ids: None
        rt.on_placement_committed([0])
        assert calls, (
            f"{algorithm}: the nearest-replica table was not refreshed, so it "
            "still describes the placement before this commit"
        )


def test_bootstrap_solve_is_routed_against_not_just_stored(monkeypatch):
    """A committed placement's own tables must be usable by the very next forward.

    `_snapshot` hands the router EvenMoE's candidate table, replica counts and quota
    only for layers in `_ultraep_committed_layers`. That set used to be filled in
    one place -- inside `_ultraep_fast_refresh` -- while the commit path filled
    the three tables for *every* layer and marked none of them. The router
    therefore ignored the solve it had just been handed and fell back to vLLM's
    own candidates until a fast refresh rewrote each layer individually, which at
    interval=64 is most of a run: measured balance sat at the no-balancer
    baseline for the first ~50 sampling windows of those cells.

    The tables come from the same plan whose physical_to_logical_map the caller
    commits, so they are consistent for every layer at that moment; there is
    nothing to wait for.
    """
    from vllm.distributed.eplb import evenmoe_runtime

    num_layers, num_logical, max_replicas = 4, NUM_LOGICAL, 3

    class _Plan:
        physical_to_logical_map = torch.zeros(
            (num_layers, NUM_PHYSICAL), dtype=torch.int32
        )
        logical_to_all_physical_map = torch.zeros(
            (num_layers, num_logical, max_replicas), dtype=torch.int32
        )
        logical_to_physical_count = torch.ones(
            (num_layers, num_logical), dtype=torch.int32
        )
        metadata = {
            "rank_quota_prefix": torch.ones(
                (num_layers, num_logical, max_replicas), dtype=torch.int32
            )
        }

    class _Routing:
        _ultraep_rank_quota_prefix = None
        _ultraep_logical_to_physical = None
        _ultraep_replica_counts = None
        _ultraep_committed_layers: set[int] = set()

    class _Balancer:
        def plan_placement(self, request):
            return _Plan()

    routing = _Routing()

    class _Integration:
        def __init__(self):
            self.routing = routing

        def balancer(self):
            return _Balancer()

    integration = _Integration()
    monkeypatch.setattr(evenmoe_runtime, "get_evenmoe_integration", lambda: integration)
    # plan_placement imports this inside the function body, so the name has to
    # be replaced where it is looked up rather than on evenmoe_runtime itself.
    monkeypatch.setattr(
        "evenmoe.adapters.vllm.to_vllm_physical_to_logical",
        lambda plan: plan.physical_to_logical_map,
    )

    evenmoe_runtime.plan_placement(object())

    assert routing._ultraep_rank_quota_prefix is not None, (
        "the commit path must stash the quota"
    )
    assert routing._ultraep_committed_layers == set(range(num_layers)), (
        "every layer the commit path wrote tables for must be marked usable; "
        "leaving the set empty makes the router discard this solve until a fast "
        "refresh rewrites each layer, and how long that takes scales with the "
        "refresh interval"
    )
