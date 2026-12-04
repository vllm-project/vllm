# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for deadlock-free DP-sharded target and DFlash/DFlash2 lm_head.

Run CPU unit tests with pytest:
    pytest tests/model_executor/layers/test_dp_sharded_target_lm_head.py

Run multi-GPU PyNCCL verification on 2/4/6 GPUs:
    torchrun --nproc_per_node=6 \
        tests/model_executor/layers/test_dp_sharded_target_lm_head.py
"""

from __future__ import annotations

import os
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

import vllm.envs as envs
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.logits_processor import (
    LogitsProcessor,
    compute_dp_vocab_shard_bounds,
    pack_argmax_i64,
    unpack_argmax_i64,
    unpack_topk_i64,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)
from vllm.platforms import current_platform
from vllm.v1.worker.gpu import dp_utils
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor


class _MockPyNcclWorld:
    """In-process multi-rank PyNCCL simulator for deterministic CPU unit tests."""

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self._bcast_store: dict[int, torch.Tensor] = {}
        self._p2p_store: dict[tuple[int, int], torch.Tensor] = {}
        self._ag_inputs: list[torch.Tensor] = []

    def make_rank_comm(self, rank: int) -> _MockPyNcclRank:
        return _MockPyNcclRank(self, rank)


class _MockPyNcclRank:
    def __init__(self, world: _MockPyNcclWorld, rank: int) -> None:
        self.world = world
        self.rank = rank
        self.disabled = False
        self._pending_bcasts: list[tuple[torch.Tensor, int]] = []
        self._pending_sends: list[tuple[torch.Tensor, int]] = []
        self._pending_recvs: list[tuple[torch.Tensor, int]] = []

    def all_gather(self, output_tensor: torch.Tensor, input_tensor: torch.Tensor):
        m = input_tensor.shape[0]
        for r, src_t in enumerate(self.world._ag_inputs):
            output_tensor[r * m : (r + 1) * m].copy_(src_t)

    def group_start(self):
        self._pending_bcasts.clear()
        self._pending_sends.clear()
        self._pending_recvs.clear()

    def broadcast(self, tensor: torch.Tensor, src: int):
        if self.rank == src:
            self.world._bcast_store[src] = tensor.clone()
        self._pending_bcasts.append((tensor, src))

    def send(self, tensor: torch.Tensor, dst: int):
        self.world._p2p_store[(self.rank, dst)] = tensor.clone()
        self._pending_sends.append((tensor, dst))

    def recv(self, tensor: torch.Tensor, src: int):
        self._pending_recvs.append((tensor, src))

    def group_end(self):
        pass

    def flush_receives(self):
        for tensor, src in self._pending_bcasts:
            if self.rank != src:
                tensor.copy_(self.world._bcast_store[src])
        for tensor, src in self._pending_recvs:
            src_data = self.world._p2p_store[(src, self.rank)]
            assert src_data.numel() == tensor.numel()
            tensor.reshape(-1).copy_(src_data.reshape(-1))


def _make_fake_dp_group(dp_rank: int, dp_size: int, pynccl):
    return SimpleNamespace(
        world_size=dp_size,
        rank_in_group=dp_rank,
        device_communicator=SimpleNamespace(pynccl_comm=pynccl),
    )


class _FakeLMHead:
    def __init__(self, weight: torch.Tensor, tp_size: int = 1):
        self.weight = weight
        self.tp_size = tp_size
        self.bias = None
        self.quant_method = UnquantizedEmbeddingMethod()
        self.shard_indices = SimpleNamespace(
            org_vocab_start_index=0,
            org_vocab_end_index=weight.shape[0],
            num_org_vocab_padding=0,
            num_org_elements=weight.shape[0],
            num_added_elements=0,
            added_vocab_start_index=weight.shape[0],
        )


def _make_lp_and_head(
    org_vocab_size: int,
    padded_vocab_size: int,
    hidden_size: int,
    *,
    soft_cap: float | None = None,
    scale: float = 1.0,
) -> tuple[LogitsProcessor, SimpleNamespace]:
    lp = object.__new__(LogitsProcessor)
    torch.nn.Module.__init__(lp)
    lp.scale = scale
    lp.vocab_size = padded_vocab_size
    lp.org_vocab_size = org_vocab_size
    lp.logits_as_input = False
    lp.soft_cap = soft_cap
    lp.head_dtype = None
    lm_head = SimpleNamespace(
        tp_size=1,
        bias=None,
        quant_method=UnquantizedLinearMethod(),
        weight=torch.randn((padded_vocab_size, hidden_size), dtype=torch.float32),
    )
    return lp, lm_head


def _simulate_dp_sharded_logits(
    lp: LogitsProcessor,
    lm_head: SimpleNamespace,
    per_rank_hs: list[torch.Tensor],
    monkeypatch,
) -> list[torch.Tensor]:
    """Run compute_logits_dp_sharded across simulated DP ranks in lockstep."""
    dp_size = len(per_rank_hs)
    counts = [t.shape[0] for t in per_rank_hs]

    world = _MockPyNcclWorld(dp_size)
    world._ag_inputs = [t.contiguous() for t in per_rank_hs]

    offsets = [0] * (dp_size + 1)
    for i, m in enumerate(counts):
        offsets[i + 1] = offsets[i] + m
    for src, hs in enumerate(per_rank_hs):
        if counts[src] > 0:
            world._bcast_store[src] = hs.contiguous().clone()

    gathered_ref = (
        torch.cat([h.contiguous() for h in per_rank_hs if h.shape[0] > 0], dim=0)
        if sum(counts) > 0
        else torch.empty((0, per_rank_hs[0].shape[-1]), dtype=per_rank_hs[0].dtype)
    )
    for src in range(dp_size):
        v_s, v_e = compute_dp_vocab_shard_bounds(lp.org_vocab_size, src, dp_size)
        local_l = F.linear(gathered_ref, lm_head.weight[v_s:v_e])
        if lp.soft_cap is not None:
            local_l.div_(lp.soft_cap).tanh_().mul_(lp.soft_cap)
        if lp.scale != 1.0:
            local_l *= lp.scale
        local_l = local_l.contiguous()
        for dst, m_dst in enumerate(counts):
            if dst != src and m_dst > 0:
                world._p2p_store[(src, dst)] = local_l[
                    offsets[dst] : offsets[dst + 1]
                ].clone()

    import vllm.model_executor.layers.logits_processor as lp_mod

    outputs: list[torch.Tensor] = []
    for r in range(dp_size):
        rank_comm = world.make_rank_comm(r)
        orig_group_end = rank_comm.group_end

        def _flush_on_end(rc=rank_comm, orig=orig_group_end):
            orig()
            rc.flush_receives()

        rank_comm.group_end = _flush_on_end  # type: ignore[method-assign]
        fake_group = _make_fake_dp_group(r, dp_size, rank_comm)
        monkeypatch.setattr(lp_mod, "get_dp_group", lambda g=fake_group: g)
        out = lp.compute_logits_dp_sharded(
            lm_head,  # type: ignore[arg-type]
            per_rank_hs[r],
            num_logits_per_rank=torch.tensor(counts, dtype=torch.int32),
        )
        outputs.append(out)
    return outputs


def test_compute_logits_dp_sharded_cases(monkeypatch):
    """Validate DP-sharded target lm_head across uniform, uneven, idle, and R=1."""
    torch.manual_seed(42)

    cases = [
        # (org_vocab, padded_vocab, dp_size, counts, soft_cap, scale)
        (760, 768, 6, [1, 0, 0, 0, 0, 0], None, 1.0),
        (760, 768, 6, [4, 0, 0, 0, 0, 0], None, 1.0),
        (760, 768, 6, [1, 0, 5, 3, 0, 2], None, 1.0),
        (760, 768, 6, [4, 4, 4, 4, 4, 4], None, 1.0),
        (512, 512, 4, [2, 0, 1, 3], 30.0, 0.5),
    ]

    hidden = 32
    for org_v, pad_v, _dp_size, counts, soft_cap, scale in cases:
        lp, lm_head = _make_lp_and_head(
            org_v, pad_v, hidden, soft_cap=soft_cap, scale=scale
        )
        per_rank_hs = [torch.randn((m, hidden), dtype=torch.float32) for m in counts]
        outs = _simulate_dp_sharded_logits(lp, lm_head, per_rank_hs, monkeypatch)

        for r, (m, got) in enumerate(zip(counts, outs)):
            assert got.shape == (m, org_v)
            if m == 0:
                continue
            ref = F.linear(per_rank_hs[r], lm_head.weight[:org_v])
            if soft_cap is not None:
                ref = torch.tanh(ref / soft_cap) * soft_cap
            if scale != 1.0:
                ref = ref * scale
            torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


def test_can_use_dp_sharded_logits_guards(monkeypatch):
    """Verify env flag, TP=1, DP>1, and vocab-shardability guards."""
    import vllm.model_executor.layers.logits_processor as lp_mod

    lp, lm_head = _make_lp_and_head(154880, 154880, 16)
    fake_group = _make_fake_dp_group(0, 6, SimpleNamespace(disabled=False))
    monkeypatch.setattr(lp_mod, "get_dp_group", lambda: fake_group)
    monkeypatch.setattr(lp_mod.envs, "VLLM_DP_SHARD_TARGET_LM_HEAD", True)
    assert lp.can_use_dp_sharded_logits(lm_head)  # type: ignore[arg-type]

    monkeypatch.setattr(lp_mod.envs, "VLLM_DP_SHARD_TARGET_LM_HEAD", False)
    assert not lp.can_use_dp_sharded_logits(lm_head)  # type: ignore[arg-type]
    monkeypatch.setattr(lp_mod.envs, "VLLM_DP_SHARD_TARGET_LM_HEAD", True)

    lm_head.tp_size = 2
    assert not lp.can_use_dp_sharded_logits(lm_head)  # type: ignore[arg-type]
    lm_head.tp_size = 1

    lp_tiny, lm_head_tiny = _make_lp_and_head(10, 10, 16)
    assert not lp_tiny.can_use_dp_sharded_logits(lm_head_tiny)  # type: ignore[arg-type]


def test_dp_sync_piggybacks_logits_and_greedy_in_single_all_reduce(monkeypatch):
    """Verify 1-shot CPU all_reduce piggybacks num_logits + all_greedy."""
    all_reduce_calls = 0

    def _fake_cpu_all_reduce_(tensor: torch.Tensor):
        nonlocal all_reduce_calls
        all_reduce_calls += 1
        assert tensor.shape == (9, 2)
        # Rank 0 active (4 logits, greedy); rank 1 idle (0 logits, greedy).
        tensor[0, 0], tensor[0, 1] = 4, 1
        tensor[1, 0], tensor[1, 1] = CUDAGraphMode.NONE.value, CUDAGraphMode.NONE.value
        tensor[2, 0], tensor[2, 1] = 4, 4
        tensor[3, 0], tensor[3, 1] = 4, 4
        tensor[4, 0], tensor[4, 1] = 0, 0
        tensor[5, 0], tensor[5, 1] = 1, 1
        tensor[6, 0], tensor[6, 1] = 0, 0
        tensor[7, 0], tensor[7, 1] = 4, 0
        tensor[8, 0], tensor[8, 1] = 1, 1

    fake_dp = SimpleNamespace(cpu_all_reduce_=_fake_cpu_all_reduce_, dead_dp_ranks=[])
    monkeypatch.setattr(dp_utils, "get_dp_group", lambda: fake_dp)
    monkeypatch.setattr(dp_utils, "should_skip_dp_coordination", lambda: False)

    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.NONE, num_tokens=4, num_reqs=1
    )
    _, sync = dp_utils.sync_cudagraph_and_dp_padding(
        cudagraph_manager=None,
        desired_batch_desc=desc,
        num_tokens=4,
        num_reqs=1,
        uniform_token_count=4,
        dp_size=2,
        dp_rank=0,
        num_logits=4,
        is_all_greedy=True,
    )
    assert all_reduce_calls == 1
    assert sync is not None
    assert sync.max_logits_per_rank == 4
    assert sync.all_greedy is True
    assert sync.num_logits_across_dp is not None
    assert sync.num_logits_across_dp.tolist() == [4, 0]

    # Negative sentinel (-1) from any rank disables DP-sharded target lm_head.
    def _fake_cpu_all_reduce_disable_(tensor: torch.Tensor):
        _fake_cpu_all_reduce_(tensor)
        tensor[7, 1] = -1

    fake_dp.cpu_all_reduce_ = _fake_cpu_all_reduce_disable_
    _, sync_disabled = dp_utils.sync_cudagraph_and_dp_padding(
        cudagraph_manager=None,
        desired_batch_desc=desc,
        num_tokens=4,
        num_reqs=1,
        uniform_token_count=4,
        dp_size=2,
        dp_rank=0,
        num_logits=4,
        is_all_greedy=True,
    )
    assert sync_disabled is not None
    assert sync_disabled.max_logits_per_rank == 0
    assert sync_disabled.num_logits_across_dp is None
    assert sync_disabled.all_greedy is False


def test_dummy_run_participates_in_dp_sharded_target_lm_head():
    """Idle DP ranks in _dummy_run must participate when max_logits_per_rank > 0."""
    from vllm.v1.worker.gpu.model_runner import ExecuteModelState, GPUModelRunner

    calls: list[tuple[tuple[int, ...], int]] = []

    runner = object.__new__(GPUModelRunner)
    runner.max_num_reqs = 4
    runner.decode_query_len = 1
    runner.kv_connector = SimpleNamespace(set_disabled=lambda _: None)
    runner.is_first_pp_rank = True
    runner.is_last_pp_rank = True
    runner.lora_config = None
    runner.maybe_dummy_run_with_lora = lambda *a, **kw: nullcontext()
    runner.step_timing = SimpleNamespace(forward_end=lambda: None)
    runner.speculator = None
    runner.eplb = SimpleNamespace(step=lambda **kw: None)
    runner._supports_dp_sharded_target_lm_head = True
    runner._compute_logits_dp_sharded = lambda hs, sync: calls.append(
        (tuple(hs.shape), sync.max_logits_per_rank)
    )

    hidden = torch.zeros((4, 16), dtype=torch.bfloat16)
    dummy_ib = SimpleNamespace(logits_indices=torch.tensor([0], dtype=torch.int64))

    active_sync = dp_utils.DPSyncState(
        num_tokens_across_dp=torch.tensor([4, 4], dtype=torch.int32),
        uniform_token_count=4,
        max_query_len=4,
        eager=False,
        num_reqs=1,
        num_logits_across_dp=torch.tensor([4, 0], dtype=torch.int32),
        max_logits_per_rank=4,
        all_greedy=False,
    )
    runner.execute_model = lambda *a, **kw: setattr(
        runner,
        "execute_model_state",
        ExecuteModelState(
            input_batch=dummy_ib,  # type: ignore[arg-type]
            attn_metadata=None,
            slot_mappings_by_layer=None,
            hidden_states=hidden,
            aux_hidden_states=None,
            dp_sync_state=active_sync,
            finished_req_ids=set(),
            ec_connector_output=None,
            cudagraph_stats=None,
            num_spec_tokens_to_schedule=0,
        ),
    )
    runner._dummy_run(1, skip_eplb=True)
    assert calls == [((0, 16), 4)]

    idle_sync = dp_utils.DPSyncState(
        num_tokens_across_dp=torch.tensor([4, 4], dtype=torch.int32),
        uniform_token_count=4,
        max_query_len=4,
        eager=True,
        num_reqs=1,
        num_logits_across_dp=None,
        max_logits_per_rank=0,
        all_greedy=False,
    )
    runner.execute_model = lambda *a, **kw: setattr(
        runner,
        "execute_model_state",
        ExecuteModelState(
            input_batch=dummy_ib,  # type: ignore[arg-type]
            attn_metadata=None,
            slot_mappings_by_layer=None,
            hidden_states=hidden,
            aux_hidden_states=None,
            dp_sync_state=idle_sync,
            finished_req_ids=set(),
            ec_connector_output=None,
            cudagraph_stats=None,
            num_spec_tokens_to_schedule=0,
        ),
    )
    runner._dummy_run(1, skip_eplb=True)
    assert calls == [((0, 16), 4)]


def test_pack_unpack_argmax_and_topk_i64_roundtrip_and_ties():
    vals = torch.tensor(
        [
            [3.5, -2.25, 0.0, -0.0, float("inf"), float("-inf")],
            [-1e-6, 1e-6, -100.0, 100.0, 2.5, 2.5],
        ],
        dtype=torch.float32,
    )
    idxs = torch.tensor(
        [
            [10, 20, 30, 40, 50, 60],
            [0, 1, 2, 3, 5, 100],
        ],
        dtype=torch.int64,
    )
    vocab_start = 1000
    packed = pack_argmax_i64(vals, idxs, vocab_start).view_as(vals)
    got_ids, got_vals = unpack_topk_i64(packed)

    assert torch.equal(got_ids, idxs + vocab_start)
    expected_vals = torch.where(vals == 0.0, 0.0, vals)
    assert torch.equal(got_vals, expected_vals)
    assert torch.equal(
        unpack_argmax_i64(packed.reshape(-1), 6, 6),
        idxs[1] + vocab_start,
    )

    # Tie-breaking favors the smaller global vocab index; -0.0 normalizes to +0.0.
    assert packed[1, 4].item() > packed[1, 5].item()
    assert packed[0, 2].item() > packed[0, 3].item()
    assert packed[0, 4].item() > packed[0, 0].item() > packed[0, 2].item()
    assert packed[0, 2].item() > packed[0, 1].item() > packed[0, 5].item()

    empty_ids, empty_vals = unpack_topk_i64(torch.empty((0, 4), dtype=torch.int64))
    assert empty_ids.shape == (0, 4) and empty_ids.dtype == torch.int64
    assert empty_vals.shape == (0, 4) and empty_vals.dtype == torch.float32


@pytest.mark.parametrize("dp_size", [2, 4, 6])
@pytest.mark.parametrize(
    "scale,soft_cap",
    [(1.0, None), (0.5, None), (1.0, 30.0), (1.25, 25.0)],
)
def test_dp_sharded_top_k_tokens_matches_unsharded(
    dp_size: int,
    scale: float,
    soft_cap: float | None,
):
    torch.manual_seed(123 + dp_size)
    org_vocab_size = 640
    padded_vocab_size = 768
    hidden_size = 32
    m = 7
    k = 16

    weight = torch.randn(padded_vocab_size, hidden_size, dtype=torch.bfloat16)
    lm_head = _FakeLMHead(weight)
    lp = LogitsProcessor(
        vocab_size=padded_vocab_size,
        org_vocab_size=org_vocab_size,
        scale=scale,
        soft_cap=soft_cap,
    )

    per_rank_hs = [
        torch.zeros(m, hidden_size, dtype=torch.bfloat16)
        if r == dp_size - 1
        else torch.randn(m, hidden_size, dtype=torch.bfloat16)
        for r in range(dp_size)
    ]

    ref_results = [lp.get_top_k_tokens(lm_head, hs, k) for hs in per_rank_hs]

    gathered_hs_all = torch.cat(per_rank_hs, dim=0)
    packed_shards: list[torch.Tensor] = []
    for r in range(dp_size):
        v_start, v_end = compute_dp_vocab_shard_bounds(org_vocab_size, r, dp_size)
        local_logits = F.linear(gathered_hs_all, weight[v_start:v_end])
        local_vals, local_ids = torch.topk(local_logits, k, dim=-1)
        packed_shards.append(
            pack_argmax_i64(local_vals, local_ids, v_start).view(dp_size * m, k)
        )
    packed_all_ref = torch.stack(packed_shards, dim=0)

    for r in range(dp_size):
        call_idx = 0

        class _FakePyNccl:
            disabled = False

            def __init__(self, expected_packed: torch.Tensor):
                self._expected_packed = expected_packed

            def all_gather(
                self, output_tensor: torch.Tensor, input_tensor: torch.Tensor
            ):
                nonlocal call_idx
                if call_idx == 0:
                    assert input_tensor.shape == (m, hidden_size)
                    output_tensor.copy_(gathered_hs_all)
                elif call_idx == 1:
                    assert input_tensor.shape == (dp_size * m, k)
                    assert torch.equal(input_tensor, self._expected_packed)
                    output_tensor.copy_(packed_all_ref)
                else:
                    raise AssertionError("Unexpected extra all_gather call")
                call_idx += 1

        fake_group = _make_fake_dp_group(r, dp_size, _FakePyNccl(packed_shards[r]))
        with mock.patch(
            "vllm.model_executor.layers.logits_processor.get_dp_group",
            return_value=fake_group,
        ):
            got_ids, got_vals = lp.get_top_k_tokens_dp_sharded(
                lm_head, per_rank_hs[r], k
            )
        ref_ids, ref_vals = ref_results[r]
        assert call_idx == 2
        assert torch.equal(got_ids, ref_ids)
        torch.testing.assert_close(got_vals, ref_vals, rtol=0.0, atol=0.0)


def test_can_use_dp_sharded_top_k_tokens_guards(monkeypatch):
    for dp_size in (4, 6):
        bounds = [
            compute_dp_vocab_shard_bounds(154880, r, dp_size) for r in range(dp_size)
        ]
        assert bounds[0][0] == 0 and bounds[-1][1] == 154880
        assert all((b - a) >= 16 and (b - a) % 128 == 0 for a, b in bounds)

    weight = torch.empty((256, 16), dtype=torch.bfloat16)
    lm_head = _FakeLMHead(weight, tp_size=1)
    lp = LogitsProcessor(vocab_size=256, org_vocab_size=256)
    pynccl = SimpleNamespace(disabled=False)

    monkeypatch.setattr(envs, "VLLM_DP_SHARD_TARGET_LM_HEAD", True)
    with mock.patch(
        "vllm.model_executor.layers.logits_processor.get_dp_group",
        return_value=_make_fake_dp_group(0, 4, pynccl),
    ):
        assert lp.can_use_dp_sharded_top_k_tokens(lm_head, 16) is True
        assert lp.can_use_dp_sharded_top_tokens(lm_head) is True
        assert lp.can_use_dp_sharded_top_k_tokens(lm_head, 0) is False
        assert lp.can_use_dp_sharded_top_k_tokens(lm_head, 65) is False
        assert (
            lp.can_use_dp_sharded_top_k_tokens(lm_head, 16, return_log_probs=True)
            is False
        )
        assert (
            lp.can_use_dp_sharded_top_k_tokens(_FakeLMHead(weight, tp_size=2), 16)
            is False
        )

    with mock.patch(
        "vllm.model_executor.layers.logits_processor.get_dp_group",
        return_value=_make_fake_dp_group(0, 1, pynccl),
    ):
        assert lp.can_use_dp_sharded_top_k_tokens(lm_head, 16) is False

    monkeypatch.setattr(envs, "VLLM_DP_SHARD_TARGET_LM_HEAD", False)
    with mock.patch(
        "vllm.model_executor.layers.logits_processor.get_dp_group",
        return_value=_make_fake_dp_group(0, 4, pynccl),
    ):
        assert lp.can_use_dp_sharded_top_k_tokens(lm_head, 16) is False
        assert lp.can_use_dp_sharded_top_tokens(lm_head) is False


def test_dflash2_prepare_candidates_dp_sharded_routing():
    from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator

    calls: list[tuple[str, tuple[int, ...]]] = []
    num_reqs, steps, top_k, hidden = 2, 7, 16, 8

    class _FakeCandidateSelector:
        def __call__(self, cand_ids, unary_logits, hs, anchors):
            return torch.zeros(num_reqs, steps, top_k, top_k)

    class _FakeDraftModel:
        def __init__(self):
            self.model = SimpleNamespace(candidate_selector=_FakeCandidateSelector())

        def compute_candidates(self, flat_hs: torch.Tensor):
            calls.append(("local", tuple(flat_hs.shape)))
            n = flat_hs.shape[0]
            return (
                torch.zeros((n, top_k), dtype=torch.int64),
                torch.zeros((n, top_k), dtype=torch.float32),
            )

        def compute_candidates_dp_sharded(self, flat_hs: torch.Tensor):
            calls.append(("dp", tuple(flat_hs.shape)))
            n = flat_hs.shape[0]
            return (
                torch.ones((n, top_k), dtype=torch.int64),
                torch.ones((n, top_k), dtype=torch.float32),
            )

    spec = DFlash2Speculator.__new__(DFlash2Speculator)
    spec.model = _FakeDraftModel()
    spec.num_speculative_steps = steps
    spec.num_query_per_req = steps + 1
    spec.top_k = top_k
    spec.sample_indices = torch.arange(num_reqs * steps, dtype=torch.int64)
    spec.input_buffers = SimpleNamespace(
        input_ids=torch.zeros(num_reqs * (steps + 1), dtype=torch.int64)
    )
    spec._supports_dp_sharded_candidates = True

    model_output = torch.zeros(num_reqs * steps, hidden)

    cand_dp, _ = spec._prepare_candidates(model_output, num_reqs, dp_uniform_batch=True)
    cand_eager, _ = spec._prepare_candidates(
        model_output, num_reqs, dp_uniform_batch=False
    )
    spec._supports_dp_sharded_candidates = False
    cand_disabled, _ = spec._prepare_candidates(
        model_output, num_reqs, dp_uniform_batch=True
    )

    assert torch.all(cand_dp == 1)
    assert torch.all(cand_eager == 0)
    assert torch.all(cand_disabled == 0)
    assert calls == [
        ("dp", (num_reqs * steps, hidden)),
        ("local", (num_reqs * steps, hidden)),
        ("local", (num_reqs * steps, hidden)),
    ]


def test_dflash_speculator_passes_dp_uniform_batch_in_full_cg():
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

    seen_flags: list[bool] = []
    num_reqs, steps, hidden = 2, 3, 8

    spec = DFlashSpeculator.__new__(DFlashSpeculator)
    spec.num_speculative_steps = steps
    spec.sample_indices = torch.arange(num_reqs * steps, dtype=torch.int64)
    spec.sample_pos = torch.ones(num_reqs * steps, dtype=torch.int64)
    spec.sample_idx_mapping = torch.zeros(num_reqs * steps, dtype=torch.int64)
    spec.sample_col = torch.zeros(num_reqs * steps, dtype=torch.int64)
    spec.temperature = torch.zeros(num_reqs, dtype=torch.float32)
    spec.seeds = torch.zeros(num_reqs, dtype=torch.int64)
    spec.draft_logits = None
    spec.draft_tokens = torch.zeros((num_reqs, steps), dtype=torch.int64)
    spec._run_model = lambda *args, **kwargs: torch.zeros((num_reqs * steps, hidden))

    def _fake_sample_draft(
        hidden_states,
        sample_src_positions,
        idx_mapping,
        temperature,
        seeds,
        draft_step,
        draft_logits,
        *,
        num_steps,
        dp_uniform_batch=False,
    ):
        seen_flags.append(dp_uniform_batch)
        return torch.zeros(num_reqs * steps, dtype=torch.int64)

    spec.sample_draft = _fake_sample_draft
    dummy_meta = {}
    spec._generate_draft(
        num_reqs, num_reqs * steps, dummy_meta, None, None, CUDAGraphMode.FULL
    )
    spec._generate_draft(
        num_reqs, num_reqs * steps, dummy_meta, None, None, CUDAGraphMode.NONE
    )
    assert seen_flags == [True, False]


def test_dflash_and_dflash2_model_dp_sharded_wrappers():
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM
    from vllm.model_executor.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM

    dflash = DFlashQwen3ForCausalLM.__new__(DFlashQwen3ForCausalLM)
    dflash.lm_head = object()
    dflash.draft_id_to_target_id = None
    dflash.logits_processor = SimpleNamespace(
        can_use_dp_sharded_top_tokens=lambda head: head is dflash.lm_head,
        get_top_tokens_dp_sharded=lambda head, hs: torch.full(
            (hs.shape[0],), 9, dtype=torch.int64
        ),
    )
    assert dflash.can_use_dp_sharded_top_tokens() is True
    assert torch.equal(
        dflash.get_top_tokens_dp_sharded(torch.zeros((3, 4))),
        torch.full((3,), 9, dtype=torch.int64),
    )
    dflash.draft_id_to_target_id = torch.zeros(4, dtype=torch.long)
    assert dflash.can_use_dp_sharded_top_tokens() is False

    dflash2 = DFlash2Qwen3ForCausalLM.__new__(DFlash2Qwen3ForCausalLM)
    dflash2.lm_head = object()
    dflash2.model = SimpleNamespace(candidate_selector=SimpleNamespace(top_k=16))
    dflash2.candidate_logits_processor = SimpleNamespace(
        can_use_dp_sharded_top_k_tokens=lambda head, k: (
            head is dflash2.lm_head and k == 16
        ),
        get_top_k_tokens_dp_sharded=lambda head, hs, k: (
            torch.full((hs.shape[0], k), 7, dtype=torch.int64),
            torch.full((hs.shape[0], k), 1.5, dtype=torch.float32),
        ),
    )
    assert dflash2.can_use_dp_sharded_candidates() is True
    ids, vals = dflash2.compute_candidates_dp_sharded(torch.zeros((5, 8)))
    assert ids.shape == (5, 16) and torch.all(ids == 7)
    assert vals.shape == (5, 16) and torch.all(vals == 1.5)


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA required")
@pytest.mark.parametrize("dp_size", [4, 6])
def test_cuda_pack_unpack_topk_i64_exact(dp_size: int):
    torch.manual_seed(77 + dp_size)
    org_vocab_size = 4096
    m, k = 14, 16
    logits = torch.randn(m, org_vocab_size, device="cuda", dtype=torch.bfloat16)
    logits[0, 17] = 5.0
    logits[0, 3000] = 5.0  # cross-shard tie
    logits[1] = -float("inf")
    logits[1, :k] = torch.linspace(-10.0, -1.0, k, device="cuda", dtype=torch.bfloat16)

    ref_vals, ref_ids = torch.topk(logits, k, dim=-1, largest=True, sorted=True)

    packed_list = []
    for r in range(dp_size):
        v_start, v_end = compute_dp_vocab_shard_bounds(org_vocab_size, r, dp_size)
        lvals, lids = torch.topk(logits[:, v_start:v_end], k, dim=-1)
        packed_list.append(pack_argmax_i64(lvals, lids, v_start).view(m, k))
    all_candidates = torch.cat(packed_list, dim=-1)
    top_packed, _ = torch.topk(all_candidates, k, dim=-1, largest=True, sorted=True)
    got_ids, got_vals = unpack_topk_i64(top_packed)

    assert torch.equal(got_ids, ref_ids)
    torch.testing.assert_close(got_vals, ref_vals.float(), rtol=0.0, atol=0.0)


def _run_distributed_verification() -> None:
    """Multi-GPU PyNCCL verification for DP-sharded target and top-k lm_head."""
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    from vllm.model_executor.layers import logits_processor as lp_mod

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    assert world_size >= 2

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl", device_id=device)
    cpu_group = dist.new_group(backend="gloo")
    pynccl = PyNcclCommunicator(cpu_group, device=device)

    try:
        fake_dp_group = SimpleNamespace(
            world_size=world_size,
            rank_in_group=rank,
            device_group=dist.group.WORLD,
            cpu_group=cpu_group,
            device_communicator=SimpleNamespace(pynccl_comm=pynccl),
        )
        lp_mod.get_dp_group = lambda: fake_dp_group  # type: ignore[assignment]

        vocab_size = 154880
        hidden_size = 6144
        torch.manual_seed(777)
        weight = (
            torch.randn((vocab_size, hidden_size), dtype=torch.bfloat16, device=device)
            * 0.02
        )

        lp = object.__new__(LogitsProcessor)
        torch.nn.Module.__init__(lp)
        lp.scale = 1.0
        lp.vocab_size = vocab_size
        lp.org_vocab_size = vocab_size
        lp.logits_as_input = False
        lp.soft_cap = None
        lp.head_dtype = None
        lm_head = _FakeLMHead(weight, tp_size=1)
        assert lp.can_use_dp_sharded_logits(lm_head)  # type: ignore[arg-type]
        assert lp.can_use_dp_sharded_top_tokens(lm_head)  # type: ignore[arg-type]
        assert lp.can_use_dp_sharded_top_k_tokens(lm_head, 16)  # type: ignore[arg-type]

        scenarios = [
            [1] + [0] * (world_size - 1),
            [4] + [0] * (world_size - 1),
            [(r * 3) % 7 for r in range(world_size)],
            [32] * world_size,
        ]
        for counts in scenarios:
            m_local = counts[rank]
            torch.manual_seed(1000 + rank + sum(counts))
            hs = torch.randn(
                (m_local, hidden_size), dtype=torch.bfloat16, device=device
            )
            got = lp.compute_logits_dp_sharded(
                lm_head,  # type: ignore[arg-type]
                hs,
                num_logits_per_rank=counts,
            )
            assert got.shape == (m_local, vocab_size)
            assert got.dtype == torch.bfloat16
            if m_local > 0:
                ref = F.linear(hs, weight)
                torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)

        # Uniform-batch top-1 and top-16 candidate verification.
        torch.manual_seed(2000 + rank)
        hs_u = torch.randn((7, hidden_size), dtype=torch.bfloat16, device=device)
        got_top1 = lp.get_top_tokens_dp_sharded(lm_head, hs_u)  # type: ignore[arg-type]
        ref_top1 = lp.get_top_tokens(lm_head, hs_u)  # type: ignore[arg-type]
        assert torch.equal(got_top1, ref_top1)

        got_ids, got_vals = lp.get_top_k_tokens_dp_sharded(
            lm_head,  # type: ignore[arg-type]
            hs_u,
            16,
        )
        ref_ids, ref_vals = lp.get_top_k_tokens(lm_head, hs_u, 16)  # type: ignore[arg-type]
        assert torch.equal(got_ids, ref_ids)
        torch.testing.assert_close(got_vals, ref_vals, rtol=1e-2, atol=1e-2)

        dist.barrier()
        if rank == 0:
            print(
                f"[PASS] DP-sharded target + top-1/top-16 lm_head (W={world_size}, "
                f"V={vocab_size}, H={hidden_size}) passed all scenarios."
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    _run_distributed_verification()
