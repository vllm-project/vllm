# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 ShardQ run planning (vllm/models/deepseek_v41/shardq.py)."""

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata
from vllm.models.deepseek_v41 import shardq as dsv41_shardq
from vllm.v1.attention.ops import shardq

WORLD = 4
CPU = torch.device("cpu")


def _config(min_tokens: int = 1024, topk: int = 512, num_spec: int = 0):
    speculative_config = (
        SimpleNamespace(
            num_speculative_tokens=num_spec,
            max_num_new_slots_for_drafting=0,
        )
        if num_spec
        else None
    )
    return SimpleNamespace(
        speculative_config=speculative_config,
        attention_config=SimpleNamespace(
            sparse_mla_shard_q_min_tokens=min_tokens,
            sparse_mla_shard_q_min_avg_context=None,
            hisparse_config=None,
        ),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(index_topk=topk),
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=None,
            max_prefill_cudagraph_capture_tokens=None,
            max_cudagraph_capture_size=None,
        ),
    )


@pytest.fixture
def pcp_rank(monkeypatch):
    state = SimpleNamespace(rank=1)
    monkeypatch.setattr(
        shardq,
        "get_pcp_group",
        lambda _: SimpleNamespace(world_size=WORLD, rank_in_group=state.rank),
    )
    return state


def _plan_on_rank(cm, config, pcp_rank, rank):
    """Rebuild the step's plan as `rank` sees it."""
    pcp_rank.rank = rank
    return dsv41_shardq.build_dsv41_shardq(cm, config, CPU)


def _metadata(seq_lens, query_lens):
    return create_common_attn_metadata(
        BatchSpec(seq_lens=seq_lens, query_lens=query_lens),
        block_size=16,
        device=CPU,
    )


def test_runs_follow_zigzag_chunks(pcp_rank):
    """A rank's zigzag chunks become two prefill runs ending at their tokens."""
    seq_len = 8192
    cm = _metadata([seq_len], [seq_len])
    plan = dsv41_shardq.build_dsv41_shardq(cm, _config(), CPU)
    assert plan is not None
    sharded = plan.sharded_cm

    # Eight 1024-token chunks: rank 1 owns chunks 1 ([1024, 2048)) and 6
    # ([6144, 7168)).
    assert sharded.num_reqs == 2
    assert sharded.num_actual_tokens == 2048
    assert sharded.max_query_len == 1024
    assert sharded.seq_lens.tolist() == [2048, 7168]
    assert sharded.query_start_loc.tolist() == [0, 1024, 2048]

    expected = np.r_[np.arange(1024, 2048), np.arange(6144, 7168)]
    np.testing.assert_array_equal(
        sharded.slot_mapping.numpy(), cm.slot_mapping.numpy()[expected]
    )
    # The exchange metadata carries the whole step's tokens grouped by rank.
    assert plan.exchange.num_decode_tokens == 0
    assert sum(plan.exchange.num_tokens_per_rank) == seq_len
    assert plan.exchange.token_ids.numel() == seq_len
    torch.testing.assert_close(
        plan.exchange.local_token_ids.cpu(),
        torch.from_numpy(expected.astype(np.int64)),
    )
    # The exchange shares the split tensors instead of copying them.
    assert plan.exchange.token_ids is plan.split.token_ids
    assert plan.exchange.rank_offsets is plan.split.rank_offsets
    assert plan.exchange.local_token_ids is plan.split.local_token_ids
    assert plan.exchange.q_proj_pcp is plan.split.q_proj_pcp
    # Every builder builds its own plan for the same step.
    again = dsv41_shardq.build_dsv41_shardq(cm, _config(), CPU)
    assert again is not None and again is not plan
    np.testing.assert_array_equal(
        again.sharded_cm.slot_mapping.numpy(), sharded.slot_mapping.numpy()
    )


def test_decode_prefix_stays_head_sharded(pcp_rank):
    """Decode tokens stay in place; only the post-decode tokens are split."""
    cm = _metadata([1, 4096], [1, 4096])
    plan = dsv41_shardq.build_dsv41_shardq(cm, _config(), CPU)
    assert plan is not None
    assert plan.exchange.num_decode_tokens == 1
    # Rank 1 owns chunks 1 and 6 of the second request's eight chunks.
    assert plan.sharded_cm.seq_lens.tolist() == [1024, 3584]
    assert plan.sharded_cm.query_start_loc.tolist() == [0, 512, 1024]


def test_mixed_batch_partitions_only_prefill_tokens(pcp_rank):
    """A mixed step keeps its decode prefix head-sharded and covers every
    post-decode token exactly once across the ranks."""
    seq_lens = [1, 4096, 3000]
    query_lens = [1, 4096, 3000]
    cm = _metadata(seq_lens, query_lens)
    all_local: list[int] = []
    for rank in range(WORLD):
        plan = _plan_on_rank(cm, _config(), pcp_rank, rank)
        assert plan is not None
        assert plan.exchange.num_decode_tokens == 1
        # local ids are relative to the first prefill token.
        local = plan.split.local_token_ids_cpu + plan.exchange.num_decode_tokens
        all_local.extend(local.tolist())
        assert plan.sharded_cm.num_actual_tokens == len(local)
        np.testing.assert_array_equal(
            plan.sharded_cm.slot_mapping.numpy(), cm.slot_mapping.numpy()[local]
        )
        assert plan.sharded_cm.query_start_loc_cpu[-1].item() == len(local)
    assert sorted(all_local) == list(range(1, sum(query_lens)))


def test_chunked_prefill_below_window_still_splits(pcp_rank):
    """A main prefill step can be no wider than the sliding window without
    being the bounded-replay batch, so the split must stay enabled."""
    cm = _metadata([2048] * 8, [128] * 8)
    for rank in range(WORLD):
        assert _plan_on_rank(cm, _config(), pcp_rank, rank) is not None


def test_below_min_tokens_stays_head_sharded(pcp_rank):
    """`sparse_mla_shard_q_min_tokens` is the step-size gate."""
    cm = _metadata([512], [512])
    assert dsv41_shardq.build_dsv41_shardq(cm, _config(), CPU) is None


def test_at_min_tokens_splits(pcp_rank):
    """At the configured step floor, the split runs."""
    cm = _metadata([1024], [1024])
    assert dsv41_shardq.build_dsv41_shardq(cm, _config(), CPU) is not None


def test_only_the_step_min_tokens_gates_short_requests(pcp_rank):
    """A batch of short requests clears the only knob: total prefill tokens."""
    cm = _metadata([2048] * 8, [512] * 8)
    assert dsv41_shardq.build_dsv41_shardq(cm, _config(), CPU) is not None


def test_long_context_tail_uses_the_same_min_tokens_gate(pcp_rank):
    """Long-context tails are not subject to a separate query-length floor."""
    cm = _metadata([32768], [512])
    config = _config(min_tokens=512)
    plan = dsv41_shardq.build_dsv41_shardq(cm, config, CPU)
    assert plan is not None
    assert plan.exchange.num_decode_tokens == 0


def test_single_token_runs_still_split(pcp_rank):
    """Short runs stay prefill tokens and are not rejected by a second gate."""
    cm = _metadata([8], [8])
    plan = dsv41_shardq.build_dsv41_shardq(cm, _config(min_tokens=8, topk=1), CPU)
    assert plan is not None
    assert plan.sharded_cm.num_reqs == 2
    assert plan.sharded_cm.query_start_loc.tolist() == [0, 1, 2]


def test_spec_decode_sized_runs_still_split(pcp_rank):
    """Runs no wider than a spec-decode request are still prefill tokens."""
    cm = _metadata([16], [16])
    config = _config(min_tokens=16, topk=1, num_spec=1)
    plan = dsv41_shardq.build_dsv41_shardq(cm, config, CPU)
    assert plan is not None
    assert plan.sharded_cm.max_query_len == 2


def test_every_rank_takes_the_same_decision(pcp_rank):
    """Ranks agree on the split decision; the shared query lengths decide."""
    uneven = _metadata([4500, 15], [4500, 15])
    config = _config(min_tokens=15, topk=1)
    assert shardq.build_shardq_split(uneven, config) is not None
    assert all(
        _plan_on_rank(uneven, config, pcp_rank, rank) is not None
        for rank in range(WORLD)
    )

    wide = _metadata([4096, 17], [4096, 17])
    assert all(
        _plan_on_rank(wide, _config(min_tokens=17, topk=1), pcp_rank, rank) is not None
        for rank in range(WORLD)
    )


def test_copy_shardq_out_leaves_padding_untouched():
    """A padded batch (e.g. a PIECEWISE CUDA-graph bucket) sizes the caller's
    output beyond the step's tokens; write only the restored rows."""
    from vllm.models.deepseek_v41.shardq import copy_shardq_out

    num_decode, prefill, padding, heads, dim = 2, 6, 8, 4, 8
    restored = torch.randn(num_decode + prefill, heads, dim)
    output = torch.full((num_decode + prefill + padding, 2 * heads, dim), -1.0)
    copy_shardq_out(output, restored, num_decode, heads)
    torch.testing.assert_close(
        output[num_decode : num_decode + prefill, :heads], restored[num_decode:]
    )
    assert (output[:num_decode] == -1).all()
    assert (output[num_decode + prefill :] == -1).all()
    assert (output[:, heads:] == -1).all()


class _FakeShardQAttn:
    def __init__(
        self,
        capable: bool,
        *,
        main_batch: bool = True,
        caches: list[Any] | tuple[Any, ...] = (),
    ) -> None:
        self.shardq_capable = capable
        self.shardq_main_batch = main_batch
        self.caches: list[Any] = list(caches)
        self.use_shardq = False
        self.workspace_allocations = 0

    def set_shardq_enabled(self, enabled: bool) -> None:
        self.use_shardq = bool(enabled and self.shardq_capable)
        # Keep the old per-layer publish here so the aggregation test proves
        # the model overrides last-writer-wins state.
        for cache in self.caches:
            cache.use_shardq = self.use_shardq

    def shardq_shared_caches(self) -> list[object]:
        return self.caches

    def allocate_shardq_workspace(self) -> None:
        if self.use_shardq:
            self.workspace_allocations += 1


class _FakeShardQLayer:
    def __init__(self, attn) -> None:
        self.attn = attn if isinstance(attn, _FakeShardQAttn) else _FakeShardQAttn(attn)


def test_finalize_shardq_allocates_once_when_enabled():
    """The model applies its replay decision and allocates one workspace."""
    from vllm.models.deepseek_v41.nvidia import model as dsv41_model

    layers = [_FakeShardQLayer(True), _FakeShardQLayer(True), _FakeShardQLayer(False)]
    dsv41_model._finalize_shardq(layers, True)
    assert [layer.attn.use_shardq for layer in layers] == [True, True, False]
    assert sum(layer.attn.workspace_allocations for layer in layers) == 1


def test_finalize_shardq_allocates_nothing_when_disabled():
    from vllm.models.deepseek_v41.nvidia import model as dsv41_model

    layers = [_FakeShardQLayer(True), _FakeShardQLayer(True)]
    dsv41_model._finalize_shardq(layers, False)
    assert not any(layer.attn.use_shardq for layer in layers)
    assert sum(layer.attn.workspace_allocations for layer in layers) == 0


def test_shared_cache_domain_falls_back_together():
    """One head-sharded consumer of a shared cache decides the whole domain:
    the top-k buffer has one layout, so a mixed group is invalid."""
    from vllm.models.deepseek_v41.nvidia import model as dsv41_model

    cache = SimpleNamespace(use_shardq=False)
    early = _FakeShardQAttn(True, caches=[cache])
    late_main = _FakeShardQAttn(False, caches=[cache])
    dsv41_model._finalize_shardq(
        [_FakeShardQLayer(early), _FakeShardQLayer(late_main)], True
    )
    assert not early.use_shardq and not late_main.use_shardq
    assert cache.use_shardq is False
    assert early.workspace_allocations == 0


def test_replay_only_layer_does_not_disable_shared_cache():
    """A replay-only layer writes the same cache but never consumes the main
    batch's top-k layout, so it must not clear the main-batch decision."""
    from vllm.models.deepseek_v41.nvidia import model as dsv41_model

    cache = SimpleNamespace(use_shardq=False)
    early = _FakeShardQAttn(True, caches=[cache])
    replay = _FakeShardQAttn(False, main_batch=False, caches=[cache])
    dsv41_model._finalize_shardq(
        [_FakeShardQLayer(early), _FakeShardQLayer(replay)], True
    )
    assert early.use_shardq and not replay.use_shardq
    assert cache.use_shardq is True
    assert early.workspace_allocations == 1


def test_shared_cache_disagreement_propagates_across_domains():
    """A layer disabling one cache also disables the caches it shares with
    other layers: the domains are connected through the layers."""
    from vllm.models.deepseek_v41.nvidia import model as dsv41_model

    first, second = SimpleNamespace(use_shardq=False), SimpleNamespace(use_shardq=False)
    left = _FakeShardQAttn(True, caches=[first])
    middle = _FakeShardQAttn(False, caches=[first, second])
    right = _FakeShardQAttn(True, caches=[second])
    dsv41_model._finalize_shardq(
        [_FakeShardQLayer(left), _FakeShardQLayer(middle), _FakeShardQLayer(right)],
        True,
    )
    assert not any(layer.use_shardq for layer in (left, middle, right))
    assert not first.use_shardq and not second.use_shardq


@dataclass(eq=False)
class _FakeAttentionGroup:
    layer_names: list[str]
    kernel_block_size: int | None = None
    metadata_builders: list = field(default_factory=list)

    def create_metadata_builders(
        self, vllm_config, device, kernel_block_size=None, kv_cache_group=None
    ):
        self.metadata_builders = [SimpleNamespace(use_shardq=True), SimpleNamespace()]


def test_replay_builders_stay_head_sharded():
    """Replay is a microbatch for late layers: its builders must not build an
    unused ShardQ view when another layer of the model enables ShardQ."""
    from vllm.models.deepseek_v41.nvidia import model_state as dsv41_model_state

    groups = [
        [
            _FakeAttentionGroup(["main.attn", "late.attn"]),
            _FakeAttentionGroup(["other.attn"]),
        ]
    ]
    state = SimpleNamespace(vllm_config=None, device=None)
    kv_cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace()])
    copies = dsv41_model_state.DeepseekV41ModelState._copy_attn_groups(
        state, groups, kv_cache_config, {"late.attn"}
    )

    assert [group.layer_names for group in copies[0]] == [["late.attn"]]
    assert cast(Any, copies[0][0].metadata_builders[0]).use_shardq is False
    assert not hasattr(copies[0][0].metadata_builders[1], "use_shardq")


def test_short_context_fill_follows_shardq_rows():
    """The short-context top-k fill must write the compact ShardQ rows with
    their own positions, not the batch's leading rows."""
    from vllm.models.deepseek_v41.attention import _short_context_topk_rows

    positions = torch.arange(10, 20)
    metadata = SimpleNamespace(num_decode_tokens=2, num_prefill_tokens=8, prefill=None)
    rows, num_tokens = _short_context_topk_rows(positions, metadata)
    assert num_tokens == 10
    torch.testing.assert_close(rows, positions)

    metadata.prefill = SimpleNamespace(shardq_gather_indices=torch.tensor([0, 1, 5, 6]))
    rows, num_tokens = _short_context_topk_rows(positions, metadata)
    assert num_tokens == 4
    torch.testing.assert_close(rows, torch.tensor([10, 11, 15, 16]))


def test_shardq_preserves_prefill_then_decode_order(monkeypatch):
    """The ShardQ mixed-step path keeps forward_mqa's prefill-then-decode order
    and feeds each phase its own metadata and token slice."""
    from vllm.models.deepseek_v41.nvidia import flashmla

    order: list[str] = []
    captured: dict[str, dict[str, Any]] = {}

    class _FakeAttention:
        swa_cache_layer = SimpleNamespace(prefix="swa", kv_cache=None)
        compressed_cache_prefix = None
        compress_ratio = 0
        n_local_heads = 2

        def _shardq_attn_sink(self):
            return None

        def _forward_prefill(self, **kwargs):
            order.append("prefill")
            captured["prefill"] = kwargs

        def _forward_decode(self, **kwargs):
            order.append("decode")
            captured["decode"] = kwargs

    monkeypatch.setattr(
        flashmla,
        "shard_q",
        lambda q, metadata: (None, torch.empty(2, 4, 8)),
    )
    monkeypatch.setattr(
        flashmla,
        "unshard_out",
        lambda out, metadata, decode_out: torch.empty(4, 2, 8),
    )
    monkeypatch.setattr(
        flashmla,
        "copy_shardq_out",
        lambda *args: order.append("copy"),
    )

    sharded_swa = SimpleNamespace()
    shardq = SimpleNamespace(
        attn_metadata={"swa": sharded_swa},
        num_decode_tokens=2,
    )
    full_swa = SimpleNamespace(num_decode_tokens=2)
    q = torch.zeros(4, 2, 8)
    output = torch.zeros(4, 2, 8)
    flashmla.DeepseekV4FlashMLAAttention._forward_shardq(
        _FakeAttention(),
        q,
        torch.zeros(4),
        output,
        shardq,
        {"swa": full_swa},
    )
    assert order == ["prefill", "copy", "decode"]
    assert captured["prefill"]["swa_metadata"] is sharded_swa
    assert captured["prefill"]["attn_metadata"] is None
    assert captured["decode"]["swa_metadata"] is full_swa
    assert captured["decode"]["attn_metadata"] is None
    assert captured["decode"]["q"].data_ptr() == q.data_ptr()
    assert captured["decode"]["output"].data_ptr() == output.data_ptr()
    assert captured["decode"]["q"].shape == (2, 2, 8)
    assert captured["decode"]["output"].shape == (2, 2, 8)
