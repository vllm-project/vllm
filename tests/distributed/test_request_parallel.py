# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.distributed.request_parallel import RequestPlan


def test_local_only():
    assert RequestPlan.build([[8, 0, 8], [8, 0, 8]], 0) is None
    assert RequestPlan.build([[8, 0, 0], [2, 0, 0]], 1) is None


def _run(rank, url):
    dist.init_process_group("gloo", init_method=url, world_size=3, rank=rank)
    try:
        for batches, counts in [
            ([[1, 0, 0], [13, 2, 10], [1, 0, 0]], [5, 5, 5]),
            ([[7, 0, 5], [1, 0, 0], [7, 1, 6]], [5, 5, 5]),
            ([[0, 0, 0], [9, 1, 2], [1, 0, 0]], [2, 7, 1]),
        ]:
            plan = RequestPlan.build(batches, rank)
            assert plan is not None and plan.counts == counts
            rows, start, length = batches[rank]
            x = (torch.arange(rows) + rank * 100).reshape(-1, 1)
            group = dist.group.WORLD
            work = plan.exchange(x, group, restore=False)
            assert len(work) == counts[rank]
            # A helper can have local padding between spans from two owners.
            # Compare the locally reconstructed mask to real peer transfers.
            mask = torch.arange(rows) >= start + length
            expected = plan.exchange(mask, group, restore=False)
            assert torch.equal(plan.remap_padding(mask, rank), expected)
            result = plan.exchange(work * 2 + rank, group, restore=True)
            workers = result - x * 2
            assert (workers[:start] == rank).all()
            assert (workers[start + length :] == rank).all()
            assert int((workers != rank).sum()) == max(0, rows - counts[rank])
    finally:
        dist.destroy_process_group()


def test_mixed_batch_round_trip(tmp_path):
    mp.spawn(_run, args=((tmp_path / "store").as_uri(),), nprocs=3)


def _gpu_round_trip(rank, url):
    from vllm.models.deepseek_v32.nvidia.request_parallel import share_kv

    torch.accelerator.set_device_index(rank)
    dist.init_process_group("nccl", init_method=url, world_size=8, rank=rank)
    try:
        for owner in range(8):
            batches = [[32, 0, 0] for _ in range(8)]
            batches[owner] = [4128, 16, 4096]
            plan = RequestPlan.build(batches, rank)
            assert plan is not None and plan.counts == [544] * 8
            x = torch.randn(batches[rank][0], 6144, device="cuda", dtype=torch.bfloat16)
            work = plan.exchange(x, dist.group.WORLD, restore=False)
            assert work.shape == (544, 6144)
            result = plan.exchange(work, dist.group.WORLD, restore=True)
            torch.testing.assert_close(x, result, rtol=0, atol=0)

            # Non-contiguous pages, a 65-token prefix, and a partial last page.
            plan.pages = ((owner, 1, 4161),)
            pages = torch.arange(66, device="cuda", dtype=torch.int32).flip(0)
            table = torch.stack((pages.flip(0), pages))
            cache = torch.zeros(132, 64, 576, device="cuda", dtype=torch.uint8)[::2]
            cache.copy_((pages + rank)[:, None, None])
            before = cache.clone()
            replicas = share_kv(plan, cache, table, dist.group.WORLD)
            torch.testing.assert_close(cache, before)
            if rank == owner:
                assert not replicas
            else:
                expected = (pages.flip(0) + owner).to(torch.uint8)
                torch.testing.assert_close(
                    replicas[owner], expected[:, None, None].expand_as(cache)
                )

        # Two owners, a helper taking both spans, and uninvolved ranks.
        batches = [[12, 0, 12], [14, 0, 14], [2, 0, 0], [4, 0, 0]]
        batches += [[8, 0, 0]] * 4
        plan = RequestPlan.build(batches, rank)
        assert plan is not None
        plan.pages = ((0, 0, 65), (1, 1, 129))
        replicas = share_kv(plan, cache, table, dist.group.WORLD)
        assert set(replicas) == {2: {0, 1}, 3: {1}}.get(rank, set())
        for owner, replica in replicas.items():
            count = 2 + owner
            expected = (pages[table[owner, :count].long()] + owner).to(torch.uint8)
            torch.testing.assert_close(
                replica, expected[:, None, None].expand(count, 64, 576)
            )
    finally:
        dist.destroy_process_group()


def test_nccl_prefill_each_owner(tmp_path):
    if not dist.is_nccl_available() or torch.accelerator.device_count() < 8:
        pytest.skip("requires eight CUDA devices and NCCL")
    mp.spawn(_gpu_round_trip, args=((tmp_path / "store").as_uri(),), nprocs=8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA indexer metadata")
def test_indexer_keeps_absolute_causal_bounds():
    from vllm.models.deepseek_v32.nvidia.request_parallel import (
        borrowed_index_metadata,
        retained_index_metadata,
    )
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerMetadata,
        DeepseekV32IndexerPrefillMetadata,
        build_prefill_chunk_metadata,
    )

    # The first helper receives positions 100..103. Later helpers own
    # the rest of this prefill, so the replica extends past this slice.
    positions = torch.arange(100, 104, device="cuda")
    borrowed = borrowed_index_metadata(positions, 112, 2)
    chunk = borrowed.prefill.chunks[0]
    assert chunk.cu_seqlen_ks.tolist() == [0] * 4
    assert chunk.cu_seqlen_ke.tolist() == [101, 102, 103, 104]
    assert chunk.block_table.tolist() == [[0, 1]]

    # Two decode rows, ten prefill rows and a following three-row prompt.
    # Removing the six donated rows must preserve the following prompt.
    plan = RequestPlan.build([[15, 2, 10], [3, 0, 0]], 0)
    assert plan is not None
    starts = torch.tensor([0, 1, 2, 12, 15], dtype=torch.int32)
    seq = torch.tensor([7, 9, 10, 3], dtype=torch.int32)
    table = torch.arange(4, device="cuda", dtype=torch.int32)[:, None]
    source = build_prefill_chunk_metadata(
        2, 4, starts.to("cuda"), starts, seq.to("cuda"), seq.to("cuda"), seq, table, 1
    )
    assert source is not None
    owner = DeepseekV32IndexerMetadata(
        seq_lens=seq.to("cuda"),
        max_seq_len=10,
        slot_mapping=torch.arange(15, device="cuda"),
        num_decodes=2,
        num_decode_tokens=2,
        num_prefills=2,
        num_prefill_tokens=13,
        prefill=DeepseekV32IndexerPrefillMetadata([source], 10),
        block_table=table,
    )
    kept = retained_index_metadata(owner, plan, 0)
    first, last = kept.prefill.chunks
    assert (first.token_start, first.token_end) == (2, 6)
    assert (last.token_start, last.token_end) == (6, 9)
    assert first.cu_seqlen_ke.tolist() == [1, 2, 3, 4]
    assert last.cu_seqlen_ks.tolist() == [10, 10, 10]
    assert last.cu_seqlen_ke.tolist() == [11, 12, 13]
    assert source.token_end == 15


def test_plan_before_graph_padding(monkeypatch):
    from types import SimpleNamespace

    import vllm.distributed
    from vllm.distributed.request_parallel import plan_batch

    dp = SimpleNamespace(world_size=8, rank_in_group=7, cpu_group=None)
    monkeypatch.setattr(vllm.distributed, "get_dp_group", lambda: dp)

    def gather(peers, local, group):
        for peer in peers[:-1]:
            peer.copy_(torch.tensor([9, 0, 0, 0, 0]))
        peers[-1].copy_(local)

    monkeypatch.setattr(dist, "all_gather", gather)
    batch = SimpleNamespace(
        num_scheduled_tokens=[3584],
        query_start_loc_np=[0, 3584],
        is_prefilling_np=[True],
        num_computed_prefill_tokens_np=[512],
        dp_graph_num_tokens=4096,
        dp_graph_dummy=False,
        num_tokens=3584,
        num_tokens_after_padding=4096,
    )
    plan = plan_batch(batch, mla=True)
    assert plan is not None
    assert sum(plan.send) == 3584
    assert sum(plan.counts) == 3584 + 7 * 9
    assert max(plan.counts) == 456
    assert plan.pages == ((7, 0, 4096),)


@pytest.mark.parametrize("fail", [False, True])
def test_graph_replay_restores_owner_buffers(monkeypatch, fail):
    from types import SimpleNamespace

    from vllm import envs
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import (
        BatchDescriptor,
        ForwardContext,
        get_forward_context,
        override_forward_context,
    )
    from vllm.model_executor.layers.fused_moe.router.base_router import (
        get_moe_padding_mask,
    )
    from vllm.models.deepseek_v32.nvidia import request_parallel as rp

    monkeypatch.setattr(envs, "VLLM_MOE_SKIP_PADDING", True)
    ids = torch.arange(8)
    positions = ids + 100
    mask = ids >= 1
    ctx = ForwardContext(
        {}, {}, {}, is_padding=mask, batch_descriptor=BatchDescriptor(8)
    )
    plan = RequestPlan.build([[1, 0, 0], [5, 0, 5]], 0)
    assert plan is not None
    inputs = dict(
        input_ids=ids, positions=positions, inputs_embeds=None, request_plan=plan
    )

    class Layout:
        rank = 0

        def __init__(self, plan, pos):
            self.positions = torch.cat([pos, torch.tensor([8, 9])])

        def distribute(self, values):
            return torch.cat([values, torch.tensor([50, 51])])

        def restore(self, hidden):
            assert hidden.tolist() == [0, 50, 51]
            return hidden[:1].clone() + 7

    class Manager:
        def dispatch(self, reqs, tokens, uniform, loras):
            assert tokens == 3
            return SimpleNamespace(cg_mode=CUDAGraphMode.PIECEWISE, num_tokens=4)

        def run_pw_graph(self, model, staged):
            active = get_forward_context()
            assert active.batch_descriptor.num_tokens == 4
            assert active.dp_metadata.num_tokens_across_dp_cpu.tolist() == [4, 4]
            assert staged["positions"].tolist() == [100, 8, 9, 0]
            assert staged["input_ids"].data_ptr() == ids.data_ptr()
            assert get_moe_padding_mask(4).tolist() == [False, False, False, True]
            if fail:
                raise RuntimeError("replay failed")
            return staged["input_ids"]

    monkeypatch.setattr(rp, "DistributedMLA", Layout)
    with override_forward_context(ctx):
        run = rp.GlmDsaModelState.run_pw_graph
        if fail:
            with pytest.raises(RuntimeError, match="replay failed"):
                run(None, Manager(), None, inputs)
        else:
            assert run(None, Manager(), None, inputs).tolist() == [7] + [0] * 7
        assert get_forward_context() is ctx
    assert torch.equal(ids, torch.arange(8))
    assert torch.equal(positions, ids + 100)
    assert torch.equal(mask, ids >= 1)


def test_graph_cache_uses_live_owner_slots(monkeypatch):
    from types import SimpleNamespace

    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.models.deepseek_v32 import attention

    layer = SimpleNamespace(
        layer_name="mla", indexer=SimpleNamespace(k_cache=SimpleNamespace(prefix="idx"))
    )
    # Three live rows in a four-row bucket. The owner receives five rows.
    query = torch.arange(4).view(4, 1)
    slots = {"mla": torch.arange(5), "idx": torch.arange(5) + 10}

    def restore(packed):
        assert packed.shape == (3, 3)
        return torch.cat([packed, packed[:2]])

    layout = SimpleNamespace(
        positions=query[:3, 0], owner_positions=torch.arange(5), restore=restore
    )
    ctx = ForwardContext({}, {}, slots, additional_kwargs={"request_layout": layout})
    calls = []

    def writer(pos, q, weight, eps, kv, kw, keps, rope, cos, index, **kwargs):
        calls.append(len(pos))
        assert len(q) == 0
        assert kwargs["slot_mapping"] is slots["mla"]
        assert kwargs["indexer_slot_mapping"] is slots["idx"]
        assert kv[:, 0].tolist() == [0, 1, 2, 0, 1]
        assert torch.equal(rope, kv + 4)
        assert torch.equal(index, kv + 8)
        assert kwargs["kv_c_out"].shape == kwargs["k_pe_out"].shape == kv.shape

    monkeypatch.setattr(attention, "fused_norm_rope", writer)
    with override_forward_context(ctx):
        attention.DeepseekV32Attention._write_graph_cache(
            layer,
            query[:, 0],
            query,
            None,
            0.0,
            query,
            None,
            0.0,
            query + 4,
            None,
            query + 8,
            slot_mapping=None,
            indexer_slot_mapping=None,
        )
    assert calls == [5]


def test_small_graph_skips_plan_collective():
    from types import SimpleNamespace

    from vllm.distributed.request_parallel import plan_batch

    # No process group exists. Local token counts alone are never sufficient.
    assert plan_batch(SimpleNamespace(dp_graph_num_tokens=128), mla=True) is None


def test_no_exchange_if_sharding_cannot_shrink_graph():
    from types import SimpleNamespace

    from vllm.config import CUDAGraphMode
    from vllm.models.deepseek_v32.nvidia.request_parallel import GlmDsaModelState

    plan = RequestPlan.build([[4096, 0, 4096], [2048, 0, 0]], 0)
    assert plan is not None
    inputs = dict(positions=torch.arange(4096), request_plan=plan)

    class Manager:
        def dispatch(self, reqs, tokens, uniform, loras):
            assert tokens == 3072
            return SimpleNamespace(cg_mode=CUDAGraphMode.PIECEWISE, num_tokens=4096)

        def run_pw_graph(self, model, staged):
            assert "request_plan" not in staged
            return staged["positions"]

    result = GlmDsaModelState.run_pw_graph(None, Manager(), None, inputs)
    assert result is inputs["positions"]
    assert inputs["request_plan"] is plan


@pytest.mark.parametrize("skip", [False, True])
def test_borrowed_rows_are_routed_on_an_idle_helper(monkeypatch, skip):
    from vllm import envs
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.model_executor.layers.fused_moe.router.base_router import (
        get_moe_padding_mask,
    )

    monkeypatch.setattr(envs, "VLLM_MOE_SKIP_PADDING", skip)
    plan = RequestPlan.build([[7, 0, 5], [1, 0, 0], [7, 1, 6]], 1)
    assert plan is not None
    dummy = torch.ones(1, dtype=torch.bool)
    plan.eager_padding = plan.remap_padding(dummy, 1)
    ctx = ForwardContext({}, {}, {}, is_padding=dummy)
    with override_forward_context(ctx):
        with pytest.raises(RuntimeError, match="mlp failed"), plan.eager_context():
            mask = get_moe_padding_mask(5)
            if skip:
                assert mask.tolist() == [False, False, True, False, False]
            else:
                assert mask is None
            raise RuntimeError("mlp failed")
        assert ctx.is_padding is dummy
        assert ctx.dp_metadata is None


def _multi_port_config(monkeypatch, nodes):
    from types import SimpleNamespace

    from vllm import envs
    from vllm.distributed import parallel_state

    monkeypatch.setattr(parallel_state, "get_node_count", lambda: nodes)
    monkeypatch.setattr(envs, "VLLM_MOE_SKIP_PADDING", True)
    parallel = SimpleNamespace(
        data_parallel_size=8,
        data_parallel_size_local=1,
        data_parallel_external_lb=True,
        enable_expert_parallel=True,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        use_ubatching=False,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=True),
        parallel_config=parallel,
        lora_config=None,
        speculative_config=None,
    )
    model = SimpleNamespace(specialized_decode=None)
    return config, model


@pytest.mark.parametrize("nodes", [1, 2])
def test_multi_port_locality(monkeypatch, nodes):
    from vllm.distributed.request_parallel import validate_config

    config, model = _multi_port_config(monkeypatch, nodes)
    if nodes == 1:
        validate_config(config, model)
    else:
        with pytest.raises(ValueError, match="single-node"):
            validate_config(config, model)


def test_single_prefill_can_borrow_idle_graph_ranks(monkeypatch):
    from types import SimpleNamespace

    import vllm.distributed
    from vllm.distributed.request_parallel import plan_batch

    dp = SimpleNamespace(world_size=8, rank_in_group=1, cpu_group=None)
    monkeypatch.setattr(vllm.distributed, "get_dp_group", lambda: dp)

    def gather(peers, local, group):
        assert local.tolist() == [0, 0, 0, 0, 0]
        peers[0].copy_(torch.tensor([4096, 0, 4096, 0, 0]))
        for peer in peers[1:]:
            peer.copy_(local)

    monkeypatch.setattr(dist, "all_gather", gather)
    batch = SimpleNamespace(
        dp_graph_dummy=True,
        dp_graph_num_tokens=4096,
        num_tokens_after_padding=4096,
        num_tokens=4096,
        num_scheduled_tokens=[4096],
        is_prefilling_np=[False],
    )
    plan = plan_batch(batch, mla=True)
    assert plan is not None
    assert plan.counts == [512] * 8
    assert sum(plan.send) == 0
    assert plan.receive == [512] + [0] * 7


def test_mtp_requires_mla_graphs_and_final_hidden_states(monkeypatch):
    from types import SimpleNamespace

    from vllm.config import CUDAGraphMode
    from vllm.distributed.request_parallel import validate_config

    config, model = _multi_port_config(monkeypatch, 1)
    config.speculative_config = SimpleNamespace(
        method="mtp", uses_aux_hidden_states=False
    )
    with pytest.raises(ValueError, match="MTP"):
        validate_config(config, model)
    config.model_config.enforce_eager = False
    config.additional_config = {"request_parallel": "mla"}
    config.compilation_config = SimpleNamespace(
        use_breakable_cudagraph=True, cudagraph_mode=CUDAGraphMode.PIECEWISE
    )
    validate_config(config, model)
    config.speculative_config.uses_aux_hidden_states = True
    with pytest.raises(ValueError, match="MTP"):
        validate_config(config, model)
    config.speculative_config = SimpleNamespace(method="ngram")
    with pytest.raises(ValueError, match="MTP"):
        validate_config(config, model)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA sparse MLA")
def test_rp_sparse_dispatch_matches_wrapper(monkeypatch):
    from types import SimpleNamespace

    decode = pytest.importorskip("flashinfer.decode")
    from vllm.v1.attention.backends.mla import flashinfer_mla_sparse as fi

    device = torch.device("cuda", torch.accelerator.current_device_index())
    if fi._rp_mla_dispatch(device) is None:
        pytest.skip("Requires the validated FlashInfer TRT-LLM runner")

    impl = SimpleNamespace(
        use_prims_ts=False,
        _prepare_mqa_kernel=lambda layer, device: None,
        _workspace_buffer=torch.zeros(128 << 20, dtype=torch.uint8, device=device),
        bmm1_scale=0.04,
        bmm2_scale=1.0,
        qk_nope_head_dim=192,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        is_nope_mla=False,
        need_to_return_lse_for_decode=False,
        index_group=None,
    )
    q = torch.randn(32, 64, 576, device=device).to(torch.float8_e4m3fn)
    kv = torch.randn(32, 64, 576, device=device).to(q.dtype)
    slots = torch.arange(2048, device=device, dtype=torch.int32).repeat(32, 1)
    lengths = torch.full((32,), 2048, device=device, dtype=torch.int32)
    run = fi.FlashInferMLASparseImpl.run_sparse_mqa
    args = (impl, q, kv, slots, lengths)
    ref, _ = run(*args, layer=None, block_size=64, is_decode=False)

    def unexpected_wrapper(**kwargs):
        pytest.fail("RP fell back to the public wrapper")

    monkeypatch.setattr(
        decode, "trtllm_batch_decode_with_kv_cache_mla", unexpected_wrapper
    )
    target = torch.empty_like(ref)
    actual, _ = run(
        *args,
        layer=None,
        block_size=64,
        is_decode=False,
        rp_prefill=True,
        rp_output=target,
    )
    assert actual.data_ptr() == target.data_ptr()
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)


def test_rp_physical_slots_respect_owner_layout(monkeypatch):
    from types import SimpleNamespace

    from vllm.models.deepseek_v32.nvidia import request_parallel as rp
    from vllm.v1.attention.backends.mla import sparse_utils

    layout = object.__new__(rp.DistributedMLA)
    layout.plan = SimpleNamespace(send=[1], receive=[1])
    layout.rank = 0
    layout.group = None
    layout.indices = torch.zeros((1, 128), dtype=torch.int32)
    layout.physical_indices = {}
    monkeypatch.setattr(rp, "share_kv", lambda *args: {})
    calls = []

    def convert(ids, table, indices, **kwargs):
        calls.append(table)
        return table, ids

    monkeypatch.setattr(
        sparse_utils, "triton_convert_req_index_to_global_index", convert
    )
    impl = SimpleNamespace(run_sparse_mqa=lambda *args, **kwargs: (args[2], None))
    layer = SimpleNamespace(impl=impl)
    cache = torch.empty(2, 64, 576)
    q = torch.zeros(1)

    def metadata(page):
        return SimpleNamespace(
            req_id_per_token=torch.zeros(1),
            block_size=64,
            block_table=torch.tensor([page]),
        )

    meta = metadata(1)
    for _ in range(2):
        assert layout.attend(layer, q, cache, meta).item() == 1
    view = metadata(1)
    view.block_table = meta.block_table.view_as(meta.block_table)
    assert layout.attend(layer, q, cache, view).item() == 1
    assert len(calls) == 1
    meta = metadata(0)
    assert layout.attend(layer, q, cache, meta).item() == 0
    layout.attend(layer, q, torch.empty(2, 128, 576)[:, :64], meta)
    assert len(calls) == 3


@pytest.mark.parametrize(
    ("mode", "supported"),
    [
        ("PIECEWISE", True),
        ("FULL_AND_PIECEWISE", True),
        ("FULL", False),
        ("FULL_DECODE_ONLY", False),
    ],
)
def test_rp_requires_piecewise_mixed_batches(monkeypatch, mode, supported):
    from types import SimpleNamespace

    from vllm.config import CUDAGraphMode
    from vllm.distributed.request_parallel import validate_config

    config, model = _multi_port_config(monkeypatch, 1)
    config.model_config.enforce_eager = False
    config.additional_config = {"request_parallel": "mla"}
    config.speculative_config = SimpleNamespace(
        method="mtp", uses_aux_hidden_states=False
    )
    config.compilation_config = SimpleNamespace(
        use_breakable_cudagraph=True, cudagraph_mode=CUDAGraphMode[mode]
    )
    if supported:
        validate_config(config, model)
    else:
        with pytest.raises(ValueError, match="PIECEWISE"):
            validate_config(config, model)


def test_rp_skip_planning_only_on_full_replay(monkeypatch):
    from types import SimpleNamespace

    from vllm.models.deepseek_v32.nvidia import request_parallel as rp

    state = object.__new__(rp.GlmDsaModelState)
    state.rope_state = None
    state.request_parallel = "mla"
    state.mla = True
    batch = SimpleNamespace(dp_full_decode=True)
    plan = object()
    monkeypatch.setattr(rp, "plan_batch", lambda batch, mla: plan)
    assert state.prepare_inputs(batch, None) == {}
    batch.dp_full_decode = False
    assert state.prepare_inputs(batch, None) == {"request_plan": plan}


@pytest.mark.skipif(
    torch.version.cuda is None or not torch.cuda.is_available(),
    reason="requires CUDA sparse indexer",
)
def test_borrowed_topk_with_cached_prefix(workspace_init):
    """A helper must recover the causal top-k scores even with ties at k."""
    import vllm.model_executor.layers.sparse_attn_indexer as indexer
    from vllm import _custom_ops as ops
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.models.deepseek_v32.nvidia.request_parallel import borrowed_index_metadata
    from vllm.utils.deep_gemm import mqa_logits_use_mx_scales

    if torch.cuda.get_device_capability()[0] not in (9, 10):
        pytest.skip("requires Hopper or Blackwell DeepGEMM")

    # An earlier chunk is cached. The helper straddles the top-k cutoff,
    # and the replica also contains later tokens belonging to another helper.
    topk, length, block = 2048, 2304, 64
    positions = torch.arange(1984, 2112, device="cuda")
    meta = borrowed_index_metadata(positions, length, length // block)
    slots = torch.arange(length, device="cuda")
    # Repeated, exactly representable scores. Each query selects one of two
    # complementary rankings, so mixing up query rows also fails this test.
    scores = (slots % 8 + 1).float()
    keys = torch.zeros(length, 128, device="cuda", dtype=torch.bfloat16)
    keys[:, 0] = scores
    keys[:, 1] = 9 - scores
    cache = torch.zeros(length // block, block, 132, device="cuda", dtype=torch.uint8)
    fmt = "mxfp8" if mqa_logits_use_mx_scales() else "ue8m0"
    ops.indexer_k_quant_and_cache(keys, cache, slots, 128, fmt)
    query = torch.zeros(len(positions), 32, 128, device="cuda")
    query[torch.arange(len(positions), device="cuda"), 0, positions % 2] = 1
    weights = torch.ones(len(positions), 32, device="cuda")
    indices = torch.empty(len(positions), topk, device="cuda", dtype=torch.int32)

    with override_forward_context(ForwardContext({}, {"index": meta}, {})):
        indexer.sparse_attn_indexer(
            hidden_states=query[:, 0],
            k_cache_prefix="index",
            kv_cache=cache,
            q_quant=query.to(torch.float8_e4m3fn),
            q_scale=None,
            k=None,
            weights=weights,
            quant_block_size=128,
            scale_fmt=fmt,
            topk_tokens=topk,
            head_dim=128,
            max_model_len=length,
            total_seq_lens=length,
            topk_indices_buffer=indices,
            skip_k_cache_insert=True,
            use_pcp=False,
            pcp_shard_decode_requests=False,
            dense_mha_metadata_layer_name="",
        )

    assert ((indices >= -1) & (indices <= positions[:, None])).all()
    ordered = indices.sort().values
    assert ((ordered[:, 1:] < 0) | (ordered[:, 1:] != ordered[:, :-1])).all()
    # A tied key may replace another with the same score. Require the full
    # score multiset, including the number of valid keys before the cutoff.
    reference = torch.where(positions[:, None] % 2 == 0, scores, 9 - scores)
    reference.masked_fill_(slots > positions[:, None], -torch.inf)
    selected = reference.gather(1, indices.clamp_min(0).long())
    selected.masked_fill_(indices == -1, -torch.inf)
    assert torch.equal(
        selected.sort(descending=True).values, reference.topk(topk).values
    )


@pytest.mark.parametrize("mode", [True, "mla"])
def test_glm_loop_rejects_unsupported_request_parallel(mode):
    """The multimodal wrapper must not silently bypass the prefill planner."""
    from types import SimpleNamespace

    from vllm.model_executor.models.config import GlmLoopForCausalLMConfig

    config = SimpleNamespace(additional_config={"request_parallel": mode})
    with pytest.raises(ValueError, match="GLM-5.4 does not support request_parallel"):
        GlmLoopForCausalLMConfig.verify_and_update_config(config)


def test_request_parallel_modes():
    from vllm.distributed.request_parallel import request_parallel_mode

    for supports_mla in (True, False):
        assert request_parallel_mode({}, supports_mla=supports_mla) is False
        for enabled in (False, True):
            config = {"request_parallel": enabled}
            assert request_parallel_mode(config, supports_mla=supports_mla) is enabled
        with pytest.raises(ValueError, match="request_parallel"):
            request_parallel_mode(
                {"request_parallel": "false"}, supports_mla=supports_mla
            )

    config = {"request_parallel": "mla"}
    assert request_parallel_mode(config, supports_mla=True) == "mla"
    with pytest.raises(ValueError, match="true or false"):
        request_parallel_mode(config, supports_mla=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA query normalization")
def test_sharded_query_norm_matches_fused():
    from vllm.models.deepseek_v32.common.kernels import fused_norm_rope, query_rms_norm

    # Q is a non-contiguous view into the joint projection. Compare the
    # standalone helper computation against the owner's native fused kernel.
    rng = torch.Generator(device="cuda").manual_seed(42)
    rows, dim = 513, 1536
    projection = torch.randn(
        rows, dim + 576, device="cuda", dtype=torch.bfloat16, generator=rng
    )
    q, kv, rope = projection.split([dim, 512, 64], dim=1)
    weight = torch.randn(dim, device="cuda", dtype=torch.bfloat16, generator=rng)
    expected = fused_norm_rope(
        torch.arange(rows, device="cuda"),
        q,
        weight,
        1e-6,
        kv,
        torch.ones_like(kv[0]),
        1e-6,
        rope,
        torch.empty_like(rope),
        None,
        None,
        None,
        1e-6,
        None,
        torch.empty(rows, 2048, device="cuda", dtype=torch.int32),
        has_indexer=False,
    )
    actual = torch.cat([query_rms_norm(x, weight, 1e-6) for x in q.split(256)])
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
