# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from tests.models.inkling.test_eplb import make_moe as make_moe
from tests.models.inkling.test_eplb import make_tp8_moe
from tests.v1.spec_decode.utils import fake_speculative_config
from vllm.distributed.eplb.eplb_state import compute_logical_maps
from vllm.distributed.eplb.local_dispatch import (
    LocalDispatch,
    pack_local_split_descriptor,
)
from vllm.model_executor.layers.fused_moe.config import FUSED_MOE_UNQUANTIZED_CONFIG
from vllm.platforms import current_platform


@pytest.mark.parametrize("mode", ["target", "draft", "ubatch"])
def test_inkling_k0_with_mtp(make_moe, monkeypatch, mode):
    def dispatch(ids, mapping, record, cutoff, rank, load, counts, chunks, q0, out):
        assert record and cutoff == 2 and load.shape == (8, 32)
        out.copy_(mapping[ids, 0])
        load.add_(torch.bincount(out[:2].flatten(), minlength=256).view_as(load))
        counts.copy_(torch.bincount(out.flatten(), minlength=256).view_as(load)[rank])

    monkeypatch.setattr(
        torch.ops._moe_C, "eplb_local_split_dispatch", dispatch, raising=False
    )
    model, config = make_tp8_moe(make_moe, monkeypatch, 0)
    config.parallel_config.eplb_config.policy = "default"
    config.speculative_config = fake_speculative_config(method="mtp")
    if mode == "draft":
        config.model_config.runner_type = "draft"
    config.parallel_config.enable_dbo = mode == "ubatch"
    model._init_moe(config, model.mlps)
    (layer,) = model.moe_layers
    router = layer.router
    inverse, replicas = compute_logical_maps(torch.arange(256).view(1, -1), 256)
    load = torch.zeros(1, 256, dtype=torch.int32)
    model.set_eplb_state(load, inverse, replicas)
    if mode != "target":
        assert layer.router is router
        return

    inverse.copy_(inverse.roll(32, 1))
    layer.eplb_state.should_record_tensor = torch.tensor(True)
    layer.eplb_state.num_unpadded_tokens_tensors = [torch.tensor(2, dtype=torch.int32)]
    x = torch.arange(6) + torch.tensor([[0], [32], [0]])
    weights, out = layer.router.select_experts(x, x)
    prepare = layer.routed_experts.quant_method.moe_kernel.prepare_finalize
    args = x, weights, out, 256, None, False, FUSED_MOE_UNQUANTIZED_CONFIG
    meta = prepare.prepare(*args)[2]
    assert torch.equal(out, (x - 32) % 256)
    assert load.sum() == 12 and load[0, :6].eq(1).all()
    assert meta.expert_num_tokens[:6].eq(2).all()
    assert prepare.prepare(*args)[2] is None


def test_split_descriptor_rejects_same_host():
    inverse, _ = compute_logical_maps(torch.arange(272) % 256, 256)
    inverse[0, 1] = 1
    with pytest.raises(ValueError, match="distinct hosts"):
        pack_local_split_descriptor(inverse, 34)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="requires CUDA")
@pytest.mark.parametrize(
    "extra,record_all", [(0, False), (0, True), (8, False), (16, False)]
)
def test_local_split_graph_replay(extra, record_all):
    current_platform.import_kernels()
    width = 32 + extra // 8
    rows = torch.arange(256).view(8, 32).roll(1, 0)
    live = torch.cat((rows, rows[:, : width - 32].roll(-1, 0)), 1)
    inverse, _ = compute_logical_maps(live.flatten(), 256)
    initial = torch.full_like(inverse, -1)
    initial[:, 0] = torch.arange(256)

    def descriptor(mapping):
        return pack_local_split_descriptor(mapping, width) if extra else mapping

    # Three disjoint host pairs. Five tiles split 3:2 in physical slot order.
    hot = torch.tensor([0, 64, 128])
    ids = torch.full((513, 6), -1, dtype=torch.int32)
    ids[:, :3] = hot
    expected = ids.clone()
    expected[:, :3] = inverse[hot, 0]
    if extra:
        expected[384:, :3] = inverse[hot, 1]

    def histogram(out):
        return torch.bincount(out[out >= 0], minlength=8 * width).int()

    with torch.cuda.stream(torch.cuda.Stream()):
        x = ids.cuda()
        mapping = descriptor(initial).cuda()
        record = torch.tensor(False, device="cuda")
        cutoff = torch.tensor(len(ids), device="cuda", dtype=torch.int32)
        load = torch.full((8, 8 * width), 7, device="cuda", dtype=torch.int32)
        layers = [
            LocalDispatch(mapping, rank, width, 8192, record_all=record_all)
            for rank in range(8)
        ]
        counts = [layer.counts for layer in layers]

        def route():
            return [layer(x, record, cutoff, row) for layer, row in zip(layers, load)]

        route()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            outputs = route()

        graph.replay()
        assert torch.equal(torch.stack(outputs).cpu(), ids.expand(8, -1, -1))
        assert torch.equal(torch.cat(counts).cpu(), histogram(ids))
        assert load.eq(7).all()

        mapping.copy_(descriptor(inverse))
        record.fill_(True)
        cutoff.fill_(450)
        graph.replay()
        assert torch.equal(torch.stack(outputs).cpu(), expected.expand(8, -1, -1))
        assert torch.equal(torch.cat(counts).cpu(), histogram(expected))
        recorded = histogram(expected[:450])
        totals = (
            recorded.expand(8, -1)
            if record_all
            else torch.block_diag(*recorded.chunk(8))
        )
        assert torch.equal(load.cpu(), 7 + totals)
