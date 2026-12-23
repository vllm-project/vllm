# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA/Triton unit tests for PR-2 sparse Top-K bitmap scatter & UVA H2D."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

import vllm.config as vc
import vllm.distributed.kv_transfer.kv_connector.v1.layerwise_offload as lw
import vllm.distributed.kv_transfer.kv_connector.v1.layerwise_offload.ddr_arena as lw_a
import vllm.distributed.kv_transfer.kv_connector.v1.layerwise_offload.metadata as lw_m
import vllm.distributed.kv_transfer.kv_connector.v1.layerwise_offload.mover as lw_mv
import vllm.distributed.kv_transfer.kv_connector.v1.layerwise_offload.worker as lw_w
import vllm.v1.kv_cache_interface as kvi
from tests.v1.kv_connector.unit.utils import as_single_stage
from vllm.forward_context import ForwardContext
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _cuda_cfg(
    tmp: Path, layers: list[str], ex: dict[str, object], bs: int, hdim: int
) -> tuple[vc.VllmConfig, kvi.KVCacheConfig, lw.LayerwiseOffloadConfig]:
    opt = tmp / "opt_pr2_cuda"
    opt.mkdir(parents=True, exist_ok=True)
    raw = (
        '{"architectures":["OPTForCausalLM"],"model_type":"opt","hidden_size":64,'
        '"ffn_dim":128,"num_hidden_layers":3,"num_attention_heads":2,'
        '"word_embed_proj_dim":64,"vocab_size":1000,"max_position_embeddings":2048}'
    )
    (opt / "config.json").write_text(raw, encoding="utf-8")
    cc = vc.CacheConfig(block_size=bs)
    cc.kv_cache_layout = "LBNHC"
    mc = vc.ModelConfig(
        model=str(opt), dtype=torch.float16, skip_tokenizer_init=True, max_model_len=64
    )
    sc = vc.SchedulerConfig(
        max_num_seqs=4,
        max_num_batched_tokens=64,
        max_model_len=64,
        is_encoder_decoder=False,
    )
    kt = vc.KVTransferConfig(
        kv_connector="LayerwiseOffloadConnector", kv_role="kv_both"
    )
    kt.kv_connector_extra_config = ex
    dc, pc = vc.DeviceConfig(device="cuda"), vc.ParallelConfig(tensor_parallel_size=1)
    vk: dict[str, object] = {
        "device_config": dc,
        "parallel_config": pc,
        "kv_transfer_config": kt,
    }
    vcfg = vc.VllmConfig(model_config=mc, cache_config=cc, scheduler_config=sc, **vk)
    sp = kvi.AttentionSpec(
        block_size=bs, num_kv_heads=2, head_size=hdim, dtype=torch.float16
    )
    mcf = FullAttentionManager.config()
    lcfg = {ln: kvi.KVCacheLayerConfig(mcf, sp) for ln in layers}
    kc = as_single_stage(kvi.KVCacheConfig(4, [], [kvi.KVCacheGroup.from_layers(lcfg)]))
    return vcfg, kc, lw.LayerwiseOffloadConfig.from_vllm_config(vcfg)


@pytest.mark.parametrize("hdim", [8, 5])
def test_pr2_cuda_triton_scatter_and_sparse_uva_u64_and_byte(
    tmp_path: Path, hdim: int
) -> None:
    ln, bs, nb = "layers.0.self_attn", 64, 4
    ex: dict[str, object] = {"enable_sparse_load": True, "num_ddr_blocks": 6}
    vcfg, kc, cfg = _cuda_cfg(tmp_path, [ln], ex, bs, hdim)
    gpu_kv = torch.zeros((nb, 2, bs, hdim * 2), dtype=torch.float16, device="cuda")
    arena = lw_a.DDRArena(lw_a.compute_ddr_sizing(vcfg, kc, cfg), cfg, {ln: gpu_kv})
    sp_mover = lw.SparseLayerMover(lw_mv.LayerBatchMover(torch.device("cuda")))
    try:
        view = lw_mv.build_gpu_layer_view(gpu_kv, arena.layers[ln], token_major=True)
        golden = torch.arange(1, 2 * bs * hdim * 2 + 1, dtype=torch.uint8)
        golden = golden.view(2, bs, hdim * 2) % 250 + 1
        arena.layers[ln].view_4d[2].copy_(golden)
        mask = torch.zeros((1, 2, 2), dtype=torch.int32, device="cuda")
        span = lw_m.RequestLoadSpan("r", 0, 1, bs, 1, force_full=False)
        topk = torch.tensor([[5, 31, 63]], dtype=torch.int32, device="cuda")
        r2s = torch.tensor([0], dtype=torch.int32, device="cuda")
        skw: dict[str, object] = {"row_to_span": r2s, "sparse_spans": [(span, 0)]}
        skw["spec"], sem = arena.layers[ln].spec, lw.TopKIndexSemantics.TOKEN_ROW
        lw.scatter_topk_to_bitmap_i32(topk, mask, **skw, semantics=sem)
        ev = sp_mover.launch_sparse_h2d(
            view, [2], [1], mask, urgent=True, collect_popcount_stats=True
        )
        assert ev is not None
        sp_mover.batch_mover.current_compute_stream().wait_event(ev)
        sp_mover.flush_stats()
        torch.accelerator.synchronize()
        gpu_u8 = gpu_kv[1].view(torch.uint8).cpu()
        assert all(torch.equal(gpu_u8[:, st], golden[:, st]) for st in (5, 31, 63))
        assert torch.count_nonzero(gpu_u8[:, :5]) == 0
        assert sp_mover.total_sparse_states_copied == 6
    finally:
        arena.close()


def test_pr2_cuda_delta_ge_b_deferred_multistream_fencing(tmp_path: Path) -> None:
    layers = [f"layers.{i}.self_attn" for i in range(3)]
    ex: dict[str, object] = {"enable_layerwise_reuse": True, "num_layerwise_rooms": 2}
    ex.update(prefetch_window_layers=1, enable_sparse_load=True, num_ddr_blocks=6)
    ex["sparse_producer_map"] = {layers[2]: "layers.0.indexer.k_cache"}
    vcfg, kc, cfg = _cuda_cfg(tmp_path, layers, ex, 16, 8)
    w = lw_w.LayerwiseOffloadWorker(vcfg, kc, cfg)
    tkw: dict[str, object] = {"dtype": torch.float16, "device": "cuda"}
    caches = {ln: torch.zeros((4, 2, 16, 16), **tkw) for ln in layers}
    w.register_kv_caches(caches)
    try:
        assert w.arena is not None
        w.arena.layers[layers[2]].view_4d[1].fill_(7)
        sp = [lw_m.RequestLoadSpan("r0", 0, 1, 32, 1, force_full=False)]
        gp = lw_m.GroupLoadPlan(0, [1], [2], request_spans=sp)
        md = lw_m.LayerwiseOffloadMetadata(1, {0: gp}, {}, {"r0": (32, 1)})
        w.bind_connector_metadata(md)
        w.start_load_kv(ForwardContext({}, {}, {}), request_ids=["r0"])
        topk = torch.tensor([[4]], dtype=torch.int32, device="cuda")
        w.on_indexer_topk_ready("layers.0.indexer.k_cache", topk, None)
        bundle = w._deferred_sparse_loads.get(layers[2])
        assert bundle is not None and bundle.mask_slot.pending_consumers == 1
        for i in (0, 1):
            w.wait_for_layer_write(layers[i])
            w.wait_for_layer_load(layers[i])
            w.save_kv_layer(layers[i], caches[layers[i]], None)  # type: ignore[arg-type]
        w.wait_for_layer_load(layers[2])
        torch.accelerator.synchronize()
        assert bundle.mask_slot.pending_consumers == 0
        assert torch.all(caches[layers[2]][2, :, 4].view(torch.uint8) == 7)
        assert torch.count_nonzero(caches[layers[2]][2, :, :4]) == 0
    finally:
        w.shutdown()
