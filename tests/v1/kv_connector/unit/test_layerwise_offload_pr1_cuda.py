# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA-only unit tests for LayerBatchMover and LayerwiseOffloadWorker streams."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for PR-1 CUDA tests"
)


def _setup(
    tmp_path: Path, layers: list[str], extra: dict[str, Any] | None = None
) -> tuple[Any, Any, Any]:
    opt = tmp_path / "opt_cuda"
    opt.mkdir(parents=True, exist_ok=True)
    opt_cfg = {
        "architectures": ["OPTForCausalLM"],
        "model_type": "opt",
        "hidden_size": 64,
        "ffn_dim": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "word_embed_proj_dim": 64,
        "vocab_size": 1000,
        "max_position_embeddings": 2048,
        "do_layer_norm_before": True,
    }
    (opt / "config.json").write_text(json.dumps(opt_cfg), encoding="utf-8")
    cc = vc.CacheConfig(block_size=16)
    cc.kv_cache_layout = "LBNHC"
    vcfg = vc.VllmConfig(
        model_config=vc.ModelConfig(
            model=str(opt),
            dtype=torch.float16,
            skip_tokenizer_init=True,
            enforce_eager=True,
            max_model_len=256,
        ),
        cache_config=cc,
        device_config=vc.DeviceConfig(device="cuda"),
        parallel_config=vc.ParallelConfig(tensor_parallel_size=1),
        scheduler_config=vc.SchedulerConfig(
            max_num_seqs=4,
            max_num_batched_tokens=256,
            max_model_len=256,
            is_encoder_decoder=False,
        ),
        kv_transfer_config=vc.KVTransferConfig(
            kv_connector="LayerwiseOffloadConnector",
            kv_role="kv_both",
            kv_connector_extra_config=dict(extra or {"num_ddr_blocks": 8}),
        ),
    )
    sp = kvi.AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=8, dtype=torch.float16
    )
    mc = FullAttentionManager.config()
    grp = kvi.KVCacheGroup.from_layers(
        {ln: kvi.KVCacheLayerConfig(mc, sp) for ln in layers}
    )
    kv_cfg = as_single_stage(
        kvi.KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[grp])
    )
    return vcfg, kv_cfg, lw.LayerwiseOffloadConfig.from_vllm_config(vcfg)


def test_pr1_cuda_mover_streams_events_and_partial_roundtrip(tmp_path: Path) -> None:
    """Verify CUDA stream D2H/H2D full and partial transfers stay bit-exact."""
    ln = "layers.0.self_attn"
    vcfg, kv_cfg, cfg = _setup(tmp_path, [ln])
    gpu_kv = torch.arange(4 * 2 * 16 * 16, dtype=torch.float16, device="cuda")
    gpu_kv = gpu_kv.view(4, 2, 16, 16)
    orig = gpu_kv.clone()
    sizing = lw_a.compute_ddr_sizing(vcfg, kv_cfg, cfg)
    arena = lw_a.DDRArena(sizing, cfg, {ln: gpu_kv})
    mover = lw_mv.LayerBatchMover(torch.device("cuda"))
    try:
        view = lw_mv.build_gpu_layer_view(gpu_kv, arena.layers[ln])
        ev_d2h = mover.launch_blocks_transfer(view, [1, 2], [0, 3], is_h2d=False)
        assert ev_d2h is not None and ev_d2h.cuda_event is not None
        gpu_kv.zero_()
        ev_h2d = mover.launch_blocks_transfer(
            view, [0, 3], [1, 2], is_h2d=True, urgent=True, wait_events=(ev_d2h,)
        )
        assert ev_h2d is not None and ev_h2d.cuda_event is not None
        mover.current_compute_stream().wait_event(ev_h2d)
        torch.accelerator.synchronize()
        assert torch.equal(gpu_kv[1:3], orig[1:3])

        gpu_kv[0].zero_()
        ev_p = mover.launch_state_range_transfer(
            view, [(3, 0, 0, 6)], is_h2d=True, urgent=True
        )
        assert ev_p is not None
        mover.current_compute_stream().wait_event(ev_p)
        torch.accelerator.synchronize()
        assert torch.equal(gpu_kv[0, :, :6], orig[2, :, :6])
        assert torch.count_nonzero(gpu_kv[0, :, 6:]) == 0
    finally:
        arena.close()


def test_pr1_cuda_worker_cross_step_d2h_h2d_fencing(tmp_path: Path) -> None:
    """Verify LayerwiseOffloadWorker records/fences CUDA events across 2 steps."""
    layers = ["layers.0.self_attn", "layers.1.self_attn"]
    ex = {"enable_layerwise_reuse": True, "num_layerwise_rooms": 2, "num_ddr_blocks": 8}
    vcfg, kv_cfg, cfg = _setup(tmp_path, layers, ex)
    w = lw_w.LayerwiseOffloadWorker(vcfg, kv_cfg, cfg)
    caches = {
        ln: torch.ones((4, 2, 16, 16), dtype=torch.float16, device="cuda") * (i + 1)
        for i, ln in enumerate(layers)
    }
    w.register_kv_caches(caches)
    try:
        md1 = lw_m.LayerwiseOffloadMetadata(
            1, group_saves={0: lw_m.GroupSavePlan(0, [1], [2], commit_id=5)}
        )
        w.bind_connector_metadata(md1)
        w.start_load_kv(ForwardContext({}, {}, {}))
        for ln in layers:
            w.wait_for_layer_write(ln)
            w.save_kv_layer(ln, caches[ln], None)  # type: ignore[arg-type]
        w.wait_for_save()
        w.clear_connector_metadata()

        caches[layers[0]][0].zero_()
        md2 = lw_m.LayerwiseOffloadMetadata(
            2, group_loads={0: lw_m.GroupLoadPlan(0, [2], [0], [(2, 3, 0, 4)])}
        )
        w.bind_connector_metadata(md2)
        assert w._fenced_prev_d2h_on_compute is True
        w.start_load_kv(ForwardContext({}, {}, {}))
        for ln in layers:
            w.wait_for_layer_write(ln)
            w.wait_for_layer_load(ln)
            w.save_kv_layer(ln, caches[ln], None)  # type: ignore[arg-type]
        w.wait_for_save()
        w.clear_connector_metadata()
        torch.accelerator.synchronize()
        assert torch.all(caches[layers[0]][0] == 1)
        wm = w.build_connector_worker_meta()
        assert wm is not None and wm.completed_commits == {5: 1}
    finally:
        w.shutdown()
