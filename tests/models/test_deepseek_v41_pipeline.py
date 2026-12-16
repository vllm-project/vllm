# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from importlib import import_module
from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")


@pytest.fixture(scope="module")
def pipeline_module():
    return import_module("vllm.models.deepseek_v41.nvidia.pipeline")


@pytest.fixture
def flash_sharing_config():
    return DeepseekV41Config(
        text_config={
            "num_hidden_layers": 40,
            "compress_ratios": [0, 0] + [2] * 18 + [1] * 20,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "candidate_source_layer_id": 20,
            "candidate_topk_blocks": 32,
        },
    )


@pytest.mark.parametrize("cut", range(1, 40))
def test_every_pipeline_cut_preserves_live_sharing_sources(
    pipeline_module, flash_sharing_config, cut
):
    """Main KV, indexer K, top-k and candidate state have different lifetimes."""
    config = flash_sharing_config
    (boundary,) = pipeline_module.get_pipeline_boundaries(config, [(0, cut), (cut, 40)])
    assert boundary.kv_source == next(
        (s for s, end in zip([2, 8, 14, 20], [8, 14, 20, 40]) if s < cut < end),
        None,
    )
    index_sources = config.index_source_layer_ids
    assert boundary.index_source == next(
        (s for s, end in zip(index_sources, index_sources[1:] + [40]) if s < cut < end),
        None,
    )
    assert boundary.candidate_source == (20 if 20 < cut <= 36 else None)
    # Only index sources 24-36 read another layer's indexer K cache (layer 20's).
    assert boundary.indexer_k_source == (20 if 20 < cut <= 36 else None)


def test_pipeline_state_survives_multiple_hops(pipeline_module, flash_sharing_config):
    boundaries = pipeline_module.get_pipeline_boundaries(
        flash_sharing_config, [(0, 10), (10, 12), (12, 25), (25, 40)]
    )
    assert boundaries == (
        pipeline_module.PipelineBoundary(8, 8),
        pipeline_module.PipelineBoundary(8, 8),
        pipeline_module.PipelineBoundary(20, 24, 20, 20),
    )


@pytest.mark.parametrize(
    "ranges",
    [[], [(0, 0), (0, 40)], [(0, 10), (11, 40)], [(0, 10), (9, 40)], [(0, 39)]],
)
def test_invalid_pipeline_partition_rejected(
    pipeline_module, flash_sharing_config, ranges
):
    with pytest.raises(ValueError, match="partition all layers"):
        pipeline_module.get_pipeline_boundaries(flash_sharing_config, ranges)


def test_pipeline_cut_validates_source_topology(pipeline_module, flash_sharing_config):
    flash_sharing_config.index_source_layer_ids.remove(8)
    with pytest.raises(ValueError, match="publish index keys"):
        pipeline_module.get_pipeline_boundaries(
            flash_sharing_config, [(0, 10), (10, 40)]
        )


@pytest.mark.skip_global_cleanup
def test_stage_entry_injects_engram_before_mhc_pre(monkeypatch):
    model_module = import_module("vllm.models.deepseek_v41.nvidia.model")

    class StopAfterMhcPre(Exception):
        pass

    hidden = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
    hashes = torch.arange(6).reshape(2, 3)
    mask = torch.tensor([True, False])
    pre_mix = torch.randn(2, 4)
    engram_calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = []
    mhc_pre_calls: list[tuple[torch.Tensor, torch.Tensor | None]] = []

    class Engram:
        layer_hash_index = 1

        def __call__(self, residual, layer_hashes, engram_mask):
            engram_calls.append((residual, layer_hashes, engram_mask))
            return residual + 10

    def mhc_pre(residual, *args, pre_mix=None, **kwargs):
        mhc_pre_calls.append((residual, pre_mix))
        raise StopAfterMhcPre

    layer = SimpleNamespace(
        mhc_stream=None,
        ampere_mhc=False,
        engram=Engram(),
        hc_attn_fn=None,
        hc_attn_scale=None,
        hc_attn_base=None,
        rms_norm_eps=1e-6,
        hc_eps=1e-6,
        hc_post_alpha=1.0,
        hc_sinkhorn_iters=1,
        attn_norm=SimpleNamespace(weight=None, variance_epsilon=1e-6),
    )
    monkeypatch.setattr(model_module, "mhc_pre_delayed_tilelang", mhc_pre)

    with pytest.raises(StopAfterMhcPre):
        model_module.DeepseekV4DecoderLayer.forward(
            layer,
            hidden,
            torch.arange(2),
            None,
            pre_mix=pre_mix,
            engram_hashes=hashes,
            engram_mask=mask,
        )

    assert len(engram_calls) == len(mhc_pre_calls) == 1
    engram_residual, layer_hashes, engram_mask = engram_calls[0]
    assert engram_residual is hidden
    assert engram_mask is mask
    torch.testing.assert_close(layer_hashes, hashes[:, 1])
    mhc_residual, mhc_pre_mix = mhc_pre_calls[0]
    torch.testing.assert_close(mhc_residual, hidden + 10)
    assert mhc_pre_mix is pre_mix


@pytest.mark.skip_global_cleanup
def test_deepseek_v41_finalize_materializes_meta_scratch_and_engram(monkeypatch):
    """finalize_model_weights materializes meta scratch buffers and Engram staging
    in place so model_share / ipc_cache models leave no meta tensors behind."""
    from transformers import PreTrainedConfig

    from tests.single_rank_group import SingleRankGroup, override_parallel_groups
    from vllm.config import (
        EngramConfig,
        KernelConfig,
        SchedulerConfig,
        set_current_vllm_config,
    )
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights
    from vllm.models.deepseek_v41.common.engram import Engram, EngramLayout

    model_module = import_module("vllm.models.deepseek_v41.nvidia.model")
    config = PreTrainedConfig(
        hidden_size=16,
        hc_mult=1,
        rms_norm_eps=1e-6,
        engram_layer_ids=[0],
        engram_num_embeddings=[32],
        engram_max_ngram_size=2,
        engram_n_heads=1,
        engram_head_dim=32,
        engram_compressed_vocab_size=4,
        engram_pad_token_id=0,
        engram_vocab_size=31,
    )
    vllm_config = SimpleNamespace(
        scheduler_config=SchedulerConfig(
            max_model_len=8,
            is_encoder_decoder=False,
            max_num_batched_tokens=8,
            max_num_seqs=1,
        ),
        engram_config=EngramConfig(cpu_offload=False),
        kernel_config=KernelConfig(),
        lora_config=None,
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(multi_processor_count=1),
    )
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)

    with (
        override_parallel_groups(SingleRankGroup()),
        set_current_vllm_config(vllm_config),
        torch.device("meta"),
    ):
        engram = Engram(config, None, EngramLayout(config), 0, False, "engram")
        topk = torch.empty(8, 4, dtype=torch.int32)
        candidate = torch.empty(8, 2, dtype=torch.int32)
        mtp_hidden = torch.empty(8, 16, dtype=torch.bfloat16)

    layer = torch.nn.Module()
    layer.engram = engram
    layer.topk_indices_buffer = topk
    layer.candidate_block_buffer = candidate

    model = model_module.DeepseekV4Model.__new__(model_module.DeepseekV4Model)
    torch.nn.Module.__init__(model)
    model.vllm_config = vllm_config
    model.start_layer = 0
    model.end_layer = 1
    model.layers = torch.nn.ModuleList([layer])
    model.topk_indices_buffer = topk
    model.candidate_block_buffer = candidate
    model._mtp_hidden_buffer = mtp_hidden
    model.engram_batch = None
    model.norm = torch.nn.Module()
    model.norm.weight = torch.nn.Parameter(torch.ones(16), requires_grad=False)

    staged = engram.staged_rows
    assert topk.is_meta and candidate.is_meta and mtp_hidden.is_meta and staged.is_meta

    with (
        override_parallel_groups(SingleRankGroup()),
        set_current_vllm_config(vllm_config),
    ):
        finalize_model_weights(model)

    for buf, expected_shape in (
        (topk, (8, 4)),
        (candidate, (8, 2)),
        (mtp_hidden, (8, 16)),
        (staged, (8, 1, 32)),
    ):
        assert not buf.is_meta
        assert buf.device == torch.device("cpu")
        assert buf.shape == expected_shape
    # External references keep the same tensor objects after in-place swap.
    assert layer.topk_indices_buffer is topk
    assert layer.candidate_block_buffer is candidate
    assert engram.staged_rows is staged

    # Second finalize (steady-state reload) is a no-op and keeps addresses stable.
    ptrs = (
        topk.data_ptr(),
        candidate.data_ptr(),
        mtp_hidden.data_ptr(),
        staged.data_ptr(),
    )
    with (
        override_parallel_groups(SingleRankGroup()),
        set_current_vllm_config(vllm_config),
    ):
        finalize_model_weights(model)
    assert (
        topk.data_ptr(),
        candidate.data_ptr(),
        mtp_hidden.data_ptr(),
        staged.data_ptr(),
    ) == ptrs

    # Peer-row symmetric-memory Engram tables cannot be rebuilt from meta.
    engram.embed_tokens.peer_rows = 4
    with (
        override_parallel_groups(SingleRankGroup()),
        set_current_vllm_config(vllm_config),
        pytest.raises(RuntimeError, match="symmetric-memory Engram peer tables"),
    ):
        finalize_model_weights(model)
