# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kpool cache writes for verification rows scored as prefill queries."""

import torch
from transformers import Glm5NextConfig, Glm5NextTextConfig

from tests.config_utils import create_test_vllm_config
from tests.v1.attention.test_kpool_tail_slot_mapping import make_common_metadata
from vllm.config import CacheConfig, SpeculativeConfig, set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.models.glm5next.nvidia import sparse_indexer
from vllm.platforms import current_platform
from vllm.v1.attention.backends.mla import compressor_utils, indexer
from vllm.v1.kv_cache_interface import AttentionSpec, MLAAttentionSpec
from vllm.v1.worker.workspace import WorkspaceManager


def test_short_verify_replaces_rejected_pool(dist_init, monkeypatch):
    # Three rejected drafts leave the host cursor ahead of the device.
    common = make_common_metadata([[17, 18, 19, 20], [31]], [1, 2])
    common.seq_lens_cpu_upper_bound = common.seq_lens + 3
    common.is_prefilling = torch.tensor([False, False])
    common.slot_mapping = torch.tensor([49, 50, 51, 52, 4351])
    device = torch.device("cpu")
    config = create_test_vllm_config(
        Glm5NextConfig(
            text_config=Glm5NextTextConfig(index_kpool=4),
            architectures=["Glm5NextForConditionalGeneration"],
        ),
        cache_config=CacheConfig(enable_prefix_caching=False),
        model_config_kwargs={"max_model_len": 128, "dtype": "bfloat16"},
    )
    config.speculative_config = SpeculativeConfig(
        method="ngram", num_speculative_tokens=3
    )
    monkeypatch.setattr(indexer, "has_deep_gemm", lambda: False)
    monkeypatch.setattr(indexer, "_supports_native_decode", lambda n: True)
    monkeypatch.setattr(indexer, "_supports_varlen_paged_mqa_logits", lambda: False)
    monkeypatch.setattr(
        indexer, "_BUILD_PREFILL_CHUNK_METADATA_KERNEL", lambda *a, **kw: None
    )

    def compress_slots(out, slots, *args):
        out.copy_(torch.where(slots % 4 == 3, slots // 4, -1))

    monkeypatch.setattr(
        compressor_utils, "_COMPRESSED_SLOT_MAPPING_KERNEL", compress_slots
    )
    spec = MLAAttentionSpec(
        block_size=32,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.uint8,
        tokens_per_state=4,
    )
    ring = AttentionSpec(
        block_size=8, num_kv_heads=2, head_size=1, dtype=torch.bfloat16
    )
    with set_current_vllm_config(config):
        index = indexer.Glm5NextIndexerBackend.get_builder_cls()(
            spec, ["index"], config, device, block_table_width=1
        ).build(
            0,
            common.replace(
                block_table_tensor=torch.tensor([[1], [135]], dtype=torch.int32)
            ),
        )
        tail = indexer.KpoolTailBackend.get_builder_cls()(
            ring, ["tail"], config, device
        ).build(0, common)
    assert index.num_decode_tokens == 4 and index.num_prefill_tokens == 1

    history = torch.full((3, 2, 8, 1), -1)
    history[2, 0, 4:8, 0] = torch.tensor([28, 29, 30, 999])
    writes = []

    def update(cache, tail_cache, tail_slots, keys, gate, ape, slots, pos, *args, **kw):
        for slot, key, dest in zip(tail_slots[0], keys[0], slots[0]):
            block, offset = divmod(int(slot), 8)
            tail_cache[block, 0, offset] = key
            if dest == 1087:
                writes.append(tail_cache[block, 0, offset - 3 : offset + 1, 0].tolist())

    monkeypatch.setattr(
        sparse_indexer.kpool_ops,
        "kpool_decode_update_and_maybe_write_cache_batched",
        update,
    )
    monkeypatch.setattr(
        sparse_indexer.kpool_ops, "kpool_seed_tail_cache", lambda *args: None
    )
    monkeypatch.setattr(
        sparse_indexer, "current_workspace_manager", lambda: WorkspaceManager(device)
    )
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: True)
    keys = common.positions[:, None]
    with set_forward_context({"index": index, "tail": tail}, config):
        sparse_indexer.sparse_attn_indexer_kpool(
            hidden_states=keys,
            k_cache_prefix="index",
            kv_cache=torch.empty(1, 1, 1),
            q_quant=keys[:, None],
            q_scale=None,
            k=keys,
            weights=torch.empty(0),
            quant_block_size=1,
            scale_fmt="ue8m0",
            topk_tokens=64,
            head_dim=1,
            max_pool_len=32,
            total_seq_lens=64,
            topk_indices_buffer=torch.empty(5, 64, dtype=torch.int32),
            skip_k_cache_insert=False,
            gate_score=keys,
            compress_ape=torch.empty(0),
            index_kpool=4,
            positions=common.positions,
            tail_kv_cache=history,
            tail_prefix="tail",
        )
    assert writes == [[28, 29, 30, 31]]
