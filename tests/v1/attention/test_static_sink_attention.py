# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import torch

from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata
from vllm.model_executor.layers.attention.static_sink_attention import (
    create_static_sink_attention_backend,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.kv_cache_interface import AttentionSpec


class _DummyMetadataBuilder(AttentionMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        self.kv_cache_spec = kv_cache_spec
        self.layer_names = layer_names
        self.vllm_config = vllm_config
        self.device = device
        self.captured_metadata: CommonAttentionMetadata | None = None

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ):
        self.captured_metadata = common_attn_metadata
        return common_attn_metadata


class _DummyAttentionBackend(AttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "DUMMY"

    @staticmethod
    def get_impl_cls():
        raise NotImplementedError

    @staticmethod
    def get_kv_cache_shape(num_blocks, block_size, num_kv_heads, head_size):
        raise NotImplementedError

    @staticmethod
    def get_builder_cls():
        return _DummyMetadataBuilder


def test_static_sink_attention_builder_near_max_model_len():
    """build() must not overflow block_table_with_sink when seq_len + sink_len
    exceeds max_model_len and the worker block_table_tensor is padded wider."""
    block_size = 16
    sink_len = 16
    # 10 request blocks; 158 + 16 = 174 -> 11 blocks if computed after sink_len.
    max_model_len = 160

    backend_cls = create_static_sink_attention_backend(
        _DummyAttentionBackend, sink_len=sink_len
    )
    builder_cls = backend_cls.get_builder_cls()

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=max_model_len),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        cache_config=SimpleNamespace(block_size=block_size),
    )
    kv_cache_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.float16,
    )
    builder = builder_cls(kv_cache_spec, ["layer.0"], vllm_config, torch.device("cpu"))

    common_attn_metadata = create_common_attn_metadata(
        BatchSpec(seq_lens=[158, 17], query_lens=[1, 1]),
        block_size=block_size,
        device=torch.device("cpu"),
        arange_block_indices=True,
    )
    # Pad block_table_tensor wider than max_num_blocks (as worker block_table_width
    # does), so slicing max_num_blocks + 1 columns overflows [1:11] on the bug.
    common_attn_metadata.block_table_tensor = torch.cat(
        [
            common_attn_metadata.block_table_tensor,
            torch.full((2, 2), 99, dtype=torch.int32),
        ],
        dim=1,
    )
    orig_block_table = common_attn_metadata.block_table_tensor.clone()

    built = builder.build(0, common_attn_metadata)

    assert built.max_seq_len == 158 + sink_len
    assert built.seq_lens.tolist() == [158 + sink_len, 17 + sink_len]
    assert built.block_table_tensor.shape == (2, 11)
    assert built.block_table_tensor[:, 0].tolist() == [1, 1]
    assert torch.equal(built.block_table_tensor[:, 1:], orig_block_table[:, :10])
