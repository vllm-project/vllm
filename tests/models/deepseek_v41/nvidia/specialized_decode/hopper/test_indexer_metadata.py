# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SM90 indexer's prefill row split: a step splits once its scoring
work reaches the threshold, into shares that cover every row. Host
arithmetic only."""

from types import SimpleNamespace

import torch

from vllm.models.deepseek_v41.nvidia.specialized_decode.hopper import (
    indexer_metadata as hopper_metadata,
)
from vllm.models.deepseek_v41.nvidia.specialized_decode.hopper.indexer_metadata import (  # noqa: E501
    ROW_SHARD_MIN_WORK,
    HopperIndexerMetadataBuilder,
    prefill_row_shard,
)
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerPrefillMetadata


def test_small_steps_stay_replicated() -> None:
    # 4096 new tokens of a 4096-token prompt: 4096 x 1024 compressed keys.
    seq_lens = torch.tensor([4096])
    query_lens = torch.tensor([4096])
    assert ROW_SHARD_MIN_WORK > 4096 * 1024
    assert prefill_row_shard(seq_lens, query_lens, 4, 8) is None


def test_large_steps_split_every_row() -> None:
    # A 4096-token chunk at 96K tokens of context, beside a short prompt.
    seq_lens = torch.tensor([98304, 512])
    query_lens = torch.tensor([4096, 512])
    sizes = prefill_row_shard(seq_lens, query_lens, 4, 8)
    assert sizes is not None and len(sizes) == 8
    assert sum(sizes) == 4608 and min(sizes) > 0


def test_shardq_prefill_skips_row_shard(monkeypatch) -> None:
    """A ShardQ step already holds only this rank's rows; splitting them
    again would narrow the compact rows against full-step offsets."""
    prefill = SimpleNamespace(shardq_gather_indices=torch.tensor([0, 1]))
    metadata = SimpleNamespace(prefill=prefill)
    monkeypatch.setattr(
        hopper_metadata.DeepseekV32IndexerMetadataBuilder,
        "build",
        lambda self, *args, **kwargs: metadata,
    )
    builder = object.__new__(HopperIndexerMetadataBuilder)
    assert builder.build(0, object()) is metadata
    assert builder.build(0, object()).prefill is prefill


def test_no_shardq_prefill_runs_row_shard(monkeypatch) -> None:
    """Without ShardQ, the builder still splits the step's prefill rows."""
    prefill = DeepseekV32IndexerPrefillMetadata(chunks=[], max_prefill_seq_len=98304)
    metadata = SimpleNamespace(prefill=prefill, num_decodes=0, num_prefills=1)
    monkeypatch.setattr(
        hopper_metadata.DeepseekV32IndexerMetadataBuilder,
        "build",
        lambda self, *args, **kwargs: metadata,
    )
    monkeypatch.setattr(
        hopper_metadata, "prefill_row_sharding_supported", lambda *args: True
    )
    cm = SimpleNamespace(
        seq_lens_cpu_upper_bound=torch.tensor([98304]),
        query_start_loc_cpu=torch.tensor([0, 4096]),
    )
    builder = object.__new__(HopperIndexerMetadataBuilder)
    builder.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=8)
    )
    builder.dcp_world_size = 1
    builder.use_pcp = False
    builder.compress_ratio = 4

    out = builder.build(0, cm)
    assert isinstance(out.prefill, hopper_metadata.RowShardedPrefillMetadata)
    assert out.prefill.row_shard_sizes is not None
    assert sum(out.prefill.row_shard_sizes) == 4096
