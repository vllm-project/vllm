# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.models.deepseek_v41.common.topology import (
    DeepseekV41Topology,
    PipelineBoundary,
)
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config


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


def test_attention_layer_roles(flash_sharing_config):
    topology = DeepseekV41Topology.from_config(flash_sharing_config)
    writer = topology.layer(20)
    indexer = topology.layer(24)
    consumer = topology.layer(26)
    assert writer.is_kv_source and writer.is_candidate_source
    assert indexer.is_index_source and not indexer.is_kv_source
    assert indexer.uses_candidates and not consumer.uses_candidates
    assert (consumer.kv_source, consumer.index_source) == (20, 24)


def test_disabled_candidates_still_relay_indexer_k(flash_sharing_config):
    flash_sharing_config.candidate_topk_blocks = 0
    topology = DeepseekV41Topology.from_config(flash_sharing_config)
    assert topology.layer(20).is_candidate_source
    assert not topology.layer(24).uses_candidates
    (boundary,) = topology.pipeline_boundaries([(0, 25), (25, 40)])
    assert boundary == PipelineBoundary(20, 24, None, 20)


def test_mtp_reuses_sources_without_extending_pipeline_relay(flash_sharing_config):
    # SWA at 37 and 39, a backbone reader at 38 and a draft reader at 40.
    flash_sharing_config.compress_ratios[37:] = [0, 1, 0, 1]
    topology = DeepseekV41Topology.from_config(flash_sharing_config)
    draft = topology.layer(40)
    assert (draft.kv_source, draft.index_source) == (20, 36)
    assert topology.layer(41).compress_ratio == 0
    ranges = [(0, 37), (37, 38), (38, 39), (39, 40)]
    assert topology.pipeline_boundaries(ranges) == (
        PipelineBoundary(20, 36),
        PipelineBoundary(20, 36),
        PipelineBoundary(),
    )


def test_only_pipeline_planning_validates_unused_mtp_ratios(flash_sharing_config):
    flash_sharing_config.compress_ratios.append(None)
    topology = DeepseekV41Topology.from_config(flash_sharing_config)
    assert topology.layer(39).index_source == 36
    with pytest.raises(ValueError, match="Invalid DeepSeek-V4.1 compress_ratios"):
        topology.pipeline_boundaries([(0, 20), (20, 40)])


@pytest.mark.parametrize("cut", range(1, 40))
def test_every_pipeline_cut_preserves_live_sharing_sources(flash_sharing_config, cut):
    """Main KV, indexer K, top-k and candidate state have different lifetimes."""
    config = flash_sharing_config
    topology = DeepseekV41Topology.from_config(config)
    (boundary,) = topology.pipeline_boundaries([(0, cut), (cut, 40)])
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


def test_pipeline_state_survives_multiple_hops(flash_sharing_config):
    topology = DeepseekV41Topology.from_config(flash_sharing_config)
    boundaries = topology.pipeline_boundaries([(0, 10), (10, 12), (12, 25), (25, 40)])
    assert boundaries == (
        PipelineBoundary(8, 8),
        PipelineBoundary(8, 8),
        PipelineBoundary(20, 24, 20, 20),
    )


@pytest.mark.parametrize(
    "ranges",
    [[], [(0, 0), (0, 40)], [(0, 10), (11, 40)], [(0, 10), (9, 40)], [(0, 39)]],
)
def test_invalid_pipeline_partition_rejected(flash_sharing_config, ranges):
    topology = DeepseekV41Topology.from_config(flash_sharing_config)
    with pytest.raises(ValueError, match="partition all layers"):
        topology.pipeline_boundaries(ranges)


def test_pipeline_cut_validates_source_topology(flash_sharing_config):
    flash_sharing_config.index_source_layer_ids.remove(8)
    topology = DeepseekV41Topology.from_config(flash_sharing_config)
    with pytest.raises(ValueError, match="publish index keys"):
        topology.pipeline_boundaries([(0, 10), (10, 40)])
