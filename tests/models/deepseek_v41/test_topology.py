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
            "candidate_block_size": 8,
        },
    )


def test_layer_sources_match_attention_lookup(flash_sharing_config):
    config = flash_sharing_config
    topology = DeepseekV41Topology.from_config(config)
    for i, ratio in enumerate(config.compress_ratios):
        role = topology.layer(i)
        assert role.compress_ratio == ratio
        assert role.is_kv_source == (i in config.kv_source_layer_ids)
        assert role.is_index_source == (i in config.index_source_layer_ids)
        if not ratio:
            assert role.kv_source is None and role.index_source is None
            continue
        assert role.kv_source == max(s for s in config.kv_source_layer_ids if s <= i)
        assert role.index_source == max(
            s for s in config.index_source_layer_ids if s <= i
        )


def test_only_later_indexers_read_candidates(flash_sharing_config):
    topology = DeepseekV41Topology.from_config(flash_sharing_config)
    roles = [topology.layer(i) for i in range(40)]
    assert [r.layer_id for r in roles if r.is_candidate_source] == [20]
    assert [r.layer_id for r in roles if r.uses_candidates] == [24, 28, 32, 36]
    assert topology.layer(26).index_source == 24


@pytest.mark.parametrize(("source", "blocks"), [(-1, 32), (20, 0)])
def test_disabled_candidates_still_relay_indexer_k(
    flash_sharing_config, source, blocks
):
    flash_sharing_config.candidate_source_layer_id = source
    flash_sharing_config.candidate_topk_blocks = blocks
    topology = DeepseekV41Topology.from_config(flash_sharing_config)
    assert not topology.candidate_enabled
    # The indexer's candidate_write flag still identifies the configured writer.
    assert topology.layer(20).is_candidate_source == (source == 20)
    assert not topology.layer(24).uses_candidates
    (boundary,) = topology.pipeline_boundaries([(0, 25), (25, 40)])
    assert boundary == PipelineBoundary(20, 24, None, 20)


def test_mtp_layers_consume_but_do_not_publish(flash_sharing_config):
    flash_sharing_config.compress_ratios.extend([1, 0])
    topology = DeepseekV41Topology.from_config(flash_sharing_config)
    draft = topology.layer(40)
    assert (draft.compress_ratio, draft.kv_source, draft.index_source) == (1, 20, 36)
    assert not draft.is_kv_source and not draft.is_index_source
    # Both explicit SWA and draft layers past the list have no compressed cache.
    for i in (41, 42):
        role = topology.layer(i)
        assert role.compress_ratio == 0
        assert role.kv_source is None and role.index_source is None
    assert topology.pipeline_boundaries([(0, 40)]) == ()


def test_only_pipeline_planning_validates_unused_mtp_ratios(flash_sharing_config):
    flash_sharing_config.compress_ratios.append(None)
    topology = DeepseekV41Topology.from_config(flash_sharing_config)
    assert topology.layer(39).index_source == 36
    with pytest.raises(ValueError, match="Invalid DeepSeek-V4.1 compress_ratios"):
        topology.pipeline_boundaries([(0, 20), (20, 40)])


def test_pipeline_relays_across_swa_but_excludes_mtp():
    config = DeepseekV41Config(
        text_config={
            "num_hidden_layers": 4,
            "compress_ratios": [2, 0, 2, 0, 2],
            "kv_source_layer_ids": [0],
            "index_source_layer_ids": [0],
        },
    )
    topology = DeepseekV41Topology.from_config(config)
    assert topology.pipeline_boundaries([(0, 1), (1, 2), (2, 3), (3, 4)]) == (
        PipelineBoundary(0, 0),
        PipelineBoundary(0, 0),
        PipelineBoundary(),
    )


@pytest.mark.parametrize(
    ("ratio", "error"), [(3, "compress_ratio=3"), (2, "kv_source_layer_ids")]
)
def test_layer_rejects_invalid_compression_without_pipeline(ratio, error):
    config = DeepseekV41Config(
        text_config={"num_hidden_layers": 1, "compress_ratios": [ratio]},
    )
    with pytest.raises(ValueError, match=error):
        DeepseekV41Topology.from_config(config).layer(0)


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


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("compress_ratios", [0] * 39, "compress_ratios"),
        ("compress_ratios", [0, 0, 2] + [1] * 37, "Layer 3 and its kv source"),
        ("kv_source_layer_ids", [2, 8, 8, 20], "kv_source_layer_ids"),
        ("kv_source_layer_ids", [8, 2, 14, 20], "kv_source_layer_ids"),
        ("kv_source_layer_ids", [2, 8, 14, 40], "kv_source_layer_ids"),
        ("kv_source_layer_ids", [8, 14, 20], "Layer 2 has no preceding kv"),
        ("index_source_layer_ids", [0, 2, 8, 14, 20], "index_source_layer_ids"),
        ("index_source_layer_ids", [2, 14, 20], "publish index keys"),
        ("candidate_source_layer_id", 21, "Candidate source must be an index source"),
    ],
)
def test_pipeline_cut_validates_source_topology(
    flash_sharing_config, field, value, error
):
    setattr(flash_sharing_config, field, value)
    topology = DeepseekV41Topology.from_config(flash_sharing_config)
    with pytest.raises(ValueError, match=error):
        topology.pipeline_boundaries([(0, 10), (10, 40)])
