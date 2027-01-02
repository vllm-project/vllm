# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for the scheduler-side accounting of ExampleConnector.

A prompt that is one token longer than a stored, block-aligned prompt makes
the connector return a *negative* number of matchable tokens once the local
prefix cache has already computed more tokens than the block-aligned external
prefix. The scheduler feeds that number into the connector prefix-cache-hit
metric, whose prometheus counter rejects negative increments, and the API
server's output handler dies afterwards (see the issue for the server trace).
"""

import pytest
import safetensors.torch
import torch

from tests.v1.kv_connector.unit.utils import create_vllm_config
from vllm import SamplingParams
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.example_connector import (
    ExampleConnector,
    ExampleConnectorMetadata,
)
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.request import Request

BLOCK_SIZE = 16
PROMPT = list(range(1000, 1032))  # 32 tokens = 2 blocks
LONGER_PROMPT = PROMPT + [1033]  # the same prompt plus one token


def _make_connector(tmp_path) -> ExampleConnector:
    vllm_config = create_vllm_config(
        block_size=BLOCK_SIZE,
        kv_connector="ExampleConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"shared_storage_path": str(tmp_path)},
    )
    return ExampleConnector(
        vllm_config, KVConnectorRole.SCHEDULER, KVCacheConfig(2, [], [])
    )


def _store_prompt(connector: ExampleConnector) -> int:
    """Write the KV of PROMPT the way the worker's save path does."""
    meta = ExampleConnectorMetadata()
    meta.add_request(
        token_ids=PROMPT,
        block_ids=[0, 1],
        block_size=BLOCK_SIZE,
        is_store=True,
        mm_hashes=[],
        num_hash_lookahead_tokens=connector._num_hash_lookahead_tokens,
    )
    stored = meta.requests[0]
    filename = connector._generate_filename_debug("layer.0", stored.token_ids, [])
    safetensors.torch.save_file(
        {"kv_cache": torch.zeros(len(stored.slot_mapping), 2)}, filename
    )
    return len(stored.slot_mapping)


def _request() -> Request:
    return Request(
        request_id="longer",
        prompt_token_ids=LONGER_PROMPT,
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        arrival_time=0.0,
    )


@pytest.mark.cpu_test
def test_matched_tokens_is_zero_when_prefix_cache_covers_external_prefix(tmp_path):
    connector = _make_connector(tmp_path)
    assert _store_prompt(connector) == BLOCK_SIZE
    assert connector._found_match_for_request(_request())

    # The local prefix cache computed the whole 32-token prefix, which is more
    # than the block-aligned prefix the connector can serve. Must be 0, not
    # negative.
    assert connector.get_num_new_matched_tokens(_request(), BLOCK_SIZE * 2) == (
        0,
        False,
    )


@pytest.mark.cpu_test
def test_matched_tokens_still_reported_when_nothing_computed_locally(tmp_path):
    connector = _make_connector(tmp_path)
    stored_tokens = _store_prompt(connector)
    assert connector.get_num_new_matched_tokens(_request(), 0) == (stored_tokens, False)
