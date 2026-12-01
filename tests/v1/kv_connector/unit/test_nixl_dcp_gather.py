# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NIXL DCP gather: a token-interleaved DCP decode rank copies its tokens out
of whole pages read from a non-DCP prefill."""

import pytest
import torch

from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.dcp_gather import (
    SCATTER_REGION_COLS,
    DcpGatherConfig,
    PageLayout,
    layout_words,
    scatter_rank_tokens,
)
from vllm.platforms import current_platform


def _config(**extra) -> KVTransferConfig:
    return KVTransferConfig(
        kv_connector="NixlConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config=extra,
    )


@pytest.mark.cpu_test
def test_gather_config_defaults_to_off_and_owner_mode():
    assert not DcpGatherConfig.from_kv_transfer_config(None).enabled
    config = DcpGatherConfig.from_kv_transfer_config(_config(dcp_gather=True))
    assert config == DcpGatherConfig(enabled=True)
    side = DcpGatherConfig.from_kv_transfer_config(
        _config(dcp_gather=True, dcp_gather_scatter_stream="side")
    )
    assert not side.scatter_on_model_stream and side.num_ctas == 132


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "extra",
    [
        {"dcp_gather": "1"},
        {"dcp_gather_owner": 1},
        {"dcp_gather_slots": 0},
        {"dcp_gather_ctas": 2.5},
        {"dcp_gather_scatter_stream": "default"},
        {"dcp_gather_peer_timeout_s": "300"},
    ],
)
def test_gather_config_rejects_invalid_values(extra):
    with pytest.raises(ValueError):
        DcpGatherConfig.from_kv_transfer_config(_config(**extra))


def _rank_page(
    remote_page: torch.Tensor, layout: PageLayout, dcp_size: int, dcp_rank: int
) -> torch.Tensor:
    """Reference, token by token: local token `l` is remote token
    `l * dcp_size + dcp_rank`. A tiled page holds sub-array 0 of a tile's
    tokens, then sub-array 1."""
    tile = layout.tile_tokens or 1
    bytes_per_token = layout.bytes_per_token
    local_tokens = remote_page.numel() // bytes_per_token // dcp_size
    local_page = torch.empty(local_tokens * bytes_per_token, dtype=torch.uint8)

    def ranges(token: int):
        start = token // tile * tile * bytes_per_token
        for sub in layout.sub_bytes:
            begin = start + token % tile * sub
            yield begin, begin + sub
            start += tile * sub

    for local in range(local_tokens):
        remote = local * dcp_size + dcp_rank
        for (src, src_end), (dst, dst_end) in zip(ranges(remote), ranges(local)):
            local_page[dst:dst_end] = remote_page[src:src_end]
    return local_page


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="Triton kernel")
@pytest.mark.parametrize("dcp_size", [2, 8])
def test_scatter_copies_each_ranks_tokens_into_its_blocks(dcp_size):
    """One launch scatters two regions with different page layouts (an MLA
    page and a tiled indexer key page) from shuffled staging slots into
    strided KV blocks, skipping positions without a local block."""
    device = torch.device(current_platform.device_type, 0)
    local_tokens = 128
    layouts = [PageLayout((64,)), PageLayout((128, 4), tile_tokens=64)]
    slots = [2, 0, 3]
    local_blocks = [[5, -1, 1], [0, 4, -1]]
    num_slots, num_blocks = 4, 6
    generator = torch.Generator().manual_seed(0)
    for dcp_rank in (0, dcp_size - 1):
        stagings, caches, rows = [], [], []
        for layout in layouts:
            page_len = local_tokens * layout.bytes_per_token
            staging = torch.randint(
                0, 256, (num_slots, page_len * dcp_size), generator=generator
            ).to(torch.uint8)
            # Padded blocks: the block stride exceeds the page.
            cache = torch.full((num_blocks, page_len + 64), 7, dtype=torch.uint8)
            stagings.append(staging.to(device))
            caches.append(cache.to(device))
            rows.append(
                [
                    stagings[-1].data_ptr(),
                    staging.stride(0),
                    caches[-1].data_ptr(),
                    cache.stride(0),
                    *layout_words(layout),
                    dcp_rank,
                ]
            )
        regions = torch.tensor(rows, dtype=torch.int64, device=device)
        assert regions.shape[1] == SCATTER_REGION_COLS
        index = torch.tensor(
            slots + [b for blocks in local_blocks for b in blocks],
            dtype=torch.int32,
            device=device,
        )
        scatter_rank_tokens(regions, index, len(slots), local_tokens, dcp_size, 8)

        for layout, staging, cache, blocks in zip(
            layouts, stagings, caches, local_blocks
        ):
            page_len = local_tokens * layout.bytes_per_token
            expected = torch.full(cache.shape, 7, dtype=torch.uint8)
            for slot, block in zip(slots, blocks):
                if block >= 0:
                    expected[block, :page_len] = _rank_page(
                        staging[slot].cpu(), layout, dcp_size, dcp_rank
                    )
            torch.testing.assert_close(cache.cpu(), expected, rtol=0, atol=0)
