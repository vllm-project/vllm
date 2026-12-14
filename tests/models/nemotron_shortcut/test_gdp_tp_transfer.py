# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A GDP layer declares the parts of its conv state, so KV transfer between
prefill and decode engines of different TP sizes hands each decode rank its own
channels of every part."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from tests.v1.kv_connector.unit.utils import transfer_kv
from vllm.distributed import parallel_state
from vllm.model_executor.layers.mamba import mamba_utils
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.models.nemotron_shortcut.nvidia.gdp import (
    NemotronShortcutGDPMixer,
    gdp_replay_state_dtype,
    gdp_replay_state_shape,
    gdp_state_shape,
)
from vllm.v1.kv_cache_interface import MambaSpec

pytestmark = pytest.mark.cpu_test

NUM_BLOCKS, BLOCK_SIZE, CONV_KERNEL = 3, 4, 4
NUM_HEADS, VALUE_HEAD, KEY_HEAD = 8, 4, 8
TP_PAIRS = [(1, 2), (2, 1), (2, 4), (4, 2), (1, 4), (4, 1), (2, 2)]


def _layer_spec(
    num_householder: int,
    tp_size: int,
    conv_layout: str,
    num_spec: int,
    replay: bool = False,
) -> MambaSpec:
    """The spec of a GDP layer on a rank of `tp_size`, from the layer's own
    `get_kv_cache_spec` over the page its state shapes give."""
    layer = MagicMock(spec=NemotronShortcutGDPMixer)
    layer.config = SimpleNamespace(gdp_num_groups=NUM_HEADS, gdp_num_heads=NUM_HEADS)
    layer.key_head_dim, layer.head_dim = KEY_HEAD, VALUE_HEAD
    layer.num_householder = num_householder
    tp_group = MagicMock(world_size=tp_size, rank_in_group=0)
    with (
        patch.object(parallel_state, "_TP", tp_group),
        patch.object(mamba_utils, "get_conv_state_layout", return_value=conv_layout),
    ):
        state_shape = gdp_replay_state_shape if replay else gdp_state_shape
        shapes = state_shape(
            tp_size,
            NUM_HEADS,
            NUM_HEADS,
            KEY_HEAD,
            VALUE_HEAD,
            CONV_KERNEL,
            num_householder,
            num_spec,
        )
        dtypes = (
            gdp_replay_state_dtype(torch.float16, "auto", "float32")
            if replay
            else (torch.float16, torch.float32)
        )
        page = MambaSpec(block_size=BLOCK_SIZE, shapes=shapes, dtypes=dtypes)
        with patch.object(MambaBase, "get_kv_cache_spec", return_value=page):
            return NemotronShortcutGDPMixer.get_kv_cache_spec(layer, None)


def _rank_page(
    conv: list[torch.Tensor],
    temporal: torch.Tensor,
    tp_size: int,
    rank: int,
    conv_layout: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """A rank's (raw bytes, `[blocks, 1, 1, page]` int8 view): its heads of
    every conv part, in part order (one state at a time for SD), then its
    heads of the temporal state."""

    def shard(state: torch.Tensor) -> torch.Tensor:
        rows = state.shape[1] // tp_size
        return state[:, rank * rows : (rank + 1) * rows]

    local_conv = torch.cat([shard(part) for part in conv], dim=1)
    if conv_layout == "SD":
        local_conv = local_conv.transpose(1, 2)
    raw = torch.cat(
        [
            local_conv.flatten(1).view(torch.uint8),
            shard(temporal).flatten(1).view(torch.uint8),
        ],
        dim=1,
    ).flatten()
    return raw, raw.view(torch.int8).view(NUM_BLOCKS, 1, 1, -1)


@pytest.mark.parametrize("p_tp,d_tp", TP_PAIRS)
@pytest.mark.parametrize("num_householder", [1, 2, 3])
@pytest.mark.parametrize("num_spec", [0, 2])
@pytest.mark.parametrize("conv_layout", ["DS", "SD"])
def test_decode_ranks_get_their_channels(
    p_tp, d_tp, num_householder, num_spec, conv_layout
):
    """Prefill ranks of another TP size give each decode rank exactly the
    channels of every conv part (V per householder, K per householder, Q) and
    the temporal heads it would have written itself."""
    state_len = CONV_KERNEL - 1 + num_spec
    values = iter(range(1, 1 << 24))

    def state(*shape: int, dtype: torch.dtype) -> torch.Tensor:
        data = [next(values) % 1000 for _ in range(torch.Size(shape).numel())]
        return torch.tensor(data, dtype=dtype).view(shape)

    # [V_1..V_n, K_1..K_n, Q]: the order of the layer's conv input.
    channels = (
        [NUM_HEADS * VALUE_HEAD] * num_householder
        + [NUM_HEADS * KEY_HEAD] * num_householder
        + [NUM_HEADS * KEY_HEAD]
    )
    conv = [state(NUM_BLOCKS, c, state_len, dtype=torch.float16) for c in channels]
    temporal = state(NUM_BLOCKS, NUM_HEADS, VALUE_HEAD, KEY_HEAD, dtype=torch.float32)

    p_spec = _layer_spec(num_householder, p_tp, conv_layout, num_spec)
    p_pages = [_rank_page(conv, temporal, p_tp, r, conv_layout) for r in range(p_tp)]
    d_spec = _layer_spec(num_householder, d_tp, conv_layout, num_spec)
    for d_rank in range(d_tp):
        expected, _ = _rank_page(conv, temporal, d_tp, d_rank, conv_layout)
        zeros = torch.zeros_like(expected)
        d_page = (zeros, zeros.view(torch.int8).view(NUM_BLOCKS, 1, 1, -1))
        transfer_kv(p_spec, p_pages, p_tp, d_spec, d_page, d_tp, d_rank)
        assert torch.equal(d_page[0], expected)


def _replay_rank_page(
    states: list[torch.Tensor], tp_size: int, rank: int, conv_parts: list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """A rank's replay page: its channels of every conv part of the conv ring
    (one row at a time), then its heads of the other four states."""
    conv, *by_head = states
    local_conv = torch.cat(
        [
            part[:, :, rank * size // tp_size : (rank + 1) * size // tp_size]
            for part, size in zip(conv.split(conv_parts, dim=2), conv_parts)
        ],
        dim=2,
    ).flatten(1)
    heads = len(by_head[0][0]) // tp_size
    raw = torch.cat(
        [local_conv.view(torch.uint8)]
        + [
            s[:, rank * heads : (rank + 1) * heads].flatten(1).view(torch.uint8)
            for s in by_head
        ],
        dim=1,
    ).flatten()
    return raw, raw.view(torch.int8).view(NUM_BLOCKS, 1, 1, -1)


@pytest.mark.parametrize("p_tp,d_tp", TP_PAIRS)
@pytest.mark.parametrize("num_spec", [1, 3])
def test_replay_page_ranks_get_their_states(p_tp, d_tp, num_spec):
    """Every state of the replay page (conv ring, checkpoint, K, U and g
    rings) reaches each decode rank as its own channels or heads."""
    num_householder = 3
    shapes = gdp_replay_state_shape(
        1, NUM_HEADS, NUM_HEADS, KEY_HEAD, VALUE_HEAD, CONV_KERNEL,
        num_householder, num_spec,
    )  # fmt: skip
    dtypes = gdp_replay_state_dtype(torch.float16, "auto", "float32")
    values = iter(range(1, 1 << 24))

    def state(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        n = NUM_BLOCKS * torch.Size(shape).numel()
        data = [next(values) % 1000 for _ in range(n)]
        return torch.tensor(data, dtype=dtype).view(NUM_BLOCKS, *shape)

    states = [state(shape, dtype) for shape, dtype in zip(shapes, dtypes)]
    conv_parts = (
        [NUM_HEADS * VALUE_HEAD] * num_householder
        + [NUM_HEADS * KEY_HEAD] * num_householder
        + [NUM_HEADS * KEY_HEAD]
    )
    p_spec = _layer_spec(num_householder, p_tp, "SD", num_spec, replay=True)
    d_spec = _layer_spec(num_householder, d_tp, "SD", num_spec, replay=True)
    assert len(p_spec.component_specs) == 5
    assert p_spec.state_content_size_bytes == sum(
        torch.Size(s).numel() * d.itemsize
        for s, d in zip(
            gdp_replay_state_shape(
                p_tp,
                NUM_HEADS,
                NUM_HEADS,
                KEY_HEAD,
                VALUE_HEAD,
                CONV_KERNEL,
                num_householder,
                num_spec,
            ),  # fmt: skip
            dtypes,
        )
    )
    p_pages = [_replay_rank_page(states, p_tp, r, conv_parts) for r in range(p_tp)]
    for d_rank in range(d_tp):
        expected, _ = _replay_rank_page(states, d_tp, d_rank, conv_parts)
        zeros = torch.zeros_like(expected)
        d_page = (zeros, zeros.view(torch.int8).view(NUM_BLOCKS, 1, 1, -1))
        transfer_kv(p_spec, p_pages, p_tp, d_spec, d_page, d_tp, d_rank)
        assert torch.equal(d_page[0], expected)


def test_plain_and_replay_pages_do_not_pair():
    """A plain GDP prefill and a replay decode engine disagree on the page;
    the transfer refuses instead of copying bytes of another layout."""
    plain = _layer_spec(3, 1, "SD", 1)
    replay = _layer_spec(3, 2, "SD", 1, replay=True)

    def page(spec: MambaSpec) -> tuple[torch.Tensor, torch.Tensor]:
        raw = torch.zeros(NUM_BLOCKS * spec.state_content_size_bytes, dtype=torch.uint8)
        return raw, raw.view(torch.int8).view(NUM_BLOCKS, 1, 1, -1)

    with pytest.raises(NotImplementedError):
        transfer_kv(plain, [page(plain)], 1, replay, page(replay), 2, 0)


@pytest.mark.parametrize(
    "replay,conv_layout", [(False, "SD"), (False, "DS"), (True, "SD")]
)
@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_declaring_the_parts_does_not_move_the_layers_states(
    replay, conv_layout, tp_size
):
    """The layer binds its states from the same page whether or not it declares
    their parts: every state keeps its address, shape and dtype."""
    declared = _layer_spec(3, tp_size, conv_layout, 1, replay=replay)
    undeclared = replace(declared, component_specs=())
    assert declared.page_size_bytes == undeclared.page_size_bytes
    page = torch.arange(NUM_BLOCKS * declared.page_size_bytes, dtype=torch.int64)
    page = page.to(torch.uint8).view(NUM_BLOCKS, 1, 1, -1)
    for with_parts, without in zip(
        declared.split_states(page), undeclared.split_states(page), strict=True
    ):
        assert with_parts.shape == without.shape
        assert with_parts.dtype == without.dtype
        assert with_parts.data_ptr() == without.data_ptr()
        assert with_parts.stride() == without.stride()
        assert torch.equal(
            with_parts.contiguous().view(torch.uint8),
            without.contiguous().view(torch.uint8),
        )
