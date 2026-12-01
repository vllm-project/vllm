# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SDSA's caches in a block-outer layout, on CPU: each cache's kernel pages,
block table and write slots, on a toy row that packs a core and an indexer."""

from types import SimpleNamespace

import pytest
import torch

from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata
from tests.v1.core.utils import new_kv_cache_group
from vllm.models.nemotron_shortcut.nvidia.sdsa import backend
from vllm.models.nemotron_shortcut.nvidia.sdsa.backend import (
    SdsaAttentionBackend,
    SdsaIndexerBackend,
    kernel_page_slots,
)
from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import PAGE, SdsaPrefillPlan
from vllm.v1.kv_cache_interface import AttentionSpec, MLAAttentionSpec
from vllm.v1.worker.utils import AttentionGroup, map_kv_caches_to_kernel_blocks

BLOCK = 4 * PAGE  # manager block: 4 kernel pages
CORE_ROW, INDEXER_ROW = 512, 256  # bytes per token: FP8 [K | V], BF16 key
# One block row: the core's page (128 KiB), the indexer's (64 KiB), padding to
# a multiple of the core's 32 KiB kernel page.
ROW = 7 * 32 * 1024
INDEXER_OFFSET = BLOCK * CORE_ROW
NUM_BLOCKS = 3


def _slots(table: torch.Tensor, block_size: int, positions: list[list[int]]):
    """Request r's tokens at `positions[r]` as slots through `table`."""
    return torch.tensor(
        [
            int(table[r, p // block_size]) * block_size + p % block_size
            for r, request in enumerate(positions)
            for p in request
        ]
    )


@pytest.mark.parametrize("stride", [10, BLOCK // PAGE])
def test_kernel_page_slots(stride: int) -> None:
    """Manager slot b * BLOCK + o becomes (b * stride + o // PAGE) * PAGE +
    o % PAGE, -1 stays -1, and with the manager's pages (stride BLOCK // PAGE)
    it is the manager slot. CUDA graph padding requests (no tokens, seq_lens
    0) take no slots, the rows past the step's, which a graph captured over
    more rows writes, lose the last step's slots, and a step without requests
    leaves only -1."""
    manager_table = torch.tensor([[2, 0], [1, 2]], dtype=torch.int32)
    kernel_table = (
        manager_table[..., None] * stride + torch.arange(BLOCK // PAGE)
    ).flatten(1)
    # Request 0 prefills positions 250..259 (across a block), request 1
    # decodes position 300; then CUDA graph padding.
    seq_lens = torch.tensor([260, 301], dtype=torch.int32)
    query_start_loc = torch.tensor([0, 10, 11], dtype=torch.int32)
    positions = [list(range(250, 260)), [300]]
    manager = _slots(manager_table, BLOCK, positions)
    slot_mapping = torch.cat([manager, torch.tensor([-1, -1])])
    slot_mapping[3] = -1  # a token whose KV is cached already
    out = torch.full((16,), 7, dtype=torch.int64)

    slots = kernel_page_slots(
        slot_mapping, query_start_loc, seq_lens, kernel_table, out
    )

    block, offset = manager // BLOCK, manager % BLOCK
    expected = (block * stride + offset // PAGE) * PAGE + offset % PAGE
    expected = torch.cat([expected, torch.tensor([-1, -1])])
    expected[3] = -1
    assert slots.data_ptr() == out.data_ptr()
    assert slots.tolist() == expected.tolist()
    if stride == BLOCK // PAGE:
        assert slots.tolist() == slot_mapping.tolist()

    table = (
        torch.tensor([[1], [0], [0], [0]], dtype=torch.int32)[..., None] * 10
        + torch.arange(BLOCK // PAGE)
    ).flatten(1)
    out = torch.arange(100, 112, dtype=torch.int64)  # a longer step's slots
    # One decode at position 70 in block 1, then two padding requests.
    slots = kernel_page_slots(
        torch.tensor([BLOCK + 70, -1, -1]),
        torch.tensor([0, 1, 1, 1], dtype=torch.int32),
        torch.tensor([71, 0, 0], dtype=torch.int32),
        table,
        out,
    )
    assert slots.tolist() == [11 * PAGE + 6, -1, -1]
    assert out[3:].tolist() == [-1] * 9

    out = torch.zeros(4, dtype=torch.int64)
    no_requests = torch.zeros(1, dtype=torch.int32)
    slots = kernel_page_slots(
        torch.full((2,), -1),
        no_requests,
        no_requests[:0],
        torch.zeros(0, 8, dtype=torch.int32),
        out,
    )
    assert slots.tolist() == [-1, -1]
    assert out.tolist() == [-1] * 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("max_requests", [1, 7, 256])
def test_kernel_page_slots_kernel_matches_torch(max_requests: int) -> None:
    """The one-launch kernel matches the torch ops: random requests, -1 slots,
    padding requests, and a stale buffer tail."""
    generator = torch.Generator().manual_seed(max_requests)
    for _ in range(20):
        num_requests = int(
            torch.randint(1, max_requests + 1, (1,), generator=generator)
        )
        query_lens = torch.randint(0, 40, (num_requests,), generator=generator)
        context = torch.randint(0, 3000, (num_requests,), generator=generator)
        seq_lens = (context + query_lens).int()
        query_start_loc = torch.zeros(num_requests + 1, dtype=torch.int32)
        query_start_loc[1:] = query_lens.cumsum(0)
        num_tokens = int(query_start_loc[-1]) + 5  # padding tokens
        table = torch.randint(0, 10**6, (num_requests, 64), generator=generator)
        slot_mapping = torch.randint(0, 10**8, (num_tokens,), generator=generator)
        slot_mapping[torch.rand(num_tokens, generator=generator) < 0.2] = -1
        slot_mapping[-5:] = -1
        args = (slot_mapping, query_start_loc, seq_lens, table.int())
        expected = backend._kernel_page_slots_torch(
            *args, torch.full((num_tokens + 100,), 9, dtype=torch.int64)
        )
        out = torch.full((num_tokens + 100,), 9, dtype=torch.int64, device="cuda")
        slots = kernel_page_slots(
            *(x.cuda() for x in args), out, max_requests=max_requests
        )
        assert slots.tolist() == expected.tolist()
        assert out[num_tokens:].eq(-1).all()


@pytest.mark.parametrize("block_outer", [True, False])
def test_core_uses_its_own_pages(monkeypatch, block_outer) -> None:
    """Block-outer, the core reads its K/V through its own pages, the decode
    rows' (one per request, or the flattened tokens' requests) and the
    prefill requests' rows of its table, and writes at its metadata's
    kernel-page slots. Otherwise it reads through the indexer's pages and
    writes at the slot mapping."""
    core_table = torch.arange(12, dtype=torch.int32).view(4, 3) + 100
    indexer_table = torch.arange(12, dtype=torch.int32).view(4, 3)
    core = SimpleNamespace(block_table=core_table, block_outer=block_outer)
    decodes = SimpleNamespace(
        block_table=indexer_table[:2], num_decodes=2, table_rows=None
    )
    rows = torch.tensor([0, 0, 1])  # unequal decodes flattened to tokens
    flattened = SimpleNamespace(
        block_table=indexer_table[rows], num_decodes=3, table_rows=rows
    )
    for indexer, own_rows in ((decodes, core_table[:2]), (flattened, core_table[rows])):
        table = backend.core_decode_table(core, indexer)
        if block_outer:
            assert torch.equal(table, own_rows)
        else:
            assert table is indexer.block_table
    plan = SimpleNamespace(block_table=indexer_table[2:4], table_rows=slice(2, 4))
    pages = SdsaPrefillPlan.core_pages(plan, core_table if block_outer else None)
    if block_outer:
        assert torch.equal(pages, core_table[2:4])
    else:
        assert pages is plan.block_table

    writes = []
    monkeypatch.setattr(
        backend,
        "ops",
        SimpleNamespace(reshape_and_cache_flash=lambda *args: writes.append(args[4])),
    )
    impl = object.__new__(backend.SdsaAttentionImpl)
    impl.nvfp4_kv, impl.head_size, impl.kv_cache_dtype = False, 256, "fp8"
    layer = SimpleNamespace(layer_name="core", _k_scale=None, _v_scale=None)
    kv_cache = torch.zeros(4, 1, PAGE, CORE_ROW, dtype=torch.uint8)
    manager_slots = torch.tensor([5, 6, -1])
    own = backend.SdsaPagesMetadata(
        num_actual_tokens=3,
        block_table=torch.zeros(1, 4, dtype=torch.int32),
        slot_mapping=torch.tensor([705, 706, -1, -1]),
        block_outer=block_outer,
    )
    context = SimpleNamespace(attn_metadata={"core": own})
    monkeypatch.setattr(backend, "get_forward_context", lambda: context)

    impl.do_kv_cache_update(layer, None, None, kv_cache, manager_slots)
    expected = own.slot_mapping[:3] if block_outer else manager_slots
    assert writes[-1].tolist() == expected.tolist()


class _TableBuilder:
    requires_block_table_width = False

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        pass

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        return common_attn_metadata.block_table_tensor


_VLLM_CONFIG = SimpleNamespace(
    model_config=SimpleNamespace(max_model_len=8192),
    scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=16),
    parallel_config=SimpleNamespace(decode_context_parallel_size=1),
)


def _group(backend, name, spec) -> AttentionGroup:
    """An attention group of the backend's kernel pages and write rule, with a
    builder that returns its block table."""
    fake = SimpleNamespace(
        get_builder_cls=lambda: _TableBuilder,
        get_supported_kernel_block_sizes=backend.get_supported_kernel_block_sizes,
        get_supported_kernel_block_sizes_for_layers=(
            lambda spec, names: backend.get_supported_kernel_block_sizes(spec)
        ),
        get_name=backend.get_name,
        writes_kernel_block_slots=backend.writes_kernel_block_slots,
    )
    group = AttentionGroup(fake, [name], spec, 0)
    group.create_metadata_builders(
        _VLLM_CONFIG,
        "cpu",
        kernel_block_size=BLOCK,
        kv_cache_group=new_kv_cache_group([name], spec),
    )
    assert group.kernel_block_size == PAGE
    return group


def test_block_outer_views_tables_and_slots() -> None:
    """The core's and the indexer's kernel page pools over packed block rows:
    in bounds, in the layouts their kernels read, each with its own block
    table, and a token written at its kernel-page slots lands in its manager
    page in both."""
    assert SdsaAttentionBackend.writes_kernel_block_slots
    assert SdsaIndexerBackend.writes_kernel_block_slots
    core_spec = AttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=256, dtype=torch.uint8
    )
    indexer_spec = MLAAttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=INDEXER_ROW, dtype=torch.uint8
    )
    core = _group(SdsaAttentionBackend, "core", core_spec)
    indexer = _group(SdsaIndexerBackend, "indexer", indexer_spec)
    backing = torch.zeros(NUM_BLOCKS * ROW, dtype=torch.uint8)
    rows = backing.view(NUM_BLOCKS, ROW)
    indexer_bytes = slice(INDEXER_OFFSET, INDEXER_OFFSET + BLOCK * INDEXER_ROW)
    manager = {  # the allocator's [B, H, N, C] views of the packed rows
        "core": rows[:, :INDEXER_OFFSET].view(NUM_BLOCKS, 1, BLOCK, CORE_ROW),
        "indexer": rows[:, indexer_bytes].view(NUM_BLOCKS, 1, BLOCK, INDEXER_ROW),
    }

    pools = map_kv_caches_to_kernel_blocks(manager, [core, indexer])

    # Different page sizes, so different strides and page ids.
    assert core.kernel_block_stride == ROW // (PAGE * CORE_ROW) == 7
    assert indexer.kernel_block_stride == ROW // (PAGE * INDEXER_ROW) == 14
    for name, row_bytes, group in (
        ("core", CORE_ROW, core),
        ("indexer", INDEXER_ROW, indexer),
    ):
        pool = pools[name]
        pages = (NUM_BLOCKS - 1) * group.kernel_block_stride + BLOCK // PAGE
        assert pool.shape == (pages, 1, PAGE, row_bytes)
        # Its last kernel page ends inside the buffer, in its own region.
        end = pool.storage_offset() + pages * PAGE * row_bytes
        assert end <= backing.numel()
        assert end - (NUM_BLOCKS - 1) * ROW <= INDEXER_OFFSET + (
            BLOCK * INDEXER_ROW if name == "indexer" else 0
        )
    # The core reads its pool as token rows (SdsaAttentionImpl.forward).
    kv = pools["core"].transpose(1, 2)
    assert kv.stride(0) == kv.shape[1] * kv.stride(1)
    core_rows = kv.reshape(-1, 1, 1, CORE_ROW)
    # The indexer's pages, as indexer_pages views them (BF16: no scales).
    indexer_pages = pools["indexer"].squeeze(1).view(-1, PAGE * INDEXER_ROW)
    indexer_keys = indexer_pages.view(len(indexer_pages), PAGE, INDEXER_ROW)

    metadata = create_common_attn_metadata(BatchSpec([600, 2], [3, 2]), BLOCK, "cpu")
    blocks = torch.tensor([[2, 0, 1], [1, 0, 0]], dtype=torch.int32)
    metadata.block_table_tensor = blocks
    positions = [[597, 598, 599], [0, 1]]
    metadata.slot_mapping = _slots(metadata.block_table_tensor, BLOCK, positions)
    core_table = core.build_metadata(metadata)
    indexer_table = indexer.build_metadata(metadata)
    assert not torch.equal(core_table, indexer_table)

    out = torch.empty(16, dtype=torch.int64)
    for table, writes in (
        (core_table, core_rows.view(-1, CORE_ROW)),
        (indexer_table, indexer_keys.view(-1, INDEXER_ROW)),
    ):
        slots = kernel_page_slots(
            metadata.slot_mapping,
            metadata.query_start_loc,
            metadata.seq_lens,
            table,
            out,
        )
        writes[slots] = (torch.arange(len(slots), dtype=torch.uint8) + 1)[:, None]
    token = 0
    for request, request_positions in enumerate(positions):
        for position in request_positions:
            token += 1
            block = metadata.block_table_tensor[request, position // BLOCK]
            for name in ("core", "indexer"):
                page = manager[name][block, 0, position % BLOCK]
                assert (page == token).all(), (name, request, position)
    # Nothing else was written: the other layers' bytes stay zero.
    written = len(metadata.slot_mapping) * (CORE_ROW + INDEXER_ROW)
    assert int((backing != 0).sum()) == written
