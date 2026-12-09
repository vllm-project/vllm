# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SDSA with HiSparse: a layer whose K/V live in HiSparse's host source, resident
and hot caches must match the same torch reference as the plain layer.

The host source holds every cached key. A decode-only step keeps resident only the
pages it writes into, as when a request's older pages have been spilled, so each
decode reads most of its keys through the hot cache. A step with prefill has all
its requests' context resident, which prefill reads directly."""

from types import SimpleNamespace

import pytest
import torch

from tests.v1.attention.utils import BatchSpec
from vllm.config.attention import HiSparseConfig
from vllm.forward_context import set_forward_context
from vllm.models.nemotron_shortcut.nvidia.sdsa import SdsaConfig
from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import PAGE
from vllm.utils.math_utils import cdiv
from vllm.v1.hisparse import runtime as hisparse_runtime
from vllm.v1.hisparse.runtime import _has_hisparse_ops

from .test_sdsa_backend import (  # noqa: F401  (tp_group is an autouse fixture)
    HEAD,
    SdsaFixture,
    pytestmark,
    tp_group,
    worker_config,
)

pytestmark = [
    pytestmark,
    pytest.mark.skipif(
        not _has_hisparse_ops(), reason="HiSparse CUDA ops not compiled"
    ),
]

NUM_REQUESTS = 3
ROW_WIDTH = 2 * HEAD


@pytest.fixture(autouse=True)
def _device_shared_memory_limit(monkeypatch):
    """Read the shared-memory limit from the device properties. vLLM's
    `get_device_attribute` caches the first attribute it is asked for whatever
    the attribute, so an earlier test in the process can leave it returning
    another attribute (the SM count) and fail the HiSparse residency check."""
    if torch.cuda.is_available():
        limit = torch.cuda.get_device_properties(0).shared_memory_per_block_optin
        monkeypatch.setattr(
            hisparse_runtime, "get_max_shared_memory_bytes", lambda gpu=0: limit
        )


class HiSparseSdsaFixture(SdsaFixture):
    """The SDSA layer with HiSparse: its cache handle is bound to a host pool, a
    resident cache and a hot cache that share one device backing, as in a worker."""

    def __init__(
        self, config, sdsa_config, top_k: int, spill_context: bool = False
    ) -> None:
        config.attention_config.hisparse_config = HiSparseConfig()
        config.model_config.hf_text_config = SimpleNamespace(index_topk=top_k)
        self.spill_context = spill_context
        super().__init__(config, sdsa_config)
        handle = self.layer.core.hisparse_cache
        assert handle is not None
        self.handle, runtime = handle, handle.runtime
        dtype = runtime.kv_dtype
        pages = self.kv_cache.shape[0]
        self.host = torch.zeros(pages, PAGE, ROW_WIDTH, dtype=dtype).pin_memory()
        runtime.bind_host_cache(self.host)
        # One backing for both device caches; block 0 is the null block.
        max_pages = self.core_table.shape[1]
        hot_blocks = cdiv(runtime.hot_buffer_stride, PAGE)
        # Every page of every request can be resident, for a step with prefill.
        self.resident_blocks = 1 + NUM_REQUESTS * (self.length // PAGE + 1)
        hot_first = self.resident_blocks
        num_blocks = hot_first + NUM_REQUESTS * hot_blocks
        row_bytes = ROW_WIDTH * dtype.itemsize
        self.backing = torch.zeros(
            num_blocks * PAGE * ROW_WIDTH, dtype=dtype, device="cuda"
        ).view(torch.int8)
        self.residency = torch.zeros(
            1, NUM_REQUESTS, max_pages, dtype=torch.int32, device="cuda"
        )
        self.resident_slots = torch.zeros(
            config.scheduler_config.max_num_batched_tokens,
            dtype=torch.int64,
            device="cuda",
        )
        handle.bind_cache(
            self.backing,
            byte_offset=0,
            block_stride=PAGE * row_bytes,
            num_blocks=num_blocks,
            block_size=PAGE,
            block_table=self.residency[0],
            slot_mapping=self.resident_slots,
        )
        handle.residency = self.residency
        runtime.device_group_index = 0
        hot_table = hot_first + torch.arange(
            NUM_REQUESTS * hot_blocks, dtype=torch.int32, device="cuda"
        ).view(NUM_REQUESTS, hot_blocks)
        runtime.bind_hot_cache(
            self.backing,
            byte_offset=0,
            block_stride=PAGE * row_bytes,
            num_blocks=num_blocks,
            block_size=PAGE,
            block_table=hot_table,
        )
        runtime.request_state_indices = torch.arange(
            NUM_REQUESTS, dtype=torch.int32, device="cuda"
        )
        handle.host_block_table = self.core_table
        handle.all_context_pages_on_device = False

    def step(self, spec: BatchSpec) -> list[torch.Tensor]:
        inputs = super().step(spec)
        self.sync_host_and_resident(spec)
        return inputs

    def sync_host_and_resident(self, spec: BatchSpec) -> None:
        """The host pool holds the cached keys. A step with prefill has every page
        of its requests resident; a decode-only step has resident the pages it
        writes into, with their cached rows. The step's own rows are written by
        the layer, into the resident pages."""
        pages = self.kv_cache.shape[0]
        self.host.copy_(self.kv_cache.transpose(1, 2).reshape(pages, PAGE, ROW_WIDTH))
        # The layer's own KV cache is not read under HiSparse: poison it (NaN in
        # BF16 and E4M3), so a read of it fails the step.
        self.kv_cache.view(torch.uint8).fill_(0xFF)
        decode_rows = 1 + self.config.num_speculative_tokens
        all_resident = (
            max(spec.query_lens, default=0) > decode_rows and not self.spill_context
        )
        self.handle.all_context_pages_on_device = all_resident
        resident = self.backing.view(self.host.dtype).view(-1, PAGE, ROW_WIDTH)
        self.residency.zero_()
        self.core_position_of_slot = torch.zeros(
            resident.shape[0] * PAGE, dtype=torch.long, device="cuda"
        )
        slots, next_block = [], 1
        for request, (seq_len, query_len) in enumerate(
            zip(spec.seq_lens, spec.query_lens)
        ):
            first = 0 if all_resident else seq_len - query_len
            blocks = {}
            for page in range(first // PAGE, cdiv(seq_len, PAGE)):
                blocks[page] = next_block
                next_block += 1
                resident[blocks[page]] = self.host[
                    self.core_table[request, page].item()
                ]
                self.residency[0, request, page] = blocks[page]
                rows = torch.arange(PAGE, device="cuda")
                self.core_position_of_slot[blocks[page] * PAGE + rows] = (
                    page * PAGE + rows
                )
            slots += [
                blocks[position // PAGE] * PAGE + position % PAGE
                for position in range(seq_len - query_len, seq_len)
            ]
        assert next_block <= self.resident_blocks
        self.resident_slots[: len(slots)] = torch.tensor(slots, dtype=torch.int64)
        plan = self.metadata[self.layer.core.layer_name].prefill_staging
        if not all_resident and plan is not None:
            # Prefill reads the staged cache: its pages are the plan's blocks.
            assert plan.block_size == PAGE
            self.core_position_of_slot = torch.zeros(
                (int(plan.block_table.max()) + 1) * PAGE,
                dtype=torch.long,
                device="cuda",
            )
            for row, seq_len in enumerate(spec.seq_lens[-plan.block_table.shape[0] :]):
                for page in range(cdiv(seq_len, PAGE)):
                    start = int(plan.block_table[row, page]) * PAGE
                    self.core_position_of_slot[start : start + PAGE] = (
                        page * PAGE + torch.arange(PAGE, device="cuda")
                    )

    def run(self, steps, indexer_query=None) -> None:
        for spec in steps:
            inputs = self.step(spec)
            mapping = self.slot_mapping
            with set_forward_context(self.metadata, self.config, slot_mapping=mapping):
                self.check(inputs, self.layer(*inputs))


@pytest.mark.parametrize("drafts", [0, 1])
@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
@torch.inference_mode()
def test_sdsa_hisparse_decode_matches_reference(
    kv_cache_dtype, drafts, workspace_init
) -> None:
    """Decode steps, of 1 + drafts tokens a request, with the keys mostly in the
    host source match the reference, as the plain layer does. A request with at
    most K keys attends to all of them."""
    top_k = 2048
    rows = 1 + drafts
    config = SdsaConfig(indexer_dtype="nvfp4")
    worker = worker_config(112, 16384, NUM_REQUESTS * rows, kv_cache_dtype, drafts)
    fixture = HiSparseSdsaFixture(worker, config, top_k)
    fixture.run(
        [
            BatchSpec([4097, 2051, 8193], [rows, rows, rows]),
            BatchSpec([100, 3000, 16000], [rows, rows, rows]),
            BatchSpec([5000, 5001, 7], [rows, rows, rows]),
        ]
    )
    hits, misses = fixture.handle.runtime.index_group.swap_stats.tolist()
    assert misses > 0  # rows were read from the host source
    assert hits + misses > 0


@pytest.mark.parametrize("prefill_core", ["union", "token"])
@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
@torch.inference_mode()
def test_sdsa_hisparse_prefill_matches_reference(
    kv_cache_dtype, prefill_core, workspace_init
) -> None:
    """Prefill, alone and with decodes, over a resident context matches the
    reference: the union and the per-token cores read the resident cache."""
    config = SdsaConfig(indexer_dtype="nvfp4", prefill_core=prefill_core)
    worker = worker_config(112, 16384, 2200, kv_cache_dtype)
    fixture = HiSparseSdsaFixture(worker, config, 2048)
    fixture.run(
        [
            BatchSpec([257, 129, 7], [257, 129, 7]),
            BatchSpec([4097, 2051, 8193], [1, 1, 129]),
            BatchSpec([8191, 1025, 300], [2048, 129, 3]),
        ]
    )


@pytest.mark.parametrize("prefill_core", ["union", "token"])
@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
@torch.inference_mode()
def test_sdsa_hisparse_prefill_stages_host_context(
    kv_cache_dtype, prefill_core, workspace_init
) -> None:
    """Prefill with the earlier context only in the host source: it is staged,
    with the resident pages the step writes, and matches the reference."""
    config = SdsaConfig(indexer_dtype="nvfp4", prefill_core=prefill_core)
    worker = worker_config(112, 16384, 2200, kv_cache_dtype)
    fixture = HiSparseSdsaFixture(worker, config, 2048, spill_context=True)
    fixture.run(
        [
            BatchSpec([4097, 2051, 8193], [1, 1, 129]),
            BatchSpec([8191, 1025, 300], [2048, 129, 3]),
        ]
    )
