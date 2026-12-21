# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SDSA layer tests: each step must match a torch reference that reads the keys
from `history`, not the caches: each row selects its K best keys, and the output
is attention over them. Indexer keys are E2M1 with a 6 per block of 16: exact."""

import math
from dataclasses import fields, replace
from functools import partial
from itertools import accumulate
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

import vllm.utils.gpu_sync_debug as gsd
from tests.v1.attention.utils import BatchSpec
from vllm import _custom_ops as ops
from vllm.compilation.cuda_graph import CUDAGraphWrapper
from vllm.config import (
    CompilationConfig,
    CUDAGraphMode,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import parallel_state
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.models.nemotron_shortcut.nvidia import sdsa
from vllm.models.nemotron_shortcut.nvidia.sdsa import attention, backend, prefill
from vllm.models.nemotron_shortcut.nvidia.sdsa.nvfp4_native import (
    _decode_fp8,
    decode_config,
)
from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import PAGE, SdsaConfig
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import nvfp4_kv_cache_full_dim, nvfp4_split_data_scale
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.core.kv_cache_planning import layer_tp_replicas
from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode
from vllm.v1.worker.utils import AttentionGroup
from vllm.v1.worker.workspace import current_workspace_manager

SM90 = current_platform.is_device_capability(90)
requires_fa4 = pytest.mark.skipif(SM90, reason="requires the FA4 or union core")
pytestmark = pytest.mark.skipif(
    not (SM90 or current_platform.is_device_capability_family(100))
    or bool(sdsa.flashinfer_ops.missing_requirements()),
    reason="SDSA needs its FlashInfer kernels on SM90 or SM10x",
)
HEAD = backend.SDSA_CORE_HEAD_SIZE  # the core's head size, 256
E4M3 = torch.float8_e4m3fn
E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
Q_SCALE, K_SCALE, V_SCALE = 0.03, 0.05, 0.02  # FP8 scales, distinct to catch a swap
NVFP4_KEYS = SdsaConfig(indexer_dtype="nvfp4")  # K 2048, the default kernels
SHAPES = [  # each request's tokens so far (seq_lens), and how many are new
    BatchSpec([], [], "empty_step"),
    BatchSpec([257, 129, 7], [257, 129, 7], "prefill_from_empty"),
    BatchSpec([16384, 8191, 1025], [2048, 129, 3], "prefill_over_cached_keys"),
    BatchSpec([16384], [16384], "prefill_of_two_panels"),  # a panel: 12,288 rows
    BatchSpec([4097, 8193, 7], [1, 129, 7], "decode_with_prefill"),
    BatchSpec([4097, 2051, 8193], [1, 1, 129], "two_decodes_with_prefill"),
]


@pytest.fixture(autouse=True)
def tp_group(dist_init) -> None:
    """A TP group of one rank, as a TP1 server has."""


def grid_keys(*shape: int) -> torch.Tensor:
    """Random E2M1 values, with a 6 first in each block of 16."""
    keys = torch.tensor(E2M1)[torch.randint(16, shape)]
    keys.view(-1, 16)[:, 0] = 6
    return keys


def nvfp4_kv_values(kv: torch.Tensor, scales: tuple[float, float]) -> torch.Tensor:
    """The values an NVFP4 cache holds for K/V `kv` ([..., 2 * HEAD]), with
    per-tensor (K, V) `scales`: vLLM's cache writer, then FlashInfer's
    conversion to FP8 by key position (its values over 6), in FP32."""
    from flashinfer.sdsa.token_sparse import gather_nvfp4_kv_cache_by_position

    tokens, top_k = kv[..., 0].numel(), 2048
    rows = cdiv(tokens, top_k)
    pages = cdiv(rows * top_k, PAGE)
    cache = torch.zeros(
        pages, 2, PAGE, nvfp4_kv_cache_full_dim(HEAD), dtype=torch.uint8, device="cuda"
    )
    key, value = kv.reshape(tokens, 1, 2 * HEAD).split(HEAD, -1)
    key_cache, value_cache = cache.transpose(1, 2).chunk(2, dim=-2)
    ops.reshape_and_cache_flash(
        key.contiguous(),
        value.contiguous(),
        key_cache,
        value_cache,
        torch.arange(tokens, device="cuda"),
        "nvfp4",
        *(torch.tensor(scale, device="cuda") for scale in scales),
    )
    (keys, key_scales), (values, value_scales) = (
        nvfp4_split_data_scale(side) for side in cache.chunk(2, dim=1)
    )
    # Row r's keys are positions r * top_k .. (r + 1) * top_k - 1: cache slots.
    positions = torch.arange(rows * top_k, dtype=torch.int32, device="cuda")
    positions = positions.masked_fill(positions >= tokens, -1).view(rows, top_k)
    out = torch.empty(rows * top_k, 1, 1, 2 * HEAD, dtype=E4M3, device="cuda")
    gather_nvfp4_kv_cache_by_position(
        (keys, values),
        (key_scales, value_scales),
        positions,
        torch.zeros(rows, dtype=torch.int32, device="cuda"),
        torch.arange(pages, dtype=torch.int32, device="cuda")[None],
        out=out,
        block_tables=torch.empty(rows, 2, top_k, dtype=torch.int32, device="cuda"),
        seq_lens=torch.empty(rows, dtype=torch.int32, device="cuda"),
    )
    scale = torch.tensor([6 * scales[0]] * HEAD + [6 * scales[1]] * HEAD).cuda()
    return (out[:tokens].view(tokens, 2 * HEAD).float() * scale).view(kv.shape)


def worker_config(
    heads, max_model_len, max_tokens, kv_cache_dtype="auto", drafts=0, **compile
) -> VllmConfig:
    """A worker's config for one SDSA layer and up to 3 requests, with a stand-in
    model config."""
    config = VllmConfig(compilation_config=CompilationConfig(**compile))
    if drafts:  # MTP: a decode request verifies 1 + drafts tokens
        config.speculative_config = SimpleNamespace(
            method="mtp",
            num_speculative_tokens=drafts,
            kv_cache_dtype=None,  # the target's
            parallel_drafting=False,
            max_num_new_slots_for_drafting=0,
        )
    config.cache_config.block_size = PAGE
    config.cache_config.cache_dtype = kv_cache_dtype
    config.scheduler_config.max_num_batched_tokens = max_tokens
    config.scheduler_config.max_num_seqs = 3
    config.model_config = SimpleNamespace(
        dtype=torch.bfloat16,
        hf_config=SimpleNamespace(model_type="sdsa"),
        hf_text_config=SimpleNamespace(),  # no GDP layers
        is_mm_prefix_lm=False,
        max_model_len=max_model_len,
        multimodal_config=None,
        enable_sleep_mode=False,
        sleep_mode_offload_cudagraph=False,
        get_head_size=lambda: HEAD,
        get_num_attention_heads=lambda parallel: heads // parallel.tensor_parallel_size,
        get_num_kv_heads=lambda parallel: 1,
    )
    return config


class SdsaFixture:
    """One SDSA layer set up as a worker does, with `history`: 3 requests' keys and
    values at every position, and 7 spare pages per request, as next to Mamba."""

    def __init__(
        self,
        config,
        sdsa_config=NVFP4_KEYS,
        slack=0,
        lock=True,
        prefix="test.sdsa",
        packed_core=False,
    ) -> None:
        self.config, self.sdsa, self.slack = config, sdsa_config, slack
        heads = config.model_config.get_num_attention_heads(config.parallel_config)
        tokens = config.scheduler_config.max_num_batched_tokens
        self.length = length = config.model_config.max_model_len
        pages = 3 * (length // PAGE + 8)
        kv_cache_dtype = config.cache_config.cache_dtype
        if SM90 and (heads > 32 or not prefill.reads_positions(kv_cache_dtype)):
            pytest.skip("SM90 SDSA needs FP8 or NVFP4 K/V and at most 32 query heads")
        self.nvfp4_kv = kv_cache_dtype == "nvfp4"
        torch.manual_seed(0)
        with torch.device("cuda"), set_current_vllm_config(config):
            self.layer = sdsa.SdsaAttention(
                num_heads=heads,
                sdsa_config=sdsa_config,
                buffers=sdsa.allocate_sdsa_buffers(config, sdsa_config.top_k),
                cache_config=config.cache_config,
                prefix=prefix,
            )
            self.table = torch.randperm(pages, dtype=torch.int32).view(3, -1)
            position = torch.arange(length)
            self.slot = self.table[:, position // PAGE].long() * PAGE + position % PAGE
            self.position_of_slot = torch.zeros(pages * PAGE, dtype=torch.long)
            self.position_of_slot[self.slot] = position
            # The core's own pages, half the pool away from the indexer's: a
            # core that reads the indexer's table attends to other positions'
            # K/V.
            self.core_table = (self.table + pages // 2) % pages
            values = torch.randn(3, length, 2 * HEAD)  # the core's keys and values
            if SM90 and self.nvfp4_kv:
                values = grid_keys(3, length, 2 * HEAD) * 0.25
            self.history = torch.cat((grid_keys(3, length, 128), values), -1).bfloat16()
            # Buffers that a CUDA graph reads: they keep their addresses.
            self.inputs = torch.zeros(tokens, heads + 3, HEAD, dtype=torch.bfloat16)
            self.slots = torch.zeros(tokens, dtype=torch.long)
            self.core_slots = torch.zeros(tokens, dtype=torch.long)
            self.lengths = torch.zeros(2, 4, dtype=torch.int32)  # query starts, lengths
            key_bytes = sum(sdsa.INDEXER_FORMATS[sdsa_config.indexer_dtype][1:])
            core = self.layer.core
            if core.impl.fp8_kv:  # type: ignore[attr-defined]
                k_scale, v_scale = (
                    (0.5, 0.25) if SM90 and self.nvfp4_kv else (K_SCALE, V_SCALE)
                )
                for name, scale in (("_q", Q_SCALE), ("_k", k_scale), ("_v", v_scale)):
                    getattr(core, f"{name}_scale").fill_(scale)
                    setattr(core, f"{name}_scale_float", scale)
            kv_dtype = core.kv_cache_torch_dtype
            width = 2 * (nvfp4_kv_cache_full_dim(HEAD) if self.nvfp4_kv else HEAD)
            if packed_core:
                cache_config = core.get_kv_cache_config(config)
                assert cache_config is not None
                spec = backend.SdsaAttentionBackend.customize_spec(cache_config.spec)
                group = AttentionGroup(
                    core.get_attn_backend(),
                    [core.layer_name],
                    spec,
                    0,
                    kernel_block_size=PAGE,
                )
                page_bytes = PAGE * width
                storage = torch.zeros(pages, 3 * page_bytes, dtype=torch.uint8)
                core_page = storage[:, page_bytes : 2 * page_bytes]
                core_cache = core_page.view(kv_dtype).view(pages, 1, PAGE, width)
                self.kv_cache = group.map_kv_cache_to_kernel_blocks(core_cache)
                assert self.kv_cache.is_contiguous() and group.kernel_block_stride == 3
                self.core_table = self.core_table * group.kernel_block_stride
                indexer_page = storage[
                    :, 2 * page_bytes : 2 * page_bytes + PAGE * key_bytes
                ]
                k_cache = indexer_page.view(pages, PAGE, key_bytes)
            else:
                self.kv_cache = torch.zeros(pages, 1, PAGE, width, dtype=kv_dtype)
                k_cache = torch.zeros(pages, PAGE, key_bytes, dtype=torch.uint8)
            self.layer.indexer_cache.kv_cache = k_cache
            self.core_slot = (
                self.core_table[:, position // PAGE].long() * PAGE + position % PAGE
            )
            self.core_position_of_slot = torch.zeros(
                len(self.kv_cache) * PAGE, dtype=torch.long
            )
            self.core_position_of_slot[self.core_slot] = position
            self.kv_values = (
                nvfp4_kv_values(self.history[..., 128:], (K_SCALE, V_SCALE))
                if self.nvfp4_kv and not SM90
                else None
            )
            core.bind_kv_cache(self.kv_cache)
        self.names = (self.layer.indexer_cache.prefix, core.layer_name)
        self.builders = []
        for cache, name in zip((self.layer.indexer_cache, core), self.names):
            builder = cache.get_attn_backend().get_builder_cls()
            kv_cache_config = cache.get_kv_cache_config(config)
            assert kv_cache_config is not None
            spec = kv_cache_config.spec
            width = {"block_table_width": self.table.shape[1]}
            kwargs = width if builder.requires_block_table_width else {}
            self.builders.append(
                builder(spec, [name], config, torch.device("cuda"), **kwargs)
            )
        with set_forward_context(None, config):  # the profiling run
            self.layer(*self.split_inputs(tokens))
        if lock:  # else the caller locks it, once every layer has profiled
            current_workspace_manager().lock()

    def split_inputs(self, rows: int) -> list[torch.Tensor]:
        """The layer's inputs: indexer query and key, core query, key, value."""
        x = self.inputs[:rows]
        indexer_query, indexer_key = x[:, 0].unflatten(1, (2, 128)).unbind(1)
        return [indexer_query, indexer_key, x[:, 1:-2], x[:, -2:-1], x[:, -1:]]

    def write_cached_keys(self, cached: torch.Tensor) -> None:
        """Write the `cached` positions' keys with vLLM's own cache writers."""
        slots = self.slot[: len(cached)][cached]
        core_slots = self.core_slot[: len(cached)][cached]
        index_key, kv = self.history[: len(cached)][cached].split((128, 2 * HEAD), -1)
        core, k_cache = self.layer.core, self.layer.indexer_cache.kv_cache
        writer_args = (core.kv_cache_dtype, core._k_scale, core._v_scale)
        if self.nvfp4_kv:
            packed = self.kv_cache.view(len(self.kv_cache), 2, PAGE, -1)
            cache_k, cache_v = packed.transpose(1, 2).chunk(2, dim=2)
        else:
            cache_k, cache_v = self.kv_cache.transpose(1, 2).split(HEAD, -1)
        key, value = kv[:, None].split(HEAD, -1)
        ops.reshape_and_cache_flash(
            key, value, cache_k, cache_v, core_slots, *writer_args
        )
        keys, scales = prefill.indexer_pages(k_cache, self.sdsa.indexer_dtype)
        page, offset = slots // PAGE, slots % PAGE  # the page views are not flat
        if scales is None:  # BF16 or FP8 keys (index_put_ lacks float8)
            key_bytes = index_key.to(keys.dtype).view(torch.uint8)
            keys.view(torch.uint8)[page, offset] = key_bytes
            return
        if not SM90:
            one = torch.ones(1, device="cuda")
            values, block_scales = ops.scaled_fp4_quant(
                index_key.contiguous(), one, is_sf_swizzled_layout=False
            )
            keys[page, offset] = values
            scales[page, offset] = block_scales.view(E4M3)
            return
        # The fixture's E2M1 grid keys have block scale 1 exactly.
        grid = torch.tensor(E2M1[:8], device="cuda")
        codes = (index_key.abs()[..., None] == grid).int().argmax(-1)
        codes = (codes | (index_key < 0).int() << 3).to(torch.uint8)
        keys[page, offset] = codes[:, ::2] | codes[:, 1::2] << 4
        scales.view(torch.uint8)[page, offset] = 0x38  # E4M3 1.0

    def step(self, spec: BatchSpec) -> list[torch.Tensor]:
        """Write the keys cached before the step, build the step's metadata, and
        return its inputs. The layer caches the step's new keys itself."""
        query_lens = torch.tensor(spec.query_lens, dtype=torch.int32)
        seq_lens = torch.tensor(spec.seq_lens, dtype=torch.int32)
        query_start = torch.zeros(spec.batch_size + 1, dtype=torch.int32)
        query_start[1:] = query_lens.cumsum(0)
        request = torch.arange(spec.batch_size).repeat_interleave(query_lens)
        new = torch.arange(len(request)) - query_start[request]
        self.request = request.cuda()
        self.position = ((seq_lens - query_lens)[request] + new).cuda()
        cached = (torch.arange(self.length) < (seq_lens - query_lens)[:, None]).cuda()
        if cached.any():
            self.write_cached_keys(cached)
        position = self.position.clamp(min=0)  # a padding row has none
        slots, core_slots = self.slots[: len(request)], self.core_slots[: len(request)]
        padding = self.position < 0
        slots.copy_(self.slot[self.request, position].masked_fill(padding, -1))
        core_slot = self.core_slot[self.request, position]
        core_slots.copy_(core_slot.masked_fill(padding, -1))
        self.slot_mapping = dict(zip(self.names, (slots, core_slots)))
        self.lengths[0, : len(query_start)] = query_start
        self.lengths[1, : spec.batch_size] = seq_lens
        common = CommonAttentionMetadata(
            query_start_loc=self.lengths[0, : len(query_start)],
            query_start_loc_cpu=query_start,
            seq_lens=self.lengths[1, : spec.batch_size],
            seq_lens_cpu_upper_bound=seq_lens + self.slack,
            num_reqs=spec.batch_size,
            num_actual_tokens=len(request),
            max_query_len=max(spec.query_lens, default=0),
            max_seq_len=max(spec.seq_lens, default=0),
            block_table_tensor=self.table[: spec.batch_size],
            slot_mapping=slots,
        )
        self.metadata = {}  # a host sync here fails a test that forbids them
        # Each cache's own table and slots: the indexer's, then the core's.
        tables = (self.table, self.core_table)
        for name, builder, table in zip(self.names, self.builders, tables):
            own = replace(
                common,
                block_table_tensor=table[: spec.batch_size],
                slot_mapping=self.slot_mapping[name],
            )
            self.metadata[name] = gsd.with_gpu_sync_check(builder.build)(0, own)
        rows, new_keys = len(request), self.history[self.request, position]
        self.inputs[:rows, 0, :128] = grid_keys(rows, 128)  # the indexer query
        self.inputs[:rows, 0, 128:] = new_keys[:, :128]
        self.inputs[:rows, 1:-2].normal_()  # the core query
        self.inputs[:rows, -2:] = new_keys[:, 128:].unflatten(1, (2, HEAD))
        return self.split_inputs(rows)

    def run(self, steps, indexer_query=None) -> None:
        """Run each step eagerly, and check it."""
        for spec in steps:
            inputs = self.step(spec)
            if indexer_query is not None:
                inputs[0].fill_(indexer_query)
            mapping = self.slot_mapping
            with set_forward_context(self.metadata, self.config, slot_mapping=mapping):
                self.check(inputs, self.layer(*inputs))

    def check(self, inputs: list[torch.Tensor], output: torch.Tensor) -> None:
        """Each row selects distinct keys that score as its K best, and the
        output is softmax attention over them."""
        rows, top_k, core = len(self.position), self.sdsa.top_k, self.layer.core
        selected = self.selected_positions(rows)
        workspace = current_workspace_manager()._current_workspaces[0]
        assert workspace is not None
        workspace.fill_(0xA5)
        counts = (self.position + 1).clamp(min=0, max=top_k)
        valid = torch.arange(top_k, device="cuda") < counts[:, None]
        assert torch.equal(selected >= 0, valid)
        ordered = selected.sort(1).values
        assert not ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any()
        index_query = inputs[0][:rows].float()
        if self.sdsa.indexer_dtype == "fp8":
            scale = prefill.E4M3_MAX / index_query.abs().amax(-1, keepdim=True).clamp(
                min=prefill.E4M3_SCALE_EPS
            )
            index_query = (
                (index_query * scale)
                .clamp(-prefill.E4M3_MAX, prefill.E4M3_MAX)
                .to(E4M3)
                .float()
            )
        keys = self.history[..., :128].flatten(0, 1).float()
        keys_values = self.history[..., 128:].flatten(0, 1).float()
        query = inputs[2][:rows].float()
        tolerance = dict(rtol=0.02, atol=0.01)
        # The layer rounds Q, K, V and P to E4M3 (NVFP4 K/V: what the cache
        # holds, decoded to E4M3).
        if self.kv_values is not None:
            keys_values = self.kv_values.flatten(0, 1)
        elif core.impl.fp8_kv and not self.nvfp4_kv:  # type: ignore[attr-defined]
            kv_scale = torch.tensor([K_SCALE] * HEAD + [V_SCALE] * HEAD, device="cuda")
            keys_values = (keys_values / kv_scale).to(E4M3).float() * kv_scale
        if core.impl.fp8_kv:  # type: ignore[attr-defined]
            query = (query / Q_SCALE).to(E4M3).float() * Q_SCALE
            tolerance = dict(rtol=0.06, atol=0.08)
        owner = torch.arange(len(keys), device="cuda") // self.length
        key_position = torch.arange(len(keys), device="cuda") % self.length
        for start in range(0, rows, 512):
            chunk = slice(start, start + 512)
            request, end = self.request[chunk, None], self.position[chunk, None] + 1
            scores = index_query[chunk] @ keys.T
            scores.masked_fill_((owner != request) | (key_position >= end), -torch.inf)
            columns = request * self.length + selected[chunk].clamp(min=0)
            chosen = scores.gather(1, columns).masked_fill(~valid[chunk], -torch.inf)
            best = scores.topk(top_k).values
            assert torch.equal(chosen.sort(1, descending=True).values, best)
            key, value = keys_values[columns].chunk(2, -1)
            logits = query[chunk] @ key.transpose(1, 2) * core.impl.scale
            logits.masked_fill_(~valid[chunk, None], -torch.inf)
            attends = counts[chunk] > 0  # a padding row attends to nothing
            expected = (logits.softmax(-1) @ value)[attends]
            actual = output[chunk][attends].float()
            torch.testing.assert_close(actual, expected, **tolerance)

    def selected_positions(self, rows: int) -> torch.Tensor:
        """Each row's selected keys as positions in its request, -1 last. A
        decode row's are in topk_indices; a prefill row's are its group's union
        of core cache slots (an NVFP4 core's: key positions), filtered by its
        mask row (union core), or its own slots (token and FA4 cores). The
        buffers are then poisoned."""
        layer, indexer = self.layer, self.metadata[self.names[0]]
        selected = torch.full((rows, self.sdsa.top_k), -1, device="cuda")
        decodes = indexer.num_decodes * indexer.decode_rows
        selected[:decodes] = layer.topk_indices[:decodes]
        plan = indexer.prefill
        if plan is not None:
            tile_rows = (plan.query_rows >= 0).nonzero()[:, 0]
            query = plan.query_rows[tile_rows]
            batch = plan.group_batches[tile_rows // plan.group].long()
            columns = torch.arange(plan.unions.shape[1], device="cuda")
            chosen = columns < layer.valid_counts[batch, None]
            if plan.core == "union":
                bits = plan.mask[query][:, columns // 32] >> columns % 32
                chosen &= (bits & 1) > 0
            positions = plan.unions[batch].long()
            if not prefill.reads_positions(layer.core.kv_cache_dtype):
                positions = self.core_position_of_slot[positions.clamp(min=0)]
            positions = positions.masked_fill(~chosen, 2**40)
            positions = positions.sort(1).values[:, : self.sdsa.top_k]
            selected[decodes + query] = positions.masked_fill(positions == 2**40, -1)
        for buffer in (layer.topk_indices, layer.valid_counts, self.builders[0].mask):
            buffer.fill_(-0x5A5A5A5B)
        return selected


@pytest.mark.skipif(not SM90, reason="Hopper SDSA with a block-outer cache")
@pytest.mark.parametrize("indexer_dtype", ["nvfp4", "bf16"])
@pytest.mark.parametrize("kv_dtype", ["nvfp4", "fp8"])
@pytest.mark.parametrize("drafts", [0, 3])
@torch.inference_mode()
def test_sm90_quantized_kv_matches_reference(
    indexer_dtype, kv_dtype, drafts, workspace_init
) -> None:
    spec = BatchSpec([2048, 2049, 2179], [1 + drafts, 1 + drafts, 129])
    config = SdsaConfig(indexer_dtype=indexer_dtype, decode_fused=True)
    worker = worker_config(16, 4096, spec.compute_num_tokens(), kv_dtype, drafts)
    SdsaFixture(worker, config, slack=drafts, packed_core=True).run([spec])


@pytest.mark.parametrize("kv_cache_dtype", ["fp8", "nvfp4"])
def test_sm90_rejects_dcp(kv_cache_dtype, monkeypatch) -> None:
    config = worker_config(16, 4096, 1, kv_cache_dtype)
    config.parallel_config.decode_context_parallel_size = 2
    # The constructor must reject the configuration before it needs an SM90 kernel.
    monkeypatch.setattr(
        current_platform, "is_device_capability", lambda capability: capability == 90
    )
    monkeypatch.setattr(
        parallel_state,
        "get_dcp_world_size_and_rank",
        lambda enabled=True: (2, 0) if enabled else (1, 0),
    )
    with (
        set_current_vllm_config(config),
        pytest.raises(NotImplementedError, match="SM90.*decode context parallelism"),
    ):
        backend.SdsaAttentionImpl(
            num_heads=16,
            head_size=HEAD,
            scale=HEAD**-0.5,
            num_kv_heads=1,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype=kv_cache_dtype,
            topk_indices_buffer=torch.empty(1, 2048, dtype=torch.int32),
            valid_counts_buffer=torch.empty(1, dtype=torch.int32),
            indexer_name="test.sdsa.indexer",
            sdsa_config=NVFP4_KEYS,
        )


@pytest.mark.parametrize(
    ("indexer_dtype", "prefill_core", "top_k", "spec"),
    [
        *[("nvfp4", "union", 2048, s) for s in SHAPES],
        ("nvfp4", "union", 512, SHAPES[2]),
        ("nvfp4", "union", 512, SHAPES[4]),
        ("nvfp4", "token", 2048, SHAPES[2]),
        ("nvfp4", "token", 512, SHAPES[4]),
        ("bf16", "union", 2048, SHAPES[2]),
        ("bf16", "union", 512, SHAPES[4]),
        ("fp8", "token", 2048, SHAPES[2]),
        ("fp8", "token", 2048, SHAPES[3]),
        ("fp8", "token", 512, SHAPES[4]),
        ("fp8", "union", 2048, SHAPES[5]),
    ],
    ids=lambda x: x.name if isinstance(x, BatchSpec) else str(x),
)
@torch.inference_mode()
def test_sdsa_matches_reference(
    indexer_dtype, prefill_core, top_k, spec, monkeypatch, workspace_init
) -> None:
    """One step of each shape matches the reference, and its metadata builds do
    not sync with the host. A row with at most K keys attends to all of them."""
    config = SdsaConfig(
        top_k=top_k, indexer_dtype=indexer_dtype, prefill_core=prefill_core
    )
    worker = worker_config(112, 16384, max(spec.compute_num_tokens(), 1))
    fixture = SdsaFixture(worker, config)
    if indexer_dtype in ("bf16", "fp8"):
        # Interleave another layer's pages so flattening the cache would copy it.
        cache = fixture.layer.indexer_cache
        pages, rows, width = cache.kv_cache.shape
        cache.kv_cache = cache.kv_cache.new_zeros(2 * pages, rows, width)[::2]
    fixture.step(spec)  # warms the pinned host pool, which syncs once
    monkeypatch.setattr(gsd, "_SYNC_CHECK_MODE", "error")
    monkeypatch.setattr(gsd, "_sync_check_enabled", True)
    gsd._install_copy_checkers()
    fixture.run([spec])


@requires_fa4
@torch.inference_mode()
def test_mtp_head_attends_with_its_own_union_masks(workspace_init) -> None:
    """An MTP head takes the main model's prefill plan. With the union core,
    it must attend with the mask rows of its own selections, not those of the
    main model's layer that ran before it."""
    config = SdsaConfig(top_k=512, indexer_dtype="bf16", prefill_core="union")
    spec = SHAPES[2]  # prefill_over_cached_keys: each row selects 512 of its keys
    # 32 heads: groups of 4 rows, whose mask rows differ between the layers.
    worker = worker_config(32, 16384, spec.compute_num_tokens())
    main = SdsaFixture(worker, config, lock=False)
    head = SdsaFixture(worker, config, prefix="test.mtp")
    inputs = main.step(spec)
    with set_forward_context(main.metadata, worker, slot_mapping=main.slot_mapping):
        main.layer(*inputs)
    inputs = head.step(spec)  # another indexer query, so other selections
    head.metadata = {
        name: main.metadata[main_name]
        for name, main_name in zip(head.names, main.names)
    }
    with set_forward_context(head.metadata, worker, slot_mapping=head.slot_mapping):
        head.check(inputs, head.layer(*inputs))


@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
@pytest.mark.parametrize("route", ["dense", "fused", "split"])
@pytest.mark.parametrize(
    ("drafts", "decode_core", "prefill_core"),
    [
        pytest.param(0, "token", "union", marks=requires_fa4),
        pytest.param(1, "fa4", "token", marks=requires_fa4),
        pytest.param(7, "token", "fa4", marks=requires_fa4),
        pytest.param(
            3,
            "token",
            "token",
            marks=pytest.mark.skipif(not SM90, reason="exercises Hopper token cores"),
        ),
    ],
)
@torch.inference_mode()
def test_each_selector_and_core(
    route, drafts, decode_core, prefill_core, kv_cache_dtype, workspace_init
) -> None:
    """Decode of 1 + drafts tokens a request, mixed with prefill, matches the
    reference under each selector ("split": requests of 8K keys and up fused),
    core and KV cache dtype, also when the host knows only upper bounds of the
    lengths (async speculative decoding: a non-uniform decode runs as prefill)."""
    fused = {"dense": False, "fused": True, "split": (8192, 1 << 30)}[route]
    config = SdsaConfig(
        indexer_dtype="nvfp4",
        decode_core=decode_core,
        decode_fused=fused,
        prefill_core=prefill_core,
        prefill_fused=fused,
    )
    rows = 1 + drafts
    worker = worker_config(20, 20480, rows + 307, kv_cache_dtype, drafts=drafts)
    steps = [
        BatchSpec([2], [2]),
        BatchSpec([4097, 8193, 20000], [rows, rows, 129]),
        BatchSpec([16384, 7, 9000], [rows, 7, 300]),
        BatchSpec([16384, 3, 9000], [rows, rows, rows]),
        BatchSpec([9000, 5000, 20000], [rows, 1, rows]),
    ]
    SdsaFixture(worker, config, slack=drafts).run(steps)


@pytest.mark.skipif(SM90, reason="tests both Blackwell NVFP4 decode paths")
@pytest.mark.parametrize("native", [True, False], ids=["from_cache", "converted"])
@pytest.mark.parametrize("drafts", [0, 3])
@torch.inference_mode()
def test_nvfp4_kv_matches_reference(drafts, native, workspace_init) -> None:
    """NVFP4 K/V: decode rows attending straight from the cache, or over their
    keys converted to FP8 (one FMHA launch per conversion launch), mixed with
    prefill, match the reference over the values the cache holds."""
    config = SdsaConfig(indexer_dtype="nvfp4", decode_fused=False)
    rows = 1 + drafts
    worker = worker_config(20, 20480, rows + 307, "nvfp4", drafts=drafts)
    fixture = SdsaFixture(worker, config, slack=drafts)
    impl = fixture.layer.core.impl
    impl.nvfp4_native = native  # type: ignore[attr-defined]
    steps = [
        BatchSpec([4097, 8193, 20000], [rows, rows, rows]),
        BatchSpec([4097, 8193, 20000], [rows, rows, 129]),
        BatchSpec([16384, 7, 9000], [rows, 7, 300]),
        BatchSpec([9000, 5000, 20000], [rows, 1, rows]),
    ]
    fixture.run(steps)


@pytest.mark.skipif(SM90, reason="tests the Blackwell native decode path")
def test_nvfp4_native_refuses_a_top_k_it_cannot_cover() -> None:
    """Decode from the NVFP4 cache covers a row's Top-K in power-of-two chunks,
    so a Top-K of 1000 must fail when the layer is built, not leave slots
    unwritten at run time."""
    worker = worker_config(20, 20480, 307, "nvfp4")
    with (
        torch.device("cuda"),
        set_current_vllm_config(worker),
        pytest.raises(ValueError, match="power-of-two Top-K"),
    ):
        backend.SdsaAttentionImpl(
            num_heads=20,
            head_size=HEAD,
            scale=HEAD**-0.5,
            num_kv_heads=1,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="nvfp4",
            topk_indices_buffer=torch.empty(307, 1000, dtype=torch.int32),
            valid_counts_buffer=torch.empty(307, dtype=torch.int32),
            indexer_name="test.sdsa.indexer",
            sdsa_config=SdsaConfig(indexer_dtype="nvfp4"),
        )


@pytest.mark.parametrize("top_k", [2048, 512])
@pytest.mark.parametrize(
    ("pattern", "spec"),
    [
        ("short", BatchSpec([12288], [3])),
        ("ties", BatchSpec([32768], [3])),
        ("misses", BatchSpec([32768] * 3, [8] * 3)),
        ("over", BatchSpec([32768, 20000], [131, 9])),
        ("over_ties", BatchSpec([32768], [9])),
    ],
)
@torch.inference_mode()
def test_selector_repairs_rows_that_miss(
    pattern, spec, top_k, monkeypatch, workspace_init
) -> None:
    """Where the fused selector's sampled threshold misses (a row short of K, or
    too many candidates), the selection stays exact. Samples sit at offset 0 of
    each run of pages, so the pattern decides what they see."""
    monkeypatch.setattr(prefill, "PANEL_ROWS", 128)
    config = SdsaConfig(top_k=top_k, indexer_dtype="nvfp4", prefill_core="union")
    fixture = SdsaFixture(worker_config(112, 32768, spec.compute_num_tokens()), config)
    fixture.builders[0].sample_offsets.zero_()
    # Keys by page. Against a query of 6s, a "level" key scores above 0 keys.
    keys = fixture.history[..., :128].unflatten(1, (-1, PAGE))
    level = torch.tensor([6.0] + [1.0] * 15, device="cuda").repeat(8)
    keys.zero_()
    if pattern == "short":  # under RANK sampled keys score above a tied run
        keys[0, 60:92] = level
        keys[0, :60, 0] = 2 * level
    if pattern == "misses":  # only each run's first key scores above 0
        keys[:, :: prefill.PAGES, 0] = level
    if pattern in ("over", "over_ties"):  # random or tied; each page's first lowest
        keys.copy_(grid_keys(*keys.shape) if pattern == "over" else level)
        keys[:, :, 0] = -6
    fixture.run([spec], indexer_query=0 if pattern == "ties" else 6)


@pytest.mark.parametrize("indexer_dtype", ["nvfp4", "bf16"])
@torch.inference_mode()
def test_fused_selector_gathers_one_panel_at_a_time(
    indexer_dtype, monkeypatch, workspace_init
) -> None:
    """The fused selector gathers the threshold samples of one panel's requests
    at a time, into an arena sized for one panel, not for every request a step
    can hold. With panels of one tile, the decode and prefill requests after
    the first read samples gathered at the arena's first slot."""
    for module in (prefill, sdsa.attention):
        monkeypatch.setattr(module, "PANEL_ROWS", 128)
    requested = []
    layout = prefill._arena_layout

    def spy(num_requests, *args):
        requested.append(num_requests)
        return layout(num_requests, *args)

    for module in (prefill, sdsa.attention):
        monkeypatch.setattr(module, "_arena_layout", spy)
    config = SdsaConfig(
        indexer_dtype=indexer_dtype,
        decode_fused=True,
        prefill_fused=True,
        prefill_core="union",
    )
    fixture = SdsaFixture(worker_config(20, 20480, 307), config)
    steps = [
        BatchSpec([4097, 8193, 20000], [1, 1, 1]),
        BatchSpec([9000, 5000, 20000], [129, 7, 171]),
    ]
    fixture.run(steps)
    assert requested and max(requested) == 1


@pytest.mark.parametrize("drafts", [0, 3])
@torch.inference_mode()
def test_dense_decode_scores_in_chunks(drafts, monkeypatch, workspace_init) -> None:
    """The dense decode selector scores a rank's decode rows a chunk of whole
    requests at a time when the workspace budget holds fewer rows than a step
    has: here one request's rows, so each decode step runs one chunk per
    request, and still matches the reference."""
    context = 20480
    monkeypatch.setattr(
        sdsa.attention, "_DECODE_SCORE_BYTES", 4 * (1 + drafts) * context
    )
    config = SdsaConfig(indexer_dtype="nvfp4", decode_fused=False)
    rows = 1 + drafts
    worker = worker_config(20, context, 3 * rows + 300, drafts=drafts)
    fixture = SdsaFixture(worker, config, slack=drafts)
    assert fixture.layer.decode_scores[0][0] == rows
    steps = [
        BatchSpec([4097, 8193, 20000], [rows, rows, rows]),
        BatchSpec([9000, 5000, 20000], [rows, rows, 300]),
    ]
    fixture.run(steps)


@pytest.mark.parametrize("dense_only", [True, False])
@torch.inference_mode()
def test_dense_decode_chunks_of_at_most_chunk_requests(
    dense_only, monkeypatch, workspace_init
) -> None:
    """With the dense decode selector alone, its score buffer holds at most
    _DECODE_CHUNK_REQUESTS requests' rows (here 2 of a step's 3), and a step's
    decodes run in even chunks of them, matching the reference. With the fused
    selector the buffer keeps every request's rows."""
    monkeypatch.setattr(sdsa.attention, "_DECODE_CHUNK_REQUESTS", 2)
    assert sdsa.attention.decode_chunks(3, 2) == [(0, 2), (2, 3)]
    assert sdsa.attention.decode_chunks(5, 2) == [(0, 2), (2, 4), (4, 5)]
    rows = 4
    fused = False if dense_only else (16384, 1 << 30)
    config = SdsaConfig(indexer_dtype="nvfp4", decode_fused=fused)
    worker = worker_config(20, 20480, 3 * rows + 300, drafts=rows - 1)
    fixture = SdsaFixture(worker, config, slack=rows - 1)
    assert fixture.layer.decode_scores[0][0] == (2 if dense_only else 3) * rows
    steps = [
        BatchSpec([4097, 8193, 20000], [rows, rows, rows]),
        BatchSpec([9000, 5000, 20000], [rows, rows, 300]),
    ]
    fixture.run(steps)


@pytest.mark.parametrize(
    ("top_k", "heads", "drafts", "route", "indexer_dtype", "kv_cache_dtype"),
    [
        (2048, 20, 0, "dense", "nvfp4", "auto"),
        (2048, 112, 0, "fused", "nvfp4", "fp8"),
        (2048, 112, 3, "split", "nvfp4", "fp8"),
        (512, 20, 0, "dense", "nvfp4", "fp8"),
        (2048, 20, 0, "dense", "nvfp4", "nvfp4"),
        (2048, 112, 0, "fused", "nvfp4", "nvfp4"),
        (512, 112, 3, "split", "nvfp4", "nvfp4"),
        (512, 112, 3, "split", "bf16", "auto"),
        (2048, 112, 3, "split", "fp8", "fp8"),
        (512, 20, 0, "dense", "fp8", "fp8"),
        *[
            pytest.param(
                top_k,
                20,
                3,
                "split",
                "nvfp4",
                kv_dtype,
                marks=pytest.mark.skipif(
                    not SM90, reason="exercises Hopper MTP replay"
                ),
            )
            for top_k in (2048, 512)
            for kv_dtype in ("fp8", "nvfp4")
        ],
    ],
)
@torch.inference_mode()
def test_decode_cudagraph_replays_changed_metadata(
    top_k, heads, drafts, route, indexer_dtype, kv_cache_dtype, workspace_init
) -> None:
    """Decode steps of new lengths replay one full CUDA graph and match the
    reference; padding requests (length 0) select nothing. 20 heads take the
    token core, 112 heads with drafts the FA4 core; NVFP4 K/V attend straight
    from the cache."""
    context = 131072 if heads == 112 else 8192
    fused = {"dense": False, "fused": True, "split": (context // 2, context)}[route]
    config = SdsaConfig(top_k=top_k, indexer_dtype=indexer_dtype, decode_fused=fused)
    rows = 3 * (1 + drafts)
    graphs = dict(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
    worker = worker_config(heads, context, rows, kv_cache_dtype, drafts, **graphs)
    worker.compilation_config.cudagraph_capture_sizes = [rows]  # VllmConfig drops
    worker.compilation_config.max_cudagraph_capture_size = rows  # them without a model
    fixture = SdsaFixture(worker, config)
    graph = CUDAGraphWrapper(fixture.layer, worker, CUDAGraphMode.FULL)
    stream = torch.cuda.Stream()  # CUDA graphs capture off the default stream
    batch = BatchDescriptor(rows, 3, uniform=True)
    q = context // 4
    steps = [[q - 1, 2 * q + 1, 3 * q - 1], [3 * q + 1, q, 7], [2 * q, 3, 0], [0, 0, 0]]
    fixture.run([BatchSpec(steps[0], [1 + drafts] * 3)])  # kernels compile eagerly
    for index, seq_lens in enumerate(steps):
        inputs = fixture.step(BatchSpec(seq_lens, [1 + drafts] * 3))
        stream.wait_stream(torch.cuda.current_stream())
        replay = dict(cudagraph_runtime_mode=CUDAGraphMode.FULL, batch_descriptor=batch)
        forward = set_forward_context(
            fixture.metadata, worker, slot_mapping=fixture.slot_mapping, **replay
        )
        with torch.cuda.stream(stream), forward:
            if index == 0:  # captures the graph
                graph(*inputs)
            output = graph(*inputs)
            assert output is not None
            output = output.clone()
        torch.cuda.current_stream().wait_stream(stream)
        fixture.check(inputs, output)
    graph.clear_graphs()


@requires_fa4
@torch.inference_mode()
def test_union_warm_up(monkeypatch, workspace_init) -> None:
    """The warm-up builds a union kernel per FlashInfer key bitmap size: powers
    of two up to UNION_KEY_LIMIT keys. The indexer's builder registers
    them only if a step can take the union core: at 20 heads, not at 112."""
    kernel = prefill.GROUP_UNION_MASKS_KERNEL
    shapes = dict(group=4, top_k=2048, table_pages=22528, columns=8192)
    keys = kernel.get_warmup_keys(max_model_len=1441792, **shapes)
    sizes = [16384 << n for n in range(5)] + [524288]
    assert [key.num_keys for key in keys] == sizes
    groups = []
    monkeypatch.setattr(
        kernel, "register_warmup", lambda **s: groups.append(s["group"])
    )
    SdsaFixture(worker_config(20, 4096, 2))
    current_workspace_manager().unlock()  # a new worker reserves its workspace
    SdsaFixture(worker_config(112, 4096, 2))
    assert groups == [4]


def test_nvfp4_prefill_launches() -> None:
    """A prefill whose rows select at least its context converts it densely;
    one whose regions exceed the workspace splits into launches that fit."""
    launches, groups = backend._nvfp4_prefill_launches(
        (2816, 50), (200_000, 150_000), 2048, 1 << 20, 65535, 256
    )
    assert launches == [(0, 2, 0, 2866, 200_000)]
    assert groups.tolist() == [[0, 0, 2816, 0, 1], [1, 2816, 50, 200_000, 0]]
    launches, groups = backend._nvfp4_prefill_launches(
        (3000,), (900_000,), 2048, 300_000, 65535, 256
    )
    assert len(launches) == 21
    assert launches[0] == (0, 1, 0, 146, 299_008)
    assert launches[-1] == (20, 21, 2920, 3000, 163_840)
    assert groups[:, 2].sum() == 3000 and not groups[:, 4].any()


def test_nvfp4_mtp_head_takes_the_token_prefill_core(workspace_init) -> None:
    """Regression: an NVFP4 MTP head next to an fp8 target shares the step's
    prefill plan, which must take the token core, the one NVFP4 converts by key
    position on (the head's first prefill failed when the plan followed the
    target's fp8)."""
    config = worker_config(32, 4096, 64, kv_cache_dtype="fp8", drafts=1)
    spec_config: Any = config.speculative_config  # worker_config's stand-in
    spec_config.kv_cache_dtype = "nvfp4"
    spec_config.draft_model_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="nemotron_shortcut_mtp"),
        hf_text_config=SimpleNamespace(mtp_use_repeated_layer=True),
    )
    indexer_builder = SdsaFixture(config).builders[0]
    assert indexer_builder.prefill_dtype == "nvfp4"


def _block_outer_nvfp4_pages(num_pages: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The NVFP4 core's kernel pages over packed block rows of 4 pages, with
    the kernel page ids of a request of `num_pages` pages."""
    block = 4 * PAGE
    spec = backend.SdsaAttentionBackend.customize_spec(
        AttentionSpec(
            block_size=block,
            num_kv_heads=1,
            head_size=HEAD,
            dtype=torch.uint8,
            kv_quant_mode=KVQuantMode.NVFP4,
        )
    )
    group = AttentionGroup(
        backend.SdsaAttentionBackend, ["core"], spec, 0, kernel_block_size=PAGE
    )
    num_blocks = -(-num_pages // 4) + 1
    row = 3 * spec.page_size_bytes  # other layers' pages between blocks
    rows = torch.zeros(num_blocks, row, device="cuda", dtype=torch.uint8)
    manager = rows[:, : spec.page_size_bytes].view(num_blocks, 1, block, 288)
    pages = group.map_kv_cache_to_kernel_blocks(manager)
    pages = pages.view(len(pages), 2, PAGE, -1)
    # The request's blocks 1, 0, 2, ...: not in pool order.
    blocks = torch.arange(num_blocks, device="cuda")
    blocks[:2] = blocks[:2].flip(0)
    table = blocks[:, None] * group.kernel_block_stride + torch.arange(4, device="cuda")
    return pages, table.flatten()[:num_pages].int()


@pytest.mark.parametrize(
    "verify_conversion",
    [
        pytest.param(False, id="writer"),
        pytest.param(
            True,
            id="conversion",
            marks=pytest.mark.skipif(
                SM90 or not sdsa.flashinfer_ops.has_nvfp4_kv_conversion(),
                reason="FlashInfer NVFP4-to-FP8 conversion requires Blackwell",
            ),
        ),
    ],
)
@torch.inference_mode()
def test_nvfp4_writer_and_conversion_roundtrip(verify_conversion: bool) -> None:
    """VLLM's NVFP4 cache writer and FlashInfer's conversion by key position
    give back the BF16 inputs: a K/V scale layout both get wrong fails. The
    kernel pages of packed block rows (4 per block, other layers' pages between
    blocks) hold the same bytes as a cache allocated in kernel pages."""
    torch.manual_seed(123)
    tokens = 448
    x = torch.randn(tokens, 1, HEAD, device="cuda")
    x *= torch.linspace(0.1, 6.0, tokens, device="cuda")[:, None, None]
    y = (
        torch.randn_like(x)
        * torch.linspace(3.0, 0.1, tokens, device="cuda")[:, None, None]
    )
    x, y = x.bfloat16(), y.bfloat16()
    cache = torch.zeros(7, 2, PAGE, 144, device="cuda", dtype=torch.uint8)
    k_scale, v_scale = (torch.tensor(value, device="cuda") for value in (0.03, 0.07))
    slots = torch.arange(tokens, device="cuda")

    def write(pages: torch.Tensor, slots: torch.Tensor) -> None:
        key_cache, value_cache = pages.transpose(1, 2).chunk(2, dim=-2)
        ops.reshape_and_cache_flash(
            x, y, key_cache, value_cache, slots, "nvfp4", k_scale, v_scale
        )

    write(cache, slots)
    compact = cache
    cache, block_table = _block_outer_nvfp4_pages(compact.shape[0])
    slots = block_table.long().repeat_interleave(PAGE) * PAGE + slots % PAGE
    write(cache, slots)
    assert torch.equal(cache[block_table], compact)
    if not verify_conversion:
        return

    from flashinfer.sdsa.token_sparse import gather_nvfp4_kv_cache_by_position

    k, v = cache.chunk(2, dim=1)
    kd, ks = nvfp4_split_data_scale(k)
    vd, vs = nvfp4_split_data_scale(v)
    # One row selecting positions 0 .. tokens - 1 of one request.
    positions = torch.full((1, 512), -1, dtype=torch.int32, device="cuda")
    positions[0, :tokens] = torch.arange(tokens, device="cuda", dtype=torch.int32)
    out = torch.empty(512, 1, 1, 2 * HEAD, dtype=E4M3, device="cuda")
    seq_lens = torch.empty(1, device="cuda", dtype=torch.int32)
    gather_nvfp4_kv_cache_by_position(
        (kd, vd),
        (ks, vs),
        positions,
        torch.zeros(1, device="cuda", dtype=torch.int32),
        block_table[None],
        out=out,
        block_tables=torch.empty(1, 2, 512, device="cuda", dtype=torch.int32),
        seq_lens=seq_lens,
    )
    assert seq_lens.item() == tokens
    for original, converted, scale in zip(
        (x, y), out[:tokens].chunk(2, dim=-1), (k_scale, v_scale)
    ):
        # The conversion divides by 6 to fit E4M3.
        reconstructed = converted.reshape(tokens, 1, HEAD).float() * (6 * scale)
        relative_rmse = (
            (reconstructed - original.float()).square().mean()
            / original.float().square().mean()
        ).sqrt()
        assert relative_rmse.item() < 0.14


@pytest.mark.parametrize(
    ("dcp_rank", "expected"),
    [
        # No DCP: request 0 writes positions 63, 64 and 65 (pages 5, 2, 2);
        # request 1, 0; padded request 2 (positions -2, -1), none.
        (None, [5 * PAGE + 63, 2 * PAGE, 2 * PAGE + 1, 9 * PAGE, -1, -1, -1, -1]),
        # DCP rank 1 of 2: positions 63 and 65 only, at local positions 31, 32.
        (1, [5 * PAGE + 31, -1, 5 * PAGE + 32, -1, -1, -1, -1, -1]),
    ],
)
def test_builder_slots_address_its_kernel_pages(dcp_rank, expected) -> None:
    """A builder derives its cache's slots from its block table of kernel pages
    (vLLM computes none for a self-addressed cache), -1 for the step's padding,
    a padded request's tokens (no position) and, under DCP, the positions
    other ranks hold."""
    builder = object.__new__(backend.SdsaPagesMetadataBuilder)
    builder.kv_cache_spec = SimpleNamespace(block_size=PAGE)
    builder.slots = torch.full((16,), 7, dtype=torch.int64, device="cuda")
    builder.written = torch.zeros_like(builder.slots)
    builder.dcp_world, builder.dcp_rank = (1, 0) if dcp_rank is None else (2, dcp_rank)
    builder.dcp_interleave = 1
    builder.tokens = torch.arange(16, device="cuda")
    common = SimpleNamespace(
        slot_mapping=torch.full((8,), -1, device="cuda"),  # 6 tokens, 2 padding
        num_actual_tokens=6,
        num_reqs=3,
        max_query_len=3,
        query_start_loc_cpu=torch.tensor([0, 3, 4, 6], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 3, 4, 6], dtype=torch.int32, device="cuda"),
        seq_lens=torch.tensor([66, 1, 0], dtype=torch.int32, device="cuda"),
        block_table_tensor=torch.tensor(
            [[5, 2], [9, 0], [7, 3]], dtype=torch.int32, device="cuda"
        ),
    )
    assert builder.kernel_page_slots(common).tolist() == expected


@torch.inference_mode()
def test_uniform_slots_skip_missing_positions_and_padding() -> None:
    rows = 300
    slots = torch.full((2 * rows + 2,), -1, device="cuda")
    config = worker_config(20, 8192, len(slots))
    spec = AttentionSpec(
        block_size=PAGE, num_kv_heads=1, head_size=HEAD, dtype=torch.bfloat16
    )
    builder = backend.SdsaPagesMetadataBuilder(spec, ["core"], config, slots.device)
    starts = torch.arange(3, dtype=torch.int32) * rows
    common = CommonAttentionMetadata(
        query_start_loc=starts.cuda(),
        query_start_loc_cpu=starts,
        seq_lens=torch.tensor([1, rows], dtype=torch.int32, device="cuda"),
        num_reqs=2,
        num_actual_tokens=len(slots),
        max_query_len=rows,
        max_seq_len=rows,
        block_table_tensor=torch.arange(10, dtype=torch.int32, device="cuda").view(
            2, 5
        ),
        slot_mapping=slots,
    )
    expected = slots.clone()
    expected[rows - 1] = 0
    expected[rows : 2 * rows] = 5 * PAGE + torch.arange(rows, device="cuda")
    assert torch.equal(builder.build(0, common).slot_mapping, expected)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mapped = builder.kernel_page_slots(common)
    # A shorter replay can advance the padded row's length between draft steps.
    common.query_start_loc[-1] = rows
    graph.replay()
    expected[rows:] = -1
    assert torch.equal(mapped, expected)


@pytest.mark.parametrize("query_lens", [(1, 1, 1), (1, 1, 0)], ids=["full", "padded"])
@torch.inference_mode()
def test_draft_decode_update_matches_build(query_lens, workspace_init) -> None:
    """A draft decode step's metadata, updated in place by a CUDA graph after
    the lengths advance and a draft prefill reuses the builders' buffers, is
    exactly what build() makes for the advanced batch. A padded request (no
    query) sends the slots down their general path."""
    fixture = SdsaFixture(worker_config(20, 8192, 12, drafts=3))
    assert all(b.supports_draft_decode_metadata_update for b in fixture.builders)
    seq_lens = [4095, 64, query_lens[-1]]
    fixture.step(BatchSpec(seq_lens, list(query_lens)))
    metadata = [fixture.metadata[name] for name in fixture.names]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for builder, own in zip(fixture.builders, metadata):
            builder.update_draft_decode_metadata(own)
    fixture.step(BatchSpec([100, 200, 300], [4, 4, 4]))  # a draft prefill
    advanced = [length + query for length, query in zip(seq_lens, query_lens)]
    fixture.lengths[0, :4] = torch.tensor([0, *accumulate(query_lens)])
    fixture.lengths[1, :3] = torch.tensor(advanced)
    graph.replay()
    updated = [
        {
            field.name: value.clone() if isinstance(value, torch.Tensor) else value
            for field in fields(own)
            if field.name != "common"
            for value in [getattr(own, field.name)]
        }
        for own in metadata
    ]
    fixture.step(BatchSpec(advanced, list(query_lens)))
    for name, own in zip(fixture.names, updated):
        built = fixture.metadata[name]
        for key, value in own.items():
            expected = getattr(built, key)
            if isinstance(value, torch.Tensor):
                assert torch.equal(value, expected), key
            else:
                assert value == expected, key


@pytest.mark.parametrize("top_k", [512, 2048])
def test_sdsa_retains_logical_selections_before_prefill_union(top_k):
    """Unpad tiled query rows without converting their keys to physical slots."""
    positions = torch.arange(top_k, device="cuda", dtype=torch.int32)[None, :]
    offsets = 7 * torch.arange(5, device="cuda", dtype=torch.int32)[:, None]
    positions = (positions + offsets) % top_k
    positions[:, -3:] = -1
    query_rows = torch.tensor([-1, 2, 0, -1, 1], device="cuda", dtype=torch.int32)
    expected = positions.clone()
    storage = torch.full((4, top_k + 16), -99, device="cuda", dtype=torch.int32)
    output = storage[:, 8 : 8 + top_k]
    prefill._store_logical_topk[(5,)](
        positions,
        query_rows,
        output,
        positions.stride(0),
        output.stride(0),
        top_k,
    )
    torch.testing.assert_close(output[:3], expected[[2, 4, 1]])
    assert (output[3] == -99).all()
    assert (storage[:, :8] == -99).all() and (storage[:, -8:] == -99).all()


@pytest.mark.parametrize("prefill_fused", [False, True])
@pytest.mark.parametrize(
    "prefill_core", [pytest.param("union", marks=requires_fa4), "token"]
)
@pytest.mark.parametrize("query_lens", [(3, 3), (1, 5), (129, 5)])
@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
@torch.inference_mode()
def test_sdsa_mtp_reuses_last_query_selection_until_refresh(
    query_lens, prefill_fused, prefill_core, kv_cache_dtype, workspace_init
):
    """Reuse logical selections, keep writing attention K/V, then refresh."""
    config = SdsaConfig(
        indexer_dtype="bf16",
        prefill_core=prefill_core,
        prefill_fused=prefill_fused,
        mtp_include_draft_tokens=False,
    )
    fixture = SdsaFixture(
        worker_config(16, 8192, sum(query_lens), kv_cache_dtype, drafts=3), config
    )
    layer = fixture.layer
    impl = cast(backend.SdsaAttentionImpl, layer.core.impl)
    layer.enable_mtp_index_sharing()
    seq_lens = (4096, 6144)
    inputs = fixture.step(BatchSpec(list(seq_lens), list(query_lens)))
    with set_forward_context(
        fixture.metadata, fixture.config, slot_mapping=fixture.slot_mapping
    ):
        layer(*inputs)
    logical = layer.topk_indices[: sum(query_lens)].clone()
    buffers = (layer.topk_indices, layer.valid_counts, fixture.builders[0].mask)
    snapshots = [buffer.clone() for buffer in buffers]
    selected = fixture.selected_positions(sum(query_lens))
    for buffer, snapshot in zip(buffers, snapshots):
        buffer.copy_(snapshot)
    torch.testing.assert_close(logical.sort(1).values, selected.sort(1).values.int())

    last = torch.tensor(list(accumulate(query_lens)), device="cuda") - 1
    layer.compact_topk_indices(last)
    frozen = logical[last]
    layer.skip_topk = True
    for step in (1, 2):
        lengths = [length + step for length in seq_lens]
        inputs = fixture.step(BatchSpec(lengths, [1, 1]))
        if step == 2:  # token 1 has no slot: the core writes it nowhere
            fixture.core_slots[1] = -1
            fixture.metadata[fixture.names[1]].slot_mapping[1] = -1
        old_core = fixture.kv_cache.clone()
        old_indexer = layer.indexer_cache.kv_cache.clone()
        with set_forward_context(
            fixture.metadata, fixture.config, slot_mapping=fixture.slot_mapping
        ):
            output = layer(None, None, *inputs[2:])
        torch.testing.assert_close(layer.topk_indices[:2], frozen)
        assert torch.equal(layer.indexer_cache.kv_cache, old_indexer)
        slots = fixture.core_slots[:2]
        live = slots >= 0
        core_rows = fixture.kv_cache.view(-1, 2 * HEAD)
        expected_kv = torch.cat((inputs[3].flatten(1), inputs[4].flatten(1)), -1)
        cached = core_rows.view(E4M3).float() if impl.fp8_kv else core_rows
        if impl.fp8_kv:
            cached *= torch.tensor([K_SCALE] * HEAD + [V_SCALE] * HEAD, device="cuda")
        torch.testing.assert_close(
            cached[slots[live]].float(),
            expected_kv[live].float(),
            **(dict(rtol=0.07, atol=0.001) if impl.fp8_kv else dict(rtol=0, atol=0)),
        )
        old_core.view(-1, 2 * HEAD)[slots[live]] = core_rows[slots[live]]
        assert torch.equal(fixture.kv_cache, old_core)
        selected_slots = fixture.core_slot[
            fixture.request[:, None], frozen.clamp(min=0)
        ]
        keys, values = cached[selected_slots].float().chunk(2, -1)
        query = inputs[2].float()
        if impl.fp8_kv:
            query = (query / Q_SCALE).to(E4M3).float() * Q_SCALE
        scores = query @ keys.transpose(1, 2) * impl.scale
        scores.masked_fill_(frozen[:, None] < 0, -torch.inf)
        torch.testing.assert_close(
            output.float(),
            scores.softmax(-1) @ values,
            **(
                dict(rtol=0.06, atol=0.08)
                if impl.fp8_kv
                else dict(rtol=0.02, atol=0.01)
            ),
        )

    layer.skip_topk = False
    inputs = fixture.step(BatchSpec([length + 3 for length in seq_lens], [1, 1]))
    scratch = layer.prefill_topk_indices.clone()
    with set_forward_context(
        fixture.metadata, fixture.config, slot_mapping=fixture.slot_mapping
    ):
        output = layer(*inputs)
    fixture.check(inputs, output)
    torch.testing.assert_close(layer.prefill_topk_indices, scratch)


@pytest.mark.parametrize("top_k", [512, 2048])
@pytest.mark.parametrize("route", ["dense", "fused", "split"])
@pytest.mark.parametrize("rows_per_request", [1, 4])
@torch.inference_mode()
def test_sdsa_shared_mtp_keeps_new_keys(route, rows_per_request, top_k) -> None:
    """Graph replays fill spare slots, then evict oldest logical keys, once."""
    rows = 5 * rows_per_request
    history = torch.randperm(top_k, generator=torch.Generator().manual_seed(0))
    initial = torch.full((rows, top_k), -1, dtype=torch.int32)
    lengths = (
        torch.tensor(
            [5, top_k + 2, -rows_per_request, top_k + 10, top_k - 1],
            dtype=torch.int32,
        )
        + rows_per_request
    )
    for row in range(rows):
        request = row // rows_per_request
        if request == 0:
            initial[row, :5] = torch.tensor([2, 0, 4, 1, 3])
        elif request in (1, 2):
            initial[row] = history
        elif request == 3:
            initial[row, 0] = (
                lengths[request] - rows_per_request + row % rows_per_request
            )
        else:
            initial[row, : top_k - 1] = torch.arange(top_k - 2, -1, -1)
    # Offset views exercise unaligned pointers and a non-contiguous row stride.
    storage = torch.full((rows + 2, top_k + 1), -2, dtype=torch.int32, device="cuda")
    indices = storage[1:-1, :top_k]
    indices.copy_(initial)
    dense = (
        None if route == "fused" else torch.zeros(5, dtype=torch.int32, device="cuda")
    )
    fused = (
        None if route == "dense" else torch.zeros(5, dtype=torch.int32, device="cuda")
    )

    def update():
        attention._include_mtp_draft_token[(rows,)](
            indices, dense, fused, indices.stride(0), rows_per_request, top_k
        )

    update()
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        update()
    selected = [[key for key in row if key >= 0] for row in initial.tolist()]
    use_fused = torch.arange(5) % 2 == 1
    for step in range(4):
        current = lengths + step
        current[2] = 0  # graph padding must remain unchanged
        if dense is not None:
            dense.copy_(
                current.masked_fill(use_fused, 0) if route == "split" else current
            )
        if fused is not None:
            fused.copy_(
                current.masked_fill(~use_fused, 0) if route == "split" else current
            )
        for row, keys in enumerate(selected):
            position = int(current[row // rows_per_request]) - rows_per_request
            position += row % rows_per_request
            if position >= 0 and position not in keys:
                if len(keys) == top_k:
                    keys.remove(min(keys))
                keys.append(position)
        graph.replay()
        # Replaying the same position twice must not insert it twice or evict twice.
        graph.replay()
        expected = torch.tensor(
            [keys + [-1] * (top_k - len(keys)) for keys in selected], dtype=torch.int32
        )
        assert torch.equal(indices.cpu().sort(1).values, expected.sort(1).values)
    assert bool((storage[0] == -2).all() & (storage[-1] == -2).all())
    assert bool((storage[:, -1] == -2).all())


@triton.jit
def _expand_nvfp4(data, scales, out):
    tokens = tl.program_id(0) * 64 + tl.arange(0, 64)
    pages = tl.full((64,), 0, tl.int32)
    values = _decode_fp8(data, scales, 0, 0, pages, tokens, tokens >= 0, 64, False)
    offset = tokens[:, None] * 256 + tl.arange(0, 256)[None, :]
    tl.store(out + offset, values.to(tl.uint8, bitcast=True))


def test_nvfp4_native_all_scale_and_value_bytes() -> None:
    """Cross all E4M3 scale bytes with all pairs of E2M1 values."""
    codes = torch.arange(256, dtype=torch.uint8, device="cuda")
    scales = codes.view(E4M3)
    data = codes.repeat(256)
    out = torch.empty((256, 256, 2), dtype=torch.uint8, device="cuda")
    _expand_nvfp4[(8,)](data, scales.repeat_interleave(32), out)

    fp4 = torch.tensor(E2M1, dtype=torch.float32, device="cuda")
    fp4[8] = -0.0
    pairs = torch.stack((fp4[codes.int() & 15], fp4[codes.int() >> 4]), dim=-1)
    ref = (scales.float()[:, None, None] * pairs / 6).to(E4M3).view(torch.uint8)
    ref[scales.float().isnan()] = 0x7F
    assert torch.equal(out, ref)


@pytest.mark.parametrize(
    "heads, first, last, splits",
    [
        (8, 38, 114, 8),
        (8, 115, 152, 4),
        (8, 153, 171, 8),
        (8, 172, 228, 4),
        (8, 229, 304, 1),
        (8, 305, 380, 4),
        (32, 305, 380, 1),
    ],
)
def test_nvfp4_native_splits(heads: int, first: int, last: int, splits: int) -> None:
    for rows in range(first, last + 1):
        assert decode_config(rows, 152, heads, 2048, (10, 3))[0] == splits
        assert decode_config(rows, 152, heads, 2048, (10, 0))[0] == splits
    assert decode_config(176, 148, heads, 2048, (10, 3)) == (1, False, heads == 32)
    assert decode_config(176, 152, heads, 1024, (10, 3)) == (1, False, False)
    assert decode_config(176, 152, heads, 2048, (9, 0)) == (1, False, False)


@pytest.mark.parametrize(
    "heads, rows",
    [(32, rows) for rows in (3, 300, 320)]
    + [(8, rows) for rows in (40, 72, 128, 152, 160, 192, 320)],
)
@pytest.mark.parametrize("with_lengths", [False, True], ids=["minus_one", "lengths"])
@torch.inference_mode()
@pytest.mark.skipif(SM90, reason="tests the Blackwell native decode path")
def test_nvfp4_native_decode_matches_fp8_path(heads, rows, with_lengths) -> None:
    """Decode straight from the NVFP4 cache (nvfp4_native.decode) reads each
    selected key as FlashInfer's conversion writes it. Its outputs are about as
    close to an FP32 reference over the converted keys as trtllm-gen's over
    them (they differ in accumulation order, and in which maximum P is rounded
    to E4M3 against), its base-2 LSEs are the reference's to FP32 rounding, and
    a row of no keys gives 0 and -inf. With few rows each row's keys are split
    over programs; with lengths, entries past a row's count are not read."""
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache
    from flashinfer.sdsa.token_sparse import gather_nvfp4_kv_cache_by_position
    from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

    from vllm.models.nemotron_shortcut.nvidia.sdsa import nvfp4_native

    torch.manual_seed(rows)
    top_k, pages = 2048, 128
    cache = torch.zeros(
        pages, 2, PAGE, nvfp4_kv_cache_full_dim(HEAD), dtype=torch.uint8, device="cuda"
    )
    key, value = torch.randn(2, pages * PAGE, 1, HEAD, device="cuda").bfloat16()
    key_cache, value_cache = cache.transpose(1, 2).chunk(2, dim=-2)
    ops.reshape_and_cache_flash(
        key,
        value,
        key_cache,
        value_cache,
        torch.arange(pages * PAGE, device="cuda"),
        "nvfp4",
        torch.tensor(K_SCALE, device="cuda"),
        torch.tensor(V_SCALE, device="cuda"),
    )
    (keys, key_scales), (values, value_scales) = (
        nvfp4_split_data_scale(side) for side in cache.chunk(2, dim=1)
    )
    # Two requests of half the pages each. Each row lists distinct positions of
    # its request, `counts` of them, then -1 (or other positions, past lengths).
    block_table = torch.randperm(pages, dtype=torch.int32, device="cuda").view(2, -1)
    requests = torch.randint(0, 2, (rows,), dtype=torch.int32, device="cuda")
    counts = torch.randint(1, top_k + 1, (rows,), dtype=torch.int32, device="cuda")
    counts[0] = 0
    positions = torch.rand(rows, pages // 2 * PAGE, device="cuda").argsort(1)
    positions = positions[:, :top_k].int()
    listed = torch.arange(top_k, device="cuda") < counts[:, None]
    lists = positions.masked_fill(~listed, -1)
    query = (torch.randn(rows, heads, HEAD, device="cuda") * 2 / Q_SCALE).to(E4M3)
    bmm1, bmm2 = HEAD**-0.5 * Q_SCALE * K_SCALE * 6, V_SCALE * 6
    out = torch.empty(rows, heads, HEAD, dtype=torch.bfloat16, device="cuda")
    lse = torch.empty(rows, heads, device="cuda")
    scratch = (
        torch.empty(rows * top_k, dtype=torch.int32, device="cuda"),
        torch.empty(64 << 20, dtype=torch.uint8, device="cuda"),
    )

    slots = positions if with_lengths else lists
    decode = partial(
        nvfp4_native.decode,
        query,
        (keys, values),
        (key_scales, value_scales),
        slots,
        requests,
        block_table,
        bmm1,
        bmm2,
        out,
        scratch,
        lengths=counts if with_lengths else None,
    )
    decode(lse=lse)
    if (heads, rows) in ((8, 160), (32, 300)):
        # Compare replay with the LSE path, which always converts V late.
        expected_out = out.clone()
        original = slots.clone()
        slots.fill_(-1)
        decode()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            decode()
        slots.copy_(original)
        graph.replay()
        assert torch.equal(out, expected_out)

    # The FP8 path: the same keys converted, then trtllm-gen with its LSEs.
    fp8 = torch.empty(rows * top_k, 1, 1, 2 * HEAD, dtype=E4M3, device="cuda")
    tables = torch.empty(rows, 2, top_k, dtype=torch.int32, device="cuda")
    lengths = torch.empty(rows, dtype=torch.int32, device="cuda")
    gather_nvfp4_kv_cache_by_position(
        (keys, values),
        (key_scales, value_scales),
        lists,
        requests,
        block_table,
        out=fp8,
        block_tables=tables,
        seq_lens=lengths,
    )
    assert torch.equal(lengths, counts)
    sms = num_compute_units(query.device.index)
    counters = torch.zeros(
        get_trtllm_gen_multi_ctas_kv_counter_bytes(backend._CORE_MAX_ROWS, heads, sms),
        dtype=torch.uint8,
        device="cuda",
    )
    fmha = torch.empty_like(out)
    trtllm_batch_decode_with_kv_cache(
        query,
        fp8.chunk(2, dim=-1),
        torch.zeros(128 << 20, dtype=torch.uint8, device="cuda"),
        tables,
        lengths,
        top_k,
        bmm1_scale=bmm1,
        bmm2_scale=bmm2,
        out=fmha,
        backend="trtllm-gen",
        uses_shared_paged_kv_idx=False,
        multi_ctas_kv_counter_buffer=counters,
        sparse_top_k=top_k,
        lse=torch.empty_like(lse),
    )
    live = counts > 0
    assert not out[~live].any() and (lse[~live] == -torch.inf).all()
    rows_fp8 = fp8.view(rows, top_k, 2 * HEAD)[live].float()
    logits = torch.einsum("rhd,rkd->rhk", query[live].float(), rows_fp8[..., :HEAD])
    logits = (logits * bmm1).masked_fill(~listed[live, None, :], -torch.inf)
    weights = logits.softmax(-1)
    expected = torch.einsum("rhk,rkd->rhd", weights, rows_fp8[..., HEAD:]) * bmm2
    error = (out[live].float() - expected).abs().mean()
    fp8_path_error = (fmha[live].float() - expected).abs().mean()
    # A reorder: at most 1.5x the mean error of the path it replaces.
    assert error <= 1.5 * fp8_path_error, (error, fp8_path_error)
    expected_lse = logits.logsumexp(-1) / math.log(2)
    torch.testing.assert_close(lse[live], expected_lse, atol=1e-4, rtol=0)


@torch.inference_mode()
def test_write_index_qk_fp8_scaling_and_edge_cases() -> None:
    """FP8 write saturates keys, scales queries by E4M3_MAX / amax, and avoids
    NaN on zero, tiny or inf rows."""
    key = torch.zeros(2, 128, dtype=torch.bfloat16, device="cuda")
    key[0, :3] = torch.tensor([600.0, -500.0, 1.5])
    key[1] = 10.0
    keys = torch.zeros(1, PAGE, 128, dtype=E4M3, device="cuda")
    query = torch.zeros(5, 128, dtype=torch.bfloat16, device="cuda")
    query[0, :2] = torch.tensor([2.0, -0.5])
    query[1, :2] = torch.tensor([896.0, -224.0])
    query[2, 0], query[3, 0] = 2.0**-120, float("inf")
    packed_query = torch.empty(5, 128, dtype=E4M3, device="cuda")
    prefill.write_index_qk(
        key,
        torch.tensor([1, -1], device="cuda"),
        keys,
        query,
        torch.arange(5, device="cuda"),
        packed_query,
    )
    assert keys[0, 1, :3].float().tolist() == [prefill.E4M3_MAX, -prefill.E4M3_MAX, 1.5]
    assert bool((keys[0, 0].float() == 0).all())
    assert packed_query[:2, :2].float().tolist() == [[prefill.E4M3_MAX, -112.0]] * 2
    assert not bool(packed_query.isnan().any())
    assert packed_query[2:5, 0].float().tolist() == [0.0, prefill.E4M3_MAX, 0.0]


def test_core_cache_is_replicated_across_tp():
    spec = backend.SdsaAttentionBackend.customize_spec(
        AttentionSpec(
            block_size=PAGE, num_kv_heads=1, head_size=HEAD, dtype=torch.uint8
        )
    )
    assert layer_tp_replicas(spec, tp_size=4, dcp_size=1) == 4
