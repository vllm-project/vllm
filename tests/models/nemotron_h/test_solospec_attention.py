# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SoloSpec's FlashInfer backend of Nemotron-H on compute capability 10.x: the
rows of non-causal draft blocks run as trtllm-gen decode requests, eager and in
FULL CUDA graphs, and every other batch takes the stock path."""

import pytest
import torch
import torch.nn.functional as F
from transformers import NemotronHConfig

from tests.v1.attention.utils import create_vllm_config
from vllm.config import SpeculativeConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.attention import Attention
from vllm.models.nemotron_h.nvidia.solospec_attention import (
    RowsAsRequestsDecode,
    SoloSpecFlashInferBackend,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import AttentionCGSupport, CommonAttentionMetadata
from vllm.v1.attention.backends.flashinfer import (
    FlashInferBackend,
    FlashInferMetadata,
    FlashInferTrtllmAPIDecode,
)

pytestmark = pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="The trtllm-gen decode kernel needs compute capability 10.x.",
)

# An attention layer of Nemotron-H: the heads and their size from the defaults
# of its config.
HF_CONFIG = NemotronHConfig()
NUM_HEADS = HF_CONFIG.num_attention_heads
NUM_KV_HEADS = HF_CONFIG.num_key_value_heads
HEAD_SIZE = HF_CONFIG.head_dim
PAGE_SIZE = 16
MAX_MODEL_LEN = 1024
MAX_NUM_REQS = 4
PAGES_PER_REQ = cdiv(MAX_MODEL_LEN, PAGE_SIZE)
DEVICE = torch.device("cuda")


def server_config(
    num_speculative_tokens: int, non_causal: bool, max_num_batched_tokens: int = 8192
) -> VllmConfig:
    """A server configuration with draft blocks of `1 + num_speculative_tokens`
    rows. SoloSpec's draft pass builds its metadata with `non_causal`."""
    config = create_vllm_config(
        max_model_len=MAX_MODEL_LEN,
        block_size=PAGE_SIZE,
        max_num_seqs=MAX_NUM_REQS,
        max_num_batched_tokens=max_num_batched_tokens,
    )
    # trtllm-gen reads pages with the heads outside the tokens.
    config.cache_config.kv_cache_layout = "LBHNC"
    config.attention_config.use_non_causal = non_causal
    config.speculative_config = SpeculativeConfig(
        method="ngram", num_speculative_tokens=num_speculative_tokens
    )
    return config


class PagedLayer:
    """An attention layer of Nemotron-H built with `backend` as the model
    builds it, its metadata builder and a paged KV cache. The requests' block
    table and sequence lengths, the queries and the output keep their address,
    as the runner's buffers do."""

    def __init__(
        self, backend: type[FlashInferBackend], config: VllmConfig, prefix: str
    ):
        self.layer = Attention(
            NUM_HEADS,
            HEAD_SIZE,
            HEAD_SIZE**-0.5,
            num_kv_heads=NUM_KV_HEADS,
            cache_config=config.cache_config,
            prefix=prefix,
            attn_backend=backend,
        )
        layer_config = self.layer.get_kv_cache_config(config)
        assert layer_config is not None
        self.spec = layer_config.spec
        self.builder = backend.get_builder_cls()(self.spec, [prefix], config, DEVICE)
        # Page 0 is the null block.
        num_pages = 1 + MAX_NUM_REQS * PAGES_PER_REQ
        self.kv_cache = torch.zeros(
            (num_pages, NUM_KV_HEADS, PAGE_SIZE, 2 * HEAD_SIZE),
            dtype=torch.bfloat16,
            device=DEVICE,
        )
        self.block_table = torch.zeros(
            (MAX_NUM_REQS, PAGES_PER_REQ), dtype=torch.int32, device=DEVICE
        )
        self.seq_lens = torch.zeros(MAX_NUM_REQS, dtype=torch.int32, device=DEVICE)
        max_tokens = MAX_NUM_REQS * (1 + config.num_speculative_tokens)
        shape = (max_tokens, NUM_HEADS, HEAD_SIZE)
        self.query = torch.zeros(shape, dtype=torch.bfloat16, device=DEVICE)
        self.output = torch.zeros_like(self.query)

    def prepare(
        self, context_lens: list[int], rows: int, causal: bool, seed: int
    ) -> CommonAttentionMetadata:
        """Writes random pages, keys, values and queries for requests of
        `context_lens` committed tokens and `rows` new rows each, and returns
        the batch's metadata. The longest sequence is `MAX_MODEL_LEN`, the
        bound a captured graph is built with."""
        generator = torch.Generator(DEVICE).manual_seed(seed)
        num_reqs = len(context_lens)
        pages = 1 + torch.randperm(
            MAX_NUM_REQS * PAGES_PER_REQ, generator=generator, device=DEVICE
        )
        self.block_table.copy_(pages.view(MAX_NUM_REQS, PAGES_PER_REQ))
        seq_lens = [context_len + rows for context_len in context_lens]
        self.seq_lens[:num_reqs].copy_(torch.tensor(seq_lens))
        slots = []
        for i, seq_len in enumerate(seq_lens):
            positions = torch.arange(seq_len, device=DEVICE)
            page_ids = self.block_table[i, positions // PAGE_SIZE].long()
            offsets = positions % PAGE_SIZE
            shape = (seq_len, NUM_KV_HEADS, 2 * HEAD_SIZE)
            self.kv_cache[page_ids, :, offsets] = torch.randn(
                shape, generator=generator, device=DEVICE
            ).to(torch.bfloat16)
            slots.append((page_ids * PAGE_SIZE + offsets)[-rows:])
        num_tokens = num_reqs * rows
        self.query[:num_tokens].normal_(generator=generator)
        query_start_loc = torch.arange(0, num_tokens + 1, rows, dtype=torch.int32)
        return CommonAttentionMetadata(
            query_start_loc=query_start_loc.to(DEVICE),
            query_start_loc_cpu=query_start_loc,
            seq_lens=self.seq_lens[:num_reqs],
            num_reqs=num_reqs,
            num_actual_tokens=num_tokens,
            max_query_len=rows,
            max_seq_len=MAX_MODEL_LEN,
            block_table_tensor=self.block_table[:num_reqs],
            slot_mapping=torch.cat(slots),
            causal=causal,
            seq_lens_cpu_upper_bound=torch.tensor(seq_lens, dtype=torch.int32),
        )

    def forward(self, metadata: FlashInferMetadata) -> torch.Tensor:
        """The layer's attention over the cache, into the persistent output."""
        num_tokens = metadata.num_actual_tokens
        output = self.output[:num_tokens]
        self.layer.impl.forward(
            self.layer,
            self.query[:num_tokens],
            None,
            None,
            self.kv_cache,
            metadata,
            output,
        )
        return output

    def non_causal_reference(self, context_lens: list[int], rows: int) -> torch.Tensor:
        """Each row attends to its request's committed context and whole
        block, in float32 from the paged cache."""
        rows_out = []
        for i, context_len in enumerate(context_lens):
            positions = torch.arange(context_len + rows, device=DEVICE)
            page_ids = self.block_table[i, positions // PAGE_SIZE].long()
            kv = self.kv_cache[page_ids, :, positions % PAGE_SIZE].float()
            key, value = kv.repeat_interleave(NUM_HEADS // NUM_KV_HEADS, 1).split(
                HEAD_SIZE, -1
            )
            query = self.query[i * rows : (i + 1) * rows].float()
            out = F.scaled_dot_product_attention(
                query.transpose(0, 1),
                key.transpose(0, 1),
                value.transpose(0, 1),
                scale=HEAD_SIZE**-0.5,
            )
            rows_out.append(out.transpose(0, 1))
        return torch.cat(rows_out)


@pytest.mark.parametrize("num_speculative_tokens", [7, 11])
def test_draft_block_rows_match_non_causal_attention(num_speculative_tokens):
    """The rows of a batch of draft blocks run as single-token trtllm-gen
    decode requests and see the committed context and their whole block, for
    requests of different context lengths."""
    config = server_config(num_speculative_tokens, non_causal=True)
    rows = 1 + num_speculative_tokens
    context_lens = [1, 37, 300, 621]
    with set_current_vllm_config(config):
        layer = PagedLayer(SoloSpecFlashInferBackend, config, "model.layers.0.attn")
        metadata = layer.builder.build(
            0, layer.prepare(context_lens, rows, causal=False, seed=0)
        )
        assert isinstance(metadata.decode, RowsAsRequestsDecode)
        assert metadata.num_decodes == len(context_lens) * rows
        output = layer.forward(metadata)
    expected = layer.non_causal_reference(context_lens, rows)
    torch.testing.assert_close(output.float(), expected, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("refresh", ["update_hook", "build"])
def test_full_cuda_graph_replays_changed_lengths_and_pages(refresh):
    """A FULL CUDA graph captured once replays a batch whose sequence lengths
    and pages changed, as eager attention runs it: either the update hook that
    the graph records, or a build before the replay, refreshes the rows."""
    config = server_config(7, non_causal=True)
    rows = 1 + config.num_speculative_tokens
    with set_current_vllm_config(config):
        layer = PagedLayer(SoloSpecFlashInferBackend, config, "model.layers.0.attn")
        builder = layer.builder
        support = builder.get_cudagraph_support(config, layer.spec)
        assert support == AttentionCGSupport.UNIFORM_BATCH
        assert builder.supports_draft_decode_metadata_update
        metadata = builder.build(0, layer.prepare([3, 3], rows, causal=False, seed=0))
        layer.forward(metadata)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            if refresh == "update_hook":
                builder.update_draft_decode_metadata(metadata)
            layer.forward(metadata)

        common = layer.prepare([19, 25], rows, causal=False, seed=1)
        if refresh == "build":
            builder.build(0, common)
        graph.replay()
        replayed = layer.output[: 2 * rows].clone()
        eager = layer.forward(builder.build(0, common))
    torch.testing.assert_close(replayed, eager, atol=0, rtol=0)


def test_rows_above_the_token_budget_take_the_stock_path():
    """The rows' buffers hold at most max_num_batched_tokens rows, the most a
    batch of draft blocks has. A larger batch takes the stock non-causal path,
    and both see the committed context and their whole block."""
    config = server_config(7, non_causal=True, max_num_batched_tokens=16)
    rows = 1 + config.num_speculative_tokens
    with set_current_vllm_config(config):
        layer = PagedLayer(SoloSpecFlashInferBackend, config, "model.layers.0.attn")
        for context_lens, rows_as_requests in (([5, 300], True), ([5, 37, 300], False)):
            common = layer.prepare(context_lens, rows, causal=False, seed=0)
            metadata = layer.builder.build(0, common)
            assert isinstance(metadata.decode, RowsAsRequestsDecode) == rows_as_requests
            output = layer.forward(metadata)
            expected = layer.non_causal_reference(context_lens, rows)
            torch.testing.assert_close(output.float(), expected, atol=1e-2, rtol=1e-2)


def test_causal_batch_takes_the_stock_path():
    """A causal batch, the target's verification of draft blocks, gives the
    stock FlashInfer output bit for bit, and a causal configuration keeps the
    stock CUDA graph support."""
    config = server_config(7, non_causal=False)
    rows = 1 + config.num_speculative_tokens
    outputs = []
    with set_current_vllm_config(config):
        for i, backend in enumerate((SoloSpecFlashInferBackend, FlashInferBackend)):
            layer = PagedLayer(backend, config, f"model.layers.{i}.attn")
            common = layer.prepare([5, 40, 300], rows, causal=True, seed=0)
            metadata = layer.builder.build(0, common)
            assert type(metadata.decode) is FlashInferTrtllmAPIDecode
            outputs.append(layer.forward(metadata))
            support = layer.builder.get_cudagraph_support(config, layer.spec)
            assert support == AttentionCGSupport.UNIFORM_BATCH
    torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)
