# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.distributed.request_parallel import (
    plan_batch,
    request_parallel_mode,
    validate_config,
)
from vllm.v1.worker.gpu.model_states.default import DefaultModelState


class GlmDsaModelState(DefaultModelState):
    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self.request_parallel = request_parallel_mode(
            vllm_config.additional_config, supports_mla=True
        )
        self.mla = self.request_parallel == "mla"
        if self.mla:
            if (
                self.prompt_embeds_state is not None
                and not self.model_config.enforce_eager
            ):
                raise ValueError("Request-parallel MLA graphs require token IDs")
            from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
                FlashInferMLASparseImpl,
            )

            attention = model.model.layers[0].self_attn
            if not (
                vllm_config.attention_config.sparse_mla_force_mqa
                and not vllm_config.attention_config.hisparse_config
                and isinstance(attention.impl, FlashInferMLASparseImpl)
                and attention._fp8_query
                and attention._fp8_kv_needs_view
            ):
                raise ValueError(
                    "MLA requires FlashInfer sparse FP8 and sparse_mla_force_mqa"
                )
        if self.request_parallel:
            validate_config(vllm_config, model)

    def prepare_inputs(self, input_batch, req_states):
        inputs = super().prepare_inputs(input_batch, req_states)
        if self.request_parallel and not input_batch.dp_full_decode:
            plan = plan_batch(input_batch, mla=self.mla)
            if plan is not None:
                return {**inputs, "request_plan": plan}
        return inputs

    def run_pw_graph(self, manager, model, inputs):
        if inputs.get("request_plan") is None:
            return super().run_pw_graph(manager, model, inputs)

        from dataclasses import replace

        import torch

        from vllm.config import CUDAGraphMode
        from vllm.forward_context import (
            DPMetadata,
            get_forward_context,
            override_forward_context,
        )
        from vllm.logger import init_logger

        plan = inputs["request_plan"]
        desc = manager.dispatch(0, max(plan.counts), None, 0)
        assert desc.cg_mode == CUDAGraphMode.PIECEWISE
        size = desc.num_tokens
        # Every rank sees the same two descriptors. If balancing cannot
        # shrink the graph, retain the owner layout and avoid all exchanges.
        if size == len(inputs["positions"]):
            local = inputs.copy()
            del local["request_plan"]
            return manager.run_pw_graph(model, local)
        ctx = get_forward_context()
        # Stage into the original capture buffers only after saving owner
        # positions. Restore them before returning to the sampler.
        n = sum(plan.send)
        ids, pos = inputs["input_ids"], inputs["positions"]
        assert ids is not None and inputs["inputs_embeds"] is None
        mask = ctx.is_padding
        assert mask is not None and size <= len(ids)
        saved_ids = ids[:size].clone()
        saved_pos = pos[:size].clone()
        saved_mask = mask[:size].clone()
        layout = DistributedMLA(plan, pos[:n].clone())
        local = layout.distribute(ids[:n])
        rows = len(local)
        if layout.rank == 0:
            init_logger(__name__).info_once(
                "Request parallel graph: %s -> %d rows per rank",
                tuple(plan.counts),
                size,
            )
        assert ctx.batch_descriptor is not None
        replay = replace(
            ctx,
            batch_descriptor=replace(ctx.batch_descriptor, num_tokens=size),
            dp_metadata=DPMetadata(
                torch.full((len(plan.counts),), size, dtype=torch.int32, device="cpu")
            ),
            additional_kwargs={**ctx.additional_kwargs, "request_layout": layout},
            is_padding=mask[:size],
        )
        try:
            ids[:rows].copy_(local)
            pos[:rows].copy_(layout.positions)
            ids[rows:size].zero_()
            pos[rows:size].zero_()
            mask[:rows].fill_(False)
            mask[rows:size].fill_(True)
            with override_forward_context(replay):
                hidden = manager.run_pw_graph(
                    model,
                    dict(
                        input_ids=ids[:size],
                        positions=pos[:size],
                        intermediate_tensors=None,
                        inputs_embeds=None,
                    ),
                )
                restored = layout.restore(hidden[:rows])
                if n == 0:
                    # The dummy runner still gathers its placeholder logits.
                    # Do not expose borrowed rows or allocate a full batch.
                    return hidden.new_zeros((1, hidden.size(-1))).expand(len(ids), -1)
                if n < len(ids):
                    # MTP consumes the original padded target shape, even on
                    # a decode rank that lent its spare capacity to a peer.
                    padded = restored.new_empty((len(ids), *restored.shape[1:]))
                    padded[:n].copy_(restored)
                    padded[n:].zero_()
                    return padded
                return restored
        finally:
            ids[:size].copy_(saved_ids)
            pos[:size].copy_(saved_pos)
            mask[:size].copy_(saved_mask)


class DistributedMLA:
    """Keep queries on helpers and insert all cache rows on their owners."""

    mla = True

    def __init__(self, plan, positions):
        from vllm.distributed import get_dp_group

        self.plan = plan
        self.owner_positions = positions
        dp = get_dp_group()
        self.group = dp.device_group
        self.rank = dp.rank_in_group
        self.positions = self.distribute(positions)
        self.indices = None
        self.physical_indices = {}
        self.foreign_metadata = {}

    def restore(self, x):
        return self.plan.exchange(x, self.group, restore=True)

    def distribute(self, x):
        return self.plan.exchange(x, self.group, restore=False)

    def index(self, layer, hidden, query, weights):
        """Score local and borrowed queries where their MLA heads run."""
        from dataclasses import replace

        from vllm.forward_context import get_forward_context, override_forward_context
        from vllm.model_executor.layers.sparse_attn_indexer import sparse_attn_indexer
        from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata

        ctx = get_forward_context()
        indexer = layer.indexer
        prefix = indexer.k_cache.prefix
        cache = indexer.k_cache.kv_cache
        assert isinstance(ctx.attn_metadata, dict)
        meta = ctx.attn_metadata[prefix]
        assert isinstance(meta, DeepseekV32IndexerMetadata)
        assert meta.block_table is not None
        replicas = share_kv(self.plan, cache, meta.block_table, self.group)
        # The fused cache writer clears the logical layout. A helper can
        # have more query rows than it owns, so clear its full physical slice.
        self.indices = layer.impl.topk_indices_buffer[: len(query)]
        self.physical_indices.clear()
        self.indices.fill_(-1)
        offset = 0
        for owner, count in enumerate(self.plan.receive):
            if not count:
                continue
            rows = slice(offset, offset + count)
            offset += count
            if owner == self.rank:
                part = retained_index_metadata(meta, self.plan, self.rank)
                keys = cache
            else:
                keys = replicas[owner]
                if owner not in self.foreign_metadata:
                    length = next(n for r, _, n in self.plan.pages if r == owner)
                    self.foreign_metadata[owner] = borrowed_index_metadata(
                        self.positions[rows], length, len(keys)
                    )
                part = self.foreign_metadata[owner]
            with override_forward_context(replace(ctx, attn_metadata={prefix: part})):
                sparse_attn_indexer(
                    hidden[rows],
                    prefix,
                    keys,
                    query[rows],
                    None,
                    None,
                    weights[rows],
                    indexer.quant_block_size,
                    indexer.scale_fmt,
                    indexer.topk_tokens,
                    indexer.head_dim,
                    indexer.max_model_len,
                    indexer.max_total_seq_len,
                    self.indices[rows],
                    skip_k_cache_insert=True,
                    use_pcp=False,
                    pcp_shard_decode_requests=False,
                    dense_mha_metadata_layer_name="",
                    skip_topk_buffer_clear=True,
                    topk_backend=indexer.indexer_op.topk_backend,
                    logits_dtype=indexer.indexer_op.logits_dtype,
                )

    def attend(self, layer, q, cache, meta, value_input=None):
        import torch

        from vllm.v1.attention.backends.mla.sparse_utils import (
            flat_kv_row_view,
            triton_convert_req_index_to_global_index,
        )

        plan = self.plan
        n = sum(plan.send)
        block = meta.block_size
        # Reuse the physical top-k rows until the next indexer layer.
        assert self.indices is not None
        local_ids = meta.req_id_per_token[:n]
        donated = n - plan.send[self.rank]
        if donated:
            local_ids = torch.cat(
                (local_ids[: plan.offset], local_ids[plan.offset + donated :])
            )

        replicas = share_kv(plan, cache, meta.block_table, self.group)

        outputs = []
        offset = 0
        for owner, count in enumerate(plan.receive):
            if not count:
                continue
            local = owner == self.rank
            kv = cache if local else replicas[owner]
            end = offset + count
            _, stride = flat_kv_row_view(kv, block)
            # One layout per forward, one mapping per owner and index group.
            # Replicas always enumerate pages in logical order. Owner pages
            # can differ across cache groups, even for identical token counts.
            mapping = self.physical_indices.get(owner)
            if (
                mapping is not None
                and mapping[0] == (block, stride)
                and (
                    not local
                    or (
                        mapping[1].block_table.data_ptr() == meta.block_table.data_ptr()
                        and mapping[1].block_table.stride() == meta.block_table.stride()
                        and mapping[1].block_table.shape == meta.block_table.shape
                    )
                )
            ):
                slots, lengths = mapping[2]
            else:
                if local:
                    table = meta.block_table
                    req_ids = local_ids
                else:
                    table = torch.arange(len(kv), dtype=torch.int32, device=q.device)[
                        None, :
                    ]
                    req_ids = torch.zeros(count, dtype=torch.int32, device=q.device)
                slots, lengths = triton_convert_req_index_to_global_index(
                    req_ids,
                    table,
                    self.indices[offset:end],
                    BLOCK_SIZE=block,
                    BLOCK_STRIDE_ROWS=stride,
                    NUM_TOPK_TOKENS=self.indices.shape[1],
                    return_valid_counts=True,
                )
                self.physical_indices[owner] = ((block, stride), meta, (slots, lengths))
            result, _ = layer.impl.run_sparse_mqa(
                q[offset:end],
                kv,
                slots,
                lengths,
                layer=layer,
                block_size=block,
                is_decode=False,
                rp_prefill=True,
                rp_output=value_input[offset:end] if value_input is not None else None,
            )
            outputs.append(result)
            offset = end
        if not outputs:
            # An idle peer may have participated only in the page exchange.
            return None
        return torch.cat(outputs) if len(outputs) > 1 else outputs[0]


def run_mla_model(model, input_ids, positions, inputs_embeds, plan):
    import torch

    from vllm.forward_context import DPMetadata, get_forward_context

    layout = DistributedMLA(plan, positions)
    if inputs_embeds is None:
        input_ids = layout.distribute(input_ids)
    else:
        inputs_embeds = layout.distribute(inputs_embeds)
    ctx = get_forward_context()
    original = ctx.dp_metadata
    ctx.dp_metadata = DPMetadata(
        torch.tensor(plan.counts, dtype=torch.int32, device="cpu")
    )
    try:
        hidden = model.forward_with_layout(
            input_ids, layout.positions, None, inputs_embeds, request_plan=layout
        )
    finally:
        ctx.dp_metadata = original
    return layout.restore(hidden)


def share_kv(plan, cache, block_table, group):
    """Replicate a single layer's owner pages, including the cached prefix."""
    import torch
    import torch.distributed as dist

    rank = dist.get_rank(group)
    block = cache.shape[1]
    if len(plan.pages) > 1:
        return _exchange_pages(plan, cache, block_table, group, rank)

    replicas = {}
    for owner, req, length in plan.pages:
        blocks = (length + block - 1) // block
        if rank == owner:
            ids = block_table[req, :blocks]
            scratch = cache.view(torch.uint8).index_select(0, ids.long())
        else:
            scratch = torch.empty(
                (blocks, block, cache.shape[-1]), dtype=torch.uint8, device=cache.device
            )
        dist.broadcast(scratch, src=dist.get_global_rank(group, owner), group=group)
        if plan.receive[owner] and rank != owner:
            replicas[owner] = scratch.view(cache.dtype)
    return replicas


def _exchange_pages(plan, cache, block_table, group, rank):
    """Send each owner's pages only to helpers that borrowed its queries."""
    import torch
    import torch.distributed as dist

    block = cache.shape[1]
    send = [0] * len(plan.send)
    recv = [0] * len(plan.receive)
    page_shape = (block, cache.shape[-1])
    source = cache.new_empty((0, *page_shape), dtype=torch.uint8)
    for owner, req, length in plan.pages:
        pages = (length + block - 1) // block
        if owner == rank:
            ids = block_table[req, :pages].long()
            local = cache.view(torch.uint8).index_select(0, ids)
            for peer, rows in enumerate(plan.send):
                if peer != rank and rows:
                    send[peer] = pages
            copies = sum(send) // pages
            source = local if copies == 1 else local.repeat(copies, 1, 1)
        elif plan.receive[owner]:
            recv[owner] = pages

    received = source.new_empty((sum(recv), *page_shape))
    dist.all_to_all_single(received, source, recv, send, group=group)
    return {
        owner: part.view(cache.dtype)
        for owner, part in enumerate(received.split(recv))
        if recv[owner]
    }


def retained_index_metadata(meta, plan, rank):
    """Remove the donated query interval but retain the owner's full K history."""
    from dataclasses import replace

    moved = sum(plan.send) - plan.send[rank]
    if not moved:
        return meta
    start, end = plan.offset, plan.offset + moved
    assert meta.prefill is not None and start >= meta.num_decode_tokens
    chunks = []
    for chunk in meta.prefill.chunks:
        left, right = chunk.token_start, chunk.token_end
        for lo, hi, shift in (
            (left, min(right, start), 0),
            (max(left, end), right, moved),
        ):
            if lo >= hi:
                continue
            keep = slice(lo - left, hi - left)
            chunks.append(
                replace(
                    chunk,
                    token_start=lo - shift,
                    token_end=hi - shift,
                    cu_seqlen_ks=chunk.cu_seqlen_ks[keep],
                    cu_seqlen_ke=chunk.cu_seqlen_ke[keep],
                    skip_kv_gather=False,
                )
            )
    return replace(
        meta,
        num_prefill_tokens=meta.num_prefill_tokens - moved,
        prefill=replace(meta.prefill, chunks=chunks),
    )


def borrowed_index_metadata(positions, length, blocks):
    """A compact replica starts at logical key zero, even for a later chunk."""
    import torch

    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerMetadata,
        DeepseekV32IndexerPrefillMetadata,
        build_prefill_chunk_metadata,
    )

    device = positions.device
    count = len(positions)
    query_cpu = torch.tensor([0, count], dtype=torch.int32, device="cpu")
    length_cpu = torch.tensor([length], dtype=torch.int32, device="cpu")
    seq = torch.full((1,), length, dtype=torch.int32, device=device)
    table = torch.arange(blocks, dtype=torch.int32, device=device)[None, :]
    chunk = build_prefill_chunk_metadata(
        0,
        1,
        torch.arange(2, device=device, dtype=torch.int32) * count,
        query_cpu,
        seq,
        seq,
        length_cpu,
        table,
        compress_ratio=1,
        positions=positions,
    )
    assert chunk is not None
    return DeepseekV32IndexerMetadata(
        seq_lens=seq,
        max_seq_len=length,
        slot_mapping=torch.full((count,), -1, dtype=torch.int64, device=device),
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=1,
        num_prefill_tokens=count,
        prefill=DeepseekV32IndexerPrefillMetadata([chunk], length),
        positions=positions,
        block_table=table,
    )
