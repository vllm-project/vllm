# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math

import pytest
import torch

from vllm import SamplingParams
from vllm.config import CacheConfig, HiSparseConfig
from vllm.model_executor.layers import indexer_topk, sparse_attn_indexer
from vllm.model_executor.layers.attention.mla_attention import MLAAttention
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer_batch_invariant_sparse_mla
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backends.mla import flashinfer_mla_sparse as fi
from vllm.v1.attention.backends.mla import sparse_utils

Backend = fi.FlashInferMLASparseTRTLLMBackend
requires_sparse_mla = pytest.mark.skipif(
    not has_flashinfer_batch_invariant_sparse_mla(), reason="requires FlashInfer BI MLA"
)


@requires_sparse_mla
def test_backend_contract(default_vllm_config, monkeypatch):
    cfg = default_vllm_config
    assert Backend.supports_batch_invariance()
    for obj, field, value in (
        (cfg.parallel_config, "decode_context_parallel_size", 2),
        (cfg.parallel_config, "prefill_context_parallel_size", 2),
        (cfg.attention_config, "hisparse_config", HiSparseConfig()),
    ):
        with monkeypatch.context() as m:
            m.setattr(obj, field, value)
            assert not Backend.supports_batch_invariance()

    sm = current_platform.get_device_capability()
    assert sm is not None

    def reject(head=576, dtype=torch.bfloat16, cache="auto", sink=False, mm=False):
        return Backend.supports_combination(
            head, dtype, cache, 64, True, sink, True, mm, sm
        )

    assert reject() is None
    assert reject(dtype=torch.float16) and reject(head=128)
    assert reject(sink=True) and reject(mm=True) and reject(cache="nvfp4_ds_mla")
    for kernel in ("prims_ts", "trtllm"):
        monkeypatch.setattr(cfg.kernel_config, "flashinfer_sparse_mla_kernel", kernel)
        assert "auto" in (reject() or "")
        with pytest.raises(ValueError, match="auto"):
            fi.use_prims_ts(cfg, "auto")
    for backend in ("aiter", "persistent"):
        with pytest.raises(RuntimeError, match="auto"):
            sparse_attn_indexer.validate_batch_invariant_topk_backend(backend)


@pytest.mark.parametrize("k", [2, 4, 8, 10, 2048, 6144])
def test_stable_topk_graph(k):
    pattern = [0.0, -0.0, math.nan, -math.inf, math.inf, math.nan, 0.0, -1.0]
    scores = torch.tensor(pattern * (1152 if k >= 2048 else 1))
    x = scores.cuda().expand(4, -1)
    out = x.new_empty((4, k), dtype=torch.int32)
    ends = out.new_full((4,), x.size(1))
    torch.accelerator.reset_peak_memory_stats()
    base = torch.accelerator.memory_allocated()
    indexer_topk.top_k_per_row_batch_invariant(x, ends, out, k)
    assert torch.accelerator.max_memory_allocated() == base
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        indexer_topk.top_k_per_row_batch_invariant(x, ends, out, k)
    for lengths in ([0, k, k + 1, 8192], [8192, k + 1, 1152, 1], [8, 4, 2, 7]):
        ends.copy_(ends.new_tensor(lengths))
        graph.replay()
        for row, n in zip(out.tolist(), lengths):
            cols = scores[:n].argsort(descending=True, stable=True)[:k]
            assert row == sorted(cols.tolist()) + [-1] * (k - len(cols))


@pytest.mark.parametrize("k", [2048, 6144])
def test_ordered_remap(k):
    cols = torch.arange(k, device="cuda", dtype=torch.int32)
    table = cols[: k // 64].flip(0).view(1, -1)
    valid = cols[cols % 3 != 0]
    expected = torch.full_like(cols, -1)
    expected[: len(valid)] = table[0, valid // 64] * 64 + valid % 64
    for rows in (1, 16):
        ids = cols.new_zeros(rows)
        indices = cols.masked_fill(cols % 3 == 0, -1).expand(rows, -1)
        out, counts = sparse_utils.triton_convert_req_index_to_global_index(
            ids, table, indices, NUM_TOPK_TOKENS=k, return_valid_counts=True
        )
        assert torch.equal(out, expected.expand_as(out))
        assert counts.tolist() == [len(valid)] * rows


@requires_sparse_mla
@pytest.mark.parametrize("dim", [512, 576])
@pytest.mark.parametrize("cache", ["auto", "fp8_e4m3"])
def test_sparse_mla_graph_and_reference(dim, cache, dist_init, default_vllm_config):
    default_vllm_config.compilation_config.cudagraph_capture_sizes = [1, 16]
    nope = 256 if dim == 512 else 128
    with torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
        proj = ColumnParallelLinear(512, 16 * nope, bias=False)
        dims = (8, dim**-0.5, nope, dim - 512, nope, None, 512, proj)
        cfg = CacheConfig(cache_dtype=cache)
        layer = MLAAttention(
            *dims, cache_config=cfg, attn_backend=Backend, use_sparse=True
        )
    impl = layer.impl
    assert layer.prefill_backend is None and not impl.use_shardq
    assert impl.use_batch_invariant_sparse_mla
    impl.reserve_workspace()
    dtype = torch.bfloat16 if cache == "auto" else torch.float8_e4m3fn
    gen = torch.Generator(device="cuda").manual_seed(17)

    def unaligned(shape):
        storage = torch.randn(math.prod(shape) + 1, device="cuda", generator=gen) * 0.5
        return storage.to(dtype)[1:].view(shape)

    q = unaligned((16, 8, dim))
    kv = (torch.randn((4, 64, dim), device="cuda", generator=gen) * 0.5).to(dtype)
    idx = torch.randint(256, (16, 128), dtype=torch.int32, device="cuda", generator=gen)
    lens = torch.arange(16, device="cuda", dtype=torch.int32) * 8 + 1
    with pytest.raises(AssertionError, match="16-byte aligned"):
        impl._forward_mqa_kernel(
            q,
            unaligned((4, 64, dim)),
            idx,
            lens,
            layer=layer,
            block_size=64,
            is_decode=False,
        )

    def run(rows=slice(None), decode=False):
        args = q[rows], kv, idx[rows], lens[rows]
        return impl._forward_mqa_kernel(
            *args, layer=layer, block_size=64, is_decode=decode
        )[0]

    eager = run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run(decode=True)
    q.copy_(q.float().flip(0).to(dtype))
    graph.replay()
    changed = run()
    assert not torch.equal(changed, eager) and torch.equal(captured, changed)
    for row, n in enumerate(lens.tolist()):
        assert torch.equal(run(slice(row, row + 1), True)[0], changed[row])
        keys = kv.float().view(-1, dim)[idx[row, :n].long()]
        ref = (q[row].float() @ keys.T * layer.scale).softmax(-1) @ keys[:, :512]
        tol = 0.02 if cache == "auto" else 0.05
        torch.testing.assert_close(changed[row].float(), ref, atol=tol, rtol=tol)


@requires_sparse_mla
def test_sparse_mla_llm_greedy_batch_invariance(tmp_path, vllm_runner, monkeypatch):
    from transformers import DeepseekV32Config

    monkeypatch.setenv("VLLM_GPU_SYNC_CHECK", "error")
    DeepseekV32Config(
        architectures=["DeepseekV32ForCausalLM"],
        hidden_size=2048,
        intermediate_size=4096,
        num_hidden_layers=2,
        first_k_dense_replace=2,
        num_attention_heads=32,
        num_key_value_heads=32,
        q_lora_rank=512,
        vocab_size=4096,
    ).save_pretrained(tmp_path)
    prompts = [
        dict(prompt_token_ids=[2 + (i * 37 + j * 19) % 3900 for i in range(n)])
        for j, n in enumerate((128, 384, 1024, 2100, 2432, 512))
    ]
    sampling = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True, logprobs=1)
    with vllm_runner(
        str(tmp_path),
        load_format="dummy",
        dtype="bfloat16",
        skip_tokenizer_init=True,
        block_size=64,
        max_model_len=4096,
        max_num_batched_tokens=2048,
        max_num_seqs=8,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        gpu_memory_utilization=0.25,
        attention_config=dict(
            backend="FLASHINFER_MLA_SPARSE", mla_prefill_backend="FLASHINFER"
        ),
    ) as runner:
        generate = runner.llm.generate
        solos = [generate([prompts[i]], sampling)[0].outputs[0] for i in (1, 4)]
        mixed = generate(prompts, sampling)
        for i, solo in zip((1, 4), solos):
            other = mixed[i].outputs[0]
            assert len(solo.token_ids) == 8 and solo.token_ids == other.token_ids
            assert solo.logprobs and solo.logprobs == other.logprobs


@requires_sparse_mla
@pytest.mark.parametrize("logits_dtype", [torch.float32, torch.bfloat16])
def test_bi_decode_logits_profile_bound(
    logits_dtype, default_vllm_config, workspace_init, monkeypatch
):
    from types import SimpleNamespace

    from vllm.config import CUDAGraphMode
    from vllm.utils.deep_gemm import get_paged_mqa_logits_metadata
    from vllm.utils.platform_utils import num_compute_units
    from vllm.v1.attention.backends.mla.indexer import (
        DeepSeekV32IndexerDecodeMetadata,
        DeepseekV32IndexerMetadata,
    )

    prefix = "model.layers.0.self_attn.indexer.k_cache"
    cases = (
        (98304, 65280, 64, 8, 16),
        (131072, 1, 1024, 2, 4),
    )
    orig_paged = sparse_attn_indexer.fp8_fp4_paged_mqa_logits
    orig_upcast = sparse_attn_indexer.as_fp32_logits
    state = {"attn_metadata": None, "base": 0, "peak": 0}
    monkeypatch.setattr(
        sparse_attn_indexer,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata=state["attn_metadata"],
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
            no_compile_layers={},
        ),
    )

    def wrapped_paged(*args, **kwargs):
        torch.accelerator.reset_peak_memory_stats()
        state["base"] = torch.accelerator.memory_allocated()
        out = orig_paged(*args, **kwargs)
        state["peak"] = max(
            state["peak"], torch.accelerator.max_memory_allocated() - state["base"]
        )
        return out

    def wrapped_upcast(*args, **kwargs):
        out = orig_upcast(*args, **kwargs)
        state["peak"] = max(
            state["peak"], torch.accelerator.max_memory_allocated() - state["base"]
        )
        return out

    monkeypatch.setattr(sparse_attn_indexer, "fp8_fp4_paged_mqa_logits", wrapped_paged)
    monkeypatch.setattr(sparse_attn_indexer, "as_fp32_logits", wrapped_upcast)

    for max_model_len, max_seq_len, batch, prefill_mb, decode_mb in cases:
        default_vllm_config.scheduler_config.max_num_seqs = batch
        default_vllm_config.scheduler_config.max_num_batched_tokens = batch
        monkeypatch.setattr(
            sparse_attn_indexer.envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", prefill_mb
        )
        monkeypatch.setattr(
            sparse_attn_indexer.envs,
            "VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB",
            decode_mb,
        )
        num_blocks = (max_seq_len + 63) // 64
        kv_cache = torch.zeros(
            (num_blocks, 64, 132), dtype=torch.uint8, device="cuda"
        )
        q_quant = torch.zeros(
            (batch, 32, 128), dtype=torch.float8_e4m3fn, device="cuda"
        )
        weights = torch.zeros((batch, 32), dtype=torch.float32, device="cuda")
        hidden = torch.empty((batch, 16), dtype=torch.bfloat16, device="cuda")
        topk_buf = torch.empty((batch, 2048), dtype=torch.int32, device="cuda")
        seq_lens = torch.full((batch,), max_seq_len, dtype=torch.int32, device="cuda")
        context_lens = seq_lens.view(-1, 1).contiguous()
        block_table = torch.zeros((batch, num_blocks), dtype=torch.int32, device="cuda")
        rows = torch.arange(batch, dtype=torch.int32, device="cuda")
        schedule = get_paged_mqa_logits_metadata(
            context_lens, 64, num_compute_units(0), rows
        )
        metadata = DeepseekV32IndexerMetadata(
            seq_lens=seq_lens,
            max_seq_len=max_seq_len,
            slot_mapping=torch.empty(0, dtype=torch.int64, device="cuda"),
            num_decodes=batch,
            num_decode_tokens=batch,
            num_prefills=0,
            num_prefill_tokens=0,
            decode=DeepSeekV32IndexerDecodeMetadata(
                block_table=block_table,
                seq_lens=context_lens,
                decode_lens=torch.ones(batch, dtype=torch.int32, device="cuda"),
                requires_padding=False,
                schedule_metadata=schedule,
                indices=rows,
            ),
        )

        def call():
            return sparse_attn_indexer.sparse_attn_indexer(
                hidden,
                prefix,
                kv_cache,
                q_quant,
                None,
                None,
                weights,
                128,
                "ue8m0",
                2048,
                128,
                max_model_len,
                0,
                topk_buf,
                True,
                False,
                False,
                "",
                logits_dtype=logits_dtype,
            )

        state["attn_metadata"] = None
        call()
        torch.accelerator.reset_peak_memory_stats()
        base = torch.accelerator.memory_allocated()
        call()
        profile_peak = torch.accelerator.max_memory_allocated() - base

        state["attn_metadata"] = {prefix: metadata}
        call()
        state["peak"] = 0
        call()
        assert state["peak"] > 0
        assert state["peak"] <= profile_peak, (
            f"dtype={logits_dtype} max_model_len={max_model_len} "
            f"max_seq_len={max_seq_len}: {state['peak']} > {profile_peak}"
        )
