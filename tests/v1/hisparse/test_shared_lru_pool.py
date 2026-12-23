# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness, CUDA Graph, and Qwen4Exp E2E tests for HiSparseSharedLRUPool."""

from __future__ import annotations

import tempfile

import numpy as np
import pytest
import torch

from vllm.v1.hisparse.shared_pool import HiSparseSharedLRUPool


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_shared_lru_pool_exact_match_dirty_and_cudagraph():
    """Verify data residency, dirty-slot invalidation, dedup, and CUDA Graph replay."""
    device = torch.device("cuda:0")
    num_layers = 4
    num_reqs = 8
    host_block_units = 4
    blocks_per_req = 16
    num_host_units = (num_reqs * blocks_per_req + 1) * host_block_units
    unit_width = 1024  # 1024 int32 = 4096 B = 4 KiB (Qwen4 QSA FP8 unit)
    unit_bytes = unit_width * 4
    num_slots = 320
    top_k = 24
    max_tokens = 12  # includes multi-row / speculative queries per req
    max_batch_keys = max_tokens * top_k

    # Distinct per-(layer, host_unit) payload values in pinned CPU host caches
    host_caches = []
    for layer_idx in range(num_layers):
        hc = torch.empty(
            (num_host_units, unit_width), dtype=torch.int32, pin_memory=True
        )
        vals = (
            torch.arange(num_host_units, dtype=torch.int32) + (layer_idx << 20)
        ).unsqueeze(1)
        hc.copy_(vals.expand(-1, unit_width))
        host_caches.append(hc)

    # Single contiguous GPU slab: [device_region | shared_hot_slab]
    device_units_per_layer = 32
    shared_offset_units = num_layers * device_units_per_layer
    full_slab = torch.zeros(
        (shared_offset_units + num_slots, unit_width),
        dtype=torch.int32,
        device=device,
    )
    for layer_idx in range(num_layers):
        base = layer_idx * device_units_per_layer
        for u in range(device_units_per_layer):
            full_slab[base + u].fill_(-(100000 + layer_idx * 1000 + u))

    shared_hot_slab = full_slab[shared_offset_units:]
    pool = HiSparseSharedLRUPool(
        shared_hot_slab=shared_hot_slab,
        num_layers=num_layers,
        num_host_units=num_host_units,
        max_batch_keys=max_batch_keys,
        unit_bytes=unit_bytes,
    )
    bindings = [
        pool.register_layer(
            layer_idx, shared_offset_units - layer_idx * device_units_per_layer
        )
        for layer_idx in range(num_layers)
    ]

    host_bt = torch.arange(
        1, num_reqs * blocks_per_req + 1, dtype=torch.int32, device=device
    ).view(num_reqs, blocks_per_req)
    dev_bt = torch.zeros((num_reqs, blocks_per_req), dtype=torch.int32, device=device)
    for r in range(4):
        dev_bt[r, 0] = r + 1
    req_state_indices = torch.arange(num_reqs, dtype=torch.int32, device=device)

    logical_buf = torch.full((max_tokens, top_k), -1, dtype=torch.int32, device=device)
    req_id_buf = torch.zeros((max_tokens,), dtype=torch.int32, device=device)
    num_valid_buf = torch.tensor([max_tokens], dtype=torch.int32, device=device)
    out_phys_buf = torch.full((max_tokens, top_k), -1, dtype=torch.int32, device=device)
    valid_cnt_buf = torch.zeros((max_tokens,), dtype=torch.int32, device=device)
    swap_stats = torch.zeros(2, dtype=torch.uint64, device=device)

    graphs = []
    for layer_idx in range(num_layers):
        g = torch.cuda.CUDAGraph()
        pool.resolve_and_gather(
            binding=bindings[layer_idx],
            host_cache=host_caches[layer_idx],
            logical_units=logical_buf,
            req_id_per_token=req_id_buf,
            req_state_indices=req_state_indices,
            host_block_table=host_bt,
            device_block_table=dev_bt,
            num_valid_rows=num_valid_buf,
            out_physical_units=out_phys_buf,
            valid_counts=valid_cnt_buf,
            swap_stats=swap_stats,
            host_block_units=host_block_units,
            dev_block_units=host_block_units,
            dev_attn_block_stride=host_block_units,
        )
        torch.accelerator.synchronize()
        with torch.cuda.graph(g):
            pool.resolve_and_gather(
                binding=bindings[layer_idx],
                host_cache=host_caches[layer_idx],
                logical_units=logical_buf,
                req_id_per_token=req_id_buf,
                req_state_indices=req_state_indices,
                host_block_table=host_bt,
                device_block_table=dev_bt,
                num_valid_rows=num_valid_buf,
                out_physical_units=out_phys_buf,
                valid_counts=valid_cnt_buf,
                swap_stats=swap_stats,
                host_block_units=host_block_units,
                dev_block_units=host_block_units,
                dev_attn_block_stride=host_block_units,
            )
        graphs.append(g)

    pool.reset()
    swap_stats.zero_()
    rng = np.random.default_rng(1234)
    host_bt_cpu = host_bt.cpu().numpy()
    dev_bt_cpu = dev_bt.cpu().numpy()

    for step in range(40):
        n_valid = int(rng.integers(2, max_tokens + 1))
        req_ids = np.sort(rng.integers(0, num_reqs, size=n_valid)).astype(np.int32)
        padded_req_ids = np.zeros(max_tokens, dtype=np.int32)
        padded_req_ids[:n_valid] = req_ids
        req_id_buf.copy_(torch.from_numpy(padded_req_ids))
        num_valid_buf.fill_(n_valid)

        if step % 5 == 3:
            dirty_units = []
            for r in range(num_reqs):
                u = int(
                    host_bt_cpu[r, 2] * host_block_units + (step % host_block_units)
                )
                dirty_units.append(u)
                for layer_idx in range(num_layers):
                    new_sig = (layer_idx << 20) + u + 1000000 * (step + 1)
                    host_caches[layer_idx][u].fill_(new_sig)
            pool.mark_dirty(torch.tensor(dirty_units, dtype=torch.int32, device=device))

        for layer_idx in range(num_layers):
            logical = np.full((max_tokens, top_k), -1, dtype=np.int32)
            for row in range(n_valid):
                n_cols = int(rng.integers(8, top_k + 1))
                choices = rng.choice(
                    blocks_per_req * host_block_units, size=n_cols, replace=False
                )
                logical[row, :n_cols] = choices.astype(np.int32)
            logical_buf.copy_(torch.from_numpy(logical))
            graphs[layer_idx].replay()
            torch.accelerator.synchronize()

            out_phys = out_phys_buf.cpu().numpy()
            vc = valid_cnt_buf.cpu().numpy()
            layer_slab = full_slab[layer_idx * device_units_per_layer :].cpu().numpy()

            for row in range(n_valid, max_tokens):
                assert np.all(out_phys[row] == -1)
                assert vc[row] == 0

            for row in range(n_valid):
                r = int(req_ids[row])
                expected_valid = 0
                for col in range(top_k):
                    u = int(logical[row, col])
                    p = int(out_phys[row, col])
                    if u < 0:
                        assert p == -1
                        continue
                    expected_valid += 1
                    blk = u // host_block_units
                    off = u % host_block_units
                    dev_pb = int(dev_bt_cpu[r, blk])
                    if dev_pb > 0:
                        assert p == dev_pb * host_block_units + off
                        expected_val = -(100000 + layer_idx * 1000 + p)
                    else:
                        hu = int(host_bt_cpu[r, blk]) * host_block_units + off
                        expected_val = int(host_caches[layer_idx][hu, 0].item())
                    got_val = int(layer_slab[p, 0])
                    assert got_val == expected_val, (
                        f"Data mismatch step={step} layer={layer_idx} row={row} "
                        f"col={col} req={r} logical={u} phys={p}: "
                        f"got={got_val} expected={expected_val}"
                    )
                assert vc[row] == expected_valid

    hits = int(swap_stats[0].item())
    misses = int(swap_stats[1].item())
    assert hits > 0 and misses > 0, (
        f"Expected both hits and misses, got {hits=}, {misses=}"
    )
    pool.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kv_cache_dtype", ["fp8_e4m3", "auto"])
def test_qwen4_hisparse_shared_lru_e2e_equivalence(kv_cache_dtype: str):
    """Verify Qwen4Exp + HiSparse shared_hot_pool matches static HiSparse."""
    from transformers import Qwen4ExpConfig

    from vllm import LLM, SamplingParams

    with tempfile.TemporaryDirectory() as d:
        Qwen4ExpConfig(
            architectures=["Qwen4ExpForConditionalGeneration"],
            text_config={
                "hidden_size": 256,
                "num_attention_heads": 24,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "indexer_n_heads": 8,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 128,
                "indexer_compress_ratio": 4,
                "indexer_budget": 2048,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 0.25,
                },
                "vocab_size": 128,
                "num_hidden_layers": 8,
                "layer_types": [
                    "linear_attention",
                    "linear_attention",
                    "linear_attention",
                    "indexed_attention",
                ]
                * 2,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "output_gate_type": "sigmoid",
                "moe_intermediate_size": 64,
                "shared_expert_intermediate_size": 64,
                "hc_lowrank": 28,
                "mtp_num_hidden_layers": 0,
            },
        ).save_pretrained(d)

        prompts = [
            {"prompt_token_ids": [1 + (i * 7 + r * 13) % 120 for i in range(length)]}
            for r, length in enumerate([256, 768, 1536, 2304])
        ]
        sp = SamplingParams(max_tokens=12, temperature=0.0)

        def run_engine(shared_hot_pool: bool):
            llm = LLM(
                model=d,
                language_model_only=True,
                skip_tokenizer_init=True,
                load_format="dummy",
                dtype="bfloat16",
                kv_cache_dtype=kv_cache_dtype,
                seed=42,
                gpu_memory_utilization=0.3,
                kv_cache_memory_bytes=256 * 1024**2,
                attention_config={
                    "hisparse_config": {
                        "device_buffer_size": 4096,
                        "shared_hot_pool": shared_hot_pool,
                    },
                    "indexer_kv_dtype": "bf16",
                },
                kv_transfer_config={
                    "kv_connector": "HiSparseConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {"host_pool_gib": 0.125},
                },
                enable_chunked_prefill=True,
                enable_prefix_caching=False,
                async_scheduling=False,
                enforce_eager=True,
                max_model_len=2560,
                max_num_seqs=4,
            )
            outputs = llm.generate(prompts, sp)
            token_ids = [o.outputs[0].token_ids for o in outputs]
            del llm
            torch.accelerator.empty_cache()
            return token_ids

        static_tokens = run_engine(shared_hot_pool=False)
        shared_tokens = run_engine(shared_hot_pool=True)
        assert shared_tokens == static_tokens, (
            f"Token mismatch ({kv_cache_dtype}):\n"
            f"static={static_tokens}\nshared={shared_tokens}"
        )
