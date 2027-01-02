# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for Qwen4 QSA cross-layer lookahead prefetch and 4 KiB NVMe L3 tier."""

from __future__ import annotations

import tempfile

import numpy as np
import pytest
import torch

from vllm.config.attention import HiSparseConfig
from vllm.v1.hisparse.nvme_tier import DirectNVMeMissFiller, MFlashKVIoLinkFiller
from vllm.v1.hisparse.runtime import ResolvedHiSparseConfig
from vllm.v1.hisparse.shared_pool import HiSparseSharedLRUPool


def test_hisparse_config_validation_lookahead_and_nvme():
    """lookahead_layers > 0 and nvme_offload_dir both require shared_hot_pool."""

    class _DummyAttn:
        def __init__(self, cfg: HiSparseConfig) -> None:
            self.hisparse_config = cfg

    class _DummyVllmConfig:
        def __init__(self, cfg: HiSparseConfig) -> None:
            self.attention_config = _DummyAttn(cfg)
            self.speculative_config = None
            self.num_speculative_tokens = 0

    with pytest.raises(ValueError, match="lookahead_layers > 0 requires"):
        ResolvedHiSparseConfig.from_vllm_config(
            _DummyVllmConfig(HiSparseConfig(lookahead_layers=2, shared_hot_pool=False)),  # type: ignore[arg-type]
            model_top_k=512,
        )

    with pytest.raises(ValueError, match="nvme_offload_dir requires"):
        ResolvedHiSparseConfig.from_vllm_config(
            _DummyVllmConfig(
                HiSparseConfig(nvme_offload_dir="/tmp/nvme_test", shared_hot_pool=False)
            ),  # type: ignore[arg-type]
            model_top_k=512,
        )

    resolved = ResolvedHiSparseConfig.from_vllm_config(
        _DummyVllmConfig(
            HiSparseConfig(
                shared_hot_pool=True,
                lookahead_layers=2,
                lookahead_mode="speculative",
                nvme_offload_dir="/tmp/nvme_test",
                nvme_io_threads=8,
            )
        ),  # type: ignore[arg-type]
        model_top_k=512,
    )
    assert resolved is not None
    assert resolved.lookahead_layers == 2
    assert resolved.lookahead_mode == "speculative"
    assert resolved.nvme_offload_dir == "/tmp/nvme_test"
    assert resolved.nvme_io_threads == 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("use_copy_engine", [False, True])
def test_prefetch_and_gather_reduces_critical_path_misses(use_copy_engine: bool):
    """Verify async prefetch warms PureLRU and reduces critical-path misses."""
    device = torch.device("cuda:0")
    num_layers = 4
    num_reqs = 4
    host_block_units = 4
    blocks_per_req = 32
    num_host_units = (num_reqs * blocks_per_req + 1) * host_block_units
    unit_width = 1024  # 4096 B = 4 KiB
    unit_bytes = unit_width * 4
    num_slots = 512
    top_k = 32
    max_batch_keys = num_reqs * top_k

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

    shared_hot_slab = torch.zeros(
        (num_slots, unit_width), dtype=torch.int32, device=device
    )
    pool = HiSparseSharedLRUPool(
        shared_hot_slab=shared_hot_slab,
        num_layers=num_layers,
        num_host_units=num_host_units,
        max_batch_keys=max_batch_keys,
        unit_bytes=unit_bytes,
        use_copy_engine_prefetch=use_copy_engine,
    )
    bindings = [pool.register_layer(layer_idx, 0) for layer_idx in range(num_layers)]

    host_bt = torch.arange(
        1, num_reqs * blocks_per_req + 1, dtype=torch.int32, device=device
    ).view(num_reqs, blocks_per_req)
    req_ids = torch.arange(num_reqs, dtype=torch.int32, device=device)
    num_valid = torch.tensor([num_reqs], dtype=torch.int32, device=device)
    out_phys = torch.full((num_reqs, top_k), -1, dtype=torch.int32, device=device)
    swap_stats = torch.zeros(2, dtype=torch.uint64, device=device)

    # Case 1: 100% recall (deterministic prefetch) -> 0 critical-path misses.
    exact = torch.arange(top_k, dtype=torch.int32, device=device).repeat(num_reqs, 1)
    with pool.copy_stream:
        pool.prefetch_and_gather(
            binding=bindings[2],
            host_cache=host_caches[2],
            logical_units=exact,
            req_id_per_token=req_ids,
            req_state_indices=req_ids,
            host_block_table=host_bt,
            device_block_table=None,
            num_valid_rows=num_valid,
            host_block_units=host_block_units,
            dev_block_units=0,
            dev_attn_block_stride=0,
        )
        pool.resolve_and_gather(
            binding=bindings[2],
            host_cache=host_caches[2],
            logical_units=exact,
            req_id_per_token=req_ids,
            req_state_indices=req_ids,
            host_block_table=host_bt,
            device_block_table=None,
            num_valid_rows=num_valid,
            out_physical_units=out_phys,
            valid_counts=None,
            swap_stats=swap_stats,
            host_block_units=host_block_units,
            dev_block_units=0,
            dev_attn_block_stride=0,
        )
    torch.accelerator.synchronize()

    assert int(pool.prefetch_stats[1].item()) == num_reqs * top_k
    assert int(swap_stats[0].item()) == num_reqs * top_k
    assert int(swap_stats[1].item()) == 0

    # Verify gathered payload is bit-exact.
    host_bt_cpu = host_bt.cpu().numpy()
    out_phys_cpu = out_phys.cpu().numpy()
    slab_cpu = shared_hot_slab.cpu().numpy()
    for r in range(num_reqs):
        for c in range(top_k):
            hu = (
                int(host_bt_cpu[r, c // host_block_units]) * host_block_units
                + c % host_block_units
            )
            assert int(slab_cpu[out_phys_cpu[r, c], 0]) == (2 << 20) + hu

    # Case 2: 75% recall (speculative prefetch) -> only 25% critical-path misses.
    pool.reset()
    swap_stats.zero_()
    predicted = torch.arange(top_k, dtype=torch.int32, device=device).repeat(
        num_reqs, 1
    )
    actual = predicted.clone()
    actual[:, 24:] += top_k  # 8 of 32 columns per req differ (25% misprediction)
    with pool.copy_stream:
        pool.prefetch_and_gather(
            binding=bindings[1],
            host_cache=host_caches[1],
            logical_units=predicted,
            req_id_per_token=req_ids,
            req_state_indices=req_ids,
            host_block_table=host_bt,
            device_block_table=None,
            num_valid_rows=num_valid,
            host_block_units=host_block_units,
            dev_block_units=0,
            dev_attn_block_stride=0,
        )
        pool.resolve_and_gather(
            binding=bindings[1],
            host_cache=host_caches[1],
            logical_units=actual,
            req_id_per_token=req_ids,
            req_state_indices=req_ids,
            host_block_table=host_bt,
            device_block_table=None,
            num_valid_rows=num_valid,
            out_physical_units=out_phys,
            valid_counts=None,
            swap_stats=swap_stats,
            host_block_units=host_block_units,
            dev_block_units=0,
            dev_attn_block_stride=0,
        )
    torch.accelerator.synchronize()

    assert int(pool.prefetch_stats[1].item()) == num_reqs * top_k
    assert int(swap_stats[0].item()) == num_reqs * 24
    assert int(swap_stats[1].item()) == num_reqs * 8

    # Verify both prefetched (0..23) and residual-gathered (24..31) units match.
    out_phys_cpu = out_phys.cpu().numpy()
    slab_cpu = shared_hot_slab.cpu().numpy()
    actual_cpu = actual.cpu().numpy()
    for r in range(num_reqs):
        for c in range(top_k):
            u = int(actual_cpu[r, c])
            hu = (
                int(host_bt_cpu[r, u // host_block_units]) * host_block_units
                + u % host_block_units
            )
            assert int(slab_cpu[out_phys_cpu[r, c], 0]) == (1 << 20) + hu

    pool.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_copy_engine_prefetch_large_batch_byte_exact():
    """Verify Hardware Copy-Engine prefetch path (n >= 512) byte-exactness."""
    device = torch.device("cuda:0")
    num_layers = 2
    num_reqs = 32
    top_k = 32  # n = 1024 cold misses >= 512 -> exercises Copy Engine DMA path
    host_block_units = 4
    blocks_per_req = 16
    num_host_units = (num_reqs * blocks_per_req + 1) * host_block_units
    unit_width = 1024  # 4 KiB
    unit_bytes = unit_width * 4
    num_slots = 2048
    max_batch_keys = num_reqs * top_k

    host_cache = torch.empty(
        (num_host_units, unit_width), dtype=torch.int32, pin_memory=True
    )
    vals = (torch.arange(num_host_units, dtype=torch.int32) + 0x3C000000).unsqueeze(1)
    host_cache.copy_(vals.expand(-1, unit_width))

    shared_hot_slab = torch.zeros(
        (num_slots, unit_width), dtype=torch.int32, device=device
    )
    pool = HiSparseSharedLRUPool(
        shared_hot_slab=shared_hot_slab,
        num_layers=num_layers,
        num_host_units=num_host_units,
        max_batch_keys=max_batch_keys,
        unit_bytes=unit_bytes,
        use_copy_engine_prefetch=True,
    )
    binding0 = pool.register_layer(0, 0)
    host_bt = torch.arange(
        1, num_reqs * blocks_per_req + 1, dtype=torch.int32, device=device
    ).view(num_reqs, blocks_per_req)
    req_ids = torch.arange(num_reqs, dtype=torch.int32, device=device)
    num_valid = torch.tensor([num_reqs], dtype=torch.int32, device=device)
    logical = torch.arange(top_k, dtype=torch.int32, device=device).repeat(num_reqs, 1)
    out_phys = torch.full((num_reqs, top_k), -1, dtype=torch.int32, device=device)
    swap_stats = torch.zeros(2, dtype=torch.uint64, device=device)

    # Launch Copy-Engine async prefetch on compute stream, then resolve on copy_stream.
    pool.prefetch_and_gather(
        binding=binding0,
        host_cache=host_cache,
        logical_units=logical,
        req_id_per_token=req_ids,
        req_state_indices=req_ids,
        host_block_table=host_bt,
        device_block_table=None,
        num_valid_rows=num_valid,
        host_block_units=host_block_units,
        dev_block_units=0,
        dev_attn_block_stride=0,
    )
    with pool.copy_stream:
        pool.resolve_and_gather(
            binding=binding0,
            host_cache=host_cache,
            logical_units=logical,
            req_id_per_token=req_ids,
            req_state_indices=req_ids,
            host_block_table=host_bt,
            device_block_table=None,
            num_valid_rows=num_valid,
            out_physical_units=out_phys,
            valid_counts=None,
            swap_stats=swap_stats,
            host_block_units=host_block_units,
            dev_block_units=0,
            dev_attn_block_stride=0,
        )
    torch.accelerator.synchronize()

    assert int(pool.prefetch_stats[1].item()) == num_reqs * top_k
    assert int(swap_stats[0].item()) == num_reqs * top_k
    assert int(swap_stats[1].item()) == 0

    host_bt_cpu = host_bt.cpu().numpy()
    out_phys_cpu = out_phys.cpu().numpy()
    slab_cpu = shared_hot_slab.cpu().numpy()
    for r in range(num_reqs):
        for c in range(top_k):
            hu = (
                int(host_bt_cpu[r, c // host_block_units]) * host_block_units
                + c % host_block_units
            )
            expected = 0x3C000000 + hu
            assert int(slab_cpu[out_phys_cpu[r, c], 0]) == expected
            assert int(slab_cpu[out_phys_cpu[r, c], -1]) == expected

    pool.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_direct_nvme_miss_filler_4kib_roundtrip_and_async_prefetch(tmp_path):
    """Verify 4 KiB-aligned Direct-I/O NVMe read/write + async PureLRU integration."""
    device = torch.device("cuda:0")
    num_layers = 2
    num_reqs = 4
    host_block_units = 4
    blocks_per_req = 16
    num_host_units = (num_reqs * blocks_per_req + 1) * host_block_units
    unit_width = 1024  # 1024 int32 = 4096 B = exact 4 KiB NVMe page
    unit_bytes = unit_width * 4
    num_slots = 256
    top_k = 16
    max_batch_keys = num_reqs * top_k

    # Zeroed host cache proves payload MUST come from NVMe, not DRAM.
    zero_host = torch.zeros(
        (num_host_units, unit_width), dtype=torch.int32, pin_memory=True
    )
    shared_hot_slab = torch.zeros(
        (num_slots, unit_width), dtype=torch.int32, device=device
    )
    pool = HiSparseSharedLRUPool(
        shared_hot_slab=shared_hot_slab,
        num_layers=num_layers,
        num_host_units=num_host_units,
        max_batch_keys=max_batch_keys,
        unit_bytes=unit_bytes,
    )
    bindings = [pool.register_layer(layer_idx, 0) for layer_idx in range(num_layers)]

    filler = DirectNVMeMissFiller(
        pool=pool,
        offload_dir=tmp_path,
        num_layers=num_layers,
        num_host_units=num_host_units,
        unit_bytes=unit_bytes,
        max_batch_keys=max_batch_keys,
        io_threads=8,
    )
    pool.miss_filler = filler

    # Persist distinct 4 KiB patterns to NVMe for both layers.
    all_units = np.arange(num_host_units, dtype=np.int64)
    for layer_idx in range(num_layers):
        payload = (
            torch.arange(num_host_units, dtype=torch.int32)
            + 0x5A000000
            + (layer_idx << 16)
        ).unsqueeze(1).expand(-1, unit_width).contiguous()
        filler.write_units(layer_idx, all_units, payload)

    assert filler.nvme_writes == num_layers * num_host_units
    assert filler.nvme_write_bytes == num_layers * num_host_units * 4096

    host_bt = torch.arange(
        1, num_reqs * blocks_per_req + 1, dtype=torch.int32, device=device
    ).view(num_reqs, blocks_per_req)
    req_ids = torch.arange(num_reqs, dtype=torch.int32, device=device)
    num_valid = torch.tensor([num_reqs], dtype=torch.int32, device=device)
    out_phys = torch.full((num_reqs, top_k), -1, dtype=torch.int32, device=device)
    swap_stats = torch.zeros(2, dtype=torch.uint64, device=device)
    logical = torch.arange(top_k, dtype=torch.int32, device=device).repeat(num_reqs, 1)

    # 1) Async NVMe prefetch on pool.copy_stream, then resolve -> 0 critical misses.
    with pool.copy_stream:
        pool.prefetch_and_gather(
            binding=bindings[0],
            host_cache=zero_host,
            logical_units=logical,
            req_id_per_token=req_ids,
            req_state_indices=req_ids,
            host_block_table=host_bt,
            device_block_table=None,
            num_valid_rows=num_valid,
            host_block_units=host_block_units,
            dev_block_units=0,
            dev_attn_block_stride=0,
        )
        pool.resolve_and_gather(
            binding=bindings[0],
            host_cache=zero_host,
            logical_units=logical,
            req_id_per_token=req_ids,
            req_state_indices=req_ids,
            host_block_table=host_bt,
            device_block_table=None,
            num_valid_rows=num_valid,
            out_physical_units=out_phys,
            valid_counts=None,
            swap_stats=swap_stats,
            host_block_units=host_block_units,
            dev_block_units=0,
            dev_attn_block_stride=0,
        )
    torch.accelerator.synchronize()

    assert int(swap_stats[0].item()) == num_reqs * top_k
    assert int(swap_stats[1].item()) == 0
    assert filler.nvme_reads == num_reqs * top_k

    host_bt_cpu = host_bt.cpu().numpy()
    out_phys_cpu = out_phys.cpu().numpy()
    slab_cpu = shared_hot_slab.cpu().numpy()
    for r in range(num_reqs):
        for c in range(top_k):
            hu = (
                int(host_bt_cpu[r, c // host_block_units]) * host_block_units
                + c % host_block_units
            )
            expected = 0x5A000000 + hu
            assert int(slab_cpu[out_phys_cpu[r, c], 0]) == expected
            assert int(slab_cpu[out_phys_cpu[r, c], -1]) == expected

    # 2) Synchronous resolve on layer 1 (cold NVMe miss on critical path).
    swap_stats.zero_()
    with pool.copy_stream:
        pool.resolve_and_gather(
            binding=bindings[1],
            host_cache=zero_host,
            logical_units=logical,
            req_id_per_token=req_ids,
            req_state_indices=req_ids,
            host_block_table=host_bt,
            device_block_table=None,
            num_valid_rows=num_valid,
            out_physical_units=out_phys,
            valid_counts=None,
            swap_stats=swap_stats,
            host_block_units=host_block_units,
            dev_block_units=0,
            dev_attn_block_stride=0,
        )
    torch.accelerator.synchronize()

    assert int(swap_stats[1].item()) == num_reqs * top_k
    out_phys_cpu = out_phys.cpu().numpy()
    slab_cpu = shared_hot_slab.cpu().numpy()
    for r in range(num_reqs):
        for c in range(top_k):
            hu = (
                int(host_bt_cpu[r, c // host_block_units]) * host_block_units
                + c % host_block_units
            )
            expected = 0x5A000000 + (1 << 16) + hu
            assert int(slab_cpu[out_phys_cpu[r, c], 0]) == expected

    # 3) Verify MFlashKVIoLinkFiller adapter protocol.
    seen_calls: list[tuple[int, int]] = []
    iolink = MFlashKVIoLinkFiller(
        lambda h_ptr, d_ptr, n_ptr, layer_id, u_bytes, s_ptr: seen_calls.append(
            (layer_id, u_bytes)
        )
    )
    pool.miss_filler = iolink
    pool.reset()
    with pool.copy_stream:
        pool.resolve_and_gather(
            binding=bindings[0],
            host_cache=zero_host,
            logical_units=logical,
            req_id_per_token=req_ids,
            req_state_indices=req_ids,
            host_block_table=host_bt,
            device_block_table=None,
            num_valid_rows=num_valid,
            out_physical_units=out_phys,
            valid_counts=None,
            swap_stats=swap_stats,
            host_block_units=host_block_units,
            dev_block_units=0,
            dev_attn_block_stride=0,
        )
    torch.accelerator.synchronize()
    assert iolink.calls == 1
    assert seen_calls == [(0, unit_bytes)]

    filler.close()
    assert not filler.file_path.exists()
    pool.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_qwen4_hisparse_lookahead_e2e_bit_exact_and_nvme(tmp_path):
    """Verify Qwen4Exp lookahead_layers=2 is bit-exact in speculative mode and
    runs cleanly in deterministic mode and with the NVMe L3 tier."""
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
            {"prompt_token_ids": [1 + (i * 7 + r * 13) % 120 for i in range(3072)]}
            for r in range(4)
        ]
        sp = SamplingParams(max_tokens=8, temperature=0.0)

        def run_engine(
            *,
            lookahead_layers: int,
            lookahead_mode: str = "speculative",
            nvme_offload_dir: str | None = None,
        ):
            hisparse_cfg: dict[str, object] = {
                "device_buffer_size": 2560,
                "shared_hot_pool": True,
                "lookahead_layers": lookahead_layers,
                "lookahead_mode": lookahead_mode,
            }
            if nvme_offload_dir is not None:
                hisparse_cfg["nvme_offload_dir"] = nvme_offload_dir
                hisparse_cfg["nvme_io_threads"] = 8

            llm = LLM(
                model=d,
                language_model_only=True,
                skip_tokenizer_init=True,
                load_format="dummy",
                dtype="bfloat16",
                kv_cache_dtype="fp8_e4m3",
                seed=42,
                gpu_memory_utilization=0.3,
                num_gpu_blocks_override=128,
                attention_config={
                    "hisparse_config": hisparse_cfg,
                    "indexer_kv_dtype": "bf16",
                },
                kv_transfer_config={
                    "kv_connector": "HiSparseConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {"host_pool_gib": 0.25},
                },
                enable_chunked_prefill=True,
                enable_prefix_caching=False,
                async_scheduling=False,
                enforce_eager=True,
                max_model_len=4096,
                max_num_seqs=4,
            )
            outputs = llm.generate(prompts, sp)
            token_ids = [o.outputs[0].token_ids for o in outputs]
            del llm
            torch.accelerator.empty_cache()
            return token_ids

        baseline_tokens = run_engine(lookahead_layers=0)
        spec_lookahead_tokens = run_engine(
            lookahead_layers=2, lookahead_mode="speculative"
        )
        assert spec_lookahead_tokens == baseline_tokens, (
            "Speculative lookahead_layers=2 must be 100% bit-exact vs baseline:\n"
            f"baseline={baseline_tokens}\nspec={spec_lookahead_tokens}"
        )

        nvme_tokens = run_engine(
            lookahead_layers=2,
            lookahead_mode="speculative",
            nvme_offload_dir=str(tmp_path / "nvme_l3"),
        )
        assert nvme_tokens == baseline_tokens, (
            "NVMe L3 tier + lookahead_layers=2 must be 100% bit-exact vs baseline:\n"
            f"baseline={baseline_tokens}\nnvme={nvme_tokens}"
        )

        det_tokens = run_engine(lookahead_layers=2, lookahead_mode="deterministic")
        assert len(det_tokens) == len(prompts)
        assert all(len(t) == 8 for t in det_tokens)
