# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.config.lora import LoRAConfig
from vllm.lora.layers import LoRAMapping
from vllm.lora.ops.triton_ops.lora_kernel_metadata import LoRAKernelMeta
from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU
from vllm.platforms import current_platform


def _assert_meta_equal(
    got: LoRAKernelMeta, ref: LoRAKernelMeta, num_tokens: int
) -> None:
    assert bool(got.no_lora_flag_cpu[0]) == bool(ref.no_lora_flag_cpu[0])
    assert int(got.num_active_loras_cpu[0]) == int(ref.num_active_loras_cpu[0])
    if num_tokens > 0:
        assert torch.equal(
            got.token_lora_mapping[:num_tokens],
            ref.token_lora_mapping[:num_tokens],
        )
    if not bool(ref.no_lora_flag_cpu[0]) and num_tokens > 0:
        assert torch.equal(
            got.token_indices_sorted_by_lora_ids[:num_tokens],
            ref.token_indices_sorted_by_lora_ids[:num_tokens],
        )
    assert torch.equal(got.active_lora_ids, ref.active_lora_ids)
    assert torch.equal(got.num_tokens_per_lora, ref.num_tokens_per_lora)
    assert torch.equal(got.lora_token_start_loc, ref.lora_token_start_loc)


@pytest.mark.parametrize("max_loras", [1, 4, 8])
@pytest.mark.parametrize(
    "mapped_ids",
    [
        [],
        [-1],
        [-1, -1, -1, -1],
        [0],
        [0, -1, 0, -1],
    ],
)
def test_prepare_tensors_from_cpu_edge_cases(max_loras: int, mapped_ids: list[int]):
    ref = LoRAKernelMeta.make(max_loras, max(len(mapped_ids), 8), device="cpu")
    got = LoRAKernelMeta.make(max_loras, max(len(mapped_ids), 8), device="cpu")
    ref.prepare_tensors(torch.tensor(mapped_ids, dtype=torch.int32))
    got.prepare_tensors_from_cpu(mapped_ids)
    _assert_meta_equal(got, ref, len(mapped_ids))


@pytest.mark.parametrize("n", [1, 16, 64, 256, 257, 512, 2048])
@pytest.mark.parametrize("captured", [None, [1, 2, 4, 8]])
def test_prepare_tensors_from_cpu_matches_reference(
    n: int, captured: list[int] | None
):
    max_loras = 8
    mapped_ids = [-1 if i % 5 == 0 else (i * 3) % max_loras for i in range(n)]
    ref = LoRAKernelMeta.make(
        max_loras, n, device="cpu", captured_lora_counts=captured
    )
    got = LoRAKernelMeta.make(
        max_loras, n, device="cpu", captured_lora_counts=captured
    )
    ref.prepare_tensors(torch.tensor(mapped_ids, dtype=torch.int32))
    got.prepare_tensors_from_cpu(mapped_ids)
    _assert_meta_equal(got, ref, n)


def test_prepare_tensors_from_cpu_overflow_raises():
    meta = LoRAKernelMeta.make(4, 8, device="cpu")
    with pytest.raises(ValueError, match="exceeds buffer capacity"):
        meta.prepare_tensors_from_cpu([0] * 9)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform.is_cuda()),
    reason="CUDA required",
)
def test_punica_update_metadata_zero_sync_and_parity():
    device = torch.device("cuda:0")
    max_loras = 8
    lora_index_to_id: list[int | None] = [10, 20, None, 30, 40, 50, 60, 70]
    valid = [lid for lid in lora_index_to_id if lid is not None]
    wrapper = PunicaWrapperGPU(
        max_num_batched_tokens=1024,
        max_batches=32,
        device=device,
        lora_config=LoRAConfig(
            max_loras=max_loras, max_lora_rank=16, max_cpu_loras=max_loras
        ),
    )

    mappings = [
        LoRAMapping(
            index_mapping=tuple(
                -1 if (i + step) % 6 == 0 else valid[(i + step) % len(valid)]
                for i in range(300)
            ),
            prompt_mapping=tuple(
                -1 if (i + step) % 4 == 0 else valid[(i + step) % len(valid)]
                for i in range(12)
            ),
        )
        for step in range(8)
    ]

    # Warm up staging buffers and events.
    wrapper.update_metadata(mappings[0], lora_index_to_id, max_loras, 32000)
    torch.accelerator.synchronize()

    # Check both strict zero-sync and rapid ring-buffer wraparound (8 > 4 slots).
    snapshots = []
    torch.cuda.set_sync_debug_mode("error")
    try:
        for m in mappings:
            wrapper.update_metadata(m, lora_index_to_id, max_loras, 32000)
            tm = wrapper.token_mapping_meta
            snapshots.append((
                tm.token_lora_mapping[:300].clone(),
                tm.token_indices_sorted_by_lora_ids[:300].clone(),
                tm.active_lora_ids.clone(),
                tm.num_tokens_per_lora.clone(),
                tm.lora_token_start_loc.clone(),
                bool(tm.no_lora_flag_cpu[0]),
                int(tm.num_active_loras_cpu[0]),
            ))
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.accelerator.synchronize()

    ref_meta = LoRAKernelMeta.make(
        max_loras,
        1024,
        device=device,
        captured_lora_counts=wrapper.token_mapping_meta.captured_lora_counts,
    )
    id_to_idx = {lid: i for i, lid in enumerate(lora_index_to_id) if lid is not None}
    for m, snap in zip(mappings, snapshots):
        ref_ids = [id_to_idx[x] if x > 0 else -1 for x in m.index_mapping]
        ref_meta.prepare_tensors(
            torch.tensor(ref_ids, dtype=torch.int32, device=device)
        )
        torch.accelerator.synchronize()
        assert torch.equal(snap[0], ref_meta.token_lora_mapping[:300])
        assert torch.equal(snap[1], ref_meta.token_indices_sorted_by_lora_ids[:300])
        assert torch.equal(snap[2], ref_meta.active_lora_ids)
        assert torch.equal(snap[3], ref_meta.num_tokens_per_lora)
        assert torch.equal(snap[4], ref_meta.lora_token_start_loc)
        assert snap[5] == bool(ref_meta.no_lora_flag_cpu[0])
        assert snap[6] == int(ref_meta.num_active_loras_cpu[0])
