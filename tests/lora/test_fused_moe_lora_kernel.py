# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import random

import pytest
import torch

from tests.utils import ensure_current_vllm_config, multi_gpu_test
from vllm import _custom_ops as ops
from vllm.distributed import (
    init_distributed_environment,
    initialize_model_parallel,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.parallel_state import (
    get_tensor_model_parallel_world_size,
)
from vllm.lora.ops.triton_ops import fused_moe_lora
from vllm.lora.ops.triton_ops.fused_moe_lora_op import _can_use_aligned_lora_a
from vllm.lora.ops.triton_ops.utils import FUSED_MOE_LORA_TWO_KERNEL_MAX_TOKENS
from vllm.platforms import current_platform
from vllm.triton_utils import triton
from vllm.utils.mem_utils import get_max_shared_memory_bytes
from vllm.utils.network_utils import get_open_port
from vllm.utils.torch_utils import set_random_seed

# The tensor-parallel cases build their distributed environment inside processes
# spawned by torch.multiprocessing.spawn, so this process never has one to tear down.
pytestmark = pytest.mark.skip_global_cleanup


@pytest.fixture(autouse=True)
def reset_device(reset_default_device):
    pass


def round_up(x, base):
    return ((x + base - 1) // base) * base


def CEILDIV(x, y):
    return (x + y - 1) // y


def assign_loras_to_tokens(num_tokens: int, num_sequences: int, max_loras: int):
    """Split `num_tokens` into `num_sequences` sequences.
    Each sequence randomly selects 1 LoRA index from [0, max_loras),
    and all tokens in that sequence are assigned this LoRA index.

    Args:
        num_tokens (int): Total number of tokens.
        num_sequences (int): Number of sequences to split the tokens into.
        max_loras (int): Total number of available LoRA modules.

    Returns:
        torch.Tensor: 1D tensor of shape [num_tokens], where each value
                      is the LoRA index assigned to that token.

    """
    assert num_sequences > 0 and max_loras > 0
    assert num_tokens >= num_sequences, "num_tokens must be >= num_sequences"

    # Compute token distribution per sequence (distribute remainder evenly)
    tokens_per_seq = num_tokens // num_sequences
    remainder = num_tokens % num_sequences

    token_lora_mapping = torch.empty(num_tokens, dtype=torch.int32)

    start = 0
    for seq_idx in range(num_sequences):
        # Determine the token range for this sequence
        end = start + tokens_per_seq + (1 if seq_idx < remainder else 0)

        # Randomly select one LoRA ID for this sequence
        lora_id = random.randint(0, max_loras - 1)

        # Assign the same LoRA ID to all tokens in this sequence
        token_lora_mapping[start:end] = lora_id

        start = end

    return token_lora_mapping


def assign_experts_to_tokens(num_tokens: int, num_experts: int, top_k_num: int):
    """For each token, randomly select `top_k_num` distinct experts out of
    `num_experts`, and assign normalized random weights that sum to 1.

    Args:
        num_tokens (int): Total number of tokens.
        num_experts (int): Total number of available experts.
        top_k_num (int): Number of experts to select per token.

    Returns:
        expert_indices (torch.Tensor): shape [num_tokens, top_k_num],
                                       expert index for each token.
        expert_weights (torch.Tensor): shape [num_tokens, top_k_num],
                                       normalized weights (sum = 1 per row).

    """
    assert top_k_num <= num_experts, "top_k_num must be <= num_experts"

    # Randomly select top_k_num distinct experts for each token
    expert_indices = torch.empty((num_tokens, top_k_num), dtype=torch.int32)
    for i in range(num_tokens):
        # Randomly choose unique expert indices
        selected = torch.randperm(num_experts)[:top_k_num]
        expert_indices[i] = selected

    # Generate random weights and normalize along dim=1
    expert_weights = torch.rand((num_tokens, top_k_num), dtype=torch.float32)
    expert_weights = expert_weights / expert_weights.sum(dim=1, keepdim=True)

    return expert_indices, expert_weights


def sample_data(
    num_tokens: int,
    num_sequences: int,
    max_loras: int,
    num_experts: int,
    top_k_num: int,
):
    topk_ids, topk_weights = assign_experts_to_tokens(
        num_tokens, num_experts, top_k_num
    )
    token_lora_mapping = assign_loras_to_tokens(num_tokens, num_sequences, max_loras)
    active_lora_ids = torch.full((max_loras + 1,), -1, dtype=torch.int32)
    lora_ids = torch.unique(token_lora_mapping, sorted=True)
    active_lora_ids[: lora_ids.size(0)].copy_(lora_ids, non_blocking=True)
    return topk_ids, topk_weights, token_lora_mapping, active_lora_ids


def use_fused_moe_lora_kernel(
    topk_ids,
    topk_weights,
    token_lora_mapping,
    max_lora_rank,
    top_k_num,
    lora_ids,
    lora_a_stacked,
    lora_b_stacked,
    hidden_states,
    output,
    max_loras,
    num_experts,
    block_size,
    fully_sharded=False,
    offset=0,
    add_inputs=True,
    shrink_split_k=1,
    expert_map=None,
    mul_routed_weight=False,
    row_map=None,
):
    max_num_tokens_padded = topk_ids.numel() + num_experts * (block_size - 1)
    max_num_tokens_padded = round_up(max_num_tokens_padded, block_size)
    max_num_m_blocks = CEILDIV(max_num_tokens_padded, block_size)

    # init output tensors
    sorted_token_ids = torch.empty(
        (max_loras * max_num_tokens_padded,),
        dtype=torch.int32,
    )
    expert_ids = torch.empty((max_loras * max_num_m_blocks,), dtype=torch.int32)
    num_tokens_post_padded = torch.empty((max_loras,), dtype=torch.int32)
    adapter_enabled = torch.ones(max_loras + 1, dtype=torch.int32)

    # call kernel
    ops.moe_lora_align_block_size(
        topk_ids,
        token_lora_mapping,
        num_experts,
        block_size,
        max_loras,
        max_num_tokens_padded,
        max_num_m_blocks,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        adapter_enabled,
        lora_ids,
        expert_map,
    )

    config = {
        "BLOCK_SIZE_M": block_size,
        "BLOCK_SIZE_N": 32,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 1,
        "NUM_WARPS": 4,
        "NUM_STAGES": 3,
        "SPLIT_K": 1,
    }

    expert_ids = expert_ids.view(max_loras, -1)
    sorted_token_ids = sorted_token_ids.view(max_loras, -1)

    # num_active_loras is the number of active LoRAs
    # (max_loras + 1 to include no-lora case)
    # Stored as CPU tensor to match the kernel API (torch.compile compatibility)
    num_active_loras = torch.tensor([max_loras + 1], dtype=torch.int32, device="cpu")

    fused_moe_lora(
        output,
        hidden_states,
        lora_a_stacked,
        lora_b_stacked,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        token_lora_mapping,
        max_lora_rank,
        top_k_num,
        lora_ids,
        num_active_loras,
        adapter_enabled,
        config["BLOCK_SIZE_M"],
        config["BLOCK_SIZE_N"],
        config["BLOCK_SIZE_K"],
        config["GROUP_SIZE_M"],
        config["NUM_WARPS"],
        config["NUM_STAGES"],
        shrink_split_k,
        config["BLOCK_SIZE_M"],
        config["BLOCK_SIZE_N"],
        config["BLOCK_SIZE_K"],
        config["GROUP_SIZE_M"],
        config["NUM_WARPS"],
        config["NUM_STAGES"],
        config["SPLIT_K"],
        mul_routed_weight,
        fully_sharded=fully_sharded,
        offset=offset,
        add_inputs=add_inputs,
        row_map=row_map,
    )


def use_torch(
    hidden_states,
    token_lora_mapping,
    topk_ids,
    lora_a_stacked,
    lora_b_stacked,
    top_k_num,
    num_slices=1,
):
    outputs = []
    for i in range(hidden_states.shape[0]):
        slice_tensors = []
        for slice_id in range(num_slices):
            lora_idx = token_lora_mapping[i]
            expert_ids = topk_ids[i]
            lora_a = lora_a_stacked[slice_id][lora_idx][expert_ids]
            lora_b = lora_b_stacked[slice_id][lora_idx][expert_ids]
            tensors = [
                hidden_states[i] @ lora_a[x].T @ lora_b[x].T for x in range(top_k_num)
            ]
            slice_tensors.append(torch.stack(tensors, dim=0))

        outputs.append(torch.concat(slice_tensors, dim=-1))
    return torch.stack(outputs, dim=0)


DEVICE_TYPE = current_platform.device_type
DTYPES = [torch.float16, torch.bfloat16]
DEVICES = [f"{DEVICE_TYPE}:{0}"]
SEED = [42]


@pytest.mark.parametrize(
    "naive,top_k_num,max_lora_rank", [(False, 2, 16), (True, 1, 8)]
)
@pytest.mark.parametrize("mul_routed_weight", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
def test_fused_moe_lora_batch_invariant_residual(
    monkeypatch, naive, top_k_num, max_lora_rank, mul_routed_weight, dtype, device
):
    """Appending a token must not change existing rows across the fused threshold."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    torch.set_default_device(device)
    set_random_seed(0)

    num_tokens = FUSED_MOE_LORA_TWO_KERNEL_MAX_TOKENS + 1
    num_experts, max_loras, N, K = 4, 2, 256, 512
    num_slices = 1 if mul_routed_weight else 2
    input_rows_per_token = top_k_num if mul_routed_weight else 1
    token_ids = torch.arange(num_tokens, dtype=torch.int32)
    topk_ids = torch.stack(
        [(token_ids + i) % num_experts for i in range(top_k_num)], dim=1
    )
    topk_weights = torch.full((num_tokens, top_k_num), 1 / top_k_num)
    token_lora_mapping = token_ids % max_loras
    lora_ids = torch.tensor([0, 1, -1], dtype=torch.int32)
    lora_a = [
        torch.randn((max_loras, num_experts, max_lora_rank, K), dtype=dtype) * 0.1
        for _ in range(num_slices)
    ]
    lora_b = [
        torch.randn(
            (max_loras, num_experts, N // num_slices, max_lora_rank), dtype=dtype
        )
        * 0.1
        for _ in range(num_slices)
    ]
    hidden_states = (
        torch.randn((num_tokens * input_rows_per_token, K), dtype=dtype) * 0.1
    )
    residual = torch.randn((num_tokens, top_k_num, N), dtype=dtype) * 0.1

    outputs = []
    for batch in (num_tokens - 1, num_tokens):
        output = residual[:batch].clone()
        args = (
            topk_ids[:batch],
            topk_weights[:batch],
            token_lora_mapping[:batch],
            max_lora_rank,
            top_k_num,
            lora_ids,
            lora_a,
            lora_b,
            hidden_states[: batch * input_rows_per_token],
            output,
            max_loras,
        )
        if naive:
            use_fused_moe_lora_kernel_naive(
                *args, 64, mul_routed_weight=mul_routed_weight
            )
        else:
            use_fused_moe_lora_kernel(
                *args, num_experts, 64, mul_routed_weight=mul_routed_weight
            )
        outputs.append(output)

    torch.testing.assert_close(outputs[0], outputs[1][:-1], atol=0, rtol=0)


@pytest.mark.parametrize("num_tokens", [100])
@pytest.mark.parametrize("top_k_num", [6, 12])
@pytest.mark.parametrize("num_experts", [64])
@pytest.mark.parametrize("max_loras", [4, 6, 16])
@pytest.mark.parametrize("N", [1408])
@pytest.mark.parametrize("K", [2048])
@pytest.mark.parametrize("max_lora_rank", [16, 32, 64])
@pytest.mark.parametrize("block_size", [16])
@pytest.mark.parametrize("num_slices", [1, 2])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", SEED)
def test_fused_moe_lora_kernel(
    num_tokens,
    top_k_num,
    num_experts,
    max_loras,
    N,
    K,
    max_lora_rank,
    block_size,
    num_slices,
    dtype,
    device,
    seed,
):
    torch.set_default_device(device)
    set_random_seed(seed)
    # the number of randomly generated sentences.
    num_sequences = 10
    # generate data
    topk_ids, topk_weights, token_lora_mapping, lora_ids = sample_data(
        num_tokens, num_sequences, max_loras, num_experts, top_k_num
    )

    # init lora weights
    lora_a_stacked = [
        torch.rand(
            (
                max_loras,
                num_experts,
                max_lora_rank,
                K,
            ),
            dtype=dtype,
        )
        for _ in range(num_slices)
    ]
    lora_b_stacked = [
        torch.rand(
            (
                max_loras,
                num_experts,
                N // num_slices,
                max_lora_rank,
            ),
            dtype=dtype,
        )
        for _ in range(num_slices)
    ]
    hidden_states = torch.rand(
        (
            num_tokens,
            K,
        ),
        dtype=dtype,
    )

    # fused_moe_lora_kernel output
    output = torch.zeros((num_tokens, top_k_num, N), dtype=dtype)
    use_fused_moe_lora_kernel(
        topk_ids,
        topk_weights,
        token_lora_mapping,
        max_lora_rank,
        top_k_num,
        lora_ids,
        lora_a_stacked,
        lora_b_stacked,
        hidden_states,
        output,
        max_loras,
        num_experts,
        block_size,
    )
    # pytorch output
    output2 = use_torch(
        hidden_states,
        token_lora_mapping,
        topk_ids,
        lora_a_stacked,
        lora_b_stacked,
        top_k_num,
        num_slices,
    )

    torch.testing.assert_close(output, output2, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("max_lora_rank", [128, 256])
@pytest.mark.parametrize("add_inputs", [True, False])
@pytest.mark.parametrize("num_slices", [1, 2])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
def test_fused_moe_lora_kernel_large_rank_fallback(
    max_lora_rank,
    add_inputs,
    num_slices,
    dtype,
    device,
):
    """Ranks above the one-shot limit fall back to shrink/expand kernels."""
    torch.set_default_device(device)
    set_random_seed(42)

    num_tokens = 8
    num_sequences = 4
    top_k_num = 2
    num_experts = 4
    max_loras = 2
    N = 256
    K = 256
    block_size = 16
    topk_ids, topk_weights, token_lora_mapping, lora_ids = sample_data(
        num_tokens, num_sequences, max_loras, num_experts, top_k_num
    )
    lora_a_stacked = [
        torch.rand(
            (max_loras, num_experts, max_lora_rank, K),
            dtype=dtype,
        )
        for _ in range(num_slices)
    ]
    lora_b_stacked = [
        torch.rand(
            (max_loras, num_experts, N // num_slices, max_lora_rank),
            dtype=dtype,
        )
        for _ in range(num_slices)
    ]
    hidden_states = torch.rand((num_tokens, K), dtype=dtype)

    residual = torch.randn((num_tokens, top_k_num, N), dtype=dtype)
    output = residual.clone()
    use_fused_moe_lora_kernel(
        topk_ids,
        topk_weights,
        token_lora_mapping,
        max_lora_rank,
        top_k_num,
        lora_ids,
        lora_a_stacked,
        lora_b_stacked,
        hidden_states,
        output,
        max_loras,
        num_experts,
        block_size,
        add_inputs=add_inputs,
    )

    strict_fp16 = dtype == torch.float16 and max_lora_rank == 256
    if strict_fp16:
        # An fp32 oracle is needed to catch an unintended fp16 -> bf16 cast.
        reference_hidden_states = hidden_states.float()
        reference_lora_a = [lora_a.float() for lora_a in lora_a_stacked]
        reference_lora_b = [lora_b.float() for lora_b in lora_b_stacked]
    else:
        reference_hidden_states = hidden_states
        reference_lora_a = lora_a_stacked
        reference_lora_b = lora_b_stacked

    expected = use_torch(
        reference_hidden_states,
        token_lora_mapping,
        topk_ids,
        reference_lora_a,
        reference_lora_b,
        top_k_num,
        num_slices,
    )
    if add_inputs:
        expected += residual.to(expected.dtype)

    if strict_fp16:
        # This separates the fp16 dot path from the old bf16-cast path while
        # allowing normal fp16 accumulation and output-rounding error.
        torch.testing.assert_close(output.float(), expected, atol=1e-2, rtol=8e-4)
    else:
        torch.testing.assert_close(output, expected, atol=2e-2, rtol=2e-2)


def use_fused_moe_lora_kernel_naive(
    topk_ids,
    topk_weights,
    token_lora_mapping,
    max_lora_rank,
    top_k_num,
    lora_ids,
    lora_a_stacked,
    lora_b_stacked,
    hidden_states,
    output,
    max_loras,
    block_size,
    fully_sharded=False,
    offset=0,
    add_inputs=True,
    shrink_split_k=1,
    mul_routed_weight=False,
    row_map=None,
):
    """Test helper for naive_block_assignment path.
    Skips moe_lora_align_block_size and uses flattened topk_ids as expert_ids.
    """
    config = {
        "BLOCK_SIZE_M": block_size,
        "BLOCK_SIZE_N": 32,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 1,
        "NUM_WARPS": 4,
        "NUM_STAGES": 3,
        "SPLIT_K": 1,
    }

    # In naive mode:
    # - expert_ids = topk_ids.view(-1), shape: (num_tokens * top_k,)
    # - sorted_token_ids = None
    # - num_tokens_post_padded = None
    expert_ids = topk_ids.reshape(-1)
    sorted_token_ids = None
    num_tokens_post_padded = None

    adapter_enabled = torch.ones(max_loras + 1, dtype=torch.int32)

    # num_active_loras is the number of active LoRAs
    # (max_loras + 1 to include no-lora case)
    # Stored as CPU tensor to match the kernel API (torch.compile compatibility)
    num_active_loras = torch.tensor([max_loras + 1], dtype=torch.int32, device="cpu")

    fused_moe_lora(
        output,
        hidden_states,
        lora_a_stacked,
        lora_b_stacked,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        token_lora_mapping,
        max_lora_rank,
        top_k_num,
        lora_ids,
        num_active_loras,
        adapter_enabled,
        config["BLOCK_SIZE_M"],
        config["BLOCK_SIZE_N"],
        config["BLOCK_SIZE_K"],
        config["GROUP_SIZE_M"],
        config["NUM_WARPS"],
        config["NUM_STAGES"],
        shrink_split_k,
        config["BLOCK_SIZE_M"],
        config["BLOCK_SIZE_N"],
        config["BLOCK_SIZE_K"],
        config["GROUP_SIZE_M"],
        config["NUM_WARPS"],
        config["NUM_STAGES"],
        config["SPLIT_K"],
        mul_routed_weight=mul_routed_weight,
        fully_sharded=fully_sharded,
        offset=offset,
        add_inputs=add_inputs,
        row_map=row_map,
    )


@pytest.mark.parametrize("num_tokens", [1, 2, 4, 8])
@pytest.mark.parametrize("top_k_num", [1, 2])
@pytest.mark.parametrize("num_experts", [64, 128])
@pytest.mark.parametrize("max_loras", [4, 8])
@pytest.mark.parametrize("N", [1408])
@pytest.mark.parametrize("K", [2048])
@pytest.mark.parametrize("max_lora_rank", [16, 32])
@pytest.mark.parametrize("block_size", [16])
@pytest.mark.parametrize("num_slices", [1, 2])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", SEED)
def test_fused_moe_lora_kernel_naive_block_assignment(
    num_tokens,
    top_k_num,
    num_experts,
    max_loras,
    N,
    K,
    max_lora_rank,
    block_size,
    num_slices,
    dtype,
    device,
    seed,
):
    """Test the naive_block_assignment path of the fused_moe_lora kernel.
    This path is triggered when batch_size * top_k is much smaller than
    num_experts * max_loras, and skips the moe_lora_align_block_size kernel.
    """
    torch.set_default_device(device)
    set_random_seed(seed)

    # Verify this configuration would trigger naive_block_assignment
    # (num_tokens * top_k * SPARSITY_FACTOR <= num_experts * max_loras)
    SPARSITY_FACTOR = 8
    assert num_tokens * top_k_num * SPARSITY_FACTOR <= num_experts * max_loras, (
        f"Test configuration doesn't meet naive_block_assignment condition: "
        f"{num_tokens} * {top_k_num} * {SPARSITY_FACTOR} > {num_experts} * {max_loras}"
    )

    # the number of randomly generated sentences.
    num_sequences = min(num_tokens, 4)
    # generate data
    topk_ids, topk_weights, token_lora_mapping, lora_ids = sample_data(
        num_tokens, num_sequences, max_loras, num_experts, top_k_num
    )

    # init lora weights
    lora_a_stacked = [
        torch.rand(
            (
                max_loras,
                num_experts,
                max_lora_rank,
                K,
            ),
            dtype=dtype,
        )
        for _ in range(num_slices)
    ]
    lora_b_stacked = [
        torch.rand(
            (
                max_loras,
                num_experts,
                N // num_slices,
                max_lora_rank,
            ),
            dtype=dtype,
        )
        for _ in range(num_slices)
    ]
    hidden_states = torch.rand(
        (
            num_tokens,
            K,
        ),
        dtype=dtype,
    )

    # fused_moe_lora_kernel output (naive path)
    output = torch.zeros((num_tokens, top_k_num, N), dtype=dtype)
    use_fused_moe_lora_kernel_naive(
        topk_ids,
        topk_weights,
        token_lora_mapping,
        max_lora_rank,
        top_k_num,
        lora_ids,
        lora_a_stacked,
        lora_b_stacked,
        hidden_states,
        output,
        max_loras,
        block_size,
    )

    # pytorch reference output
    output_ref = use_torch(
        hidden_states,
        token_lora_mapping,
        topk_ids,
        lora_a_stacked,
        lora_b_stacked,
        top_k_num,
        num_slices,
    )

    torch.testing.assert_close(output, output_ref, atol=1e-2, rtol=1e-2)


# (num_tokens, top_k_num, max_lora_rank, naive) cover the two-kernel path,
# the one-shot kernel, and the small-batch kernel.
@pytest.mark.parametrize(
    "num_tokens,top_k_num,max_lora_rank,naive",
    [(8, 4, 16, False), (8, 4, 16, True), (100, 4, 16, False), (80, 1, 8, True)],
)
@pytest.mark.parametrize("mul_routed_weight", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_fused_moe_lora_kernel_row_map(
    num_tokens, top_k_num, max_lora_rank, naive, mul_routed_weight, device
):
    """With `row_map`, every (token, topk) pair must read its per-pair input
    from and accumulate into row `row_map[pair]` exactly as the unmapped call
    does at row `pair`; pairs mapped to -1 must leave the output untouched."""
    torch.set_default_device(device)
    set_random_seed(0)
    num_experts, max_loras, N, K, num_slices = 64, 4, 512, 256, 2
    dtype = torch.bfloat16
    num_pairs = num_tokens * top_k_num
    topk_ids, topk_weights, token_lora_mapping, lora_ids = sample_data(
        num_tokens, min(num_tokens, 4), max_loras, num_experts, top_k_num
    )
    lora_a = [
        torch.rand((max_loras, num_experts, max_lora_rank, K), dtype=dtype) - 0.5
        for _ in range(num_slices)
    ]
    lora_b = [
        torch.rand(
            (max_loras, num_experts, N // num_slices, max_lora_rank), dtype=dtype
        )
        - 0.5
        for _ in range(num_slices)
    ]
    row_map = torch.randperm(num_pairs).to(torch.int32)
    invalid = torch.randperm(num_pairs)[: num_pairs // 4]
    row_map[invalid] = -1
    valid = row_map >= 0

    x_rows = num_pairs if mul_routed_weight else num_tokens
    x = torch.rand((x_rows, K), dtype=dtype) - 0.5
    out = torch.rand((num_pairs, N), dtype=dtype)
    grouped_x = x.clone()
    grouped_out = out.clone()
    if mul_routed_weight:
        grouped_x[row_map[valid].long()] = x[valid]
    grouped_out[row_map[valid].long()] = out[valid]
    expected = grouped_out.clone()

    def run(hidden_states, output, rmap):
        args = (
            topk_ids,
            topk_weights,
            token_lora_mapping,
            max_lora_rank,
            top_k_num,
            lora_ids,
            lora_a,
            lora_b,
            hidden_states,
            output.view(num_tokens, top_k_num, N),
            max_loras,
        )
        if naive:
            use_fused_moe_lora_kernel_naive(
                *args, 16, mul_routed_weight=mul_routed_weight, row_map=rmap
            )
        else:
            use_fused_moe_lora_kernel(
                *args,
                num_experts,
                16,
                mul_routed_weight=mul_routed_weight,
                row_map=rmap,
            )

    run(x, out, None)
    run(grouped_x, grouped_out, row_map)
    expected[row_map[valid].long()] = out[valid]
    torch.testing.assert_close(grouped_out, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "max_lora_rank,block_size,shared",
    [(32, 64, False), (32, 64, True), (128, 256, False)],
    ids=["aligned", "shared", "clamp"],
)
@pytest.mark.parametrize("device", DEVICES)
def test_fused_moe_lora_one_shot_lora_a_alignment(
    max_lora_rank: int, block_size: int, shared: bool, device: str, monkeypatch
) -> None:
    """Aligned one-shot output matches the generic path exactly."""
    if block_size == 256:
        if not current_platform.is_cuda_alike():
            pytest.skip("The shared-memory clamp applies to CUDA-like platforms.")
        if (
            current_platform.is_cuda()
            and get_max_shared_memory_bytes() < (block_size + max_lora_rank) * 128 * 2
        ):
            pytest.skip("One aligned pipeline stage does not fit on this GPU.")

    fast_calls = _record_fast_paths(monkeypatch)
    torch.set_default_device(device)
    set_random_seed(0)
    num_tokens = FUSED_MOE_LORA_TWO_KERNEL_MAX_TOKENS + 1
    top_k_num = 2
    num_experts = 8
    max_loras = 2
    k = 256
    # Keep the clamp case at one N program. Its shared-memory use then
    # depends on the pipeline stages rather than the warp count.
    n = 128 if block_size == 256 else 256
    dtype = torch.bfloat16

    topk_ids, topk_weights, token_lora_mapping, lora_ids = sample_data(
        num_tokens, 4, max_loras, num_experts, top_k_num
    )
    shape = (max_loras, 1 if shared else num_experts, max_lora_rank, k)
    base_lora_a = torch.rand(shape, dtype=dtype)
    # The same values one element past an aligned allocation select the
    # generic path without changing any other input.
    storage = torch.empty(base_lora_a.numel() + 1, dtype=dtype)
    reference_base = storage[1:].view_as(base_lora_a)
    reference_base.copy_(base_lora_a)
    lora_a = base_lora_a.expand(-1, num_experts, -1, -1)
    reference_lora_a = reference_base.expand(-1, num_experts, -1, -1)

    lora_b_stacked = [
        torch.rand((max_loras, num_experts, n, max_lora_rank), dtype=dtype)
    ]
    hidden_states = torch.rand((num_tokens, k), dtype=dtype)

    def run(weight: torch.Tensor) -> torch.Tensor:
        output = torch.zeros((num_tokens, top_k_num, n), dtype=dtype)
        use_fused_moe_lora_kernel(
            topk_ids,
            topk_weights,
            token_lora_mapping,
            max_lora_rank,
            top_k_num,
            lora_ids,
            [weight],
            lora_b_stacked,
            hidden_states,
            output,
            max_loras,
            num_experts,
            block_size,
        )
        return output

    output = run(lora_a)
    assert fast_calls == ["_run_fused_moe_lora_one_shot"]
    assert _can_use_aligned_lora_a([lora_a], output)
    assert not _can_use_aligned_lora_a([reference_lora_a], output)

    # The clamped aligned launch can fit where the generic control cannot.
    try:
        reference_output = run(reference_lora_a)
    except triton.runtime.errors.OutOfResources as exc:
        if block_size != 256 or exc.name != "shared memory":
            raise
    else:
        torch.testing.assert_close(output, reference_output, atol=0, rtol=0)

    output_ref = use_torch(
        hidden_states,
        token_lora_mapping,
        topk_ids,
        [lora_a],
        lora_b_stacked,
        top_k_num,
    )
    torch.testing.assert_close(output, output_ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("device", DEVICES)
def test_fused_moe_lora_one_shot_lora_a_alignment_strides(device: str) -> None:
    """The aligned path accepts aligned strides and rejects the rest."""
    torch.set_default_device(device)
    shape = (2, 8, 32, 256)
    output = torch.empty((64, 2, 256), dtype=torch.bfloat16)
    aligned_lora_a = torch.empty(shape, dtype=output.dtype)
    assert aligned_lora_a.data_ptr() % 16 == 0
    assert _can_use_aligned_lora_a([aligned_lora_a], output)

    # Shared LoRA weights use a stride-0 expert view.
    shared_lora_a = torch.empty((2, 1, 32, 256), dtype=output.dtype)
    expanded_lora_a = shared_lora_a.expand(-1, 8, -1, -1)
    assert expanded_lora_a.stride(1) == 0
    assert _can_use_aligned_lora_a([expanded_lora_a], output)

    # The rank stride is 4 elements here, or 8 bytes.
    bad_rank_stride = torch.empty((2, 8, 4, 4), dtype=output.dtype)
    assert bad_rank_stride.data_ptr() % 16 == 0
    assert not _can_use_aligned_lora_a([bad_rank_stride], output)

    # A later slice must use the same strides and stay aligned.
    padded_lora_a = torch.empty((2, 8, 32, 260), dtype=output.dtype)
    different_stride = padded_lora_a[..., :256]
    assert different_stride.shape == aligned_lora_a.shape
    assert different_stride.stride() != aligned_lora_a.stride()
    assert not _can_use_aligned_lora_a([aligned_lora_a, different_stride], output)

    storage = torch.empty(aligned_lora_a.numel() + 1, dtype=output.dtype)
    misaligned_slice = storage[1:].view_as(aligned_lora_a)
    assert misaligned_slice.data_ptr() % 16 != 0
    assert not _can_use_aligned_lora_a([aligned_lora_a, misaligned_slice], output)


@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("num_tokens", [100])
@pytest.mark.parametrize("top_k_num", [6])
@pytest.mark.parametrize("num_experts", [64])
@pytest.mark.parametrize("max_loras", [4])
@pytest.mark.parametrize("N", [1408])
@pytest.mark.parametrize("K", [2048])
@pytest.mark.parametrize("max_lora_rank", [16, 32, 64])
@pytest.mark.parametrize("block_size", [16])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEED)
@pytest.mark.parametrize("column_parallel", [True, False])
def test_fused_moe_lora_kernel_fully_sharded(
    num_tokens,
    top_k_num,
    num_experts,
    max_loras,
    N,
    K,
    max_lora_rank,
    block_size,
    dtype,
    seed,
    column_parallel,
):
    set_random_seed(seed)
    # the number of randomly generated sentences.
    num_sequences = 10
    # generate data
    topk_ids, topk_weights, token_lora_mapping, lora_ids = sample_data(
        num_tokens, num_sequences, max_loras, num_experts, top_k_num
    )

    def run_torch_spawn(fn, nprocs):
        torch.multiprocessing.spawn(
            fn,
            args=(
                nprocs,
                f"tcp://{os.getenv('LOCALHOST', 'localhost')}:{get_open_port()}",
                dtype,
                seed,
                N,
                K,
                num_tokens,
                topk_ids,
                topk_weights,
                token_lora_mapping,
                max_lora_rank,
                top_k_num,
                lora_ids,
                max_loras,
                num_experts,
                block_size,
                column_parallel,
            ),
            nprocs=nprocs,
        )

    run_torch_spawn(use_fused_moe_lora_kernel_tensor_parallel, nprocs=2)


def use_fused_moe_lora_kernel_tensor_parallel(
    local_rank,
    world_size,
    init_method,
    dtype,
    seed,
    N,
    K,
    num_tokens,
    topk_ids,
    topk_weights,
    token_lora_mapping,
    max_lora_rank,
    top_k_num,
    lora_ids,
    max_loras,
    num_experts,
    block_size,
    column_parallel,
):
    def _get_shard_slice(shard_size):
        return slice(local_rank * shard_size, (local_rank + 1) * shard_size)

    set_random_seed(seed)

    device = torch.device(f"{DEVICE_TYPE}:{local_rank}")
    torch.accelerator.set_device_index(device)
    torch.set_default_device(device)
    torch.set_default_dtype(dtype)

    init_distributed_environment(
        world_size=world_size,
        rank=local_rank,
        local_rank=local_rank,
        distributed_init_method=init_method,
        backend=current_platform.dist_backend,
    )
    with ensure_current_vllm_config():
        initialize_model_parallel(world_size, 1)
    tp_size = get_tensor_model_parallel_world_size()

    input_dim = K if column_parallel else N
    output_dim = N if column_parallel else K

    # init lora weights
    lora_a = torch.rand(
        (
            max_loras,
            num_experts,
            max_lora_rank,
            input_dim,
        ),
        dtype=dtype,
    )
    lora_b = torch.rand(
        (
            max_loras,
            num_experts,
            output_dim,
            max_lora_rank,
        ),
        dtype=dtype,
    )

    hidden_states = torch.rand(
        (
            num_tokens,
            input_dim,
        ),
        dtype=dtype,
    )

    output = torch.zeros((num_tokens, top_k_num, output_dim), dtype=dtype)
    topk_ids = topk_ids.to(device)
    topk_weights = topk_weights.to(device)
    token_lora_mapping = token_lora_mapping.to(device)
    lora_ids = lora_ids.to(device)

    ref_output = use_torch(
        hidden_states,
        token_lora_mapping,
        topk_ids,
        [lora_a],
        [lora_b],
        top_k_num,
    )

    if column_parallel:
        # Column parallel (e.g. gate_up_proj): LoRA A is sliced along the rank dim,
        # and Lora B is sliced along the output dim
        lora_a_shard_size = max_lora_rank // tp_size
        lora_a = lora_a[:, :, _get_shard_slice(lora_a_shard_size), :]
        max_lora_rank = lora_a_shard_size
        offset = 0

        lora_b_shard_size = output_dim // tp_size
        lora_b = lora_b[:, :, _get_shard_slice(lora_b_shard_size), :]
        output = output[:, :, _get_shard_slice(lora_b_shard_size)].contiguous()
    else:
        # Row parallel (e.g. down proj): LoRA A is sliced along the input dim,
        # and LoRA B is sliced along the output dim
        lora_a_shard_size = input_dim // tp_size
        lora_a = lora_a[:, :, :, _get_shard_slice(lora_a_shard_size)]
        hidden_states = hidden_states[:, _get_shard_slice(lora_a_shard_size)]

        lora_b_shard_size = output_dim // tp_size
        lora_b = lora_b[:, :, _get_shard_slice(lora_b_shard_size), :]
        offset = lora_b_shard_size * local_rank

    use_fused_moe_lora_kernel(
        topk_ids,
        topk_weights,
        token_lora_mapping,
        max_lora_rank,
        top_k_num,
        lora_ids,
        [lora_a],
        [lora_b],
        hidden_states,
        output,
        max_loras,
        num_experts,
        block_size,
        fully_sharded=True,
        offset=offset,
    )

    if column_parallel:
        output = tensor_model_parallel_all_gather(output)
    else:
        output = tensor_model_parallel_all_reduce(output)

    torch.testing.assert_close(output, ref_output, atol=1e-2, rtol=1e-2)


# -- one-shot fast-path coverage --------------------------------------------
# The fused shrink+expand one-shot kernel pads `BLOCK_R` to next_pow2(rank),
# with a floor of 16 (tensor-core minimum). Small ranks (4, 8) exercise the
# rank-dim masking and are not covered by the original tests, which start at
# rank=16. The legacy two-kernel path additionally fails on rank=4 in TMA
# mode because the rank-dim stride (rank * elem_size) is not 16-byte
# aligned; the one-shot fast path takes precedence whenever fully_sharded
# is False so this regression is hidden in normal use, but the test still
# ensures the one-shot logic is correct against the pytorch reference.


@pytest.mark.parametrize("num_tokens", [16, 300])
@pytest.mark.parametrize("top_k_num", [2])
@pytest.mark.parametrize("num_experts", [8, 64])
@pytest.mark.parametrize("max_loras", [4])
@pytest.mark.parametrize("N", [1408])
@pytest.mark.parametrize("K", [2048])
@pytest.mark.parametrize("max_lora_rank", [4, 8])
@pytest.mark.parametrize("block_size", [16, 64])
@pytest.mark.parametrize("num_slices", [1, 2])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", SEED)
def test_fused_moe_lora_kernel_small_rank(
    num_tokens,
    top_k_num,
    num_experts,
    max_loras,
    N,
    K,
    max_lora_rank,
    block_size,
    num_slices,
    dtype,
    device,
    seed,
):
    """One-shot fast path covering rank<16 (padded to BLOCK_R=16 inside kernel)."""
    torch.set_default_device(device)
    set_random_seed(seed)
    num_sequences = max(1, min(num_tokens, 8))
    topk_ids, topk_weights, token_lora_mapping, lora_ids = sample_data(
        num_tokens, num_sequences, max_loras, num_experts, top_k_num
    )

    lora_a_stacked = [
        torch.rand(
            (max_loras, num_experts, max_lora_rank, K),
            dtype=dtype,
        )
        for _ in range(num_slices)
    ]
    lora_b_stacked = [
        torch.rand(
            (max_loras, num_experts, N // num_slices, max_lora_rank),
            dtype=dtype,
        )
        for _ in range(num_slices)
    ]
    hidden_states = torch.rand((num_tokens, K), dtype=dtype)

    output = torch.zeros((num_tokens, top_k_num, N), dtype=dtype)
    use_fused_moe_lora_kernel(
        topk_ids,
        topk_weights,
        token_lora_mapping,
        max_lora_rank,
        top_k_num,
        lora_ids,
        lora_a_stacked,
        lora_b_stacked,
        hidden_states,
        output,
        max_loras,
        num_experts,
        block_size,
    )
    output_ref = use_torch(
        hidden_states,
        token_lora_mapping,
        topk_ids,
        lora_a_stacked,
        lora_b_stacked,
        top_k_num,
        num_slices,
    )
    torch.testing.assert_close(output, output_ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("num_tokens", [288, 320])
@pytest.mark.parametrize("top_k_num", [2])
@pytest.mark.parametrize("num_experts", [8])
@pytest.mark.parametrize("max_loras", [4])
@pytest.mark.parametrize("N", [2048])
@pytest.mark.parametrize("K", [4096])
@pytest.mark.parametrize("max_lora_rank", [8, 16, 32, 64])
@pytest.mark.parametrize("block_size", [64])
@pytest.mark.parametrize("num_slices", [2])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", SEED)
def test_fused_moe_lora_kernel_npid_path(
    num_tokens,
    top_k_num,
    num_experts,
    max_loras,
    N,
    K,
    max_lora_rank,
    block_size,
    num_slices,
    dtype,
    device,
    seed,
):
    """Exercise the NPID > 1 branch of the one-shot fast path.

    With these sizes the one-shot wrapper computes NPID_FACTOR > 1 (base CTA count
    < SM count), so each program covers only an outer chunk of N. The
    cross-outer-block write mask is the correctness-critical bit.
    """
    torch.set_default_device(device)
    set_random_seed(seed)
    num_sequences = max(1, min(num_tokens, 4))
    topk_ids, topk_weights, token_lora_mapping, lora_ids = sample_data(
        num_tokens, num_sequences, max_loras, num_experts, top_k_num
    )

    lora_a_stacked = [
        torch.rand(
            (max_loras, num_experts, max_lora_rank, K),
            dtype=dtype,
        )
        for _ in range(num_slices)
    ]
    lora_b_stacked = [
        torch.rand(
            (max_loras, num_experts, N // num_slices, max_lora_rank),
            dtype=dtype,
        )
        for _ in range(num_slices)
    ]
    hidden_states = torch.rand((num_tokens, K), dtype=dtype)

    output = torch.zeros((num_tokens, top_k_num, N), dtype=dtype)
    use_fused_moe_lora_kernel(
        topk_ids,
        topk_weights,
        token_lora_mapping,
        max_lora_rank,
        top_k_num,
        lora_ids,
        lora_a_stacked,
        lora_b_stacked,
        hidden_states,
        output,
        max_loras,
        num_experts,
        block_size,
    )
    output_ref = use_torch(
        hidden_states,
        token_lora_mapping,
        topk_ids,
        lora_a_stacked,
        lora_b_stacked,
        top_k_num,
        num_slices,
    )
    torch.testing.assert_close(output, output_ref, atol=2e-2, rtol=2e-2)


def _record_fast_paths(monkeypatch):
    from vllm.lora.ops.triton_ops import fused_moe_lora_op

    calls = []

    def record(name):
        original = getattr(fused_moe_lora_op, name)

        def wrapper(*args, **kwargs):
            calls.append(name)
            return original(*args, **kwargs)

        monkeypatch.setattr(fused_moe_lora_op, name, wrapper)

    record("_run_fused_moe_lora_one_shot")
    record("_run_fused_moe_lora_small_batch")
    return calls


BF16, FP16 = torch.bfloat16, torch.float16


@pytest.mark.parametrize(
    "num_tokens,top_k_num,num_experts,max_loras,max_lora_rank,K,N,num_slices,dtype,"
    "shrink_split_k",
    [
        (1, 2, 64, 4, 32, 2048, 1024, 1, BF16, 1),
        (4, 2, 64, 4, 32, 2048, 1024, 2, BF16, 1),
        (16, 2, 8, 4, 32, 2048, 1024, 1, BF16, 1),
        (16, 1, 64, 4, 4, 2048, 1024, 1, BF16, 1),
        (32, 2, 8, 4, 32, 2048, 1024, 2, BF16, 1),
        (64, 2, 8, 4, 32, 2048, 1024, 2, BF16, 1),
        (65, 2, 8, 4, 32, 2048, 1024, 2, BF16, 1),
        (96, 2, 128, 16, 32, 2048, 1024, 1, BF16, 1),
        (96, 2, 8, 4, 32, 2048, 1024, 2, BF16, 1),
        (256, 2, 8, 4, 32, 2048, 1024, 2, BF16, 1),
        (257, 2, 8, 4, 32, 2048, 1024, 2, BF16, 1),
        (300, 1, 256, 16, 4, 2048, 1024, 1, BF16, 1),
        (300, 1, 256, 16, 8, 2048, 1024, 2, FP16, 1),
        (8, 6, 64, 4, 16, 2048, 1024, 2, FP16, 1),
        (4, 8, 128, 4, 64, 2048, 1024, 1, BF16, 1),
        (32, 8, 64, 4, 128, 1024, 1024, 2, FP16, 1),
        (1, 6, 64, 4, 128, 2048, 1024, 1, BF16, 1),
        (16, 8, 128, 4, 32, 6144, 1536, 2, BF16, 1),
        (2, 8, 128, 4, 16, 6144, 1536, 2, FP16, 1),
        (64, 8, 128, 4, 64, 768, 6144, 1, FP16, 1),
        (4, 8, 128, 4, 128, 768, 6144, 1, BF16, 1),
        (4, 2, 64, 4, 32, 2048, 1024, 2, BF16, 4),
        (32, 2, 8, 4, 32, 2048, 1024, 1, BF16, 4),
    ],
    ids=[
        "m1-naive",
        "m4-naive",
        "m16-sorted",
        "m16-topk1-r4-naive",
        "m32-sorted",
        "m64-sorted",
        "m65-sorted",
        "m96-naive",
        "m96-sorted",
        "m256-sorted",
        "m257-sorted-one-shot",
        "m300-topk1-r4-naive-one-shot",
        "m300-topk1-r8-naive-one-shot-fp16",
        "m8-topk6-r16-fp16",
        "m4-topk8-r64-naive",
        "m32-topk8-r128-fp16",
        "m1-topk6-r128-naive",
        "w13-m16-r32",
        "w13-m2-r16-fp16-naive",
        "w2-m64-r64-fp16",
        "w2-m4-r128-naive",
        "splitk4-m4-naive",
        "splitk4-m32-sorted",
    ],
)
@pytest.mark.parametrize("device", DEVICES)
def test_fused_moe_lora_token_threshold_dispatch(
    num_tokens,
    top_k_num,
    num_experts,
    max_loras,
    max_lora_rank,
    K,
    N,
    num_slices,
    dtype,
    shrink_split_k,
    device,
    monkeypatch,
):
    fast_calls = _record_fast_paths(monkeypatch)
    torch.set_default_device(device)
    set_random_seed(0)
    block_size = 16
    topk_ids, topk_weights, token_lora_mapping, lora_ids = sample_data(
        num_tokens, min(num_tokens, 4), max_loras, num_experts, top_k_num
    )
    lora_a_stacked = [
        torch.rand((max_loras, num_experts, max_lora_rank, K), dtype=dtype)
        for _ in range(num_slices)
    ]
    lora_b_stacked = [
        torch.rand(
            (max_loras, num_experts, N // num_slices, max_lora_rank), dtype=dtype
        )
        for _ in range(num_slices)
    ]
    hidden_states = torch.rand((num_tokens, K), dtype=dtype)
    output = torch.zeros((num_tokens, top_k_num, N), dtype=dtype)
    args = (
        topk_ids,
        topk_weights,
        token_lora_mapping,
        max_lora_rank,
        top_k_num,
        lora_ids,
        lora_a_stacked,
        lora_b_stacked,
        hidden_states,
        output,
        max_loras,
    )
    if num_tokens * top_k_num * 8 <= num_experts * max_loras:
        use_fused_moe_lora_kernel_naive(
            *args, block_size, shrink_split_k=shrink_split_k
        )
    else:
        use_fused_moe_lora_kernel(
            *args, num_experts, block_size, shrink_split_k=shrink_split_k
        )
    assert bool(fast_calls) == (num_tokens > FUSED_MOE_LORA_TWO_KERNEL_MAX_TOKENS), (
        fast_calls
    )
    output_ref = use_torch(
        hidden_states,
        token_lora_mapping,
        topk_ids,
        lora_a_stacked,
        lora_b_stacked,
        top_k_num,
        num_slices,
    )
    torch.testing.assert_close(output, output_ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("num_tokens", [4, 64, 300], ids=["m4", "m64", "m300"])
@pytest.mark.parametrize("device", DEVICES)
def test_fused_moe_lora_expert_parallel(num_tokens, device, monkeypatch):
    fast_calls = _record_fast_paths(monkeypatch)
    torch.set_default_device(device)
    set_random_seed(0)
    top_k_num, num_experts, max_loras, max_lora_rank = 2, 16, 4, 32
    K, N, num_slices, block_size, dtype = 2048, 1024, 2, 16, torch.bfloat16
    topk_ids, topk_weights, token_lora_mapping, lora_ids = sample_data(
        num_tokens, min(num_tokens, 4), max_loras, num_experts, top_k_num
    )
    topk_ids[0] = torch.tensor([1, 3], dtype=torch.int32)
    local_experts = torch.arange(0, num_experts, 2)
    expert_map = torch.full((num_experts,), -1, dtype=torch.int32)
    expert_map[local_experts] = torch.arange(local_experts.numel(), dtype=torch.int32)
    is_local = expert_map[topk_ids.long()] >= 0
    lora_a_stacked = [
        torch.rand((max_loras, num_experts, max_lora_rank, K), dtype=dtype)
        for _ in range(num_slices)
    ]
    lora_b_stacked = [
        torch.rand(
            (max_loras, num_experts, N // num_slices, max_lora_rank), dtype=dtype
        )
        for _ in range(num_slices)
    ]
    for lora_a, lora_b in zip(lora_a_stacked, lora_b_stacked):
        lora_a[:, expert_map < 0] = 0
        lora_b[:, expert_map < 0] = 0
    hidden_states = torch.rand((num_tokens, K), dtype=dtype)
    residual = torch.randn((num_tokens, top_k_num, N), dtype=dtype)
    output = residual.clone()
    use_fused_moe_lora_kernel(
        topk_ids,
        topk_weights,
        token_lora_mapping,
        max_lora_rank,
        top_k_num,
        lora_ids,
        [lora_a[:, local_experts].contiguous() for lora_a in lora_a_stacked],
        [lora_b[:, local_experts].contiguous() for lora_b in lora_b_stacked],
        hidden_states,
        output,
        max_loras,
        num_experts,
        block_size,
        expert_map=expert_map,
    )
    assert bool(fast_calls) == (num_tokens > FUSED_MOE_LORA_TWO_KERNEL_MAX_TOKENS), (
        fast_calls
    )
    expected = residual + use_torch(
        hidden_states,
        token_lora_mapping,
        topk_ids,
        lora_a_stacked,
        lora_b_stacked,
        top_k_num,
        num_slices,
    )
    torch.testing.assert_close(output, expected, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(output[~is_local], residual[~is_local], atol=0, rtol=0)


# -- one-shot corner-case coverage ------------------------------------------
# Each of the following exercises a path where the kernel is launched but
# every program early-exits, leaving the output unchanged. The contract is
# additive (`output += contribution`), so an empty contribution must leave
# the input residual untouched.


def _build_one_shot_inputs(
    num_tokens,
    top_k_num,
    num_experts,
    max_loras,
    max_lora_rank,
    K,
    N,
    num_slices,
    block_size,
    dtype,
):
    """Common scaffolding for the corner-case tests below."""
    num_sequences = max(1, min(num_tokens, 4)) if num_tokens > 0 else 1
    if num_tokens > 0:
        topk_ids, topk_weights, token_lora_mapping, lora_ids = sample_data(
            num_tokens, num_sequences, max_loras, num_experts, top_k_num
        )
    else:
        # M=0 path: caller may still hand us empty tensors with the right shape.
        topk_ids = torch.empty((0, top_k_num), dtype=torch.int32)
        topk_weights = torch.empty((0, top_k_num), dtype=torch.float32)
        token_lora_mapping = torch.empty((0,), dtype=torch.int32)
        lora_ids = torch.full((max_loras + 1,), -1, dtype=torch.int32)

    lora_a_stacked = [
        torch.rand((max_loras, num_experts, max_lora_rank, K), dtype=dtype)
        for _ in range(num_slices)
    ]
    lora_b_stacked = [
        torch.rand(
            (max_loras, num_experts, N // num_slices, max_lora_rank), dtype=dtype
        )
        for _ in range(num_slices)
    ]
    hidden_states = torch.rand((max(num_tokens, 0), K), dtype=dtype)
    return (
        topk_ids,
        topk_weights.to(dtype),
        token_lora_mapping,
        lora_ids,
        lora_a_stacked,
        lora_b_stacked,
        hidden_states,
    )


def _call_one_shot(
    output,
    hidden_states,
    lora_a_stacked,
    lora_b_stacked,
    topk_weights,
    sorted_token_ids,
    expert_ids,
    num_tokens_post_padded,
    token_lora_mapping,
    max_lora_rank,
    top_k_num,
    lora_ids,
    num_active_loras,
    adapter_enabled,
    block_size,
    add_inputs=True,
):
    """Direct call into fused_moe_lora with one-shot-routed defaults."""
    from vllm.lora.ops.triton_ops import fused_moe_lora as _op

    _op(
        output,
        hidden_states,
        lora_a_stacked,
        lora_b_stacked,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        token_lora_mapping,
        max_lora_rank,
        top_k_num,
        lora_ids,
        num_active_loras,
        adapter_enabled,
        block_size,
        32,
        64,
        1,
        4,
        3,
        1,
        block_size,
        32,
        64,
        1,
        4,
        3,
        1,
        False,
        False,
        0,
        add_inputs,
    )


@pytest.mark.parametrize(
    "trigger",
    ["sorted_lora_ids_neg", "naive_mapping_neg", "naive_all_disabled"],
)
@pytest.mark.parametrize("one_shot", [False, True], ids=["two_kernel", "one_shot"])
@pytest.mark.parametrize("device", DEVICES)
def test_fused_moe_lora_kernel_one_shot_early_exit(
    trigger, one_shot, device, monkeypatch
):
    """Both the one-shot and two-kernel paths must leave the residual
    byte-identical when every program must early-exit. Three trigger
    conditions are covered:

      - "sorted_lora_ids_neg":  sorted path, lora_ids all -1 (lora_id<0 check)
      - "naive_mapping_neg":    naive path, token_lora_mapping all -1
      - "naive_all_disabled":   naive path, adapter_enabled all 0
    """
    fast_calls = _record_fast_paths(monkeypatch)
    torch.set_default_device(device)
    set_random_seed(0)

    # Per-trigger shapes: naive_mapping_neg needs the naive dispatch gate
    # `num_tokens*top_k*8 <= num_experts*max_loras` to hold, hence the
    # larger E/max_loras and smaller num_tokens.
    if trigger == "naive_mapping_neg":
        num_tokens, top_k, E, max_loras, R = 8, 2, 64, 8, 16
        if one_shot:
            top_k, E, max_loras = 1, 256, 16
    elif trigger == "naive_all_disabled":
        num_tokens, top_k, E, max_loras, R = 32, 2, 8, 4, 32
    else:  # sorted_lora_ids_neg
        num_tokens, top_k, E, max_loras, R = 32, 2, 8, 4, 16
    if one_shot:
        num_tokens = 300
    K, N = 1024, 1024
    block_size, num_slices, dtype = 16, 2, torch.bfloat16

    (
        topk_ids,
        topk_weights,
        token_lora_mapping,
        lora_ids,
        lora_a_stacked,
        lora_b_stacked,
        hidden_states,
    ) = _build_one_shot_inputs(
        num_tokens, top_k, E, max_loras, R, K, N, num_slices, block_size, dtype
    )

    adapter_enabled = torch.ones(max_loras + 1, dtype=torch.int32)
    num_active_loras = torch.tensor([max_loras + 1], dtype=torch.int32, device="cpu")

    if trigger == "sorted_lora_ids_neg":
        lora_ids = torch.full((max_loras + 1,), -1, dtype=torch.int32)
        max_pad = topk_ids.numel() + E * (block_size - 1)
        max_pad = round_up(max_pad, block_size)
        max_blocks = CEILDIV(max_pad, block_size)
        sorted_token_ids = torch.zeros((max_loras, max_pad), dtype=torch.int32)
        expert_ids = torch.full((max_loras, max_blocks), -1, dtype=torch.int32)
        num_post = torch.zeros((max_loras,), dtype=torch.int32)
    else:
        sorted_token_ids = None
        expert_ids = topk_ids.reshape(-1).contiguous()
        num_post = None
        if trigger == "naive_mapping_neg":
            token_lora_mapping = torch.full((num_tokens,), -1, dtype=torch.int32)
            lora_ids = torch.full((max_loras + 1,), -1, dtype=torch.int32)
        else:  # naive_all_disabled
            adapter_enabled = torch.zeros(max_loras + 1, dtype=torch.int32)

    residual = torch.randn((num_tokens, top_k, N), dtype=dtype) * 0.1
    output = residual.clone()

    _call_one_shot(
        output,
        hidden_states,
        lora_a_stacked,
        lora_b_stacked,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_post,
        token_lora_mapping,
        R,
        top_k,
        lora_ids,
        num_active_loras,
        adapter_enabled,
        block_size,
    )
    assert bool(fast_calls) == one_shot, fast_calls
    torch.testing.assert_close(output, residual, atol=0, rtol=0)


@pytest.mark.parametrize("num_tokens", [8, 300], ids=["two_kernel", "one_shot"])
@pytest.mark.parametrize("device", DEVICES)
def test_fused_moe_lora_kernel_zero_grid_no_crash(num_tokens, device, monkeypatch):
    """num_active_loras=0 (or num_slices=0) would otherwise launch a grid
    with a zero dimension. Both paths must short-circuit before launch."""
    fast_calls = _record_fast_paths(monkeypatch)
    torch.set_default_device(device)
    set_random_seed(0)
    top_k, E, max_loras, R, K, N = 2, 8, 4, 16, 1024, 1024
    block_size, num_slices, dtype = 16, 2, torch.bfloat16

    (
        topk_ids,
        topk_weights,
        token_lora_mapping,
        lora_ids,
        lora_a_stacked,
        lora_b_stacked,
        hidden_states,
    ) = _build_one_shot_inputs(
        num_tokens,
        top_k,
        E,
        max_loras,
        R,
        K,
        N,
        num_slices,
        block_size,
        dtype,
    )
    adapter_enabled = torch.ones(max_loras + 1, dtype=torch.int32)
    num_active_loras = torch.tensor([0], dtype=torch.int32, device="cpu")
    residual = torch.randn((num_tokens, top_k, N), dtype=dtype) * 0.1
    output = residual.clone()

    # sorted path is the one that uses num_active_loras for grid axis 2
    max_pad = topk_ids.numel() + E * (block_size - 1)
    max_pad = round_up(max_pad, block_size)
    max_blocks = CEILDIV(max_pad, block_size)
    sorted_token_ids = torch.zeros((max_loras, max_pad), dtype=torch.int32)
    expert_ids = torch.full((max_loras, max_blocks), -1, dtype=torch.int32)
    num_post = torch.zeros((max_loras,), dtype=torch.int32)
    _call_one_shot(
        output,
        hidden_states,
        lora_a_stacked,
        lora_b_stacked,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_post,
        token_lora_mapping,
        R,
        top_k,
        lora_ids,
        num_active_loras,
        adapter_enabled,
        block_size,
    )
    assert bool(fast_calls) == (num_tokens > FUSED_MOE_LORA_TWO_KERNEL_MAX_TOKENS), (
        fast_calls
    )
    torch.testing.assert_close(output, residual, atol=0, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_fused_moe_lora_kernel_rejects_bad_block_size_m(device):
    """one-shot must surface a clear assertion when shrink_block_size_m is not
    a power of 2 / less than 16, instead of the cryptic Triton compile
    failure (`arange's range must be a power of 2`)."""
    torch.set_default_device(device)
    set_random_seed(0)
    num_tokens, top_k, E, max_loras, R, K, N = 300, 2, 8, 4, 16, 1024, 1024
    num_slices, dtype = 2, torch.bfloat16
    block_size = 24  # NOT a power of 2

    (
        topk_ids,
        topk_weights,
        token_lora_mapping,
        lora_ids,
        lora_a_stacked,
        lora_b_stacked,
        hidden_states,
    ) = _build_one_shot_inputs(
        num_tokens,
        top_k,
        E,
        max_loras,
        R,
        K,
        N,
        num_slices,
        16,
        dtype,
    )
    # Build sorted-mode metadata at block_size=16 so shapes are sane,
    # but pass block_size=24 to the op (the buggy combination).
    max_pad = topk_ids.numel() + E * (16 - 1)
    max_pad = round_up(max_pad, 16)
    max_blocks = CEILDIV(max_pad, 16)
    sorted_token_ids = torch.zeros((max_loras, max_pad), dtype=torch.int32)
    expert_ids = torch.full((max_loras, max_blocks), -1, dtype=torch.int32)
    num_post = torch.zeros((max_loras,), dtype=torch.int32)
    adapter_enabled = torch.ones(max_loras + 1, dtype=torch.int32)
    num_active_loras = torch.tensor([max_loras + 1], dtype=torch.int32, device="cpu")
    output = torch.zeros((num_tokens, top_k, N), dtype=dtype)

    with pytest.raises(AssertionError, match="shrink_block_size_m"):
        _call_one_shot(
            output,
            hidden_states,
            lora_a_stacked,
            lora_b_stacked,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_post,
            token_lora_mapping,
            R,
            top_k,
            lora_ids,
            num_active_loras,
            adapter_enabled,
            block_size,
        )


@pytest.mark.skipif(not current_platform.is_xpu(), reason="XPU native MoE")
@pytest.mark.parametrize("recipe", ["fp8", "block_fp8", "int4"])
@pytest.mark.parametrize("mapped_experts", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("activation_name", ["SILU", "SWIGLUOAI"])
@pytest.mark.parametrize("hidden", [256, 1024])
def test_xpu_quantized_moe_lora_reference(
    recipe, mapped_experts, dtype, packed, activation_name, hidden
):
    """LoRA must follow token routes, gate/up slices and router weights."""
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.config import LoRAConfig
    from vllm.lora.layers import LoRAMapping
    from vllm.lora.punica_wrapper.punica_xpu import PunicaWrapperXPU
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        fp8_w8a16_moe_quant_config,
        int4_w4a16_moe_quant_config,
    )
    from vllm.model_executor.layers.fused_moe.experts.lora_context import MoELoRAContext
    from vllm.model_executor.layers.fused_moe.experts.xpu_moe import (
        XPUExpertsBlockFp8,
        XPUExpertsFp8,
        XPUExpertsWNA16,
    )

    activation = MoEActivation[activation_name]
    interleaved = activation == MoEActivation.SWIGLUOAI
    block_fp8 = recipe == "block_fp8"
    torch.manual_seed(42)
    device = "xpu"
    tokens, experts, inter, rank = 4, 2, 128, 8

    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=dtype) * 0.05

    # Keep projection variance comparable across hidden sizes.
    x = rand(tokens, hidden) * (10 * (256 / hidden) ** 0.5)
    w1 = rand(experts, hidden, 2 * inter)
    w2 = rand(experts, inter, hidden)
    if interleaved:
        w1 = w1.unflatten(-1, (2, inter)).transpose(-1, -2).flatten(-2).contiguous()
    if recipe == "int4":

        def pack(w):
            q = (w.transpose(-1, -2) * 64).round().clamp(-8, 7).to(torch.int32)
            ref = (q.float() / 64).transpose(-1, -2)
            q = q + 8
            return (q[..., ::2] | (q[..., 1::2] << 4)).to(torch.uint8).contiguous(), ref

        w1, ref_w1 = pack(w1)
        w2, ref_w2 = pack(w2)
        s1 = torch.full(
            (experts, 2 * inter, hidden // 128), 1 / 64, device=device, dtype=dtype
        )
        s2 = torch.full((experts, hidden, 1), 1 / 64, device=device, dtype=dtype)
    else:
        w1, w2 = w1.to(torch.float8_e4m3fn), w2.to(torch.float8_e4m3fn)
        ref_w1, ref_w2 = w1.float(), w2.float()
        s1 = torch.ones(
            (experts, hidden // 128, 2) if block_fp8 else (experts,), device=device
        )
        s2 = torch.ones(
            (experts, 1, hidden // 128) if block_fp8 else (experts,), device=device
        )
    # Nonuniform scales expose expert/block-axis swaps in the native path.
    s1.mul_(torch.linspace(0.5, 1.5, s1.numel(), device=device).view_as(s1))
    s2.mul_(torch.linspace(1.5, 0.5, s2.numel(), device=device).view_as(s2))
    if recipe == "int4":
        ref_w1 *= (s1.float() * 64).transpose(-1, -2).repeat_interleave(128, 1)
        ref_w2 *= (s2.float() * 64).transpose(-1, -2).repeat_interleave(128, 1)
    elif block_fp8:
        ref_w1 *= s1.repeat_interleave(128, 1).repeat_interleave(128, 2)
        ref_w2 *= s2.repeat_interleave(128, 1).repeat_interleave(128, 2)
    else:
        ref_w1 *= s1[:, None, None]
        ref_w2 *= s2[:, None, None]
    if recipe != "int4":
        # The native MoE takes the loaded [E, N, K] layout; references use [E, K, N].
        w1, w2 = w1.transpose(-1, -2).contiguous(), w2.transpose(-1, -2).contiguous()
        if block_fp8:
            s1 = s1.transpose(-1, -2).contiguous()
            s2 = s2.transpose(-1, -2).contiguous()
    config = make_dummy_moe_config(
        num_experts=4 if mapped_experts else experts,
        num_local_experts=experts,
        experts_per_token=2,
        hidden_dim=hidden,
        intermediate_size=inter,
        in_dtype=dtype,
        activation=activation,
    )
    config.is_lora_enabled = True
    if mapped_experts:
        config.moe_parallel_config.ep_size = 2
    quant = fp8_w8a16_moe_quant_config(
        s1, s2, block_shape=[128, 128] if block_fp8 else None
    )
    cls = XPUExpertsBlockFp8 if block_fp8 else XPUExpertsFp8
    if recipe == "int4":
        quant = int4_w4a16_moe_quant_config(s1, s2, block_shape=[0, 128])
        cls = XPUExpertsWNA16
    assert cls.supports_lora()
    impl = cls(config, quant)
    wrapper = PunicaWrapperXPU(
        32, 8, device, lora_config=LoRAConfig(max_loras=2, max_lora_rank=8)
    )
    mapping = (1, 2, 0, 1)
    wrapper.update_metadata(
        LoRAMapping(mapping, mapping, is_prefill=True), [1, 2, None], 3, 128
    )
    a13 = (rand(2, experts, rank, hidden), rand(2, experts, rank, hidden))
    b13 = (rand(2, experts, inter, rank), rand(2, experts, inter, rank))
    if packed:
        a13 = (a13[0],)
        b13 = (torch.cat(b13, dim=-2),)
    a2, b2 = (rand(2, experts, rank, inter),), (rand(2, experts, hidden, rank),)
    ctx = MoELoRAContext(
        a13,
        b13,
        a2,
        b2,
        torch.ones(3, device=device, dtype=torch.int32),
        2,
        2,
        len(a13),
        False,
        0,
        1,
        experts,
        wrapper,
        False,
    )
    # Adapter contributions must exceed the comparison error budget.
    for tensor in (*a13, *b13, *a2, *b2):
        tensor.mul_(3)
    if packed and interleaved:
        b13[0].copy_(b13[0].unflatten(-2, (2, inter)).transpose(-3, -2).flatten(-3, -2))
    impl.set_lora_context(ctx)
    ids = torch.tensor([[1, 0], [0, 1], [1, 0], [0, 1]], device=device)
    expert_map = None
    if mapped_experts:
        expert_map = torch.tensor([1, 0, -1, -1], device=device, dtype=torch.int32)
        ids = torch.tensor([[1, 0], [0, -1], [2, 1], [-1, -1]], device=device)
    weights = torch.tensor(
        [[0.2, 0.8], [0.7, 0.3], [0.6, 0.4], [0.9, 0.1]], device=device
    )
    shape13, shape2, _ = impl.workspace_shapes(
        tokens, 2 * inter, hidden, 2, config.num_experts, experts, None, activation
    )
    workspace13 = torch.empty(shape13, device=device, dtype=dtype)
    workspace2 = torch.empty(shape2, device=device, dtype=dtype)
    output = torch.empty_like(x)
    # Bind and prepack in place as process_weights_after_loading() does;
    # apply() reuses this binding.
    impl.initialize_weights(w1, w2, 2, activation, expert_map)
    assert impl.fused_moe_impl is not None
    impl.fused_moe_impl.prepack_weights()
    impl.apply(
        output,
        x,
        w1,
        w2,
        weights,
        ids,
        activation,
        4 if mapped_experts else experts,
        expert_map,
        None,
        None,
        workspace13,
        workspace2,
        None,
        False,
    )
    graph = None
    if not packed:
        graph = torch.xpu.XPUGraph()
        with torch.xpu.graph(graph):
            impl.apply(
                output,
                x,
                w1,
                w2,
                weights,
                ids,
                activation,
                4 if mapped_experts else experts,
                expert_map,
                None,
                None,
                workspace13,
                workspace2,
                None,
                False,
            )
        x.mul_(0.75)
        weights.copy_(weights.flip(1))
        ids.copy_(ids.flip(1))
        graph.replay()

    def reference(with_w13=True, with_w2=True):
        result = torch.zeros_like(x, dtype=torch.float32)
        for t in range(tokens):
            for k in range(2):
                e = int(ids[t, k])
                if e < 0:
                    continue
                if expert_map is not None:
                    e = int(expert_map[e])
                if e < 0:
                    continue
                base13 = x[t].float() @ ref_w1[e]
                gate, up = (
                    (base13[::2], base13[1::2]) if interleaved else base13.chunk(2)
                )
                adapter = mapping[t] - 1
                if adapter >= 0 and with_w13:
                    for part, values in enumerate((gate, up)):
                        b = b13[0 if packed else part][adapter, e]
                        if packed:
                            b = b[part::2] if interleaved else b.chunk(2)[part]
                        values += (
                            x[t].float()
                            @ a13[0 if packed else part][adapter, e].float().T
                            @ b.float().T
                        )
                if interleaved:
                    gate = gate.clamp(max=7)
                    act = gate * torch.sigmoid(1.702 * gate) * (up.clamp(-7, 7) + 1)
                else:
                    act = torch.nn.functional.silu(gate) * up
                y = act @ ref_w2[e]
                if adapter >= 0 and with_w2:
                    y += act @ a2[0][adapter, e].float().T @ b2[0][adapter, e].float().T
                result[t] += weights[t, k] * y
        return result

    expected = reference()
    atol, rtol = (2e-3, 1e-2) if dtype == torch.float16 else (2e-2, 3e-2)
    torch.testing.assert_close(output.float(), expected, atol=atol, rtol=rtol)
    # Guard the oracle itself: neither omitted projection nor all-zero output
    # may fit inside the same error budget as a correct implementation.
    for wrong in (
        reference(False, True),
        reference(True, False),
        torch.zeros_like(expected),
    ):
        assert not torch.allclose(wrong, expected, atol=atol, rtol=rtol)

    # Zero deltas must preserve native routing/accumulation, especially in BF16.
    for b in (*b13, *b2):
        b.zero_()
    args = (
        x,
        w1,
        w2,
        weights,
        ids,
        activation,
        4 if mapped_experts else experts,
        expert_map,
        None,
        None,
        workspace13,
        workspace2,
        None,
        False,
    )
    impl.apply(output, *args)
    impl._lora_context = None
    native = torch.empty_like(output)
    impl.apply(native, *args)
    torch.testing.assert_close(output, native, atol=0, rtol=0)
    if graph is not None:
        graph.replay()
        torch.testing.assert_close(output, native, atol=0, rtol=0)


@pytest.mark.skipif(not current_platform.is_xpu(), reason="XPU native MoE")
def test_xpu_moe_lora_support_boundaries():
    """The LoRA mixin must not enable unsupported native quantization paths."""
    from vllm.model_executor.layers.fused_moe.experts.xpu_moe import (
        XPUExpertsBlockFp8,
        XPUExpertsFp8,
        XPUExpertsMxFp4,
        XPUExpertsMxFp8,
        XPUExpertsWNA16,
    )
    from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
        UnquantizedMoeBackend,
        backend_to_kernel_cls,
    )

    assert all(
        cls.supports_lora() for cls in backend_to_kernel_cls(UnquantizedMoeBackend.XPU)
    )
    assert XPUExpertsFp8.supports_lora()
    assert XPUExpertsBlockFp8.supports_lora()
    assert XPUExpertsWNA16.supports_lora()
    assert XPUExpertsMxFp4.supports_lora()
    # MXFP8 is not supported.
    assert not XPUExpertsMxFp8.supports_lora()


@pytest.mark.parametrize(
    "op_type,num_tokens,top_k,num_experts,max_loras,num_slices,k,n,rank,smem,expected",
    [
        (
            "fused_moe_lora_w13_shrink",
            1,
            4,
            128,
            1,
            2,
            6144,
            768,
            32,
            232448,
            {"BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 256, "SPLIT_K": 16},
        ),
        (
            "fused_moe_lora_w2_shrink",
            1,
            8,
            128,
            1,
            1,
            768,
            2048,
            32,
            232448,
            {"BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 64, "SPLIT_K": 8},
        ),
        (
            "fused_moe_lora_w13_shrink",
            256,
            4,
            128,
            1,
            2,
            6144,
            768,
            32,
            232448,
            {"BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 256, "SPLIT_K": 2},
        ),
        (
            "fused_moe_lora_w13_shrink",
            64,
            8,
            64,
            4,
            2,
            2048,
            1024,
            8,
            232448,
            {"BLOCK_SIZE_N": 16, "BLOCK_SIZE_K": 256, "SPLIT_K": 1},
        ),
        (
            "fused_moe_lora_w13_shrink",
            1,
            8,
            256,
            1,
            2,
            7168,
            256,
            64,
            65536,
            {"BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "SPLIT_K": 16},
        ),
        (
            "fused_moe_lora_w13_shrink",
            4,
            8,
            128,
            1,
            2,
            2048,
            768,
            256,
            232448,
            {"BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 256, "SPLIT_K": 1},
        ),
        (
            "fused_moe_lora_w13_expand",
            1,
            4,
            128,
            1,
            2,
            6144,
            768,
            32,
            232448,
            {"BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "SPLIT_K": 1},
        ),
        (
            "fused_moe_lora_w2_expand",
            64,
            4,
            128,
            1,
            1,
            768,
            6144,
            8,
            232448,
            {"BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 16, "SPLIT_K": 1},
        ),
    ],
    ids=[
        "w13-shrink-m1-split-to-fill-sms",
        "w2-shrink-m1-small-k-shrinks-block-k",
        "w13-shrink-m256-caps-k-loop",
        "w13-shrink-saturated-grid-no-split",
        "w13-shrink-small-smem-halves-block-k",
        "w13-shrink-rank256-tiles-rank",
        "w13-expand-m1-narrow-n-tiles",
        "w2-expand-m64-wide-n-tiles",
    ],
)
def test_fused_moe_lora_two_kernel_config(
    op_type,
    num_tokens,
    top_k,
    num_experts,
    max_loras,
    num_slices,
    k,
    n,
    rank,
    smem,
    expected,
    monkeypatch,
):
    from vllm.lora.ops.triton_ops import utils

    config = utils._fused_moe_lora_two_kernel_config(
        op_type,
        num_tokens,
        top_k,
        num_experts,
        max_loras,
        num_slices,
        k,
        n,
        rank,
        132,
        smem,
    )
    assert config["BLOCK_SIZE_M"] == 16
    assert {key: config[key] for key in expected} == expected

    monkeypatch.setattr(utils, "is_batch_invariant", True)
    utils._fused_moe_lora_two_kernel_config.cache_clear()
    invariant = utils._fused_moe_lora_two_kernel_config(
        op_type,
        num_tokens,
        top_k,
        num_experts,
        max_loras,
        num_slices,
        k,
        n,
        rank,
        132,
        smem,
    )
    utils._fused_moe_lora_two_kernel_config.cache_clear()
    assert invariant["SPLIT_K"] == 1


@pytest.mark.parametrize("num_tokens", [1, 64, 256, 257, 1024, 8192])
def test_moe_lora_default_config_block_size_m_matches(num_tokens):
    from vllm.lora.layers.utils import try_get_optimal_moe_lora_config

    configs = [
        try_get_optimal_moe_lora_config(
            f"fused_moe_lora_{kind}",
            num_experts=128,
            hidden_size=6144,
            moe_intermediate_size=768,
            rank=32,
            top_k=4,
            dtype=None,
            M=num_tokens,
            num_slices=2,
            max_loras=4,
        )
        for kind in ("w13_shrink", "w13_expand", "w2_shrink", "w2_expand")
    ]
    block_size_m = {config["BLOCK_SIZE_M"] for config in configs}
    # Above the two-kernel threshold, BLOCK_SIZE_M follows the tokens per
    # (lora, expert) bucket: 2 * 8192 * 4 // (128 * 4) = 128, capped at 64.
    assert block_size_m == {64 if num_tokens == 8192 else 16}


def test_moe_lora_config_batch_invariant_across_batch_sizes(monkeypatch):
    """MoE-LoRA config selection under BI must be independent of batch size M."""
    from vllm import envs
    from vllm.lora.layers.utils import try_get_optimal_moe_lora_config
    from vllm.lora.ops.triton_ops import utils

    # Prime the non-BI cache first to verify BI toggling does not serve stale entries.
    utils._fused_moe_lora_two_kernel_config.cache_clear()
    try_get_optimal_moe_lora_config(
        "fused_moe_lora_w2_shrink",
        num_experts=128,
        hidden_size=2048,
        moe_intermediate_size=768,
        rank=32,
        top_k=8,
        dtype=None,
        M=1,
        num_slices=1,
        max_loras=1,
    )

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)

    batch_sizes = (1, 2, 4, 16, 64, 256, 257, 512, 1024, 8192)
    shapes = [
        (128, 2048, 768, 8, 1),
        (128, 6144, 768, 4, 4),
    ]
    for num_experts, hidden_size, moe_intermediate_size, top_k, max_loras in shapes:
        configs_by_op = {}
        for kind, num_slices in (
            ("w13_shrink", 2),
            ("w13_expand", 2),
            ("w2_shrink", 1),
            ("w2_expand", 1),
        ):
            op_type = f"fused_moe_lora_{kind}"
            configs = [
                try_get_optimal_moe_lora_config(
                    op_type,
                    num_experts=num_experts,
                    hidden_size=hidden_size,
                    moe_intermediate_size=moe_intermediate_size,
                    rank=32,
                    top_k=top_k,
                    dtype=None,
                    M=m,
                    num_slices=num_slices,
                    max_loras=max_loras,
                )
                for m in batch_sizes
            ]
            assert all(cfg == configs[0] for cfg in configs), (
                f"{op_type} config varied across M={batch_sizes}: {configs}"
            )
            assert configs[0]["SPLIT_K"] == 1
            configs_by_op[kind] = configs[0]

        assert len({cfg["BLOCK_SIZE_M"] for cfg in configs_by_op.values()}) == 1


@pytest.mark.parametrize("op_prefix", ["w13", "w2"])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
def test_fused_moe_lora_batch_invariant_selected_config(
    monkeypatch, op_prefix, dtype, device
):
    """MoE-LoRA execution using selected configs must be bitwise BI across M."""
    from vllm import envs
    from vllm.lora.layers.utils import try_get_optimal_moe_lora_config
    from vllm.lora.ops.triton_ops.utils import _normalize_lora_config_keys

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    torch.set_default_device(device)
    set_random_seed(0)

    num_experts, top_k, hidden, moe_inter, rank, max_loras = 128, 8, 2048, 768, 32, 1
    is_w13 = op_prefix == "w13"
    num_slices = 2 if is_w13 else 1
    mul_routed_weight = not is_w13
    in_dim = hidden if is_w13 else moe_inter
    out_slice_dim = moe_inter if is_w13 else hidden

    batches = (1, 2, 4, 256, 257, 300)
    max_m = max(batches)
    topk_ids_full = torch.stack(
        [torch.randperm(num_experts)[:top_k] for _ in range(max_m)]
    ).to(torch.int32)
    topk_weights_full = torch.rand((max_m, top_k), dtype=torch.float32)
    topk_weights_full = topk_weights_full / topk_weights_full.sum(dim=1, keepdim=True)
    token_lora_full = torch.zeros(max_m, dtype=torch.int32)
    lora_ids = torch.tensor([0, -1], dtype=torch.int32)
    adapter_enabled = torch.ones(max_loras + 1, dtype=torch.int32)
    num_active_loras = torch.tensor([1], dtype=torch.int32, device="cpu")

    if is_w13:
        x_full = torch.randn((max_m, in_dim), dtype=dtype) * 0.1
        # Large cancelling terms expose non-deterministic SPLIT_K atomic_add.
        x_full[:, 0] = 2**-13
        x_full[:, 64] = 16384.0
        x_full[:, 96] = -16384.0
    else:
        x_full = torch.randn((max_m, top_k, in_dim), dtype=dtype) * 0.1
        x_full[:, :, 0] = 2**-13
        x_full[:, :, 64] = 16384.0
        x_full[:, :, 96] = -16384.0

    lora_a = [
        torch.ones((max_loras, num_experts, rank, in_dim), dtype=dtype) * 0.5
        for _ in range(num_slices)
    ]
    lora_b = [
        torch.randn((max_loras, num_experts, out_slice_dim, rank), dtype=dtype) * 0.1
        for _ in range(num_slices)
    ]
    residual_full = (
        torch.randn((max_m, top_k, num_slices * out_slice_dim), dtype=dtype) * 0.1
    )

    ref_out = None
    ref_cfgs = None
    for m in batches:
        shrink_cfg = _normalize_lora_config_keys(
            try_get_optimal_moe_lora_config(
                f"fused_moe_lora_{op_prefix}_shrink",
                num_experts=num_experts,
                hidden_size=hidden,
                moe_intermediate_size=moe_inter,
                rank=rank,
                top_k=top_k,
                dtype=None,
                M=m,
                num_slices=num_slices,
                max_loras=max_loras,
            )
        )
        expand_cfg = _normalize_lora_config_keys(
            try_get_optimal_moe_lora_config(
                f"fused_moe_lora_{op_prefix}_expand",
                num_experts=num_experts,
                hidden_size=hidden,
                moe_intermediate_size=moe_inter,
                rank=rank,
                top_k=top_k,
                dtype=None,
                M=m,
                num_slices=num_slices,
                max_loras=max_loras,
            )
        )
        assert shrink_cfg.get("SPLIT_K", 1) == 1
        if ref_cfgs is None:
            ref_cfgs = (shrink_cfg, expand_cfg)
        else:
            assert (shrink_cfg, expand_cfg) == ref_cfgs

        bm = int(shrink_cfg["BLOCK_SIZE_M"])
        topk_ids = topk_ids_full[:m].contiguous()
        topk_weights = topk_weights_full[:m].contiguous()
        token_lora = token_lora_full[:m].contiguous()
        x = x_full[:m].contiguous() if is_w13 else x_full[:m].reshape(m * top_k, in_dim)
        out = residual_full[:m].clone()

        naive = m * top_k * 8 <= num_experts * max_loras
        if naive:
            sorted_token_ids = None
            expert_ids = topk_ids.reshape(-1)
            num_tokens_post_padded = None
        else:
            max_num_tokens_padded = round_up(
                topk_ids.numel() + num_experts * (bm - 1), bm
            )
            max_num_m_blocks = CEILDIV(max_num_tokens_padded, bm)
            sorted_token_ids = torch.empty(
                (max_loras * max_num_tokens_padded,), dtype=torch.int32
            )
            expert_ids = torch.empty((max_loras * max_num_m_blocks,), dtype=torch.int32)
            num_tokens_post_padded = torch.empty((max_loras,), dtype=torch.int32)
            ops.moe_lora_align_block_size(
                topk_ids,
                token_lora,
                num_experts,
                bm,
                max_loras,
                max_num_tokens_padded,
                max_num_m_blocks,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                adapter_enabled,
                lora_ids,
                None,
            )
            sorted_token_ids = sorted_token_ids.view(max_loras, -1)
            expert_ids = expert_ids.view(max_loras, -1)

        fused_moe_lora(
            out,
            x,
            lora_a,
            lora_b,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            token_lora,
            rank,
            top_k,
            lora_ids,
            num_active_loras,
            adapter_enabled,
            shrink_cfg["BLOCK_SIZE_M"],
            shrink_cfg["BLOCK_SIZE_N"],
            shrink_cfg["BLOCK_SIZE_K"],
            shrink_cfg["GROUP_SIZE_M"],
            shrink_cfg.get("NUM_WARPS", 4),
            shrink_cfg.get("NUM_STAGES", 3),
            shrink_cfg.get("SPLIT_K", 1),
            expand_cfg["BLOCK_SIZE_M"],
            expand_cfg["BLOCK_SIZE_N"],
            expand_cfg["BLOCK_SIZE_K"],
            expand_cfg["GROUP_SIZE_M"],
            expand_cfg.get("NUM_WARPS", 4),
            expand_cfg.get("NUM_STAGES", 3),
            expand_cfg.get("SPLIT_K", 1),
            mul_routed_weight=mul_routed_weight,
            add_inputs=True,
        )
        if ref_out is None:
            ref_out = out[0].clone()
        else:
            torch.testing.assert_close(out[0], ref_out, atol=0, rtol=0)
            assert torch.equal(out[0].view(torch.int16), ref_out.view(torch.int16))
