# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from threading import Lock

import pytest
import torch

import vllm.lora.ops.torch_ops as torch_ops
import vllm.lora.ops.triton_ops as triton_ops
from vllm.distributed import cleanup_dist_env_and_memory
from vllm.lora.ops.triton_ops import LoRAKernelMeta
from vllm.lora.ops.triton_ops.utils import _LORA_A_PTR_DICT, _LORA_B_PTR_DICT
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

from .utils import PunicaTensors, assert_close, generate_data_for_nslices

DEVICE_TYPE = current_platform.device_type

# On XPU, oneDNN/oneMKL can return wrong results for these reference matmuls
# after many Triton kernel launches, so the reference stays on CPU there.
_REF_ON_CPU = current_platform.is_xpu()


def _to_ref_device(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.cpu() if _REF_ON_CPU else tensor


@pytest.fixture(autouse=True)
def reset_device(reset_default_device):
    pass


@pytest.fixture(autouse=True)
def cleanup_fixture():
    """Override conftest's cleanup_fixture— not needed for punica tests."""
    yield


@pytest.fixture(autouse=True, scope="module")
def cleanup_after_module():
    """Release this module's cached GPU memory before later engine tests."""
    yield
    cleanup_dist_env_and_memory()


@pytest.fixture(autouse=True)
def dynamo_reset():
    """Override conftest's dynamo_reset — not needed for punica tests."""
    yield


def _bgmv_shrink(
    inputs, lora_weight, output, seq_len_tensor, lora_indices, scaling=1.0
):
    """Memory-efficient shrink reference: per-LoRA matmul loop.
    output[mask] = scaling * inputs[mask] @ weight.T"""
    exploded = torch.repeat_interleave(lora_indices, seq_len_tensor)
    for lid in exploded.unique():
        if lid < 0:
            continue
        mask = exploded == lid
        inp = inputs[mask].to(output.dtype)
        w = lora_weight[lid].to(output.dtype)
        output[mask] = scaling * (inp @ w.T)


def _bgmv_expand(
    inputs,
    lora_weight,
    output,
    seq_len_tensor,
    lora_indices,
    offset=0,
    add_inputs=False,
):
    """Memory-efficient expand reference: per-LoRA matmul loop.
    output[mask, offset:offset+n] (+)= inputs[mask] @ weight.T"""
    exploded = torch.repeat_interleave(lora_indices, seq_len_tensor)
    for lid in exploded.unique():
        if lid < 0:
            continue
        mask = exploded == lid
        inp = inputs[mask].to(output.dtype)
        w = lora_weight[lid].to(output.dtype)
        n = w.shape[0]
        result = inp @ w.T
        if add_inputs:
            output[mask, offset : offset + n] += result
        else:
            output[mask, offset : offset + n] = result


# Utility shrink and expand operations used as reference implementations.
def sgmv_shrink_for_nslices(
    nslices: int,
    inputs_tensor: torch.Tensor,
    lora_weights_lst: list[torch.Tensor],
    out_tensor: torch.Tensor,
    b_seq_start_loc: torch.Tensor,
    seq_len_tensor: torch.Tensor,
    prompt_lora_mapping: torch.Tensor,
    batches: int,
    max_seq_length: int,
    num_tokens: int,
    scaling: float,
):
    """Reference for sgmv_shrink using per-LoRA matmul loop."""
    inputs = _to_ref_device(inputs_tensor)
    seq_len = _to_ref_device(seq_len_tensor)
    mapping = _to_ref_device(prompt_lora_mapping)
    out = _to_ref_device(out_tensor)
    for index in range(nslices):
        _bgmv_shrink(
            inputs,
            _to_ref_device(lora_weights_lst[index]),
            out[index],
            seq_len,
            mapping,
            scaling=scaling,
        )
    if _REF_ON_CPU:
        out_tensor.copy_(out)


def sgmv_expand_for_nslices(
    nslices: int,
    hidden_size: int,
    inputs_tensor: torch.Tensor,
    lora_weights_lst: list[torch.Tensor],
    out_tensor: torch.Tensor,
    b_seq_start_loc: torch.Tensor,
    seq_len_tensor: torch.Tensor,
    prompt_lora_mapping: torch.Tensor,
    batches: int,
    max_seq_length: int,
    num_tokens: int,
    add_inputs: bool,
) -> None:
    """Reference for sgmv_expand using per-LoRA matmul loop."""
    seq_len = _to_ref_device(seq_len_tensor)
    mapping = _to_ref_device(prompt_lora_mapping)
    out = _to_ref_device(out_tensor)
    for index in range(nslices):
        _bgmv_expand(
            _to_ref_device(inputs_tensor[index]),
            _to_ref_device(lora_weights_lst[index]),
            out,
            seq_len,
            mapping,
            offset=hidden_size * index,
            add_inputs=add_inputs,
        )
    if _REF_ON_CPU:
        out_tensor.copy_(out)


_dict_lock = Lock()


def check_lora_shrink_kernel(
    batches: int,
    num_loras: int,
    rank: int,
    hidden_size: int,
    nslices: int,
    dtype: torch.dtype,
    device: str,
    seq_length: int,
    scaling: float,
):
    """Compare outputs of torch_ops.sgmv_shrink and triton_ops.lora_shrink
    kernels.
    """
    data: PunicaTensors = generate_data_for_nslices(
        batches,
        hidden_size,
        num_loras,
        rank,
        seq_length,
        nslices,
        dtype,
        "shrink",
        device,
    )
    max_seq_length, token_nums = data.meta()

    # Setup metadata information for SGMV and reference kernels
    sgmv_meta_args = (
        data.b_seq_start_loc,
        data.seq_len_tensor,
        data.prompt_lora_mapping,
        batches,
        max_seq_length,
        token_nums,
    )

    # Setup metadata information for the LoRA kernel.
    lora_meta = LoRAKernelMeta.make(
        max_loras=num_loras,
        max_num_tokens=token_nums,
        device=DEVICE_TYPE,
    )
    lora_meta.prepare_tensors(data.token_lora_mapping)

    ref_out_tensor = data.ref_out_tensor
    out_tensor = data.our_out_tensor.clone()

    # Preventing cache error pointer.
    with _dict_lock:
        # lora_shrink kernel
        _LORA_A_PTR_DICT.clear()
        triton_ops.lora_shrink(
            data.inputs_tensor,
            data.lora_weights,
            out_tensor,
            *lora_meta.meta_args(token_nums=token_nums, specialize_active_lora=False),
            scaling,
        )

    # Reference
    sgmv_shrink_for_nslices(
        nslices,
        data.inputs_tensor,
        data.lora_weights,
        ref_out_tensor,
        *sgmv_meta_args,
        scaling,
    )

    assert_close(out_tensor, ref_out_tensor)


def check_lora_expand_kernel(
    batches: int,
    num_loras: int,
    rank: int,
    hidden_size: int,
    nslices: int,
    dtype: torch.dtype,
    device: str,
    seq_length: int,
    add_inputs: bool,
):
    """Compare outputs of torch_ops.sgmv_expand and triton_ops.lora_expand
    kernels.
    """
    data: PunicaTensors = generate_data_for_nslices(
        batches,
        hidden_size,
        num_loras,
        rank,
        seq_length,
        nslices,
        dtype,
        "expand",
        device,
    )

    max_seq_length, token_nums = data.meta()

    # Setup metadata information for SGMV and reference kernels
    sgmv_meta_args = (
        data.b_seq_start_loc,
        data.seq_len_tensor,
        data.prompt_lora_mapping,
        batches,
        max_seq_length,
        token_nums,
    )

    # Setup metadata information for the LoRA kernel.
    lora_meta = LoRAKernelMeta.make(
        max_loras=num_loras,
        max_num_tokens=token_nums,
        device=DEVICE_TYPE,
    )
    lora_meta.prepare_tensors(data.token_lora_mapping)

    # Setup output tensors
    ref_out_tensor = data.ref_out_tensor
    out_tensor = data.our_out_tensor.clone()

    with _dict_lock:
        # lora_expand kernel
        _LORA_B_PTR_DICT.clear()
        triton_ops.lora_expand(
            data.inputs_tensor,
            data.lora_weights,
            out_tensor,
            *lora_meta.meta_args(token_nums=token_nums, specialize_active_lora=False),
            offset_start=0,
            add_inputs=add_inputs,
        )

    # Reference
    sgmv_expand_for_nslices(
        nslices,
        hidden_size,
        data.inputs_tensor,
        data.lora_weights,
        ref_out_tensor,
        *sgmv_meta_args,
        add_inputs=add_inputs,
    )

    assert_close(out_tensor, ref_out_tensor)


# Tests
# We test the punica kernels along 2 verticals mainly.
# 1. Variations in hidden_dim size
# 2. Variations in all other parameters like (batch_size, max_rank, num_loras
#  etc.)

# We have collected the hidden_sizes included in the LoRA models
# currently supported by vLLM. It tests whether the corresponding Triton
# kernel can run normally when tensor parallelism is set to
# [1, 2, 4, 8, 16, 32, 64].
HIDDEN_SIZES = [
    128,
    256,
    512,
    896,
    1024,
    1152,
    1216,
    1280,
    1536,
    1664,
    2048,
    2240,
    2304,
    2368,
    2432,
    2560,
    2752,
    3072,
    3328,
    3456,
    3584,
    3712,
    4096,
    4480,
    4608,
    4736,
    4864,
    5120,
    5504,
    5632,
    5888,
    6144,
    6400,
    6848,
    6912,
    7168,
    7424,
    8192,
    8960,
    9216,
    9472,
    10240,
    11008,
    11264,
    13824,
    14336,
    14784,
    14848,
    15360,
    18944,
    22016,
    22528,
    24576,
    27392,
    27648,
    29568,
    29696,
    32000,
    32256,
    32512,
    32768,
    33024,
    36864,
    43264,
    49152,
    49408,
    60544,
    60672,
    64000,
    64256,
    102400,
    102656,
    128000,
    128256,
]
# The size of TP
divisibility = [1, 2, 8, 16, 64]

all_hidden_size = []
for div in divisibility:
    for hidden_size in HIDDEN_SIZES:
        all_hidden_size.append(hidden_size // div)

HIDDEN_SIZES = list(set(all_hidden_size))

# Test params that focuses on hidden_size variation.
hs_test_params = {
    "hidden_sizes": HIDDEN_SIZES,
    "batches": [4],
    "num_loras": [4],
    "max_ranks": [32],
}

# General tests params that tests for variations in all dimensions
# except hidden_size.
test_params = {
    "hidden_sizes": [2049],
    "batches": [1, 4, 16, 32],
    "num_loras": [1, 8, 32, 128],
    "max_ranks": [1, 4, 8, 16, 32, 64, 128, 256],
}

DTYPES = [torch.float16, torch.bfloat16]
DEVICES = [f"{DEVICE_TYPE}:{0}"]
SEED = [0]


@pytest.mark.parametrize("batches", test_params["batches"])
@pytest.mark.parametrize("num_loras", test_params["num_loras"])
@pytest.mark.parametrize("rank", test_params["max_ranks"])
@pytest.mark.parametrize("hidden_size", test_params["hidden_sizes"])
@pytest.mark.parametrize("nslices", [1, 2, 3])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", SEED)
@pytest.mark.parametrize("op_type", ["shrink", "expand"])
def test_kernels(
    batches: int,
    num_loras: int,
    rank: int,
    hidden_size: int,
    nslices: int,
    dtype: torch.dtype,
    device: str,
    seed: int,
    op_type: str,
):
    """Tests LoRA kernels."""
    torch.set_default_device(device)
    torch.accelerator.set_device_index(device)
    set_random_seed(seed)

    if op_type == "shrink":
        check_lora_shrink_kernel(
            batches=batches,
            num_loras=num_loras,
            rank=rank,
            hidden_size=hidden_size,
            nslices=nslices,
            dtype=dtype,
            device=device,
            seq_length=128,
            scaling=0.5,
        )
    else:
        check_lora_expand_kernel(
            batches=batches,
            num_loras=num_loras,
            rank=rank,
            hidden_size=hidden_size,
            nslices=nslices,
            dtype=dtype,
            device=device,
            seq_length=128,
            add_inputs=True,
        )


@pytest.mark.parametrize("batches", hs_test_params["batches"])
@pytest.mark.parametrize("num_loras", hs_test_params["num_loras"])
@pytest.mark.parametrize("rank", hs_test_params["max_ranks"])
@pytest.mark.parametrize("hidden_size", hs_test_params["hidden_sizes"])
@pytest.mark.parametrize("nslices", [1, 2, 3])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", SEED)
@pytest.mark.parametrize("op_type", ["shrink", "expand"])
def test_kernels_hidden_size(
    batches: int,
    num_loras: int,
    rank: int,
    hidden_size: int,
    nslices: int,
    dtype: torch.dtype,
    device: str,
    seed: int,
    op_type: str,
):
    """Tests SGMV and LoRA kernels."""
    torch.set_default_device(device)
    torch.accelerator.set_device_index(device)
    set_random_seed(seed)

    if op_type == "shrink":
        check_lora_shrink_kernel(
            batches=batches,
            num_loras=num_loras,
            rank=rank,
            hidden_size=hidden_size,
            nslices=nslices,
            dtype=dtype,
            device=device,
            seq_length=128,
            scaling=0.5,
        )
    else:
        check_lora_expand_kernel(
            batches=batches,
            num_loras=num_loras,
            rank=rank,
            hidden_size=hidden_size,
            nslices=nslices,
            dtype=dtype,
            device=device,
            seq_length=128,
            add_inputs=True,
        )


@pytest.mark.parametrize("device", DEVICES)
def test_add_lora_fused_moe_early_exit(device):
    """Ensures add_lora_fused_moe does not invoke the LoRA kernel or
    modify the output tensor when no_lora_flag_cpu is True
    """
    from types import SimpleNamespace

    from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU

    torch.set_default_device(device)
    torch.accelerator.set_device_index(device)

    max_loras, num_tokens = 4, 16
    num_experts, top_k, max_lora_rank = 8, 2, 16
    K, N = 256, 128

    # build PunicaWrapperGPU with minimal lora_config mock
    lora_config = SimpleNamespace(
        max_loras=max_loras,
        specialize_active_lora=False,
    )
    wrapper = PunicaWrapperGPU(
        max_num_batched_tokens=num_tokens,
        max_batches=num_tokens,
        device=device,
        lora_config=lora_config,
    )

    # simulate a prior LoRA batch so the internal mapping is
    # populated with stale LoRA IDs
    lora_mapping = torch.zeros(
        num_tokens,
        dtype=torch.int32,
        device=device,
    )
    lora_mapping[:8] = 1
    lora_mapping[8:] = 2
    wrapper.token_mapping_meta.prepare_tensors(lora_mapping)

    # simulate a base-model batch (all -1)
    base_mapping = torch.full(
        (num_tokens,),
        -1,
        dtype=torch.int32,
        device=device,
    )
    wrapper.token_mapping_meta.prepare_tensors(base_mapping)

    assert wrapper.token_mapping_meta.no_lora_flag_cpu[0].item() is True

    # dummy tensors for add_lora_fused_moe
    y = torch.rand(num_tokens, top_k, N, dtype=torch.bfloat16, device=device)
    y_snapshot = y.clone()
    x = torch.rand(num_tokens, K, dtype=torch.bfloat16, device=device)

    lora_a_stacked = (
        torch.rand(
            max_loras,
            num_experts,
            max_lora_rank,
            K,
            dtype=torch.bfloat16,
            device=device,
        ),
    )
    lora_b_stacked = (
        torch.rand(
            max_loras,
            num_experts,
            N,
            max_lora_rank,
            dtype=torch.bfloat16,
            device=device,
        ),
    )
    topk_weights = torch.ones(
        num_tokens,
        top_k,
        dtype=torch.float32,
        device=device,
    )
    adapter_enabled = torch.ones(
        max_loras + 1,
        dtype=torch.int32,
        device=device,
    )
    shrink_config = expand_config = {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 32,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 1,
        "NUM_WARPS": 4,
        "NUM_STAGES": 3,
        "SPLIT_K": 1,
    }

    # call add_lora_fused_moe - the early exit should prevent any
    # modification to the output
    kwargs = dict(
        y=y,
        x=x,
        lora_a_stacked=lora_a_stacked,
        lora_b_stacked=lora_b_stacked,
        topk_weights=topk_weights,
        sorted_token_ids=None,
        expert_ids=torch.zeros(
            num_tokens * top_k,
            dtype=torch.int32,
            device=device,
        ),
        num_tokens_post_padded=None,
        max_lora_rank=max_lora_rank,
        top_k_num=top_k,
        shrink_config=shrink_config,
        expand_config=expand_config,
        adapter_enabled=adapter_enabled,
    )
    wrapper.add_lora_fused_moe(**kwargs)

    assert torch.equal(y, y_snapshot), (
        "add_lora_fused_moe modified output tensor despite no_lora_flag_cpu=True"
    )

    # Other DP ranks get this rank's mapping, and send theirs which can use LoRA.
    assert (wrapper.token_mapping_meta.token_lora_mapping == -1).all()
    wrapper.add_lora_fused_moe(**kwargs, token_lora_mapping=lora_mapping)
    assert not torch.equal(y, y_snapshot)


def test_torch_ops_bgmv_skips_no_lora_tokens():
    """The CPU torch bgmv ops must apply no delta to tokens with index -1.

    `token_lora_indices` uses -1 to mark "no LoRA" (PunicaWrapperBase); the
    triton kernels early-exit on `lora_id == -1`. The torch reference indexed
    `lora_weights[-1]` instead, applying the last stacked adapter to
    base-model tokens in a mixed batch. Fixing bgmv also fixes sgmv, which
    delegates to it.
    """
    torch.manual_seed(0)
    num_loras, in_dim, rank, out_dim = 2, 8, 4, 6
    # token 0 uses LoRA 0; token 1 is a base-model token (no LoRA).
    lora_indices = torch.tensor([0, -1], dtype=torch.long)

    # shrink: [T, in] x [L, rank, in] -> [T, rank]
    x = torch.randn(2, in_dim)
    a = torch.randn(num_loras, rank, in_dim)
    y = torch.zeros(2, rank)
    torch_ops.bgmv_shrink(x, a, y, lora_indices, scaling=1.0)
    assert torch.count_nonzero(y[1]) == 0
    torch.testing.assert_close(y[0], x[0] @ a[0].T)

    # expand (add): [T, rank] x [L, out, rank] -> [T, out]
    xe = torch.randn(2, rank)
    b = torch.randn(num_loras, out_dim, rank)
    ye = torch.zeros(2, out_dim)
    torch_ops.bgmv_expand(xe, b, ye, lora_indices, add_inputs=True)
    assert torch.count_nonzero(ye[1]) == 0
    torch.testing.assert_close(ye[0], xe[0] @ b[0].T)

    # expand (overwrite): the no-LoRA row keeps its prior value, as the
    # triton kernel leaves it untouched rather than writing zeros.
    ye = torch.full((2, out_dim), 5.0)
    torch_ops.bgmv_expand(xe, b, ye, lora_indices, add_inputs=False)
    assert torch.equal(ye[1], torch.full((out_dim,), 5.0))
    torch.testing.assert_close(ye[0], xe[0] @ b[0].T)

    # expand_slice (add into a column slice): [T, rank] x [L, slice, rank]
    offset = 3
    ys = torch.zeros(2, out_dim + offset)
    torch_ops.bgmv_expand_slice(
        xe, b, ys, lora_indices, offset, out_dim, add_inputs=True
    )
    assert torch.count_nonzero(ys[1]) == 0
    torch.testing.assert_close(ys[0, offset : offset + out_dim], xe[0] @ b[0].T)

    ys = torch.full((2, out_dim + offset), 5.0)
    torch_ops.bgmv_expand_slice(
        xe, b, ys, lora_indices, offset, out_dim, add_inputs=False
    )
    assert torch.equal(ys[1], torch.full((out_dim + offset,), 5.0))
    torch.testing.assert_close(ys[0, offset : offset + out_dim], xe[0] @ b[0].T)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("add_inputs", [True, False])
@pytest.mark.parametrize("nslices", [1, 3])
@pytest.mark.parametrize("per_slice_ranks", [False, True])
@pytest.mark.parametrize("num_tokens", [33, 144])
@pytest.mark.parametrize("device", DEVICES)
def test_lora_shrink_expand_per_adapter_ranks(
    dtype: torch.dtype,
    add_inputs: bool,
    nslices: int,
    per_slice_ranks: bool,
    num_tokens: int,
    device: str,
):
    """Verify per-adapter / per-slice lora_ranks early-exit matches full padded
    execution across both decode (M < 128) and prefill (M >= 128) paths and
    never touches elements past each adapter's effective rank.
    """
    torch.set_default_device(device)
    torch.accelerator.set_device_index(device)
    set_random_seed(0)

    max_loras = 8
    max_rank = 128
    hidden_size = 512
    out_slices = (256,) if nslices == 1 else (256, 128, 128)

    if per_slice_ranks:
        base_rows = [
            [0, 1, 7, 8, 17, 32, 48, 128],
            [8, 0, 16, 31, 0, 64, 96, 128],
            [16, 4, 0, 33, 64, 1, 128, 8],
        ]
        lora_ranks = torch.tensor(base_rows[:nslices], dtype=torch.int32, device=device)
    else:
        lora_ranks = torch.tensor(
            [0, 1, 7, 8, 17, 32, 48, 128], dtype=torch.int32, device=device
        )

    x = torch.randn((num_tokens, hidden_size), dtype=dtype, device=device) * 0.2
    lora_a_clean = [
        torch.zeros((max_loras, 1, max_rank, hidden_size), dtype=dtype, device=device)
        for _ in range(nslices)
    ]
    lora_b_clean = [
        torch.zeros((max_loras, 1, out_s, max_rank), dtype=dtype, device=device)
        for out_s in out_slices
    ]
    for s in range(nslices):
        for lid in range(max_loras):
            r_eff = int(
                lora_ranks[s, lid].item()
                if lora_ranks.ndim == 2
                else lora_ranks[lid].item()
            )
            if r_eff > 0:
                lora_a_clean[s][lid, 0, :r_eff, :].normal_(0, 0.05)
                lora_b_clean[s][lid, 0, :, :r_eff].normal_(0, 0.05)

    # Poison padded tails with NaN to prove early-exit never reads/writes them.
    lora_a_poisoned = [w.clone() for w in lora_a_clean]
    lora_b_poisoned = [w.clone() for w in lora_b_clean]
    for s in range(nslices):
        for lid in range(max_loras):
            r_eff = int(
                lora_ranks[s, lid].item()
                if lora_ranks.ndim == 2
                else lora_ranks[lid].item()
            )
            if r_eff < max_rank:
                lora_a_poisoned[s][lid, 0, r_eff:, :].fill_(float("nan"))
                lora_b_poisoned[s][lid, 0, :, r_eff:].fill_(float("nan"))

    # Mix no-LoRA (-1) tokens with every adapter slot.
    mapping = torch.tensor(
        [
            -1 if i % (max_loras + 1) == 0 else (i % (max_loras + 1)) - 1
            for i in range(num_tokens)
        ],
        dtype=torch.int32,
        device=device,
    )
    meta = LoRAKernelMeta.make(
        max_loras=max_loras, max_num_tokens=num_tokens, device=device
    )
    meta.prepare_tensors(mapping)
    meta_args = meta.meta_args(token_nums=num_tokens, specialize_active_lora=False)

    buf_base = torch.empty((nslices, num_tokens, max_rank), dtype=torch.float32)
    buf_opt = torch.empty((nslices, num_tokens, max_rank), dtype=torch.float32)
    y_init = torch.randn((num_tokens, sum(out_slices)), dtype=dtype) * 0.3
    y_base = y_init.clone()
    y_opt = y_init.clone()

    with _dict_lock:
        _LORA_A_PTR_DICT.clear()
        _LORA_B_PTR_DICT.clear()
        triton_ops.lora_shrink(x, lora_a_clean, buf_base, *meta_args, 0.5)
        triton_ops.lora_expand(
            buf_base,
            lora_b_clean,
            y_base,
            *meta_args,
            offset_start=0,
            add_inputs=add_inputs,
        )

        _LORA_A_PTR_DICT.clear()
        _LORA_B_PTR_DICT.clear()
        triton_ops.lora_shrink(
            x, lora_a_poisoned, buf_opt, *meta_args, 0.5, lora_ranks=lora_ranks
        )
        assert not torch.isnan(buf_opt).any()
        for s in range(nslices):
            for lid in range(max_loras):
                r_eff = int(
                    lora_ranks[s, lid].item()
                    if lora_ranks.ndim == 2
                    else lora_ranks[lid].item()
                )
                tmask = mapping == lid
                if tmask.any() and r_eff < max_rank:
                    assert (buf_opt[s, tmask, r_eff:] == 0).all()
        assert_close(buf_opt, buf_base)

        # Also poison intermediate shrink buffer tails before expand.
        buf_poisoned = buf_opt.clone()
        for s in range(nslices):
            for lid in range(max_loras):
                r_eff = int(
                    lora_ranks[s, lid].item()
                    if lora_ranks.ndim == 2
                    else lora_ranks[lid].item()
                )
                tmask = mapping == lid
                if tmask.any() and r_eff < max_rank:
                    buf_poisoned[s, tmask, r_eff:] = float("nan")

        triton_ops.lora_expand(
            buf_poisoned,
            lora_b_poisoned,
            y_opt,
            *meta_args,
            offset_start=0,
            add_inputs=add_inputs,
            lora_ranks=lora_ranks,
        )
        assert not torch.isnan(y_opt).any()
        assert_close(y_opt, y_base)


@pytest.mark.parametrize("add_inputs", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_lora_expand_decode_mixed_ranks(add_inputs: bool, device: str):
    """Exercise full K tiles and partial tails in one decode launch."""
    torch.accelerator.set_device_index(device)
    set_random_seed(0)

    max_lora_rank, hidden_size = 256, 128
    ranks = torch.tensor(
        [256, 64, 128, 40, 100, 8, 0], dtype=torch.int32, device=device
    )
    num_tokens = ranks.numel()
    inputs = torch.randint(0, 2, (1, num_tokens, max_lora_rank), device=device).float()
    weights = torch.randint(
        0, 2, (num_tokens, 1, hidden_size, max_lora_rank), device=device
    ).half()

    tail = torch.arange(max_lora_rank, device=device) >= ranks[:, None]
    products = inputs[0, :, None, :] * weights[:, 0]
    expected = products.masked_fill(tail[:, None, :], 0).sum(dim=-1).half()
    output = torch.full_like(expected, 3)
    if add_inputs:
        expected += output
    inputs.masked_fill_(tail, float("nan"))
    weights.masked_fill_(tail[:, None, None, :], float("nan"))

    mapping = torch.arange(num_tokens, dtype=torch.int32, device=device)
    meta = LoRAKernelMeta.make(num_tokens, num_tokens, device)
    meta.prepare_tensors(mapping)
    with _dict_lock:
        _LORA_B_PTR_DICT.clear()
        triton_ops.lora_expand(
            inputs,
            [weights],
            output,
            *meta.meta_args(num_tokens, specialize_active_lora=False),
            add_inputs=add_inputs,
            lora_ranks=ranks,
        )

    torch.testing.assert_close(output, expected, atol=0, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_lora_shrink_batch_invariant_per_adapter_ranks(
    monkeypatch: pytest.MonkeyPatch, device: str
):
    """Batch-invariant shrink + reduce must remain bitwise exact with
    per-adapter lora_ranks and never read/write padded rank tails.
    """
    import vllm.lora.ops.triton_ops.utils as lora_utils

    torch.set_default_device(device)
    torch.accelerator.set_device_index(device)
    set_random_seed(0)
    monkeypatch.delenv("VLLM_TUNED_CONFIG_FOLDER", raising=False)
    monkeypatch.setattr(lora_utils, "is_batch_invariant", True)
    lora_utils.load_lora_op_config.cache_clear()
    lora_utils.get_lora_op_configs.cache_clear()
    try:
        max_loras, max_rank, hidden_size, num_tokens, nslices = 4, 64, 512, 24, 2
        lora_ranks = torch.tensor(
            [[8, 0, 32, 64], [16, 7, 0, 48]], dtype=torch.int32, device=device
        )
        x = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16) * 0.2
        lora_a_clean = [
            torch.zeros((max_loras, 1, max_rank, hidden_size), dtype=torch.bfloat16)
            for _ in range(nslices)
        ]
        for s in range(nslices):
            for lid in range(max_loras):
                r_eff = int(lora_ranks[s, lid].item())
                if r_eff > 0:
                    lora_a_clean[s][lid, 0, :r_eff, :].normal_(0, 0.05)
        lora_a_poisoned = [w.clone() for w in lora_a_clean]
        for s in range(nslices):
            for lid in range(max_loras):
                r_eff = int(lora_ranks[s, lid].item())
                if r_eff < max_rank:
                    lora_a_poisoned[s][lid, 0, r_eff:, :].fill_(float("nan"))

        mapping = torch.tensor(
            [(i % 5) - 1 for i in range(num_tokens)], dtype=torch.int32
        )
        meta = LoRAKernelMeta.make(
            max_loras=max_loras, max_num_tokens=num_tokens, device=device
        )
        meta.prepare_tensors(mapping)
        meta_args = meta.meta_args(token_nums=num_tokens, specialize_active_lora=False)

        buf_base = torch.empty((nslices, num_tokens, max_rank), dtype=torch.float32)
        buf_opt = torch.empty((nslices, num_tokens, max_rank), dtype=torch.float32)
        with _dict_lock:
            _LORA_A_PTR_DICT.clear()
            triton_ops.lora_shrink(x, lora_a_clean, buf_base, *meta_args, 0.5)
            _LORA_A_PTR_DICT.clear()
            triton_ops.lora_shrink(
                x, lora_a_poisoned, buf_opt, *meta_args, 0.5, lora_ranks=lora_ranks
            )
        assert not torch.isnan(buf_opt).any()
        assert torch.equal(buf_opt, buf_base)
    finally:
        lora_utils.load_lora_op_config.cache_clear()
        lora_utils.get_lora_op_configs.cache_clear()


@pytest.mark.parametrize("num_tokens", [33, 144])
@pytest.mark.parametrize("device", DEVICES)
def test_lora_shrink_expand_single_k_iter_and_submax_flag(num_tokens: int, device: str):
    """Verify SINGLE_K_ITER (max_rank <= BLOCK_K) and has_submax_ranks_cpu gating."""
    torch.set_default_device(device)
    torch.accelerator.set_device_index(device)
    set_random_seed(0)

    max_loras, max_rank, hidden_size, nslices = 4, 16, 256, 2
    out_slices = (128, 128)
    lora_ranks = torch.tensor(
        [[4, 0, 12, 16], [8, 15, 0, 16]], dtype=torch.int32, device=device
    )
    full_ranks = torch.full(
        (nslices, max_loras), max_rank, dtype=torch.int32, device=device
    )

    x = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16) * 0.2
    lora_a = [
        torch.zeros((max_loras, 1, max_rank, hidden_size), dtype=torch.bfloat16)
        for _ in range(nslices)
    ]
    lora_b = [
        torch.zeros((max_loras, 1, out_s, max_rank), dtype=torch.bfloat16)
        for out_s in out_slices
    ]
    for s in range(nslices):
        for lid in range(max_loras):
            r_eff = int(lora_ranks[s, lid].item())
            if r_eff > 0:
                lora_a[s][lid, 0, :r_eff, :].normal_(0, 0.05)
                lora_b[s][lid, 0, :, :r_eff].normal_(0, 0.05)

    lora_a_poisoned = [w.clone() for w in lora_a]
    lora_b_poisoned = [w.clone() for w in lora_b]
    for s in range(nslices):
        for lid in range(max_loras):
            r_eff = int(lora_ranks[s, lid].item())
            if r_eff < max_rank:
                lora_a_poisoned[s][lid, 0, r_eff:, :].fill_(float("nan"))
                lora_b_poisoned[s][lid, 0, :, r_eff:].fill_(float("nan"))

    mapping = torch.tensor([(i % 5) - 1 for i in range(num_tokens)], dtype=torch.int32)
    meta = LoRAKernelMeta.make(
        max_loras=max_loras, max_num_tokens=num_tokens, device=device
    )
    meta.prepare_tensors(mapping)
    meta_args = meta.meta_args(token_nums=num_tokens, specialize_active_lora=False)

    buf_none = torch.empty((nslices, num_tokens, max_rank), dtype=torch.float32)
    buf_gated = torch.empty((nslices, num_tokens, max_rank), dtype=torch.float32)
    buf_submax = torch.empty((nslices, num_tokens, max_rank), dtype=torch.float32)
    y_init = torch.randn((num_tokens, sum(out_slices)), dtype=torch.bfloat16) * 0.3
    y_none = y_init.clone()
    y_gated = y_init.clone()
    y_submax = y_init.clone()

    flag_false = torch.tensor([False], dtype=torch.bool, device="cpu")
    flag_true = torch.tensor([True], dtype=torch.bool, device="cpu")

    with _dict_lock:
        _LORA_A_PTR_DICT.clear()
        _LORA_B_PTR_DICT.clear()
        # 1) Uniform full-rank gated off -> identical to lora_ranks=None.
        triton_ops.lora_shrink(x, lora_a, buf_none, *meta_args, 0.5)
        triton_ops.lora_expand(
            buf_none, lora_b, y_none, *meta_args, offset_start=0, add_inputs=True
        )
        triton_ops.lora_shrink(
            x,
            lora_a,
            buf_gated,
            *meta_args,
            0.5,
            lora_ranks=full_ranks,
            has_submax_ranks_cpu=flag_false,
        )
        triton_ops.lora_expand(
            buf_gated,
            lora_b,
            y_gated,
            *meta_args,
            offset_start=0,
            add_inputs=True,
            lora_ranks=full_ranks,
            has_submax_ranks_cpu=flag_false,
        )
        assert_close(buf_gated, buf_none)
        assert_close(y_gated, y_none)

        y_expand_gated = y_init.clone()
        triton_ops.lora_expand(
            buf_none,
            lora_b,
            y_expand_gated,
            *meta_args,
            offset_start=0,
            add_inputs=True,
            lora_ranks=full_ranks,
            has_submax_ranks_cpu=flag_false,
        )
        assert torch.equal(y_expand_gated, y_none)

        # 2) Sub-max SINGLE_K_ITER enabled -> never touches NaN tails.
        triton_ops.lora_shrink(
            x,
            lora_a_poisoned,
            buf_submax,
            *meta_args,
            0.5,
            lora_ranks=lora_ranks,
            has_submax_ranks_cpu=flag_true,
        )
        assert not torch.isnan(buf_submax).any()
        assert_close(buf_submax, buf_none)

        triton_ops.lora_expand(
            buf_submax,
            lora_b_poisoned,
            y_submax,
            *meta_args,
            offset_start=0,
            add_inputs=True,
            lora_ranks=lora_ranks,
            has_submax_ranks_cpu=flag_true,
        )
        assert not torch.isnan(y_submax).any()
        assert_close(y_submax, y_none)
