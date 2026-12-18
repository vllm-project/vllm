# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import functools
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv, next_power_of_2, prev_power_of_2
from vllm.utils.mem_utils import get_max_shared_memory_bytes
from vllm.utils.torch_utils import async_tensor_h2d

logger = init_logger(__name__)
is_batch_invariant = envs.VLLM_BATCH_INVARIANT
FIXED_SHRINK_SPLIT_K = 8


def use_lora_kernel_reduction(split_k_reduction: str = "atomic") -> bool:
    if load_lora_op_config("shrink", None):
        return False
    return is_batch_invariant or split_k_reduction == "kernel"


_LORA_A_PTR_DICT: dict[tuple[int, ...], tuple[torch.tensor, ...]] = {}
_LORA_B_PTR_DICT: dict[tuple[int, ...], tuple[torch.tensor, ...]] = {}


def _get_lora_a_ptr(lora_a_weights: list[torch.Tensor], device: torch.device):
    """`_LORA_A_PTR_DICT` collects the required information during `profile_run`,
    After this, it remains constant and subsequent usage is through LUT.
    Refer to:
    https://github.com/triton-lang/triton/blob/release/3.1.x/python/tutorials/08-grouped-gemm.py
    """
    key = tuple(lora_weight.data_ptr() for lora_weight in lora_a_weights)

    if values := _LORA_A_PTR_DICT.get(key):
        return values

    lora_strides_d0 = []
    lora_strides_d1 = []
    lora_strides_d2 = []
    tensor_ptrs = []
    for lora_a_weight in lora_a_weights:
        if lora_a_weight.ndim == 4:  # shape:(lora_num,1,size,rank)
            assert lora_a_weight.size(1) == 1
            lora_a_weight = lora_a_weight.squeeze(dim=1)
        else:
            assert lora_a_weight.ndim == 3  # shape:(lora_num,size,rank)
        assert lora_a_weight.is_contiguous()
        tensor_ptrs.append(lora_a_weight.data_ptr())
        lora_strides_d0.append(lora_a_weight.stride(0))
        lora_strides_d1.append(lora_a_weight.stride(1))
        lora_strides_d2.append(lora_a_weight.stride(2))
    if len(lora_a_weights) > 1:
        lora_ptr_tensor = async_tensor_h2d(
            tensor_ptrs, dtype=torch.uint64, device=device
        )
    else:
        lora_ptr_tensor = lora_a_weights[0]

    if (
        len(set(lora_strides_d0)) > 1
        or len(set(lora_strides_d1)) > 1
        or len(set(lora_strides_d2)) > 1
    ):
        raise ValueError("All LoRA weights must have the same stride.")

    _LORA_A_PTR_DICT[key] = (
        lora_ptr_tensor,
        lora_strides_d0[0],
        lora_strides_d1[0],
        lora_strides_d2[0],
    )
    return _LORA_A_PTR_DICT.get(key)


def _get_lora_b_ptr(
    lora_weights: list[torch.Tensor], offset_start: int, device: torch.device
):
    """`_LORA_B_PTR_DICT` collects the required information during `profile_run`,
    After this, it remains constant and subsequent usage is through LUT.
    Refer to:
    https://github.com/triton-lang/triton/blob/release/3.1.x/python/tutorials/08-grouped-gemm.py

    """
    key = tuple(lora_weight.data_ptr() for lora_weight in lora_weights)
    if values := _LORA_B_PTR_DICT.get(key):
        return values
    slice_offset_lst = []
    tensor_ptrs = []
    lora_strides_d0 = []
    lora_strides_d1 = []
    lora_strides_d2 = []
    hidden_sizes = []
    slice_offset = offset_start
    for lora_b_weight in lora_weights:
        if lora_b_weight.ndim == 4:  # shape:(lora_num,1,size,rank)
            assert lora_b_weight.size(1) == 1
            lora_b_weight = lora_b_weight.squeeze(dim=1)
        else:
            assert lora_b_weight.ndim == 3  # shape:(lora_num,size,rank)
        assert lora_b_weight.is_contiguous()
        tensor_ptrs.append(lora_b_weight.data_ptr())
        lora_strides_d0.append(lora_b_weight.stride(0))
        lora_strides_d1.append(lora_b_weight.stride(1))
        lora_strides_d2.append(lora_b_weight.stride(2))
        slice_offset_lst.append(slice_offset)
        slice_offset += lora_b_weight.size(1)
        hidden_sizes.append(lora_b_weight.size(1))

    if len(lora_weights) > 1:
        lora_ptr_tensor = async_tensor_h2d(
            tensor_ptrs, dtype=torch.uint64, device=device
        )
        slice_start_tensor = async_tensor_h2d(
            slice_offset_lst, dtype=torch.uint64, device=device
        )
    else:
        slice_start_tensor = slice_offset_lst[0]
        lora_ptr_tensor = lora_b_weight[0]

    # If each lora has the same stride, there's no need to use a
    # tensor for storage.
    if (
        len(set(lora_strides_d0)) == 1
        and len(set(lora_strides_d1)) == 1
        and len(set(lora_strides_d2)) == 1
    ) and len(set(hidden_sizes)) == 1:
        lora_strides_d0_tensor = lora_strides_d0[0]
        lora_strides_d1_tensor = lora_strides_d1[0]
        lora_strides_d2_tensor = lora_strides_d2[0]
        hidden_sizes_tensor = hidden_sizes[0]
        same_stride = True

    else:
        lora_strides_d0_tensor = async_tensor_h2d(
            lora_strides_d0, dtype=torch.int64, device=device
        )
        lora_strides_d1_tensor = async_tensor_h2d(
            lora_strides_d1, dtype=torch.int64, device=device
        )
        lora_strides_d2_tensor = async_tensor_h2d(
            lora_strides_d2, dtype=torch.int64, device=device
        )
        hidden_sizes_tensor = async_tensor_h2d(
            hidden_sizes, dtype=torch.int64, device=device
        )
        same_stride = False
    # MAX_N is the maximum hidden size among all the lora_b weights
    MAX_N = max(hidden_sizes)
    _LORA_B_PTR_DICT[key] = (
        slice_start_tensor,
        lora_ptr_tensor,
        lora_strides_d0_tensor,
        lora_strides_d1_tensor,
        lora_strides_d2_tensor,
        hidden_sizes_tensor,
        same_stride,
        MAX_N,
    )
    return _LORA_B_PTR_DICT.get(key)


_PACKAGED_LORA_CONFIG_DIR = Path(__file__).parent / "configs"


@functools.lru_cache
def _load_packaged_lora_op_config(op_type: str, add_inputs: bool | None) -> dict | None:
    gpu_name = current_platform.get_device_name().replace(" ", "_")
    gpu_name = gpu_name.replace("-", "_")
    suffix = f"_{str(add_inputs).upper()}" if op_type == "expand" else ""
    path = _PACKAGED_LORA_CONFIG_DIR / f"{gpu_name}_{op_type.upper()}{suffix}.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def _get_packaged_lora_op_config(
    op_type: str,
    max_loras: int,
    num_slices: int,
    m: int,
    k: int,
    n: int,
    add_inputs: bool | None,
) -> dict[str, int | None] | None:
    """Config shipped with vLLM for this GPU, or None.

    Only dense shrink / expand, and only the exact (num_slices, k, n) shapes
    that were tuned: other shapes keep the built-in default instead of
    borrowing the nearest tuned entry. Batch-invariant mode keeps the default
    as well, and so do callers that pass allow_packaged=False to
    get_lora_op_configs (kernel variants that were not tuned). max_loras and
    m use the nearest tuned key, as user-provided configs do. Batches above
    the largest tuned m (prefill) reuse its config. The shipped files stop at
    m = 256 so that, with the default CUDA graph sizes, graph capture compiles
    the variants used at run time.
    """
    if op_type not in ("shrink", "expand") or is_batch_invariant:
        return None
    data = _load_packaged_lora_op_config(op_type, add_inputs)
    if not data:
        return None
    data = (
        data.get(str(max_loras))
        or data[min(data.keys(), key=lambda x: abs(int(x) - max_loras))]
    )
    data = data.get(str(num_slices))
    if not data:
        return None
    data = data.get(str(m)) or data[min(data.keys(), key=lambda x: abs(int(x) - m))]
    config = data.get(str(k), {}).get(str(n))
    if config is None:
        return None
    logger.info_once(
        "Using packaged LoRA kernel configs for %s on %s.",
        op_type,
        current_platform.get_device_name(),
    )
    return dict(config)


@functools.lru_cache
def load_lora_op_config(op_type: str, add_inputs: bool | None) -> dict | None:
    user_defined_config_folder = envs.VLLM_TUNED_CONFIG_FOLDER
    # Explicit shrink tuning takes precedence over both reduction switches.
    # Other LoRA ops keep their existing batch-invariant tuning policy.
    if user_defined_config_folder is not None and (
        op_type == "shrink" or not is_batch_invariant
    ):
        gpu_name = current_platform.get_device_name()
        gpu_name = gpu_name.replace(" ", "_")
        gpu_name = gpu_name.replace("-", "_")

        config_fname = None
        # only expand op needs to consider add_inputs
        if op_type == "expand":
            config_fname = (
                f"{gpu_name}_{op_type.upper()}_{str(add_inputs).upper()}.json"
            )
        else:
            config_fname = f"{gpu_name}_{op_type.upper()}.json"

        config_path = Path(f"{user_defined_config_folder}/{config_fname}")
        if not config_path.exists():
            logger.warning_once(f"No LoRA kernel configs found in {config_path}")
            return None

        # Load json
        logger.info_once(f"Using tuned LoRA kernel configs from {config_path}.")
        with open(str(config_path)) as f:
            config_data = json.load(f)
    else:
        config_data = None

    return config_data


def get_default_lora_op_config(
    op_type: str, batch: int, rank: int, num_slices: int
) -> dict[str, int | None]:
    """The built-in config, without any user or packaged tuning."""
    default: dict[str, int | None] = {}
    if op_type == "shrink":
        split_k = 64 if batch < 128 else 8
        if is_batch_invariant:
            split_k = 1
        default = {
            "block_m": 32,
            "block_n": 16,
            "block_k": 256 if batch < 128 else 32,
            "split_k": split_k,
            "num_warps": 4,
            "num_ctas": 1,
            "group_size_m": 8,
            "num_stages": 2,
            "max_nreg": None,
        }
    # The default config for fused_moe_lora ops
    elif op_type in [
        "fused_moe_lora_w13_shrink",
        "fused_moe_lora_w2_shrink",
    ]:
        default = {
            "block_m": 64,
            "block_n": min(64, next_power_of_2(rank)),
            "block_k": 32,
            "num_warps": 4,
            "num_stages": 3,
            "group_size_m": 8,
            "split_k": 1,
        }
    elif op_type in [
        "fused_moe_lora_w13_expand",
        "fused_moe_lora_w2_expand",
    ]:
        default = {
            "block_m": 64,
            "block_n": 64,
            "block_k": max(16, min(32, next_power_of_2(rank))),
            "num_warps": 4,
            "num_stages": 3,
            "group_size_m": 8,
            "split_k": 1,
        }
    else:
        default = {
            "block_m": 64,
            "block_n": 64 if num_slices > 1 else 128,
            "block_k": 32,
            "num_warps": 4,
            "num_ctas": 1,
            "num_stages": 2,
            "max_nreg": None,
        }
    return default


@functools.lru_cache
def get_lora_op_configs(
    op_type: str,
    max_loras: int,
    batch: int,
    hidden_size: int,
    rank: int,
    num_slices: int,
    add_inputs: bool | None = None,
    moe_intermediate_size: int | None = None,
    allow_packaged: bool = True,
) -> dict[str, int | None]:
    # Add support for fused_moe_lora ops
    assert op_type in [
        "shrink",
        "expand",
        "fused_moe_lora_w13_shrink",
        "fused_moe_lora_w13_expand",
        "fused_moe_lora_w2_shrink",
        "fused_moe_lora_w2_expand",
    ]

    default = get_default_lora_op_config(op_type, batch, rank, num_slices)
    m = batch

    k, n = (hidden_size, rank) if op_type == "shrink" else (rank, hidden_size)

    config_data: Any
    config_data = load_lora_op_config(op_type, add_inputs)
    if not config_data:
        packaged = (
            _get_packaged_lora_op_config(
                op_type, max_loras, num_slices, m, k, n, add_inputs
            )
            if allow_packaged
            else None
        )
        if packaged is not None:
            return packaged
        logger.warning_once("Using default LoRA kernel configs")
        return default

    # config is structured as config_data[max_loras][num_slices][m][k][n] = {}
    # slice by max_loras
    config_data = (
        config_data.get(str(max_loras))
        or config_data[min(config_data.keys(), key=lambda x: abs(int(x) - max_loras))]
    )
    # slice by num_slices
    config_data = config_data[str(num_slices)]
    # slice by m
    config_data = (
        config_data.get(str(m))
        or config_data[min(config_data.keys(), key=lambda x: abs(int(x) - m))]
    )
    # slice by k
    config_data = (
        config_data.get(str(k))
        or config_data[min(config_data.keys(), key=lambda x: abs(int(x) - k))]
    )
    # slice by n
    config_data = (
        config_data.get(str(n))
        or config_data[min(config_data.keys(), key=lambda x: abs(int(x) - n))]
    )

    # slice by moe-intermediate-size if applicable
    if moe_intermediate_size is not None:
        i = moe_intermediate_size
        config_data = (
            config_data.get(str(i))
            or config_data[min(config_data.keys(), key=lambda x: abs(int(x) - i))]
        )

    assert config_data is not None
    return config_data


FUSED_MOE_LORA_TWO_KERNEL_MAX_TOKENS = 256

# Above this many tokens the base GEMM keeps the GPU busy, so the aux-stream
# overlap saves less than zero-filling and adding the separate LoRA output.
LORA_DUAL_STREAM_MAX_TOKENS = 128


def get_fused_moe_lora_two_kernel_config(
    op_type: str,
    num_tokens: int,
    top_k: int,
    num_experts: int,
    max_loras: int,
    num_slices: int,
    in_features: int,
    out_features: int,
    rank: int,
) -> dict[str, int | None]:
    device = torch.accelerator.current_device_index()
    max_shared_memory = 0
    if current_platform.is_cuda_alike():
        max_shared_memory = get_max_shared_memory_bytes(device)
    return _fused_moe_lora_two_kernel_config(
        op_type,
        num_tokens,
        top_k,
        num_experts,
        max_loras,
        num_slices,
        in_features,
        out_features,
        rank,
        current_platform.num_compute_units(device),
        max_shared_memory,
    )


@functools.lru_cache
def _fused_moe_lora_two_kernel_config(
    op_type: str,
    num_tokens: int,
    top_k: int,
    num_experts: int,
    max_loras: int,
    num_slices: int,
    in_features: int,
    out_features: int,
    rank: int,
    num_sms: int,
    max_shared_memory: int,
) -> dict[str, int | None]:
    block_m = 16
    pairs = num_tokens * top_k
    m_blocks = max(1, min(pairs, max_loras * num_experts + pairs // block_m))
    num_stages = 2 if current_platform.is_rocm() else 3
    if op_type.endswith("shrink"):
        block_n = max(16, min(64, next_power_of_2(rank)))
        programs = m_blocks * num_slices * cdiv(rank, block_n)
        split_k = min(16, max(1, prev_power_of_2(2 * num_sms // programs)))
        block_k = max(64, min(256, prev_power_of_2(in_features // split_k)))
        while (
            block_k > 64
            and max_shared_memory
            and num_stages * (block_m + block_n) * block_k * 2 > max_shared_memory
        ):
            block_k //= 2
        split_k = max(split_k, next_power_of_2(cdiv(in_features, 16 * block_k)))
        split_k = min(split_k, 16, max(1, prev_power_of_2(in_features // block_k)))
        return {
            "BLOCK_SIZE_M": block_m,
            "BLOCK_SIZE_N": block_n,
            "BLOCK_SIZE_K": block_k,
            "GROUP_SIZE_M": 1,
            "SPLIT_K": 1 if is_batch_invariant else split_k,
            "num_warps": 4,
            "num_stages": num_stages,
        }
    block_n = 256
    while block_n > 64 and m_blocks * num_slices * cdiv(out_features, block_n) < (
        num_sms
    ):
        block_n //= 2
    return {
        "BLOCK_SIZE_M": block_m,
        "BLOCK_SIZE_N": block_n,
        "BLOCK_SIZE_K": max(16, min(32, next_power_of_2(rank))),
        "GROUP_SIZE_M": 1,
        "SPLIT_K": 1,
        "num_warps": 4,
        "num_stages": 2,
    }


@lru_cache
def supports_pdl(device: torch.device | None = None) -> bool:
    """Refer to: https://github.com/triton-lang/triton/blob/v3.5.0/python/tutorials/11-programmatic-dependent-launch.py."""
    # PDL requires compute capability SM90 or above

    return current_platform.is_cuda() and current_platform.has_device_capability(90)


@lru_cache
def supports_tma(device: torch.device | None = None) -> bool:
    # TMA requires compute capability SM90 or above
    return current_platform.is_cuda() and current_platform.has_device_capability(90)


def _normalize_lora_config_keys(
    config: dict[str, int | None],
) -> dict[str, int | None]:
    """Normalize Triton config dict keys to uppercase BLOCK_SIZE_* format."""
    out: dict[str, int | None] = {}
    for key, val in config.items():
        if key.islower():
            if key.startswith("block_"):
                nk = "BLOCK_SIZE_" + key.split("_")[-1].upper()
            else:
                nk = key.upper()
        else:
            nk = key
        out[nk] = val
    return out
