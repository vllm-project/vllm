# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import json
import os
import pickle
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from itertools import product
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import vllm.envs as envs
from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.system_utils import update_environment_variables

logger = init_logger(__name__)

KiB = 1024
MiB = 1024 * 1024

# Opt-in ceiling via VLLM_CUSTOM_ALLREDUCE_MAX_SIZE_MB. Applied for
# same-node all-reduce groups of 2/4/6/8 ranks (custom all-reduce's
# kernel-supported sizes). Caps allocations if the env is set too high.
CUSTOM_ALLREDUCE_MAX_SIZE_MB_LIMIT = 256
# World sizes eligible for the override: custom all-reduce's kernel-supported
# same-node group sizes (odd counts and >8, e.g. 16, cannot dispatch it).
CUSTOM_ALLREDUCE_OVERRIDE_WORLD_SIZES = (2, 4, 6, 8)


def resolve_custom_allreduce_max_size(
    default_max_size: int,
    world_size: int,
    same_node: bool,
    override_mb: int | None,
) -> tuple[int, bool]:
    """Return `(max_size_bytes, applied)`.

    The override applies to same-node all-reduce groups of 2/4/6/8 ranks —
    custom all-reduce's kernel-supported sizes (`should_custom_ar` never
    dispatches above 8 ranks). Note that at world sizes above two the
    constructor keeps custom all-reduce enabled only with full one-hop
    connectivity (NVLink, or XGMI on ROCm); on PCIe-only groups it
    disables custom all-reduce entirely, so the override has no effect
    there. The CUSTOM-vs-NCCL crossover was only measured on same-node
    TP=2 PCIe; at other world sizes this is an operator-measured
    override, not a claimed win.

    Range validation also happens when a nonempty env var is parsed
    (`envs.custom_allreduce_max_size_mb`); the check here guards
    direct callers.
    """
    if override_mb is None:
        return default_max_size, False
    if override_mb < 1 or override_mb > CUSTOM_ALLREDUCE_MAX_SIZE_MB_LIMIT:
        raise ValueError(
            "VLLM_CUSTOM_ALLREDUCE_MAX_SIZE_MB must be between 1 and "
            f"{CUSTOM_ALLREDUCE_MAX_SIZE_MB_LIMIT}, got {override_mb}."
        )
    if not same_node or world_size not in CUSTOM_ALLREDUCE_OVERRIDE_WORLD_SIZES:
        return default_max_size, False
    return override_mb * MiB, True


# Max size for each world size in case symmetric memory is available
# For different SM architectures
CUSTOM_ALL_REDUCE_MAX_SIZES = {
    "9.0": {
        2: 64 * MiB,  # 64 MB
        4: 32 * MiB,  # 32 MB
        6: MiB // 2,  # 512 KB
        8: MiB // 4,  # 256 KB
    },
    "10.0": {
        2: 2 * MiB,  # 2 MB
        4: 2 * MiB,  # 2 MB
        6: 1 * MiB,  # 1 MB
        8: 1 * MiB,  # 1 MB
    },
    "10.3": {
        2: 4 * MiB,  # 4 MB
        4: 4 * MiB,  # 4 MB
        6: 8 * MiB,  # 8 MB
        8: 4 * MiB,  # 4 MB
    },
    "10.7": {  # sm_107 (Rubin): reuse 10.3 all-reduce thresholds
        2: 4 * MiB,  # 4 MB
        4: 4 * MiB,  # 4 MB
        6: 8 * MiB,  # 8 MB
        8: 4 * MiB,  # 4 MB
    },
}

SYMM_MEM_ALL_REDUCE_MAX_SIZES = {
    "9.0": {
        2: 64 * MiB,  # 64 MB
        4: 32 * MiB,  # 32 MB
        6: 64 * MiB,  # 64 MB
        8: 64 * MiB,  # 64 MB
    },
    "10.0": {
        2: 8 * MiB,  # 8 MB
        4: 32 * MiB,  # 32 MB
        6: 128 * MiB,  # 128 MB
        8: 128 * MiB,  # 128 MB
    },
    "10.3": {
        2: 4 * MiB,  # 4 MB
        4: 32 * MiB,  # 32 MB
        6: 32 * MiB,  # 32 MB
        8: 64 * MiB,  # 64 MB
    },
    "10.7": {  # sm_107 (Rubin): reuse 10.3 all-reduce thresholds
        2: 4 * MiB,  # 4 MB
        4: 32 * MiB,  # 32 MB
        6: 32 * MiB,  # 32 MB
        8: 64 * MiB,  # 64 MB
    },
}

# Inclusive per-rank input limit for standalone FlashInfer MNNVL all-reduce.
# The key is (compute capability, world size, node count).
FI_MNNVL_ALLREDUCE_MAX_SIZE_MB: dict[tuple[int, int, int], float] = {
    (100, 8, 1): 128,
    (100, 8, 2): 128,
    (103, 4, 1): 80,
    (103, 8, 1): 128,
    (103, 8, 2): 128,
    (103, 16, 4): 8,
}

# NCCL symmetric memory allreduce configuration based on H100 and GB200 benchmarks.
# PyNCCL-symm outperforms custom_AR for small and large tensor sizes,
# while custom_AR wins for mid-range sizes.
#
# Benchmark results (8 GPUs):
#   2K - 16K:   PyNCCL-symm wins (1.35x - 1.48x faster)
#   32K - 64K:  custom_AR wins
#   128K - 1G:  PyNCCL-symm wins (1.12x - 6.14x faster)
#
# Benchmark results (4 GPUs):
#   2K - 16K:   PyNCCL-symm wins (1.21x - 1.30x faster)
#   32K - 256K: custom_AR wins (1.07x - 1.35x faster)
#   512K - 1G:  PyNCCL-symm wins (1.10x - 2.32x faster)
#
# The config defines ranges where custom_AR is preferred (symm_mem disabled).
NCCL_SYMM_MEM_ALL_REDUCE_CONFIG: dict[str, Any] = {
    "min_world_size": 4,
    # Ranges where custom_AR outperforms NCCL symm_mem: (lower_bound, upper_bound)
    # NCCL symm_mem will NOT be used for sizes in range: lower < size < upper
    "custom_ar_preferred_ranges": {
        4: (16 * KiB, 512 * KiB),  # custom_AR wins for 32K-256K
        8: (16 * KiB, 128 * KiB),  # custom_AR wins for 32K-64K
    },
    "always_use_above_world_size": 8,  # Always use symm mem for world_size > 8
}


def should_nccl_symm_mem_allreduce(world_size: int, input_tensor: torch.Tensor) -> bool:
    """Determine if NCCL symmetric memory allreduce should be used.

    Based on H100 and GB200 benchmarks, NCCL symm_mem is preferred for:
    - Small tensors (≤16K): Lower latency than custom_AR
    - Large tensors (≥128K for 8 GPUs, ≥512K for 4 GPUs): Better bandwidth

    Custom_AR is preferred for mid-range sizes where its P2P approach
    has lower overhead than the symm_mem copy-in/copy-out pattern.
    """
    from vllm.distributed.device_communicators.pynccl_allocator import (
        is_symmetric_memory_enabled,
    )

    if envs.VLLM_BATCH_INVARIANT:
        return False

    if not is_symmetric_memory_enabled():
        return False

    if world_size < NCCL_SYMM_MEM_ALL_REDUCE_CONFIG["min_world_size"]:
        return False

    tensor_size = input_tensor.nbytes
    custom_ar_range = NCCL_SYMM_MEM_ALL_REDUCE_CONFIG["custom_ar_preferred_ranges"].get(
        world_size
    )

    if custom_ar_range is not None:
        lower_bound, upper_bound = custom_ar_range
        # Use symm_mem for small sizes (≤ lower_bound) and large sizes (≥ upper_bound)
        # Use custom_AR (not symm_mem) for mid-range sizes
        return tensor_size <= lower_bound or tensor_size >= upper_bound
    return world_size > NCCL_SYMM_MEM_ALL_REDUCE_CONFIG["always_use_above_world_size"]


def should_nccl_symm_mem_ag_rs() -> bool:
    """Check whether NCCL symmetric memory should be used for
    AllGather / ReduceScatter collectives."""
    from vllm.distributed.device_communicators.pynccl_allocator import (
        is_symmetric_memory_enabled,
    )

    if envs.VLLM_BATCH_INVARIANT:
        return False
    return is_symmetric_memory_enabled()


def producer(
    batch_src: Sequence[int],
    producer_queue,
    consumer_queue,
    result_queue,
    cuda_visible_devices: str | None = None,
):
    if cuda_visible_devices is not None:
        update_environment_variables({"CUDA_VISIBLE_DEVICES": cuda_visible_devices})

    lib = CudaRTLibrary()
    for i in batch_src:
        lib.cudaSetDevice(i)
        pointer = lib.cudaMalloc(1024)
        lib.cudaMemset(pointer, 1, 1024)
        lib.cudaDeviceSynchronize()
        handle = lib.cudaIpcGetMemHandle(pointer)
        producer_queue.put(handle)
        open_success = consumer_queue.get()
        if open_success:
            # use two queues to simulate barrier
            producer_queue.put(0)
            consumer_queue.get()
            # check if the memory is modified
            host_data = (ctypes.c_char * 1024)()
            lib.cudaMemcpy(host_data, pointer, 1024)
            for i in range(1024):
                if ord(host_data[i]) != 2:
                    open_success = False
                    break
        result_queue.put(open_success)
        lib.cudaDeviceReset()


def consumer(
    batch_tgt: Sequence[int],
    producer_queue,
    consumer_queue,
    result_queue,
    cuda_visible_devices: str | None = None,
):
    if cuda_visible_devices is not None:
        update_environment_variables({"CUDA_VISIBLE_DEVICES": cuda_visible_devices})

    lib = CudaRTLibrary()
    for j in batch_tgt:
        lib.cudaSetDevice(j)
        handle = producer_queue.get()
        open_success = False
        try:
            pointer = lib.cudaIpcOpenMemHandle(handle)
            open_success = True
        except RuntimeError:
            # cannot error out here, because the producer process
            # is still waiting for the response.
            pass
        consumer_queue.put(open_success)
        if open_success:
            # modify the memory
            lib.cudaMemset(pointer, 2, 1024)
            lib.cudaDeviceSynchronize()
            # use two queues to simulate barrier
            producer_queue.get()
            consumer_queue.put(0)
            # check if the memory is modified
            host_data = (ctypes.c_char * 1024)()
            lib.cudaMemcpy(host_data, pointer, 1024)
            for i in range(1024):
                if ord(host_data[i]) != 2:
                    open_success = False
                    break
        result_queue.put(open_success)
        lib.cudaDeviceReset()


def can_actually_p2p(
    batch_src: Sequence[int],
    batch_tgt: Sequence[int],
) -> Sequence[bool]:
    """
    Usually, checking if P2P access is enabled can be done by
    `torch.cuda.can_device_access_peer(src, tgt)`. However, sometimes
    the driver might be broken, and `torch.cuda.can_device_access_peer(src, tgt)`
    returns `True` even if P2P access is not actually possible.
    See https://github.com/vllm-project/vllm/issues/2728 and
    https://forums.developer.nvidia.com/t/direct-gpu-gpu-communication-does-not-seem-to-work-properly/283264/10
    Therefore, we have to perform a real P2P access to check if it is actually
    possible.

    Note on p2p and cuda IPC:
    Usually, one process uses one GPU:
    GPU src --> cuda context src --> tensor src --> process src

    We need to combine p2p and cuda IPC, so that:
    GPU src --> cuda context src --> tensor src --> process src
                                      |shared|
    GPU tgt --> cuda context tgt --> tensor tgt --> process tgt
    That is to say, process src creates a tensor in GPU src, passes IPC handle to
    process tgt, and process tgt accesses the tensor in GPU tgt. Any operation on the
    tensor in process tgt will be reflected in the tensor in process src, because
    they are the same memory segment.
    It is important to note that process tgt accesses the tensor in GPU tgt, not
    GPU src. That's why we need p2p access.

    The most time-consuming part is the process creation. To avoid creating
    processes for every pair of GPUs, we use batched testing. We create two
    processes for testing all pairs of GPUs in batch. The trick is to reset
    the device after each test (which is not available in PyTorch).
    """  # noqa
    cuda_visible_devices = envs.CUDA_VISIBLE_DEVICES
    # pass the CUDA_VISIBLE_DEVICES to the child process
    # to make sure they see the same set of GPUs

    # make sure the processes are spawned
    smp = mp.get_context("spawn")
    producer_queue = smp.Queue()
    consumer_queue = smp.Queue()
    result_queue = smp.Queue()
    p_src = smp.Process(
        target=producer,
        args=(
            batch_src,
            producer_queue,
            consumer_queue,
            result_queue,
            cuda_visible_devices,
        ),
    )
    p_tgt = smp.Process(
        target=consumer,
        args=(
            batch_tgt,
            producer_queue,
            consumer_queue,
            result_queue,
            cuda_visible_devices,
        ),
    )
    p_src.start()
    p_tgt.start()
    p_src.join()
    p_tgt.join()
    assert p_src.exitcode == 0 and p_tgt.exitcode == 0
    result: list[bool] = []
    for src, tgt in zip(batch_src, batch_tgt):
        a = result_queue.get()
        b = result_queue.get()
        if a != b:
            logger.warning(
                "Two processes do not agree on the P2P access"
                " status on %d -> %d, treat as disabled.",
                src,
                tgt,
            )
            result.append(False)
        else:
            result.append(a)
    return result


# why do we need this cache?
# we are testing peer-to-peer (p2p) access between GPUs,across processes.
# if we test it every time, it will be very slow, because we need to create
#  N * N * 2 processes, where N is the world size. This is very slow.
# to reduce the time, we use a cache file to store the p2p access status.
# the cache file is generated by the master process if it does not exist.
# then all the processes can read the cache file to check the p2p access status.
# Note that the cache file is suffixed by the CUDA_VISIBLE_DEVICES, so that we
#  can have different cache files for different CUDA_VISIBLE_DEVICES settings,
#  e.g. used by different vllm engines. The device id in the cache file is a
#  **local** device id, i.e. from 0 to num_dev-1, where num_dev is the number
#  of visible devices in the vllm engine.
_gpu_p2p_access_cache: dict[str, bool] | None = None


def gpu_p2p_access_check(src: int, tgt: int) -> bool:
    """Check if GPU src can access GPU tgt."""
    # if the cache variable is already calculated,
    # read from the cache instead of checking it again
    global _gpu_p2p_access_cache
    if _gpu_p2p_access_cache is not None:
        return _gpu_p2p_access_cache[f"{src}->{tgt}"]

    is_distributed = dist.is_initialized()

    from vllm.platforms.interface import get_assigned_physical_gpu_ids

    assigned_physical_gpu_ids = get_assigned_physical_gpu_ids()
    if assigned_physical_gpu_ids is not None:
        # Key by the ordered list: the cache stores directed local-index
        # pairs, so permutations of the same set are distinct mappings.
        cache_key = ",".join(str(i) for i in assigned_physical_gpu_ids)
        num_dev = len(assigned_physical_gpu_ids)
    else:
        num_dev = current_platform.device_count()
        cuda_visible_devices = envs.CUDA_VISIBLE_DEVICES
        cache_key = cuda_visible_devices or ",".join(str(i) for i in range(num_dev))

    path = os.path.join(
        envs.VLLM_CACHE_ROOT, f"gpu_p2p_access_cache_for_{cache_key}.json"
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    from vllm.distributed.parallel_state import get_world_group

    if (not is_distributed or get_world_group().local_rank == 0) and (
        not os.path.exists(path)
    ):
        # only the local master process (with local_rank == 0) can
        #  enter this block to calculate the cache
        logger.info("generating GPU P2P access cache in %s", path)
        cache: dict[str, bool] = {}
        # The probe subprocesses inherit this process's device-control env
        # var, so they must be given visible ordinals, not physical IDs.
        if assigned_physical_gpu_ids is not None:
            ids = [
                current_platform.logical_device_id_to_visible_device_id(local)
                for local in range(num_dev)
            ]
        else:
            ids = list(range(num_dev))
        # batch of all pairs of GPUs
        batch_src, batch_tgt = zip(*list(product(ids, ids)))
        # NOTE: we use `subprocess` rather than `multiprocessing` here
        # because the caller might not have `if __name__ == "__main__":`,
        # in that case we cannot use spawn method in multiprocessing.
        # However, `can_actually_p2p` requires spawn method.
        # The fix is, we use `subprocess` to call the function,
        # where we have `if __name__ == "__main__":` in this file.

        # use a temporary file to store the result
        # we don't use the output of the subprocess directly,
        # because the subprocess might produce logging output
        with tempfile.NamedTemporaryFile() as output_file:
            input_bytes = pickle.dumps((batch_src, batch_tgt, output_file.name))
            returned = subprocess.run(
                [sys.executable, __file__], input=input_bytes, capture_output=True
            )
            # check if the subprocess is successful
            try:
                returned.check_returncode()
            except Exception as e:
                # wrap raised exception to provide more information
                raise RuntimeError(
                    f"Error happened when batch testing "
                    f"peer-to-peer access from {batch_src} to {batch_tgt}:\n"
                    f"{returned.stderr.decode()}"
                ) from e
            with open(output_file.name, "rb") as f:
                result = pickle.load(f)
        # Cache entries must be keyed by local indices (0..N-1) because
        # gpu_p2p_access_check() is called with local ranks.
        id_to_local = {device_id: local for local, device_id in enumerate(ids)}
        for _i, _j, r in zip(batch_src, batch_tgt, result):
            cache[f"{id_to_local[_i]}->{id_to_local[_j]}"] = r
        with open(path, "w") as f:
            json.dump(cache, f, indent=4)
    if is_distributed:
        get_world_group().barrier()
    logger.info("reading GPU P2P access cache from %s", path)
    with open(path) as f:
        cache = json.load(f)
    _gpu_p2p_access_cache = cache
    return _gpu_p2p_access_cache[f"{src}->{tgt}"]


__all__ = ["gpu_p2p_access_check"]

if __name__ == "__main__":
    batch_src, batch_tgt, output_file = pickle.loads(sys.stdin.buffer.read())
    result = can_actually_p2p(batch_src, batch_tgt)
    with open(output_file, "wb") as f:
        f.write(pickle.dumps(result))
