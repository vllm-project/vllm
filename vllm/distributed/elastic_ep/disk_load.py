# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Elastic EP scale-up: new ranks load their non-expert weights from disk.

With `--elastic-ep-load-weights-from-disk`, a new rank runs the normal
checkpoint load instead of a dummy load, skipping expert tensors. Experts keep
dummy values until the EPLB rearrangement at commit moves them in. Existing
ranks no longer send their non-expert weights. The checkpoint bytes the load
reads are prefetched into the page cache while the new worker starts up.
"""

import json
import os
import struct
import threading
import time
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from typing import TYPE_CHECKING

import torch.nn as nn

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

_MERGE_GAP = 1 << 20
_active = False
_prefetch_thread: threading.Thread | None = None


def active() -> bool:
    """Whether a scale-up worker is loading its non-expert weights from disk."""
    return _active


@contextmanager
def scale_up_disk_load(on: bool) -> Generator[None]:
    global _active
    _active = on
    try:
        yield
    finally:
        _active = False


def skips(weight_name: str) -> bool:
    """Every expert tensor arrives through EPLB, except activation scales,
    which load-time processing reduces over all experts."""
    from vllm.model_executor.model_loader.ep_weight_filter import parse_expert_id

    return parse_expert_id(weight_name) is not None and not weight_name.endswith(
        ("input_scale", "input_global_scale")
    )


def fill_dummy(model: nn.Module) -> None:
    """Give the expert tensors the disk load skips finite dummy values."""
    from vllm.model_executor.model_loader.reload.utils import get_layer_tensors
    from vllm.model_executor.model_loader.weight_utils import (
        initialize_single_dummy_weight,
    )
    from vllm.utils import is_moe_layer

    for name, moe in model.named_modules():
        if not (is_moe_layer(moe) or name.rsplit(".", 1)[-1] == "experts"):
            continue
        for layer in moe.modules():
            for tensor_name, tensor in get_layer_tensors(layer).items():
                if tensor_name not in layer._non_persistent_buffers_set:
                    initialize_single_dummy_weight(tensor, name=tensor_name)


def _read_ranges(path: str, block_size: int) -> list[tuple[str, int, int]]:
    """Blocks of `path` holding the tensors the disk load reads. Ranges less than
    `_MERGE_GAP` apart are merged, so the activation scales kept between skipped
    expert tensors don't become one tiny read each."""
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    header.pop("__metadata__", None)
    ranges: list[list[int]] = []
    for name, info in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"]):
        if skips(name):
            continue
        start, end = (8 + header_len + o for o in info["data_offsets"])
        if ranges and start - ranges[-1][1] < _MERGE_GAP:
            ranges[-1][1] = max(ranges[-1][1], end)
        else:
            ranges.append([start, end])
    return [
        (path, pos, min(pos + block_size, end))
        for start, end in ranges
        for pos in range(start, end, block_size)
    ]


def _read(block: tuple[str, int, int]) -> int:
    path, start, end = block
    try:
        with open(path, "rb", buffering=0) as f:
            return len(os.pread(f.fileno(), end - start, start))
    except OSError:
        return 0


def _checkpoint_files(vllm_config: "VllmConfig") -> list[str]:
    """The safetensors files the default loader will read, or none if the load
    does not go through the default loader's lazy safetensors path."""
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    load_config = vllm_config.load_config
    if (
        load_config.load_format not in ("auto", "safetensors", "hf")
        or load_config.safetensors_load_strategy not in (None, "lazy")
        or load_config.model_loader_extra_config.get("enable_multithread_load")
    ):
        return []
    model_config = vllm_config.model_config
    _, files, use_safetensors, _ = DefaultModelLoader(load_config)._prepare_weights(
        model_config.model,
        None,
        model_config.revision,
        fall_back_to_pt=False,
        allow_patterns_overrides=None,
    )
    return files if use_safetensors else []


def _prefetch(vllm_config: "VllmConfig") -> None:
    load_config = vllm_config.load_config
    read_ranges = partial(
        _read_ranges, block_size=load_config.safetensors_prefetch_block_size
    )
    start = time.perf_counter()
    try:
        files = _checkpoint_files(vllm_config)
        with ThreadPoolExecutor(load_config.safetensors_prefetch_num_threads) as pool:
            blocks = [b for bs in pool.map(read_ranges, files) for b in bs]
            num_bytes = sum(pool.map(_read, blocks))
    except Exception:
        logger.warning("Elastic EP disk load: prefetch failed", exc_info=True)
        return
    logger.info(
        "Elastic EP disk load: prefetched %.2f GiB in %.1f s",
        num_bytes / 2**30,
        time.perf_counter() - start,
    )


def start_prefetch(vllm_config: "VllmConfig") -> None:
    """Read the bytes the disk load needs into the page cache, in the
    background, while the new worker starts up."""
    global _prefetch_thread
    _prefetch_thread = threading.Thread(
        target=_prefetch, args=(vllm_config,), daemon=True
    )
    _prefetch_thread.start()


def wait_prefetch() -> None:
    if _prefetch_thread is not None:
        _prefetch_thread.join()
