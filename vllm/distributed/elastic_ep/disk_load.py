# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Elastic EP scale-up: new ranks load their non-expert weights from disk.

With `--elastic-ep-load-weights-from-disk`, a new rank runs the normal
checkpoint load instead of a dummy load, skipping expert tensors. Experts keep
dummy values until the EPLB rearrangement at commit moves them in. Existing
ranks no longer send their non-expert weights. The checkpoint bytes the load
reads are prefetched into the page cache while the new worker starts up.
"""

import glob
import json
import os
import struct
import threading
import time
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import torch.nn as nn

from vllm.logger import init_logger

logger = init_logger(__name__)

_PREFETCH_CHUNK = 64 << 20
_active = False
_prefetch: threading.Thread | None = None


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


def _read_ranges(path: str) -> list[tuple[str, int, int]]:
    """Chunks of `path` holding the tensors the disk load reads."""
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    header.pop("__metadata__", None)
    ranges: list[list[int]] = []
    for name, info in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"]):
        if skips(name):
            continue
        start, end = (8 + header_len + o for o in info["data_offsets"])
        if ranges and ranges[-1][1] == start:
            ranges[-1][1] = end
        else:
            ranges.append([start, end])
    return [
        (path, pos, min(pos + _PREFETCH_CHUNK, end))
        for start, end in ranges
        for pos in range(start, end, _PREFETCH_CHUNK)
    ]


def _read(chunk: tuple[str, int, int]) -> None:
    path, start, end = chunk
    fd = os.open(path, os.O_RDONLY)
    try:
        os.pread(fd, end - start, start)
    finally:
        os.close(fd)


def _prefetch_files(model: str, revision: str | None) -> None:
    if not os.path.isdir(model):
        from huggingface_hub import snapshot_download

        try:
            model = snapshot_download(model, revision=revision, local_files_only=True)
        except Exception:
            logger.info("Elastic EP disk load: no local checkpoint to prefetch")
            return
    files = glob.glob(os.path.join(model, "*.safetensors"))
    start = time.perf_counter()
    with ThreadPoolExecutor(8) as pool:
        chunks = [c for cs in pool.map(_read_ranges, files) for c in cs]
        list(pool.map(_read, chunks))
    logger.info(
        "Elastic EP disk load: prefetched %.2f GiB in %.1f s",
        sum(end - begin for _, begin, end in chunks) / 2**30,
        time.perf_counter() - start,
    )


def start_prefetch(model: str, revision: str | None) -> None:
    """Read the bytes the disk load needs into the page cache, in the
    background, while the new worker starts up."""
    global _prefetch
    _prefetch = threading.Thread(
        target=_prefetch_files, args=(model, revision), daemon=True
    )
    _prefetch.start()


def wait_prefetch() -> None:
    if _prefetch is not None:
        _prefetch.join()
