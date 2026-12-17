# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in routed-expert load counting for DeepSeek-V4.1 on the AITER MegaMoE
experts (`VLLM_DSV41_EXPERT_COUNTS=<dir>`; unset, nothing imports this
module), the input of `expert_placement_plan`.

Every MoE layer adds its routed (token, expert) pairs, the logical ids the
router chose (before EPLB's replica mapping or the shared-expert append), into
one persistent int64 GPU buffer `[2 kinds, 64 layers, 384 experts]` with one
Triton launch, so it is CUDA graph safe and is replayed with the graphs. Rows
that the forward context marks as CUDA graph or DP padding and ids < 0 are not
counted. The kind (0: decode-only step, 1: a step that carries prefill tokens)
is a device scalar that `ExpertCountsModelState` writes before every step.

The first step after CUDA graph capture zeroes the buffer, which drops the
profile, warm-up and capture traffic. Every `DUMP_INTERVAL_S` a step copies the
buffer to pinned host memory on its own stream (no synchronization), and a
later step writes `<dir>/expert_counts_dp<rank>.npz` once the copy is done; the
last counts are also written at exit.
"""

import atexit
import os
import time

import numpy as np
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.model_executor.models.utils import extract_layer_index
from vllm.models.deepseek_v41.amd.model_state import DeepseekV41RocmModelState
from vllm.triton_utils import tl, triton
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache

logger = init_logger(__name__)

MAX_LAYERS = 64
MAX_EXPERTS = 384
DUMP_INTERVAL_S = 60.0
_KIND_STRIDE = MAX_LAYERS * MAX_EXPERTS
_BLOCK = 1024


# no integer specialization: a 1-row capture must not compile a new variant
@triton.jit(do_not_specialize=["n", "stride_row", "base"])
def _count_kernel(
    ids_ptr,
    pad_ptr,
    kind_ptr,
    buf_ptr,
    n,
    stride_row,
    base,
    K: tl.constexpr,
    HAS_PAD: tl.constexpr,
    KIND_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    o = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = o < n * K
    r = o // K
    e = tl.load(ids_ptr + r * stride_row + o % K, mask=m, other=-1).to(tl.int64)
    ok = m & (e >= 0)
    if HAS_PAD:
        ok = ok & (tl.load(pad_ptr + r, mask=m, other=1) == 0)
    kind = tl.load(kind_ptr).to(tl.int64)
    tl.atomic_add(
        buf_ptr + kind * KIND_STRIDE + base + e,
        tl.full([BLOCK], 1, tl.int64),
        mask=ok,
        sem="relaxed",
    )


class _State:
    def __init__(self) -> None:
        self.out_dir = ""
        self.dp_rank = 0
        # prefix -> (layer id, n_experts, topk), None for a layer not counted
        self.layers: dict[str, tuple[int, int, int] | None] = {}
        # layer id -> (layer id, n_experts, topk)
        self.slots: dict[int, tuple[int, int, int]] = {}
        self.buf: torch.Tensor | None = None
        self.kind: torch.Tensor | None = None
        self.host: torch.Tensor | None = None
        self.stream: torch.cuda.Stream | None = None
        self.copied: torch.Event | None = None
        self.steps = [0, 0]
        self.started = 0.0
        self.last_copy = 0.0
        # a CUDA graph capture ran: the next step starts counting from zero
        self.restart = True
        self.exit_registered = False


_S = _State()


def configure(out_dir: str, dp_rank: int) -> None:
    _S.out_dir = out_dir
    _S.dp_rank = dp_rank


def _alloc(device: torch.device) -> None:
    _S.buf = torch.zeros(2 * _KIND_STRIDE, dtype=torch.int64, device=device)
    _S.kind = torch.zeros(1, dtype=torch.int32, device=device)
    _S.host = torch.empty(2 * _KIND_STRIDE, dtype=torch.int64, pin_memory=True)
    _S.stream = torch.cuda.Stream(device)


def _register(prefix: str, n_experts: int, topk: int) -> tuple[int, int, int] | None:
    layer = extract_layer_index(prefix)
    st = None
    if 0 <= layer < MAX_LAYERS and layer not in _S.slots and n_experts <= MAX_EXPERTS:
        st = (layer, n_experts, topk)
        _S.slots[layer] = st
    else:
        logger.warning("expert counts: not counting %s (%d experts)", prefix, n_experts)
    _S.layers[prefix] = st
    return st


def count(prefix: str, n_experts: int, topk_ids: torch.Tensor) -> None:
    """Add one MoE layer's routed pairs (`topk_ids [rows, topk]`, logical ids)
    to its counters."""
    if prefix in _S.layers:
        st = _S.layers[prefix]
    else:
        st = _register(prefix, n_experts, topk_ids.shape[1])
    if st is None or topk_ids.shape[0] == 0:
        return
    capturing = torch.cuda.is_current_stream_capturing()
    if capturing:
        _S.restart = True
    if _S.buf is None:
        if capturing:
            return  # the eager profile run allocates first
        _alloc(topk_ids.device)
    assert _S.buf is not None and _S.kind is not None
    layer, _, topk = st
    m = topk_ids.shape[0]
    pad = get_moe_padding_mask(m)
    if topk_ids.stride(1) != 1:
        topk_ids = topk_ids.contiguous()
    _count_kernel[(triton.cdiv(m * topk, _BLOCK),)](
        topk_ids,
        topk_ids if pad is None else pad,
        _S.kind,
        _S.buf,
        m,
        topk_ids.stride(0),
        layer * MAX_EXPERTS,
        K=topk,
        HAS_PAD=pad is not None,
        KIND_STRIDE=_KIND_STRIDE,
        BLOCK=_BLOCK,
    )


def step_begin(has_prefill: bool) -> None:
    """Before every step's forward: select the decode or prefill counters and
    move the counts to the host now and then."""
    if torch.cuda.is_current_stream_capturing():
        return
    if _S.buf is None:
        _alloc(torch.device("cuda", torch.accelerator.current_device_index()))
    assert _S.buf is not None and _S.kind is not None
    now = time.time()
    if _S.restart:
        _S.restart = False
        _S.buf.zero_()
        _S.steps = [0, 0]
        _S.started = _S.last_copy = now
        _S.copied = None
        if not _S.exit_registered:
            atexit.register(_at_exit)
            _S.exit_registered = True
        logger.info(
            "expert counts: counting %d MoE layers into %s", len(_S.slots), _S.out_dir
        )
    if _S.copied is not None and _S.copied.query():
        assert _S.host is not None
        _S.copied = None
        _write(_S.host.numpy())
    elif _S.copied is None and now - _S.last_copy >= DUMP_INTERVAL_S:
        _copy_to_host()
        _S.last_copy = now
    kind = int(has_prefill)
    _S.kind.fill_(kind)
    _S.steps[kind] += 1


def _copy_to_host() -> None:
    assert _S.buf is not None and _S.host is not None and _S.stream is not None
    _S.stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(_S.stream):
        _S.host.copy_(_S.buf, non_blocking=True)
        _S.copied = torch.cuda.Event()
        _S.copied.record()


def snapshot(counts: np.ndarray) -> dict[str, np.ndarray]:
    """The arrays of the dump file for the flat counts buffer. Backbone layers
    (the largest expert count) are `counts*`, the others (the DSpark draft)
    `draft_counts*`."""
    c = counts.reshape(2, MAX_LAYERS, MAX_EXPERTS)
    slots = sorted(_S.slots)
    n_max = max((_S.slots[s][1] for s in slots), default=0)
    out: dict[str, np.ndarray] = {}
    for key, sel in (
        ("", [s for s in slots if _S.slots[s][1] == n_max]),
        ("draft_", [s for s in slots if _S.slots[s][1] != n_max]),
    ):
        n = _S.slots[sel[0]][1] if sel else 0
        topk = _S.slots[sel[0]][2] if sel else 1
        dec, pre = c[0][sel, :n], c[1][sel, :n]
        out[key + "counts"] = dec + pre
        out[key + "counts_decode"] = dec
        out[key + "counts_prefill"] = pre
        out[key + "layer_ids"] = np.array(sel, dtype=np.int64)
        out[key + "topk"] = np.int64(topk)
        out[key + "tokens_decode"] = dec.sum(1) // topk
        out[key + "tokens_prefill"] = pre.sum(1) // topk
    out["steps_decode"] = np.int64(_S.steps[0])
    out["steps_prefill"] = np.int64(_S.steps[1])
    out["dp_rank"] = np.int64(_S.dp_rank)
    out["elapsed_s"] = np.float64(time.time() - _S.started)
    return out


def _write(counts: np.ndarray) -> str | None:
    """Write `<dir>/expert_counts_dp<rank>.npz` atomically."""
    if not _S.out_dir:
        return None
    os.makedirs(_S.out_dir, exist_ok=True)
    path = os.path.join(_S.out_dir, f"expert_counts_dp{_S.dp_rank}.npz")
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        np.savez(f, **snapshot(counts))
    os.replace(tmp, path)
    return path


def _at_exit() -> None:
    if _S.buf is None:
        return
    try:
        _write(_S.buf.cpu().numpy())
    except Exception as e:
        logger.warning("expert counts: final dump failed: %s", e)


class ExpertCountsModelState(DeepseekV41RocmModelState):
    """`DeepseekV41RocmModelState` that also tells the counters whether the step
    carries prefill tokens."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        configure(
            envs.VLLM_DSV41_EXPERT_COUNTS,
            vllm_config.parallel_config.data_parallel_rank,
        )

    def preprocess_state(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: KVCacheConfig,
        num_computed_tokens: torch.Tensor,
    ) -> None:
        super().preprocess_state(
            input_batch, block_tables, kv_cache_config, num_computed_tokens
        )
        step_begin(input_batch.has_prefill)
