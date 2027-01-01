# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bind one captured TP8 indexer call to its folded DSA consumer in K2.

The runner owns two uncached rows per rank. Each aligned dword combines
its signed index and generation. A rank can reuse slot n for n+2 only
after reading every peer's n+1. Those peers cannot publish n+1 until
their stream has consumed n. This requires identical, serialized launch
order across ranks, just like the runner's other tagged mailboxes.
"""

import ctypes
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd import compact_topk as selector
from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree

logger = init_logger(__name__)
ROW_BYTES = 2 * 2048 * 4
_FUSED_BYTES = selector._WORKSPACE_BYTES + 2 * 12288 * 8


def _fused_available() -> bool:
    """Require the extended workspace ABI before agreeing on fused launches."""
    lib = selector._library()
    size = getattr(lib, "k31_pair4_fused_workspace_size", None)
    if size is None or not hasattr(lib, "k31_pair4_fused_publish"):
        return False
    size.argtypes = []
    size.restype = ctypes.c_size_t
    return size() == _FUSED_BYTES


class PullRows:
    """No private IPC mapping. The runner zeroes, exchanges and closes peers."""

    def __init__(self, runner, *, pair4: bool = False, fused: bool = False):
        assert runner.world == 8 and runner.dcp == 1
        offset = runner.pull_offset
        assert offset is not None and offset % 256 == 0
        assert offset + ROW_BYTES <= runner.peers.bytes.numel()
        self.rank = runner.rank
        self.fused = fused
        self.local = runner.peers.local + offset
        device = runner.epoch.device
        self.words = torch.zeros(17, device=device, dtype=torch.int32)
        self.words[:16].view(torch.int64).copy_(runner.peers.addresses + offset)
        # words[16] is a generation shared by all layers and all replays.
        lib = selector._library()
        if lib is None:
            raise RuntimeError("Missing compact_topk library")
        if fused:
            if not pair4 or not _fused_available():
                raise RuntimeError("Incompatible fused Pair4 selector")
            self.publish = lib.k31_pair4_fused_publish
        else:
            self.publish = lib.k31_pair4_publish if pair4 else lib.k31_mid16h8_publish
        self.publish.argtypes = [ctypes.c_void_p] * 6
        self.publish.restype = ctypes.c_int
        # Pair4 consumes the counters and pilot slots on its first launch.
        # The fused kernel clears the opposite bank on each serialized call.
        # Never restart words[16] independently of its zeroed workspace.
        allocate = torch.zeros if pair4 else torch.empty
        self.workspace = allocate(
            _FUSED_BYTES if fused else selector._WORKSPACE_BYTES,
            device=device,
            dtype=torch.uint8,
        )
        if self.local % 4 or self.workspace.data_ptr() % 256:
            raise RuntimeError("Misaligned peer or selector buffer")


@dataclass
class _Call:
    state: PullRows
    destination: int
    stream: int
    published: bool = False
    defer: bool = False
    pending: tuple[torch.Tensor, torch.Tensor] | None = None

    def finish(self, dsa_in, inline: bool):
        """Transfer both tensor owners to DsaEntry or publish before ordinary K2."""
        if (
            self.pending is None
            or self.published
            or dsa_in["pull_metadata"] is not self.state.words
            or not torch.cuda.is_current_stream_capturing()
            or torch.cuda.current_stream().cuda_stream != self.stream
        ):
            raise RuntimeError("Kimi inline row changed before K2")
        logits, ends = self.pending
        if inline:
            dsa_in["inline_pair4"] = (
                logits,
                ends,
                self.state.workspace,
                self.state.local,
            )
        else:
            _publish(self, logits, ends)
        self.pending = None


_active: ContextVar[_Call | None] = ContextVar("k31_dsa_pull", default=None)


@contextmanager
def capture(state, selected):
    """Scope the producer to the immediate D1a → K2 call on this stream."""
    assert torch.cuda.is_current_stream_capturing() and _active.get() is None
    call = _Call(state, selected.data_ptr(), torch.cuda.current_stream().cuda_stream)
    token = _active.set(call)
    try:
        yield call
    finally:
        _active.reset(token)


def try_publish(group, logits, ends, selected, max_model_len) -> bool:
    """Return False only before launching anything. No fallback on partial IPC."""
    call = _active.get()
    if call is None or max_model_len != 1048576:
        return False
    state = call.state
    if not (
        group.world_size == 8
        and group.rank_in_group == state.rank
        and selected.data_ptr() == call.destination
        and selected.shape == (8, 2048)
        and selected.dtype == torch.int32
        and selected.is_contiguous()
        and logits.device == ends.device == selected.device == state.words.device
        and logits.shape in ((1, 1048576), (1, 1049600))
        and logits.dtype == torch.float32
        and logits.stride() == (logits.shape[1], 1)
        and logits.data_ptr() % 16 == 0
        and ends.dtype == torch.int32
        and ends.shape == (1,)
        and ends.is_contiguous()
    ):
        return False
    if (
        call.published
        or call.pending is not None
        or not torch.cuda.is_current_stream_capturing()
        or torch.cuda.current_stream().cuda_stream != call.stream
    ):
        raise RuntimeError("K2 pull requires a single producer on the capture stream")
    if call.defer and state.fused:
        call.pending = (logits, ends)
    elif state.fused:
        from vllm.models.kimi_k3.amd.specialized_decode.levers import context_cat

        # Enter the branch only after admission and always rejoin before K2.
        with context_cat.overlap(call):
            _publish(call, logits, ends)
    else:
        _publish(call, logits, ends)
    return True


def _publish(call, logits, ends):
    state = call.state
    status = state.publish(
        logits.data_ptr(),
        ends.data_ptr(),
        state.local,
        state.words.data_ptr() + 64,
        state.workspace.data_ptr(),
        call.stream,
    )
    if status:
        raise RuntimeError(f"TP8 K2 index publication failed with HIP error {status}")
    call.published = True


def supports(layer, runner):
    """All consumers of the shared top-k must recompute their own row."""
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.dsa import DsaM1Layer

    if type(layer) is not DsaM1Layer or layer.key is None:
        return False
    key = layer.key
    w = layer.wrapper
    return (
        runner.world == 8
        and runner.dcp == 1
        and runner.num_spec == 7
        and layer.width == layer.q == key.tokens == 8
        and layer.pre
        and layer.idx
        and not w.skip_topk
        and w.indexer.topk_indices_buffer is w.mla_attn.impl.topk_indices_buffer
        and layer.front is None
        and len(layer.chunks) == 1
        and key.fold
        and not key.standalone
        and not key.has_invalid
        and not key.part_fp32
        and key.groups == 1
        and key.qlen == 0
        and key.splits == 16
        and key.chunk == key.tile == 128
        and key.ibatch == 3
    )


def configure(runner, layers, group):
    """Precompile the optional K2 builds before capture, with TP consensus."""
    from vllm.models.kimi_k3.amd.specialized_decode.levers import (
        SAMPLED_TOPK,
        lever_on,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer as k2
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import (
        _k2_key,
        compile_build,
        k2_opt,
    )

    enabled = all(
        os.getenv(flag) == "1"
        for flag in (
            "K31_K2_PULL",
            "K31_INDEX_TP8",
            "K31_INDEX_DIRECT",
            "K31_COMPACT_TOPK",
        )
    )
    if not tp_agree(enabled, group):
        return
    # An older library, or one rank without the flag, keeps all publishers
    # on the original K2 path. Do this collective before rank-local setup.
    pair4 = tp_agree(
        os.getenv("K31_PAIR4") == "1"
        and hasattr(selector._library(), "k31_pair4_publish"),
        group,
    )
    # Only enter the second vote after unanimous Pair4 admission.
    fused = pair4 and tp_agree(
        os.getenv("K31_PAIR4_FUSED") == "1" and _fused_available(), group
    )
    rows = None
    try:
        by = [layers[i] for i in runner.dsa_layers]
        if (
            by
            and all(supports(x, runner) for x in by)
            and not runner.fault
            and runner.akr_k2 is None
            and runner.k2_tl is None
            and lever_on(SAMPLED_TOPK)
            and k2_opt() & k2.OPT_WAITS
            and selector._gfx950(runner.epoch.device)
        ):
            keys = set()
            for x in by:
                k = _k2_key(x.layer, runner, 8, False, True, x.key, uv_bf16=True)
                keys.add(replace(k, dsa_pull=True))
                if x.next_run is not None:
                    keys.add(replace(k, dsa_pull=True, reduce=False))
            candidate = PullRows(runner, pair4=pair4, fused=fused)
            for key in keys:
                compile_build(key)
            torch.accelerator.synchronize()
            rows = candidate
    except Exception as exc:
        logger.warning("K2 index pull unavailable (%s)", exc)
    if tp_agree(rows is not None, group):
        runner.pull = rows
        logger.info(
            "TP8 K2 index pull prepared for seven draft tokens with %s",
            "pair4-fused" if fused else "pair4" if pair4 else "mid16h8",
        )
    else:
        logger.warning("K2 index pull unavailable on one or more ranks")
