# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501, E741
"""The launch state of the Qwen4-35B monokernel on one GPU: the scratch mailboxes,
the step epoch, the built kernels. Free of vLLM: `runtime` binds it to vLLM's
weights, caches and metadata."""

import inspect
import os
from pathlib import Path

import torch

from . import layout as LY
from .common import guard
from .common.peer import PeerBuffer
from .common.plan import BLOCKS
from .config import GDN_VAL_DIM, HIDDEN, MAX_L, MAX_R, MAX_T, MonoBuild


def no_capture(what: str) -> None:
    """Raise inside a CUDA graph capture: builds, binds and allocations run eagerly."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"Qwen4 monokernel: {what} inside a graph capture; vLLM warms every "
            "graph up eagerly before capturing it"
        )


def compile_only(launch) -> None:
    """Compile a launch for this process without running it (FlyDSL's compile-only
    mode, for the one call); the first real call then only loads the code."""
    from flydsl.utils.env import CompileEnvManager

    names = [n for n in inspect.signature(launch.func).parameters if n != "stream"]
    var = CompileEnvManager.options["compile_only"].env_var
    old = os.environ.get(var)
    os.environ[var] = "1"
    try:
        launch(*([0] * len(names)), stream=torch.cuda.current_stream())
    finally:
        if old is None:
            os.environ.pop(var, None)
        else:
            os.environ[var] = old


def ensure_writable_flydsl_cache() -> None:
    """Point FlyDSL at a writable cache (aiter sets a read-only one)."""
    cur = os.environ.get("FLYDSL_RUNTIME_CACHE_DIR")
    if cur and os.access(cur, os.W_OK):
        return
    path = Path.home() / ".flydsl" / "cache"
    path.mkdir(parents=True, exist_ok=True)
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = str(path)


def scratch_bytes(max_layers: int, nseg: int = LY.NSEG_MAX) -> int:
    """The scratch every launch of at most `max_layers` layers fits in (a launch
    only accepts pairs tagged with its own step and launch, so one scratch serves
    every width)."""
    # the widest launch: a QSA layer run whole (``att``) and the PLE block in front
    kinds = ("att",) + ("gdn",) * (max_layers - 1)
    return max(
        LY.scratch_layout(max_layers + 2, r * l, r, kinds, "ple", nseg)[1]
        for r in range(1, MAX_R + 1)
        for l in range(1, MAX_L + 1)
        if r * l <= MAX_T
    )


class MonoRunner:
    """Launches of up to `max_layers` layers a launch on one GPU."""

    def __init__(
        self,
        device,
        max_layers: int,
        deadline_s: float = 30.0,
        nseg: int = LY.NSEG_MAX,
    ):
        ensure_writable_flydsl_cache()
        self.device = torch.device(device)
        # every workgroup of a launch waits on the others, so all BLOCKS must be
        # resident (one a CU); with fewer CUs a launch would only end at its deadline
        cus = torch.cuda.get_device_properties(self.device).multi_processor_count
        if cus < BLOCKS:
            raise RuntimeError(
                f"Qwen4 monokernel: a launch needs {BLOCKS} CUs and this GPU has "
                f"{cus} (a partitioned GPU?)"
            )
        self.max_layers = int(max_layers)
        # word 0: the step epoch; the guard's deadline and error words follow
        self.epoch = torch.zeros(guard.GUARD_WORDS, dtype=torch.int32, device=device)
        self.set_deadline(deadline_s)
        # the hand-off mailboxes, uncached (a zeroed one-rank peer buffer): a consumer
        # reads a line at its home memory, not through the producer XCD's L2
        self._scratch = PeerBuffer(
            scratch_bytes(max_layers, nseg), None, 0, 1, self.device
        )
        self.scratch = self._scratch.bytes.view(torch.int32)
        self._kernels: dict = {}
        # flyc.compile'd launchers: an ordinary FlyDSL JIT call retraces the whole
        # kernel (~0.6 s a layer) before its cache lookup; a CompiledFunction does not
        self._compiled: dict = {}

    def set_deadline(self, seconds: float) -> None:
        """Every in-kernel wait's deadline."""
        ticks = guard.deadline_ticks(seconds)
        lo = ticks & 0xFFFFFFFF
        self.epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
        self.epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32

    def kernel(self, key: MonoBuild):
        """The launcher of `key`, built once (FlyDSL compiles it at its first call
        and keeps it in its disk cache)."""
        launch = self._kernels.get(key)
        if launch is None:
            no_capture(f"building {key}")
            if len(key.layers) > self.max_layers:
                raise ValueError(f"{key}: more than {self.max_layers} layers")
            from .kernel import build_qwen4_mono_kernel

            launch = self._kernels[key] = build_qwen4_mono_kernel(key)
        return launch

    def compile(self, key: MonoBuild) -> None:
        compile_only(self.kernel(key))

    def launch(
        self,
        key: MonoBuild,
        h_in: torch.Tensor,
        h_out: torch.Tensor,
        table: torch.Tensor,
        launch_id: int,
        blk: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
        inj: torch.Tensor | None = None,
        xout: torch.Tensor | None = None,
        injout: torch.Tensor | None = None,
    ) -> None:
        """One launch of `key` on the current stream: residual streams h_in -> h_out
        (bf16 [S, HC_DIM]), pointer table `table` (int64 [rows, N_PTR]),
        `launch_id` < LAUNCH_SLOTS (unique within a step). A plan that starts with
        `moe` takes the QSA layer's attention output `blk` (bf16 [S, HIDDEN]),
        one that starts with `qsa` the output before its gate and o_proj `blk`
        and the `gate` logits (bf16 [S, 4096]); both take its attention mix's
        injection logits `inj` (f32 [S, 4])."""
        if key.layers[0] not in ("gdn", "att"):
            width = HIDDEN if key.layers[0] == "moe" else GDN_VAL_DIM
            for t in (blk, gate) if key.layers[0] == "qsa" else (blk,):
                assert t is not None and t.dtype == torch.bfloat16 and t.is_contiguous()
                assert t.numel() == key.nreq * key.ntok * width
            assert (
                inj is not None and inj.dtype == torch.float32 and inj.is_contiguous()
            )
        if key.layers[-1] == "mix":
            # the next QSA layer's block input (bf16 [S, HIDDEN]) and injection
            # logits (f32 [S, 4])
            assert xout is not None and xout.dtype == torch.bfloat16
            assert injout is not None and injout.dtype == torch.float32
            assert xout.is_contiguous() and injout.is_contiguous()
        assert 0 <= launch_id < LY.LAUNCH_SLOTS
        args = (
            h_in.data_ptr(),
            h_out.data_ptr(),
            table.data_ptr(),
            self.scratch.data_ptr(),
            self.epoch.data_ptr(),
            launch_id,
            0 if blk is None else blk.data_ptr(),
            0 if gate is None else gate.data_ptr(),
            0 if inj is None else inj.data_ptr(),
            0 if xout is None else xout.data_ptr(),
            0 if injout is None else injout.data_ptr(),
            torch.cuda.current_stream(),
        )
        compiled = self._compiled.get(key)
        if compiled is not None:
            compiled(*args)
            return
        # the first launch of a key traces, loads (FlyDSL's disk cache) and runs it
        import flydsl.compiler as flyc

        no_capture(f"the first launch of {key}")
        compiled = flyc.compile(self.kernel(key), *args)
        if compiled is not None:
            self._compiled[key] = compiled

    def end_step(self) -> None:
        """After a step's last launch: the next step's tags."""
        self.epoch[:1].add_(1)

    def failed(self) -> bool:
        """Whether a wait gave up (host read; syncs)."""
        return bool(self.epoch[guard.ERR_DEADLINE].item() != 0)
