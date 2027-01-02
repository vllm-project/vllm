# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# ruff: noqa: E501
"""Host side of the small-M NVFP4 MoE engines: compile specs, scratch, launch.

Engine-neutral: every input is a torch tensor or a Python scalar; the serving engine's
glue extracts them from its MoE layer, compiles the specs through its own compile cache
and calls `SmallMMoe`. A verify batch is `rows_per_request` (1..4 rows per request,
request-major, at most 4 requests):

* one request (M <= 4): the one-request engine (mode `g1`);
* two requests (M <= 8): the two-request engine (mode `g2`);
* three or four requests (M <= 16): the four-request engine (`engine16`).

`what`: bit 0 runs the engine (it writes `partials` / `shared_partials` and the
slot records), bit 1 the finalize (`out[M, 6144]` BF16: the layer's un-reduced MoE
output). With bit 1 clear the scratch buffers are the output (the deferred-finalize
ABI: `partials` `[4][M][8][6144]` FP32, `shared_partials` `[4][M][6144]` FP32,
`slot_ids` / `slot_weights` / `slot_scales` `[M][8]`, row stride M, a slot id < 0
is skipped)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from . import schedule as S
from .constants import HIDDEN, MAX_ROWS, NUM_EXPERTS, SHARED_PARTS, TOP_K

MAX_REQUESTS = 4
REQUEST_ROWS = 4
MIN_CLUSTERS_SHARED = 8


@dataclass
class LayerTensors:
    """One layer's tensors as the engines read them (views of the engine's processed
    weights, plus the derived forms). FC2 is read from `fc2_records` (records form) or,
    by an engine compiled with `fc2_inplace`, in place from `w2` / `w2_scales`
    (the records are then not needed: `fc2_records` may be None)."""

    w13: (
        torch.Tensor
    )  # uint8 [256, 512, 3072]: processed FC1 weights (gated rows, block-32 shuffled)
    w13_scales: torch.Tensor  # uint8 [256, 512 * 384]: processed FC1 block scales
    # uint8 [256, 4, 4, 3 * 18432] (weights.fc2_records) or None (in-place FC2)
    fc2_records: torch.Tensor | None
    # uint8 [4, 4, 18 * 32768] (weights.shared_pack) or None
    shared_pack: torch.Tensor | None
    g1_alpha: torch.Tensor  # FP32 [256]: FC1 input scale x per-expert weight scale 2
    g2_alpha: torch.Tensor  # FP32 [256]
    gs1: float  # 1 / FC1 input scale
    gs2: float  # 1 / FC2 input scale
    # in-place FC2: uint8 [256, 6144, 128] processed FC2 weights (32-row shuffled) and
    # uint8 [256, 6144 * 16] processed FC2 block scales
    w2: torch.Tensor | None = None
    w2_scales: torch.Tensor | None = None

    def check(self) -> None:
        def need(ok: bool, what: str) -> None:
            if not ok:
                raise ValueError(f"small-M MoE: {what}")

        need(
            self.fc2_records is not None
            or (self.w2 is not None and self.w2_scales is not None),
            "needs fc2_records or (in-place FC2) w2 and w2_scales",
        )
        tensors = [
            ("w13", self.w13, (NUM_EXPERTS, 512, 3072)),
            ("w13_scales", self.w13_scales, (NUM_EXPERTS, 512 * 384)),
            ("fc2_records", self.fc2_records, (NUM_EXPERTS, 4, 4, 3 * 18432)),
            ("w2", self.w2, (NUM_EXPERTS, HIDDEN, 128)),
            ("w2_scales", self.w2_scales, (NUM_EXPERTS, HIDDEN * 16)),
        ]
        for name, t, shape in tensors:
            if t is None:
                continue
            need(
                t.dtype == torch.uint8
                and tuple(t.shape) == shape
                and t.is_contiguous(),
                f"{name} must be contiguous uint8 {shape}, "
                f"got {t.dtype} {tuple(t.shape)}",
            )
            need(
                t.is_cuda and t.data_ptr() % 16 == 0,
                f"{name} must be a 16-byte aligned CUDA tensor",
            )
        if self.shared_pack is not None:
            sp = self.shared_pack
            need(
                sp.dtype == torch.uint8
                and sp.numel() == 4 * 4 * 18 * 32768
                and sp.is_contiguous()
                and sp.data_ptr() % 16 == 0,
                "shared_pack must be contiguous 16-byte aligned uint8 [4, 4, 589824]",
            )
        for name, t in (("g1_alpha", self.g1_alpha), ("g2_alpha", self.g2_alpha)):
            need(
                t.dtype == torch.float32
                and tuple(t.shape) == (NUM_EXPERTS,)
                and t.is_contiguous(),
                f"{name} must be contiguous FP32 [{NUM_EXPERTS}]",
            )


class Scratch:
    """Engine outputs / finalize inputs for up to 16 rows (one set, reused in stream
    order)."""

    def __init__(self, device: torch.device) -> None:
        f32, i32 = torch.float32, torch.int32
        self.partials = torch.empty(
            4 * MAX_ROWS * TOP_K * HIDDEN, dtype=f32, device=device
        )
        self.shared_partials = torch.empty(
            SHARED_PARTS * MAX_ROWS * HIDDEN, dtype=f32, device=device
        )
        self.slot_ids = torch.empty(MAX_ROWS * TOP_K, dtype=i32, device=device)
        self.slot_weights = torch.empty(MAX_ROWS * TOP_K, dtype=f32, device=device)
        self.slot_scales = torch.empty(MAX_ROWS * TOP_K, dtype=f32, device=device)
        self.err = torch.zeros(1, dtype=i32, device=device)


def mode_for(rows_per_request: Sequence[int]) -> str:
    n = len(rows_per_request)
    if not 1 <= n <= MAX_REQUESTS or any(
        not 1 <= int(r) <= REQUEST_ROWS for r in rows_per_request
    ):
        raise ValueError(
            "small-M MoE: need 1..4 requests of 1..4 rows, "
            f"got {tuple(rows_per_request)}"
        )
    return "g1" if n == 1 else "g2" if n == 2 else "g4"


def pack_rows(rows_per_request: Sequence[int]) -> int:
    """The four-request engine's per-request row word: rows of request q in byte q."""
    v = 0
    for q, r in enumerate(rows_per_request):
        v |= int(r) << (8 * q)
    return v


def default_clusters(device: torch.device | None = None) -> int:
    """Co-resident 4-CTA clusters at one CTA per SM (the engines' occupancy: each uses
    nearly all of an SM's shared memory) on `device` (default: the current one)."""
    import cutlass.utils

    index = (
        torch.accelerator.current_device_index()
        if device is None
        else torch.device(device).index
    )
    # the device's primary context is current on this thread
    torch.accelerator.synchronize(index)
    return int(cutlass.utils.HardwareInfo(index).get_max_active_clusters(4))


def compile_specs(
    shared: bool = True, fc2_inplace: bool = False
) -> dict[str, tuple[object, tuple]]:
    """The served compile units: name -> (kernel object, example arguments for
    `cute.compile`). `fc2_inplace`: the engines read FC2 in place from the processed
    w2 instead of from records (same call ABI; `SmallMMoe` must be told the same)."""
    from cutlass import Float32, Int32, Int64
    from cutlass.cute.runtime import make_fake_stream

    from .engine import Nvfp4MoeSmallM
    from .engine16 import Nvfp4MoeSmallM16
    from .finalize import MoeFinalize
    from .routing import MoeRouteTop8

    z = Int64(0)
    one = Float32(1.0)

    def eng(m: int, split: int) -> tuple:
        return (
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            one,
            one,
            Int32(m),
            Int32(split),
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            Int32(33),
            make_fake_stream(),
        )

    return {
        "g1": (Nvfp4MoeSmallM("g1", shared, fc2_inplace=fc2_inplace), eng(4, 4)),
        "g2": (Nvfp4MoeSmallM("g2", shared, fc2_inplace=fc2_inplace), eng(8, 4)),
        "g4": (
            Nvfp4MoeSmallM16(shared, fc2_inplace=fc2_inplace),
            eng(16, pack_rows((4, 4, 4, 4))),
        ),
        "finalize": (
            MoeFinalize(shared),
            (z, z, z, z, z, z, Int32(1), make_fake_stream()),
        ),
        "route": (
            MoeRouteTop8(),
            (z, z, Float32(2.5), z, z, Int32(1), make_fake_stream()),
        ),
    }


class SmallMMoe:
    """Launches the compiled engines on one device.

    `compiled`: name -> compiled callable for the names of `compile_specs`;
    `nclusters`: the engine grid in 4-CTA clusters (at least 31; with fewer, the
    schedule tables do not fit and the constructor raises `ValueError`; the
    co-resident maximum from the occupancy query is the fast one); `fc2_inplace`:
    the engines were compiled with it (`compile_specs`)."""

    def __init__(
        self,
        compiled: dict[str, Callable],
        nclusters: int,
        device: torch.device,
        shared: bool = True,
        fc2_inplace: bool = False,
    ) -> None:
        if shared and nclusters < MIN_CLUSTERS_SHARED:
            raise ValueError(
                "small-M MoE: the in-engine shared expert needs "
                f">= {MIN_CLUSTERS_SHARED} clusters"
            )
        self.fn = compiled
        self.nclusters = nclusters
        self.shared = shared
        self.fc2_inplace = fc2_inplace
        self.device = device
        self.scratch = Scratch(device)
        self.tables = {}
        for mode, build in (("g1", S.g1_table), ("g2", S.g2_table), ("g4", S.g4_table)):
            for nc in sorted({nclusters, min(nclusters, 32)}):
                self.tables[(mode, nc)] = build(nc, shared).to(device)

    def clusters(self, mode: str, rows: int) -> int:
        return min(self.nclusters, 32) if mode == "g1" and rows == 1 else self.nclusters

    def __call__(
        self,
        layer: LayerTensors,
        x: torch.Tensor,
        ids: torch.Tensor,
        topw: torch.Tensor,
        rows_per_request: Sequence[int],
        out: torch.Tensor | None = None,
        what: int = 3,
    ) -> torch.Tensor | None:
        import cuda.bindings.driver as cuda
        from cutlass import Float32, Int32, Int64

        mode = mode_for(rows_per_request)
        m = sum(int(r) for r in rows_per_request)
        if (
            x.dtype != torch.bfloat16
            or tuple(x.shape) != (m, HIDDEN)
            or not x.is_contiguous()
            or ids.dtype != torch.int32
            or tuple(ids.shape) != (m, TOP_K)
            or not ids.is_contiguous()
            or topw.dtype != torch.float32
            or tuple(topw.shape) != (m, TOP_K)
            or not topw.is_contiguous()
        ):
            raise ValueError(
                "small-M MoE: x bf16 [M, 6144], ids int32 [M, 8], "
                "weights fp32 [M, 8], contiguous"
            )
        if self.shared and layer.shared_pack is None:
            raise ValueError(
                "small-M MoE: this launcher runs the shared expert; "
                "the layer has no shared pack"
            )
        if what & 2 and (
            out is None
            or out.dtype != torch.bfloat16
            or tuple(out.shape) != (m, HIDDEN)
            or not out.is_contiguous()
        ):
            raise ValueError("small-M MoE: out must be contiguous bf16 [M, 6144]")
        if self.fc2_inplace:
            if layer.w2 is None or layer.w2_scales is None:
                raise ValueError(
                    "small-M MoE: the in-place FC2 engine needs w2 and w2_scales"
                )
            fc2a, fc2b = layer.w2, layer.w2_scales
        else:
            if layer.fc2_records is None:
                raise ValueError("small-M MoE: the records engine needs fc2_records")
            fc2a, fc2b = layer.fc2_records, None
        sc = self.scratch
        nc = self.clusters(mode, m)
        split = (
            m
            if mode == "g1"
            else int(rows_per_request[0])
            if mode == "g2"
            else pack_rows(rows_per_request)
        )
        stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)

        def p(t):
            return Int64(t.data_ptr() if t is not None else 0)

        if what & 1:
            self.fn[mode](
                p(layer.w13),
                p(x),
                p(ids),
                p(topw),
                p(layer.shared_pack if self.shared else None),
                p(layer.g1_alpha),
                p(layer.g2_alpha),
                Float32(layer.gs1),
                Float32(layer.gs2),
                Int32(m),
                Int32(split),
                p(sc.err),
                p(self.tables[(mode, nc)]),
                p(sc.shared_partials),
                p(sc.partials),
                p(sc.slot_ids),
                p(sc.slot_weights),
                p(sc.slot_scales),
                p(layer.w13_scales),
                p(fc2a),
                p(fc2b),
                Int32(nc),
                stream,
            )
        if what & 2:
            self.fn["finalize"](
                p(sc.partials),
                p(sc.shared_partials if self.shared else None),
                p(sc.slot_ids),
                p(sc.slot_weights),
                p(sc.slot_scales),
                p(out),
                Int32(m),
                stream,
            )
        return out
