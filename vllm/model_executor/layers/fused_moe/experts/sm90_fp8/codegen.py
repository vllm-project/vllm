# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Generate one inline PTX region per tile height for the SM90 FP8 experts."""

from pathlib import Path
from typing import NamedTuple


class Projection(NamedTuple):
    down: bool
    width: int
    height: int
    step: int
    steps: int
    stages: int
    smem: int


UP = Projection(False, 176, 128, 128, 22, 5, 200704)
DOWN = Projection(True, 128, 192, 64, 11, 11, 231824)


def _multiply(s: Projection, m: int) -> str:
    # Keep accumulators in registers across all K steps. The only users before
    # wait_group 0 are WGMMA instructions with shared-memory descriptors.
    k, n = s.step, s.width
    count = m * n // 128
    args = []

    def arg(expr: str) -> str:
        args.append(f'"r"({expr})')
        return f"%{count + len(args) - 1}"

    wf = arg("addr(s.wf)")
    we = arg("addr(s.we)")
    turn = arg("addr(&s.turn[g])")
    slot = "0" if s.down else arg("(i*NK)%S")
    phase = arg("i&1" if s.down else "((i*NK)/S)&1")
    lane = arg("threadIdx.x%128")
    peer = arg("(blockIdx.x&1)^1")
    xb = arg("U(descriptor(s.x))")
    wb = arg("U(descriptor(s.w))")
    stripes, depth = m // 64, k // 32
    high = ((2 if s.down else 1) << 30) | (k // 2)
    p = [
        "{",
        ".reg .pred entry,ok,ready,leader,zero,acc,drop;",
        ".reg .b32 dxlo,dwlo,lo,hi,slot,phase,off,rbar,past,remote,tmp;",
        f".reg .b64 x<{stripes * depth}>,w<{depth}>;",
        f"mov.u32 slot, {slot};",
        f"mov.u32 phase, {phase};",
        f"and.b32 tmp, {lane}, 31;",
        "setp.eq.u32 leader, tmp, 0;",
        "setp.ne.u32 zero, 0, 0;",
        "setp.eq.u32 acc, 0, 0;",
        f"mov.b32 hi, {high:#x};",
    ]
    if s.down:
        xf = arg("addr(s.xf)")
        xe = arg("addr(s.xe)")
        xp = arg("t.visit&1")
        last = arg("t.last")
        enter = arg("t.first")
        p.extend(
            [
                f"setp.ne.u32 entry, {enter}, 0;",
                f"setp.ne.u32 drop, {last}, 0;",
                "and.pred drop, drop, leader;",
            ]
        )

    def wait(base: str, parity: str, label: str) -> None:
        # try_wait can time out on a subset of lanes. Vote before bra.uni.
        label = f"height{m}_{label}"
        p.extend(
            [
                f"add.u32 rbar, {base}, off;",
                f"{label}:",
                f"mbarrier.try_wait.parity.shared::cta.b64 ok, [rbar], {parity};",
                "vote.sync.all.pred ready, ok, 0xffffffff;",
                f"@!ready bra.uni {label};",
            ]
        )

    def release() -> None:
        p.extend(
            [
                f"add.u32 rbar, {we}, past;",
                "@leader mbarrier.arrive.shared::cta.b64 _, [rbar];",
                f"mapa.shared::cluster.u32 remote, rbar, {peer};",
                "@leader mbarrier.arrive.shared::cluster.b64 _, [remote];",
            ]
        )
        if s.down:
            p.extend(
                [
                    f"add.u32 rbar, {xe}, past;",
                    "@drop mbarrier.arrive.shared::cta.b64 _, [rbar];",
                ]
            )

    def descriptor(out: str, base: str, delta: int) -> None:
        # Offsets in 16-byte units fit below the descriptor stride bits.
        p.extend([f"add.u32 lo, {base}lo, {delta};", f"mov.b64 {out}, {{lo,hi}};"])

    for step in range(s.steps):
        if s.down:
            p.append(f"mov.u32 slot, {step};")
        elif step:
            p.extend(
                [
                    "add.u32 slot, slot, 1;",
                    f"setp.eq.u32 ok, slot, {s.stages};",
                    "selp.u32 slot, 0, slot, ok;",
                    "@ok xor.b32 phase, phase, 1;",
                ]
            )
        p.extend(
            [
                "shl.b32 off, slot, 3;",
                f"mad.lo.u32 dwlo, slot, {n * k // 16}, {wb};",
                f"mad.lo.u32 dxlo, slot, {s.height * k // 16}, {xb};",
            ]
        )
        issued = []
        for a in range(depth):
            descriptor(f"w{a}", "dw", a * 2)
            pred = "zero" if not a and not step else "acc"
            for h in range(stripes):
                q = a * stripes + h
                descriptor(f"x{q}", "dx", 64 * h * k // 16 + a * 2)
                regs = ",".join(f"%{h * n // 2 + b}" for b in range(n // 2))
                issued.append(
                    f"wgmma.mma_async.sync.aligned.m64n{n}k32.f32.e4m3.e4m3 "
                    f"{{{regs}}}, x{q}, w{a}, {pred}, 1, 1;"
                )
        if s.down:
            p.append(f"@!entry bra.uni reuse{m}_{step};")
            wait(xf, xp, f"xready{step}")
            p.append(f"reuse{m}_{step}:")
        wait(wf, "phase", f"wready{step}")
        if not step:
            p.append("wgmma.fence.sync.aligned;")
        p.extend(issued)
        p.append("wgmma.commit_group.sync.aligned;")
        if step == s.steps - 1:
            p.append(f"@leader mbarrier.arrive.shared::cta.b64 _, [{turn}];")
        if step:
            p.append("wgmma.wait_group.sync.aligned 1;")
            release()
        p.append("mov.u32 past, off;")
    p.append("wgmma.wait_group.sync.aligned 0;")
    release()
    p.append("}")
    outputs = ",".join(f'"=f"(a[{j}])' for j in range(count))
    lines = "\n".join(f'"{line}\\n"' for line in p)
    return (
        f"template<> D void multiply<{m}>(Shared &s,Tile t,int i,int g,float *a) {{\n"
        f'asm volatile(\n{lines}\n : {outputs} : {",".join(args)} : "memory");\n}}'
    )


def source(s: Projection) -> str:
    template = Path(__file__).with_name("expert.cu").read_text()
    prefix = (
        f"#define DOWN {int(s.down)}\n#define S {s.stages}\n"
        f"#define WIDTH {s.width}\n#define HEIGHT {s.height}\n"
        f"#define SHARED_BYTES {s.smem}\n"
    )
    parts = ["template<int M> D void multiply(Shared&,Tile,int,int,float*);"]
    parts.extend(_multiply(s, m) for m in range(64, s.height + 1, 64))
    return prefix + template.replace("// @WGMMA@", "\n".join(parts))
