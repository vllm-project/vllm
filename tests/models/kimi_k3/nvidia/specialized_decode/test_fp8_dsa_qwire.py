# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The FP8 query wire (VLLM_K31_DSA_FP8_QWIRE, default on) against the
BF16 wire at TP8+DCP8 (12 local heads of 96), on one GPU.

DCP8 is emulated: eight "ranks" run the real sender kernels (MlaQuery,
MlaQuery.tiled or the split query with MlaAbsorb, as compile_query selects them
at 12 heads under DCP8) on the same q_a rows with their own Q_B / W_UK slices.
Dev arm: BF16 rows -> the gathered BF16 wire -> the real receiver kernels
(dsa.wire_wait bounded and direct grids) -> FlashInfer's FP8 operand. Fix arm:
FP8 rows from the same senders -> the gathered FP8 mailbox. The operands must
be byte-equal (96 real heads), as must the KV rows the senders insert; eager and
CUDA-graph replays. The generic path's quantizer (_DecodeConcatQuantFP8) is
checked before vs after the gather the same way."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="the specialized decode kernels need SM100/SM103",
)

HEADS, DCP = 12, 8
GATE = HEADS * 128
PITCH = 2112 + GATE + 128 + 32
EPS = 1e-6
FP8_ROW = 576
ROWS = [1, 2, 3, 4, 6, 8, 12, 16, 20, 21, 24, 30, 36, 42, 48, 54, 60, 66, 72, 84, 96]
ROWS += [144, 192, 480]
DIRECT = (42, 48, 54, 60, 66, 72, 84, 96)


def _compile_sender(rows, specs, bf16_wire, cap):
    """compile_query exactly as the served (12, DCP8) shape selects it, without
    the multicast publish (dcp=0): `bf16_wire` forces dev's BF16 query rows."""
    import vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.query_stage as qs
    import vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.mla.query as mq
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import (
        fake,
    )

    def exchange(heads, dcp, fp8, *, nvfp4_kv):
        return bf16_wire and fp8 and not nvfp4_kv and heads == HEADS

    saved = qs.bf16_dsa_exchange, mq.bf16_dsa_exchange
    qs.bf16_dsa_exchange = mq.bf16_dsa_exchange = exchange
    try:
        fakes = tuple(
            fake(shape, stride, dtype, 16) for shape, stride, dtype in specs
        )
        device = torch.accelerator.current_device_index()
        if qs.runs_split(HEADS, rows, DCP, True):
            norm = qs.compile_norm(rows, HEADS, PITCH)
            absorb = qs.compile_absorb(
                rows, HEADS, PITCH, fakes, True, False, True, (0, 128, cap)
            )
            return qs.WideQuery(norm, absorb, qs.absorb_bmm(HEADS, rows))
        return qs.compile_query(
            rows,
            HEADS,
            PITCH,
            fakes,
            device,
            q_heads=128,
            fp8=True,
            overlap="serial",
            cap=cap,
        )
    finally:
        qs.bf16_dsa_exchange, mq.bf16_dsa_exchange = saved


def _layout(t):
    return tuple(t.shape), tuple(t.stride()), t.dtype


class _Rank:
    """One emulated DCP rank: its Q_B / W_UK slices, its MLA cache, its sender."""

    def __init__(self, r, rows, projected, q_norm, kv_norm, cap, bf16_wire, gen):
        from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import (
            to_cute,
        )

        bf, dev = torch.bfloat16, projected.device
        # Rank 0: large rows (E4M3 saturation past 448); rank 1: tiny rows
        # (E4M3 subnormals and flushes to +-0); the rest: served magnitudes.
        gain = {0: 400.0, 1: 1 / 300}.get(r, 1.0)
        self.q_b = (torch.randn(HEADS * 192, 1536, device=dev, generator=gen) / 40 * gain).to(bf)
        self.w_uk = (torch.randn(HEADS, 128, 512, device=dev, generator=gen) / 12).to(bf)
        blocks = max(4, -(-(rows + 1) // 64))
        self.cache = torch.zeros(blocks, 64, FP8_ROW, dtype=torch.uint8, device=dev)
        self.slots = torch.randperm(blocks * 64, device=dev, generator=gen)[:rows]
        self.query = torch.zeros(rows, HEADS, 576, device=dev, dtype=bf if bf16_wire else torch.uint8)
        self.q_c = torch.zeros(rows, 1536, device=dev, dtype=bf)
        self.rows_buf = torch.empty(rows, HEADS * 192, device=dev, dtype=bf)
        self.weights = (q_norm, kv_norm, self.q_b, self.w_uk)
        specs = tuple(_layout(t) for t in (*self.weights, self.cache))
        self.kernel = _compile_sender(rows, specs, bf16_wire, cap)
        self.unit = torch.ones(1, device=dev, dtype=torch.float32)
        self.projected = projected
        self.args = (to_cute(projected), *(to_cute(w) for w in self.weights), to_cute(self.cache))
        self.args += (to_cute(self.slots, 8), to_cute(self.unit, 4), to_cute(self.unit, 4))
        self.projection = None

    def run(self):
        import cutlass

        from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import (
            stream,
            to_cute,
        )
        from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.query_stage import (  # noqa: E501
            WideQuery,
            q_b_policies,
        )
        from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm.projection import (  # noqa: E501
            PreparedProjection,
        )

        s, eps = stream(self.projected.device), cutlass.Float32(EPS)
        k = self.kernel
        if isinstance(k, WideQuery):
            assert not k.bmm
            k.norm(to_cute(self.projected), to_cute(self.weights[0]), to_cute(self.q_c), eps, s)
            if self.projection is None:
                rows = self.projected.shape[0]
                self.projection = PreparedProjection(self.q_b, q_b_policies([rows], HEADS)).prepare()
            self.projection.run(self.q_c, self.rows_buf)
            args = (*self.args[:3], to_cute(self.rows_buf), *self.args[4:])
            k.absorb(*args, eps, to_cute(self.query), s)
        else:
            k(*self.args, eps, to_cute(self.query), to_cute(self.q_c), s)


def _arms(rows, seed):
    dev, bf = torch.device("cuda"), torch.bfloat16
    gen = torch.Generator(device=dev).manual_seed(1000 + rows + seed)
    cap = 96 if rows in DIRECT else max(64, rows + 1)
    projected = torch.randn(rows, PITCH, device=dev, dtype=bf, generator=gen)
    q_norm = (torch.rand(1536, device=dev, generator=gen) + 0.5).to(bf)
    kv_norm = (torch.rand(512, device=dev, generator=gen) + 0.5).to(bf)
    arms = {}
    for bf16_wire in (True, False):
        g = torch.Generator(device=dev).manual_seed(77 + rows + seed)
        arms[bf16_wire] = [
            _Rank(r, rows, projected, q_norm, kv_norm, cap, bf16_wire, g) for r in range(DCP)
        ]
    return projected, cap, arms


def _receivers(rows, cap):
    from types import SimpleNamespace

    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.wire_wait import (
        prepare_wire,
    )

    shape = (2, cap, 128, 576)
    dev = "cuda"
    out = {}
    unit = torch.ones(1, device=dev, dtype=torch.float32)
    kinds = [("bounded32", 32, False), ("bounded152", 152, False)]
    if rows in DIRECT:
        kinds.append(("direct", 32, True))
    for name, ctas, full in kinds:
        wire = torch.zeros(shape, dtype=torch.bfloat16, device=dev)
        local = torch.full(shape, 0x42, dtype=torch.uint8, device=dev)
        box = SimpleNamespace(q_wire=wire, q=local, heads=HEADS, size=DCP, cap=cap, q_heads=128, rank=DCP - 1)
        launch = prepare_wire(box, 0, rows, HEADS, True, unit, ctas, full=full)
        out[name] = (wire, local, launch)
    return out


def _step(rows, arms, receivers, mailbox):
    """Both arms' senders, the gathers (copies into head block r), receivers."""
    for r in range(DCP):
        arms[True][r].run()
        arms[False][r].run()
    for wire, _, launch in receivers.values():
        for r in range(DCP):
            wire[0, :rows, HEADS * r : HEADS * (r + 1)] = arms[True][r].query
        launch()
    for r in range(DCP):
        mailbox[:rows, HEADS * r : HEADS * (r + 1)] = arms[False][r].query


def _check(rows, arms, receivers, mailbox, tag):
    ref = mailbox[:rows, : DCP * HEADS]
    # The FP8 sentinel byte is never produced (satfinite), as QueryWait needs.
    assert not (ref == 0xFF).any(), tag
    for name, (wire, local, _) in receivers.items():
        got = local[0, :rows, : DCP * HEADS]
        diff = (got != ref).sum().item()
        assert diff == 0, f"{tag} {name}: {diff} operand bytes differ"
        assert (wire[0, :rows, : DCP * HEADS].view(torch.uint8) == 0xFF).all()
    for r in range(DCP):
        assert torch.equal(arms[True][r].cache, arms[False][r].cache), f"{tag} kv r{r}"
    return ref


@pytest.mark.parametrize("rows", ROWS)
def test_fp8_qwire_operand_bitwise(rows):
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("GB300 only")
    projected, cap, arms = _arms(rows, 0)
    receivers = _receivers(rows, cap)
    mailbox = torch.zeros(cap, 128, 576, dtype=torch.uint8, device="cuda")
    _step(rows, arms, receivers, mailbox)
    torch.accelerator.synchronize()
    ref = _check(rows, arms, receivers, mailbox, f"eager rows={rows}")
    # Saturated, subnormal and zero codes are all exercised.
    assert ((ref & 0x7F) == 0x7E).any() and ((ref & 0x78) == 0).any()
    print(f"P63 rows={rows} eager OK bytes={ref.numel()} receivers={list(receivers)}")

    # CUDA graph: capture the same step, replay on fresh q_a rows.
    g = torch.cuda.CUDAGraph()
    capture = torch.cuda.Stream()
    capture.wait_stream(torch.cuda.current_stream())
    with torch.cuda.graph(g, stream=capture):
        _step(rows, arms, receivers, mailbox)
    gen = torch.Generator(device="cuda").manual_seed(rows)
    for i in range(3):
        projected.copy_(torch.randn(projected.shape, device="cuda", generator=gen).to(projected.dtype))
        mailbox.zero_()
        for _, local, _ in receivers.values():
            local.fill_(0x42)
        g.replay()
        torch.accelerator.synchronize()
        _check(rows, arms, receivers, mailbox, f"graph{i} rows={rows}")
    print(f"P63 rows={rows} graph OK x3")


@pytest.mark.parametrize("rows", [1, 6, 48, 96])
def test_generic_quant_before_vs_after_gather(rows):
    """mla_attention's generic DCP path: dev quantizes the gathered BF16 heads
    (_quantize_received_query); the fix quantizes each rank's heads before the
    gather (the pre-bf5c491a5a _prepare_mqa_query). Same op, same scale."""
    from vllm.model_executor.layers.attention.mla_attention import (
        _DecodeConcatQuantFP8,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape

    from vllm.config import VllmConfig, set_current_vllm_config

    with set_current_vllm_config(VllmConfig()):
        op = _DecodeConcatQuantFP8(
            static=True, group_shape=GroupShape.PER_TENSOR, compile_native=True
        )
    gen = torch.Generator(device="cuda").manual_seed(rows)
    bf = torch.bfloat16
    scale = torch.ones(1, device="cuda", dtype=torch.float32)
    nope = [torch.randn(rows, HEADS, 512, device="cuda", generator=gen).mul(400.0 if r == 0 else 1.0).to(bf) for r in range(DCP)]
    pe = [torch.randn(rows, HEADS, 64, device="cuda", generator=gen).to(bf) for r in range(DCP)]
    fix = torch.cat([op(n, p, scale) for n, p in zip(nope, pe)], 1)
    gathered = torch.cat([torch.cat([n, p], -1) for n, p in zip(nope, pe)], 1)
    dev = op(gathered, gathered[..., :0], scale)
    assert torch.equal(fix.view(torch.uint8), dev.view(torch.uint8))


def test_switch_scope(monkeypatch):
    """The FP8 wire is the default and replaces the BF16 wire at (12, 8) only."""
    import vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.mla.query as mq

    ex = mq.bf16_dsa_exchange
    assert mq.FP8_QWIRE
    monkeypatch.setattr(mq, "FP8_QWIRE", False)
    assert ex(12, 8, True, nvfp4_kv=False) and ex(6, 16, True, nvfp4_kv=False)
    monkeypatch.setattr(mq, "FP8_QWIRE", True)
    assert not ex(12, 8, True, nvfp4_kv=False)
    assert ex(6, 16, True, nvfp4_kv=False)
    assert not ex(12, 8, True, nvfp4_kv=True) and not ex(12, 8, False, nvfp4_kv=False)
