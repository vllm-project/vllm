# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP8 dense weights (`fp8_per_channel`, W8A16) in the Muse Spark monokernel.

A launch with e4m3 qkv / pooler / unpooler weights and fp32 row scales must
match the bf16 build run on the dequantized weights. The scales are powers of
two, so the dequantized weights are exact and the outputs differ only by MFMA
K-order rounding.

One rank of the TP = EP = 8 group runs on one GPU: its 8 peer pointers are 8
local buffers. A discovery launch finds the slots this rank writes (into its
own buffer and its pushes to the other ranks); every other slot is pre-filled
with the same tagged random data in each launch, standing in for the 7 other
ranks.
"""

import pytest
import torch

from vllm.platforms import current_platform


def _on_gfx950() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


if not _on_gfx950():
    pytest.skip("the monokernel builds target gfx950", allow_module_level=True)

from vllm.models.muse_spark.amd.mono.decoder import (  # noqa: E402
    K3_ROWS,
    K5_ROWS,
    built_buckets,
)
from vllm.models.muse_spark.amd.mono.kernels.k3 import (  # noqa: E402
    DM,
    EL,
    HID,
    INTER,
    POST_EPS,
    PRE_EPS,
    QKVG_ROWS,
    QROWS,
    TOPK,
    E,
    W,
)

EPOCH, LAYER = 5, 7
TAG = (EPOCH & 0x1FFFFFF) * 64 + LAYER + 1
# Peer regions that hold plain data; the others are (value, tag) word pairs.
PLAIN = {
    "k3": {"hraw"},
    "k5": {"op", "xin", "hraw", "moep", "moem", "yt", "xn", "sg"},
}
# Peer regions whose values are fp32 sums of squares, not bf16 pairs: compared as
# fp32 (`pushes32`), since read as bf16 pairs about 1 / 256 of the words decode
# to inf / nan whatever their size.
SUMSQ = {"k3": {"ssx"}, "k5": set()}


class Rank:
    """One rank's launch arguments, with the dense weights as e4m3 + scales
    and as their exact bf16 dequantization."""

    def __init__(
        self,
        kind: str,
        S: int,
        rank: int,
        next_rope: bool,
        ring1: int = 0,
        bf16_row: int = 0,
        last: bool = False,
        attn: str = "",
    ) -> None:
        from vllm.models.muse_spark.amd.mono.kernels import k3, k5

        self.kind, self.S, self.rank, self.next_rope = kind, S, rank, next_rope
        self.ring1, self.bf16_row, self.last = ring1, bf16_row, last
        self.attn = attn
        self.mod = k3 if kind == "k3" else k5
        dev = torch.device("cuda")
        g = torch.Generator(device=dev).manual_seed(1234)
        g_cpu = torch.Generator().manual_seed(1234)

        def rn(*shape, scale=1.0, dtype=torch.bfloat16):
            return (torch.randn(*shape, device=dev, generator=g) * scale).to(dtype)

        def fp8_weight(n, k):
            q = (torch.randn(n, k, device=dev, generator=g) * 8).clamp(-440, 440)
            q = q.to(torch.float8_e4m3fn)
            exp = torch.randint(-9, -5, (n,), device=dev, generator=g).float()
            scale = torch.pow(2.0, exp)
            deq = (q.float() * scale[:, None]).to(torch.bfloat16)
            return q, scale, deq

        def mxfp4(rows, k):
            data = torch.randint(
                0, 256, (EL, rows, k // 2), dtype=torch.uint8, generator=g_cpu
            )
            scales = torch.full((EL, rows, k // 32), 120, dtype=torch.uint8)
            return data.to(dev), scales.to(dev)

        def expert_weights(rows, k):
            """MXFP4 data and scales, or bf16 rows `bf16_row` elements apart."""
            if not bf16_row:
                return mxfp4(rows, k)
            return rn(EL, rows, bf16_row, scale=0.02)[..., :k], None

        self.dense = {
            "pre": fp8_weight(DM // W, HID),
            "pp": fp8_weight(HID // W, DM),
            "qkvg": fp8_weight(QKVG_ROWS, HID),
        }
        self.w_o = rn(HID, QROWS, scale=0.03)
        coef = lambda lo: torch.rand(HID, device=dev, generator=g) * 0.4 + lo  # noqa: E731
        self.alpha_a, self.beta_a, self.alpha, self.beta = (
            coef(0.6),
            coef(0.4),
            coef(0.6),
            coef(0.4),
        )
        norm = lambda n: (torch.rand(n, device=dev, generator=g) + 0.5).bfloat16()  # noqa: E731
        self.w_pffn, self.w_pff, self.w_in = norm(HID), norm(HID), norm(HID)
        self.w_pren, self.w_post = norm(DM), norm(DM)
        self.w_r = rn(EL, HID, scale=0.02, dtype=torch.float32)
        self.bias = rn(E, scale=0.01, dtype=torch.float32)
        if ring1:
            # EP ring1: every token takes the same 8 experts, two of rank r + 1
            # and one of each other rank but r, so rank r + 1 is the busiest and
            # rank r runs one of its experts from the copies (`replicas`).
            nxt = (rank + 1) % W
            hot = [nxt * EL, nxt * EL + 5]
            hot += [q * EL + 3 for q in range(W) if q not in (rank, nxt)]
            self.bias[hot] += 4.0
        else:
            # Route every token to this rank's experts (they read the pooler output).
            self.bias[rank * EL : (rank + 1) * EL] += 4.0
        self.experts, self.replicas = (
            (*expert_weights(2 * INTER, DM), *expert_weights(DM, INTER))
            for _ in range(2)
        )
        self.attn_o, self.attn_g = rn(S, QROWS), rn(S, QROWS)
        self.stream_in = rn(S, HID, dtype=torch.float32)
        self.part_in = rn(S, DM, scale=0.5)  # HM's output, HB's input
        self.kv_cache = torch.zeros(64, 16 // W, 16, 128, dtype=torch.bfloat16)
        self.kv_cache = self.kv_cache.to(dev)
        # e4m3 cache (uint8 storage) and its k / v scales (powers of two: the
        # insert's reciprocal is exact); the bf16 cache ignores the scales
        self.kv_cache8 = torch.zeros_like(self.kv_cache, dtype=torch.uint8)
        self.kv_scales = torch.tensor([0.5, 2.0], device=dev)
        self.slots = (torch.arange(S, device=dev) * 3 + 5).to(torch.int64)
        self.pos = (torch.arange(S, device=dev) + 1000).to(torch.int64)
        ang = torch.rand(4096, 32, device=dev, generator=g) * 6.28
        self.cos_sin = torch.cat([ang.cos(), ang.sin()], dim=1).contiguous()
        self.epoch = torch.tensor([EPOCH, 0, 0, 0], dtype=torch.int32, device=dev)
        self.timeline = torch.zeros(1 << 20, dtype=torch.int64, device=dev)

        if kind == "k3":
            self.play, pbytes = k3.peer_layout(S, W)
            self.slay, sbytes = k3.scratch_layout(S, W)
        else:
            bnd = k5.build_vllm(S=S, W=W).bnd
            self.play, pbytes = k5.peer_layout(S, W, bnd)
            self.slay, sbytes = k5.scratch_layout(S, W, bnd)
        self.health = torch.zeros(self.mod.HEALTH_WORDS, dtype=torch.int32, device=dev)
        self.peer = torch.zeros(W, pbytes // 4 + 64, dtype=torch.int32, device=dev)
        self.scratch = torch.zeros(sbytes // 4 + 64, dtype=torch.int32, device=dev)
        nw = self.peer.shape[1]
        tagged = torch.zeros(nw, dtype=torch.bool, device=dev)
        for name, (off, nbytes) in self.play.items():
            if name not in PLAIN[kind]:
                tagged[off // 4 : (off + nbytes) // 4] = True
        self.tagged = tagged
        sumsq = torch.zeros(nw, dtype=torch.bool, device=dev)
        for name in SUMSQ[kind]:
            off, nbytes = self.play[name]
            sumsq[off // 4 : (off + nbytes) // 4] = True
        self.sumsq = sumsq
        self.odd = (torch.arange(nw, device=dev) % 2) == 1
        self.launchers = {
            (fp8, kv8): self._build(fp8, kv8)
            for fp8 in (False, True)
            for kv8 in (False, True)
        }

    def _build(self, fp8: bool, kv_fp8: bool):
        extra: dict = {}
        if self.kind == "k3":
            extra = dict(
                ring1=self.ring1, bf16_row=self.bf16_row, last=self.last, attn=self.attn
            )
        key = self.mod.build_vllm(
            S=self.S, W=W, next_rope=self.next_rope, fp8=fp8, kv_fp8=kv_fp8, **extra
        )
        return self.mod.build(key)

    def _prefill(self, own: torch.Tensor | None, seed: int = 7) -> torch.Tensor:
        """Seeded data in every slot, tagged; with `own`, zeros (no tag) in this
        rank's own slots. Discovery (own None) sees the same data as the real
        launch, so the routing, and every slot whose index depends on it (the
        16-row in-stream combine's per-pick pushes), is the same in both."""
        shape = self.peer.shape
        g = torch.Generator(device="cuda").manual_seed(seed)

        def half():
            v = torch.rand(shape, device="cuda", generator=g) * 1.5 + 0.25
            return v.bfloat16().view(torch.int16).to(torch.int32) & 0xFFFF

        words = (half() << 16) | half()
        words[:, self.tagged & self.odd] = TAG
        if own is not None:
            words[own] = 0
        self.peer.copy_(words)
        return words

    def launch(
        self,
        fp8: bool,
        own: torch.Tensor | None = None,
        kv_fp8: bool = False,
        seed: int = 7,
    ) -> dict:
        S, dev = self.S, "cuda"
        before = self._prefill(own, seed)
        self.scratch.zero_()
        self.health.zero_()
        cache = self.kv_cache8 if kv_fp8 else self.kv_cache
        cache.zero_()
        wpre, wpp, wq = (self.dense[n][0 if fp8 else 2] for n in ("pre", "pp", "qkvg"))
        scales = (
            tuple(self.dense[n][1].data_ptr() for n in ("pre", "pp", "qkvg"))
            if fp8
            else (0, 0, 0)
        )
        peers = [self.peer[r].data_ptr() for r in range(W)]
        kv = (
            cache.data_ptr(),
            cache.stride(0),
            self.slots.data_ptr(),
            self.cos_sin.data_ptr(),
            self.pos.data_ptr(),
            *(self.kv_scales.data_ptr() + 4 * i for i in range(2)),
        )
        common = (
            self.scratch.data_ptr(),
            self.epoch.data_ptr(),
            self.health.data_ptr(),
            self.timeline.data_ptr(),
            *peers,
        )
        ha_w = (
            self.w_o,
            self.alpha_a,
            self.beta_a,
            self.w_pffn,
            self.w_r,
            self.bias,
            wpre,
            self.w_pren,
        )
        hb_w = (wpp, self.w_pff, self.alpha, self.beta, self.w_in, wq)
        if self.last:  # no next layer: its norm, QKV and KV are not read
            hb_w, kv = (*hb_w[:4], None, None), (0,) * len(kv)
        ptr = lambda ts: tuple(0 if t is None else t.data_ptr() for t in ts)  # noqa: E731
        stream = torch.cuda.current_stream()
        launcher = self.launchers[fp8, kv_fp8]
        bf16, f32 = torch.bfloat16, torch.float32
        if self.kind == "k3":
            out = {
                "stream": torch.zeros(S, HID, dtype=f32, device=dev),
                "xn": torch.zeros(S, HID, dtype=bf16, device=dev),
                "part": torch.zeros(S, DM, dtype=bf16, device=dev),
                "q": torch.zeros(S, QROWS, dtype=bf16, device=dev),
                "g": torch.zeros(S, QROWS, dtype=bf16, device=dev),
            }
            launcher(
                *ptr((self.attn_o, self.attn_g, self.stream_in)),
                *ptr(ha_w),
                *ptr(self.experts),
                self.w_post.data_ptr(),
                *ptr(hb_w),
                *ptr(out.values()),
                *kv,
                *common,
                LAYER,
                self.rank,
                QROWS,
                *ptr(self.replicas),
                self.experts[0].data_ptr(),
                *scales,
                stream=stream,
            )
        else:
            topk = 8
            out = {
                "h": torch.zeros(S, DM, dtype=bf16, device=dev),
                "ids": torch.zeros(S, topk, dtype=torch.int32, device=dev),
                "scores": torch.zeros(S, topk, dtype=f32, device=dev),
                "ts": torch.zeros(S, HID, dtype=f32, device=dev),
                "sfull": torch.zeros(S, HID, dtype=f32, device=dev),
                "q": torch.zeros(S, QROWS, dtype=bf16, device=dev),
                "g": torch.zeros(S, QROWS, dtype=bf16, device=dev),
            }
            launch_a, launch_b = launcher
            launch_a(
                *ptr((self.attn_o, self.attn_g, self.stream_in)),
                *ptr(ha_w),
                *ptr((out["h"], out["ids"], out["scores"])),
                *common,
                LAYER,
                self.rank,
                QROWS,
                1,
                S,
                *scales[:1],
                stream=stream,
            )
            launch_b(
                self.part_in.data_ptr(),
                *ptr(hb_w),
                *ptr((out["ts"], out["sfull"], out["q"], out["g"])),
                *kv,
                *common,
                LAYER,
                self.rank,
                HID,
                0,
                1,
                S,
                *scales[1:],
                stream=stream,
            )
        torch.accelerator.synchronize()
        out["kv"] = cache.clone()
        out["peer"] = self.peer.clone()
        out["before"] = before
        out["timed_out"] = int(self.health[0])
        return out

    def own_slots(self, res: dict) -> torch.Tensor:
        """The peer words a launch wrote (tagged regions: whole pairs)."""
        changed = res["peer"] != res["before"]
        pairs = changed.view(W, -1, 2).any(dim=2, keepdim=True).expand(-1, -1, 2)
        return torch.where(self.tagged[None, :], pairs.reshape(changed.shape), changed)

    def pushes(self, res: dict, own: torch.Tensor) -> torch.Tensor:
        """This rank's own peer values (tags dropped) as bf16 pairs."""
        mask = own & ~(self.tagged & self.odd)[None, :] & ~self.sumsq[None, :]
        return res["peer"][mask].contiguous().view(torch.bfloat16)

    def pushes32(self, res: dict, own: torch.Tensor) -> torch.Tensor:
        """This rank's own fp32 peer values (the sum-of-squares regions)."""
        mask = own & ~(self.tagged & self.odd)[None, :] & self.sumsq[None, :]
        return res["peer"][mask].contiguous().view(torch.float32)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    """Relative L2 distance over the finite values (the peer words are read as
    bf16 pairs, so fp32 words there can decode to inf / nan)."""
    a, b = a.float(), b.float()
    finite = torch.isfinite(b)
    assert torch.equal(torch.isfinite(a), finite)
    a, b = a[finite], b[finite]
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


OUTPUTS = {
    "k3": ("stream", "xn", "part", "q", "g", "kv"),
    "k5": ("h", "ids", "scores", "ts", "sfull", "q", "g", "kv"),
}


@pytest.mark.parametrize("next_rope", [True, False])
@pytest.mark.parametrize("S", built_buckets(K5_ROWS[-1], fp8=True))
def test_fp8_dense_launch_matches_bf16_on_dequantized_weights(S, next_rope) -> None:
    """Every FP8 build the decoder makes (K3, and HA + HB up to their cap)."""
    kind = "k3" if S in K3_ROWS else "k5"
    r = Rank(kind, S, 3 * S // 8 % W, next_rope)
    own = r.own_slots(r.launch(False)) | r.own_slots(r.launch(True))
    ref, fp8 = r.launch(False, own), r.launch(True, own)
    assert ref["timed_out"] == 0 and fp8["timed_out"] == 0

    for name in OUTPUTS[kind]:
        assert ref[name].float().norm() > 0, name
        assert _rel(fp8[name], ref[name]) < 1e-3, name
    if kind == "k3":
        # The QKV projection against a plain matmul: the o-gate rows on the next layer's
        # input. The launch projects two bf16 parts of that input and adds them.
        w = r.dense["qkvg"][2][-QROWS:].float()
        size = w.norm(dim=1)
        want = ref["xn"].float() @ w.T
        assert _rel(ref["g"].float() / size, want / size) < 1e-2
    assert _rel(r.pushes(fp8, own), r.pushes(ref, own)) < 1e-3
    if r.sumsq.any():
        assert _rel(r.pushes32(fp8, own), r.pushes32(ref, own)) < 1e-3

    # Each scale tensor is read: doubling every other row scale of one target
    # (the norms after each projection would cancel a uniform factor) moves the
    # output it feeds (in HA + HB, the pooler feeds HA's `h` only).
    for target in ("pre", "pp", "qkvg"):
        out = "h" if kind == "k5" and target == "pre" else "q"
        rows = r.dense[target][1][::2]
        rows.mul_(2.0)
        moved = r.launch(True, own)
        rows.div_(2.0)
        assert _rel(moved[out], ref[out]) > 1e-2, target


# Powers of two (the reciprocal is exact); the second pair saturates some of the
# keys and values at +-448.
KV_SCALES = [(0.5, 2.0), (2.0**-9, 2.0**-7)]


@pytest.mark.parametrize("k_scale, v_scale", KV_SCALES)
@pytest.mark.parametrize("fp8", [False, True], ids=["bf16-dense", "fp8-dense"])
@pytest.mark.parametrize("next_rope", [True, False])
@pytest.mark.parametrize("S", built_buckets(K5_ROWS[-1], fp8=True))
def test_fp8_kv_insert_matches_the_stock_insert(
    S, next_rope, fp8, k_scale, v_scale
) -> None:
    """The e4m3 pages a build stores hold a reference of vLLM's FP8 insert of
    the keys and values the bf16 build stores: bf16(x) * (1 / scale), saturated
    to +-448, rounded to nearest even e4m3 (the K and V halves of a token have
    their own scales)."""
    kind = "k3" if S in K3_ROWS else "k5"
    r = Rank(kind, S, 3 * S // 8 % W, next_rope)
    r.kv_scales.copy_(torch.tensor([k_scale, v_scale]))
    own = r.own_slots(r.launch(fp8)) | r.own_slots(r.launch(fp8, kv_fp8=True))
    ref, got = r.launch(fp8, own), r.launch(fp8, own, kv_fp8=True)
    assert ref["timed_out"] == 0 and got["timed_out"] == 0
    assert ref["kv"].float().norm() > 0

    kv = ref["kv"].float()
    scaled = torch.cat([kv[..., :64] * (1 / k_scale), kv[..., 64:] * (1 / v_scale)], -1)
    expected = scaled.clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    if k_scale < 0.01:  # the clamp is exercised
        assert (scaled.abs() > 448).any()
    assert got["kv"].dtype == torch.uint8
    assert torch.equal(got["kv"], expected)


@pytest.mark.parametrize("bf16_row", [0, DM + 128])
@pytest.mark.parametrize("S", K3_ROWS)
def test_fp8_dense_k3_ep_ring1_runs_the_copies(S, bf16_row) -> None:
    """EP ring1: with rank r + 1 the busiest rank, rank r runs one of its
    experts from its copies. The FP8 build matches the bf16 one, and the copies
    are what it reads (other copy data moves its outputs)."""
    r = Rank("k3", S, 3, True, ring1=1, bf16_row=bf16_row)
    own = r.own_slots(r.launch(False)) | r.own_slots(r.launch(True))
    ref, fp8 = r.launch(False, own), r.launch(True, own)
    assert ref["timed_out"] == 0 and fp8["timed_out"] == 0
    for name in OUTPUTS["k3"]:
        assert _rel(fp8[name], ref[name]) < 1e-3, name
    assert _rel(r.pushes(fp8, own), r.pushes(ref, own)) < 1e-3
    if r.sumsq.any():
        assert _rel(r.pushes32(fp8, own), r.pushes32(ref, own)) < 1e-3

    w2 = r.replicas[2]
    saved = w2.clone()
    w2.copy_(w2.flip(1) if bf16_row else torch.randint_like(w2, 0, 256))
    moved = r.launch(True, own)
    w2.copy_(saved)
    assert moved["timed_out"] == 0
    change = [_rel(moved[n], fp8[n]) for n in ("stream", "q", "g")]
    change.append(_rel(r.pushes(moved, own), r.pushes(fp8, own)))
    assert max(change) > 1e-2, change


def _mxfp4_dequant(data: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """[rows, k / 2] E2M1 bytes in shuffle_weight((16, 16)) order (16-byte pieces,
    16 rows a piece) and their E8M0 scales -> [rows, k] fp32. The harness's scales
    are uniform, so their shuffle does not matter here."""
    assert scales.unique().numel() == 1
    n, kb = data.shape
    data = data.view(n // 16, kb // 16, 16, 16).permute(0, 2, 1, 3).reshape(n, kb)
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=data.device)
    lut = torch.cat([lut, -lut])
    codes = torch.stack([data & 0xF, data >> 4], dim=-1).flatten(-2).long()
    return lut[codes] * torch.pow(2.0, scales.flatten()[0].float() - 127.0)


def _scratch_pairs(r: Rank, name: str, n: int, width: int) -> torch.Tensor:
    """A tagged scratch region's values (tags dropped) as [n, width] bf16."""
    off = r.slay[name][0] // 4
    words = r.scratch[off : off + n * width].view(n, width // 2, 2)[..., 0]
    return words.contiguous().view(torch.bfloat16).view(n, width)


# MXFP4 experts, or bf16 with this row stride (dense, and as vLLM's ROCm MoE padding
# leaves them)
@pytest.mark.parametrize("bf16_row", [0, DM, DM + 128])
@pytest.mark.parametrize("S", K3_ROWS)
def test_k3_routed_expert_outputs_match_the_reference(S, bf16_row) -> None:
    """Every local pick's gate_up output a = silu(g) u and down output
    z = w_post (a w2^T) match a torch reference built from the launch's own h_raw
    and routing."""
    r = Rank("k3", S, 3 * S // 8 % W, True, bf16_row=bf16_row)
    # Every token also takes the rank's last expert: padded, part of it lies above
    # 2^31 bytes.
    r.bias[r.rank * EL + EL - 1] += 2.0
    own = r.own_slots(r.launch(False))
    res = r.launch(False, own)
    assert res["timed_out"] == 0
    P = S * TOPK

    rid = r.scratch[r.slay["route"][0] // 4 :][:P].long()
    local = (rid // EL) == r.rank
    assert local.any()
    used = sorted({int(e) for e in rid[local].tolist()})
    assert r.rank * EL + EL - 1 in used
    par = (TAG & 1) * S * DM * 2
    off = r.play["hraw"][0] + par
    hraw = res["peer"][r.rank].view(torch.uint8)[off : off + S * DM * 2]
    hraw = hraw.view(torch.bfloat16).view(S, DM).float()
    rstd = torch.rsqrt(hraw.square().mean(dim=1, keepdim=True) + PRE_EPS)
    h = (hraw * rstd * r.w_pren.float()).bfloat16().float()

    a_got = _scratch_pairs(r, "a", P, INTER)
    if S == 16:  # the in-stream combine's own copy (peer region zx, this parity)
        off = r.play["zx"][0] // 4 + (TAG & 1) * P * DM
        words = res["peer"][r.rank, off : off + P * DM].view(P, DM // 2, 2)[..., 0]
        z_got = words.contiguous().view(torch.bfloat16).view(P, DM)
    else:
        z_got = _scratch_pairs(r, "z", P, DM)
    w13, w13s, w2, w2s = r.experts

    def weight(data, scales, el):
        return data[el].float() if bf16_row else _mxfp4_dequant(data[el], scales[el])

    for e in used:
        el = e - r.rank * EL
        ps = [p for p in range(P) if int(rid[p]) == e]
        x = h[[p // TOPK for p in ps]]
        w = weight(w13, w13s, el)
        g = (x @ w[:INTER].T).bfloat16().float()
        u = (x @ w[INTER:].T).bfloat16().float()
        a = (torch.nn.functional.silu(g).bfloat16().float() * u).bfloat16()
        y = (a.float() @ weight(w2, w2s, el).T).bfloat16().float()
        z = (y * r.w_post.float()).bfloat16()
        assert _rel(a_got[ps], a) < 1e-2, e
        assert _rel(z_got[ps], z) < 1e-2, e


@pytest.mark.parametrize("bf16_row", [0, DM + 128])
@pytest.mark.parametrize("S", K3_ROWS)
def test_k3_last_layer_build_ends_with_the_same_stream(S, bf16_row) -> None:
    """The build for the model's last layer returns the stream of the full
    launch, and neither reads the next layer's weights and KV cache (null
    pointers here) nor writes its outputs."""
    out = {}
    for last in (False, True):
        r = Rank("k3", S, 3 * S // 8 % W, True, bf16_row=bf16_row, last=last)
        own = r.own_slots(r.launch(True))
        out[last] = r.launch(True, own)
        assert out[last]["timed_out"] == 0
    assert _rel(out[True]["stream"], out[False]["stream"]) < 1e-6
    assert _rel(out[True]["part"], out[False]["part"]) < 1e-6
    for name in ("xn", "q", "g", "kv"):
        assert out[False][name].float().norm() > 0
        assert not out[True][name].any(), name


# The builds of the model's first (sliding window) and last (full attention) layers.
@pytest.mark.parametrize("attn, last", [("swa", False), ("full", True)])
@pytest.mark.parametrize("S", K3_ROWS)
def test_k3_fused_attention_with_bf16_experts_matches_the_unfused_build(
    S, attn, last
) -> None:
    """The launch that runs the attention itself matches the unfused one given a
    torch reference of the attention output: the router scores, of which both take
    the top 8, and with the same experts the outputs."""
    from vllm.models.muse_spark.amd.mono.kernels import attn_frag as af

    kw = dict(bf16_row=DM + 128, last=last)
    plain = Rank("k3", S, 3 * S // 8 % W, False, **kw)
    fused = Rank("k3", S, 3 * S // 8 % W, False, attn=attn, **kw)
    dev, nreq, blocks, scale = plain.w_o.device, S // af.NQ, 4, 0.125
    g = torch.Generator(device=dev).manual_seed(5)

    def rn(*shape):
        return torch.randn(*shape, device=dev, generator=g).bfloat16()

    q = rn(S, QROWS)
    kv = rn(nreq * blocks, af.HKV, af.BS, 2 * af.HD)
    table = torch.arange(nreq * blocks, dtype=torch.int32, device=dev)
    table = table.view(nreq, blocks)
    seq_lens = torch.tensor([61, 43][:nreq], dtype=torch.int32, device=dev)
    want = torch.zeros(S, af.NH, af.HD, device=dev)
    for r in range(nreq):
        keys = kv[table[r].long()].transpose(1, 2).flatten(0, 1).float()
        for t in range(af.NQ):
            row, n = r * af.NQ + t, int(seq_lens[r]) - af.NQ + t + 1
            for h in range(af.NH):
                k, v = keys[:n, h // af.QPK].split(af.HD, dim=-1)
                qh = q[row].view(af.NH, af.HD)[h].float()
                want[row, h] = torch.softmax(k @ qh * scale, dim=0) @ v
    plain.attn_o.copy_(want.view(S, QROWS))

    part = torch.zeros(af.part_bytes() // 4, dtype=torch.int32, device=dev)
    out, one = torch.zeros_like(q), torch.ones(1, device=dev)
    words = af.vllm_desc(q, kv, table, seq_lens, out, part, nreq, scale, one, one)
    desc = torch.zeros(af.table_words(), dtype=torch.int64, device=dev)
    row = desc[LAYER * af.DESC_WORDS :][: af.DESC_WORDS]
    row.copy_(torch.tensor(words, dtype=torch.int64))
    fused.attn_o = row

    def run(r):
        own = r.own_slots(r.launch(False))
        part.zero_()  # its tag is the same in every launch here
        res = r.launch(False, own)
        assert res["timed_out"] == 0
        return res

    scores = []
    for r in (plain, fused):
        off = r.play["logit"][0] // 4 + (TAG & 1) * E * S * 2
        words = run(r)["peer"][r.rank, off : off + E * S * 2].view(E, S, 2)[..., 0]
        logits = words.contiguous().view(torch.float32).T
        scores.append(torch.sigmoid(logits) + r.bias)
        rid = r.scratch[r.slay["route"][0] // 4 :][: S * TOPK].view(S, TOPK).long()
        top = scores[-1].topk(TOPK, dim=1).indices
        assert torch.equal(rid.sort(dim=1).values, top.sort(dim=1).values)
    assert (scores[1] - scores[0]).abs().max() < 5e-3

    # Eight experts for every token, by more than the scores' range: rounding of the
    # attention output decides between two close scores.
    for r in (plain, fused):
        r.bias[r.rank * EL : r.rank * EL + TOPK] += 2.0
    res = [run(plain), run(fused)]
    for name in ("stream", "part") if last else OUTPUTS["k3"]:
        assert res[0][name].float().norm() > 0, name
        assert _rel(res[1][name], res[0][name]) < 1e-2, name


def _exec_plan(used: list[int], ring1: bool) -> dict[int, tuple[int, int, int]]:
    """Each routed expert's (executing rank, exec slot u, slot count nu) by the
    placement rule: with ring1 rank r runs y_r of rank r + 1's routed experts (its
    highest-indexed ones), the y chosen for the smallest max load, then the
    smallest y_7; without, y = 0. A rank's exec slots are its kept routed experts
    in ascending order, then the copies it takes, ascending."""
    n = [sum(1 for e in used if e // EL == r) for r in range(W)]
    ys = [0] * W
    if ring1:
        tot, mx = sum(n), max(n)
        lo = (tot + W - 1) // W
        win = None
        for lane in range(64):
            m, t = lo + (lane >> 4), lane & 15
            ok = t <= n[0] and m < mx
            y = t
            for r in range(W - 2, -1, -1):
                y = max(n[r + 1] + y - m, 0)
                ok = ok and y <= n[r + 1]
            if ok and n[0] - t + y <= m:
                win = lane
                break
        if win is not None:
            ms, ys = lo + (win >> 4), [win & 15]
            for r in range(W - 2, -1, -1):
                ys.insert(0, max(n[r + 1] + ys[0] - ms, 0))
    plan = {}
    for r in range(W):
        own = sorted(e for e in used if e // EL == r)
        nxt = sorted(e for e in used if e // EL == (r + 1) % W)
        kept = own[: len(own) - ys[(r - 1) % W]]
        slots = kept + nxt[len(nxt) - ys[r] :] if ys[r] else kept
        for u, e in enumerate(slots):
            plan[e] = (r, u, len(slots))
    return plan


def _cta_count(u: int, nu: int) -> int:
    """CTAs that run slot u's 256 tasks when CTA b runs tasks [b nu, b nu + nu)."""
    return (u * 256 + 255) // nu - u * 256 // nu + 1


# (ring1, the rank under test, its hot experts): every token takes the same 8.
#  moves: 3 / 2 / 1 / 0 experts on the ranks, so ring1 moves some and splits
#    them over fewer than 256 CTAs; the rank under test runs a copy only.
#  three_slots: 4 experts on each of ranks 3 and 4; the rank under test runs 3
#    slots, so CTAs straddle two experts (the expert-boundary ss push, the second
#    expert's last task, the overflow reload of 32 picks into 16 rows).
#  plain: no ring1, 3 experts on the rank under test.
_INSTREAM_CASES = {
    "moves": (
        1,
        3,
        [4 * EL, 4 * EL + 5, 4 * EL + 9, 6 * EL + 1, 6 * EL + 7]
        + [q * EL + 3 for q in (0, 1, 2)],
    ),
    "three_slots": (
        1,
        3,
        [3 * EL + k for k in (2, 6, 11, 20)] + [4 * EL + k for k in (1, 4, 9, 30)],
    ),
    "plain": (
        0,
        3,
        [3 * EL + k for k in (2, 6, 11)]
        + [5 * EL + 3, 5 * EL + 8]
        + [q * EL + 1 for q in (0, 1, 7)],
    ),
}


@pytest.mark.parametrize("case", sorted(_INSTREAM_CASES))
def test_k3_in_stream_combine_matches_the_reference(case) -> None:
    """16 rows: every rank combines whole rows from the z rows and sum-of-squares
    partials that the down loops of the expert's executing rank push to it.

    The push side, for the picks this rank executes: the launch writes their z
    rows and partials (all 256 column blocks; the nc partials of the CTAs that
    ran the expert) into the peer buffers, tagged, and the partials sum to the z
    rows' sum of squares. The combine: part_out (the
    combined row) against a reference built from this rank's buffer: per pick
    rstd over its nc partials, bf16(z rstd) times the routing weight, summed over
    the token's 8 picks in slot order, one bf16 rounding.

    Tolerance of the combine: the kernel adds the partials in another order and
    uses the hardware reciprocal square root, so rstd differs from the float64
    reference by a few fp32 ulp (~1e-6 relative), which moves bf16(z rstd) by
    one bf16 ulp only within ~1e-6 of a rounding midpoint: ~3e-4 of the terms
    (2^-8 ulp spacing), ~2.4e-3 of the elements (8 terms each). A flipped term
    moves the sum by at most one ulp of that term; terms can cancel (this rank's
    z rows have both signs), so the bound is per element: 2 ulp of the largest
    term plus the final rounding's ulp. At most 2% of the elements may differ
    (~8x the expected rate). A wrong count, slot, index or missing push moves
    most elements or breaks the push checks."""
    ring1, rank, hot = _INSTREAM_CASES[case]
    S = 16
    r = Rank("k3", S, rank, True, ring1=ring1)
    # the hot experts' biases 1.5 apart (above the sigmoid's range): the same
    # pick order whatever the logits, so discovery, which may read this rank's own
    # logit slots before they land, routes like the measured launch
    r.bias.copy_(torch.linspace(0, 0.01, E, device=r.bias.device))
    r.bias[hot] += 4.0 + 1.5 * torch.arange(len(hot), device=r.bias.device)
    # Discovery sees a written slot only where the value changes, and a z pair can
    # equal its seeded bf16 pair (~1 in 10^6 words here). Two discoveries on
    # different seeds (the routing above does not depend on them) cover those.
    own = r.own_slots(r.launch(False)) | r.own_slots(r.launch(False, seed=8))
    res = r.launch(False, own)
    assert res["timed_out"] == 0
    P = S * TOPK

    route = r.scratch[r.slay["route"][0] // 4 :]
    rid = route[:P].long().tolist()
    rw = route[P : 2 * P].view(torch.float32)
    assert sorted(set(rid)) == sorted(hot)
    plan = _exec_plan(sorted(hot), bool(ring1))
    nc = {e: _cta_count(u, nu) for e, (_, u, nu) in plan.items()}
    mine = [e for e, (er, _, _) in plan.items() if er == rank]
    if case == "moves":
        assert min(nc.values()) < 256 and any(e // EL != rank for e in mine)
    else:
        nu = len(mine)
        assert nu == 3 and 256 % nu != 0  # CTAs straddle two experts

    par = TAG & 1
    zoff, soff = r.play["zx"][0] // 4, r.play["ssx"][0] // 4
    zs, sz = slice(zoff, zoff + 2 * P * DM), (W, 2, P, DM // 2, 2)
    ss_, s2 = slice(soff, soff + 2 * P * 512), (W, 2, P, 256, 2)
    zw, zown = res["peer"][:, zs].view(sz)[:, par], own[:, zs].view(sz)[:, par]
    sw, sown = res["peer"][:, ss_].view(s2)[:, par], own[:, ss_].view(s2)[:, par]
    z = zw[rank, :, :, 0].contiguous().view(torch.bfloat16).view(P, DM).double()
    ss = sw[rank, :, :, 0].contiguous().view(torch.float32).double()

    # the push side: this rank's executed picks, in every peer buffer
    for p in range(P):
        if rid[p] not in mine:
            continue
        k = nc[rid[p]]
        assert zown[:, p].all() and sown[:, p, :k].all(), p
        assert (zw[rank, p, :, 1] == TAG).all()
        assert (sw[rank, p, :k, 1] == TAG).all()
        torch.testing.assert_close(
            ss[p, :k].sum(), z[p].square().sum(), rtol=1e-5, atol=0
        )

    want = torch.zeros(S, DM, dtype=torch.float32, device=z.device)
    term = torch.zeros(S, DM, dtype=torch.float32, device=z.device)
    for p in range(P):
        rstd = torch.rsqrt(ss[p, : nc[rid[p]]].sum() / DM + POST_EPS)
        t = (z[p] * rstd).bfloat16().float() * rw[p]
        want[p // TOPK] += t
        term[p // TOPK] = torch.maximum(term[p // TOPK], t.abs())
    want = want.bfloat16().float()
    got = res["part"].float()
    ulp = lambda x: torch.pow(2.0, torch.floor(torch.log2(x.clamp_min(1e-30))) - 7)  # noqa: E731
    assert ((got - want).abs() <= 2 * ulp(term) + ulp(want.abs())).all()
    assert (got != want).float().mean().item() <= 0.02
