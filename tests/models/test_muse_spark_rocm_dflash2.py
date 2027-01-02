# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DFlash2 draft layers of Muse Spark as one launch (`--monokernel`).

The kernel exists only for one rank of eight at the checkpoint's shape. The kernel
tests therefore run it as rank `RANK` on one GPU with random weights: what the seven
peers would send lies in its mailboxes before the start, and its own results (residual
columns, coefficients, partial sums, K / V rows, final rows) are compared with a
plain PyTorch computation of the same rank from the same inputs.
"""

import pytest
import torch
from transformers import Qwen3Config

from tests.models.test_muse_spark_rocm_mono import requires_gfx950
from vllm.models.muse_spark.amd.mono.decoder import HealthWords
from vllm.models.muse_spark.amd.mono.dflash2 import CONFIG, config_refusals

pytestmark = pytest.mark.skip_global_cleanup


def _config(**changes):
    values = CONFIG | {
        "hidden_act": "silu",
        "attention_bias": False,
        "dflash_config": {"conv_kernel_size": 2, "conv_group_size": 16},
    }
    return Qwen3Config(**(values | changes))


@pytest.mark.parametrize(
    "changes, word",
    [
        ({}, None),
        ({"intermediate_size": 16384}, "intermediate_size"),
        ({"head_dim": 64, "num_attention_heads": 128}, "head_dim"),
        ({"rms_norm_eps": 1e-6}, "rms_norm_eps"),
        (
            {"dflash_config": {"conv_kernel_size": 3, "conv_group_size": 16}},
            "conv_kernel_size",
        ),
        ({"attention_bias": True}, "bias"),
    ],
)
def test_other_draft_shapes_are_refused(changes, word) -> None:
    reasons = config_refusals(_config(**changes))
    if word is None:
        assert reasons == []
    else:
        assert any(word in r for r in reasons)


H, FF, HD, W, RANK = 8192, 3584, 128, 8, 3


def _bf(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()


def _norm(r: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return _bf(r * torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + 1e-5) * weight)


def _conv(x: torch.Tensor, delta: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    """Two taps inside blocks of 8 rows; delta [rows, 2, groups of 16 columns]."""
    previous = torch.zeros_like(x)
    previous[1:] = x[:-1]
    previous[::8] = 0
    delta = _bf(delta).repeat_interleave(16, -1)
    return _bf((base[0] + delta[:, 0]) * x + (base[1] + delta[:, 1]) * previous)


def _pairs(values: torch.Tensor, tag: int) -> torch.Tensor:
    """bf16 rows as (two values, tag) words, fp32 rows as (value, tag) words."""
    words = values.contiguous().view(torch.int32)
    return torch.stack([words, torch.full_like(words, tag)], -1)


class _Rank:
    """Random weights, inputs and mailboxes of rank `RANK`, and the reference."""

    def __init__(self, kernel, S: int, kv_fp8: bool, layers: int) -> None:
        self.k, self.S, self.kv_fp8, self.n = kernel, S, kv_fp8, layers
        self.dev = torch.device("cuda")
        self.gen = torch.Generator(self.dev).manual_seed(S + kv_fp8)
        self.slots = kernel.PHASES + 1
        self.key = kernel.Build(S=S, kv_fp8=kv_fp8, slots=self.slots)
        self.play, size = kernel.peer_layout(S, self.slots)
        self.peers = [
            torch.zeros(size // 4, dtype=torch.int32, device=self.dev) for _ in range(W)
        ]
        self.keep: list[torch.Tensor] = []
        self.rows = [self._layer_weights() for _ in range(layers)]
        self.final_norm = self._w(H, mean=1.0)
        self.positions = torch.cat(
            [torch.arange(c, c + 8) for c in (5003, 90007)[: S // 8]]
        ).to(self.dev)
        self.x = self._w(S, H, std=0.1)
        freq = 500000.0 ** (-torch.arange(0, HD, 2, device=self.dev).double() / HD)
        angle = (torch.arange(90100, device=self.dev)[:, None] * freq).float()
        self.cos_sin = torch.cat([angle.cos(), angle.sin()], -1).to(torch.bfloat16)
        self._kv_caches()

    def _w(self, *shape, std: float = 0.02, mean: float = 0.0) -> torch.Tensor:
        t = torch.randn(shape, device=self.dev, generator=self.gen) * std + mean
        t = t.to(torch.bfloat16)
        self.keep.append(t)
        return t

    def _layer_weights(self) -> list[torch.Tensor]:
        half = lambda: [
            self._w(H, mean=1.0),
            self._w(2048, H),
            self._w(2, 2, H, std=0.3),
        ]  # noqa: E731
        return (
            half()
            + half()
            + [
                self._w(1280, H),
                self._w(HD, mean=1.0),
                self._w(HD, mean=1.0),
                self._w(H, 1024),
                self._w(2 * FF, H),
                self._w(H, FF),
            ]
        )

    def _kv_caches(self) -> None:
        n_blocks = 300
        dtype = torch.float8_e4m3fn if self.kv_fp8 else torch.bfloat16
        self.kv = [
            torch.randn(n_blocks, 1, 16, 2 * HD, device=self.dev, generator=self.gen)
            .clamp(-4, 4)
            .to(dtype)
            for _ in range(self.n)
        ]
        self.seq = (self.positions[::8] + 8).to(torch.int32)
        order = torch.randperm(n_blocks, generator=torch.Generator().manual_seed(0))
        # Blocks before the window are free: their entries must not be read.
        table = torch.full((self.S // 8, 90016 // 16 + 1), 1 << 30, dtype=torch.int32)
        for r, seq in enumerate(self.seq.tolist()):
            first, last = max(seq - 8 - 2047, 0) // 16, (seq - 1) // 16
            table[r, first : last + 1] = order[150 * r : 150 * r + last - first + 1]
            # The keys on both sides of the window's edge must show in the output.
            for key in (seq - 8 - 2048, seq - 8 - 2047):
                for kv in self.kv:
                    values = kv[table[r, key // 16], 0, key % 16, HD:]
                    values.copy_((values.float() * 100).clamp(-448, 448))
        self.table = table.to(self.dev)
        req = torch.arange(self.S, device=self.dev) // 8
        self.slot = (
            self.table[req, self.positions // 16] * 16 + self.positions % 16
        ).long()
        self.scales = [torch.full((1,), s, device=self.dev) for s in (0.5, 2.0)]

    def view(self, buf: torch.Tensor, name: str, *shape: int) -> torch.Tensor:
        offset, size = self.play[name]
        return buf[offset // 4 : (offset + size) // 4].view(self.slots, *shape, 2)

    def views(self, rank: int) -> tuple[torch.Tensor, ...]:
        buf, S = self.peers[rank], self.S
        return (
            self.view(buf, "rx", S, H // 2),
            self.view(buf, "cf", W, 2, S, 128),
            self.view(buf, "cs", W, 2, S),
            self.view(buf, "pp", W, S, 512),
            self.view(buf, "xs", 256, S),
        )

    def reference(self):
        """This rank's results by phase; fills the mailbox with the peers' shares."""
        S, own = self.S, slice(1024 * RANK, 1024 * RANK + 1024)
        rx, cf, cs, pp, xs = self.views(RANK)
        r = self.x.float()
        steps, kvs = [], []
        for phase in range(2 * self.n):
            tag = phase + 1
            weights = self.rows[phase // 2]
            norm, wc, base = (w.float() for w in weights[3 * (phase % 2) :][:3])
            scaled = _bf(r * norm)
            if phase:
                self._rows_from_peers(rx[phase], xs[phase], r, scaled, tag)
            halves = torch.stack(
                [
                    scaled[:, :4096] @ wc[:, :4096].T,
                    scaled[:, 4096:] @ wc[:, 4096:].T,
                ]
            )
            squares = torch.stack(
                [r[:, :4096].pow(2).sum(-1), r[:, 4096:].pow(2).sum(-1)]
            )
            for src in range(W):
                groups = torch.arange(64 * src, 64 * src + 64, device=self.dev)
                rows = torch.cat([groups, groups + 512])
                if src != RANK:
                    cf[phase, src] = _pairs(halves[:, :, rows], tag)
                    cs[phase, src] = _pairs(squares, tag)
                else:
                    mine = halves[:, :, rows]
            factor = torch.rsqrt(squares.sum(0) / H + 1e-5)
            delta = (halves.sum(0) * factor[:, None]).view(S, 2, 2, 512)
            h = _conv(_norm(r, norm), delta[:, 0], base[0])
            if phase % 2 == 0:
                part, k, v = self._attention(phase // 2, h, weights)
                kvs.append((k, v))
            else:
                gate, up = _bf(h @ weights[10].float().T).chunk(2, -1)
                act = _bf(_bf(torch.nn.functional.silu(gate)) * up)
                part = _bf(act @ weights[11].float().T)
            others = self._w(W, S, H, std=float(part.std()))
            others[RANK] = part.to(torch.bfloat16)
            pp[phase] = _pairs(others[:, :, own], tag)
            pp[phase, RANK] = 0
            total = _bf(others.float().sum(0))
            steps.append((scaled, mine, squares, part))
            r = _bf(r + _conv(total, delta[:, 1], base[1]))
        last, scaled = 2 * self.n, _bf(r * self.final_norm.float())
        self._rows_from_peers(rx[last], xs[last], r, scaled, last + 1)
        steps.append((scaled, None, None, None))
        return steps, kvs, _norm(r, self.final_norm.float())

    def _rows_from_peers(self, rows, squares, r, scaled, tag: int) -> None:
        """The other ranks' columns: residual times norm weight, squares a block."""
        rows[:] = _pairs(scaled.to(torch.bfloat16), tag)
        rows[:, 512 * RANK : 512 * RANK + 512] = 0
        blocks = r.view(self.S, 256, 32).pow(2).sum(-1).T
        squares[:] = _pairs(blocks, tag)
        squares[32 * RANK : 32 * RANK + 32] = 0

    def _attention(self, layer: int, h: torch.Tensor, weights: list[torch.Tensor]):
        S, out = self.S, []
        qkv = _bf(h @ weights[6].float().T)
        q, k, v = qkv.split([1024, HD, HD], -1)
        q = _norm(q.view(S, 8, HD), weights[7].float())
        k = _norm(k.view(S, 1, HD), weights[8].float())
        cos, sin = self.cos_sin[self.positions][:, None].float().chunk(2, -1)

        def rope(t):
            a, b = t.chunk(2, -1)
            return _bf(torch.cat([a * cos - b * sin, b * cos + a * sin], -1))

        q, k = rope(q), rope(k)[:, 0]
        if self.kv_fp8:
            ks, vs = (float(s) for s in self.scales)
            fp8 = lambda t, s: (
                (t / s).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s
            )  # noqa: E731
            k, v = fp8(k, ks), fp8(v, vs)
        else:
            ks = vs = 1.0
        for r in range(S // 8):
            pos = self.positions[8 * r : 8 * r + 8]
            keys = torch.arange(
                max(int(pos[0]) - 2047, 0), int(pos[0]), device=self.dev
            )
            page = self.table[r, keys // 16].long()
            old = self.kv[layer][page, 0, keys % 16].float()
            rows = slice(8 * r, 8 * r + 8)
            kk = torch.cat([old[:, :HD] * ks, k[rows]])
            vv = torch.cat([old[:, HD:] * vs, v[rows]])
            age = pos[:, None] - torch.cat([keys, pos])[None]
            score = torch.einsum("thd,kd->htk", q[rows], kk) * HD**-0.5
            p = score.masked_fill((age >= 2048)[None], float("-inf")).softmax(-1)
            out.append(torch.einsum("htk,kd->thd", p, vv).flatten(1))
        return _bf(_bf(torch.cat(out)) @ weights[9].float().T), k, v

    def tables(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k = self.k
        weights = torch.zeros(k.LAYERS + 1, k.TAB_WORDS, dtype=torch.int64)
        step = torch.zeros(k.LAYERS, k.D_WORDS, dtype=torch.int64)
        for i, row in enumerate(self.rows):
            weights[i, : len(row)] = torch.tensor([w.data_ptr() for w in row])
            step[i] = torch.tensor(
                [
                    self.kv[i].data_ptr(),
                    self.kv[i].stride(0),
                    self.table.data_ptr(),
                    self.table.stride(0),
                    self.seq.data_ptr(),
                    self.scales[0].data_ptr(),
                    self.scales[1].data_ptr(),
                    self.slot.data_ptr(),
                ]
            )
        weights[k.LAYERS, 0] = self.final_norm.data_ptr()
        peers = torch.tensor([p.data_ptr() for p in self.peers])
        return weights.to(self.dev), step.to(self.dev), peers.to(self.dev)

    def launch(self) -> tuple[torch.Tensor, torch.Tensor, HealthWords]:
        k, S = self.k, self.S
        weights, step, peers = self.tables()
        scratch = torch.zeros(
            k.scratch_layout(S)[1] // 4, dtype=torch.int32, device=self.dev
        )
        epoch = torch.zeros(4, dtype=torch.int32, device=self.dev)
        health = HealthWords("draft", RANK, {S: k.HEALTH_WORDS}, self.dev)
        out = torch.zeros(S, H, dtype=torch.bfloat16, device=self.dev)
        k.build(self.key)(
            self.x.data_ptr(),
            out.data_ptr(),
            weights.data_ptr(),
            step.data_ptr(),
            peers.data_ptr(),
            self.positions.data_ptr(),
            self.cos_sin.data_ptr(),
            scratch.data_ptr(),
            epoch.data_ptr(),
            health.rows[S].data_ptr(),
            RANK,
            k.LAYERS,
            stream=torch.cuda.current_stream(),
        )
        torch.accelerator.synchronize()
        return out, epoch, health


def _close(got: torch.Tensor, want: torch.Tensor, tol: float, what: str) -> None:
    error = float((got.float() - want.float()).norm() / want.float().norm())
    assert error < tol, f"{what}: relative error {error:.2e}"


def _values(words: torch.Tensor, bf16: bool) -> torch.Tensor:
    w = words[..., 0].contiguous()
    return w.view(torch.bfloat16) if bf16 else w.view(torch.float32)


@requires_gfx950
@pytest.mark.parametrize("kv_fp8", [False, True])
@pytest.mark.parametrize("S", [8, 16])
def test_one_rank_matches_the_reference(S: int, kv_fp8: bool) -> None:
    """All five layers in one launch: the columns, coefficients and partial sums the
    rank sends, the K / V rows it stores and the final rows."""
    kernel = pytest.importorskip("vllm.models.muse_spark.amd.mono.kernels.dflash2")
    rank = _Rank(kernel, S, kv_fp8, kernel.LAYERS)
    steps, kvs, final = rank.reference()
    before = [kv.clone() for kv in rank.kv]
    out, epoch, health = rank.launch()
    health.poll(wait=True)
    assert int(epoch[0]) == 1
    for peer in range(W):
        rx, cf, cs, pp, _ = rank.views(peer)
        for phase, (r, partials, squares, part) in enumerate(steps):
            where = f"phase {phase} at rank {peer}"
            if phase:
                columns = slice(1024 * RANK, 1024 * RANK + 1024)
                got = _values(rx[phase][:, 512 * RANK : 512 * RANK + 512], True)
                _close(got, r[:, columns], 0.02, f"residual times norm weight, {where}")
            if partials is None:
                continue
            _close(_values(cf[phase, RANK], False), partials, 0.02, f"coef, {where}")
            _close(_values(cs[phase, RANK], False), squares, 0.02, f"squares, {where}")
            columns = slice(1024 * peer, 1024 * peer + 1024)
            got = _values(pp[phase, RANK], True)
            _close(got, part[:, columns], 0.03, f"partial sums, {where}")
    _close(out, final, 0.02, "final rows")
    block, row = rank.slot // 16, rank.slot % 16
    for layer, (k, v) in enumerate(kvs):
        got = rank.kv[layer][block, 0, row].float()
        scale = [float(s) for s in rank.scales] if kv_fp8 else [1.0, 1.0]
        _close(got[:, :HD] * scale[0], k, 0.05, f"K rows, layer {layer}")
        _close(got[:, HD:] * scale[1], v, 0.05, f"V rows, layer {layer}")
        # nothing else in the cache may change
        rank.kv[layer][block, 0, row] = before[layer][block, 0, row]
        assert torch.equal(
            rank.kv[layer].view(torch.uint8), before[layer].view(torch.uint8)
        )


@requires_gfx950
def test_a_silent_peer_ends_the_launch_with_an_error() -> None:
    kernel = pytest.importorskip("vllm.models.muse_spark.amd.mono.kernels.dflash2")
    rank = _Rank(kernel, 8, True, kernel.LAYERS)
    _, _, health = rank.launch()
    with pytest.raises(RuntimeError, match="timed out waiting for a peer rank"):
        health.poll(wait=True)
