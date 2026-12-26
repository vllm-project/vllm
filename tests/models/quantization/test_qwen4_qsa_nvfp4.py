# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check NVFP4 index packing and paged scores on SM120 without a checkpoint."""

import unittest

import torch

FP8 = torch.float8_e4m3fn
DEV = "cuda"


def ref_quant(key):
    """FP32 nearest magnitude, ties to even. Earlier scales win equal errors."""
    x = key.reshape(-1, 16).float()
    best = None
    for factor in [1, 0.8, 0.9, 1.1, 1.5]:
        scale = x.abs().amax(1, keepdim=True) * (factor / 6)
        scale = scale.clamp(2**-9, 448).to(FP8).float()
        bounds = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
        code = sum(
            (x.abs() >= s * scale if j % 2 else x.abs() > s * scale).long()
            for j, s in enumerate(bounds)
        )
        z = x.new_tensor([0.0, 0.5, 1, 1.5, 2, 3, 4, 6])[code]
        cand = torch.copysign(z * scale, x)
        err = (cand - x).square().sum(1, keepdim=True)
        if best is None:
            best, value = err, cand
        else:
            value = torch.where(err < best, cand, value)
            best = torch.minimum(err, best)
    return best, value.view_as(key)


def unpack(buf):
    b = buf.reshape(-1, 72)
    z = b[:, :64]
    nib = torch.stack([z & 15, z >> 4], -1).view(-1, 8, 16)
    levels = torch.tensor([0.0, 0.5, 1, 1.5, 2, 3, 4, 6], device=DEV)
    y = levels[(nib & 7).long()] * b[:, 64:].view(FP8).float().unsqueeze(-1)
    return torch.where(nib >= 8, -y, y).view(-1, 128)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0), "SM120"
)
class TestQSAIndex4(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7597)

    def test_prepare(self):
        for n in [1, 128, 512]:
            self._check_prepare(n)

    def _check_prepare(self, n):
        from vllm.models.qwen4_exp.nvidia.ops.qsa_prepare import qsa_prepare

        def rand(*shape):
            return torch.randn(*shape, device=DEV, dtype=torch.bfloat16)

        pos = torch.arange(n, device=DEV) + (3 if n == 1 else 0)
        raw = rand(2, 4, 1, 128)
        q, k = rand(n, 512), rand(n, 128)
        cs, wq, wk = rand(n + 4, 64), rand(128), rand(128)
        table = torch.ones(1, 1, device=DEV, dtype=torch.int32)
        start = torch.tensor([0, n], device=DEV, dtype=torch.int32)
        slots = torch.where(pos % 4 == 3, 528 + pos // 4, -1)
        count = max(1, n // 4)
        work = torch.arange(count, device=DEV, dtype=torch.int32)
        work = torch.stack([torch.zeros_like(work), work], 1)
        kw = dict(
            compress_ratio=4,
            mrope_section=None,
            rope_pos_offset=None,
            main_qkv=rand(n, 36 * 256),
            main_q_norm_weight=rand(256),
            main_k_norm_weight=rand(256),
            main_eps=1e-6,
            main_slot_mapping=torch.arange(n, device=DEV),
            main_k_scale=1.0,
            main_v_scale=1.0,
        )

        def launch(dtype, mapping):
            ring = raw.clone()
            main = torch.zeros(1, n, 2, 512, device=DEV, dtype=FP8)
            oq = torch.empty(n, 4, 128, device=DEV, dtype=FP8)
            width = 72 if dtype == torch.uint8 else 128
            c = torch.zeros(2, 528, 1, width, device=DEV, dtype=dtype)
            output = qsa_prepare(
                q,
                k,
                pos,
                cs,
                wq,
                wk,
                1e-6,
                oq,
                ring,
                4 + pos % 4,
                table,
                start,
                pos,
                c,
                mapping,
                work,
                main_kv_cache=main,
                **kw,
            )
            return c, (ring, main, oq, *output)

        _, standard = launch(FP8, slots)
        bf, _ = launch(torch.bfloat16, slots)
        buf, packed = launch(torch.uint8, slots)
        for x, y in zip(standard, packed, strict=True):
            self.assertTrue(torch.equal(x.view(torch.uint8), y.view(torch.uint8)))
        key = bf[1, :count, 0]
        z = unpack(buf[1, :count])
        expect, _ = ref_quant(key)
        self.assertTrue(
            torch.equal((z - key).square().view(-1, 16).sum(1, keepdim=True), expect)
        )
        self.assertFalse(buf[0].any())
        self.assertFalse(buf[1, count:].any())
        invalid, _ = launch(torch.uint8, torch.where(pos % 2 == 0, -1, 1056))
        self.assertFalse(invalid.any())

    def test_paged_scores(self):
        for ps, pages, lens in [
            (528, 1, [129, 5]),
            (528, 3, [7, 333]),
            (528, 63, [16, 496]),
        ]:
            self._check_paged_scores(ps, pages, lens)

    def _check_paged_scores(self, ps, pages, lens):
        from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
            _prefill_logits,
            _qsa_mqa_paged_uniform_kernel,
        )

        # Distinct state for every request, permuted physical pages,
        # nonzero query base and deliberately larger block stride.
        width = ps * pages
        rows = sum(lens) + 2
        table = torch.randperm(4 * pages, dtype=torch.int32, device=DEV).view(4, pages)
        buf = torch.randint(
            256, (4 * pages, ps + 3, 1, 72), dtype=torch.uint8, device=DEV
        )[:, :ps]
        buf[..., 64:] = torch.randint(
            30, 57, buf[..., 64:].shape, dtype=torch.uint8, device=DEV
        )
        q = torch.randn(rows, 4, 128, device=DEV).to(FP8)
        v = torch.tensor(
            [min(512, width), min(513, width)]
            + [width - 2] * lens[0]
            + [width] * lens[1],
            device=DEV,
            dtype=torch.int32,
        )
        offset = torch.tensor([2, 2 + lens[0], rows], dtype=torch.int32, device=DEV)
        logits = torch.empty(rows, width, device=DEV)

        def run():
            logits.fill_(float("nan"))
            _qsa_mqa_paged_uniform_kernel[(2, (width + 63) // 64)](
                q[:2],
                buf,
                table[:2],
                v[:2],
                logits[:2],
                512,
                128,
                *buf.stride()[:2],
                pages,
                width,
                ps,
                pages,
                4,
                128,
                1,
                64,
                1,
                2,
                num_warps=2,
            )
            _prefill_logits(
                q[2:],
                buf,
                table[2:],
                offset,
                v[2:],
                logits[2:],
                max(lens),
                width,
                0,
                rows - 2,
            )

        run()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run()
        for _ in range(3):
            table.copy_(table.roll(1, 0))
            g.replay()
            a = 0
            for i, count in enumerate([1, 1, *lens]):
                z = unpack(buf[table[i].long()])
                lim = int(v[a])
                ref = (q[a : a + count].float() @ z.T).relu().sum(1)
                torch.testing.assert_close(
                    logits[a : a + count, :lim], ref[:, :lim], atol=0.001, rtol=2e-5
                )
                self.assertTrue(logits[a : a + count, lim:].isnan().all())
                a += count


if __name__ == "__main__":
    unittest.main(verbosity=2)
