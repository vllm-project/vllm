# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hopper DSV4.1 attention from raw Q and SWA KV through grouped BF16 wo_a.

Compare vLLM's default CuTe decode, FlashMLA split-KV, and FlashMLA
MegaAttention with CUTLASS. The first two share one prefill implementation.
One source layer gathers both prefill caches on each replay. Top-k selection,
the reusable split-KV plan, weight conversion, input projections and wo_b are
outside timing. Synthetic inputs require no checkpoint or running server.

Run with the SM90 FlashMLA kernels and cupti-python from benchmarks/kernels:
    ../../.venv/bin/python benchmark_dsv41_sm90_mega_attn.py --output h20.json

Use --stock-only with the same script and an unmodified installation for a
separate control. Pure prefill reports the two identical controls once.
"""

import argparse
import json
import platform
import statistics
from importlib.metadata import version
from pathlib import Path

import torch
from benchmark_dsv41_mega_attn import make_cos_sin_cache
from flashinfer.testing import bench_gpu_time_with_cupti

import vllm.v1.attention.ops.flashmla as fm
from vllm.models.deepseek_v4.common.ops.fused_inv_rope_fp8_quant import (
    fused_inv_rope_fp8_quant,
)
from vllm.models.deepseek_v41.common.ops import (
    combine_topk_swa_indices,
    compute_global_topk_indices_and_lens,
    dequantize_and_gather_k_cache,
    quantize_and_insert_k_cache,
)
from vllm.models.deepseek_v41.nvidia.flash_mla_mega_attn import alloc_mega_attn_output
from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.sparse_mla import (
    sparse_mla,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import per_block_cast_to_fp8
from vllm.utils.math_utils import cdiv, round_up

# (decode requests, positions per request, prefill queries, prefill prefix).
CASES = {
    "decode-32x1": (32, 1, 0, 0),
    "decode-128x1": (128, 1, 0, 0),
    "decode-32x4": (32, 4, 0, 0),
    "decode-64x4": (64, 4, 0, 0),
    "decode-128x4": (128, 4, 0, 0),
    "prefill-128": (0, 0, 128, 0),
    "prefill-1024": (0, 0, 1024, 0),
    "prefill-4096": (0, 0, 4096, 0),
    "prefill-1024-cached": (0, 0, 1024, 65536),
    "mixed-32d-224p": (32, 1, 224, 0),
    "mixed-1d-255p": (1, 1, 255, 0),
}
ARMS = ("default", "split_kv", "mega")
SCOPES = ("attention", "wo_a", "through_wo_a")
PAGE, RECORD, WINDOW, TOPK, CANDIDATES = 32, 584, 128, 512, 32768


class PagedKV:
    """Randomly assigned pages shared by all arms, with one pool per cache."""

    def __init__(self, requests, decode_rows, prefill_rows):
        pages = cdiv(decode_rows, PAGE)
        n = requests * pages
        order = torch.randperm(n + cdiv(prefill_rows, PAGE), dtype=torch.int32)
        self.decode = order[:n].reshape(requests, pages)
        self.prefill = order[n:].reshape(1, -1)
        stride = round_up(PAGE * RECORD, 576)
        self.storage = torch.zeros(len(order), stride, dtype=torch.uint8)
        self.cache = self.storage[:, : PAGE * RECORD].view(len(order), PAGE, RECORD)
        for start in range(0, len(order) * PAGE, 32768):
            slots = torch.arange(start, min(start + 32768, len(order) * PAGE))
            kv = torch.randn(len(slots), 512, dtype=torch.bfloat16)
            quantize_and_insert_k_cache(kv, self.storage, slots, PAGE)


class AttentionStep:
    """Local batch with decode rows first and one optional chunked prefill."""

    def __init__(self, requests, verify, prefill, prefix, swa_only=False):
        self.nd = nd = requests * verify
        self.np = prefill
        n = nd + prefill
        self.q = torch.randn(n, 64, 512, dtype=torch.bfloat16)
        self.kv = torch.randn(n, 512, dtype=torch.bfloat16)
        self.sink = torch.randn(64)
        self.rope = make_cos_sin_cache(
            max(2 * CANDIDATES + verify, prefix + prefill), "cuda"
        )
        past = min(WINDOW - 1, prefix)
        self.swa = PagedKV(requests, WINDOW + verify, past + prefill)
        self.topk = 0 if swa_only else TOPK
        self.c2_rows = 0 if swa_only else (prefix + prefill) // 2
        self.c2 = None if swa_only else PagedKV(requests, CANDIDATES, self.c2_rows)
        self.req = torch.arange(requests, dtype=torch.int32).repeat_interleave(verify)
        offset = torch.arange(verify).repeat(requests)
        p_rows = torch.arange(prefill)
        self.pos = torch.cat((2 * CANDIDATES + offset, prefix + p_rows))
        slots = []
        if nd:
            current = WINDOW + offset
            local = current[:, None] - (WINDOW - 1) + torch.arange(WINDOW)
            self.swa_idx = (
                self.swa.decode[self.req[:, None], local // PAGE] * PAGE + local % PAGE
            ).int()
            slots.append(
                self.swa.decode[self.req, current // PAGE] * PAGE + current % PAGE
            )
            self.swa_len = torch.full((nd,), WINDOW, dtype=torch.int32)
            self.valid = torch.ones(nd, dtype=torch.bool)
            if self.topk:
                self.d_topk = (
                    torch.rand(nd, CANDIDATES).topk(TOPK, sorted=False).indices.int()
                )
            self.plan = fm.FlashMLASchedMeta()
        if prefill:
            local = past + p_rows
            slots.append(self.swa.prefill[0, local // PAGE] * PAGE + local % PAGE)
            self.seq_len = torch.tensor([prefix + prefill], dtype=torch.int32)
            self.gather_len = torch.tensor([past + prefill], dtype=torch.int32)
            self.c2_len = torch.tensor([self.c2_rows], dtype=torch.int32)
            self.starts = torch.tensor([0, prefill], dtype=torch.int32)
            self.gathered = torch.empty(
                1, self.c2_rows + past + prefill, 512, dtype=torch.bfloat16
            )
            candidates = torch.arange(max(self.topk, self.c2_rows))
            selected = []
            for rows in p_rows.split(128):
                available = (prefix + rows[:, None] + 1) // 2
                score = torch.rand(len(rows), len(candidates))
                ids = (
                    score.masked_fill(candidates >= available, -1)
                    .topk(self.topk)
                    .indices
                )
                selected.append(ids.masked_fill(ids >= available, -1).int())
            self.p_topk = torch.cat(selected)
            self.combined = (
                torch.empty(prefill, self.topk + WINDOW, dtype=torch.int32),
                torch.empty(prefill, dtype=torch.int32),
            )
        self.slots = torch.cat(slots).long()

    def prepare(self, mega):
        rotated = torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
            self.q,
            self.kv,
            self.swa.storage,
            self.slots,
            self.pos,
            self.rope,
            0 if mega else 64,
            1e-6,
            PAGE,
            False,
            False,
            not mega,
            mega,
        )
        return self.q if mega else rotated

    def prefill(self, arm, q, out, scales):
        if self.c2 is not None:
            dequantize_and_gather_k_cache(
                self.gathered,
                self.c2.cache,
                self.c2_len,
                None,
                self.c2.prefill,
                PAGE,
                0,
            )
        # Only the live tail of the sliding-window cache is resident.
        dequantize_and_gather_k_cache(
            self.gathered,
            self.swa.cache,
            self.gather_len,
            self.gather_len,
            self.swa.prefill,
            PAGE,
            self.c2_rows,
        )
        indices, lens = combine_topk_swa_indices(
            self.p_topk,
            self.starts,
            self.seq_len,
            self.gather_len,
            WINDOW,
            2 if self.topk else 0,
            self.topk,
            self.gathered.size(1),
            self.c2_rows,
            out=self.combined,
        )
        kv = self.gathered.view(-1, 1, 512)
        if arm == "mega":
            torch.ops._flashmla_C.fused_norm_rope_attn_rope_cast_fwd(
                q,
                kv,
                indices[:, None],
                512**-0.5,
                512,
                self.sink,
                lens,
                False,
                0.0,
                self.pos[self.nd :],
                False,
                64,
                self.rope,
                8,
                128,
                True,
                True,
                False,
                out,
                scales,
                True,
            )
        else:
            fm.flash_mla_sparse_fwd(
                q,
                kv,
                indices[:, None],
                512**-0.5,
                attn_sink=self.sink,
                topk_length=lens,
                out=out,
            )

    def decode(self, arm, q, out, scales):
        swa = self.swa.cache
        c2 = ids = lens = None
        if self.c2 is not None:
            c2 = self.c2.cache
            ids, lens = compute_global_topk_indices_and_lens(
                self.d_topk, self.req, self.c2.decode, PAGE, self.valid
            )
        if arm == "default":
            sparse_mla(
                q,
                swa,
                self.swa_idx,
                self.swa_len,
                c2,
                ids,
                lens,
                self.sink,
                512**-0.5,
                None,
                None,
                out,
                v4_records=True,
            )
        elif arm == "split_kv":
            fm.flash_mla_with_kvcache(
                q=q[:, None],
                k_cache=swa.unsqueeze(-2),
                block_table=None,
                cache_seqlens=None,
                head_dim_v=512,
                tile_scheduler_metadata=self.plan,
                is_fp8_kvcache=True,
                indices=self.swa_idx[:, None],
                topk_length=self.swa_len,
                softmax_scale=512**-0.5,
                attn_sink=self.sink,
                extra_k_cache=c2.unsqueeze(-2) if c2 is not None else None,
                extra_indices_in_kvcache=ids[:, None] if ids is not None else None,
                extra_topk_length=lens,
                out=out.unsqueeze(1),
            )
        else:
            torch.ops._flashmla_C.fused_norm_rope_attn_rope_cast_decode(
                q,
                swa.unsqueeze(-2),
                self.swa_idx,
                512**-0.5,
                512,
                self.sink,
                self.swa_len,
                c2.unsqueeze(-2) if c2 is not None else None,
                ids,
                lens,
                False,
                0.0,
                self.pos[: self.nd],
                False,
                64,
                self.rope,
                8,
                128,
                True,
                True,
                False,
                out,
                scales,
                True,
            )

    def operations(self, arm, weight, packed, sw):
        n = len(self.q)
        mega = arm == "mega"
        if mega:
            buf = alloc_mega_attn_output(n, 8, self.q.device, head_major=True)
            y, sf = buf.data, buf.scale
        else:
            y, sf = torch.empty_like(self.q), None
        z = self.q.new_empty((n, 8, 1024))

        def attention():
            q = self.prepare(mega)
            if self.np:
                self.prefill(
                    arm, q[self.nd :], y[self.nd :], sf[self.nd :] if mega else None
                )
            if self.nd:
                self.decode(
                    arm, q[: self.nd], y[: self.nd], sf[: self.nd] if mega else None
                )
            if mega:
                return y
            return fused_inv_rope_fp8_quant(
                y,
                self.pos,
                self.rope,
                n_groups=8,
                heads_per_group=8,
                nope_dim=448,
                rope_dim=64,
                quant_group_size=128,
                tma_aligned_scales=False,
                quantize=False,
            )[0]

        def project(x):
            if mega:
                torch.ops._C.dsv41_cutlass_wo_a(z, x, sf, packed, sw)
            else:
                torch.bmm(
                    x.transpose(0, 1), weight.transpose(1, 2), out=z.transpose(0, 1)
                )
            return z

        x = attention()
        project(x)
        return (
            {
                "attention": attention,
                "wo_a": lambda: project(x),
                "through_wo_a": lambda: project(attention()),
            },
            x,
            sf,
            z,
        )


def relative_rms(actual, expected):
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


def benchmark(name, options, weights):
    torch.manual_seed(options.seed + list(CASES).index(name))
    with torch.device("cuda"):
        step = AttentionStep(*CASES[name], swa_only=options.swa_only)
    arms = tuple(
        a
        for a in ARMS
        if (step.nd or a != "default") and (not options.stock_only or a != "mega")
    )
    initial = step.swa.storage.clone()
    raw_q = step.q.clone()
    ops = {}
    expected_cache = None
    for arm in arms:
        step.swa.storage.copy_(initial)
        ops[arm] = step.operations(arm, *weights)
        if expected_cache is None:
            expected_cache = step.swa.storage.clone()
            assert not torch.equal(initial, expected_cache)
        else:
            assert torch.equal(step.swa.storage, expected_cache)
        assert torch.equal(step.q, raw_q)
    if step.np:
        seen = step.pos[step.nd :] + 1
        expected_lens = seen.clamp(max=WINDOW) + (seen // 2).clamp(max=step.topk)
        torch.testing.assert_close(
            step.combined[1], expected_lens.int(), rtol=0, atol=0
        )
    _, x_ref, _, z_ref = ops["split_kv"]
    errors = {}
    for arm, (functions, x, sf, z) in ops.items():
        expected = z.clone()
        torch.testing.assert_close(
            functions["through_wo_a"](), expected, rtol=0, atol=0
        )
        for label, rows in (
            ("decode", slice(0, step.nd)),
            ("prefill", slice(step.nd, None)),
        ):
            if not len(z[rows]):
                continue
            y = x[rows].float()
            if sf is not None:
                y = (y.unflatten(-1, (32, 128)) * sf[rows].unsqueeze(-1)).flatten(-2)
            a, b = relative_rms(y, x_ref[rows]), relative_rms(z[rows], z_ref[rows])
            if not (
                a < (0.05 if sf is not None else 0.015)
                and b < (0.065 if sf is not None else 0.015)
            ):
                raise AssertionError(f"{name}/{arm}/{label}: activation={a}, wo_a={b}")
            errors[f"{arm}/{label}"] = {"activation": a, "wo_a": b}
    samples = {scope: {arm: [] for arm in arms} for scope in SCOPES}
    for r in range(options.rounds):
        order = arms[r % len(arms) :] + arms[: r % len(arms)]
        for scope in SCOPES:
            for arm in order:
                times = bench_gpu_time_with_cupti(
                    ops[arm][0][scope],
                    use_cuda_graph=True,
                    cold_l2_cache=True,
                    dry_run_iters=5,
                    repeat_iters=options.replays,
                )
                samples[scope][arm].append([v * 1000 for v in times])
    medians = {
        s: {
            a: statistics.median(map(statistics.median, rounds))
            for a, rounds in by_arm.items()
        }
        for s, by_arm in samples.items()
    }
    print(name, json.dumps(medians), flush=True)
    return {
        "decode_requests": CASES[name][0],
        "positions_per_decode_request": CASES[name][1],
        "prefill_rows": step.np,
        "prefill_prefix": CASES[name][3],
        "shared_prefill_control": step.nd == 0,
        "relative_rms_vs_split_kv": errors,
        "median_us": medians,
        "round_samples_us": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--replays", type=int, default=20)
    parser.add_argument("--seed", type=int, default=4100)
    parser.add_argument(
        "--swa-only", action="store_true", help="benchmark a 128-key SWA-only layer"
    )
    parser.add_argument(
        "--stock-only",
        action="store_true",
        help="run the controls on an unmodified vLLM installation",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.rounds, args.replays) < 1:
        parser.error("--rounds and --replays must be positive")
    if not current_platform.is_device_capability(90):
        parser.error("This comparison requires a Hopper GPU.")
    if not args.stock_only:
        from vllm.models.deepseek_v41.nvidia.flash_mla_mega_attn_sm90 import (
            sm90_mega_attn_unavailable_reason,
        )

        if reason := sm90_mega_attn_unavailable_reason():
            parser.error(reason)
    from cupti import cupti  # same binding as FlashInfer, requires CUDA 13+

    cupti.get_timestamp()
    torch.manual_seed(args.seed)
    weight = torch.randn(8, 1024, 4096, device="cuda", dtype=torch.bfloat16)
    packed = scales = None
    if not args.stock_only:
        fp8, sf = per_block_cast_to_fp8(weight.flatten(0, 1), use_ue8m0=True)
        packed, scales = fp8.view_as(weight), sf.view(8, 8, 32)
    weights = weight, packed, scales
    props = torch.cuda.get_device_properties(0)
    report = {
        "gpu": props.name,
        "sms": props.multi_processor_count,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "vllm": version("vllm"),
        "flashinfer": version("flashinfer-python"),
        "cupti": version("cupti-python"),
        "timing": "CUPTI graph replay span, cold L2, microseconds",
        "seed": args.seed,
        "swa_only": args.swa_only,
        "stock_only": args.stock_only,
        "rounds": args.rounds,
        "replays": args.replays,
        "cases": {},
    }
    for name in args.cases:
        report["cases"][name] = benchmark(name, args, weights)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
