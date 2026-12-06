# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""8-rank check of the EPLB initial placement through the vLLM MegaMoE experts
class: one layer loaded twice from the same logical experts, (a) the default
placement (48 per rank), (b) a plan's placement (S slots per rank, replicas)
with EPLB's maps built from it, each through
`DeepseekV4AiterMegaMoEExperts.weight_loader`, `finalize_weights` and `forward`
(EPLB's replica mapping, then the staged AITER MegaMoEV2), eager and under CUDA
graph replay. Both hold the same logical weights, so the outputs may differ
only by the summation order of the routes (cosine >= 0.99999 required; bitwise
equality reported). Also checks that S = 49 runs AITER's tuned EP8 MegaMoE
profile.

Not a pytest module (needs 8 GPUs, torchrun, mori):

    torchrun --nproc-per-node 8 tests/models/deepseek_v41/amd/eplb_placement_gpu8.py \\
        [plan.npz (default: the shipped S=49 plan)] [--layer 20] \\
        [--max-num-batched-tokens 32768]

`--max-num-batched-tokens`: the scheduler budget that sizes the MegaMoE
capacity (default 32768, the serving value). The cases include ranks with few
local rows under a large DP-group maximum (the runtime is picked by the DP
maximum). Rank 0 prints the summary; the exit code is 1 on any mismatch.
"""

import argparse
import os
import sys
import types
from typing import Any

os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", "64G")

import mori.shmem as ms  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

H, INTER, WORLD = 5120, 2304, 8


def make_experts(n: int, seed: int, dev):
    """Random MXFP4 experts, row-major uint8 (w13, w13 e8m0, w2, w2 e8m0)."""
    g = torch.Generator(device=dev).manual_seed(seed)

    def rnd(lo, hi, shape):
        return torch.randint(lo, hi, shape, dtype=torch.uint8, device=dev, generator=g)

    return (
        rnd(0, 256, (n, 2 * INTER, H // 2)),
        rnd(118, 124, (n, 2 * INTER, H // 32)),
        rnd(0, 256, (n, H, INTER // 2)),
        rnd(118, 124, (n, H, INTER // 32)),
    )


def load(experts, raw, n_logical: int) -> int:
    """Every checkpoint expert through the weight loader, as the model's
    load_weights does; returns how many (expert, shard) calls succeeded."""
    w13, s13, w2, s2 = raw
    ok = 0
    for g in range(n_logical):
        for param, shard, t in (
            (experts.w13_weight, "w1", w13[g, :INTER]),
            (experts.w13_weight, "w3", w13[g, INTER:]),
            (experts.w13_weight_scale, "w1", s13[g, :INTER]),
            (experts.w13_weight_scale, "w3", s13[g, INTER:]),
            (experts.w2_weight, "w2", w2[g]),
            (experts.w2_weight_scale, "w2", s2[g]),
        ):
            ok += bool(
                experts.weight_loader(param, t, "w", shard, g, return_success=True)
            )
    return ok


def main() -> None:
    from vllm.models.deepseek_v4.amd.model import PLACEMENT_DIR

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "plan", nargs="?", default=os.path.join(PLACEMENT_DIR, "expert_plan_S49.npz")
    )
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--max-num-batched-tokens", type=int, default=32768)
    args = ap.parse_args()
    n_exp, topk, layer = 384, 6, args.layer

    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.accelerator.set_device_index(local)
    dev = torch.device("cuda", local)
    dist.init_process_group("cpu:gloo,cuda:nccl", device_id=dev)
    import torch._C._distributed_c10d as c10d

    c10d._register_process_group("default", dist.group.WORLD)
    ms.shmem_torch_process_group_init("default")

    from vllm.distributed.eplb import initial_placement
    from vllm.distributed.eplb.eplb_state import compute_logical_maps
    from vllm.models.deepseek_v4.amd import mega_moe

    ep: Any = types.SimpleNamespace(
        rank_in_group=rank,
        world_size=WORLD,
        cpu_group=dist.group.WORLD,
        device_group=dist.group.WORLD,
    )
    mega_moe.get_ep_group = lambda: ep
    rows_max = {"m": 0}
    # the staged runtime is picked by the DP-group maximum, as under serving
    dp_md = types.SimpleNamespace(
        dp_metadata=types.SimpleNamespace(num_tokens_across_dp_cpu=torch.zeros(1))
    )

    def forward_context():
        dp_md.dp_metadata.num_tokens_across_dp_cpu = torch.tensor([rows_max["m"]])
        return dp_md

    mega_moe.is_forward_context_available = lambda: True
    mega_moe.get_forward_context = forward_context

    row = initial_placement.load(args.plan).layers[""][layer]
    n_phys = len(row)

    def build(phys2log):
        cfg = types.SimpleNamespace(
            scheduler_config=types.SimpleNamespace(
                max_num_batched_tokens=args.max_num_batched_tokens
            ),
        )
        # parameters on the GPU, as under the model loader's device context
        with torch.device(dev):
            return mega_moe.DeepseekV4AiterMegaMoEExperts(
                cfg,
                num_experts=n_exp if phys2log is None else n_phys,
                num_logical_experts=n_exp,
                phys2log=phys2log,
                top_k=topk,
                hidden_size=H,
                intermediate_size=INTER,
                swiglu_limit=10.0,
                prefix=f"model.layers.{layer}.ffn.experts",
            )

    # every rank makes the same logical experts (seed per expert block)
    raw = [
        torch.cat(t)
        for t in zip(*(make_experts(16, 100 + b, dev) for b in range(n_exp // 16)))
    ]
    ident, placed = build(None), build(row)
    S = placed.num_routed_local_experts
    local_row = row[rank * S : (rank + 1) * S]
    loaded = (load(ident, raw, n_exp), load(placed, raw, n_exp))
    assert loaded[0] == 6 * (n_exp // WORLD), loaded
    assert loaded[1] == 6 * len(set(local_row.tolist())), loaded
    ident.finalize_weights()
    placed.finalize_weights()
    # EPLB's maps for this layer, as EplbState.add_model builds them
    l2p, count = compute_logical_maps(torch.from_numpy(row)[None], n_exp)
    placed.eplb_state.set_layer_state(
        0,
        torch.zeros((1, n_phys), dtype=torch.int32, device=dev),
        l2p.to(dev),
        count.to(dev),
    )
    placed.eplb_state.should_record_tensor = torch.zeros(
        (), dtype=torch.bool, device=dev
    )
    rep: list[str] = []
    errors: list[str] = []
    replicated = torch.bincount(torch.from_numpy(row), minlength=n_exp) > 1
    if rank == 0:
        rep.append(
            f"plan {args.plan} layer {layer}: S={S}, max replicas "
            f"{int(count.max())}, {int(replicated.sum())} replicated experts; "
            f"runtimes identity {[c for c, _ in ident._runtimes]} placed "
            f"{[c for c, _ in placed._runtimes]}"
        )
    # S = 49 must run AITER's tuned EP8 profile: same configs as epr 48 at the
    # same capacity (not fixed-slot)
    if S == 49:
        from aiter.ops.flydsl.kernels.mega_moe import mega_moe_config as mc

        cap = placed._runtimes[-1][0]
        prof = mc._match_network(49, H, INTER)
        p49 = mc.build_mega_moe_bundle_plan(
            cap, experts_per_rank=49, model_dim=H, inter_dim=INTER, world_size=8
        )
        p48 = mc.build_mega_moe_bundle_plan(
            cap, experts_per_rank=48, model_dim=H, inter_dim=INTER, world_size=8
        )
        same = [a.config == b.config for a, b in zip(p49.entries, p48.entries)]
        rt_plan = placed._runtimes[-1][1]._bundle_plan
        if prof is None or not all(same) or rt_plan.entries != p49.entries:
            errors.append(f"rank {rank}: S=49 MegaMoE not on the tuned profile")
        elif rank == 0:
            rep.append(
                f"S=49 MegaMoE profile {prof.name}: {len(same)} buckets equal to "
                f"epr 48 at capacity {cap}"
            )
    hot = replicated.to(dev)

    def inputs(m: int, seed: int, kind: str):
        g = torch.Generator(device=dev).manual_seed(31 * seed + rank)
        gum = -torch.log(
            -torch.log(
                torch.rand((max(m, 1), n_exp), device=dev, generator=g).clamp_min(1e-20)
            )
        )
        if kind == "skew":  # hot experts on the plan's replicated ids
            gum = gum + 2.5 * hot
        ids = gum.topk(topk, dim=1).indices.int()
        tw = torch.softmax(torch.randn((max(m, 1), topk), device=dev, generator=g), -1)
        x = torch.randn((max(m, 1), H), device=dev, generator=g).bfloat16()
        return ids[:m].contiguous(), tw[:m].contiguous(), x[:m].contiguous()

    def cmp(tag: str, a: torch.Tensor, b: torch.Tensor) -> None:
        if a.numel() == 0:
            return
        cos = torch.nn.functional.cosine_similarity(
            a.double().flatten(), b.double().flatten(), dim=0
        ).item()
        rep.append(
            f"{tag}: cos(identity, placed)={cos:.8f} bitwise={torch.equal(a, b)}"
        )
        if not cos >= 0.99999 or not torch.isfinite(b.float()).all():
            errors.append(f"rank {rank} {tag}: cos {cos}")

    def run(experts, x, tw, ids):
        out = experts.forward(x, tw, ids)
        torch.accelerator.synchronize()
        return out

    for i, (m, dp_max, kind) in enumerate(
        [
            (1, 0, "uniform"),
            (16, 0, "uniform"),
            (192, 0, "skew"),
            (768, 0, "uniform"),
            (2048, 0, "skew"),
            (4096, 0, "skew"),
            # few local rows under a large DP-group maximum
            (1 if rank % 2 else 3, 2048, "uniform"),
            (16, 4096, "skew"),
            (192, 1536, "skew"),
        ]
    ):
        rows_max["m"] = dp_max
        ids, tw, x = inputs(m, i, kind)
        b = run(placed, x, tw, ids)
        pick = max(m, dp_max)
        cap_i = next(c for c, _ in ident._runtimes if pick <= c)
        cap_p = next(c for c, _ in placed._runtimes if pick <= c)
        if cap_i != cap_p:
            # AITER's fixed-slot dispatch (<= 255 tokens per rank) exists for
            # 48 experts per rank only: S != 48 runs the indexed MegaMoE at the
            # larger capacity, another kernel; compare against the default
            # placement on that same runtime
            saved = ident._runtimes
            ident._runtimes = [r for r in saved if r[0] == cap_p]
            try:
                a = run(ident, x, tw, ids)
            finally:
                ident._runtimes = saved
        else:
            a = run(ident, x, tw, ids)
        cmp(f"rows {m} dp-max {dp_max} {kind} (capacity {cap_p})", a, b)
    # EPLB mapping + staged MegaMoE captured in one graph, replayed on new routes
    m = 64
    rows_max["m"] = 1024  # one runtime for both placements
    ids, tw, x = inputs(m, 98, "uniform")
    run(placed, x, tw, ids)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gout = placed.forward(x, tw, ids)
    for seed in (1, 2):
        nids, ntw, nx = inputs(m, 300 + seed, "skew")
        x.copy_(nx)
        ids.copy_(nids)
        tw.copy_(ntw)
        graph.replay()
        torch.accelerator.synchronize()
        if not torch.equal(gout, run(placed, x, tw, ids)):
            errors.append(f"rank {rank}: graph replay differs from eager")
        cmp(f"graph replay {seed}", run(ident, x, tw, ids), gout.clone())
    all_err: list = [None] * WORLD
    dist.all_gather_object(all_err, errors)
    if rank == 0:
        print("\n".join(rep))
        flat = [e for r in all_err for e in r]
        print("ERRORS:" if flat else "ALL OK", *flat, sep="\n")
    sys.stdout.flush()
    os._exit(1 if any(all_err) else 0)


if __name__ == "__main__":
    main()
