# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's `--monokernel` on ROCm (`vllm/models/ergo/amd/mono/`).

- The startup refusals, on vLLM configs at the checkpoint's shapes.
- The layer launch at the Ergo checkpoint's TP4 / TP8 shapes on random
  weights, against a float64 torch reference of the same layer: wo and its
  all-reduce, the attention and FFN boundaries, the router, the shared and
  routed experts (EP, and TP-sharded as the layers load them without EP:
  `LayerBuild.tpx`, with the shared down projection split by output rows
  too), the next layer's
  q / k / v and their KV cache insert. The reference rounds where the launch
  stores (bf16 activations, MXFP8 expert inputs, fp8 KV), so the bounds only
  absorb fp32 accumulation order. A row whose top-8 sits at a near tie in the
  reference may route differently in the launch; at most a quarter of a
  step's rows (one at two or three rows) may be set aside for that.
"""

import json

import msgspec
import numpy as np
import pytest
import ray
import torch

from tests.models.common.specialized_decode.reference import (
    bf16_rne,
    dequant_mxfp4,
)
from tests.models.ergo.amd import mono_reference as M
from tests.utils import (
    ensure_model_parallel_initialized,
    init_test_distributed_environment,
    multi_process_parallel,
)
from vllm.config import (
    CompilationConfig,
    KernelConfig,
    ModelConfig,
    ParallelConfig,
    VllmConfig,
)
from vllm.platforms import current_platform

# ---------------------------------------- refusals on real VllmConfigs (ROCm)


# ------------------------------------------------------------ refusals (CPU)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("ergo")
    (path / "config.json").write_text(json.dumps(M.CONFIG))
    return path


def _config(checkpoint, tp=8, ep=True, eager=False) -> VllmConfig:
    return VllmConfig(
        model_config=ModelConfig(
            model=str(checkpoint),
            tokenizer_mode="skip",
            dtype="bfloat16",
            max_model_len=4096,
            enforce_eager=eager,
        ),
        # "mp" skips the executor's local GPU count check
        parallel_config=ParallelConfig(
            tensor_parallel_size=tp,
            enable_expert_parallel=ep,
            distributed_executor_backend="mp",
        ),
        compilation_config=CompilationConfig(
            cudagraph_mode="NONE" if eager else "FULL_AND_PIECEWISE"
        ),
        kernel_config=KernelConfig(monokernel=True),
    )


def _refusals(config: VllmConfig) -> list[str]:
    from vllm.models.ergo.amd.mono.runtime import config_refusals

    # the GPU's own checks pass on a gfx950 host (`amd/` is ROCm only)
    return config_refusals(config)


def test_config_accepts_the_checkpoint_at_tep8(checkpoint) -> None:
    assert _refusals(_config(checkpoint)) == []


def test_config_refusal_lists_every_reason(tmp_path) -> None:
    from vllm.models.ergo.amd.mono import layout as L

    (tmp_path / "config.json").write_text(json.dumps(M.CONFIG | {"num_experts": 128}))
    config = _config(tmp_path, tp=2, ep=False, eager=True)
    assert _refusals(config) == [
        "needs TP in (4, 8)",
        f"built for {dict(zip(L.SHAPE_NAMES, L.SHAPES))}",
        "needs FULL CUDA graphs for decode",
    ]


@pytest.mark.parametrize("tp", [4, 8])
def test_config_takes_experts_without_expert_parallelism(checkpoint, tp) -> None:
    """Without EP the routed experts are TP-sharded in the layers, which the
    launch reads as they are."""
    assert _refusals(_config(checkpoint, tp=tp, ep=False)) == []


@pytest.mark.parametrize(
    "activation, refused",
    [(None, False), ({"activation": "mxfp8"}, False), ({"activation": None}, True)],
)
def test_config_takes_the_routed_activation_the_launch_runs(
    activation, refused
) -> None:
    """The launch runs the routed experts on MXFP8 activations: by default and
    for an explicit mxfp8, not for an explicit null (BF16)."""
    quant = None if activation is None else {"moe": activation}
    got = _refusals(M.engine_config(8, quant))
    if refused:
        assert len(got) == 1 and "activation=null (BF16)" in got[0], got
    else:
        assert got == [], got


def test_config_refuses_sleep_mode_and_returned_routed_experts(checkpoint) -> None:
    config = _config(checkpoint)
    config.model_config.enable_sleep_mode = True
    config.aux_output_config.enable_return_routed_experts = True
    assert _refusals(config) == ["no sleep mode", "no returned routed experts"]


def test_config_refuses_dbo_only_on_served_decode_widths(checkpoint) -> None:
    """DBO micro-batches decode steps of at least its decode threshold: above
    the widest served step the launch never sees one."""
    config = _config(checkpoint)
    config.parallel_config.enable_dbo = True
    config.parallel_config.dbo_decode_token_threshold = 65536
    assert _refusals(config) == []
    config.parallel_config.dbo_decode_token_threshold = 16
    got = _refusals(config)
    assert len(got) == 1 and got[0].startswith("no micro-batched decode"), got


def test_wait_deadline_follows_the_watchdog(checkpoint) -> None:
    from vllm.models.ergo.amd.mono.runtime import deadline_s

    config = _config(checkpoint)
    assert deadline_s(config) == 60.0  # default watchdog timeout 300 s
    config.watchdog_config.timeout = 30
    assert deadline_s(config) == 15.0
    assert _refusals(config) == []
    config.watchdog_config.timeout = 8
    assert _refusals(config) == [
        "a watchdog timeout of at least 10 s (the launch's waits get half of it)"
    ]


@pytest.mark.parametrize("decode_query_len", [1, 7])
def test_launch_widths_are_the_captured_decode_graphs(
    checkpoint, monkeypatch, decode_query_len
) -> None:
    """`launch_widths` builds every FULL decode graph's width up to
    `MAX_ROWS` that the GPU model runner's `CudaGraphManager` captures, and
    nothing else: a missing width would silently run the regular layers."""
    from types import SimpleNamespace

    from vllm.config import CUDAGraphMode
    from vllm.models.ergo.amd.mono import runtime
    from vllm.v1.worker.gpu import cudagraph_utils

    config = _config(checkpoint)
    monkeypatch.setattr(
        cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(current_platform, "get_global_graph_pool", lambda: None)
    manager = cudagraph_utils.CudaGraphManager(
        config,
        torch.device("cpu"),
        CUDAGraphMode.FULL_DECODE_ONLY,
        decode_query_lens=config.get_decode_cudagraph_query_lens(decode_query_len),
    )
    captured = {
        d.num_tokens
        for d in manager._capture_descs[CUDAGraphMode.FULL]
        if d.num_tokens <= runtime.MAX_ROWS
    }
    widths = runtime.launch_widths(config, decode_query_len)
    assert widths == tuple(sorted(captured)) and widths


# ----------------------------------------------- the layer launch (gfx950 GPUs)

# (cosine at least, relative L2 error below) against the reference. The
# reference quantizes its own copy of x to MXFP8, so one E4M3 rounding can
# differ from the launch's; the routed sum carries it into the residual stream
# and the next layer's input alike.
BOUNDS = {"res_out": (0.9999, 6e-3), "out": (0.999, 6e-3)}

# (tp, routed experts, MXFP8 shared up / down, widths). The experts: "ep"
# whole by rank; "tp" every expert's rows as the layers load them without EP.
# Widths 1, 2, 3, the D1 / D2 verify steps (7, 14), the edges of
# `runtime.MAX_ROWS` (16, one MFMA token tile) and of the two-shot widths (5),
# and TPX's owner units at 1 to 4 a boundary task (TP8 5; TP4 7, 12, 16).
CASES = {
    "tp8-ep": (8, "ep", (False, False), (1, 2, 3, 8, 15, 16)),
    "tp8-tp": (8, "tp", (False, False), (1, 2, 5, 7, 14, 16)),
    "tp8-tp-mxfp8-down": (8, "tp", (False, True), (7,)),
    "tp8-ep-mxfp8": (8, "ep", (True, True), (7,)),
    "tp8-ep-mxfp8-down": (8, "ep", (False, True), (15,)),
    "tp4-ep": (4, "ep", (False, False), (1, 16)),
    "tp4-tp": (4, "tp", (False, False), (7, 12, 16)),
    "tp8-ep-kv-past-4gib": (8, "ep", (False, False), (7,)),
    "tp8-ep-packed-proj": (8, "ep", (False, False), (1, 16)),
    "tp8-ep-ring8": (8, "ep", (False, False), (1, 2, 7, 14, 16)),
    "tp8-ep-ring32": (8, "ep", (False, False), (1, 2, 7, 14, 16)),
    "tp8-ep-row-skip": (8, "ep", (False, False), (1, 7, 14, 16)),
    "tp8-ep-ring8-row-skip": (8, "ep", (False, False), (1, 7, 14)),
}
# cases with the ring placement (`KernelConfig.ring_expert_copies`): H copies a
# block of the previous rank's experts, each block's first H at load
RING = {"tp8-ep-ring8": 8, "tp8-ep-ring32": 32, "tp8-ep-ring8-row-skip": 8}
# cases with w2 in the row layout (`AmdKernelsConfig.ergo_relu2_row_skip`): the
# routed down reads only the rows ReLU² leaves live. Without the ring, the
# dense build (AITER's layout) also runs on the same inputs and must agree
# exactly: same kernel and inputs, and a dead row only adds exact zeros, so the
# FP32 accumulation order is unchanged. The ring case has no dense run: a second
# launch a step would move the ring's epoch-driven table switch.
ROW_SKIP = {"tp8-ep-row-skip", "tp8-ep-ring8-row-skip"}
# cases whose KV cache passes 4 GiB, a buffer store's 32-bit offset, with the
# launch's slots in the blocks past it
KV_PAST_4GIB = {"tp8-ep-kv-past-4gib"}
# cases with wo / wqkv in amd_kernels' packed layout (`gemv.pack_weight`)
PACKED_PROJ = {"tp8-ep-packed-proj"}
STEPS = 2
KV_BLOCKS, KV_BLOCK = 64, 16
K_SCALE, V_SCALE = 0.5, 2.0
MAX_POS = 4096
EPS = 1e-12
F64, BF = torch.float64, torch.bfloat16


class _Rank:
    """This rank's seeded random tensors, and the float64 reference."""

    def __init__(self, tp: int, rank: int, device) -> None:
        from vllm.models.ergo.amd.mono import layout as L

        self.L, self.tp, self.rank, self.device = L, tp, rank, device
        self.h, self.local = L.HIDDEN, L.local(tp)
        self.qh, self.kvh = L.qh(tp), L.kvh(tp)
        self.ids = torch.empty(0, dtype=torch.long)  # the last reference's picks
        self.dead_rows = 0  # rows no pick of a slot reaches, over the references

    def randn(self, seed, shape, scale=1.0, dtype=torch.float32):
        g = torch.Generator(device=self.device).manual_seed(seed)
        x = torch.randn(shape, generator=g, device=self.device) * scale
        return x.to(dtype)

    def randbytes(self, seed, shape, lo=0, hi=256):
        g = torch.Generator(device=self.device).manual_seed(seed)
        return torch.randint(
            lo, hi, shape, generator=g, device=self.device, dtype=torch.uint8
        )

    def weights(self, mxfp8: tuple[bool, bool]) -> dict:
        from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            dequant_mxfp8_to_bf16,
            mxfp8_e4m3_quantize,
        )
        from vllm.models.ergo.amd.mono.stages.shared import pack_mxfp8

        L, h, r, local = self.L, self.h, self.rank, self.local
        si, inter, d = L.si(self.tp), L.INTER, L.HEAD_DIM
        w = {
            "w_o": self.randn(100 + r, (h, L.core(self.tp)), 0.03, BF),
            "post_attn_w": 1 + self.randn(1, (h,), 0.1),
            "attn_bc": torch.sigmoid(self.randn(2, (h,))),
            "attn_rc": torch.sigmoid(self.randn(3, (h,))),
            "ffn_w": 1 + self.randn(4, (h,), 0.1),
            "w_gate": self.randn(5, (L.EXPERTS, h), 0.02, BF),
            "router_bias": self.randn(6, (L.EXPERTS,), 0.02),
            "w_su": self.randn(200 + r, (si, h), 0.02, BF),
            "w_sd": self.randn(300 + r, (h, si), 0.02, BF),
            "enorm": 1 + self.randn(400 + r, (local, h), 0.1),
            "shared_scale": 1 + self.randn(7, (h,), 0.1),
            "post_ffn_w": 1 + self.randn(8, (h,), 0.1),
            "ffn_bc": torch.sigmoid(self.randn(9, (h,))),
            "ffn_rc": torch.sigmoid(self.randn(10, (h,))),
            "next_w": 1 + self.randn(11, (h,), 0.1),
            "w_qkv": self.randn(900 + r, (L.qkv_rows(self.tp), h), 0.02, BF),
            "q_norm_w": 1 + self.randn(12, (d,), 0.1),
            "k_norm_w": 1 + self.randn(13, (d,), 0.1),
        }
        inv = 1.0 / (1e6 ** (torch.arange(0, d, 2, device=self.device) / d))
        f = torch.arange(MAX_POS, device=self.device)[:, None] * inv[None]
        w["cos_sin"] = torch.cat([f.cos(), f.sin()], -1).contiguous()
        # the experts as AITER's MXFP4 MoE holds them, and their values
        w1 = self.randbytes(500 + r, (local, inter, h // 2))
        w1s = self.randbytes(600 + r, (local, inter, h // 32), 119, 122)
        w2 = self.randbytes(700 + r, (local, h, inter // 2))
        w2s = self.randbytes(800 + r, (local, h, inter // 32), 119, 122)
        self.experts = (w1, w1s, w2, w2s)
        w["w13"] = shuffle_weight_a16w4(w1, 16, False).contiguous()
        w["w13s"] = shuffle_scale_a16w4(w1s.reshape(-1, h // 32), local, False)
        w["w2"] = shuffle_weight_a16w4(w2, 16, False).contiguous()
        w["w2s"] = shuffle_scale_a16w4(w2s.reshape(-1, inter // 32), local, False)
        w["w13s"], w["w2s"] = w["w13s"].contiguous(), w["w2s"].contiguous()
        self.w_su, self.w_sd = w["w_su"], w["w_sd"]
        self.w_sd_bf16, self.mxfp8 = w["w_sd"], mxfp8
        for mx, name in zip(mxfp8, ("w_su", "w_sd")):
            if mx:
                codes, scales = mxfp8_e4m3_quantize(w[name].contiguous())
                setattr(self, name, dequant_mxfp8_to_bf16(codes, scales))
                w[name] = pack_mxfp8(w[name])
        self.w = w
        return w

    def tp_experts(self) -> dict:
        """The experts as the TP-sharded layers load them (no EP): this rank's
        rows of every expert's checkpoint tensors (w1 `r I / tp ..`, w2
        `r H / tp ..`, whole along K) in AITER's shuffle, every expert's
        output norm scale, and the shared down projection's rows
        `r H / tp ..` whole along its K (every rank's `w_sd` columns)."""
        from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

        L, tp, e = self.L, self.tp, self.L.EXPERTS
        rows = []
        for t in self.experts:
            # rank d's rows of each of this rank's experts go to rank d
            send = [c.contiguous() for c in t.chunk(tp, dim=1)]
            recv = [torch.empty_like(c) for c in send]
            torch.distributed.all_to_all(recv, send)
            rows.append(torch.cat(recv))
        w1, w1s, w2, w2s = rows
        enorm = [torch.empty_like(self.w["enorm"]) for _ in range(tp)]
        torch.distributed.all_gather(enorm, self.w["enorm"])

        def rows_of(t: torch.Tensor) -> torch.Tensor:
            send = [c.contiguous() for c in t.chunk(tp, dim=0)]
            recv = [torch.empty_like(c) for c in send]
            torch.distributed.all_to_all(recv, send)
            return torch.cat(recv, dim=1)

        # the weight as the layer packs it (MXFP8: its 32-wide blocks lie
        # within one rank's columns, so its values match EP's)
        w_sd = rows_of(self.w_sd_bf16)
        if self.mxfp8[1]:
            from vllm.models.ergo.amd.mono.stages.shared import pack_mxfp8

            w_sd = pack_mxfp8(w_sd)
        return {
            "w_sd": w_sd,
            "w13": shuffle_weight_a16w4(w1, 16, False).contiguous(),
            "w13s": shuffle_scale_a16w4(
                w1s.reshape(-1, self.h // 32), e, False
            ).contiguous(),
            "w2": shuffle_weight_a16w4(w2, 16, False).contiguous(),
            "w2s": shuffle_scale_a16w4(
                w2s.reshape(-1, L.INTER // 32), e, False
            ).contiguous(),
            "enorm": torch.cat(enorm),
        }

    def gather_sum(self, part: torch.Tensor) -> torch.Tensor:
        """Every rank's `part` as the bf16 partial it pushes, summed over the
        ranks and rounded to bf16 as the all-reduce stores it."""
        part = bf16_rne(part)
        parts = [torch.empty_like(part) for _ in range(self.tp)]
        torch.distributed.all_gather(parts, part)
        return bf16_rne(sum(parts))

    def routed_part(self, xq, ids, weights) -> torch.Tensor:
        """This rank's experts' share of the routed output (`xq` the
        MXFP8-rounded FFN input)."""
        w1, w1s, w2, w2s = self.experts
        part = torch.zeros(xq.shape[0], self.h, dtype=F64, device=self.device)
        for le in range(self.local):
            t, k = torch.nonzero(ids == self.rank * self.local + le, as_tuple=True)
            if t.numel() == 0:
                continue
            g = xq[t] @ dequant_mxfp4(w1[le], w1s[le]).t()
            a = _mxfp8_values(torch.relu(g).square())
            self.dead_rows += int((a == 0).all(0).sum())
            y = bf16_rne(a @ dequant_mxfp4(w2[le], w2s[le]).t())
            y = bf16_rne(y * _rstd(y) * self.w["enorm"][le].to(F64))
            part.index_add_(0, t, y * weights[t, k, None])
        return part

    def reference(self, x: dict) -> dict:
        """`res_out` and `out`, and the rows whose top-8 is not within 1e-4
        (well past fp32 logit rounding) of a tie: there the launch may pick
        another expert."""
        L = self.L
        w = {n: t.to(F64) for n, t in self.w.items() if t.is_floating_point()}
        branch = self.gather_sum(x["core"].to(F64) @ w["w_o"].t())
        res1 = w["attn_bc"] * branch * _rstd(branch) * w["post_attn_w"]
        res1 = res1 + w["attn_rc"] * x["residual"].to(F64)
        xb = bf16_rne(res1 * _rstd(res1) * w["ffn_w"])
        scores = torch.sigmoid(xb @ w["w_gate"].t())
        biased, ids = torch.topk(scores + w["router_bias"], L.TOPK + 1, dim=-1)
        clear = biased[:, -2] - biased[:, -1] > 1e-4
        ids = ids[:, : L.TOPK]
        weights = scores.gather(1, ids)
        weights = weights / weights.sum(-1, keepdim=True) * L.ROUTED_SCALE
        up = bf16_rne(xb @ self.w_su.to(F64).t())
        hs = bf16_rne(torch.relu(up).square())
        shared = self.gather_sum(hs @ self.w_sd.to(F64).t())
        shared = bf16_rne(shared * _rstd(shared) * w["shared_scale"])
        routed = self.gather_sum(self.routed_part(_mxfp8_values(xb), ids, weights))
        branch = bf16_rne(routed + shared)
        res_out = w["ffn_bc"] * branch * _rstd(branch) * w["post_ffn_w"]
        res_out = res_out + w["ffn_rc"] * res1
        out = bf16_rne(res_out * _rstd(res_out) * w["next_w"]).to(BF)
        return {"res_out": res_out, "out": out, "clear": clear, "ids": ids}

    def front(self, out, positions) -> dict:
        """The next layer's q, k, v from `out` (q / k norm, then the rotary
        embedding of a sliding-window layer)."""
        d, qh, kvh, w = self.L.HEAD_DIM, self.qh, self.kvh, self.w
        heads = bf16_rne(out.to(F64) @ w["w_qkv"].to(F64).t())
        heads = heads.view(-1, qh + 2 * kvh, d)
        qk = heads[:, : qh + kvh]
        norm = torch.stack([w["q_norm_w"]] * qh + [w["k_norm_w"]] * kvh).to(F64)
        qk = bf16_rne(qk * _rstd(qk) * norm)
        cs = w["cos_sin"][positions].to(F64)
        c, s = cs[:, None, : d // 2], cs[:, None, d // 2 :]
        x0, x1 = qk[..., 0::2], qk[..., 1::2]
        qk = bf16_rne(torch.stack([x0 * c - x1 * s, x1 * c + x0 * s], -1).flatten(-2))
        return {
            "q_out": qk[:, :qh].reshape(-1, qh * d),
            "k_out": qk[:, qh:].reshape(-1, kvh * d),
            "v_out": heads[:, qh + kvh :].reshape(-1, kvh * d),
        }


def _copies(rp, slots) -> np.ndarray:
    """Whether each expert has a copy on the next rank, for the copied sets
    `slots` (per block)."""
    copies = np.zeros(rp.world * rp.block, bool)
    for b, held in enumerate(slots):
        copies[b * rp.block + np.array(list(held), int)] = True
    return copies


def _ring_moves(ids: torch.Tensor, rp, copies) -> bool:
    """Whether the placement runs any pick of `ids` on the next rank."""
    from vllm.models.ergo.amd.ring_policy import owners

    picked = np.zeros(rp.world * rp.block, bool)
    picked[ids.flatten().cpu().numpy()] = True
    holder = owners(picked, copies, rp.block)
    return bool((holder[picked] != np.flatnonzero(picked) // rp.block).any())


def _ran(rp) -> torch.Tensor:
    """How often this rank ran each expert of layer 0 (the launches' count)."""
    from vllm.models.ergo.amd.ring_policy import EXPERTS, T_COUNT

    return rp.tables[T_COUNT : T_COUNT + EXPERTS].cpu().long()


def _ran_the_plan(rp, ran: torch.Tensor, copies) -> list[str]:
    """Spy (non-vacuity of the placement): across the ranks, the experts each
    rank ran in one launch are exactly `owners` of the experts they ran."""
    from vllm.distributed import get_tp_group
    from vllm.models.ergo.amd.ring_policy import owners

    every = [torch.empty_like(ran) for _ in range(rp.world)]
    torch.distributed.all_gather(every, ran, group=get_tp_group().cpu_group)
    runs = torch.stack(every).numpy()
    picked = runs.sum(0) > 0
    holder = owners(picked, copies, rp.block)
    want = np.stack([holder == r for r in range(rp.world)])
    return [] if (runs == want).all() else [f"rank {rp.rank}: ran {runs} not {want}"]


def _replan(rp, rank: int, k: int, step, margin: int) -> None:
    """Re-plan k (collective): pick counts that favour a different part of
    every block each time, so the copied sets drift off the first H experts
    and their slots off the experts' own indices."""
    from vllm.models.ergo.amd.ring_policy import WINDOW

    plan = None
    if rank == 0:
        e = np.arange(rp.world * rp.block)
        total = sum((e * 13 + 7 * j) % rp.block for j in range(k + 1))
        plan = rp.sched.replan({0: total}, 2 * WINDOW * (k + 1), WINDOW)
    rp.install(plan, step, margin)


def _mxfp8_values(x: torch.Tensor) -> torch.Tensor:
    """`x` rounded to MXFP8 as the launch quantizes the experts' inputs."""
    return M.dequant_mxfp8(*M.mxfp8(x.contiguous())).to(F64)


def _rstd(x: torch.Tensor) -> torch.Tensor:
    return torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)


def _check_layer(
    tp: int, rank: int, device, experts: str, mxfp8, widths,
    kv_past_4gib: bool = False, packed: bool = False, ring: int = 0,
    w2_rows: bool = False,
) -> None:  # fmt: skip
    from vllm.distributed import get_tp_group
    from vllm.models.ergo.amd.mono import layer as K
    from vllm.models.ergo.amd.mono.common import guard
    from vllm.models.ergo.amd.mono.common.peer import PeerBuffer
    from vllm.models.ergo.amd.mono.common.precompile import compile_only
    from vllm.models.ergo.amd.mono.ring import RingPool
    from vllm.models.ergo.amd.mono.runtime import RING_TENSORS
    from vllm.models.ergo.amd.ring_policy import pool_slots

    group = get_tp_group().cpu_group
    peer = PeerBuffer(K.peer_buffer_bytes(tp), group, rank, tp, device)
    K.arm_peer_regions(peer)
    torch.accelerator.synchronize()
    torch.distributed.barrier(group=group)
    epoch = torch.zeros(guard.GUARD_WORDS + K.BLOCKS, dtype=torch.int32, device=device)
    ticks = guard.deadline_ticks(20.0)
    lo = ticks & 0xFFFFFFFF
    epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
    epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32

    me = _Rank(tp, rank, device)
    ep = me.weights(mxfp8)
    dense = None
    if w2_rows:
        from amd_kernels.moe import prepare_relu2_norm_expert_weights

        if not ring:
            dense = {n: ep[n].clone() for n in ("w2", "w2s")}
        # w2 re-laid in place, as the experts route does at load
        got = prepare_relu2_norm_expert_weights(
            ep["w13"], ep["w13s"], ep["w2"], ep["w2s"], me.L.TOPK,
            shuffled=True, tokens=max(widths), w2_rows=True,
        )  # fmt: skip
        assert not isinstance(got, str), got
    # TP-sharded: this rank's slices of every expert
    tensors = ep | (me.tp_experts() if experts == "tp" else {})
    if ring:
        rp = RingPool(
            {0: {k: ep[k] for k in RING_TENSORS}}, get_tp_group(), ring, device
        )
        tensors |= rp.ext[0] | {"ring_tables": rp.tables}
        if not rp.static:
            # tables away from the load-time placement
            for k in range(4):
                _replan(rp, rank, k, lambda: 0, 0)
    if packed:
        from vllm.models.ergo.amd.mono.stages.gemv import pack_weight

        tensors |= {n: pack_weight(ep[n]).contiguous() for n in ("w_o", "w_qkv")}
    failures = []
    moving = 0
    before = None  # the copied sets before the switch the launches cross
    try:
        for s in widths:
            key = K.LayerBuild(
                tokens=s,
                tp=tp,
                kv_block_size=KV_BLOCK,
                tpx=experts == "tp",
                shared_up_mxfp8=mxfp8[0],
                shared_down_mxfp8=mxfp8[1],
                wo_packed=packed,
                wqkv_packed=packed,
                ring=pool_slots(ring, 32) if ring else 0,
                w2_rows=w2_rows,
            )
            # every rank compiles before the first launch's waits start
            compile_only(K.build_layer(key))
            scratch = torch.zeros(
                K.scratch_bytes(K.scratch_layout(s, tp, w2_rows)),
                dtype=torch.uint8,
                device=device,
            )
            K.arm_scratch(scratch, s, tp)
            other = None
            if dense is not None:
                dkey = msgspec.structs.replace(key, w2_rows=False)
                compile_only(K.build_layer(dkey))
                dscratch = torch.zeros(
                    K.scratch_bytes(K.scratch_layout(s, tp)),
                    dtype=torch.uint8,
                    device=device,
                )
                K.arm_scratch(dscratch, s, tp)
                other = (dkey, tensors | dense, dscratch)
            if ring and not rp.static and s == widths[0]:
                # a switch the launches cross: this width's first step runs on
                # the tables in force, its second on the new ones
                before = _copies(rp, rp.sched.slots[0])
                _replan(rp, rank, 4, lambda: int(epoch[0]), STEPS)
            for step in range(STEPS):
                ran = _ran(rp) if ring and not rp.static else None
                failures += _check_step(
                    me, key, tensors, scratch, peer, epoch, step, kv_past_4gib,
                    rp if ring else None, other,
                )  # fmt: skip
                if ring:
                    copies = _copies(rp, rp.sched.slots[0])
                    if not rp.static and int(epoch[0]) < rp.switch:
                        copies = before
                    if ran is not None:
                        failures += _ran_the_plan(rp, _ran(rp) - ran, copies)
                    moving += _ring_moves(me.ids, rp, copies)
    finally:
        if ring:
            rp.close()
        peer.close()
    assert not failures, failures
    # non-vacuity: the row skip's inputs have dead rows; some step's routing
    # moves picks to the next rank, and below the full ring some copy sits
    # away from its expert's index
    assert not w2_rows or me.dead_rows > 0
    assert not ring or moving > 0
    assert (
        not ring
        or rp.static
        or any(e != s for slots in rp.sched.slots[0] for e, s in slots.items())
    )


def _check_step(
    me, key, tensors, scratch, peer, epoch, step, kv_past_4gib=False, ring=None,
    other=None,
) -> list[str]:  # fmt: skip
    """One launch against the reference; `other`: (key, tensors, scratch) of
    another build that must give the same outputs on the same inputs."""
    from vllm.distributed import get_tp_group
    from vllm.models.ergo.amd.mono import layer as K
    from vllm.models.ergo.amd.mono.common import guard

    L, s, tp, rank, device = me.L, key.tokens, me.tp, me.rank, me.device
    kvh, d = L.kvh(tp), L.HEAD_DIM
    seed = 7 * s + step
    x = {
        "core": me.randn(1000 * seed + rank, (s, L.core(tp)), 1.0, BF),
        "residual": me.randn(1000 * seed + 99, (s, L.HIDDEN)),
    }
    g = torch.Generator(device=device).manual_seed(seed)
    positions = torch.randint(0, MAX_POS, (s,), generator=g, device=device)
    slots = torch.randperm(KV_BLOCKS * KV_BLOCK, generator=g, device=device)
    slots = slots[:s].clone()
    blocks = KV_BLOCKS
    if kv_past_4gib:
        # the cache just past 4 GiB, the slots in its last KV_BLOCKS blocks
        blocks = (1 << 32) // (kvh * KV_BLOCK * 2 * d) + KV_BLOCKS
        slots += (blocks - KV_BLOCKS) * KV_BLOCK
    if s > 2:
        slots[-1] = -1  # a padding row

    def launch(key, tensors, scratch) -> dict:
        out = {
            "out": torch.zeros(s, L.HIDDEN, dtype=BF, device=device),
            "res_out": torch.zeros(s, L.HIDDEN, device=device),
            "q_out": torch.zeros(s, L.qh(tp) * d, dtype=BF, device=device),
            "k_out": torch.zeros(s, kvh * d, dtype=BF, device=device),
            "v_out": torch.zeros(s, kvh * d, dtype=BF, device=device),
            "kv_cache": torch.zeros(
                blocks, kvh, KV_BLOCK, 2 * d, dtype=torch.uint8, device=device
            ),
        }
        args = tensors | x | out
        args |= {
            "positions": positions,
            "slot_mapping": slots,
            "k_scale": torch.full((1,), K_SCALE, device=device),
            "v_scale": torch.full((1,), V_SCALE, device=device),
        }
        epoch[:1].add_(1)
        if ring is not None:
            ring.set_phase(epoch)
        torch.accelerator.synchronize()
        torch.distributed.barrier(group=get_tp_group().cpu_group)
        K.run_layer(
            key, args, scratch=scratch, peers=peer.addresses, rank=rank,
            epoch=epoch, layer=0, front=True, rope=True, kv=2,
        )  # fmt: skip
        torch.accelerator.synchronize()
        return out

    where = f"rank {rank} rows {s} step {step}"
    bad: dict = {}
    out = launch(key, tensors, scratch)
    if other is not None:
        got = launch(*other)
        if diff := [n for n in out if not torch.equal(out[n], got[n])]:
            bad["unequal to the other build"] = diff
    errors = epoch[list(guard.ERROR_WORDS)].tolist()
    if any(errors):
        return [f"{where}: guard error words {errors}"]
    ref = me.reference(x)
    me.ids = ref["ids"]
    rows = ref["clear"]
    if int((~rows).sum()) > max(1, s // 4):
        bad["near-tie rows"] = int((~rows).sum())
    # bf16 / fp32 stores of the same values, fp32 accumulation in a different
    # order, and the experts' bf16 partials; the front from the launch's own
    # `out`
    got = {n: (out[n][rows], ref[n][rows]) for n in ("out", "res_out")}
    front = me.front(out["out"], positions)
    got |= {n: (out[n], front[n]) for n in front}
    for n, (a, b) in got.items():
        c, r = M.cos(a, b), M.rel(a, b)
        cos_min, rel_max = BOUNDS.get(n, (0.999, 1e-2))
        if not (c >= cos_min and r < rel_max):
            bad[n] = (c, r)
    # the launch's own k / v, as e4m3 over their scales, at the live slots;
    # every other cache byte untouched
    cache = out["kv_cache"].transpose(1, 2).reshape(-1, kvh, 2 * d)
    live = slots >= 0
    k = out["k_out"][live].view(-1, kvh, d).float() / K_SCALE
    v = out["v_out"][live].view(-1, kvh, d).float() / V_SCALE
    want = torch.cat([k, v], -1).to(torch.float8_e4m3fn).view(torch.uint8)
    got = cache[slots[live]]
    cache[slots[live]] = 0
    if not torch.equal(got, want) or cache.any():
        bad["kv_cache"] = float((got == want).float().mean())
    return [f"{where}: {bad}"] if bad else []


def _worker(monkeypatch, tp_size, pp_size, rank, port, case) -> None:
    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        _, experts, mxfp8, widths = CASES[case]
        _check_layer(
            tp_size, rank, device, experts, mxfp8, widths, case in KV_PAST_4GIB,
            case in PACKED_PROJ, RING.get(case, 0), case in ROW_SKIP,
        )  # fmt: skip


def _remote(case: str):
    @ray.remote(num_gpus=1, max_calls=1)
    def run(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
        _worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port, case)

    return run


@pytest.mark.skipif(not M.on_gfx950(), reason="the launch targets gfx950")
@pytest.mark.parametrize("case", list(CASES))
def test_layer_launch_matches_the_reference(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    tp = CASES[case][0]
    if torch.accelerator.device_count() < tp:
        pytest.skip(f"needs {tp} GPUs")
    pytest.importorskip("flydsl")
    if case in ROW_SKIP and not M.w2_rows_ready():
        pytest.skip("needs amd_kernels with w2 rows")
    multi_process_parallel(monkeypatch, tp, 1, _remote(case))
