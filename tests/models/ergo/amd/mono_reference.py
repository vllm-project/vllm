# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Helpers of the Ergo mono decode tests (`tests/models/ergo/amd/test_mono_*.py`).

- `build_model`: a four-layer Ergo (one dense layer, three MoE layers) at the
  checkpoint's real shapes (the launch is built for nothing else), its random
  weights in the checkpoint's formats -- MXFP4 routed experts, BF16 linears,
  fp32 norms -- put through vLLM's own post-load processing (AITER's MXFP4
  shuffle, the residual coefficients), one TP rank of it, with the routed
  experts expert-parallel or TP-sharded.
- `make_mono`: an `ErgoMono` of that model with launches of given widths.
- `launch`: one `ergo_layer` launch of a `ErgoMono`, as it makes it for one
  MoE layer (`ErgoMono._layer`).
- `routed_reference`: the routed experts as the launch computes them --
  MXFP8 activations (the launch's own, read off its scratch) x MXFP4 weights,
  ReLU², the intermediate requantized to MXFP8, the per-expert RMSNorm, the
  route-weighted sum -- in float64, so only the launch's fp32 accumulation
  order and its bf16 roundings separate the two.
"""

import inspect
import json
import tempfile
import zlib
from pathlib import Path
from typing import Any

import torch

from tests.models.common.specialized_decode.reference import (
    ceil_code,
    dequant_fp8,
    dequant_mxfp4,
    f32_rne,
    to_e4m3_rne,
)
from vllm.platforms import current_platform

BF16 = torch.bfloat16
F32 = torch.float32
F64 = torch.float64

# The checkpoint's config (Amazon-FMR/Ergo), cut to four layers: layer 0 is the
# dense block; 1 and 2 are sliding-window layers (RoPE), 3 a global layer (no
# position encoding). The vocabulary and the position range are cut too: the
# launch reads neither.
CONFIG: dict[str, Any] = {
    "architectures": ["ErgoForCausalLM"],
    "model_type": "ergo",
    "bos_token_id": 2,
    "eos_token_id": 1,
    "pad_token_id": 0,
    "first_dense_intermediate_size": 32768,
    "global_attention_every_n_layers": 4,
    "global_attention_scale": None,
    "head_dim": 128,
    "hidden_size": 8192,
    "intermediate_size": 4096,
    "local_attention_window": 512,
    "max_position_embeddings": 4096,
    "moe_expert_output_rms_norm": True,
    "moe_intermediate_size": 4096,
    "moe_latent_size": 0,
    "moe_load_balance_strategy": "deepseek",
    "moe_routed_scaling_factor": 2.8284271247461903,
    "moe_routing_method": "sigmoid_topk",
    "num_attention_heads": 64,
    "num_dense_blocks": 1,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 4,
    "num_key_value_heads": 8,
    "quantization_config": {"quant_method": "mxfp4"},
    "rms_norm_eps": 1e-12,
    "rope_theta": 1000000.0,
    "shared_intermediate_size": 8192,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "vocab_size": 1024,
}
MOE_LAYERS = (1, 2, 3)
KV_BLOCK = 64  # the recipe's block size
# Per-tensor KV scales of the fp8 cache: powers of two, so a scale the launch
# multiplies by its inverse and one vLLM's insert divides by round alike; not
# 1, so a scale applied twice, or not at all, shows.
K_SCALE, V_SCALE = 0.5, 2.0


def is_local(layer_id: int) -> bool:
    """A sliding-window layer (`ErgoConfig.is_local_layer`)."""
    return (layer_id + 1) % CONFIG["global_attention_every_n_layers"] != 0


def on_gfx950() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


def w2_rows_ready() -> bool:
    """Whether the installed amd_kernels lays w2 out in rows
    (`ergo_relu2_row_skip`)."""
    try:
        from amd_kernels.moe import prepare_relu2_norm_expert_weights
    except ImportError:
        return False
    return "w2_rows" in inspect.signature(prepare_relu2_norm_expert_weights).parameters


# ---------------------------------------------------------------- the model


def engine_config(
    tp: int,
    quant: dict | None = None,
    ep: bool = True,
    max_tokens: int | None = None,
    routes: tuple[str, ...] = (),
):
    from vllm.engine.arg_utils import EngineArgs

    model_dir = Path(tempfile.mkdtemp(prefix="ergo_mono_"))
    (model_dir / "config.json").write_text(json.dumps(CONFIG))
    vc = EngineArgs(
        model=str(model_dir),
        tensor_parallel_size=tp,
        enable_expert_parallel=ep,
        moe_backend="aiter",
        load_format="dummy",
        skip_tokenizer_init=True,
        max_model_len=CONFIG["max_position_embeddings"],
        block_size=KV_BLOCK,
        monokernel=True,
        quantization_config=quant,
        max_num_batched_tokens=max_tokens,
    ).create_engine_config()
    # The reference is vLLM's stock modules on their own weight layout: of the
    # `amd_kernels` routes only `routes` run, ones that read that layout as is.
    akr = vc.kernel_config.amd_kernels
    akr.enabled = bool(routes)
    akr.disabled_routes = [r for r in _ergo_routes() if r not in routes]
    return vc


def _ergo_routes() -> list[str]:
    from vllm.models.ergo.amd import akr_attention, akr_glue, akr_spec
    from vllm.models.ergo.amd.ops import moe

    return [r for m in (akr_attention, akr_glue, akr_spec, moe) for r in m.ROUTES.names]


def make_mono(vc, model, widths):
    """An `ErgoMono` of `model` whose launches are built for `widths`, as if
    vLLM captured FULL decode graphs of them (`runtime.launch_widths`)."""
    from vllm.models.ergo.amd.mono import runtime

    saved = runtime.launch_widths
    runtime.launch_widths = lambda vllm_config, decode_query_len: tuple(widths)
    try:
        return runtime.ErgoMono(model, vc)
    finally:
        runtime.launch_widths = saved


_SHARDED = (
    "embed_tokens",
    "lm_head",
    ".wqkv.",
    ".wo.",
    "shared_up_proj",
    "shared_down_proj",
    "feed_forward.up.",
    "feed_forward.down.",
    "routed_experts.",
)


@torch.no_grad()
def _fill(name: str, t: torch.Tensor, rank: int, ep: bool = True) -> None:
    """A random value for every weight, seeded by its name: alike on every
    rank for the replicated ones (the router, every norm, and every expert's
    output norm scale without EP), per rank for the shards. The MXFP4 scales
    (2^-10 .. 2^-6) keep every expert's ReLU² intermediate and output near
    1."""
    sharded = any(s in name for s in _SHARDED) and (
        ep or not name.endswith("expert_output_norm_scale")
    )
    seed = zlib.crc32(name.encode()) + (1_000_003 * rank if sharded else 0)
    g = torch.Generator(device=t.device).manual_seed(seed)

    def randn(scale=1.0, shift=0.0):
        return torch.randn(t.shape, generator=g, device=t.device) * scale + shift

    u8 = t.view(torch.uint8) if t.dtype in (torch.uint8, torch.float4_e2m1fn_x2) else t
    if t.dtype == torch.uint8 and "scale" in name:
        t.copy_(torch.randint(117, 122, t.shape, generator=g, device=t.device))
    elif u8.dtype == torch.uint8:
        u8.copy_(torch.randint(0, 256, u8.shape, generator=g, device=t.device))
    elif not torch.is_floating_point(t):
        return
    elif "norm" in name:  # every RMSNorm weight and the expert norm scales
        t.copy_(randn(0.1, 1.0))
    elif name.endswith("residual.scale"):
        t.copy_(randn())
    elif name.endswith("router_bias"):
        t.copy_(randn(0.1))
    elif name.endswith("embed_tokens.weight"):
        t.copy_(randn())
    else:
        t.copy_(randn(0.02))


def build_model(
    tp: int,
    rank: int,
    device,
    ep: bool = True,
    max_tokens: int | None = None,
    routes: tuple[str, ...] = (),
):
    """(vllm config, `ErgoModel`, every MoE layer's MXFP4 experts as loaded:
    layer -> (w13, w13 scale, w2, w2 scale), `[experts, N, K / 2]` and
    `[experts, N, K / 32]` uint8) on this rank: with `ep` its whole experts,
    else its rows of every expert (w13 `r I / tp ..`, w2 `r H / tp ..`). Its
    attention computes nothing (`stand_in_attention`). `max_tokens`: the
    scheduler's batched-token cap, vLLM's default if None; `routes`: the
    `amd_kernels` routes on (`engine_config`)."""
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.ergo.amd.model import ErgoModel
    from vllm.utils.torch_utils import set_default_torch_dtype

    vc = engine_config(tp, ep=ep, max_tokens=max_tokens, routes=routes)
    with set_current_vllm_config(vc), set_default_torch_dtype(BF16), device:
        model = ErgoModel(vllm_config=vc, prefix="model")
    for name, p in model.named_parameters():
        _fill(name, p.data, rank, ep)
    experts = {}
    for i in MOE_LAYERS:
        e = model.layers[i].feed_forward.experts.routed_experts
        experts[i] = tuple(
            getattr(e, n).data.view(torch.uint8).clone()
            for n in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
        )
    with set_current_vllm_config(vc):
        process_weights_after_loading(model, vc.model_config, device)
    stand_in_attention(model)
    return vc, model, experts


def stand_in_attention(model) -> None:
    """Every layer's attention op returns its query (the next layer's core is
    its q): the decoder layers then run without KV caches or metadata, and the
    query is still the launch's front output a stock layer consumes."""

    def query(q, k, v, *args, **kwargs):
        return q.contiguous().clone()

    for layer in model.layers:
        layer.attention.attn.forward = query


def kv_cache(tp: int, blocks: int, fp8: bool, device) -> torch.Tensor:
    """A ROCM_AITER_FA cache of one layer: `[blocks, kv heads, block, 2 D]`,
    uint8 for fp8."""
    from vllm.models.ergo.amd.mono import layout as L

    shape = (blocks, L.kvh(tp), KV_BLOCK, 2 * L.HEAD_DIM)
    return torch.zeros(shape, dtype=torch.uint8 if fp8 else BF16, device=device)


def insert_kv(cache, k, v, slots, fp8: bool, k_scale, v_scale) -> None:
    """VLLM's own insert of the ROCM_AITER_FA backend
    (`do_kv_cache_update`, non-shuffled layout)."""
    from vllm.models.ergo.amd.mono import layout as L

    kvh, d = cache.shape[1], L.HEAD_DIM
    key_cache, value_cache = cache.transpose(1, 2).split(d, dim=-1)
    if fp8:
        f8 = current_platform.fp8_dtype()
        key_cache, value_cache = key_cache.view(f8), value_cache.view(f8)
    torch.ops._C_cache_ops.reshape_and_cache_flash(
        k.view(-1, kvh, d),
        v.view(-1, kvh, d),
        key_cache,
        value_cache,
        slots,
        "fp8" if fp8 else "auto",
        k_scale,
        v_scale,
    )


def step_inputs(s: int, tp: int, rank: int, device, seed: int = 0) -> dict:
    """A verify step of `s` rows: sequences of 7 rows (DSpark k = 6), the
    rows past the last whole sequence padding (slot -1, position 0, as the
    FULL graph pads a step), each sequence in its own KV blocks. `core` is
    this rank's attention output (its heads), the rest alike on every rank."""
    from vllm.models.ergo.amd.mono import layout as L

    g = torch.Generator().manual_seed(1000 + seed)
    positions, slots = [], []
    for row in range(s):
        seq, j = divmod(row, 7)
        if s > 7 and (seq + 1) * 7 > s:
            positions.append(0)
            slots.append(-1)
            continue
        pos = 100 + 300 * seq + j
        positions.append(pos)
        slots.append((1 + 4 * seq) * KV_BLOCK + pos % KV_BLOCK)
    residual = torch.randn(s, L.HIDDEN, generator=g)
    gc = torch.Generator().manual_seed(2000 + seed + 7919 * rank)
    return {
        "positions": torch.tensor(positions, dtype=torch.int64, device=device),
        "slots": torch.tensor(slots, dtype=torch.int64, device=device),
        "residual": residual.to(device),
        "core": torch.randn(s, L.core(tp), generator=gc).to(BF16).to(device),
        "input_ids": torch.randint(0, CONFIG["vocab_size"], (s,), generator=g).to(
            device
        ),
    }


# ---------------------------------------------------------------- the launch


def launch(
    mono, i: int, s: int, core, residual, positions, kv=None, new_step=True
) -> dict:
    """Layer `i`'s launch at `s` rows as `ErgoMono._layer` makes it,
    on a new step epoch unless not `new_step` (the launches of one step share
    an epoch, told apart by their layer). `kv`: (mode 1 bf16 / 2 fp8, cache,
    slots, k scale, v scale) for the next layer's insert, None for none.
    -> its outputs (`out`, `res_out` and, with the front, `q`, `k`, `v`)."""
    from vllm.models.ergo.amd.mono.layer import run_layer
    from vllm.models.ergo.amd.mono.runtime import FRONT_ABI

    layer = mono.model.layers[i]
    dev = residual.device
    out = torch.empty(s, residual.shape[1], dtype=mono.dtype, device=dev)
    res_out = torch.empty_like(residual)
    front, rope = mono.front.get(i, (None, False))
    outs = {"out": out, "res_out": res_out}
    mode = 0
    if front is not None:
        kv_w = mono.kvh * layer.attention.head_dim
        q, k, v = (
            torch.empty(s, w, dtype=mono.dtype, device=dev)
            for w in (layer.attention.q_size, kv_w, kv_w)
        )
        outs |= {"q": q, "k": k, "v": v}
        ft = {**front, "positions": positions, "q_out": q, "k_out": k, "v_out": v}
        if kv is None:
            ft |= dict.fromkeys(("kv_cache", "slot_mapping", "k_scale", "v_scale"), out)
        else:
            mode = kv[0]
            ft |= dict(zip(("kv_cache", "slot_mapping", "k_scale", "v_scale"), kv[1:]))
    else:
        ft = dict.fromkeys(FRONT_ABI, out)
    key = mono.keys[s]
    if new_step:
        mono.epoch[:1].add_(1)
    run_layer(
        key,
        {
            **mono.tensors[i],
            **ft,
            "core": core,
            "residual": residual,
            "out": out,
            "res_out": res_out,
        },
        scratch=mono.scratch[s],
        peers=mono.peer.addresses,
        rank=mono.rank,
        epoch=mono.epoch,
        layer=i,
        front=front is not None,
        rope=rope,
        kv=mode,
    )
    return outs


def scratch_views(mono, s: int) -> dict:
    """The launch's own intermediates at `s` rows, from its scratch: `res1`
    (the residual after attention, fp32), `x` (the MoE input, bf16), `xq` /
    `xqs` (x in MXFP8: e4m3 codes and e8m0 bytes)."""
    from vllm.models.ergo.amd.mono import layout as L
    from vllm.models.ergo.amd.mono.layer import scratch_layout

    lay = scratch_layout(s, mono.tp_size)
    raw = mono.scratch[s]

    def at(name, nbytes):
        off = lay[name][0]
        return raw[off : off + nbytes]

    h = L.HIDDEN
    return {
        "res1": at("res1", s * h * 4).view(F32).view(s, h),
        "x": at("xbuf", s * h * 2).view(BF16).view(s, h),
        "xq": at("xq", s * h).view(s, h),
        "xqs": at("xqs", s * h // 32).view(s, h // 32),
    }


# ---------------------------------------------------------------- references


def mxfp8(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 `[rows, K]` -> (e4m3 codes as uint8, e8m0 codes as uint8 a 32-K
    block) by the launch's rule (`boundary.e8m0`): the E8M0 round-up of
    fp32(amax * fp32(1 / 448)), at least code 1, so the block never
    overflows; the values E4M3 RNE."""
    rows, k = v.shape
    blocks = f32_rne(v).view(rows, k // 32, 32)
    inv = f32_rne(torch.tensor(1 / 448, dtype=F64)).item()
    code = ceil_code(f32_rne(blocks.abs().amax(-1) * inv)).clamp_min(1)
    scaled = blocks * torch.exp2(127.0 - code.to(F64)).unsqueeze(-1)
    q = to_e4m3_rne(scaled, fnuz=False).to(torch.float8_e4m3fn)
    return q.view(torch.uint8).view(rows, k), code.to(torch.uint8)


def dequant_mxfp8(q: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    return dequant_fp8(q, codes, (1, 32), fnuz=False)


def route(x: torch.Tensor, moe, tie: float = 1e-4):
    """VLLM's routing of `x` (sigmoid, the biased scores pick, the unbiased
    weigh, renormalized and scaled) in float64 -> (expert ids [S, 8], weights
    [S, 8], rows whose 8th and 9th biased scores are `tie` or more apart: the
    rows the launch's fp32 logits must route alike)."""
    logits = x.to(F64) @ moe.gate.weight.to(F64).T
    scores = logits.sigmoid()
    biased = scores + moe.router_bias.to(F64)
    top = biased.topk(9, dim=-1)
    ids = top.indices[:, :8]
    w = scores.gather(1, ids)
    w = w / w.sum(-1, keepdim=True) * moe.routed_scaling_factor
    return ids, w, (top.values[:, 7] - top.values[:, 8]) >= tie


def routed_reference(view: dict, moe, experts, tp: int, rank: int, eps: float):
    """The routed experts' output (bf16 `[S, H]`, every rank's experts
    summed) of the MXFP8 input `view["xq"]` / `view["xqs"]` and the routing of
    `view["x"]`, as the launch computes it: h = x̃ w1ᵀ, v = relu(h)² in fp32 ->
    MXFP8 (the launch's rule) -> y = ṽ w2ᵀ -> bf16, rstd over y, each pick's
    bf16(y rstd scale) x its weight, summed. Accumulations in float64."""
    from vllm.distributed import get_tp_group
    from vllm.models.ergo.amd.mono import layout as L

    w13, w13s, w2, w2s = experts
    local = L.local(tp)
    enorm = moe.experts.routed_experts.expert_output_norm_scale.to(F64)
    xt = dequant_mxfp8(view["xq"], view["xqs"])
    ids, weights, _ = route(view["x"], moe)
    out = torch.zeros(xt.shape, dtype=F64, device=xt.device)
    for el in range(local):
        rows, ks = (ids == rank * local + el).nonzero(as_tuple=True)
        if rows.numel() == 0:
            continue
        w1 = dequant_mxfp4(w13[el], w13s[el])  # [I, H]
        h = (xt[rows] @ w1.T).float()
        v = torch.relu(h).square()
        vq = dequant_mxfp8(*mxfp8(v))
        w2d = dequant_mxfp4(w2[el], w2s[el])  # [H, I]
        y = (vq @ w2d.T).to(BF16).to(F64)
        rstd = torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
        term = (y * rstd * enorm[el]).to(BF16).to(F64)
        out.index_add_(0, rows, term * weights[rows, ks].unsqueeze(-1))
    torch.distributed.all_reduce(out, group=get_tp_group().device_group)
    return out.to(BF16)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    """Relative L2 error of `a` against `b`."""
    a, b = a.double().reshape(-1), b.double().reshape(-1)
    return ((a - b).norm() / b.norm()).item()


def cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().reshape(-1), b.double().reshape(-1)
    return torch.nn.functional.cosine_similarity(a, b, dim=0).item()


def same_on_every_rank(t: torch.Tensor) -> bool:
    """Whether every rank of the TP group holds `t` bit for bit."""
    from vllm.distributed import get_tp_group

    group = get_tp_group()
    raw = t.contiguous().view(torch.uint8).reshape(-1)
    got = torch.empty(group.world_size, raw.numel(), dtype=torch.uint8, device=t.device)
    torch.distributed.all_gather_into_tensor(got, raw, group=group.device_group)
    return bool((got == raw).all())


def init_worker(monkeypatch, tp: int, pp: int, rank: int, port) -> torch.device:
    """A Ray worker's rank of a TP group, AITER's MoE on (the recipe's
    `--moe-backend aiter`)."""
    from tests.utils import (
        ensure_model_parallel_initialized,
        init_test_distributed_environment,
    )
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.v1.worker.workspace import init_workspace_manager

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
    rocm_aiter_ops.refresh_env_variables()
    device = torch.device(f"cuda:{rank}")
    torch.accelerator.set_device_index(device)
    init_test_distributed_environment(tp, pp, rank, port)
    ensure_model_parallel_initialized(tp, pp)
    init_workspace_manager(device)
    return device
