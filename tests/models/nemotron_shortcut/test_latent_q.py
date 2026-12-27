# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""The latent fc2 norm + quant fold (resid_quant.fc2_norm_quant_project): the
MoE's routed output transform runs RMSNorm + the latent fc2's static FP8 input
quant as one kernel, vLLM's rms_norm_static_fp8_quant.

The unfused bytes come from two kernels: vLLM's C rms_norm (vllm_c, the IR
priority the transform sets) and Inductor's compiled QuantFP8 (static, per
tensor), copied verbatim below from a compile cache of the model's blocks (as
test_resid_quant.py's ref_q8). The fused op must write the same FP8 bytes,
eager and in a CUDA graph, for every scale it accepts.
"""

import pytest
import torch

from vllm.triton_utils import tl, triton

H = 1024  # moe_latent_size
TS = (1, 2, 3, 7, 16, 128, 240, 241, 255, 256, 1440, 1664, 2048, 3584, 5376, 8192)
SCALES = (9.0 / 448.0, 0.0123, 0.0371, 0.5, 1.7, 1e-3)
EPS = 1e-5
# Synthetic latent fc2 static input scales (float32 bits), in the range such scales take.
FC2_SCALES = (
    "0x3a0f5c29",
    "0x39a3d70a",
    "0x3a3c6a7f",
    "0x39d1b717",
    "0x3a6bedfa",
    "0x3a9d4952",
    "0x3b03126f",
    "0x3a83126f",
    "0x3941b717",
    "0x3b8d4fdf",
)


# The static FP8 quant (QuantFP8.forward_native, PER_TENSOR, as compiled).
@triton.jit
def triton_poi_fused__to_copy_clamp_mul_reciprocal_0(
    in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK: tl.constexpr
):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x2), xmask).to(tl.float32)
    tmp2 = tl.load(in_ptr1 + (0))
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK])
    tmp1 = tmp0.to(tl.float32)
    tmp4 = tl.full([1], 1.0, tl.float32)
    tmp5 = tmp4 / tmp3
    tmp6 = tmp1 * tmp5
    tmp7 = tl.full([1], -448.0, tl.float32)
    tmp8 = tl.maximum(tmp6, tmp7, tl.PropagateNan.ALL)
    tmp9 = tl.full([1], 448.0, tl.float32)
    tmp10 = tl.minimum(tmp8, tmp9, tl.PropagateNan.ALL)
    tmp11 = tmp10.to(tl.float8e4nv)
    tl.store(out_ptr0 + (x2), tmp11, xmask)


def ref_q8(x_bf16, s):
    out = torch.empty(x_bf16.shape, dtype=torch.float8_e4m3fn, device=x_bf16.device)
    n = x_bf16.numel()
    triton_poi_fused__to_copy_clamp_mul_reciprocal_0[(triton.cdiv(n, 1024),)](
        x_bf16, s, out, n, XBLOCK=1024, num_warps=4
    )
    return out


def ref_norm(x, w, eps=EPS):
    # vllm_c's rms_norm (vllm/kernels/vllm_c.py): a fresh output, the C kernel.
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    torch.ops._C.rms_norm(out, x, w, eps)
    return out


def ref(x, w, s, eps=EPS):
    return ref_q8(ref_norm(x, w, eps), s)


def c_scale(s):
    # The fold's scale for the C op: its IEEE 1.0f / s' equals Inductor's 1 / s.
    from vllm.models.nemotron_shortcut.nvidia import resid_quant as rq

    # None if no float32 s' exists (the fold then keeps the unfused path for that layer).
    c = rq.c_scale_for(float(rq.inductor_reciprocal(s).item()))
    return (
        None if c is None else torch.tensor([c], dtype=torch.float32, device=s.device)
    )


NO_SP = []  # scales the fold leaves on the unfused path (no s')


def fused(x, w, s, eps=EPS, raw=False):
    """What the fold computes: the C op with s' (raw: with s itself); no s' -> the unfused path."""
    sc = s if raw else c_scale(s)
    if sc is None:
        NO_SP.append(float(s))
        return ref(x, w, s, eps)
    q = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    torch.ops._C.rms_norm_static_fp8_quant(q, x, w, sc, eps)
    return q


def check_scales(n=400, T=4096, seed=11):
    """Random static scales (log-uniform 1e-4..2): raw s (the C op's IEEE reciprocal)
    vs the matched s' (the fold), against the unfused bytes on a 4096 x H input."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    ss = torch.exp(torch.empty(n).uniform_(-9.2, 0.7, generator=g)).tolist() + list(
        SCALES
    )
    x, w = _inputs(T, seed=seed)
    raw_bad = adj_bad = no_sp = 0
    raw_bytes = 0
    for v in ss:
        st = torch.tensor([v], dtype=torch.float32, device="cuda")
        r = ref(x, w, st)
        nr = _diff(r, fused(x, w, st, raw=True))
        raw_bad += nr > 0
        raw_bytes += nr
        if c_scale(st) is None:
            no_sp += 1  # the fold keeps the unfused path: nothing to compare
            continue
        adj_bad += _diff(r, fused(x, w, st)) > 0
    return {"scales": len(ss), "raw_scales_differing": int(raw_bad), "raw_bytes": int(raw_bytes),
            "no_s_prime": int(no_sp), "matched_scales_differing": int(adj_bad)}  # fmt: skip


def check_layer_scales(T=16384, seed=13):
    """Per-layer scales (FC2_SCALES): k = layers with an s' (the fold's eligible layers), and per
    layer raw s vs matched s' against the unfused bytes on a 16384 x H input. The norm weight is
    scaled by 64 s so that y / s spans E4M3's normal range (w ~ 1 would saturate at these s)."""
    import numpy as np

    from vllm.models.nemotron_shortcut.nvidia import resid_quant as rq

    x, w = _inputs(T, seed=seed)
    layers, k, adj_bad = [], 0, 0
    for hx in FC2_SCALES:
        v = float(np.array([int(hx, 16)], dtype=np.uint32).view(np.float32)[0])
        st = torch.tensor([v], dtype=torch.float32, device="cuda")
        wl = (w.float() * (64.0 * v)).to(torch.bfloat16)
        inv = np.float32(rq.inductor_reciprocal(st).item())
        rn = np.float32(1.0) / np.float32(v)
        c = rq.c_scale_for(float(inv))
        r = ref(x, wl, st)
        nr = _diff(r, fused(x, wl, st, raw=True))
        na = None if c is None else _diff(r, fused(x, wl, st))
        k += c is not None
        adj_bad += bool(na)
        layers.append({"s": hx, "inductor_rcp": f"0x{int(inv.view(np.uint32)):08x}",
                       "ieee_rcp": f"0x{int(rn.view(np.uint32)):08x}", "rcp_equal": bool(inv == rn),
                       "s_prime": None if c is None else f"0x{int(np.float32(c).view(np.uint32)):08x}",
                       "raw_bytes": nr, "matched_bytes": na})  # fmt: skip
    return {"k": int(k), "n": len(FC2_SCALES), "matched_layers_differing": int(adj_bad),
            "rcp_differs": int(sum(not d["rcp_equal"] for d in layers)), "layers": layers}  # fmt: skip


def _inputs(T, h=H, seed=0, dev="cuda"):
    g = torch.Generator(device=dev).manual_seed(seed)
    # Reduced latents: per-row magnitudes over five decades, plus edge rows.
    row = torch.exp(torch.randn(T, 1, generator=g, device=dev) * 2.5)
    x = torch.randn(T, h, generator=g, device=dev) * row
    if T >= 6:
        x[1] = 0.0  # rstd = rsqrt(eps)
        x[2] *= 1e-6  # tiny row
        x[3, 7] = 3e4  # one outlier: the rest of the row quantizes to ~0
        x[4] = torch.linspace(-1, 1, h, device=dev)  # dense ramp: every E4M3 bin
        x[5] = 1e3  # constant row: |normalized| = |w|
    w = (1.0 + 0.2 * torch.randn(h, generator=g, device=dev)).to(torch.bfloat16)
    w[:8] = torch.tensor(
        [0, -1, 2, 0.5, 8, -0.25, 1e-3, 30.0], device=dev
    )  # zeros, negatives, saturating weights
    return x.to(torch.bfloat16), w


def _diff(a, b):
    return int((a.view(torch.uint8) != b.view(torch.uint8)).sum())


def check_bitwise(ts=TS, hs=(H, 4096)):
    out = {}
    for h in hs:
        for T in ts if h == H else (1, 240, 1440, 5376):
            x, w = _inputs(T, h, seed=T + h)
            for s in SCALES:
                st = torch.tensor([s], dtype=torch.float32, device="cuda")
                n = _diff(ref(x, w, st), fused(x, w, st))
                out[f"H{h} T{T} s{s:.4g}"] = "ok" if n == 0 else f"DIFF {n}"
    # Strided rows (the C kernels take input.stride(-2)); 16-byte aligned rows.
    big = _inputs(1440, 2048, seed=7)[0]
    x = big[:, 8 : 8 + H]
    w = _inputs(1, H, seed=8)[1]
    st = torch.tensor([0.0371], dtype=torch.float32, device="cuda")
    n = _diff(ref(x, w, st), fused(x, w, st))
    out["strided T1440"] = "ok" if n == 0 else f"DIFF {n}"
    return out


def check_graph(ts=(1, 240, 1440, 5376)):
    out = {}
    for T in ts:
        x, w = _inputs(T, seed=100 + T)
        st = torch.tensor([0.0123], dtype=torch.float32, device="cuda")
        sc = c_scale(st)
        sc = st if sc is None else sc  # graph == eager of the C op itself
        e = fused(x, w, sc, raw=True)
        q = torch.empty_like(e)
        torch.accelerator.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            torch.ops._C.rms_norm_static_fp8_quant(q, x, w, sc, EPS)
        q.zero_()
        g.replay()
        torch.accelerator.synchronize()
        r = ref(x, w, st)
        out[f"graph T{T}"] = "ok" if _diff(e, q) == 0 and _diff(r, q) == 0 else "DIFF"
    return out


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


@cuda
def test_fc2_q8_bitwise():
    import vllm._custom_ops  # noqa: F401  (loads _C)

    d = check_bitwise()
    assert all(v == "ok" for v in d.values()), d


@cuda
def test_fc2_q8_graph_equals_eager():
    import vllm._custom_ops  # noqa: F401

    d = check_graph()
    assert all(v == "ok" for v in d.values()), d


@cuda
def test_fc2_q8_random_scales():
    import vllm._custom_ops  # noqa: F401

    d = check_scales()
    assert d["matched_scales_differing"] == 0, d


@cuda
def test_fc2_q8_layer_scales():
    import vllm._custom_ops  # noqa: F401

    d = check_layer_scales()
    assert d["matched_layers_differing"] == 0, d


def _transform(vllm_config, input_scale: float) -> torch.nn.ModuleList:
    """The routed output transform with a static FP8 projection, loaded as the
    model loader does: parameters filled, then the post-load hooks."""
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.layers.quantization.modelopt import ModelOptFp8Config
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.nemotron_shortcut.nvidia import resid_quant as rq
    from vllm.models.nemotron_shortcut.nvidia.moe import NemotronShortcutMoEOutput
    from vllm.utils.torch_utils import set_default_torch_dtype

    # ModelOpt FP8: a static per-tensor input scale, the latent fc2 checkpoints' format
    quant = ModelOptFp8Config("FP8", True, None, [])
    with (
        set_current_vllm_config(vllm_config),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda"),
    ):
        projection = ReplicatedLinear(
            H, H, bias=False, quant_config=quant, prefix="fc2"
        )
        transform = NemotronShortcutMoEOutput(RMSNorm(H, eps=EPS), projection)
    # resid_quant.prepare's decision at model init
    transform.norm_quant_fp8 = rq.fc2_q8_ok(transform.norm, transform.projection)
    assert transform.norm_quant_fp8
    g = torch.Generator(device="cuda").manual_seed(0)
    with torch.no_grad():
        transform.norm.weight.copy_(_inputs(1, seed=1)[1])
        weight = torch.randn(H, H, generator=g, device="cuda") * 0.1
        projection.weight.copy_(weight.to(torch.float8_e4m3fn))
        projection.weight_scale.fill_(0.01)
        projection.input_scale.fill_(input_scale)
    model = torch.nn.ModuleList([transform])
    with set_current_vllm_config(vllm_config):
        process_weights_after_loading(
            model, vllm_config.model_config, torch.device("cuda")
        )
    return model


@cuda
def test_fc2_q8_follows_kernel_format_reload(dist_init, tmp_path):
    """Weight sync reloads kernel-format weights in place (param.copy_) and reruns
    only the post-load hooks. The fused norm + quant must then use the new input
    scale, called eagerly and from a CUDA graph captured before the reload: both
    equal a transform loaded with the new scale."""
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.model_loader.reload.inplace import reload_weights

    from .utils import make_config, save_checkpoint_config

    save_checkpoint_config(tmp_path, make_config(), image_token_id=127)
    vllm_config = EngineArgs(
        str(tmp_path),
        trust_remote_code=True,  # the checkpoint's config is remote code
        skip_tokenizer_init=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
    ).create_engine_config()
    model = _transform(vllm_config, 0.5)
    x = _inputs(240, seed=2)[0]
    before = model[0](x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = model[0](x)

    new = {n: p.detach().clone() for n, p in model.named_parameters()}
    new["0.projection.input_scale"].fill_(1.0)
    with torch.no_grad():
        reload_weights(
            vllm_config, model, new.items(), None, is_checkpoint_format=False
        )
    expected = _transform(vllm_config, 1.0)[0](x)
    assert not torch.equal(before, expected)
    assert torch.equal(model[0](x), expected)
    graph.replay()
    assert torch.equal(captured, expected)


def _scale_without_exact_kernel_scale(n=400, seed=11) -> float:
    """The first of check_scales' random input scales whose compiled reciprocal
    no float32 kernel scale reproduces exactly."""
    from vllm.models.nemotron_shortcut.nvidia import resid_quant as rq

    g = torch.Generator(device="cpu").manual_seed(seed)
    ss = torch.exp(torch.empty(n).uniform_(-9.2, 0.7, generator=g))
    inv = rq.inductor_reciprocal(ss.cuda()).tolist()
    found = [s for s, i in zip(ss.tolist(), inv) if rq.c_scale_for(i) is None]
    assert found, f"each of {n} input scales has an exact kernel scale"
    return found[0]


@cuda
def test_fc2_q8_reload_without_exact_scale(
    dist_init, tmp_path, caplog_vllm, disable_log_dedup
):
    """A reloaded input scale whose compiled reciprocal no float32 kernel scale
    reproduces exactly keeps the fused norm + quant with the nearest kernel
    scale, written in place, and warns once. That scale's reciprocal is one float32
    ulp off the compiled one, so each FP8 input of the projection is at most
    one E4M3 step from the unfused quant's at the reloaded scale."""
    import numpy as np

    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.model_loader.reload.inplace import reload_weights
    from vllm.models.nemotron_shortcut.nvidia import resid_quant as rq

    from .utils import make_config, save_checkpoint_config

    save_checkpoint_config(tmp_path, make_config(), image_token_id=127)
    vllm_config = EngineArgs(
        str(tmp_path),
        trust_remote_code=True,  # the checkpoint's config is remote code
        skip_tokenizer_init=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
    ).create_engine_config()
    model = _transform(vllm_config, 0.5)
    transform = model[0]
    held = transform.fused_quant_scale
    warning = "has no exact fused scale; using the nearest one"
    assert held is not None and warning not in caplog_vllm.text

    new = {n: p.detach().clone() for n, p in model.named_parameters()}
    new["0.projection.input_scale"].fill_(_scale_without_exact_kernel_scale())
    with torch.no_grad():
        reload_weights(
            vllm_config, model, new.items(), None, is_checkpoint_format=False
        )
    assert warning in caplog_vllm.text
    scale, s = transform.fused_quant_scale, transform.projection.input_scale
    assert scale is not None and scale.data_ptr() == held.data_ptr()
    kernel = np.float32(1.0) / np.float32(scale.item())  # the C op's IEEE 1.0f / s'
    compiled = np.float32(rq.inductor_reciprocal(s).item())
    assert abs(int(kernel.view(np.int32)) - int(compiled.view(np.int32))) == 1

    x = _inputs(240, seed=2)[0]
    w = transform.norm.weight.data
    q = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    torch.ops._C.rms_norm_static_fp8_quant(q, x, w, scale, EPS)
    steps = q.view(torch.uint8).int() - ref(x, w, s).view(torch.uint8).int()
    assert steps.abs().max() <= 1
    fused = rq.fc2_norm_quant_project(transform.norm, transform.projection, scale, x)
    for _ in range(2):
        assert torch.equal(transform(x), fused)
    # The reload warns; the fused norm + quant after it does not, even with
    # log deduplication off.
    assert caplog_vllm.text.count(warning) == 1
