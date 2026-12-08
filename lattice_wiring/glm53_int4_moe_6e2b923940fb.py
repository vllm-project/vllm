"""INT4 (group 128, symmetric) routed experts of GLM-5.3-Flash (36 of 45 layers) on vLLM's Marlin backend.

The geoquant_glm53_mixed plugin gives these layers CompressedTensorsWNA16MoEMethod, whose WNA16 oracle picks
MARLIN on B300 (TRT-LLM's INT4 MoE needs group 32). The engine runs MarlinExperts.apply: moe_align_block_size,
the Marlin gate/up grouped GEMM (4096 -> 2 x 2048), clamped SwiGLU (limit 10), the Marlin down grouped GEMM
(2048 -> 4096) with the router weights applied, and moe_sum over the top-8. The 6 FP8 layers (5, 26, 27, 30,
31, 36) and the MTP layer run FlashInfer's TRT-LLM FP8 MoE and are not part of this task.
"""
import torch
from lattice_kernel_harness import Case, close_within_noise
from lattice_kernel_harness.module import ModuleTask, setup_vllm
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts

E, TOPK, HIDDEN, INTER, GROUP = 288, 8, 4096, 2048, 128
SWIGLU_LIMIT = 10.0
MAX_TOKENS = 8192  # engine max_num_batched_tokens

CALL_SITE = "vllm.model_executor.layers.fused_moe.experts.marlin_moe:MarlinExperts.apply"

# From the B300 profile (2026-12-07; 16 concurrent, 10k in / 4.5k out, DFlash2 speculative decoding, adaptive
# verification): steps of 64 tokens (16 sequences x 4) take 67.9% of GPU step time, 8192-token mixed chunks
# 8.0%, then 56 (7.3%), 60 (4.4%), 52, 48, 8, 35, 40 and the partial chunks 88, 828, 1144, 4208. Marlin took
# 56.5% of GPU time: 47.3% on decode tiles, 7.7% on the 8192-token tile. Weights are each count's estimated
# share of Marlin time. 1 and 17 (odd) cover the tails.
TOKEN_COUNTS = (1, 8, 17, 48, 52, 56, 64, 88, 828, 1144, 4208, 8192)
WEIGHTS = {1: 0.001, 8: 0.012, 17: 0.002, 48: 0.012, 52: 0.015, 56: 0.07, 64: 0.62, 88: 0.007, 828: 0.007,
           1144: 0.008, 4208: 0.003, 8192: 0.14}
# Padded batches as the engine sends them: rows padded up to a CUDA-graph size get expert id -1 and weight 0
# (VLLM_MOE_SKIP_PADDING, on by default); 60 real tokens replay the 64 graph, 35 the 40 graph, 25 the 32 graph;
# capture warm-up runs batches that are all padding. (m, padded rows, weight). Plus m64i: 64 independently routed
# tokens.
PADDED = ((64, 4, 0.042), (40, 5, 0.01), (32, 7, 0.004), (1, 1, 0.0005), (64, 64, 0.0005))

_CACHE = {}


def _draw_weights(seed):
    """Packed INT4 codes and scales like the checkpoint's, in compressed-tensors' N-first layout.

    The real experts' codes (nibble - 8) are near-Gaussian with std 3 and their bf16 group scales lie in about
    0.0047-0.0105 (mean 0.0065), read from layers 3, 20 and 44. Uniform codes and larger scales would make outputs
    several times larger than the engine's, and with them the bf16 rounding the tolerance must allow.

    Args:
        seed: Seed for the draw.

    Returns:
        {"w13": (packed [E, 4096, 512] int32, scale [E, 4096, 32] bf16), "w2": ([E, 4096, 256], [E, 4096, 16])}.
    """
    g = torch.Generator(device="cuda")
    g.manual_seed(seed)
    shifts = torch.arange(0, 32, 4, device="cuda", dtype=torch.int32)
    out = {}
    with torch.device("cuda"):
        for name, n, k in (("w13", 2 * INTER, HIDDEN), ("w2", HIDDEN, INTER)):
            packed = torch.empty(E, n, k // 8, dtype=torch.int32)
            for e in range(E):  # one expert at a time: the fp32 codes of all 288 would take 19 GB
                codes = (torch.randn(n, k, generator=g) * 3).round().clamp(-8, 7).to(torch.int32) + 8
                packed[e] = (codes.view(n, k // 8, 8) << shifts).sum(-1, dtype=torch.int32)
            scale = 0.0045 + 0.006 * torch.rand(E, n, k // GROUP, generator=g)
            out[name] = (packed, scale.to(torch.bfloat16))
    return out


def _build_experts(seed):
    """The INT4 experts as CompressedTensorsWNA16MoEMethod builds them on the Marlin backend.

    Args:
        seed: Seed for the packed weights and scales.

    Returns:
        (experts, w13, w2, layer): the MarlinExperts, the Marlin-format weights apply() receives, and the layer
        that owns them.
    """
    from compressed_tensors.quantization import QuantizationArgs
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig, FusedMoEParallelConfig, RoutingMethodType)
    from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import (
        WNA16MoEBackend, convert_to_wna16_moe_kernel_format, make_wna16_moe_quant_config)

    moe = FusedMoEConfig(
        num_experts=E, experts_per_token=TOPK, hidden_dim=HIDDEN, intermediate_size=INTER,
        num_local_experts=E, num_logical_experts=E, activation=MoEActivation.SILU, device="cuda",
        routing_method=RoutingMethodType.DeepSeekV3,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16, max_num_tokens=MAX_TOKENS, swiglu_limit=SWIGLU_LIMIT)
    layer = torch.nn.Module()
    layer.intermediate_size_per_partition = INTER
    drawn = _draw_weights(seed)
    qargs = QuantizationArgs(num_bits=4, type="int", symmetric=True, strategy="group", group_size=GROUP)
    w13, w2, s13, s2, *_ = convert_to_wna16_moe_kernel_format(
        backend=WNA16MoEBackend.MARLIN, layer=layer, quant_config=qargs,
        w13=drawn["w13"][0], w2=drawn["w2"][0], w13_scale=drawn["w13"][1], w2_scale=drawn["w2"][1])
    del drawn
    layer.w13_weight, layer.w2_weight = w13, w2
    layer.w13_weight_scale, layer.w2_weight_scale = s13, s2
    quant_config = make_wna16_moe_quant_config(
        w1_scale=s13, w2_scale=s2, group_size=GROUP, num_bits=4, gemm1_clamp_limit=SWIGLU_LIMIT)
    experts = MarlinExperts(moe_config=moe, quant_config=quant_config)
    return experts, w13, w2, layer


# Routing like production (decision D1). Each case stands for one INT4 layer at one engine step:
# - the layer's expert popularity: Gaussian logits with spread SKEW (a few hot experts, many cold ones);
# - each request's affinity: a Gaussian vector with spread REQ, shared by the request's tokens;
# - each token's own variation: TOK.
# A token picks the top 8 of popularity + affinity + variation. A step's first min(m, 64) tokens are decode: groups of
# 4 tokens of one request (3 DFlash drafts plus 1, 16 sequences). The rest is a prefill chunk: consecutive tokens of one
# prompt, whose affinity is redrawn every DRIFT tokens. The values are fitted to GLM-5.3-Flash's recorded routing on
# the INT4 layers (routing/fit.py; prose prompts, 16 concurrent).
ROUTING = {"skew": 0.75, "req": 0.6, "tok": 1.0, "drift": 256}  # routing/fit.json, 2026-12-08: 24 prose requests
DECODE_TOKENS = 64  # 16 sequences x 4 tokens


def routing_ids(m, g, params=None, decode=None):
    """Top-8 expert ids and logits for one step of m tokens, routed like production.

    Args:
        m: Token count.
        g: The torch.Generator (its device is used).
        params: ROUTING's keys; ROUTING when None.
        decode: Decode tokens at the start of the step; min(m, DECODE_TOKENS) when None.

    Returns:
        (ids [m, 8] int64, logits [m, 8] float32): the picked experts and their logits.
    """
    p = ROUTING if params is None else params
    dev = g.device
    decode = min(m, DECODE_TOKENS) if decode is None else decode
    position = torch.arange(m, device=dev)
    # group of each token: decode tokens in fours, prefill tokens in runs of DRIFT
    owner = torch.where(position < decode, position // 4,
                        -(-decode // 4) + (position - decode).clamp(min=0) // int(p["drift"]))
    groups = int(owner[-1]) + 1 if m else 0
    popularity = torch.randn(E, generator=g, device=dev) * p["skew"]
    affinity = torch.randn(groups, E, generator=g, device=dev) * p["req"]
    logits = popularity + affinity[owner] + torch.randn(m, E, generator=g, device=dev) * p["tok"]
    return logits.topk(TOPK, dim=-1)[::-1]


def make_inputs(case, seed):
    """The experts module (built once per seed) and what FusedMoEKernel passes apply() at m tokens.

    A separate (m, 4096) bf16 output, bf16 hidden states, top-8 routing (fp32 weights, int32 ids) over 288
    experts, and workspaces sized by workspace_shapes(m). The last `pad` rows are padding: expert id -1 and
    weight 0.

    Args:
        case: The case; params "m" (token count) and optionally "pad".
        seed: Seed for the module and the inputs.

    Returns:
        (args, kwargs) for MarlinExperts.apply.
    """
    setup_vllm()
    import vllm.forward_context as fc
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    if not fc.is_forward_context_available():
        fc._forward_context = fc.ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    if seed not in _CACHE:
        _CACHE.clear()
        _CACHE[seed] = _build_experts(seed)
    experts, w1, w2, _layer = _CACHE[seed]
    m = case.params["m"]
    g = torch.Generator(device="cuda")
    g.manual_seed(seed * 1000003 + m)
    with torch.device("cuda"):
        # Unit-RMS rows (post-norm) with a spread of row scales, so the SwiGLU clamp at 10 fires on the larger
        # rows as it does on the engine's outlier tokens, and a candidate without it fails.
        row_scale = torch.exp(torch.empty(m, 1).uniform_(-0.7, 1.8, generator=g))
        x = (torch.randn(m, HIDDEN, generator=g) * row_scale).to(torch.bfloat16)
        if case.params.get("independent"):
            # Every token routed on its own, uniformly over the experts: the worst case for weight reuse.
            scores, ids = torch.randn(m, E, generator=g, dtype=torch.float32).topk(TOPK, dim=-1)
        else:
            ids, scores = routing_ids(m, g)
        # Sigmoid scoring, renormalised over the top 8 (norm_topk_prob); the routed scaling factor is applied
        # outside apply().
        topk_weights = torch.sigmoid(scores)
        topk_weights = (topk_weights / topk_weights.sum(-1, keepdim=True)).contiguous()
        topk_ids = ids.to(torch.int32).contiguous()
        pad = min(case.params.get("pad", 0), m)
        if pad:
            topk_ids[m - pad:] = -1
            topk_weights[m - pad:] = 0
        ws1_shape, ws2_shape, out_shape = experts.workspace_shapes(
            m, INTER, HIDDEN, TOPK, E, E, None, MoEActivation.SILU)
        workspace13 = torch.zeros(ws1_shape, dtype=torch.bfloat16)
        workspace2 = torch.zeros(ws2_shape, dtype=torch.bfloat16)
        output = torch.zeros(out_shape, dtype=torch.bfloat16)
    args = (experts, output, x, w1, w2, topk_weights, topk_ids, MoEActivation.SILU, E, None, None,
            None, workspace13, workspace2, None, False)
    return args, {}


def state(args, kwargs):
    """What a call must leave right: only `output` (workspace contents are scratch, free to differ).

    Args:
        args: apply()'s positional arguments.
        kwargs: apply()'s keyword arguments (none).

    Returns:
        A tuple holding the output buffer.
    """
    return (args[1],)


def _tensors(x):
    """Flatten nested tuples and lists to their tensors.

    Args:
        x: A tensor, or a tuple or list of them.

    Returns:
        The tensors, in order.
    """
    if isinstance(x, torch.Tensor):
        return [x]
    if isinstance(x, (tuple, list)):
        return [t for y in x for t in _tensors(y)]
    return []


def compare(candidate, reference, case):
    """`output` (bf16, m x 4096) must match Marlin's within Marlin's own rounding error.

    Marlin rounds the gate/up result, the SwiGLU output and each expert's down projection
    to bf16 before the top-8 sum. Measured on these inputs (m = 17, 64, 8192) against an fp32 computation of the
    same INT4 codes: relative L2 error 0.50%, up to 0.32 off (outputs reach about 57, RMS 4-5), and 0.12-0.17% of
    elements outside rtol = atol = 5e-2. An exact candidate therefore differs from Marlin by that much.
    Recalibrated on every case and 2 seeds (taskcheck/calibration2.json, decision D4): Marlin is not bitwise
    deterministic from m = 48 up; an exact fp32 candidate has up to 0.57% of elements outside (20 of 4096 at m = 1),
    and a correct bf16-unfused one up to 0.64% (26 at m = 1, which failed the old 0.5% bound). So: close_within_noise
    with rtol = atol = 5e-2, at most 1% of elements (and at least 64) outside, no element off by more than 1.0, and
    relative L2 error of the whole output at most 1.2e-2 (exact candidates: 0.0050-0.0062). A systematic error
    fails the L2 bound: dropping the SwiGLU clamp alone gives about 0.5, and a wrong expert, scale group or code
    offset more. Only real rows are compared: the engine drops the padded rows.

    Args:
        candidate: The candidate's state and return value.
        reference: The original's state and return value.
        case: The case compared.

    Returns:
        Failure messages; empty when the output is right.
    """
    m = case.params["m"]
    real = m - min(case.params.get("pad", 0), m)
    c = [t[:real] for t in _tensors(candidate)]
    r = [t[:real] for t in _tensors(reference)]
    if len(c) != len(r):
        return [f"expected {len(r)} tensors, got {len(c)}"]
    failures = []
    for i, (a, b) in enumerate(zip(c, r)):
        if real == 0:
            continue  # all padding: nothing to compare; the case checks that the call runs
        # at least 64 elements, or 1%, may fall outside rtol/atol (see the docstring's calibration)
        outliers = max(1e-2, 64 / max(a.numel(), 1))
        failures += close_within_noise(a, b, f"output[{i}]", rtol=5e-2, atol=5e-2, max_outlier_fraction=outliers,
                                       max_outlier_error=1.0, max_relative_error=1.2e-2)
    return failures


baseline = MarlinExperts.apply


def wire(function, original, call_site):
    """The new apply for GLM-5.3-Flash's INT4 layers; anything else goes back to Marlin.

    Args:
        function: The candidate's apply.
        original: MarlinExperts.apply as the engine has it.
        call_site: CALL_SITE.

    Returns:
        The apply to install at the call site.
    """
    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts,
              expert_map, a1q_scale, a2_scale, workspace13, workspace2, expert_tokens_meta,
              apply_router_weight_on_input):
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.scalar_type import scalar_types
        args = (self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts,
                expert_map, a1q_scale, a2_scale, workspace13, workspace2, expert_tokens_meta,
                apply_router_weight_on_input)
        cfg = self.activation_config
        handled = (
            hidden_states.dtype == torch.bfloat16
            and hidden_states.size(-1) == HIDDEN
            and activation == MoEActivation.SILU
            and expert_map is None
            and a1q_scale is None
            and not apply_router_weight_on_input
            and topk_ids.size(1) == TOPK
            and global_num_experts in (-1, E)
            and w1.size(0) == E
            and self.quant_config.use_int4_w4a16
            and self.quant_type_id == scalar_types.uint4b8.id  # symmetric, no zero points
            and self.w1_bias is None and self.w2_bias is None
            and cfg.clamp_limit == SWIGLU_LIMIT and cfg.alpha == 1.0 and cfg.beta == 0.0
            and self._lora_context is None
            and self.post_gemm2_hook is None
            and expert_tokens_meta is None
        )
        return (function if handled else original)(*args)
    return apply


TASK = ModuleTask(
    name="glm53_int4_marlin_moe_experts",
    source="vllm/model_executor/layers/fused_moe/experts/marlin_moe.py",
    entry="apply",
    cases=tuple(Case(f"m{m}", {"m": m}, weight=WEIGHTS[m]) for m in TOKEN_COUNTS)
    + tuple(Case(f"m{m}p{pad}", {"m": m, "pad": pad}, weight=w) for m, pad, w in PADDED)
    # every token routed independently and uniformly: little weight reuse, so a kernel tuned to skewed routing must
    # not regress here (decision D1)
    + (Case("m64i", {"m": 64, "independent": True}, weight=0.01),),
    dev_cases=("m64", "m64p4", "m64i", "m8192", "m17"),
    make_inputs=make_inputs,
    baseline=baseline,
    compare=compare,
    state=state,
    regime="both",
    # Steps above the largest CUDA-graph size (8192/1144/828-token chunks) are about 1.2% of steps.
    eager_fraction=0.02,
    deterministic=False,
    token_count="m",
    wire=wire,
    call_sites={CALL_SITE: "apply"},
)
