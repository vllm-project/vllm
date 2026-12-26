# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layer- and model-level precision of --monokernel on a mini MiniMax M3 at
the real per-layer shapes, TP4, with random weights (no checkpoint): layers
0-2 dense and stock, 3-4 sparse and fused, the last one ending in the step-end
handshake. Engines load dummy weights, so vLLM's real MXFP4 / AITER post-load
path runs; every rank then overwrites them in place at sensible scales,
distinct per layer and per TP shard, the experts generated in the checkpoint's
MXFP4 format and converted by that same path. Native's experts run as the
FP32 A16W4 reference (`_reference.py`) on those weights, routed natively.

- layer: each sparse `MiniMaxM3DecoderLayer`'s FFN half (seam all-reduce and
  residual, post-attention norm, MoE) on captured decode-step inputs, native
  vs the fused launch;
- model: teacher-forced decode (trace replay) with full-vocabulary logprobs,
  --monokernel eager and under FULL graphs (with frequent epoch resets) vs
  native eager;
- fail-stop: a late rank fault under FULL graphs returns no token.

On gfx942 (MI300X) vLLM serves the experts from its Triton W4A16 kernel, which
routes inside the kernel, and the shared expert from a separate module on BF16
activations; the launch reads the copy the runtime makes at load. There the
weights go through that load path again (`_load_gfx942`) and the reference
replaces both the routed kernel and the shared module (`_reference_gfx942`)."""

import tempfile
import zlib
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

LAYERS = 5
SPARSE = (3, 4)
VOCAB = 4096
STEPS = 8
BATCHES = (1, 3, 16)
SEED = 0
ENV = {
    "VLLM_ALLOW_INSECURE_SERIALIZATION": "1",
    "VLLM_USE_BREAKABLE_CUDAGRAPH": "0",
    "VLLM_ROCM_USE_AITER": "1",
    "VLLM_ROCM_USE_AITER_MOE": "1",
    "VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS": "1",
    "VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT": "1",
    # deterministic BF16 GEMMs (hipBLASLt) for the stock layers: the split-K
    # skinny and AITER tuned GEMMs reduce in a run-dependent order
    "VLLM_ROCM_USE_SKINNY_GEMM": "0",
    "VLLM_ROCM_USE_AITER_LINEAR": "0",
}


def _arch() -> str | None:
    """gfx950, gfx942 (MI300X), or None where the launch does not run."""
    if not current_platform.is_rocm() or torch.accelerator.device_count() < 4:
        return None
    from vllm.models.minimax_m3.amd.specialized_decode.runtime.guards import (
        launch_arch,
    )

    return launch_arch()


ARCH = _arch()
GFX942 = ARCH == "gfx942"
if GFX942:
    # vLLM's gfx942 MoE kernel does not run a fused shared expert, and its
    # paged attention with the shuffled KV layout is gfx950's
    ENV["VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS"] = "0"
    del ENV["VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT"]

pytestmark = [
    pytest.mark.distributed(num_gpus=4),
    pytest.mark.skipif(ARCH is None, reason="needs 4 gfx950 or MI300X GPUs"),
]
gfx950_only = pytest.mark.skipif(GFX942, reason="not built or served on gfx942")


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    from transformers import MiniMaxM3VLConfig

    layers = [0] * 3 + [1] * (LAYERS - 3)
    mx = dict(
        dtype="fp4",
        qscheme="per_group",
        ch_axis=-1,
        group_size=32,
        scale_type="float",
        scale_format="e8m0",
        scale_calculation_mode="even",
        round_method="half_even",
    )
    path = tmp_path_factory.mktemp("minimax_m3_mini")
    MiniMaxM3VLConfig(
        text_config=dict(
            num_hidden_layers=LAYERS,
            vocab_size=VOCAB,
            moe_layer_freq=layers,
            sparse_attention_config=dict(
                use_sparse_attention=True,
                sparse_index_dim=128,
                sparse_num_index_heads=4,
                sparse_topk_blocks=16,
                sparse_block_size=128,
                sparse_disable_index_value=layers,
                sparse_score_type="max",
                sparse_init_block=0,
                sparse_local_block=1,
                sparse_attention_freq=layers,
            ),
        ),
        architectures=["MiniMaxM3SparseForCausalLM"],
        torch_dtype="bfloat16",
        # the checkpoint's: MXFP4 experts (A16W4 on this path), BF16 elsewhere
        quantization_config=dict(
            quant_method="quark",
            global_quant_config=dict(
                weight={**mx, "is_dynamic": False},
                input_tensors={**mx, "is_dynamic": True},
                output_tensors=None,
                bias=None,
            ),
            layer_quant_config={},
            layer_type_quant_config={},
            export=dict(kv_cache_group=[], pack_method="reorder"),
            exclude=[
                "lm_head",
                "re:.*self_attn.*",
                r"re:.*\.mlp\..*",
                r"re:.*block_sparse_moe\.gate$",
            ],
        ),
    ).save_pretrained(path)
    return str(path)


@torch.no_grad()
def _randomize(worker, reference=False):
    """Weights at unit-activation scales; TP shards seeded per rank, replicated
    tensors (norms, router, bias) alike on every rank. `reference`: the sparse
    layers' experts then run as the FP32 A16W4 reference on those weights."""
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        convert_gpt_oss_weight_to_mxfp4_moe_kernel_format,
    )
    from vllm.model_executor.layers.fused_moe.router import bf16x3_router_gemm_rocm

    rank = get_tensor_model_parallel_rank()
    model = worker.model_runner.get_model()
    worker._expert_codes = {}

    def generator(name, sharded=True):
        key = f"{SEED}/{name}/{rank if sharded else 0}"
        return torch.Generator(device="cuda").manual_seed(zlib.crc32(key.encode()))

    for name, p in model.named_parameters():
        if ".experts." in name:
            continue
        replicated = p.ndim == 1 or ".gate." in name
        if p.ndim == 1:
            std = 0.1  # Gemma norms scale by 1 + w; the router bias
        elif "embed_tokens" in name:
            std = 1.0
        else:
            std = p.shape[1] ** -0.5
        g = generator(name, not replicated)
        p.copy_(torch.randn(p.shape, device=p.device, generator=g).mul(std))
    for name, b in model.named_buffers():
        # dummy loading leaves the sparse layers' FP8 KV scales random
        if name.endswith(("_k_scale", "_v_scale", "_q_scale", "_prob_scale")):
            b.fill_(1.0)
    for layer in model.model.layers:
        # q = 0, uniform attention: the FP8 KV cache rounds native's run-to-run
        # last-bit differences into whole FP8 steps, which softmax over q.k
        # would amplify; the FFN under test needs no attention content
        layer.self_attn.q_norm.weight.fill_(-1.0)
        if layer.layer_id not in SPARSE:
            continue
        moe = layer.block_sparse_moe
        if moe.gate._bf16x3_weight is not None:
            moe.gate._bf16x3_weight.copy_(
                bf16x3_router_gemm_rocm.split_bf16x3(moe.gate.weight)
            )
        experts = moe.experts.routed_experts
        g = generator(f"experts.{layer.layer_id}")
        codes = {}
        for key in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
            # e8m0 2^-9..2^-7: unit gate/up pre-activations, MoE outputs on the
            # residual's scale
            lo, hi = (118, 121) if "scale" in key else (0, 256)
            shape = _GFX942_SHAPES[key] if GFX942 else getattr(experts, key).shape
            codes[key] = torch.randint(
                lo, hi, shape, dtype=torch.uint8, device="cuda", generator=g
            )
        if GFX942:
            _load_gfx942(layer, codes)
            if reference:
                _reference_gfx942(moe, codes)
            continue
        converted = convert_gpt_oss_weight_to_mxfp4_moe_kernel_format(
            mxfp4_backend=Mxfp4MoeBackend.AITER_MXFP4_MXFP4,
            layer=torch.nn.Module(),
            **{
                key: torch.nn.Parameter(t.clone(), requires_grad=False)
                for key, t in codes.items()
            },
        )
        for key, src in zip(codes, converted):
            getattr(experts, key).view(torch.uint8).copy_(src.view(torch.uint8))
        if reference:
            worker._expert_codes[experts.w13_weight.data_ptr()] = SimpleNamespace(
                w13=codes["w13_weight"],
                w2=codes["w2_weight"],
                s13=codes["w13_weight_scale"],
                s2=codes["w2_weight_scale"],
            )
            kernel = experts.quant_method.moe_kernel.impl.fused_experts
            kernel.apply = partial(_reference_apply, worker._expert_codes)
    torch.accelerator.synchronize()


def _checkpoint_shapes():
    from vllm.models.minimax_m3.amd.specialized_decode.runtime.weights import (
        EXPERTS,
        HIDDEN,
        INTER,
    )

    return {
        "w13_weight": (EXPERTS, 2 * INTER, HIDDEN // 2),
        "w2_weight": (EXPERTS, HIDDEN, INTER // 2),
        "w13_weight_scale": (EXPERTS, 2 * INTER, HIDDEN // 32),
        "w2_weight_scale": (EXPERTS, HIDDEN, INTER // 32),
    }


# the checkpoint's expert tensors of a rank, the shared expert as expert 128
# (vLLM's post-load tensors have other shapes on gfx942)
_GFX942_SHAPES = _checkpoint_shapes() if GFX942 else {}


def _load_gfx942(layer, codes):
    """gfx942: the checkpoint-format `codes` (routed experts 0-127, the shared
    expert 128) through the load path again: the routed experts' and the
    shared expert's post-load processing, which also makes the launch's copy
    (in place after the first). An engine without --monokernel gets the
    flag's load hook first."""
    from vllm.model_executor.utils import replace_parameter
    from vllm.models.minimax_m3.amd.specialized_decode.runtime.weights import (
        capture_gfx942_copies,
    )

    moe = layer.block_sparse_moe
    experts = moe.experts.routed_experts
    shared = moe.shared_experts
    if not hasattr(moe, "mono_gfx942"):
        capture_gfx942_copies([layer], layer.layer_id, layer.layer_id)
    for key, value in codes.items():
        replace_parameter(experts, key, value[:-1].clone())
    experts.quant_method.process_weights_after_loading(experts)
    for linear, weight in ((shared.gate_up_proj, "w13"), (shared.down_proj, "w2")):
        replace_parameter(linear, "weight", codes[f"{weight}_weight"][-1].clone())
        replace_parameter(
            linear, "weight_scale", codes[f"{weight}_weight_scale"][-1].clone()
        )
        linear.quant_method.process_weights_after_loading(linear)


def _reference_gfx942(moe, codes):
    """gfx942: the routed experts' kernel and the separate shared expert as
    the FP32 A16W4 reference on `codes`, the routed ones under the kernel's
    own AITER top-k."""
    from aiter.ops.triton.moe.moe_routing.topk import topk

    from tests.models.minimax_m3.amd_specialized_decode._reference import (
        reference_experts,
    )

    raw = SimpleNamespace(
        w13=codes["w13_weight"],
        w2=codes["w2_weight"],
        s13=codes["w13_weight_scale"],
        s2=codes["w2_weight_scale"],
    )
    shared_id = raw.w13.shape[0] - 1

    def routed(
        hidden_states,
        w1,
        w2,
        router_logits,
        activation,
        global_num_experts,
        expert_map,
        a1q_scale,
        apply_router_weight_on_input,
        e_score_correction_bias=None,
        routed_scaling_factor=None,
        **_,
    ):
        """`AiterW4A16ExpertsMonolithic.apply`, routed as it routes."""
        assert expert_map is None and not apply_router_weight_on_input
        weights, ids, _ = topk(
            router_logits,
            4,
            apply_softmax=False,
            score_mode="sigmoid",
            bias=e_score_correction_bias.float(),
            renorm=True,
            routed_scaling_factor=(
                1.0 if routed_scaling_factor is None else routed_scaling_factor
            ),
            HIST_BLOCK_M=32,
        )
        out = reference_experts(hidden_states, raw, ids, weights)
        return out.to(hidden_states.dtype)

    def shared(x):
        """`MiniMaxM3MLP.forward` of the shared expert (unreduced)."""
        ids = torch.full((x.shape[0], 1), shared_id, device=x.device)
        return reference_experts(x, raw, ids, torch.ones_like(ids)).to(x.dtype)

    kernel = moe.experts.routed_experts.quant_method.moe_kernel.impl.fused_experts
    kernel.apply = routed
    moe.shared_experts.forward = shared


def _reference_apply(
    codes,
    output,
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    expert_map,
    apply_router_weight_on_input,
    **_,
):
    """`FusedMoEExpertsModular.apply` as the FP32 A16W4 reference, routed by
    the layer's own router (the fused shared expert included)."""
    from tests.models.minimax_m3.amd_specialized_decode._reference import (
        reference_experts,
    )

    assert expert_map is None and not apply_router_weight_on_input
    raw = codes[w1.data_ptr()]
    output.copy_(reference_experts(hidden_states, raw, topk_ids, topk_weights))


def _requests():
    set_random_seed(SEED)
    requests = []
    for n in BATCHES:
        prompts = [
            {"prompt_token_ids": torch.randint(VOCAB, (int(size),)).tolist()}
            for size in torch.randint(16, 48, (n,))
        ]
        traces = [torch.randint(VOCAB, (STEPS,)).tolist() for _ in range(n)]
        requests.append((n, prompts, traces))
    return requests


def _decode(llm, capture=False):
    """Full-vocabulary logprobs of every decode step (the first output token
    comes from prefill, which runs stock), every token forced; `capture`:
    also each sparse layer's inputs at the first decode step of each batch."""
    from vllm import SamplingParams

    rows = []
    for n, prompts, traces in _requests():
        params = [
            SamplingParams(
                max_tokens=STEPS,
                temperature=0,
                logprobs=-1,
                trace_decode_token_ids=trace,
                detokenize=False,
                ignore_eos=True,
            )
            for trace in traces
        ]
        if capture:
            llm.collective_rpc(_install, args=(n,))
        outputs = llm.generate(prompts, params, use_tqdm=False)
        if capture:
            assert llm.collective_rpc(_stash, args=(n,)) == [list(SPARSE)] * 4
        for out, trace in zip(outputs, traces):
            assert list(out.outputs[0].token_ids) == trace
            for step in out.outputs[0].logprobs[1:]:
                rows.append([step[v].logprob for v in range(VOCAB)])
    return torch.tensor(rows)


def _metrics(got, want):
    got, want = got.float(), want.float()
    err = got - want
    cos = torch.nn.functional.cosine_similarity(got.flatten(), want.flatten(), dim=0)
    rel = err.norm() / want.norm()
    row = (err.norm(dim=-1) / want.norm(dim=-1)).max()
    return cos.item(), rel.item(), row.item()


def _logit_errors(got, want):
    """Cosine over all rows and each row's relative L2 error of the logits
    (logprobs less their row mean)."""
    got, want = (x.float() - x.float().mean(-1, keepdim=True) for x in (got, want))
    cos = torch.nn.functional.cosine_similarity(got.flatten(), want.flatten(), dim=0)
    return cos.item(), (got - want).norm(dim=-1) / want.norm(dim=-1)


def _backbone(worker):
    return worker.model_runner.get_model().model


def _install(worker, s):
    worker._ffn_cap, worker._ffn_hooks = {}, []
    for layer in _backbone(worker).layers:
        if layer.layer_id not in SPARSE:
            continue

        def pre(mod, args, lid=layer.layer_id):
            if args[1].shape[0] == s and lid not in worker._ffn_cap:
                worker._ffn_cap[lid] = [args[1].clone(), args[2].clone(), None]

        def post(mod, args, kwargs, out, lid=layer.layer_id):
            cap = worker._ffn_cap.get(lid)
            if cap is not None and cap[2] is None:
                cap[2] = out.clone()

        worker._ffn_hooks += [
            layer.register_forward_pre_hook(pre),
            layer.self_attn.register_forward_hook(post, with_kwargs=True),
        ]


def _stash(worker, s):
    for hook in worker._ffn_hooks:
        hook.remove()
    worker._ffn_caps = getattr(worker, "_ffn_caps", {})
    worker._ffn_caps[s] = worker._ffn_cap
    return sorted(worker._ffn_cap)


def _replay(worker):
    """Each captured sparse layer's FFN half, native and fused, on every rank."""
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_allreduce_gemma_rms_norm import (
        fused_allreduce_gemma_rms_norm,
    )
    from vllm.models.minimax_m3.amd.specialized_decode.runtime.executor import (
        FfnExecutor,
    )
    from vllm.models.minimax_m3.amd.specialized_decode.runtime.weights import (
        MonoLayerWeights,
    )

    layers = {
        layer.layer_id: layer
        for layer in _backbone(worker).layers
        if layer.layer_id in SPARSE
    }
    weights = {i: MonoLayerWeights.from_layer(layer) for i, layer in layers.items()}
    executor = FfnExecutor(list(layers.values()), weights, BATCHES, 4)
    results = {}
    with torch.no_grad(), set_forward_context(None, worker.vllm_config):
        for s, caps in worker._ffn_caps.items():
            for i, (hidden, residual, part) in caps.items():
                layer = layers[i]
                _, residual = layer.input_layernorm(hidden, residual)
                x, want_res = fused_allreduce_gemma_rms_norm(
                    part, residual, layer.post_attention_layernorm
                )
                want = layer.block_sparse_moe(x)
                slots = torch.arange(s, dtype=torch.int64, device=part.device)
                got, got_res = executor.runner(part, residual, weights[i], slots)
                results[(s, i)] = (*_metrics(got, want), torch.equal(got_res, want_res))
    failed = executor.health().failed
    executor.close()
    return results, failed


# gfx942: the shared expert's linears on BF16 activations, as the launch
# computes them (--quantization-config.linear.activation null)
_GFX942_ENGINE = {"quantization_config": {"linear": {"activation": None}}}


def _engine(
    vllm_runner, model_dir, mono, graphs=False, enable_prefix_caching=False, **extra
):
    return vllm_runner(
        model_dir,
        load_format="dummy",
        skip_tokenizer_init=True,
        tensor_parallel_size=4,
        max_num_seqs=max(BATCHES),
        kv_cache_dtype="fp8",
        block_size=128,
        attention_backend="TRITON_ATTN",
        attention_config={"indexer_kv_dtype": "fp8"},
        kernel_config={
            "enable_jit_warmup": False,
            "moe_backend": "aiter",
            "monokernel": mono,
        },
        enforce_eager=not graphs,
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY" if graphs else "NONE"},
        enable_prefix_caching=enable_prefix_caching,
        enable_trace_replay=True,
        max_logprobs=-1,
        gpu_memory_utilization=0.1,
        **{**(_GFX942_ENGINE if GFX942 else {}), **extra},
    )


@pytest.fixture(scope="module", autouse=True)
def _env():
    with pytest.MonkeyPatch.context() as mp:
        for name, value in ENV.items():
            mp.setenv(name, value)
        yield


@pytest.fixture
def no_gpu_coredump():
    """For the tests that inject a fault on purpose. Writing the HSA coredump
    keeps the worker alive long enough that the executor waits out
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS instead of seeing it die."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("HSA_DISABLE_COREDUMP_ON_EXCEPTION", "1")
        yield


@pytest.fixture(scope="module")
def native(vllm_runner, model_dir):
    """Native eager with the reference experts: the reference logprobs and the
    layer replays."""
    with _engine(vllm_runner, model_dir, mono=False) as runner:
        runner.llm.collective_rpc(_randomize, args=(True,))
        logprobs = _decode(runner.llm, capture=True)
        layers = runner.llm.collective_rpc(_replay)
    return SimpleNamespace(logprobs=logprobs, layers=layers)


def test_sparse_layers_match_native(native):
    """Every rank, both sparse layers, decode widths 1, 3 and 16: the fused
    launch against the native FFN half; the residual exactly."""
    for results, failed in native.layers:
        assert not failed
        for cos, rel, row, residual_equal in results.values():
            assert residual_equal
            assert cos > 0.9999 and rel < 1e-2 and row < 1e-2


def _executor(worker):
    return worker.model_runner.model_state.backbone.specialized_decode.executor


def _reset_every(worker, steps):
    executor = _executor(worker)
    executor._reset_launches = steps * len(executor._layers)
    executor._since_reset = 0
    return executor.resets


def _reset_state(worker):
    executor = _executor(worker)
    return executor.resets, executor.health().failed


@pytest.mark.parametrize(
    "connector, children, accepted",
    [
        ("UMBPStoreConnector", None, True),
        ("ExampleConnector", None, False),
        ("MultiConnector", ["UMBPStoreConnector"], True),
        ("MultiConnector", ["UMBPStoreConnector", "ExampleConnector"], False),
        ("MultiConnector", [], False),
    ],
)
def test_monokernel_accepts_only_canonical_kv_connectors(
    model_dir, connector, children, accepted
):
    from vllm.config import KVTransferConfig
    from vllm.engine.arg_utils import EngineArgs
    from vllm.models.minimax_m3.amd.specialized_decode.runtime.spec import (
        specialized_decode_config,
    )

    extra = {}
    if children is not None:
        extra["connectors"] = [
            {"kv_connector": child, "kv_role": "kv_both"} for child in children
        ]
    config = EngineArgs(
        model=model_dir,
        skip_tokenizer_init=True,
        tensor_parallel_size=4,
        kv_cache_dtype="fp8",
        block_size=128,
        attention_config={"indexer_kv_dtype": "fp8"},
        monokernel=True,
        moe_backend="aiter",
        kv_transfer_config=KVTransferConfig(
            kv_connector=connector,
            kv_role="kv_both",
            kv_connector_extra_config=extra,
        ),
    ).create_engine_config()
    if accepted:
        decode = specialized_decode_config(config)
        assert decode is not None and decode.last_layer == LAYERS - 1
    else:
        with pytest.raises(ValueError, match="KV connector with noncanonical KV"):
            specialized_decode_config(config)


@pytest.mark.skipif(not GFX942, reason="the settings --monokernel needs on gfx942")
@pytest.mark.parametrize(
    "setting, reason",
    [
        ("fused", "requires the separate shared expert"),
        ("mxfp4_activations", "requires BF16 shared-expert activations"),
    ],
)
def test_gfx942_refuses_other_shared_expert_settings(
    vllm_runner, model_dir, monkeypatch, capfd, setting, reason
):
    """On MI300X --monokernel refuses at startup, with the reason, a fused
    shared expert (vLLM's MoE kernel there does not run it) and a shared
    expert on emulated MXFP4 activations (the launch computes BF16 ones)."""
    extra = {}
    if setting == "fused":
        monkeypatch.setenv("VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS", "1")
    else:
        extra["quantization_config"] = None
    with (
        pytest.raises(RuntimeError, match="Engine core initialization failed"),
        _engine(vllm_runner, model_dir, mono=True, **extra),
    ):
        pass
    assert reason in "".join(capfd.readouterr())


def _mono_coverage(worker):
    decode = worker.model_runner.model_state.backbone.specialized_decode
    return decode.mono_steps, decode.health().failed


def _whole_layer_decode_active(worker):
    from vllm.models.minimax_m3.amd.model import MiniMaxM3Model

    backbone = next(
        m for m in worker.get_model().modules() if isinstance(m, MiniMaxM3Model)
    )
    mono = backbone._mono
    return (
        mono is not None
        and mono._enabled
        and mono._runner is not None
        and mono._slots_verified
    )


@pytest.fixture
def umbp_lookup_dir():
    """Keep AF_UNIX paths short regardless of CI's TMPDIR or pytest basetemp."""
    with tempfile.TemporaryDirectory(prefix="umbp-", dir="/tmp") as directory:
        yield directory


@gfx950_only
def test_m31_umbp_restore_keeps_whole_layer_decode(
    vllm_runner, monkeypatch, umbp_lookup_dir
):
    """M3.1 keeps its whole-layer runner after an external prefix restore."""
    from tests.models.utils import check_logprobs_close
    from tests.v1.kv_connector.umbp_integration.test_mori_token_e2e import (
        _external_tokens,
        _reset_gpu_prefix_cache,
    )
    from vllm import SamplingParams

    monkeypatch.setenv("VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS", "0")
    with vllm_runner(
        "MiniMaxAI/MiniMax-M3.1-Flash",
        skip_tokenizer_init=True,
        tensor_parallel_size=4,
        quantization_config={"moe": "mxfp4"},
        kernel_config={"moe_backend": "aiter", "monokernel": True},
        kv_cache_dtype="fp8",
        block_size=128,
        attention_backend="ROCM_AITER_FA",
        attention_config={"indexer_kv_dtype": "fp8"},
        enforce_eager=True,
        disable_hybrid_kv_cache_manager=True,
        enable_prefix_caching=True,
        disable_log_stats=False,
        language_model_only=True,
        max_model_len=4096,
        max_num_seqs=1,
        kv_transfer_config={
            "kv_connector": "UMBPStoreConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "mode": "embedded",
                "capacity_bytes": 1 << 30,
                "lookup_dir": umbp_lookup_dir,
                "dram_prefault": False,
                "load_async": True,
            },
        },
    ) as runner:
        llm = runner.llm
        prompt = {"prompt_token_ids": [1 + (i * 37) % (VOCAB - 1) for i in range(2307)]}
        params = SamplingParams(
            temperature=0,
            max_tokens=STEPS,
            logprobs=5,
            detokenize=False,
            ignore_eos=True,
        )
        expected = llm.generate(prompt, params, use_tqdm=False)
        assert all(llm.collective_rpc(_whole_layer_decode_active))
        _reset_gpu_prefix_cache(llm)
        before = _external_tokens(llm)
        restored = llm.generate(prompt, params, use_tqdm=False)
        assert _external_tokens(llm) - before == 2304
        assert restored[0].num_cached_tokens == 2304
        assert all(llm.collective_rpc(_whole_layer_decode_active))
        check_logprobs_close(
            outputs_0_lst=[
                (o.outputs[0].token_ids, "", o.outputs[0].logprobs) for o in expected
            ],
            outputs_1_lst=[
                (o.outputs[0].token_ids, "", o.outputs[0].logprobs) for o in restored
            ],
            name_0="M3.1 recompute",
            name_1="M3.1 UMBP restore",
            always_check_logprobs=True,
        )


@pytest.mark.parametrize("graphs", [False, True], ids=["eager", "full_graphs"])
def test_umbp_restore_keeps_monokernel(vllm_runner, model_dir, umbp_lookup_dir, graphs):
    """Restore attention and indexer KV, then decode through the fused FFN."""
    from tests.models.utils import check_logprobs_close
    from tests.v1.kv_connector.umbp_integration.test_mori_token_e2e import (
        _external_tokens,
        _reset_gpu_prefix_cache,
    )
    from vllm import SamplingParams
    from vllm.config import KVTransferConfig

    with _engine(
        vllm_runner,
        model_dir,
        mono=True,
        graphs=graphs,
        enable_prefix_caching=True,
        disable_log_stats=False,
        max_model_len=4096,
        kv_transfer_config=KVTransferConfig(
            kv_connector="UMBPStoreConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "mode": "embedded",
                "capacity_bytes": 1 << 30,
                "lookup_dir": umbp_lookup_dir,
                "dram_prefault": False,
                "load_async": True,
            },
        ),
    ) as runner:
        llm = runner.llm
        llm.collective_rpc(_randomize)
        prompt = {"prompt_token_ids": [1 + (i * 37) % (VOCAB - 1) for i in range(2307)]}
        params = SamplingParams(
            temperature=0,
            max_tokens=STEPS,
            logprobs=5,
            detokenize=False,
            ignore_eos=True,
        )
        llm.generate(prompt, params, use_tqdm=False)
        expected = llm.generate(prompt, params, use_tqdm=False)
        assert expected[0].num_cached_tokens == 2304
        _reset_gpu_prefix_cache(llm)
        before = _external_tokens(llm)
        restored = llm.generate(prompt, params, use_tqdm=False)
        assert _external_tokens(llm) - before == 2304
        assert restored[0].num_cached_tokens == 2304
        assert all(
            steps > 0 and not failed
            for steps, failed in llm.collective_rpc(_mono_coverage)
        )
        check_logprobs_close(
            outputs_0_lst=[
                (o.outputs[0].token_ids, "", o.outputs[0].logprobs) for o in expected
            ],
            outputs_1_lst=[
                (o.outputs[0].token_ids, "", o.outputs[0].logprobs) for o in restored
            ],
            name_0="GPU prefix hit",
            name_1="UMBP restore",
            always_check_logprobs=True,
        )


@pytest.mark.parametrize("graphs", [False, True], ids=["eager", "full_graphs"])
def test_model_matches_native(vllm_runner, model_dir, native, graphs):
    """Teacher-forced decode with --monokernel against native eager. Under
    FULL graphs (async scheduling) the epoch resets every 3 sampled steps,
    on every rank at the same steps, and no wait times out."""
    with _engine(
        vllm_runner,
        model_dir,
        mono=True,
        graphs=graphs,
        async_scheduling=True if graphs else None,
    ) as runner:
        llm = runner.llm
        llm.collective_rpc(_randomize)
        if graphs:
            before = llm.collective_rpc(_reset_every, args=(3,))
        logprobs = _decode(llm)
        after = llm.collective_rpc(_reset_state)
    cos, rows = _logit_errors(logprobs, native.logprobs)
    close = (rows < 3e-2).float().mean().item()
    print(f"cos {cos:.5f}, median row {rows.median():.2e}, within 3e-2 {close:.3f}")
    # rows where the fused launch's rounding flips a near-tie expert differ by
    # ~0.2
    assert cos > 0.99 and close > 0.8
    assert not any(failed for _, failed in after)
    if graphs:
        resets = {n - b for (n, _), b in zip(after, before)}
        assert len(resets) == 1 and resets.pop() >= len(BATCHES) * STEPS // 3 - 1


def _arm_late_fault(worker, rank, ticks):
    _executor(worker).runner.inject.copy_(
        torch.tensor([rank + 1, ticks], dtype=torch.int32)
    )


def test_late_rank_fault_returns_no_tokens_from_full_graphs(
    vllm_runner, model_dir, capfd, no_gpu_coredump
):
    """During a replayed step, rank 2 fails 5 ms after the rest of the step's
    last launch, so the output rank is ahead of it; that step returns no
    token."""
    from vllm import SamplingParams
    from vllm.v1.engine.exceptions import EngineDeadError

    prompt = {"prompt_token_ids": list(range(1, 33))}
    params = SamplingParams(max_tokens=8, temperature=0, detokenize=False)
    with _engine(vllm_runner, model_dir, mono=True, graphs=True) as runner:
        llm = runner.llm
        assert len(llm.generate(prompt, params)[0].outputs[0].token_ids) == 8
        capfd.readouterr()
        llm.collective_rpc(_arm_late_fault, args=(2, 500_000))
        outputs = None
        with pytest.raises(EngineDeadError):
            outputs = llm.generate(prompt, params)
        assert outputs is None
    logs = "".join(capfd.readouterr())
    # the error-word assert trapped the queue ahead of the step's sampling
    assert "hipErrorLaunchFailure" in logs or "HSA_STATUS_ERROR_EXCEPTION" in logs


# EAGLE3 verify steps: 1 + SPEC_TOKENS rows a request, up to 4 requests (16
# rows) fused
SPEC_TOKENS = 3
SPEC_BATCHES = (1, 2, 3, 4)


@pytest.fixture(scope="module")
def draft_dir(tmp_path_factory):
    """A random one-layer EAGLE3 draft at the checkpoint draft's attention
    shapes and the mini model's vocabulary, its auxiliary states taken after
    layer 1 (stock) and layers 3 and 4 (fused)."""
    import json

    path = tmp_path_factory.mktemp("minimax_m3_eagle3_mini")
    config = dict(
        architectures=["LlamaForCausalLMEagle3"],
        model_type="llama",
        hidden_size=6144,
        intermediate_size=4096,
        num_hidden_layers=1,
        num_attention_heads=64,
        num_key_value_heads=64,
        head_dim=128,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        rope_theta=5000000,
        max_position_embeddings=4096,
        vocab_size=VOCAB,
        draft_vocab_size=VOCAB,
        tie_word_embeddings=False,
        torch_dtype="bfloat16",
        fc_norm=True,
        norm_output=True,
        eagle_aux_hidden_state_layer_ids=[2, 4, 5],
    )
    (path / "config.json").write_text(json.dumps(config))
    return str(path)


def _epoch(worker):
    return int(_executor(worker).runner.epoch[0])


def _spec_requests():
    set_random_seed(SEED + 1)
    return [
        [
            {"prompt_token_ids": torch.randint(VOCAB, (int(k),)).tolist()}
            for k in torch.randint(16, 48, (n,))
        ]
        for n in SPEC_BATCHES
    ]


@gfx950_only
def test_eagle3_verify_steps_match_native(
    vllm_runner, model_dir, draft_dir, capfd, no_gpu_coredump
):
    """EAGLE3 (random draft) with --monokernel under FULL graphs: the verify
    steps of 1-4 requests (4, 8, 12 padded to 16, and 16 rows) run the fused
    launches (the device epoch moves on); the target's full-vocabulary
    logprobs along the generated tokens match native eager teacher-forced on
    them. A late rank fault during a verify step then returns no token."""
    from vllm import SamplingParams
    from vllm.v1.engine.exceptions import EngineDeadError

    greedy = SamplingParams(
        max_tokens=STEPS, temperature=0, logprobs=-1, detokenize=False, ignore_eos=True
    )
    tokens, mono_rows = [], []
    with _engine(
        vllm_runner,
        model_dir,
        mono=True,
        graphs=True,
        speculative_config={
            "method": "eagle3",
            "model": draft_dir,
            "num_speculative_tokens": SPEC_TOKENS,
        },
    ) as runner:
        llm = runner.llm
        llm.collective_rpc(_randomize)
        for prompts in _spec_requests():
            before = llm.collective_rpc(_epoch)
            outputs = llm.generate(prompts, greedy, use_tqdm=False)
            moved = {a - b for a, b in zip(llm.collective_rpc(_epoch), before)}
            assert len(moved) == 1
            assert moved.pop() > 0
            tokens.append([list(out.outputs[0].token_ids) for out in outputs])
            for out in outputs:
                for step in out.outputs[0].logprobs[1:]:
                    mono_rows.append([step[v].logprob for v in range(VOCAB)])
        capfd.readouterr()
        llm.collective_rpc(_arm_late_fault, args=(2, 500_000))
        outputs = None
        with pytest.raises(EngineDeadError):
            outputs = llm.generate(_spec_requests()[0], greedy)
        assert outputs is None

    native_rows = []
    with _engine(vllm_runner, model_dir, mono=False) as runner:
        llm = runner.llm
        llm.collective_rpc(_randomize, args=(True,))
        for prompts, traces in zip(_spec_requests(), tokens):
            params = [
                SamplingParams(
                    max_tokens=STEPS,
                    temperature=0,
                    logprobs=-1,
                    trace_decode_token_ids=trace,
                    detokenize=False,
                    ignore_eos=True,
                )
                for trace in traces
            ]
            for out in llm.generate(prompts, params, use_tqdm=False):
                for step in out.outputs[0].logprobs[1:]:
                    native_rows.append([step[v].logprob for v in range(VOCAB)])
    cos, rows = _logit_errors(torch.tensor(mono_rows), torch.tensor(native_rows))
    close = (rows < 3e-2).float().mean().item()
    print(
        f"EAGLE3 cos {cos:.5f}, median row {rows.median():.2e}, within 3e-2 {close:.3f}"
    )
    assert cos > 0.99 and close > 0.8
