# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 on XPU at model level: the platform dispatch and its import
isolation, the features XPU rejects (LoRA, FP8 KV, BF16 experts, FP16,
pipeline parallelism), the vision tower wiring, the loop controllers, and
tiny random-weight engines of both architectures (TP=1, BF16 KV), with their
routed-experts capture and the DSpark draft."""

import json
import logging
import subprocess
import sys

import pytest
import torch

from tests.models.inkling2.xpu.utils import (
    DEVICE,
    TINY_CONFIG,
    TINY_LOOP_CONFIG,
    write_config,
)
from tests.models.utils import check_logprobs_close
from vllm import SamplingParams
from vllm.config import (
    CacheConfig,
    LoRAConfig,
    ModelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.platforms import current_platform

_ISOLATION_PROBE = """
import json, sys
import vllm.models.inkling2.xpu.dspark
import vllm.models.inkling2.xpu.loop
import vllm.models.inkling2.xpu.model
from vllm.models import inkling2

classes = {name: getattr(inkling2, name).__module__ for name in inkling2.__all__}
print("PROBE=" + json.dumps({"classes": classes, "modules": sorted(sys.modules)}))
"""
_FORBIDDEN_MODULES = (
    "vllm.models.inkling2.nvidia",
    "vllm.models.inkling2.amd",
    "vllm.models.inkling.nvidia",
    "flashinfer",
    "humming",
)


def test_xpu_dispatch_imports_no_cuda_package():
    """On XPU the package exports resolve to `xpu/`, and importing its entry
    modules (in a fresh interpreter) loads no CUDA / ROCm copy of Inkling or
    Inkling 2 and neither FlashInfer nor Humming."""
    result = subprocess.run(
        [sys.executable, "-c", _ISOLATION_PROBE],
        capture_output=True,
        text=True,
        check=True,
    )
    line = next(x for x in result.stdout.splitlines() if x.startswith("PROBE="))
    probe = json.loads(line.removeprefix("PROBE="))
    classes = probe["classes"]
    assert classes["Inkling2DSparkModel"] == "vllm.models.inkling2.xpu.dspark"
    assert classes["Inkling2ForConditionalGeneration"] == (
        "vllm.models.inkling2.xpu.model"
    )
    assert classes["Inkling2LoopForConditionalGeneration"] == (
        "vllm.models.inkling2.xpu.loop"
    )
    elsewhere = {
        name: module
        for name, module in classes.items()
        if not module.startswith("vllm.models.inkling2.xpu.")
    }
    assert not elsewhere, elsewhere
    loaded = [
        name
        for name in probe["modules"]
        if any(name == m or name.startswith(m + ".") for m in _FORBIDDEN_MODULES)
    ]
    assert not loaded, loaded


def _vllm_config(tmp_path, config=TINY_CONFIG, cache_dtype="auto", **model_kwargs):
    model_kwargs.setdefault("limit_mm_per_prompt", {"image": 0})
    return VllmConfig(
        model_config=ModelConfig(
            model=write_config(tmp_path, config),
            dtype="bfloat16",
            skip_tokenizer_init=True,
            tokenizer_mode="hf",
            max_model_len=2048,
            **model_kwargs,
        ),
        cache_config=CacheConfig(cache_dtype=cache_dtype),
    )


# TINY_CONFIG with the small vision encoder of `test_vision.py`.
TINY_VISION_CONFIG = {
    **TINY_CONFIG,
    "vision_config": {
        "temporal_patch_size": 2,
        "native_patch_size": 20,
        "adapter_merge_size": 2,
        "projection_hidden_dim": 256,
        "projector_bias": False,
        "hidden_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "mlp_ratio": 4.0,
        "posemb_grid_size": 32,
        "layer_norm_eps": 1e-5,
    },
}


@pytest.mark.parametrize(
    "model_kwargs,has_tower",
    [
        ({"limit_mm_per_prompt": {"image": 0}}, False),
        ({"limit_mm_per_prompt": {}, "language_model_only": True}, False),
        ({"limit_mm_per_prompt": {}}, True),
    ],
    ids=["no-images", "language-model-only", "default-image-limit"],
)
def test_vision_tower_is_built_with_an_image_limit(
    tmp_path, dist_init, model_kwargs, has_tower
):
    """Image inputs pass the model-init gate; the vision encoder is built only
    when the image limit is above 0 (text-only serving skips it)."""
    from vllm.models.inkling2.xpu.model import xpu_unsupported_features

    config = _vllm_config(tmp_path, TINY_VISION_CONFIG, **model_kwargs)
    assert xpu_unsupported_features(config) == []
    model = _build_model(config)
    assert (model.visual is not None) == has_tower


@torch.inference_mode()
def test_vision_weights_load_and_embeddings_merge(tmp_path, dist_init):
    """The `model.visual.*` checkpoint tensors (separate q/k/v) load into the
    encoder, and `embed_multimodal` gives one embedding row per merged patch,
    which `embed_input_ids` places at the image placeholder rows."""
    config = _vllm_config(tmp_path, TINY_VISION_CONFIG, limit_mm_per_prompt={})
    model = _build_model(config)
    g = torch.Generator().manual_seed(0)
    weights, expected = [], {}
    for name, param in model.visual.named_parameters():
        value = (torch.randn(param.shape, generator=g) * 0.05).bfloat16().to(DEVICE)
        if name.endswith(("ln_1.weight", "ln_2.weight", "ln_pre.weight")):
            value = torch.ones_like(value)
        expected[name] = value
        if ".qkv_proj." in name:
            for proj, chunk in zip(("q_proj", "k_proj", "v_proj"), value.chunk(3)):
                checkpoint_name = name.replace("qkv_proj", proj)
                weights.append((f"model.visual.{checkpoint_name}", chunk))
        else:
            weights.append((f"model.visual.{name}", value))
    # Only the text tensors are missing.
    with pytest.raises(ValueError, match="Missing checkpoint tensors") as error:
        model.load_weights(weights)
    assert "visual." not in str(error.value)
    for name, param in model.visual.named_parameters():
        assert torch.equal(param, expected[name]), name

    grids = [(1, 2, 3), (1, 1, 1)]
    pixels = torch.randint(-1, 256, (7, 40, 40, 3), generator=g)
    pixels = pixels.bfloat16().to(DEVICE)
    grid_thw = torch.tensor(grids)
    embeds = model.embed_multimodal(vision_pixels=pixels, vision_grid_thw=grid_thw)
    assert [tuple(e.shape) for e in embeds] == [(6, 512), (1, 512)]
    assert torch.equal(torch.cat(embeds), model.visual(pixels, grid_thw))
    assert torch.isfinite(torch.cat(embeds)).all()

    model.model.embed_tokens.weight.normal_(0, 0.05)
    model.model.embed_norm.weight.fill_(1.0)
    ids = torch.arange(20, device=DEVICE)
    is_mm = torch.zeros(20, dtype=torch.bool, device=DEVICE)
    is_mm[3:9] = is_mm[12] = True
    merged = model.embed_input_ids(ids, embeds, is_multimodal=is_mm)
    assert torch.equal(merged[is_mm], torch.cat(embeds).to(merged.dtype))
    assert torch.equal(merged[~is_mm], model.embed_input_ids(ids)[~is_mm])


@pytest.mark.parametrize(
    "setting,message",
    [
        ("dtype", "dtype torch.float16 (use --dtype bfloat16)"),
        ("pipeline_parallel", "pipeline parallelism"),
    ],
)
def test_fp16_and_pipeline_parallel_are_rejected_at_model_init(
    tmp_path, setting, message
):
    """FP16 weights and PP > 1 fail at model init with a message, before
    the BF16-only conv cache or the single-stage model is built."""
    from vllm.models.inkling2.xpu.model import (
        _check_platform_support,
        xpu_unsupported_features,
    )

    config = _vllm_config(tmp_path)
    if setting == "dtype":
        config.model_config.dtype = torch.float16
    else:
        config.parallel_config.pipeline_parallel_size = 2
    assert xpu_unsupported_features(config) == [message]
    with pytest.raises(NotImplementedError, match=message.split(" (")[0]):
        _check_platform_support(config)


def test_lora_is_rejected_at_config(tmp_path):
    """The XPU classes do not implement `SupportsLoRA`, so a LoRA config
    fails when the engine config is built."""
    model_config = _vllm_config(tmp_path).model_config
    with pytest.raises(ValueError, match="LoRA is not supported for Inkling2"):
        VllmConfig(model_config=model_config, lora_config=LoRAConfig(max_lora_rank=8))


def _build_model(config):
    from vllm.models.inkling2.xpu.loop import Inkling2LoopForConditionalGeneration
    from vllm.models.inkling2.xpu.model import Inkling2ForConditionalGeneration

    looped = config.model_config.hf_config.text_config.loop_config is not None
    cls = (
        Inkling2LoopForConditionalGeneration
        if looped
        else Inkling2ForConditionalGeneration
    )
    with set_current_vllm_config(config), torch.device(DEVICE):
        return cls(vllm_config=config)


def test_fp8_kv_cache_is_rejected_at_model_init(tmp_path, dist_init):
    """An FP8 KV cache fails when the attention layers are built: the XPU
    kernels store and read BF16 K/V only."""
    config = _vllm_config(tmp_path, cache_dtype="fp8_e4m3")
    with pytest.raises(ValueError, match="kv-cache-dtype auto / bfloat16 only"):
        _build_model(config)


def test_bf16_expert_weights_are_rejected_at_load(tmp_path, dist_init):
    """A checkpoint with BF16 routed experts (instead of NVFP4 / MXFP8)
    fails at load, naming the tensor."""
    model = _build_model(_vllm_config(tmp_path))
    name = "model.llm.layers.0.mlp.experts.w13_weight"
    shape = model.get_parameter("model.layers.0.mlp.experts.w13_weight").shape
    weight = torch.zeros(shape, dtype=torch.bfloat16, device=DEVICE)
    with pytest.raises(ValueError, match="BF16 expert weights are not supported"):
        model.load_weights([(name, weight)])


@pytest.mark.parametrize("tokens", [1, 300])
def test_loop_blend_matches_per_stream_controllers(tmp_path, dist_init, tokens):
    """A loop core layer's stream-batched controllers (shared `dest` and
    norm weight, as a local layer's q/k/v) equal each stream's reference
    controller followed by its RMSNorm."""
    from vllm.models.inkling2.xpu.loop import Inkling2LoopDecoderLayer
    from vllm.models.inkling2.xpu.ops.norm import rms_norm

    torch.manual_seed(0)
    model = _build_model(_vllm_config(tmp_path, TINY_LOOP_CONFIG))
    layer = next(m for m in model.modules() if isinstance(m, Inkling2LoopDecoderLayer))
    layer.controller_down.normal_(std=0.02)
    layer.controller_gain_forget.normal_(std=0.1)
    dim, streams = 2304, 3
    dest = torch.randn(1, tokens, dim, device=DEVICE).expand(streams, -1, -1)
    message = torch.randn(streams, tokens, dim, device=DEVICE)
    norm_weight = torch.randn(1, dim, device=DEVICE).bfloat16().expand(streams, -1)
    out = layer.blend(slice(0, streams), dest, message, norm_weight, 1e-6)
    assert out.dtype == torch.bfloat16 and out.shape == (streams, tokens, dim)
    for s, controller in enumerate(list(layer.controllers.values())[:streams]):
        ref = rms_norm(controller(dest[s], message[s]), norm_weight[s], 1e-6)
        torch.testing.assert_close(out[s].float(), ref.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "text_overrides,warns",
    [
        ({"loop_share_cache": True}, True),
        ({"loop_share_cache": True, "loop_num_passes": 1}, False),
        ({}, False),
    ],
    ids=["shared-cache", "single-pass", "separate-pass-caches"],
)
def test_loop_shared_cache_warning(
    tmp_path, dist_init, caplog_vllm, text_overrides, warns
):
    """Building the looped model warns once for multiple loop passes with a
    shared KV cache, as `nvidia/loop.py` does."""
    config = _vllm_config(
        tmp_path, TINY_LOOP_CONFIG, hf_overrides={"text_config": text_overrides}
    )
    _build_model(config)
    prefix = "Inkling2 loop_share_cache=True with multiple loop passes"
    warnings = [
        record
        for record in caplog_vllm.records
        if record.levelno == logging.WARNING and record.getMessage().startswith(prefix)
    ]
    assert len(warnings) == int(warns)


def _memory_fraction(fraction: float, min_gib: float = 4.0) -> float:
    """`fraction` of the device memory, at least `min_gib` GiB."""
    total = current_platform.get_device_total_memory() / 2**30
    return max(fraction, min_gib / total)


def _engine_kwargs(looped: bool, **kwargs):
    return {
        "load_format": "dummy",
        "skip_tokenizer_init": True,
        "tokenizer_mode": "hf",
        "gpu_memory_utilization": _memory_fraction(0.10 if looped else 0.035),
        "max_model_len": 2048,
        "max_num_seqs": 4,
        # Bounds warmup memory and chunks the long prompts.
        "max_num_batched_tokens": 256,
        "enable_chunked_prefill": True,
        "enable_prefix_caching": False,
        "limit_mm_per_prompt": {"image": 0},
        **kwargs,
    }


@pytest.mark.parametrize(
    "config,text_overrides",
    [
        (TINY_CONFIG, {}),
        (TINY_LOOP_CONFIG, {}),
        (TINY_LOOP_CONFIG, {"loop_num_passes": 1}),
    ],
    ids=["text", "loop", "loop-one-pass"],
)
def test_tiny_model_decode_matches_prefill(
    vllm_runner, tmp_path, config, text_overrides
):
    """Greedy decode steps (reading the KV and conv-state caches of earlier
    tokens; each loop pass its own) give the tokens and logprobs of a single
    prefill over the same sequence, also at an overridden pass count
    (variable-loop checkpoints)."""
    looped = config is TINY_LOOP_CONFIG
    prompt = list(range(2, 202))
    kwargs = _engine_kwargs(looped, hf_overrides={"text_config": text_overrides})
    with vllm_runner(write_config(tmp_path, config), **kwargs) as vllm:
        decoded = vllm.llm.generate(
            [{"prompt_token_ids": prompt}],
            SamplingParams(
                max_tokens=16,
                temperature=0,
                logprobs=0,
                ignore_eos=True,
                detokenize=False,
            ),
        )[0].outputs[0]
        full = vllm.llm.generate(
            [{"prompt_token_ids": prompt + list(decoded.token_ids)}],
            SamplingParams(
                max_tokens=1, prompt_logprobs=0, ignore_eos=True, detokenize=False
            ),
        )[0]
    assert full.prompt_logprobs is not None and decoded.logprobs is not None
    for step, token in enumerate(decoded.token_ids):
        step_logprob = decoded.logprobs[step][token].logprob
        prefill = full.prompt_logprobs[len(prompt) + step]
        assert prefill is not None and token in prefill
        assert abs(prefill[token].logprob - step_logprob) < 2e-2
        assert prefill[token].rank == 1


def _record_moe_routing(model: torch.nn.Module) -> None:
    """Redraw the routers (dummy weights route every token alike) and the
    loop message controllers (dummy ones leave every pass alike), then
    record, in call order, the reference routing of every MoE call's input
    (sorted expert ids per token)."""
    from vllm.models.inkling2.xpu.loop import Inkling2LoopDecoderLayer
    from vllm.models.inkling2.xpu.moe import Inkling2MoE
    from vllm.models.inkling2.xpu.ops.linear import linear_k_groups

    calls: list[torch.Tensor] = []
    model.routing_calls = calls
    generator = torch.Generator(device=DEVICE).manual_seed(0)

    def hook(moe: Inkling2MoE, args: tuple) -> None:
        gate = moe.gate
        logits = linear_k_groups(args[0].contiguous(), gate.weight)
        ids = torch.topk(logits.sigmoid() + gate.bias, gate.topk).indices
        calls.append(ids.sort(-1).values.cpu())

    for module in model.modules():
        if isinstance(module, Inkling2LoopDecoderLayer):
            # Unit-scale gates: tanh(gain), tanh(forget) ~ O(1).
            down, gain_forget = module.controller_down, module.controller_gain_forget
            down.normal_(std=down.shape[-1] ** -0.5, generator=generator)
            gain_forget.normal_(std=gain_forget.shape[-1] ** -0.5, generator=generator)
        if isinstance(module, Inkling2MoE):
            module.gate.weight.normal_(generator=generator)
            module.gate.bias.zero_()
            module.register_forward_pre_hook(hook)


def _routing_calls(model: torch.nn.Module) -> list[torch.Tensor]:
    return model.routing_calls


@pytest.mark.parametrize(
    "config", [TINY_CONFIG, TINY_LOOP_CONFIG], ids=["text", "loop"]
)
def test_tiny_model_routed_experts(vllm_runner, tmp_path, enable_pickle, config):
    """Routed-experts capture keeps a row per layer visit, in execution
    order (a loop core layer has one per pass), each the experts that visit's
    MoE call routed every prompt token to."""
    looped = config is TINY_LOOP_CONFIG
    # The capture's aux-output connector requires prefix caching.
    kwargs = _engine_kwargs(
        looped,
        enforce_eager=True,
        enable_return_routed_experts=True,
        enable_prefix_caching=True,
    )
    prompt = list(range(2, 202))
    with vllm_runner(write_config(tmp_path, config), **kwargs) as vllm:
        llm = vllm.llm
        # Looped: the prelude, 3 passes of the 2 core layers, then the coda.
        num_visits = 8 if looped else 2
        text_config = llm.llm_engine.model_config.hf_text_config
        assert text_config.num_layer_visits == num_visits
        llm.apply_model(_record_moe_routing)
        output = llm.generate(
            [{"prompt_token_ids": prompt}],
            SamplingParams(max_tokens=1, ignore_eos=True, detokenize=False),
        )[0]
        calls = llm.apply_model(_routing_calls)[0]
    # One prefill forward: one MoE call per layer visit.
    assert len(calls) == num_visits and all(len(c) == len(prompt) for c in calls)
    experts = output.outputs[0].routed_experts
    assert experts is not None and experts.shape[1:] == (num_visits, 8)
    n = len(prompt) - 1  # the last prompt token's row may be the sampled token's
    captured = torch.from_numpy(experts[:n].astype("int64")).sort(-1).values
    for visit, call in enumerate(calls):
        torch.testing.assert_close(captured[:, visit], call[:n], atol=0, rtol=0)
    if looped:
        # The passes of a core layer route differently (no row is reused).
        assert not torch.equal(captured[:, 1], captured[:, 3])


def _chunked_mixed_prompt_logprobs(vllm_runner, model, looped, enforce_eager):
    kwargs = _engine_kwargs(
        looped,
        max_num_seqs=16,
        enforce_eager=enforce_eager,
        # The 256-token piecewise graph is captured on 16 verify-sized requests.
        compilation_config={"cudagraph_capture_sizes": [8, 16, 256]},
    )
    # The short prompts decode while the long one prefills in 256-token chunks.
    prompts = [[7, 8, 9], [5, 5, 5], list(range(2, 702))]
    with vllm_runner(model, **kwargs) as vllm:
        outputs = vllm.llm.generate(
            [{"prompt_token_ids": p} for p in prompts],
            SamplingParams(
                max_tokens=8,
                temperature=0,
                ignore_eos=True,
                detokenize=False,
                prompt_logprobs=0,
            ),
        )
    logprobs = []
    for o in outputs:
        assert o.prompt_logprobs is not None
        logprobs.append(
            [next(iter(d.values())).logprob for d in o.prompt_logprobs[1:] if d]
        )
    return logprobs


@pytest.mark.parametrize(
    "config", [TINY_CONFIG, TINY_LOOP_CONFIG], ids=["text", "loop"]
)
def test_graphs_match_eager(vllm_runner, tmp_path, config):
    """Piecewise XPU graphs are captured on a dummy batch and replayed for any
    batch of the same token count, so attention plans from the live batch: a
    chunked prompt prefilling alongside decodes matches eager."""
    looped = config is TINY_LOOP_CONFIG
    model = write_config(tmp_path, config)
    graph = _chunked_mixed_prompt_logprobs(vllm_runner, model, looped, False)
    eager = _chunked_mixed_prompt_logprobs(vllm_runner, model, looped, True)
    for g, e in zip(graph, eager):
        torch.testing.assert_close(torch.tensor(g), torch.tensor(e), rtol=0, atol=1e-2)


def _dspark_run(vllm_runner, model, prompts, draft_sample_method):
    """(tokens, text, top-5 logprobs) of `prompts` (24 tokens per prompt,
    greedy unless probabilistic drafting) and the drafted / accepted token
    counts (0 / 0 without a draft)."""
    from tests.v1.e2e.spec_decode.utils import get_spec_decode_metric_value

    spec = None
    if draft_sample_method is not None:
        spec = {
            "method": "dspark",
            "num_speculative_tokens": 7,
            "draft_sample_method": draft_sample_method,
        }
    kwargs = _engine_kwargs(False, speculative_config=spec, disable_log_stats=False)
    with vllm_runner(model, **kwargs) as vllm:
        outputs = vllm.llm.generate(
            [{"prompt_token_ids": p} for p in prompts],
            SamplingParams(
                max_tokens=24,
                temperature=1.0 if draft_sample_method == "probabilistic" else 0,
                ignore_eos=True,
                detokenize=False,
                logprobs=5,
            ),
        )
        counts: list[float] = [0.0, 0.0]
        if spec is not None:
            metrics = vllm.llm.get_metrics()
            counts = [
                get_spec_decode_metric_value(metrics, f"vllm:spec_decode_num_{n}")
                for n in ("draft_tokens", "accepted_tokens")
            ]
    results = [
        (list(o.outputs[0].token_ids), "", o.outputs[0].logprobs) for o in outputs
    ]
    return results, counts


@pytest.mark.parametrize("draft_sample_method", ["greedy", "probabilistic"])
def test_tiny_model_dspark_generates(vllm_runner, tmp_path, draft_sample_method):
    """The DSpark draft (dummy weights; target feature capture, draft KV and
    graphs) drafts 7 tokens per step for a chunked 298-token prompt next to
    a short one. With dummy weights the greedy draft never matches the
    target, so greedy drafting checks the rejection path: the tokens match
    the target's own greedy decode up to near-ties (`check_logprobs_close`:
    verification runs other batch shapes than plain decode). Probabilistic
    drafting at temperature 1 checks the acceptance path: drafted tokens are
    accepted."""
    model = write_config(tmp_path, TINY_CONFIG)
    prompts = [list(range(2, 300)), [5, 5, 5]]
    outputs, (drafted, accepted) = _dspark_run(
        vllm_runner, model, prompts, draft_sample_method
    )
    assert drafted > 0 and 0 <= accepted <= drafted
    if draft_sample_method == "probabilistic":
        assert accepted > 0
    for token_ids, _, _ in outputs:
        assert len(token_ids) == 24
        assert all(0 <= t < 1000 for t in token_ids)
    if draft_sample_method == "greedy":
        raw, _ = _dspark_run(vllm_runner, model, prompts, None)
        check_logprobs_close(
            outputs_0_lst=raw,
            outputs_1_lst=outputs,
            name_0="no-draft",
            name_1="dspark",
        )
