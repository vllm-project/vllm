# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo on DeepGEMM MegaMoE through the engine, against DeepGEMM FusedMoE on
the same online MXFP8 experts, on a tiny random checkpoint: the prompt
logprobs of both, each position conditioned on the same prompt."""

import asyncio
import functools
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from tests.utils import create_new_process_for_each_test, multi_gpu_marks
from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.inputs import TokensPrompt
from vllm.platforms import current_platform
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.async_llm import AsyncLLM

CONFIG: dict[str, Any] = {
    "architectures": ["ErgoForCausalLM"],
    "model_type": "ergo",
    "hidden_size": 256,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "vocab_size": 512,
    "max_position_embeddings": 256,
    "rope_theta": 10000.0,
    "rms_norm_eps": 1e-6,
    "global_attention_every_n_layers": 4,
    # Shorter than the prompts so the local layers actually window.
    "local_attention_window": 8,
    "torch_dtype": "bfloat16",
    "tie_word_embeddings": False,
    "eos_token_id": 1,
    # ReLU² MegaMoE tiles I in multiples of 256; the shared expert is two
    # routed-expert slices, as in the released model.
    "moe_intermediate_size": 256,
    "shared_intermediate_size": 512,
    "first_dense_intermediate_size": 384,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "num_dense_blocks": 1,
    "moe_routing_method": "sigmoid_topk",
    "moe_load_balance_strategy": "deepseek",
    "moe_expert_output_rms_norm": True,
    "moe_routed_scaling_factor": 2.0,
}
# Includes a prompt shorter than the TP size.
PROMPT_LENS = (1, 5, 33, 70)
# The arms round the MoE input differently: on B300 the mean gap is 0.03-0.04
# and single positions reach 1.0.
MEAN_GAP, MAX_GAP = 0.1, 1.5
ENGINE_ARGS = dict(
    dtype="bfloat16",
    skip_tokenizer_init=True,
    max_model_len=128,
    enable_prefix_caching=False,
    quantization="online",
    quantization_config={"moe": "mxfp8"},
)
SAMPLING_PARAMS = SamplingParams(
    max_tokens=1,
    prompt_logprobs=0,
    detokenize=False,
    output_kind=RequestOutputKind.FINAL_ONLY,
)

_SM100_RELU2_MEGA_MOE_PROBE = """
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import is_deep_gemm_supported
if not (
    current_platform.is_device_capability_family(100) and is_deep_gemm_supported()
):
    raise SystemExit(1)
"""

_SM90_RELU2_MEGA_MOE_PROBE = """
import inspect
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import _import_deep_gemm, is_deep_gemm_supported
if not (current_platform.is_device_capability(90) and is_deep_gemm_supported()):
    raise SystemExit(1)
dg = _import_deep_gemm()
if "post_expert_norm_scales" not in inspect.signature(
    dg._C.sm90_fp8_fp4_mega_moe
).parameters:
    raise SystemExit(1)
"""


@functools.cache
def _run_probe(script: str) -> bool:
    """Probed in a subprocess, so this process keeps no CUDA context."""
    if not current_platform.is_cuda():
        return False
    probe = subprocess.run([sys.executable, "-c", script])
    return probe.returncode == 0


requires_sm100_relu2_mega_moe = pytest.mark.skipif(
    not _run_probe(_SM100_RELU2_MEGA_MOE_PROBE),
    reason="Needs SM100 and DeepGEMM MegaMoE",
)
requires_sm90_relu2_mega_moe = pytest.mark.skipif(
    not _run_probe(_SM90_RELU2_MEGA_MOE_PROBE),
    reason="Needs SM90 and DeepGEMM with SM90 ReLU² MegaMoE",
)


def _write_checkpoint(path: Path, *, mxfp4: bool = False) -> list[list[int]]:
    """A random checkpoint in the released layout; returns the prompts."""
    g = torch.Generator().manual_seed(0)
    hidden, num_experts = CONFIG["hidden_size"], CONFIG["num_experts"]
    q = CONFIG["num_attention_heads"] * CONFIG["head_dim"]
    qkv = q + 2 * CONFIG["num_key_value_heads"] * CONFIG["head_dim"]

    def w(*shape, dtype=torch.bfloat16):
        """`[..., in, out]` with unit-variance outputs."""
        return (torch.randn(*shape, generator=g) * shape[-2] ** -0.5).to(dtype)

    def linear(in_features, out_features):
        return w(in_features, out_features).t().contiguous()

    def norm(*shape):
        return 1 + 0.1 * torch.randn(*shape, generator=g)

    def mxfp4_expert(rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
        codes = torch.randint(
            0, 256, (num_experts, rows, cols // 2), dtype=torch.uint8, generator=g
        )
        scales = torch.randint(
            119, 123, (num_experts, rows, cols // 32), dtype=torch.uint8, generator=g
        )
        # Span > 11 exercises SM90 exponent clamping with negligible output shift.
        scales[0, 0, 0], scales[0, 0, 1] = 123, 110
        return codes, scales

    state = {
        "tok_embeddings.weight": torch.randn(CONFIG["vocab_size"], hidden, generator=g),
        "norm.weight": norm(hidden),
        "output.weight": linear(hidden, CONFIG["vocab_size"]),
    }
    for layer in range(CONFIG["num_hidden_layers"]):
        p = f"layers.{layer}."
        state |= {
            p + "attention_norm.weight": norm(hidden),
            p + "attention.wqkv.weight": linear(hidden, qkv),
            p + "attention.wo.weight": linear(q, hidden),
            p + "attention.q_norm.weight": norm(CONFIG["head_dim"]),
            p + "attention.k_norm.weight": norm(CONFIG["head_dim"]),
            p + "post_attention_norm.weight": norm(hidden),
            p + "post_attention_residual.scale": torch.randn(hidden, generator=g),
            p + "ffn_norm.weight": norm(hidden),
            p + "post_ffn_norm.weight": norm(hidden),
            p + "post_ffn_residual.scale": torch.randn(hidden, generator=g) + 1,
        }
        if layer < CONFIG["num_dense_blocks"]:
            inner = CONFIG["first_dense_intermediate_size"]
            state[p + "feed_forward.up.weight"] = linear(hidden, inner)
            state[p + "feed_forward.down.weight"] = linear(inner, hidden)
            continue
        inner, shared = (
            CONFIG["moe_intermediate_size"],
            CONFIG["shared_intermediate_size"],
        )
        f = p + "feed_forward."
        state |= {
            f + "gate_kernel": w(hidden, num_experts).float(),
            f + "router_bias": 0.1 * torch.randn(num_experts, generator=g),
            f + "expert_output_norm.scale": norm(num_experts, hidden),
            f + "shared_up_proj": w(hidden, shared),
            f + "shared_down_proj": w(shared, hidden),
            f + "shared_expert_output_norm.scale": norm(hidden),
        }
        if mxfp4:
            up_w, up_s = mxfp4_expert(inner, hidden)
            dn_w, dn_s = mxfp4_expert(hidden, inner)
            state |= {
                f + "up_proj": up_w,
                f + "up_proj_scale": up_s,
                f + "down_proj": dn_w,
                f + "down_proj_scale": dn_s,
            }
        else:
            state |= {
                f + "up_proj": w(num_experts, hidden, inner),
                f + "down_proj": w(num_experts, inner, hidden),
            }
    cfg = (
        CONFIG | {"quantization_config": {"quant_method": "mxfp4"}} if mxfp4 else CONFIG
    )
    (path / "config.json").write_text(json.dumps(cfg))
    save_file(state, str(path / "model.safetensors"))
    return [
        torch.randint(2, CONFIG["vocab_size"], (n,), generator=g).tolist()
        for n in PROMPT_LENS
    ]


def _mega_moe_layout(model) -> tuple[bool, list[bool]]:
    """Whether the residual stream is token-sharded, and per MoE layer whether
    it runs one MegaMoE launch with the shared expert fused."""
    from vllm.models.ergo.nvidia.mega_moe import ErgoMegaMoE

    return model.model.sequence_parallel, [
        isinstance(m.feed_forward, ErgoMegaMoE)
        and m.feed_forward.experts.has_fused_shared_experts
        for m in model.model.layers[CONFIG["num_dense_blocks"] :]
    ]


def _fused_shared_dtypes(model) -> set[torch.dtype]:
    from vllm.models.ergo.nvidia.mega_moe import ErgoMegaMoE

    return {
        m.feed_forward.experts.shared_l1_weight.dtype
        for m in model.model.layers
        if isinstance(m.feed_forward, ErgoMegaMoE)
    }


def _binds_gemm_rs(model) -> list[bool]:
    """Per layer, whether attention's `wo` is bound to the GEMM-RS kernel."""
    return [layer.attention.gemm_rs is not None for layer in model.model.layers]


def _count_gemm_rs_calls(model) -> None:
    """Counts the fused `wo` launches from here on."""
    kernel = model.model.layers[0].attention.gemm_rs
    apply, kernel.calls = kernel.apply, 0

    def counted(*args):
        kernel.calls += 1
        return apply(*args)

    kernel.apply = counted


def _gemm_rs_calls(model) -> int:
    return model.model.layers[0].attention.gemm_rs.calls


def _check_fused_wo(model) -> None:
    """Every layer's fused `wo` matches `wo` + `sp_reduce_scatter` on this
    rank's rows of an 800-row step."""
    from vllm.models.common.ops.sequence_parallel import sp_reduce_scatter

    g = torch.Generator(device="cuda").manual_seed(0)
    for layer in model.model.layers:
        attn = layer.attention
        x = torch.randn(
            800,
            attn.wo.input_size_per_partition,
            generator=g,
            device="cuda",
            dtype=torch.bfloat16,
        )
        # Unit-scale outputs; the two GEMMs round their partials differently.
        torch.testing.assert_close(
            attn.gemm_rs.apply(x, attn.wo),
            sp_reduce_scatter(attn.wo(x)[0]),
            atol=2e-2,
            rtol=2e-2,
        )


def _prompt_logprobs(request_outputs) -> torch.Tensor:
    """The logprob of every prompt token after the first, over all prompts."""
    return torch.tensor(
        [
            lp[t].logprob
            for o in request_outputs
            for lp, t in zip(o.prompt_logprobs[1:], o.prompt_token_ids[1:])
        ]
    )


def _assert_close(
    expected: torch.Tensor,
    actual: torch.Tensor,
    max_gap: float = MAX_GAP,
    mean_gap: float = MEAN_GAP,
) -> None:
    gap = (actual - expected).abs()
    print(f"prompt logprob gap: mean {gap.mean():.4f}, max {gap.max():.4f}")
    assert gap.mean() <= mean_gap and gap.max() <= max_gap, gap


def _spawned(f):
    """The test in a fresh interpreter, free of earlier tests' CUDA."""
    return create_new_process_for_each_test("spawn")(f)


def _spawned_multi_gpu_test(num_gpus: int):
    def wrapper(f):
        f = _spawned(f)
        for mark in reversed(multi_gpu_marks(num_gpus=num_gpus)):
            f = mark(f)
        return f

    return wrapper


@requires_sm100_relu2_mega_moe
@pytest.mark.parametrize(
    "quantization_config,max_gap",
    [
        ({"moe": "mxfp8"}, MAX_GAP),
        # The fused shared expert quantizes its L1 output from FP32, FusedMoE's
        # MXFP8 linear from BF16: on B300 single positions reach 2.4.
        (
            {
                "targets": {
                    "*feed_forward.experts": "mxfp8",
                    "*shared_expert.*": "mxfp8",
                }
            },
            3.0,
        ),
    ],
    ids=["bf16_shared", "mxfp8_shared"],
)
@pytest.mark.parametrize(
    "tp_size", [1, pytest.param(2, marks=multi_gpu_marks(num_gpus=2))]
)
@_spawned
def test_mega_moe_matches_deep_gemm_experts(
    vllm_runner, tmp_path: Path, monkeypatch, tp_size, quantization_config, max_gap
):
    """MegaMoE with the fused BF16 or online MXFP8 shared expert, and under TP
    the token-sharded residual stream, scores prompts like DeepGEMM FusedMoE on
    the same MXFP8 experts."""
    # `apply_model` sends a function to the workers.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    prompts = [TokensPrompt(prompt_token_ids=p) for p in _write_checkpoint(tmp_path)]
    outputs = {}
    for backend in ("deep_gemm", "deep_gemm_mega_moe"):
        with vllm_runner(
            str(tmp_path),
            tensor_parallel_size=tp_size,
            enable_expert_parallel=True,
            moe_backend=backend,
            **(ENGINE_ARGS | {"quantization_config": quantization_config}),
        ) as llm:
            mega_moe = backend == "deep_gemm_mega_moe"
            expected = (mega_moe and tp_size > 1, [mega_moe] * 3)
            layouts = llm.llm.apply_model(_mega_moe_layout)
            assert all(layout == expected for layout in layouts), layouts
            if mega_moe:
                shared = "targets" in quantization_config
                dtype = torch.float8_e4m3fn if shared else torch.bfloat16
                dtypes = llm.llm.apply_model(_fused_shared_dtypes)
                assert all(d == {dtype} for d in dtypes), dtypes
            outputs[backend] = _prompt_logprobs(
                llm.llm.generate(prompts, SAMPLING_PARAMS)
            )
    _assert_close(outputs["deep_gemm"], outputs["deep_gemm_mega_moe"], max_gap)


@requires_sm100_relu2_mega_moe
@_spawned_multi_gpu_test(num_gpus=2)
def test_gemm_rs_fuses_wo(vllm_runner, tmp_path: Path, monkeypatch):
    """Under TP with `VLLM_ENABLE_GEMM_RS=1`, attention's `wo` runs fused with
    the reduce-scatter on steps of at least 768 rows and matches the unfused
    projection."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    # In-process engine core: all prompts are queued before the first step.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_ENABLE_GEMM_RS", "1")
    _write_checkpoint(tmp_path)
    g = torch.Generator().manual_seed(1)
    # Prefilled together: one step of 800 rows.
    prompts = [
        TokensPrompt(
            prompt_token_ids=torch.randint(
                2, CONFIG["vocab_size"], (100,), generator=g
            ).tolist()
        )
        for _ in range(8)
    ]
    with vllm_runner(
        str(tmp_path),
        tensor_parallel_size=2,
        enable_expert_parallel=True,
        moe_backend="deep_gemm_mega_moe",
        **ENGINE_ARGS,
    ) as llm:
        bound = llm.llm.apply_model(_binds_gemm_rs)
        assert bound == [[True] * CONFIG["num_hidden_layers"]] * 2, bound
        llm.llm.apply_model(_count_gemm_rs_calls)
        llm.llm.generate(prompts, SAMPLING_PARAMS)
        # Every layer of the one prefill step, on both ranks.
        calls = llm.llm.apply_model(_gemm_rs_calls)
        assert calls == [CONFIG["num_hidden_layers"]] * 2, calls
        llm.llm.apply_model(_check_fused_wo)


def _dp_prompt_logprobs(
    model: str, prompts: list[list[int]], backend: str
) -> torch.Tensor:
    """DP2 x TP2 (EP4) with EPLB replicas; prompts sent together, so DP ranks
    may idle."""

    async def run() -> torch.Tensor:
        engine = AsyncLLM.from_engine_args(
            AsyncEngineArgs(
                model=model,
                data_parallel_size=2,
                data_parallel_backend="mp",
                tensor_parallel_size=2,
                enable_expert_parallel=True,
                all2all_backend="allgather_reducescatter",
                enable_eplb=True,
                # 12 physical experts over 4 EP ranks, so ranks hold replicas.
                eplb_config={"num_redundant_experts": 4, "communicator": "torch_gloo"},
                moe_backend=backend,
                **ENGINE_ARGS,
            )
        )
        try:
            # The workers of the first DP rank.
            layouts = await engine.collective_rpc(
                "apply_model", args=(_mega_moe_layout,)
            )
            mega_moe = backend == "deep_gemm_mega_moe"
            expected = (mega_moe, [mega_moe] * 3)
            assert all(layout == expected for layout in layouts), layouts

            async def one(i: int, prompt: list[int]):
                # FINAL_ONLY: one output per request.
                (output,) = [
                    o
                    async for o in engine.generate(
                        request_id=str(i),
                        prompt=TokensPrompt(prompt_token_ids=prompt),
                        sampling_params=SAMPLING_PARAMS,
                    )
                ]
                return output

            return _prompt_logprobs(
                await asyncio.gather(*(one(i, p) for i, p in enumerate(prompts)))
            )
        finally:
            engine.shutdown()

    return asyncio.run(run())


@requires_sm100_relu2_mega_moe
@_spawned_multi_gpu_test(num_gpus=4)
def test_mega_moe_dp_tp_eplb_matches_deep_gemm_experts(tmp_path: Path, monkeypatch):
    """DP2 x TP2 EP4 with EPLB replicas and idle DP ranks: MegaMoE with the
    token-sharded residual scores prompts like DeepGEMM FusedMoE."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    prompts = _write_checkpoint(tmp_path)
    _assert_close(
        *(
            _dp_prompt_logprobs(str(tmp_path), prompts, backend)
            for backend in ("deep_gemm", "deep_gemm_mega_moe")
        )
    )


def _sm90_mega_moe_layout(model) -> tuple[bool, list[bool]]:
    """Whether the residual stream is token-sharded, and per MoE layer whether
    it runs `ErgoMegaMoE` with an unfused TP-sharded shared expert."""
    from vllm.models.ergo.nvidia.mega_moe import ErgoMegaMoE

    return model.model.sequence_parallel, [
        isinstance(m.feed_forward, ErgoMegaMoE)
        and not m.feed_forward.experts.has_fused_shared_experts
        and m.feed_forward.shared_expert is not None
        for m in model.model.layers[CONFIG["num_dense_blocks"] :]
    ]


@requires_sm90_relu2_mega_moe
@pytest.mark.parametrize(
    "tp_size", [1, pytest.param(2, marks=multi_gpu_marks(num_gpus=2))]
)
@_spawned
def test_sm90_mxfp4_mega_moe_matches_reference(
    vllm_runner, tmp_path: Path, monkeypatch, tp_size
):
    """SM90 MXFP4 Ergo on MegaMoE with CUDA graphs, nondivisible prompts, and
    replicated T < TP single-request decode matches Humming FusedMoE."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    prompts = [
        TokensPrompt(prompt_token_ids=p)
        for p in _write_checkpoint(tmp_path, mxfp4=True)
    ]
    base_args = {
        k: v
        for k, v in ENGINE_ARGS.items()
        if k not in ("quantization", "quantization_config")
    }
    decode_tokens = [7, 13]
    decode_params = SamplingParams(
        max_tokens=len(decode_tokens),
        logprobs=0,
        trace_decode_token_ids=decode_tokens,
        detokenize=False,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )
    outputs = {}
    decodes = {}
    for backend in ("humming", "deep_gemm_mega_moe"):
        with vllm_runner(
            str(tmp_path),
            tensor_parallel_size=tp_size,
            enable_expert_parallel=True,
            moe_backend=backend,
            enable_trace_replay=True,
            # Capture size 1 so a T=1 decode replays its graph (and stays
            # replicated when tp_size=2) instead of padding up to 4.
            compilation_config={
                "prefill_cudagraph_capture_token_sizes": [1, 4],
                "decode_cudagraph_capture_request_sizes": [1, 4],
            },
            **base_args,
        ) as llm:
            mega_moe = backend == "deep_gemm_mega_moe"
            expected = (mega_moe and tp_size > 1, [mega_moe] * 3)
            layouts = llm.llm.apply_model(_sm90_mega_moe_layout)
            assert all(layout == expected for layout in layouts), layouts
            outputs[backend] = _prompt_logprobs(
                llm.llm.generate(prompts, SAMPLING_PARAMS)
            )
            dec = llm.llm.generate([prompts[0]], decode_params)[0].outputs[0]
            assert dec.logprobs is not None
            decodes[backend] = torch.tensor(
                [dec.logprobs[i][tok].logprob for i, tok in enumerate(decode_tokens)]
            )
    # W4A8 MegaMoE vs W4A16 Humming rounds activations differently and clamps
    # out-of-span rows, slightly widening the prompt mean gap under TP=2.
    _assert_close(
        outputs["humming"], outputs["deep_gemm_mega_moe"], max_gap=2.0, mean_gap=0.15
    )
    decode_gap = (decodes["deep_gemm_mega_moe"] - decodes["humming"]).abs()
    print(f"T=1 decode logprob gap: {decode_gap.tolist()}")
    assert decode_gap.max() <= MAX_GAP, decode_gap
