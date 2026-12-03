# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo through `LLM` on a tiny random checkpoint in the released layout (one
tensor per file, BF16 experts as `[first:end]` slabs, MXFP4 experts whole),
against a plain torch forward of the same weights."""

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from vllm import SamplingParams
from vllm.inputs import TokensPrompt
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
    dequantize_mxfp4_e8m0,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quant_dequant,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Ergo needs a GPU"
)

ROCM_AITER_W4A16 = False
if current_platform.is_rocm():
    from vllm.platforms.rocm import on_gfx942, on_gfx950

    ROCM_AITER_W4A16 = on_gfx942() or on_gfx950()

CONFIG = {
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
    "moe_intermediate_size": 128,
    "shared_intermediate_size": 192,
    "first_dense_intermediate_size": 384,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "num_dense_blocks": 1,
    "moe_routing_method": "sigmoid_topk",
    "moe_load_balance_strategy": "deepseek",
    "moe_expert_output_rms_norm": True,
    "moe_routed_scaling_factor": 2.0,
}
EXPERT_SLAB = 4


def _random_state(config: dict) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    hidden, heads, kv_heads, head_dim = (
        config["hidden_size"],
        config["num_attention_heads"],
        config["num_key_value_heads"],
        config["head_dim"],
    )
    num_experts = config["num_experts"]

    def w(*shape, std=None, dtype=torch.bfloat16):
        std = std if std is not None else shape[-2] ** -0.5 if len(shape) > 1 else 1
        return (torch.randn(*shape, generator=g) * std).to(dtype)

    def linear(in_features, out_features):
        return w(in_features, out_features).t().contiguous()

    def norm(*shape):
        return 1 + 0.1 * torch.randn(*shape, generator=g)

    state = {
        "tok_embeddings.weight": w(
            config["vocab_size"], hidden, std=1.0, dtype=torch.float32
        ),
        "norm.weight": norm(hidden),
        "output.weight": linear(hidden, config["vocab_size"]),
    }
    for layer in range(config["num_hidden_layers"]):
        p = f"layers.{layer}."
        state |= {
            p + "attention_norm.weight": norm(hidden),
            # Linear weights are [out, in], drawn as [in, out] for the std.
            p + "attention.wqkv.weight": linear(
                hidden, (heads + 2 * kv_heads) * head_dim
            ),
            p + "attention.wo.weight": linear(heads * head_dim, hidden),
            p + "attention.q_norm.weight": norm(head_dim),
            p + "attention.k_norm.weight": norm(head_dim),
            p + "post_attention_norm.weight": norm(hidden),
            p + "post_attention_residual.scale": torch.randn(hidden, generator=g),
            p + "ffn_norm.weight": norm(hidden),
            p + "post_ffn_norm.weight": norm(hidden),
            p + "post_ffn_residual.scale": torch.randn(hidden, generator=g) + 1,
        }
        if layer < config["num_dense_blocks"]:
            inner = config["first_dense_intermediate_size"]
            state[p + "feed_forward.up.weight"] = linear(hidden, inner)
            state[p + "feed_forward.down.weight"] = linear(inner, hidden)
            continue
        inner, shared = (
            config["moe_intermediate_size"],
            config["shared_intermediate_size"],
        )
        state |= {
            # bf16-representable, as the trainer rounds the router weights.
            p + "feed_forward.gate_kernel": w(hidden, num_experts).float(),
            p + "feed_forward.router_bias": 0.1 * torch.randn(num_experts, generator=g),
            p + "feed_forward.up_proj": w(num_experts, hidden, inner),
            p + "feed_forward.down_proj": w(num_experts, inner, hidden),
            p + "feed_forward.expert_output_norm.scale": norm(num_experts, hidden),
            p + "feed_forward.shared_up_proj": w(hidden, shared),
            p + "feed_forward.shared_down_proj": w(shared, hidden),
            p + "feed_forward.shared_expert_output_norm.scale": norm(hidden),
        }
    return state


def _write_checkpoint(path: Path, config: dict, state: dict) -> None:
    (path / "config.json").write_text(json.dumps(config))
    files = []
    for name, tensor in state.items():
        if (
            name.endswith(("up_proj", "down_proj"))
            and "shared" not in name
            and tensor.dtype != torch.uint8
        ):
            files += [
                (f"{name}[{i}:{i + EXPERT_SLAB}]", tensor[i : i + EXPERT_SLAB])
                for i in range(0, tensor.shape[0], EXPERT_SLAB)
            ]
        else:
            files.append((name, tensor))
    for i, (name, tensor) in enumerate(files):
        save_file(
            {name: tensor.contiguous()},
            str(path / f"model-{i + 1:05d}-of-{len(files):05d}.safetensors"),
        )


def _rms_norm(x, weight, eps):
    return F.rms_norm(x.float(), (x.shape[-1],), weight.float(), eps)


def _relu2(x):
    return F.relu(x.float()).square().to(x.dtype)


def _mxfp4_experts(config: dict, state: dict) -> tuple[dict, dict]:
    """Random MXFP4 routed experts: the checkpoint state, with `[E, out, in // 2]`
    codes and `[E, out, in // 32]` UE8M0 scales, and the reference state, with
    the dequantized `[E, in, out]` experts."""
    g = torch.Generator().manual_seed(2)
    checkpoint, reference = dict(state), dict(state)
    for name, weight in state.items():
        if not name.endswith(("feed_forward.up_proj", "feed_forward.down_proj")):
            continue
        num_experts, in_features, out_features = weight.shape
        codes = torch.randint(
            256, (num_experts, out_features, in_features // 2), generator=g
        ).to(torch.uint8)
        # 2^-5 to 2^-3 per block: E2M1 magnitudes up to 6 give unit-scale outputs.
        scales = torch.randint(
            122, 125, (num_experts, out_features, in_features // 32), generator=g
        ).to(torch.uint8)
        checkpoint[name], checkpoint[name + "_scale"] = codes, scales
        reference[name] = dequantize_mxfp4_e8m0(
            codes, scales, torch.bfloat16
        ).transpose(1, 2)
    return checkpoint, reference


def _reference_logprobs(
    config: dict, state: dict, ids: list[int], mxfp8_activations: bool = False
) -> tuple[torch.Tensor, int]:
    """Torch log-probabilities of `ids[1:]`, and the first position whose MoE
    top-k is a near tie (bf16 rounding may flip it and all later tokens).
    `mxfp8_activations` rounds both routed-expert GEMM inputs to MXFP8."""
    round_act = mxfp8_e4m3_quant_dequant if mxfp8_activations else lambda x: x
    s = {k: v.cuda() for k, v in state.items()}
    eps, bf16 = config["rms_norm_eps"], torch.bfloat16
    heads, kv_heads, head_dim = (
        config["num_attention_heads"],
        config["num_key_value_heads"],
        config["head_dim"],
    )
    n = len(ids)
    pos = torch.arange(n, device="cuda")
    inv_freq = 1.0 / config["rope_theta"] ** (
        torch.arange(0, head_dim, 2, device="cuda").float() / head_dim
    )
    angles = pos[:, None].float() * inv_freq
    cos, sin = angles.cos(), angles.sin()

    def rope(x):  # interleaved pairs
        x1, x2 = x.float()[..., 0::2], x.float()[..., 1::2]
        c, si = cos[:, None], sin[:, None]
        rotated = torch.stack((x1 * c - x2 * si, x1 * si + x2 * c), -1)
        return rotated.flatten(-2).to(x.dtype)

    def residual(branch, res, scale):
        sig = torch.sigmoid(scale)
        res_coeff = torch.where(
            scale < 1,
            torch.sqrt(1 - sig * sig),
            sig * torch.sqrt(2 * torch.exp(-scale) + torch.exp(-2 * scale)),
        )
        return sig * branch + res_coeff * res

    first_near_tie = n
    h = s["tok_embeddings.weight"][torch.tensor(ids, device="cuda")].float()
    for layer in range(config["num_hidden_layers"]):
        p = lambda name, layer=layer: s[f"layers.{layer}.{name}"]  # noqa: E731
        is_local = (layer + 1) % config["global_attention_every_n_layers"] != 0

        x = _rms_norm(h, p("attention_norm.weight"), eps).to(bf16)
        q, k, v = F.linear(x, p("attention.wqkv.weight")).split(
            [heads * head_dim, kv_heads * head_dim, kv_heads * head_dim], -1
        )
        q = _rms_norm(q.view(n, heads, -1), p("attention.q_norm.weight"), eps)
        k = _rms_norm(k.view(n, kv_heads, -1), p("attention.k_norm.weight"), eps)
        q, k, v = q.to(bf16), k.to(bf16), v.view(n, kv_heads, head_dim)
        if is_local:
            q, k = rope(q), rope(k)
        rows, cols = pos[:, None], pos[None, :]
        allowed = cols <= rows
        if is_local:
            allowed &= cols > rows - config["local_attention_window"]
        k = k.repeat_interleave(heads // kv_heads, 1)
        v = v.repeat_interleave(heads // kv_heads, 1)
        attn = F.scaled_dot_product_attention(
            q.transpose(0, 1).float(),
            k.transpose(0, 1).float(),
            v.transpose(0, 1).float(),
            attn_mask=allowed,
            scale=head_dim**-0.5,
        )
        attn = F.linear(
            attn.transpose(0, 1).reshape(n, -1).to(bf16), p("attention.wo.weight")
        )
        h = residual(
            _rms_norm(attn, p("post_attention_norm.weight"), eps),
            h,
            p("post_attention_residual.scale"),
        )

        x = _rms_norm(h, p("ffn_norm.weight"), eps).to(bf16)
        if layer < config["num_dense_blocks"]:
            ffn = F.linear(
                _relu2(F.linear(x, p("feed_forward.up.weight"))),
                p("feed_forward.down.weight"),
            )
        else:
            scores = torch.sigmoid(x.float() @ p("feed_forward.gate_kernel"))
            biased = scores + p("feed_forward.router_bias")
            top_k = config["num_experts_per_tok"]
            ranked = biased.sort(-1, descending=True).values
            near_tie = (ranked[:, top_k - 1] - ranked[:, top_k] < 2e-3).nonzero()
            if len(near_tie):
                first_near_tie = min(first_near_tie, near_tie[0, 0].item())
            topk = torch.topk(biased, top_k, -1).indices
            weights = scores.gather(1, topk)
            weights = (
                weights
                / weights.sum(-1, keepdim=True)
                * config["moe_routed_scaling_factor"]
            )
            routed = torch.zeros(n, x.shape[1], device="cuda")
            for t in range(n):
                for slot, e in enumerate(topk[t].tolist()):
                    y = (
                        round_act(
                            _relu2(
                                round_act(x[t : t + 1]) @ p("feed_forward.up_proj")[e]
                            )
                        )
                        @ p("feed_forward.down_proj")[e]
                    )
                    y = _rms_norm(
                        y, p("feed_forward.expert_output_norm.scale")[e], eps
                    ).to(bf16)
                    routed[t] += weights[t, slot] * y[0].float()
            shared = _relu2(x @ p("feed_forward.shared_up_proj")) @ p(
                "feed_forward.shared_down_proj"
            )
            shared = _rms_norm(
                shared, p("feed_forward.shared_expert_output_norm.scale"), eps
            ).to(bf16)
            ffn = (routed.to(bf16).float() + shared.float()).to(bf16)
        h = residual(
            _rms_norm(ffn, p("post_ffn_norm.weight"), eps),
            h,
            p("post_ffn_residual.scale"),
        )

    hidden = _rms_norm(h, s["norm.weight"], eps).to(bf16)
    logits = hidden.float() @ s["output.weight"].float().t()
    logprobs = logits.log_softmax(-1)
    target = torch.tensor(ids[1:], device="cuda")[:, None]
    return logprobs[:-1].gather(1, target)[:, 0].cpu(), first_near_tie


def _moe_experts_classes(model: torch.nn.Module) -> set[str]:
    return {
        type(moe.routed_experts.quant_method.moe_kernel.fused_experts).__name__
        for moe in model.moe_layers
    }


def _assert_prompt_logprobs_match(
    vllm_runner,
    path: Path,
    reference_state: dict,
    experts: str,
    mxfp8_activations: bool = False,
    **llm_kwargs,
) -> None:
    g = torch.Generator().manual_seed(1)
    prompts = [
        torch.randint(2, CONFIG["vocab_size"], (n,), generator=g).tolist()
        for n in (5, 33, 70)
    ]

    with vllm_runner(
        str(path),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        max_model_len=128,
        enable_prefix_caching=False,
        **llm_kwargs,
    ) as llm:
        assert llm.llm.apply_model(_moe_experts_classes) == [{experts}]
        outputs = llm.llm.generate(
            [TokensPrompt(prompt_token_ids=p) for p in prompts],
            SamplingParams(max_tokens=1, prompt_logprobs=0, detokenize=False),
        )

    errors = []
    for prompt, output in zip(prompts, outputs):
        actual = torch.tensor(
            [lp[t].logprob for lp, t in zip(output.prompt_logprobs[1:], prompt[1:])]
        )
        expected, first_near_tie = _reference_logprobs(
            CONFIG, reference_state, prompt, mxfp8_activations
        )
        # Position i predicts token i + 1 from tokens up to i.
        errors.append((actual - expected)[:first_near_tie].abs())
    errors = torch.cat(errors)
    # Near ties must not hide most of the prompts.
    assert len(errors) > sum(len(p) - 1 for p in prompts) // 2
    # bf16 activations: the kernels round where the reference does but
    # accumulate in a different order. Semantic errors are of order 1.
    if not mxfp8_activations:
        torch.testing.assert_close(errors, torch.zeros_like(errors), atol=5e-2, rtol=0)
    else:
        # An accumulation-order ulp can flip an MXFP8 rounding step (2^-4), and
        # the flips compound over the layers, so bound the typical position
        # (~0.04 on MI300X); the rounding itself is checked per layer in
        # tests/kernels/moe/test_ocp_mx_moe.py.
        assert errors.median() < 0.1, errors


# Compiled: the Ergo custom ops (fused q/k norm + RoPE, residual norm) inside
# the torch.compile graph with CUDA graphs.
@pytest.mark.parametrize("enforce_eager", [True, False])
def test_prompt_logprobs_match_torch_reference(
    vllm_runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enforce_eager: bool
):
    """Windowed RoPE, NoPE global, dense ReLU² and per-expert-normalized MoE
    layers, loaded from expert slabs, match a torch forward."""
    # apply_model ships a function to the engine.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    state = _random_state(CONFIG)
    _write_checkpoint(tmp_path, CONFIG, state)
    _assert_prompt_logprobs_match(
        vllm_runner,
        tmp_path,
        state,
        "TritonExperts",
        enforce_eager=enforce_eager,
        # The BF16 experts that run the per-expert-norm hook.
        moe_backend="triton",
    )


@pytest.mark.skipif(
    not ROCM_AITER_W4A16, reason="aiter W4A16 experts are gfx942/gfx950-only"
)
@pytest.mark.parametrize("enforce_eager", [True, False])
def test_mxfp4_prompt_logprobs_match_torch_reference(
    vllm_runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enforce_eager: bool
):
    """The released MXFP4 layout through the backend ROCm selects for it, the
    aiter W4A16 experts with MXFP8-rounded activations, matches a torch forward
    of the dequantized experts."""
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    checkpoint, reference = _mxfp4_experts(CONFIG, _random_state(CONFIG))
    config = CONFIG | {"quantization_config": {"quant_method": "mxfp4"}}
    _write_checkpoint(tmp_path, config, checkpoint)
    _assert_prompt_logprobs_match(
        vllm_runner,
        tmp_path,
        reference,
        "AiterW4A16Experts",
        mxfp8_activations=True,
        enforce_eager=enforce_eager,
    )
