# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DNeo drafter: feature encoder, causal head and speculators config translation."""

from types import SimpleNamespace

import pytest
import torch

from tests.v1.spec_decode.utils import mock_draft_configs
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.models.qwen3_dneo import DNeoCausalHead, DNeoFeatureEncoder
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.speculators.algos import update_dneo
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.gpu.spec_decode.dneo import config as dneo_config_module
from vllm.v1.worker.gpu.spec_decode.dneo.config import DNeoSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dneo.speculator import DNeoSpeculator


def _speculators_config(**overrides) -> dict:
    config = {
        "speculators_model_type": "dneo",
        "aux_hidden_state_layer_ids": [0, 17, 21, 24, 28, 31, 35],
        "block_size": 16,
        "mask_token_id": 151669,
        "draft_vocab_size": 151936,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "causal_head_rank": 256,
        "causal_head_folded_rank": 128,
        "feature_encoder": "mofa",
        "shared_feature_encoder": True,
        "feature_source": "attention_input",
        "prefix_only_attention": True,
        "rejection_memory": True,
        "sample_from_anchor": False,
    }
    config.update(overrides)
    return config


def test_feature_encoder_normalizes_each_layer_then_mixes():
    torch.manual_seed(0)
    layers, hidden, eps = 3, 8, 1e-6
    encoder = DNeoFeatureEncoder(layers, hidden, eps, params_dtype=torch.float32)
    with torch.no_grad():
        encoder.layer_logits.normal_()
        encoder.input_norm_weight.normal_()
    x = torch.randn(5, layers, hidden) * 40.0  # residual-stream scale
    normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    normed = normed * encoder.input_norm_weight
    want = (encoder.layer_logits.softmax(-1)[None, :, None] * normed).sum(1)
    torch.testing.assert_close(encoder(x.view(5, layers * hidden)), want)
    assert encoder.input_size == layers * hidden


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="requires a GPU")
def test_causal_head_step_logits(dist_init):
    torch.manual_seed(0)
    vocab, hidden, rank, folded, block = 64, 16, 8, 6, 4
    device = current_platform.device_type
    head = DNeoCausalHead(
        vocab_size=vocab,
        draft_vocab_size=vocab,
        hidden_size=hidden,
        rank=rank,
        folded_rank=folded,
        block_size=block,
        params_dtype=torch.float32,
    ).to(device)
    with torch.no_grad():
        for p in head.parameters():
            p.normal_()
    processor = LogitsProcessor(vocab)
    prev = torch.tensor([3, 7], device=device)
    base = torch.randn(2, vocab, device=device)
    hidden_states = torch.randn(2, hidden, device=device)
    projected = head.hidden_projection(hidden_states)
    slot = 2
    a, b = head.markov_scale[slot], head.context_scale[slot]
    latent = a * head.markov_w1.weight[prev] + b * (
        (head.predecessor_codebook.weight[prev] * projected)
        @ head.latent_projection.weight.T
    )
    want = (a + b) * base + latent @ head.markov_w2.weight.T
    got = head.step_logits(base, projected, prev, slot, processor)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


def test_update_dneo_translates_a_speculators_config():
    hf: dict = {}
    update_dneo(_speculators_config(), hf)
    assert hf["architectures"] == ["DNeoDraftModel"]
    # the layer ids are the target's attention inputs, used as is
    assert hf["eagle_aux_hidden_state_layer_ids"] == [0, 17, 21, 24, 28, 31, 35]
    assert hf["dflash_config"]["causal"] is False
    assert hf["dflash_config"]["conv_kernel_size"] == 2
    assert hf["dflash_config"]["sample_from_anchor"] is False
    assert hf["dneo_config"] == {
        "prefix_only_attention": True,
        "rejection_memory": True,
        "causal_head_rank": 256,
        "causal_head_folded_rank": 128,
    }
    assert hf["block_size"] == 16


@pytest.mark.parametrize(
    "overrides",
    [
        {"feature_encoder": "diagonal"},
        {"shared_feature_encoder": False},
        {"feature_source": "residual"},
        {"causal_head_rank": 0},
    ],
)
def test_update_dneo_rejects_unsupported_variants(overrides):
    with pytest.raises(ValueError):
        update_dneo(_speculators_config(**overrides), {})


@pytest.mark.parametrize(
    ("requested", "expected"), [(None, 15), (7, 7), (16, ValueError)]
)
def test_num_speculative_tokens_at_most_the_block_minus_the_anchor(requested, expected):
    hf_config = SimpleNamespace(
        block_size=16, dflash_config={"sample_from_anchor": False}
    )
    spec = SimpleNamespace(
        draft_model_config=SimpleNamespace(hf_config=hf_config),
        num_speculative_tokens=requested,
    )
    if expected is ValueError:
        with pytest.raises(ValueError):
            DNeoSpeculatorConfig.resolve_num_speculative_tokens(spec)
        return
    DNeoSpeculatorConfig.resolve_num_speculative_tokens(spec)
    assert spec.num_speculative_tokens == expected


ROCM_ATTN = AttentionBackendEnum.ROCM_ATTN
TRITON_ATTN = AttentionBackendEnum.TRITON_ATTN


@pytest.mark.parametrize(
    ("prefix_only", "requested", "expected"),
    [
        (True, None, TRITON_ATTN),
        (True, ROCM_ATTN, TRITON_ATTN),
        (False, None, None),
        (False, ROCM_ATTN, ROCM_ATTN),
    ],
)
def test_rocm_draft_backend_is_triton_only_under_prefix_only_attention(
    monkeypatch, prefix_only, requested, expected
):
    monkeypatch.setattr(
        dneo_config_module, "current_platform", SimpleNamespace(is_rocm=lambda: True)
    )
    hf_config = SimpleNamespace(dneo_config={"prefix_only_attention": prefix_only})
    spec = SimpleNamespace(
        draft_model_config=SimpleNamespace(hf_config=hf_config),
        attention_backend=requested,
    )
    DNeoSpeculatorConfig.apply_options(spec)
    assert spec.attention_backend == expected


@pytest.mark.parametrize("sample_from_anchor", [False, True])
def test_speculator_chains_drafts_through_the_head_slots(
    monkeypatch, sample_from_anchor
):
    vocab, steps = 50, 3
    slots = []

    def head_step_logits(base_logits, projected, prev_token_ids, slot):
        slots.append(slot)
        # the drafted token is the previous one plus the slot
        return torch.nn.functional.one_hot((prev_token_ids + slot) % vocab, vocab)

    speculator = object.__new__(DNeoSpeculator)
    speculator.sample_from_anchor = sample_from_anchor
    speculator.model = SimpleNamespace(
        project_head_hidden=lambda hidden: hidden,
        head_step_logits=head_step_logits,
    )
    monkeypatch.setattr(
        speculator, "_sample_logits", lambda logits, *_: logits.argmax(-1)
    )
    prev = torch.tensor([3, 7, 11])
    prev_indices = torch.tensor([2, 0])
    out = torch.zeros(2, steps, dtype=torch.long)
    unused = torch.zeros(2, steps, dtype=torch.long)
    speculator._sample_markov_chain(
        torch.zeros(2, steps, vocab),
        torch.zeros(2 * steps, 4),
        prev,
        unused,
        unused,
        out,
        prev_indices=prev_indices,
    )

    first = 0 if sample_from_anchor else 1
    assert slots == [first, first + 1, first + 2]
    want = prev[prev_indices, None] + torch.tensor(slots).cumsum(0)
    torch.testing.assert_close(out, want)


@pytest.mark.skip_global_cleanup
def test_reduced_vocab_checkpoint_loads_and_drafts(monkeypatch, tmp_path):
    """A speculators DNeo checkpoint with a draft vocabulary smaller than the
    target's: every tensor loads, and greedy drafting matches a reference built
    from the checkpoint."""
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.models.qwen3_dneo import DNeoQwen3ForCausalLM

    hidden, heads, kv_heads, head_dim, ffn, rank, taps = 64, 4, 2, 16, 128, 8, 2
    vocab, draft_vocab, block = 100, 40, 4
    pre_trained_config: dict = {}
    update_dneo(
        _speculators_config(
            aux_hidden_state_layer_ids=[0, 1],
            block_size=block,
            mask_token_id=99,
            draft_vocab_size=draft_vocab,
            conv_group_size=16,
            causal_head_rank=rank,
            causal_head_folded_rank=rank,
        ),
        pre_trained_config,
    )
    hf_config = SimpleNamespace(
        **pre_trained_config,
        vocab_size=vocab,
        hidden_size=hidden,
        num_hidden_layers=1,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        max_position_embeddings=2048,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        intermediate_size=ffn,
        hidden_act="silu",
    )
    current_config, vllm_config = mock_draft_configs(
        monkeypatch, hf_config, speculator_config_cls=DNeoSpeculatorConfig
    )
    # a checkpoint directory without a mask_embedding.pt
    draft_model_config = vllm_config.speculative_config.draft_model_config
    draft_model_config.model, draft_model_config.revision = str(tmp_path), None
    with set_current_vllm_config(current_config):
        model = DNeoQwen3ForCausalLM(vllm_config=vllm_config)

    # names and shapes as speculators saves them
    groups = hidden // 16
    shapes = {
        "fc.layer_logits": (2,),
        "fc.input_norm_weight": (2, hidden),
        "norm.weight": (hidden,),
        "lm_head.weight": (draft_vocab, hidden),
        "causal_head.markov_w1.weight": (vocab, rank),
        "causal_head.predecessor_codebook.weight": (vocab, rank),
        "causal_head.hidden_projection.weight": (rank, hidden),
        "causal_head.latent_projection.weight": (rank, rank),
        "causal_head.markov_w2.weight": (draft_vocab, rank),
        "causal_head.markov_scale": (block,),
        "causal_head.context_scale": (block,),
        "layers.0.input_layernorm.weight": (hidden,),
        "layers.0.post_attention_layernorm.weight": (hidden,),
        "layers.0.self_attn.q_proj.weight": (heads * head_dim, hidden),
        "layers.0.self_attn.k_proj.weight": (kv_heads * head_dim, hidden),
        "layers.0.self_attn.v_proj.weight": (kv_heads * head_dim, hidden),
        "layers.0.self_attn.o_proj.weight": (hidden, heads * head_dim),
        "layers.0.self_attn.q_norm.weight": (head_dim,),
        "layers.0.self_attn.k_norm.weight": (head_dim,),
        "layers.0.mlp.gate_proj.weight": (ffn, hidden),
        "layers.0.mlp.up_proj.weight": (ffn, hidden),
        "layers.0.mlp.down_proj.weight": (hidden, ffn),
    }
    for conv in ("attention_conv", "mlp_conv"):
        shapes[f"layers.0.{conv}.base_kernel"] = (2, taps, hidden)
        shapes[f"layers.0.{conv}.kernel_projection.weight"] = (
            2 * taps * groups,
            hidden,
        )
    torch.manual_seed(0)
    ckpt = {name: torch.randn(shape) for name, shape in shapes.items()}
    target_ids = 2 * torch.arange(draft_vocab) + 1  # draft id i is target id 2i+1
    ckpt["d2t"] = target_ids - torch.arange(draft_vocab)
    ckpt["t2d"] = torch.zeros(vocab, dtype=torch.bool).index_fill(0, target_ids, True)

    model.load_weights(iter(ckpt.items()))
    want = {f"model.{name}": tensor for name, tensor in ckpt.items()}
    want["lm_head.weight"] = want.pop("model.lm_head.weight")
    want["draft_id_to_target_id"] = want.pop("model.d2t")
    del want["model.t2d"]
    fused = {"self_attn.qkv_proj": ("q", "k", "v"), "mlp.gate_up_proj": ("gate", "up")}
    for packed, parts in fused.items():
        module = packed.split(".")[0]
        want[f"model.layers.0.{packed}.weight"] = torch.cat(
            [want.pop(f"model.layers.0.{module}.{p}_proj.weight") for p in parts]
        )
    params = dict(model.named_parameters())
    # the target's embeddings, and DFlash's unused mask embedding override
    not_loaded = {"model.embed_tokens.weight", "model.mask_embedding"}
    assert set(params) == set(want) | not_loaded
    for name, tensor in want.items():
        # vocabulary rows are padded to a multiple of 64
        torch.testing.assert_close(params[name].data[: tensor.shape[0]], tensor)

    speculator = object.__new__(DNeoSpeculator)
    speculator.sample_from_anchor = False
    speculator.model = model
    monkeypatch.setattr(
        speculator,
        "_sample_logits",
        lambda logits, *_: model.map_draft_to_target(logits.argmax(-1)),
    )
    rows, steps = 3, block - 1
    hidden_states = torch.randn(rows * steps, hidden)
    anchors = torch.tensor([5, 17, 42])
    out = torch.zeros(rows, steps, dtype=torch.long)
    unused = torch.zeros(rows, steps, dtype=torch.long)
    speculator._sample_markov_chain(
        model.compute_draft_logits(hidden_states).view(rows, steps, -1),
        hidden_states,
        anchors,
        unused,
        unused,
        out,
    )

    h = hidden_states.view(rows, steps, hidden)
    prev, drafts = anchors, []
    for i in range(steps):
        slot, x = i + 1, h[:, i]
        a = ckpt["causal_head.markov_scale"][slot]
        b = ckpt["causal_head.context_scale"][slot]
        interaction = ckpt["causal_head.predecessor_codebook.weight"][prev] * (
            x @ ckpt["causal_head.hidden_projection.weight"].T
        )
        latent = a * ckpt["causal_head.markov_w1.weight"][prev] + b * (
            interaction @ ckpt["causal_head.latent_projection.weight"].T
        )
        logits = (a + b) * (x @ ckpt["lm_head.weight"].T) + (
            latent @ ckpt["causal_head.markov_w2.weight"].T
        )
        prev = target_ids[logits.argmax(-1)]
        drafts.append(prev)
    torch.testing.assert_close(out, torch.stack(drafts, 1))
