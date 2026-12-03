# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import safetensors.torch
import torch

from vllm.config import (
    ModelConfig,
    SpeculativeConfig,
    VllmConfig,
    get_current_vllm_config,
    set_current_vllm_config,
)
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
    FusedTopKBiasRouter,
)
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.fusion.quant_activation import get_input_quant_key
from vllm.model_executor.layers.linear import (
    QKVParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptFp8Config,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8StaticTensorSym,
)
from vllm.models.nemotron_h.common.solospec import NemotronHDraftModel, kept_layers
from vllm.v1.worker.gpu.spec_decode.solospec.adapter import DraftAdapter
from vllm.v1.worker.gpu.spec_decode.solospec.carry import (
    blend_carry,
    carry_source_rows,
    carry_top_k,
    tree_carry_rows,
)
from vllm.v1.worker.gpu.spec_decode.solospec.config import (
    SETTINGS_FILE,
    SoloSpecOptions,
    SoloSpecSpeculatorConfig,
    load_options,
)
from vllm.v1.worker.gpu.spec_decode.solospec.draft_pass import mark_draft_pass
from vllm.v1.worker.gpu.spec_decode.solospec.routing import (
    DraftAwareRouter,
    DraftRouting,
    SharedExpertsRouter,
    block_row_weights,
    reserved_places,
    select_shared_experts,
    select_shared_experts_torch,
)

MASK = 3
OPTIONS = {"adapter_path": "/adapter", "mask_token_id": MASK}


@contextmanager
def _draft_pass():
    """A forward pass that the speculator marks as a draft pass."""
    with set_forward_context(None, get_current_vllm_config()):
        mark_draft_pass()
        yield


def _spec_config(**kwargs) -> SpeculativeConfig:
    kwargs.setdefault("num_speculative_tokens", 7)
    kwargs.setdefault("speculator_options", OPTIONS)
    return SpeculativeConfig(method="solospec", **kwargs)


def test_config_reserves_the_draft_block():
    """The draft block writes KV for the pending token and every draft
    position, so the scheduler must reserve all of them."""
    spec_config = _spec_config()
    assert type(spec_config.speculator_config) is SoloSpecSpeculatorConfig
    options = spec_config.speculator_config.options
    assert (options.carry_top_k, options.moe_routing) == (8, "per_token")

    config = VllmConfig()
    config.speculative_config = spec_config
    assert config.num_lookahead_tokens == 8
    assert spec_config.speculator_config.max_num_draft_seqs(2048) == 256


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model": "some/draft-model"},
        {"speculator_options": {**OPTIONS, "unknown": 1}},
    ],
)
def test_config_rejects_invalid_setup(kwargs):
    with pytest.raises(ValueError):
        _spec_config(**kwargs)


def test_adapter_folder_settings_fill_what_the_user_left_unset(tmp_path):
    """An adapter folder can hold the settings its adapter was trained with,
    so that a model needs files only. The user's options have priority."""
    settings = {"mask_token_id": 5, "carry_top_k": 4, "moe_routing": "shared"}
    (tmp_path / SETTINGS_FILE).write_text(json.dumps(settings))
    user = SoloSpecOptions(adapter_path=str(tmp_path), carry_top_k=2, moe_top_k=6)

    options = load_options(user, str(tmp_path))

    assert (options.mask_token_id, options.carry_top_k) == (5, 2)
    assert (options.moe_routing, options.moe_top_k) == ("shared", 6)
    with pytest.raises(ValueError, match="mask_token_id"):
        load_options(SoloSpecOptions(adapter_path="/adapter"), "/no/such/folder")

    # Draft routing needs MoE kernels that take the selected experts, so the
    # config must know of it before the model is built (see _moe_layer).
    folder = {"adapter_path": str(tmp_path)}
    per_token = _spec_config(speculator_options={**folder, "moe_routing": "per_token"})
    assert not per_token.speculator_config.routes_moe_in_draft(None)


def test_speculator_refuses_recurrent_layers_that_store_their_state():
    """A draft pass must leave the recurrent state as it was. The gated delta
    net backend can run such a pass, but Kimi's layers store their state
    whatever it says, so the speculator refuses them."""
    from vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn import (
        KimiGatedDeltaNetAttention,
    )
    from vllm.v1.worker.gpu.spec_decode.solospec.speculator import (
        SoloSpecSpeculator,
    )

    speculator = object.__new__(SoloSpecSpeculator)
    layer = object.__new__(KimiGatedDeltaNetAttention)
    speculator.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={"attn": layer})
    )
    with pytest.raises(ValueError, match="KimiGatedDeltaNetAttention"):
        speculator.load_draft_model(torch.nn.Module(), {"attn"})


@torch.no_grad()
def test_carry_seeds_block_rows_from_the_verifier_predictions():
    """Two requests verified 3 drafts each. The first rejected 2 of them, so
    the verifier already scored its next two draft positions: those block rows
    start from its top-k predictions without the mask token. The second
    accepted all, so nothing carries over."""
    rows, valid = carry_source_rows(
        torch.tensor([0, 4, 8]), torch.tensor([2, 0]), 3, num_rows=8
    )
    assert rows[0].tolist() == [2, 3, 4]
    assert valid.tolist() == [[True, True, False], [False, False, False]]
    assert rows.max() < 8

    token_ids = torch.tensor([[MASK, 1, 2]])
    carried = torch.softmax(torch.tensor([2.0, 1.0]), dim=-1)
    probs = torch.cat([torch.zeros(1), carried])[None]
    embedding = torch.nn.Embedding(5, 2)
    block = torch.zeros(1, 3, 2)
    blend_carry(
        block,
        embedding,
        token_ids.expand(1, 2, 3),
        probs.expand(1, 2, 3),
        torch.tensor([[True, False]]),
    )
    expected = carried[0] * embedding.weight[1] + carried[1] * embedding.weight[2]
    torch.testing.assert_close(block[0, 1], expected)
    assert not block[0, 0].any() and not block[0, 2].any()


@pytest.mark.parametrize("num_accepted", [0, 1, 2, 3])
def test_tree_carry_on_a_chain_reads_the_rows_past_the_last_accepted_one(
    num_accepted,
):
    """A chain is a tree where node i is the parent of node i + 1: the tree
    carry reads the same rows as the chain carry."""
    num_steps = 3
    query_start_loc = torch.tensor([0, 4, 8])
    chain = torch.arange(-1, num_steps).expand(2, -1)
    rows, valid = tree_carry_rows(
        query_start_loc, chain, torch.tensor([num_accepted, 0]), num_steps, 8
    )
    num_rejected = torch.tensor([num_steps - num_accepted, num_steps])
    expected_rows, expected_valid = carry_source_rows(
        query_start_loc, num_rejected, num_steps, 8
    )
    assert torch.equal(valid, expected_valid)
    assert torch.equal(rows[valid], expected_rows[valid])


def test_tree_carry_follows_the_lowest_child_below_the_stop_node():
    """Node 0 has children 1 and 2, node 1 has children 3 and 4. From the
    root the carry reads 1, 3, 6 and stops at a leaf. From node 2 it reads
    5, 7. From the leaf 4 nothing carries over, nor from a node past the
    tree."""
    parent = torch.tensor([-1, 0, 0, 1, 1, 2, 3, 5]).expand(4, -1)
    rows, valid = tree_carry_rows(
        torch.tensor([0, 8, 16, 24, 32]), parent, torch.tensor([0, 2, 4, 9]), 4, 32
    )
    assert valid.tolist() == [
        [True, True, True, False],
        [True, True, False, False],
        [False, False, False, False],
        [False, False, False, False],
    ]
    assert rows[valid].tolist() == [1, 3, 6, 8 + 5, 8 + 7]
    assert rows.max() < 32


def _carry_reference(logits, mask_token_id, top_k):
    values, token_ids = torch.topk(logits.float(), top_k, dim=-1)
    is_mask = token_ids == mask_token_id
    probs = torch.softmax(values, dim=-1) * ~is_mask
    total = probs.sum(dim=-1, keepdim=True)
    probs = torch.where(total > 0, probs / total.clamp_min(1e-9), is_mask.float())
    return token_ids, probs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(("top_k", "vocab_size"), [(1, 5000), (8, 131072)])
@torch.no_grad()
def test_carry_top_k_reads_the_verifier_rows_past_the_last_accepted_one(
    top_k, vocab_size
):
    """Three requests with 3 draft rows each. Request i's logits rows start at
    3 * i, as the speculator computes them. Request 1 rejected 2 drafts, so its
    rows 0 and 1 carry; the others accepted all. The kernels take each carried
    row's top k without the mask token, as torch.topk does."""
    num_steps = 3
    device = "cuda"
    # FP32, so that the top k has no ties, whose order torch.topk leaves open.
    logits = torch.randn(9, vocab_size, device=device)
    # The mask token is the best of one carried row.
    logits[3, MASK] = 30.0
    num_rejected = torch.tensor([0, 2, 0], dtype=torch.int32, device=device)
    row_ends = num_steps * torch.arange(3, device=device) + num_rejected
    token_ids = torch.full((9, top_k), -1, dtype=torch.int64, device=device)
    probs = torch.full((9, top_k), -1.0, device=device)
    valid = torch.zeros(9, dtype=torch.bool, device=device)

    carry_top_k(
        logits, row_ends, num_rejected, num_steps, MASK, token_ids, probs, valid
    )

    assert valid.tolist() == [False] * 3 + [True, True, False] + [False] * 3
    ref_ids, ref_probs = _carry_reference(logits[3:5], MASK, top_k)
    torch.testing.assert_close(token_ids[3:5], ref_ids)
    torch.testing.assert_close(probs[3:5], ref_probs, atol=1e-5, rtol=1e-5)
    # Rows without a carry name a real token with probability zero.
    assert (token_ids[~valid] == MASK).all() and (probs[~valid] == 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_carry_from_the_sampler_logits_equals_the_carry_from_the_lm_head():
    """The carry reads the sampler's logits, request i's rows ending at
    cu_num_logits[i + 1]. It gives the same carry as the LM head again on the
    rows that carry_source_rows picks. Request 0 verified 3 drafts and
    rejected 2, request 1 rejected none, and request 2 was the last chunk of a
    prefill: 5 query rows, one logits row."""
    device = "cuda"
    num_steps, top_k = 3, 4
    query_start_loc = torch.tensor([0, 4, 8, 13], device=device)
    cu_num_logits = torch.tensor([0, 4, 8, 9], dtype=torch.int32, device=device)
    logits_indices = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 12], device=device)
    num_rejected = torch.tensor([2, 0, 0], dtype=torch.int32, device=device)
    # The LM head's output for each query row; FP32, so the top k has no ties.
    row_logits = torch.randn(13, 5000, device=device)

    def carry(logits, row_ends):
        token_ids = torch.zeros(9, top_k, dtype=torch.int64, device=device)
        probs = torch.zeros(9, top_k, device=device)
        valid = torch.zeros(9, dtype=torch.bool, device=device)
        carry_top_k(
            logits, row_ends, num_rejected, num_steps, MASK, token_ids, probs, valid
        )
        return token_ids, probs, valid

    rows, _ = carry_source_rows(query_start_loc, num_rejected, num_steps, 13)
    recomputed = carry(
        row_logits[rows.flatten()],
        num_steps * torch.arange(3, device=device) + num_rejected,
    )
    reused = carry(row_logits[logits_indices], cu_num_logits[1:].to(torch.int64))

    assert recomputed[2].tolist() == [True, True] + [False] * 7
    for expected, actual in zip(recomputed, reused):
        assert torch.equal(expected, actual)


@pytest.mark.parametrize("carry_last_verify_row", [True, False])
def test_carry_can_leave_out_the_last_verify_row(carry_last_verify_row):
    """Three requests verified 3 drafts each and rejected 1, 3 and none of
    them. Without carry_last_verify_row, the draft position that the block's
    last verify row predicts is not carried."""
    rows, valid = carry_source_rows(
        torch.tensor([0, 4, 8, 12]),
        torch.tensor([1, 3, 0]),
        3,
        12,
        carry_last_verify_row,
    )
    assert rows.tolist() == [[3, 4, 5], [5, 6, 7], [11, 11, 11]]
    if carry_last_verify_row:
        assert valid.tolist() == [[1, 0, 0], [1, 1, 1], [0, 0, 0]]
    else:
        assert valid.tolist() == [[0, 0, 0], [1, 1, 0], [0, 0, 0]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("carry_last_verify_row", [True, False])
@torch.no_grad()
def test_carry_top_k_carries_the_rows_that_carry_source_rows_marks(
    carry_last_verify_row,
):
    """The carry kernels take the same rows, with or without the last verify
    row. Each request's logits rows are its query rows, as the sampler's."""
    device = "cuda"
    query_start_loc = torch.tensor([0, 4, 8, 12], device=device)
    num_rejected = torch.tensor([1, 3, 0], dtype=torch.int32, device=device)
    rows, expected = carry_source_rows(
        query_start_loc, num_rejected, 3, 12, carry_last_verify_row
    )
    # FP32, so that the top k has no ties.
    logits = torch.randn(12, 5000, device=device)
    token_ids = torch.zeros(9, 2, dtype=torch.int64, device=device)
    probs = torch.zeros(9, 2, device=device)
    valid = torch.zeros(9, dtype=torch.bool, device=device)

    carry_top_k(
        logits,
        query_start_loc[1:],
        num_rejected,
        3,
        MASK,
        token_ids,
        probs,
        valid,
        carry_last_verify_row,
    )

    assert torch.equal(valid, expected.flatten())
    ref_ids, _ = _carry_reference(logits[rows.flatten()[valid]], MASK, 2)
    assert torch.equal(token_ids[valid], ref_ids)


class _Attention(torch.nn.Module):
    packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

    def __init__(self):
        super().__init__()
        # q, k and v take 8, 4 and 4 output columns.
        self.qkv_proj = QKVParallelLinear(8, 2, 4, 2, bias=False)
        self.o_proj = RowParallelLinear(8, 8, bias=False)
        for parameter in self.parameters():
            torch.nn.init.normal_(parameter)


def _write_adapter(
    path, tensors: dict[str, torch.Tensor], modules=("k_proj", "o_proj")
) -> None:
    config = {"r": 2, "lora_alpha": 4, "target_modules": list(modules)}
    (path / "adapter_config.json").write_text(json.dumps(config))
    safetensors.torch.save_file(
        {f"base_model.model.{name}.weight": tensor for name, tensor in tensors.items()},
        path / "adapter_model.safetensors",
    )


@torch.no_grad()
@pytest.mark.parametrize("k_is_v", [False, True])
def test_adapter_changes_the_target_layers_only_inside_a_draft_pass(
    dist_init, tmp_path, k_is_v
):
    """The verifier runs the layers the draft pass runs, so the adapter's
    update must apply only inside a draft pass. A layer that computes V with
    its K weights names both slices `k_proj`: the update goes to both. The
    adapter keeps its factors only. The low-rank product needs the plain
    input, so inside a draft pass a layer hides that the layer before it can
    quantize its input for the layer's own weight."""
    model = _Attention()
    model.o_proj._input_quant_key = kFp8StaticTensorSym
    if k_is_v:
        model.qkv_proj.lora_packed_modules = ["q_proj", "k_proj", "k_proj"]
    tensors = {
        "k_proj.lora_A": torch.randn(2, 8),
        "k_proj.lora_B": torch.randn(4, 2),
        "o_proj.lora_A": torch.randn(2, 8),
        "o_proj.lora_B": torch.randn(8, 2),
    }
    _write_adapter(tmp_path, tensors)
    adapter = DraftAdapter(model, str(tmp_path), torch.float32, torch.device("cpu"))
    # float32 factors of k_proj and o_proj.
    assert adapter.nbytes == 4 * (2 * 8 + 4 * 2 + 2 * 8 + 8 * 2)
    x = torch.randn(3, 8)
    qkv, out = model.qkv_proj(x)[0], model.o_proj(x)[0]
    adapter.install()

    with _draft_pass():
        draft_qkv, draft_out = model.qkv_proj(x)[0], model.o_proj(x)[0]
        assert get_input_quant_key(model.o_proj) is None
    assert get_input_quant_key(model.o_proj) == kFp8StaticTensorSym

    def update(name):
        scale = 4 / 2
        return scale * x @ tensors[f"{name}.lora_A"].T @ tensors[f"{name}.lora_B"].T

    expected_qkv = qkv.clone()
    expected_qkv[:, 8:12] += update("k_proj")
    if k_is_v:
        expected_qkv[:, 12:16] += update("k_proj")
    torch.testing.assert_close(draft_qkv, expected_qkv)
    torch.testing.assert_close(draft_out, out + update("o_proj"))
    assert torch.equal(model.qkv_proj(x)[0], qkv)
    assert torch.equal(model.o_proj(x)[0], out)


@torch.no_grad()
def test_adapter_refuses_modules_it_cannot_apply(dist_init, tmp_path):
    """An adapter for another target, or for a router gate, is refused."""
    tensors = {"o_proj.lora_A": torch.randn(2, 6), "o_proj.lora_B": torch.randn(8, 2)}
    _write_adapter(tmp_path, tensors)
    with pytest.raises(ValueError, match="o_proj"):
        DraftAdapter(_Attention(), str(tmp_path), torch.float32, torch.device("cpu"))

    # A router gate computes its product in kernels of its own.
    gated = torch.nn.Module()
    gated.gate = GateLinear(8, 4)
    tensors = {"gate.lora_A": torch.randn(2, 8), "gate.lora_B": torch.randn(4, 2)}
    _write_adapter(tmp_path, tensors, modules=["gate"])
    with pytest.raises(ValueError, match="router gate"):
        DraftAdapter(gated, str(tmp_path), torch.float32, torch.device("cpu"))


@torch.no_grad()
def test_skipped_blocks_get_no_update(dist_init, tmp_path):
    """The draft pass does not run a skipped decoder block, so the adapter
    leaves its layers as they are and keeps no factors for them."""
    model = torch.nn.Module()
    model.packed_modules_mapping = _Attention.packed_modules_mapping
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList(_Attention() for _ in range(11))
    tensors = {
        f"model.layers.{i}.o_proj.{name}": torch.randn(shape)
        for i in (1, 10)
        for name, shape in (("lora_A", (2, 8)), ("lora_B", (8, 2)))
    }
    _write_adapter(tmp_path, tensors)
    adapter = DraftAdapter(
        model,
        str(tmp_path),
        torch.float32,
        torch.device("cpu"),
        skip_layers=["model.layers.1"],
    )
    assert adapter.nbytes == 4 * (2 * 8 + 8 * 2)
    adapter.install()
    assert isinstance(
        model.model.layers[1].o_proj.quant_method, UnquantizedLinearMethod
    )
    assert not isinstance(
        model.model.layers[10].o_proj.quant_method, UnquantizedLinearMethod
    )


def _fp8_layer(
    model_dir, output_size: int = 192
) -> tuple[RowParallelLinear, torch.Tensor]:
    """A linear layer of a ModelOpt FP8 checkpoint on the GPU, and its weight
    as a dense tensor. The layer has one weight scale and one fixed scale for
    its input: a unit input becomes 0.946 after the input quantization."""
    # The layer takes its output dtype from the model: FP8 kernels give BF16.
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "gpt2", "torch_dtype": "bfloat16"})
    )
    get_current_vllm_config().model_config = ModelConfig(model=str(model_dir))
    quant_config = ModelOptFp8Config(
        quant_method="FP8",
        is_checkpoint_fp8_serialized=True,
        kv_cache_quant_method=None,
        exclude_modules=[],
    )
    with torch.device("cuda"):
        layer = RowParallelLinear(
            128, output_size, bias=False, quant_config=quant_config
        )
        weight = (100 * torch.randn(layer.weight.shape)).clamp(-400, 400)
        layer.weight.data.copy_(weight)
        layer.weight_scale.data.fill_(0.01)
        layer.input_scale.data.fill_(0.1183)
        dense = layer.weight.float() * 0.01
        layer.quant_method.process_weights_after_loading(layer)
    return layer, dense


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_adapter_of_an_fp8_layer_adds_to_its_own_fp8_product(dist_init, tmp_path):
    """An adapted FP8 layer keeps its FP8 weight and its own kernel: its draft
    product is its own product plus the adapter's low-rank product. The
    adapter allocates its factors only, not a copy of the weight. The layer
    takes the plain input inside a draft pass, and its own kernel quantizes
    it with the layer's fixed input scale."""
    model = torch.nn.Module()
    model.proj, _ = _fp8_layer(tmp_path)
    weight = model.proj.weight
    tensors = {"proj.lora_A": torch.randn(2, 128), "proj.lora_B": torch.randn(192, 2)}
    _write_adapter(tmp_path, tensors, modules=["proj"])
    allocated = torch.accelerator.memory_allocated()
    adapter = DraftAdapter(model, str(tmp_path), torch.bfloat16, torch.device("cuda"))
    # BF16 factors, each allocation rounded up to 512 bytes.
    assert adapter.nbytes == 2 * (2 * 128 + 192 * 2)
    assert 0 <= torch.accelerator.memory_allocated() - allocated - adapter.nbytes < 1024
    x = torch.randn(3, 128, dtype=torch.bfloat16, device="cuda")
    out = model.proj(x)[0]
    input_key = get_input_quant_key(model.proj)
    assert input_key is not None
    adapter.install()

    with _draft_pass():
        draft = model.proj(x)[0]
        assert get_input_quant_key(model.proj) is None
    assert model.proj.weight is weight and weight.dtype == torch.float8_e4m3fn
    lora_a, lora_b = (tensors[f"proj.lora_{n}"].cuda().bfloat16() for n in "AB")
    update = 2 * x.float() @ lora_a.float().T @ lora_b.float().T
    torch.testing.assert_close(
        draft.float() - out.float(), update, rtol=0.02, atol=0.25
    )
    assert torch.equal(model.proj(x)[0], out)
    assert get_input_quant_key(model.proj) == input_key


class _Block(torch.nn.Module):
    def forward(self, positions, hidden_states, residual):
        return hidden_states + 1, hidden_states


class _Norm(torch.nn.Module):
    def forward(self, hidden_states, residual):
        return hidden_states + residual, residual


def test_nemotron_h_draft_forward_leaves_out_the_skipped_blocks():
    """An adapter can be trained without some of the target's decoder blocks.
    The Nemotron-H draft forward runs the others in order; the target's own
    forward is not changed. A name that is not a decoder block is refused."""
    language_model = torch.nn.Module()
    language_model.model = torch.nn.Module()
    language_model.model.layers = torch.nn.ModuleList([_Block() for _ in range(3)])
    language_model.model.norm_f = _Norm()
    positions, embeds = torch.zeros(2), torch.zeros(2)

    layers = kept_layers(3, ["model.layers.1"])
    hidden = NemotronHDraftModel(language_model, layers)(None, positions, embeds)

    assert layers == [0, 2]
    # Two blocks of +1, then the norm adds the residual of the last block.
    assert hidden.tolist() == [3.0, 3.0]
    full = NemotronHDraftModel(language_model, kept_layers(3, []))
    assert full(None, positions, embeds).tolist() == [5.0, 5.0]
    with pytest.raises(ValueError, match="model.layers.7"):
        kept_layers(3, ["model.layers.7"])


# The rule that the Nemotron-3.5-Lightning adapter is served with.
RESERVED = [(1, 2), (0, 2), (2, 1), (3, 1)]
SHARED_OPTIONS = SoloSpecOptions(
    adapter_path="/adapter",
    moe_routing="shared",
    moe_shared_reserved=RESERVED,
    moe_shared_weight_power=0.8,
)


def _rule_one_block_at_a_time(
    logits: torch.Tensor, bias: torch.Tensor, block_len: int, top_k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """That rule written out for one block, in float64."""
    draft_weights = torch.tensor([10.0, 8, 7, 6, 5, 4, 3], dtype=torch.float64)
    draft_weights = draft_weights[: block_len - 1]
    all_weights, all_ids = [], []
    for probs in logits.double().sigmoid().split(block_len):
        score = draft_weights @ probs[1:] / draft_weights.sum() + bias
        bonus = torch.zeros_like(score)
        for value, row, count in ((400, 1, 2), (300, 0, 2), (200, 2, 1), (100, 3, 1)):
            if row < block_len:
                own = (probs[row] + bias).argsort(descending=True)[:count]
                bonus[own] = bonus[own].clamp_min(value)
        ids = (score + bonus).argsort(descending=True)[:top_k]
        powered = probs[:, ids] ** 0.8
        all_weights.append(powered / powered.sum(dim=-1, keepdim=True))
        all_ids.append(ids.expand(block_len, -1))
    return torch.cat(all_weights).float(), torch.cat(all_ids)


@pytest.mark.parametrize(
    ("block_len", "num_experts", "top_k"), [(8, 128, 6), (2, 20, 4)]
)
def test_shared_routing_follows_the_rule(block_len, num_experts, top_k):
    torch.manual_seed(0)
    logits = 2 * torch.randn(5 * block_len, num_experts)
    bias = 0.1 * torch.randn(num_experts)

    weights, ids = select_shared_experts_torch(
        logits,
        block_row_weights(block_len, logits.device),
        bias,
        top_k,
        reserved=reserved_places(block_len, top_k, logits.device, RESERVED),
        weight_power=0.8,
    )

    expected_weights, expected_ids = _rule_one_block_at_a_time(
        logits, bias, block_len, top_k
    )
    assert torch.equal(ids.long(), expected_ids)
    torch.testing.assert_close(weights, expected_weights)


def test_shared_routing_follows_the_softmax_rule():
    """A softmax router has no score bias: the block's set is the top-k of the
    weighted mean of the rows' softmax probabilities, and each row weights the
    set by its own probabilities."""
    torch.manual_seed(0)
    block_len, top_k = 8, 4
    logits = 2 * torch.randn(3 * block_len, 32)
    row_weights = block_row_weights(block_len, logits.device)

    weights, ids = select_shared_experts_torch(
        logits, row_weights, torch.zeros(32), top_k, softmax=True
    )

    for block in range(3):
        rows = slice(block * block_len, (block + 1) * block_len)
        probs = logits[rows].double().softmax(dim=-1)
        expected_ids = (row_weights.double() @ probs).argsort(descending=True)[:top_k]
        mix = probs[:, expected_ids]
        assert torch.equal(ids[rows].long(), expected_ids.expand(block_len, -1))
        torch.testing.assert_close(
            weights[rows], (mix / mix.sum(dim=-1, keepdim=True)).float()
        )


def test_shared_routing_keeps_the_reserved_experts_of_the_first_rows():
    """The first rows of a block decide how many drafts are accepted, so an
    adapter's settings can reserve places in the block's set for their own
    best experts. The set must hold them even when the later rows outvote
    them. Each row then weights the set by its own scores."""
    own_router = FusedTopKBiasRouter(
        top_k=6,
        global_num_experts=16,
        e_score_correction_bias=torch.nn.Parameter(torch.zeros(16)),
        routed_scaling_factor=2.5,
    )
    cpu = torch.device("cpu")
    router = SharedExpertsRouter(own_router, 8, SHARED_OPTIONS, cpu)
    logits = torch.full((16, 16), -5.0)
    logits[:8, 8:] = torch.arange(8.0, 0.0, -1.0)
    logits[0, 2], logits[0, 3] = 9.0, 9.5
    logits[1, 0], logits[1, 1] = 9.5, 9.0
    logits[2, 8] = logits[3, 9] = 9.0
    # The second block has no preferences of its own.
    logits[8:] = torch.arange(16.0, 0.0, -1.0)

    weights, ids = router.select_experts(torch.empty(16, 0), logits, torch.int64)

    assert ids.dtype == torch.int64
    # The order of experts with equal scores inside the set is not defined.
    assert ids[:8].sort(dim=-1).values.tolist() == [[0, 1, 2, 3, 8, 9]] * 8
    assert ids[8:].sort(dim=-1).values.tolist() == [[0, 1, 2, 3, 4, 5]] * 8
    torch.testing.assert_close(weights.sum(dim=-1), torch.full((16,), 2.5))
    assert ids[1, weights[1].argmax()] == 0 and ids[0, weights[0].argmax()] == 3
    with pytest.raises(ValueError, match="draft blocks"):
        router.select_experts(torch.empty(15, 0), logits[:15], torch.int64)

    # Without reserved places, the rows after the first two outvote them.
    plain = SoloSpecOptions(adapter_path="/adapter", moe_routing="shared")
    router = SharedExpertsRouter(own_router, 8, plain, cpu)
    _, ids = router.select_experts(torch.empty(16, 0), logits, torch.int64)
    assert ids[:8].sort(dim=-1).values.tolist() == [[8, 9, 10, 11, 12, 13]] * 8

    # A row cannot reserve more places than the set has.
    oversized = plain.model_copy(update={"moe_shared_reserved": [(0, 7)]})
    with pytest.raises(ValueError, match="reserve"):
        SharedExpertsRouter(own_router, 8, oversized, cpu)


def _moe_layer(
    scoring_func: str, has_bias: bool, adapter_dir, routing: dict | None = None
) -> MoERunner:
    """An MoE layer of a target whose adapter folder asks for draft routing
    (shared by default) that the layer's router supports."""
    routing = routing or {"moe_routing": "shared"}
    (adapter_dir / SETTINGS_FILE).write_text(
        json.dumps({"mask_token_id": MASK, **routing})
    )
    vllm_config = VllmConfig()
    vllm_config.speculative_config = _spec_config(
        speculator_options={"adapter_path": str(adapter_dir)}
    )
    bias = torch.nn.Parameter(0.1 * torch.randn(16)) if has_bias else None
    with set_current_vllm_config(vllm_config):
        layer = FusedMoEFactory(
            num_experts=16,
            top_k=4,
            hidden_size=128,
            intermediate_size=128,
            renormalize=True,
            scoring_func=scoring_func,
            e_score_correction_bias=bias,
            prefix=f"solospec_{scoring_func}_{has_bias}",
        )
    assert isinstance(layer, MoERunner)
    # The draft pass routes the layer, so its kernel takes the selected
    # experts, on every device.
    assert vllm_config.speculative_config.speculator_config.routes_moe_in_draft(
        layer.router
    )
    assert not layer.routed_experts.quant_method.is_monolithic
    return layer


def _blocks_share_experts(ids: torch.Tensor, block_len: int) -> bool:
    blocks = ids.view(-1, block_len, ids.shape[-1])
    return bool((blocks == blocks[:, :1]).all())


def test_draft_routing_installs_draft_routers_the_layer_can_take(dist_init, tmp_path):
    """The draft routers are installed once and act only inside a draft pass
    (next test). A router whose rule the shared rule cannot follow (here
    softmax scores with a score bias) keeps the layer's routing, and the layer
    then keeps the kernel it would have chosen; so does an expert kernel that
    takes a fixed number of experts for each token. The other layers still
    take the draft routing."""
    fewer = {"moe_routing": "per_token", "moe_top_k": 2}
    layer = _moe_layer("softmax", has_bias=True, adapter_dir=tmp_path, routing=fewer)
    own_router = layer.router
    model = torch.nn.ModuleList([layer])
    shared = {"adapter_path": str(tmp_path), "moe_routing": "shared", "moe_top_k": None}
    config = _spec_config(speculator_options=shared).speculator_config
    assert not config.routes_moe_in_draft(own_router)

    DraftRouting(model, 4, SHARED_OPTIONS).install()
    assert layer.router is own_router
    DraftRouting(model, 4, SoloSpecOptions(**fewer, adapter_path="/a")).install()
    assert isinstance(layer.router, DraftAwareRouter)
    assert layer.router.own is own_router and layer.router.draft.top_k == 2
    assert own_router.top_k == 4 and layer.router.top_k == 4

    # A kernel that skips expert -1 takes fewer experts only for shared
    # routing, which fills the slots past the set with -1.
    layer.router = own_router
    for skips in (False, True):
        fixed = SimpleNamespace(
            is_monolithic=False,
            fused_experts=SimpleNamespace(
                topk=4, skips_invalid_expert_ids=lambda skips=skips: skips
            ),
        )
        layer.routed_experts.quant_method.moe_kernel = fixed
        DraftRouting(model, 4, SoloSpecOptions(**fewer, adapter_path="/a")).install()
        assert layer.router is own_router

    other = _moe_layer("softmax", has_bias=True, adapter_dir=tmp_path, routing=fewer)
    both = torch.nn.ModuleList([layer, other])
    DraftRouting(both, 4, SoloSpecOptions(**fewer, adapter_path="/a")).install()
    assert layer.router is own_router and isinstance(other.router, DraftAwareRouter)
    with pytest.raises(ValueError, match="moe_top_k"):
        DraftRouting(model, 4, SoloSpecOptions(moe_top_k=17, adapter_path="/a"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("scoring_func", "has_bias"), [("sigmoid", True), ("softmax", False)]
)
def test_shared_routing_gives_each_draft_block_one_set_of_experts(
    dist_init, tmp_path, scoring_func, has_bias
):
    torch.manual_seed(0)
    layer = _moe_layer(scoring_func, has_bias, tmp_path).cuda()
    DraftRouting(torch.nn.ModuleList([layer]), 4, SHARED_OPTIONS).install()
    hidden_states = torch.empty(8, 0, device="cuda")
    logits = torch.randn(8, 16, device="cuda")

    with _draft_pass():
        _, draft_ids = layer.router.select_experts(hidden_states, logits)
    _, ids = layer.router.select_experts(hidden_states, logits)

    assert _blocks_share_experts(draft_ids, block_len=4)
    assert not _blocks_share_experts(ids, block_len=4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("block_len", "num_experts", "top_k", "indices_dtype", "reserved", "softmax"),
    [
        (8, 128, 6, torch.int32, RESERVED, False),
        (8, 100, 6, torch.int64, [(0, 3)], True),
        (2, 128, 6, torch.int64, [], False),
        (16, 256, 8, torch.int32, RESERVED, True),
    ],
)
# An expert kernel with a fixed top-k of 22 gets 14 more slots of expert -1.
@pytest.mark.parametrize("out_k", [None, 22])
def test_shared_routing_kernel_matches_torch(
    block_len, num_experts, top_k, indices_dtype, reserved, softmax, out_k
):
    torch.manual_seed(0)
    num_rows = 7 * block_len
    # A view at an offset into its buffer, with scores at both limits.
    logits = (2 * torch.randn(num_rows + 1, num_experts)).cuda()[1:]
    logits[:, 3], logits[:, 5] = 30.0, -100.0
    is_padding = torch.zeros(num_rows, dtype=torch.bool, device="cuda")
    is_padding[-block_len:] = True
    args = (
        logits,
        block_row_weights(block_len, logits.device),
        (0.1 * torch.randn(num_experts)).cuda(),
        top_k,
        2.5,
        indices_dtype,
        is_padding,
        reserved_places(block_len, top_k, logits.device, reserved),
        0.8 if reserved else 1.0,
        softmax,
        out_k,
        max((count for _, count in reserved), default=0),
    )

    weights, ids = select_shared_experts(*args)

    expected_weights, expected_ids = select_shared_experts_torch(*args)
    assert ids.dtype == indices_dtype
    assert ids.shape == (num_rows, out_k or top_k)
    assert torch.equal(ids, expected_ids)
    assert (ids[-block_len:] == -1).all() and not weights[-block_len:].any()
    assert (ids[:, top_k:] == -1).all() and not weights[:, top_k:].any()
    torch.testing.assert_close(weights, expected_weights)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_replay_draft_state_writes_the_committed_state_to_the_second_slot():
    pytest.importorskip("flashinfer.mamba.replayssm_materialize")
    from vllm.v1.attention.backends.mamba_attn import BaseMambaAttentionMetadata
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
    from vllm.v1.worker.gpu.spec_decode.solospec.replay import ReplayDraftState

    torch.manual_seed(0)
    slots, heads, dim, dstate, groups, ring, buffer_len = 6, 8, 64, 128, 2, 28, 16
    live, second, start, committed = 2, 4, 25, 5  # The ring wraps around.

    def mixer(name):
        # The ReplaySSM page: conv, ssm, x ring, B ring, dt ring and the ring
        # trackers (ring_start, num_committed), which every layer holds.
        trackers = torch.zeros(slots, 2, dtype=torch.int32, device="cuda")
        trackers[live] = torch.tensor([start, committed], dtype=torch.int32)
        return SimpleNamespace(
            prefix=name,
            kv_cache=[
                torch.zeros(slots, 1, device="cuda"),
                torch.randn(slots, heads, dim, dstate, device="cuda"),
                torch.randn(slots, heads, ring, dim, device="cuda").bfloat16(),
                torch.randn(slots, groups, ring, dstate, device="cuda").bfloat16(),
                torch.rand(slots, heads, ring, device="cuda") * 0.1,
                trackers,
            ],
            A=-torch.rand(heads, device="cuda"),
            mamba_config=SimpleNamespace(enable_stochastic_rounding=False),
            replayssm_buffer_len=buffer_len,
            _replayssm_ring_start=trackers[:, 0],
            _replayssm_prev_num_accepted=trackers[:, 1],
        )

    mixers = [mixer(f"layer{i}") for i in range(2)]
    metadata = BaseMambaAttentionMetadata.__new__(BaseMambaAttentionMetadata)
    # The second row is padding.
    metadata.state_indices_tensor_d = torch.tensor(
        [[live, second], [NULL_BLOCK_ID, NULL_BLOCK_ID]],
        dtype=torch.int32,
        device="cuda",
    )
    num_cols = 12
    replay = ReplayDraftState([mixers], max_num_reqs=4, num_cols=num_cols)
    before = [[t.clone() for t in m.kv_cache] for m in mixers]

    read_slots = replay.prepare({m.prefix: metadata for m in mixers})

    assert torch.equal(
        read_slots[id(metadata)][0],
        torch.full_like(read_slots[id(metadata)][0], second),
    )
    for m, cache in zip(mixers, before):
        _, state, x_cache, B_cache, dt_cache, _ = cache
        expected = state[live].clone()
        for step in range(committed):
            row = (start + step) % ring
            dt = dt_cache[live, :, row]
            x = x_cache[live, :, row].float()
            B = B_cache[live, :, row].float().repeat_interleave(heads // groups, 0)
            decay = torch.exp(dt * m.A)[:, None, None]
            update = dt[:, None, None] * x[:, :, None] * B[:, None]
            expected = expected * decay + update
        # FlashInfer replays the ring with BF16 MMA operands.
        torch.testing.assert_close(
            m.kv_cache[1][second], expected, atol=1e-2, rtol=1e-2
        )
        # Every other slot, the rings and the trackers stay as they were.
        for i, (old, new) in enumerate(zip(cache, m.kv_cache)):
            others = [s for s in range(slots) if i != 1 or s != second]
            assert torch.equal(old[others], new[others])


def test_replay_draft_state_refuses_layers_of_another_geometry():
    """One launch fills the slots of all layers with the geometry of the
    first one, so a layer with another SSM state size is refused."""
    from vllm.v1.worker.gpu.spec_decode.solospec.replay import ReplayDraftState

    def mixer(heads):
        return SimpleNamespace(
            kv_cache=[torch.zeros(4, 1), torch.zeros(4, heads, 64, 128)],
            A=torch.zeros(heads),
            replayssm_buffer_len=16,
        )

    with pytest.raises(ValueError, match="geometry"):
        ReplayDraftState([[mixer(8)], [mixer(16)]], max_num_reqs=4, num_cols=12)
