# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling with expert parallel load balancing (EPLB)."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from transformers import InklingTextConfig

from tests.config_utils import create_test_model_config
from tests.utils import multi_gpu_test
from tests.v1.spec_decode.utils import fake_speculative_config
from vllm.config import CompilationMode, VllmConfig, set_current_vllm_config
from vllm.config.weight_transfer import WeightTransferConfig
from vllm.distributed.eplb.rebalance_execute import rearrange_expert_weights_inplace
from vllm.model_executor.layers.fused_moe import (
    FusedMoEParallelConfig,
    layer,
    unquantized_fused_moe_method,
)
from vllm.model_executor.layers.fused_moe.config import fp8_w8a8_moe_quant_config
from vllm.model_executor.layers.fused_moe.experts import deep_gemm_moe
from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernel
from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend
from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
    MoEPrepareAndFinalizeNoDPEPModular,
)
from vllm.model_executor.layers.fused_moe.router.custom_routing_router import (
    CustomRoutingRouter,
)
from vllm.model_executor.layers.quantization import fp8
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
    compressed_tensors_moe_w8a8_fp8,
)
from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config
from vllm.model_executor.model_loader.reload.direct import (
    direct_reload_active,
    record_checkpoint_layout,
)
from vllm.model_executor.model_loader.reload.inplace import reload_weights
from vllm.models.inkling.nvidia import moe
from vllm.models.inkling.nvidia.model import _TmlForCausalLMBase, _verify_resident_gates
from vllm.platforms import current_platform
from vllm.utils import deep_gemm
from vllm.utils.torch_utils import set_default_torch_dtype

NUM_GPUS = 8
NUM_EXPERTS = 256


@pytest.fixture
def make_moe(monkeypatch):
    # Use real quantization resolution and allocations without launching kernels
    # or requiring a distributed process group.
    monkeypatch.setattr(moe, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(moe, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(moe, "aux_stream", lambda: None)
    monkeypatch.setattr(torch.cuda, "Event", object)
    monkeypatch.setattr(
        unquantized_fused_moe_method,
        "select_unquantized_moe_backend",
        lambda **kwargs: (None, None),
    )
    for module in (fp8, compressed_tensors_moe_w8a8_fp8):
        monkeypatch.setattr(module, "select_fp8_moe_backend", lambda **kw: (None, None))

    def make(
        num_experts=4,
        redundant=0,
        ep_size=1,
        rank=0,
        enabled=True,
        quant=None,
        hidden_size=8,
        top_k=1,
    ):
        config = VllmConfig()
        config.parallel_config.enable_eplb = enabled
        config.parallel_config.enable_expert_parallel = ep_size > 1
        config.parallel_config.eplb_config.num_redundant_experts = redundant
        config.quant_config = quant
        parallel = replace(
            FusedMoEParallelConfig.make_no_parallel(),
            ep_size=ep_size,
            ep_rank=rank,
            use_ep=ep_size > 1,
            enable_eplb=enabled,
        )
        monkeypatch.setattr(layer, "make_parallel_config", lambda **kw: parallel)
        monkeypatch.setattr(moe, "_inkling_moe_ep_size", lambda: ep_size)
        text = InklingTextConfig(
            hidden_size=hidden_size,
            moe_intermediate_size=8,
            n_routed_experts=num_experts,
            num_experts_per_tok=top_k,
            gate_activation="sigmoid",
            norm_after_topk=True,
            use_global_scale=False,
            use_gate_bias=False,
            local_layer_ids=[],
        )
        model = _TmlForCausalLMBase()
        model.config = text
        with set_current_vllm_config(config), set_default_torch_dtype(torch.bfloat16):
            model.mlps = torch.nn.ModuleList(
                moe.InklingMoE(text, prefix=f"model.layers.{i}.mlp", quant_config=quant)
                for i in (2, 3)
            )
        return model, config

    return make


def _compressed(*, ignore=False):
    weight = {"num_bits": 8, "type": "float", "symmetric": True}
    return CompressedTensorsConfig.from_config(
        {
            "quant_method": "compressed-tensors",
            "format": "float-quantized",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"]
                    if ignore
                    else [r"re:model\.layers\.3\.mlp\.experts\..*"],
                    "weights": dict(weight, strategy="channel", dynamic=False),
                    "input_activations": dict(weight, strategy="token", dynamic=True),
                }
            },
            "ignore": [r"re:model\.layers\.2\.mlp\.experts\..*"] if ignore else [],
        }
    )


@pytest.mark.parametrize(
    "rank, expected", [(0, [0, 1, 2]), (2, [6, 7, 0]), (3, [1, 2, 3])]
)
def test_initial_replicas_across_ranks(make_moe, rank, expected):
    model, _ = make_moe(8, 4, ep_size=4, rank=rank)
    mlp = model.mlps[0]
    checkpoint = torch.arange(8).view(-1, 1, 1).expand(-1, 8, 8).bfloat16()
    mlp.load_expert_weight("experts.w2_weight", checkpoint)
    mlp.finalize_load()
    assert torch.equal(mlp.experts.routed_experts.w2_weight, checkpoint[expected])


def make_tp8_moe(make_moe, monkeypatch, extra):
    monkeypatch.setattr(
        compressed_tensors_moe_w8a8_fp8,
        "select_fp8_moe_backend",
        lambda **kw: (Fp8MoeBackend.DEEPGEMM, None),
    )
    monkeypatch.setattr(deep_gemm, "is_deep_gemm_e8m0_used", lambda: True)
    for module in deep_gemm, deep_gemm_moe:
        monkeypatch.setattr(
            module, "get_mk_alignment_for_contiguous_layout", lambda: [128, 128]
        )
    model, config = make_moe(
        256, extra, ep_size=8, rank=7, quant=_compressed(), hidden_size=6144, top_k=6
    )
    config.parallel_config.tensor_parallel_size = 8
    config.parallel_config.eplb_config.policy = "resident"
    config.model_config = create_test_model_config(dtype=torch.bfloat16)
    config.compilation_config.mode = CompilationMode.NONE
    config.scheduler_config.max_num_batched_tokens = 8192
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    layer = model.mlps[1].experts

    # CPU builds select CPURouter even with a custom routing function.
    def select(gating_output, **kwargs):
        return torch.ones_like(gating_output), gating_output

    layer.router = CustomRoutingRouter(6, 256 + extra, select, layer.eplb_state)
    quant = fp8_w8a8_moe_quant_config(
        torch.ones(1), torch.ones(1), block_shape=[128, 128]
    )
    layer.routed_experts.quant_method.moe_kernel = FusedMoEKernel(
        MoEPrepareAndFinalizeNoDPEPModular(),
        deep_gemm_moe.DeepGemmExperts(layer.moe_config, quant),
    )
    return model, config


def test_resident_tp8_initial_slots_and_gates(make_moe, monkeypatch):
    model, config = make_tp8_moe(make_moe, monkeypatch, 16)
    model._init_moe(config, model.mlps)
    excluded, fp8_mlp = model.mlps
    assert excluded.gate.resident_eplb and fp8_mlp.gate.resident_eplb
    assert model.moe_layers == [fp8_mlp.experts]
    scales = torch.arange(1, 257).float().view(-1, 1, 1).expand(-1, 6144, 1)
    fp8_mlp.load_expert_weight("experts.w2_weight_scale", scales)
    fp8_mlp.finalize_load()
    rows = model.resident_local_slots.view(8, 34)[7]
    assert torch.equal(fp8_mlp.experts.routed_experts.w2_weight_scale, scales[rows])


@pytest.mark.parametrize("invalid", ["draft", "speculative", "alignment", "workspace"])
def test_resident_tp8_rejects_incompatible_setup(make_moe, monkeypatch, invalid):
    model, config = make_tp8_moe(make_moe, monkeypatch, 16)
    if invalid == "draft":
        config.model_config.runner_type = "draft"
    elif invalid == "speculative":
        config.speculative_config = fake_speculative_config(method="mtp")
    elif invalid == "alignment":
        monkeypatch.setattr(
            deep_gemm, "get_mk_alignment_for_contiguous_layout", lambda: [64, 128]
        )
    else:
        monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
    with pytest.raises(ValueError, match="Inkling resident EPLB"):
        model._init_moe(config, model.mlps)


def _check_gate_agreement(rank, path):
    dist.init_process_group(
        "gloo", store=dist.FileStore(path, 2), rank=rank, world_size=2
    )
    try:
        gate = moe.InklingGate(8, 6, 2, 6, 1.0, use_gate_bias=True)
        gate.weight.zero_()
        gate.bias.zero_()
        _verify_resident_gates([gate], dist.group.WORLD)
        gate.bias[0] = rank
        with pytest.raises(ValueError, match="gate parameters"):
            _verify_resident_gates([gate], dist.group.WORLD)
    finally:
        dist.destroy_process_group()


def test_resident_gate_agreement_gloo(tmp_path):
    torch.multiprocessing.spawn(
        _check_gate_agreement, args=(str(tmp_path / "gates"),), nprocs=2
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_resident_gate_masks_only_padded_routes():
    from vllm.forward_context import ForwardContext, override_forward_context

    gate = moe.InklingGate(8, 6, 2, 6, 1.0).to("cuda", torch.bfloat16)
    gate.weight.zero_()
    gate.resident_eplb = True
    hidden = torch.ones(2, 8, device="cuda", dtype=torch.bfloat16)
    mask = torch.tensor([False, True], device="cuda")
    with override_forward_context(ForwardContext({}, {}, {}, is_padding=mask)):
        weights, ids = gate.select_experts(gate.compute_logits(hidden))
    assert ids.tolist() == [list(range(8)), [-1] * 6 + [6, 7]]
    assert weights[1, :6].eq(0).all()
    assert torch.equal(weights[0, 6:], weights[1, 6:])


def test_permutation_preserves_repeated_local_replicas(make_moe):
    model, _ = make_moe(redundant=2, quant=fp8.Fp8Config())
    mlp = model.mlps[0]
    permutation = torch.tensor([2, 0, 3, 1])
    scale = torch.arange(1, 5, dtype=torch.float32)
    checkpoint = scale.view(-1, 1, 1).expand(-1, 8, 8)
    mlp.load_expert_weight("experts.w2_weight", checkpoint, permutation)
    mlp.load_expert_weight("experts.w2_weight_scale", scale, permutation)
    mlp.finalize_load()
    experts = mlp.experts.routed_experts
    rows = [2, 0, 3, 1, 2, 0]
    assert torch.equal(experts.w2_weight.float(), checkpoint[rows])
    assert torch.equal(experts.w2_weight_scale, scale[rows])


@pytest.mark.parametrize("mode", ["disabled", "modelopt", "mixed"])
def test_ep3_bf16_padding_and_capacity(make_moe, mode):
    quant = ModelOptNvFp4Config.from_config(
        {
            "quantization": {
                "quant_algo": "NVFP4",
                "group_size": 16,
                "kv_cache_quant_algo": None,
                "exclude_modules": [
                    "model.llm.layers.2.mlp.experts",
                    "model.llm.layers.3.mlp.experts",
                ],
            }
        }
    )
    quant.apply_vllm_mapper(_TmlForCausalLMBase.hf_to_vllm_mapper.get_rename_mapper())
    enabled = mode != "disabled"
    if mode == "mixed":
        quant = fp8.Fp8Config(ignored_layers=["model.layers.2.mlp.experts"])
    model, config = make_moe(
        256, 2 if enabled else 0, ep_size=3, rank=2, enabled=enabled, quant=quant
    )
    mlp = model.mlps[0]
    assert mlp.experts.eplb_state is None
    experts = mlp.experts.routed_experts
    for name in ("w13_weight", "w2_weight"):
        param = getattr(experts, name)
        param.fill_(-1)
        checkpoint = (
            torch.arange(256).view(-1, 1, 1).expand(256, *param.shape[1:]).bfloat16()
        )
        mlp.load_expert_weight(f"experts.{name}", checkpoint)
        assert torch.equal(param[:84], checkpoint[172:])
    mlp.finalize_load()
    for param in experts.get_expert_weights():
        assert torch.count_nonzero(param[84:]) == 0
    model._init_moe(config, model.mlps)
    assert model.num_physical_experts == 258
    assert model.num_local_physical_experts == experts.local_num_experts == 86
    if mode == "mixed":
        balanced = model.mlps[1]
        balanced.load_expert_weight("experts.w2_weight_scale", torch.arange(256))
        balanced.finalize_load()
        assert model.num_redundant_experts == 2
        assert balanced.experts.routed_experts.w2_weight_scale[-2:].tolist() == [0, 1]
    else:
        assert model.num_redundant_experts == 0


@pytest.mark.parametrize("count, expected", [(5, [5, 5]), (4, [1, 1])])
def test_padding_keeps_scales_finite_on_partial_and_empty_ranks(
    make_moe, count, expected
):
    model, _ = make_moe(
        count,
        ep_size=3,
        rank=2,
        enabled=False,
        quant=fp8.Fp8Config(activation_scheme="static"),
    )
    mlp = model.mlps[0]
    mlp.load_expert_weight("experts.w2_input_scale", torch.arange(1, count + 1))
    mlp.finalize_load()
    assert mlp.experts.routed_experts.w2_input_scale.tolist() == expected


def _register(model):
    logical = torch.arange(4).repeat(model.num_moe_layers, 1)
    model.set_eplb_state(
        torch.zeros_like(logical), logical.unsqueeze(-1), torch.ones_like(logical)
    )
    return logical


@pytest.mark.parametrize(
    "quant",
    [
        fp8.Fp8Config(ignored_layers=["model.layers.2.mlp.experts"]),
        _compressed(),
        _compressed(ignore=True),
    ],
    ids=["native-ignore", "compressed-target", "compressed-ignore"],
)
def test_only_resolved_fp8_weights_and_scales_rotate(make_moe, quant):
    model, config = make_moe(quant=quant)
    excluded, eligible = model.mlps
    assert len(list(excluded.experts.get_expert_weights())) == 2
    assert excluded.experts.eplb_state is None
    model._init_moe(config, model.mlps)
    assert model.moe_layers == [eligible.experts]
    experts = eligible.experts.routed_experts
    expected = {}
    for i, (name, param) in enumerate(experts.named_parameters()):
        rows = torch.arange(1, 5, dtype=torch.float32) + i * 4
        data = rows.view(4, *([1] * (param.ndim - 1))).expand_as(param)
        eligible.load_expert_weight(f"experts.{name}", data)
        expected[name] = data.roll(1, 0)
    logical = _register(model)
    assert len(model.expert_weights[0]) == 4
    rearrange_expert_weights_inplace(
        logical,
        logical.roll(1, 1),
        model.expert_weights,
        [torch.empty_like(w) for w in model.expert_weights[0]],
        torch.distributed.ProcessGroup(0, 1),
        Mock(needs_recv_rows=False),
    )
    for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
        assert torch.equal(getattr(experts, name).float(), expected[name])


@pytest.mark.parametrize("change", ["count", "shape", "dtype"])
def test_incompatible_layout_rejected_before_registration(make_moe, change):
    model, config = make_moe(quant=fp8.Fp8Config())
    model._init_moe(config, model.mlps)
    experts = model.moe_layers[1].routed_experts
    if change == "count":
        del experts.w2_weight_scale
    elif change == "shape":
        experts.w2_weight_scale = torch.nn.Parameter(torch.ones(4, 2))
    else:
        experts.w2_weight_scale = torch.nn.Parameter(torch.ones(4, dtype=torch.float16))
    with pytest.raises(ValueError, match="layout"):
        _register(model)
    assert not model.expert_weights


def test_elastic_ep_rejects_excluded_moe(make_moe):
    model, config = make_moe(quant=_compressed())
    config.parallel_config.enable_elastic_ep = True
    with pytest.raises(ValueError, match="Elastic EP"):
        model._init_moe(config, model.mlps)


def test_eplb_rejects_weight_transfer_before_engine_start(make_moe):
    model, config = make_moe()
    config.weight_transfer_config = WeightTransferConfig(backend="inproc")
    with pytest.raises(ValueError, match="weight transfer"):
        model._init_moe(config, model.mlps)


@pytest.mark.parametrize("checkpoint", [True, False])
def test_reject_reload_before_any_write_after_rebalance(make_moe, checkpoint):
    model, config = make_moe()
    model._init_moe(config, model.mlps)
    model.first = torch.nn.Parameter(torch.ones(1), requires_grad=False)
    model.first.fill_on_reload = True
    record_checkpoint_layout(model)
    logical = _register(model)
    logical.copy_(logical.roll(1, 1))
    weights = [("first", torch.zeros(1))]
    with pytest.raises(RuntimeError, match="EPLB"):
        reload_weights(config, model, weights, None, checkpoint)
    assert not direct_reload_active(model)
    with pytest.raises(RuntimeError, match="EPLB"):
        model.load_weights(weights)
    with pytest.raises(RuntimeError, match="EPLB"):
        model.mlps[0].load_expert_weight("experts.w2_weight", torch.zeros(4, 8, 8))
    assert model.first.item() == 1


def _small_inkling_config(config):
    text_config = getattr(config, "text_config", config)
    text_config.update(
        {
            "num_hidden_layers": 4,
            "dense_mlp_idx": 1,
            "local_layer_ids": [0, 1, 2],
            "hidden_size": 1024,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "swa_num_attention_heads": 8,
            "swa_num_key_value_heads": 8,
            "swa_head_dim": 128,
            "intermediate_size": 256,
            "dense_intermediate_size": 1024,
            "n_routed_experts": NUM_EXPERTS,
            "num_experts_per_tok": 6,
        }
    )
    return config


def _eplb_registration(model) -> tuple[int, int, int, int, bool] | None:
    from vllm.model_executor.models.interfaces import get_mixture_of_experts_model

    moe_model = get_mixture_of_experts_model(model)
    if moe_model is None:
        return None
    return (
        moe_model.num_moe_layers,
        moe_model.num_logical_experts,
        moe_model.num_redundant_experts,
        moe_model.num_local_physical_experts,
        len(moe_model.moe_layers) == moe_model.num_moe_layers
        and all(layer.eplb_state is not None for layer in moe_model.moe_layers),
    )


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="Inkling-NVFP4 needs SM100-family GPUs.",
)
@multi_gpu_test(num_gpus=NUM_GPUS)
def test_inkling_registers_with_eplb(vllm_runner, enable_pickle):
    """Inkling exposes its MoE layers and redundant slots to EPLB."""
    with vllm_runner(
        "thinkingmachines/Inkling-NVFP4",
        trust_remote_code=True,
        load_format="dummy",
        hf_overrides=_small_inkling_config,
        tensor_parallel_size=NUM_GPUS,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config={
            "num_redundant_experts": 2 * NUM_GPUS,
            "use_async": False,
            "communicator": "torch_nccl",
        },
        max_model_len=1024,
        enforce_eager=True,
        language_model_only=True,
    ) as runner:
        registrations = runner.apply_model(_eplb_registration)

    assert all(r == registrations[0] for r in registrations)
    num_moe_layers, *experts = registrations[0]
    assert num_moe_layers > 0
    assert experts == [NUM_EXPERTS, 2 * NUM_GPUS, NUM_EXPERTS // NUM_GPUS + 2, True]
