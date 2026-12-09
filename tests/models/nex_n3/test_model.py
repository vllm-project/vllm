# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest
import torch

from vllm.config import (
    CacheConfig,
    DeviceConfig,
    EPLBConfig,
    KernelConfig,
    ModelConfig,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.models.interfaces import supports_eagle3, supports_lora
from vllm.model_executor.models.registry import ModelRegistry
from vllm.models.deepseek_v4.nvidia.model import DeepseekV4ForCausalLM
from vllm.models.nex_n3.nvidia.compressor import NexN3Compressor
from vllm.models.nex_n3.nvidia.model import NexN3Model
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port
from vllm.utils.torch_utils import set_default_torch_dtype

pytestmark = pytest.mark.cpu_test


def _mini_nex_n3_config_dict() -> dict:
    return {
        "model_type": "nex_n3",
        "architectures": ["NexN3ForCausalLM"],
        "vocab_size": 256,
        "hidden_size": 128,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 128,
        "intermediate_size": 256,
        "moe_intermediate_size": 64,
        "first_k_dense_replace": 1,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "qk_rope_head_dim": 64,
        "q_lora_rank": 64,
        "o_groups": 2,
        "o_lora_rank": 64,
        "index_n_heads": 4,
        "index_head_dim": 64,
        "index_topk": 16,
        "hc_mult": 2,
        "expert_dtype": "bfloat16",
        "compress_ratios": [0, 4, 128],
        "num_hash_layers": 0,
        "sliding_window": 128,
        "swiglu_limit": 7.0,
        "max_position_embeddings": 256,
        "rope_theta": 10000.0,
        "compress_rope_theta": 160000.0,
        "rope_parameters": {
            "main": {"rope_type": "default", "rope_theta": 10000.0},
            "compress": {
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 64,
                "beta_fast": 32,
                "beta_slow": 1,
                "rope_theta": 160000.0,
            },
        },
        "torch_dtype": "bfloat16",
        "dtype": "bfloat16",
    }


def _build_mini_nex_n3_checkpoint_weights(
    model: torch.nn.Module,
) -> tuple[list[tuple[str, torch.Tensor]], dict[str, torch.Tensor]]:
    """Build checkpoint-named tensors covering every parameter of `model`."""
    weights: list[tuple[str, torch.Tensor]] = []
    sentinels: dict[str, torch.Tensor] = {}
    for idx, (name, param) in enumerate(model.named_parameters()):
        base_val = float((idx % 17) + 1) / 32.0
        ckpt = name.removeprefix("model.")
        if ckpt == "lm_head.weight":
            weights.append(
                ("head.weight", torch.full(param.shape, base_val, dtype=param.dtype))
            )
        elif ckpt == "embed_tokens.weight":
            weights.append(
                ("embed.weight", torch.full(param.shape, base_val, dtype=param.dtype))
            )
        elif ckpt.endswith(".ffn.gate.e_score_correction_bias"):
            weights.append(
                (
                    ckpt.replace(".ffn.gate.e_score_correction_bias", ".ffn.gate.bias"),
                    torch.full(param.shape, base_val, dtype=param.dtype),
                )
            )
        elif ckpt.endswith(".ffn.down_proj.weight"):
            tensor = torch.full(param.shape, base_val, dtype=param.dtype)
            sentinels[name] = tensor
            weights.append((ckpt.replace(".ffn.down_proj.", ".ffn.w2."), tensor))
        elif ckpt.endswith(".shared_experts.down_proj.weight"):
            weights.append(
                (
                    ckpt.replace(".shared_experts.down_proj.", ".shared_experts.w2."),
                    torch.full(param.shape, base_val, dtype=param.dtype),
                )
            )
        elif ckpt.endswith(".gate_up_proj.weight"):
            half = param.shape[0] // 2
            w1 = torch.full((half, param.shape[1]), base_val, dtype=param.dtype)
            w3 = torch.full((half, param.shape[1]), base_val + 0.5, dtype=param.dtype)
            weights.append((ckpt.replace(".gate_up_proj.", ".w1."), w1))
            weights.append((ckpt.replace(".gate_up_proj.", ".w3."), w3))
        elif ckpt.endswith(".attn.fused_wqa_wkv.weight"):
            q_rank = model.config.q_lora_rank
            wqa = torch.full((q_rank, param.shape[1]), base_val, dtype=param.dtype)
            wkv = torch.full(
                (param.shape[0] - q_rank, param.shape[1]),
                base_val + 0.25,
                dtype=param.dtype,
            )
            weights.append((ckpt.replace(".attn.fused_wqa_wkv.", ".attn.wq_a."), wqa))
            weights.append((ckpt.replace(".attn.fused_wqa_wkv.", ".attn.wkv."), wkv))
        elif ckpt.endswith(".compressor.fused_wkv_wgate.weight"):
            half = param.shape[0] // 2
            wkv = torch.full((half, param.shape[1]), base_val, dtype=param.dtype)
            wgate = torch.full(
                (half, param.shape[1]), base_val + 0.25, dtype=param.dtype
            )
            weights.append(
                (ckpt.replace(".compressor.fused_wkv_wgate.", ".compressor.wkv."), wkv)
            )
            weights.append(
                (
                    ckpt.replace(".compressor.fused_wkv_wgate.", ".compressor.wgate."),
                    wgate,
                )
            )
        elif ckpt.endswith(".experts.routed_experts.w13_weight"):
            prefix = ckpt.removesuffix(".experts.routed_experts.w13_weight")
            half = param.shape[1] // 2
            for e in range(param.shape[0]):
                w1 = torch.full(
                    (half, param.shape[2]), base_val + e * 0.125, dtype=param.dtype
                )
                w3 = torch.full(
                    (half, param.shape[2]),
                    base_val + e * 0.125 + 0.0625,
                    dtype=param.dtype,
                )
                sentinels[f"model.{prefix}.e{e}.w1"] = w1
                sentinels[f"model.{prefix}.e{e}.w3"] = w3
                weights.append((f"{prefix}.experts.{e}.w1.weight", w1))
                weights.append((f"{prefix}.experts.{e}.w3.weight", w3))
        elif ckpt.endswith(".experts.routed_experts.w2_weight"):
            prefix = ckpt.removesuffix(".experts.routed_experts.w2_weight")
            for e in range(param.shape[0]):
                w2 = torch.full(param.shape[1:], base_val + e * 0.25, dtype=param.dtype)
                sentinels[f"model.{prefix}.e{e}.w2"] = w2
                weights.append((f"{prefix}.experts.{e}.w2.weight", w2))
        else:
            weights.append((ckpt, torch.full(param.shape, base_val, dtype=param.dtype)))
    return weights, sentinels


def test_nex_n3_entrypoint_loads_native_config_and_weights(tmp_path, monkeypatch):
    """End-to-end registry resolution, model init, mixed dtypes, and weight loading."""
    (tmp_path / "config.json").write_text(json.dumps(_mini_nex_n3_config_dict()))
    model_config = ModelConfig(
        model=str(tmp_path),
        max_model_len=256,
        dtype="bfloat16",
        trust_remote_code=False,
    )
    vllm_config = VllmConfig(
        model_config=model_config,
        cache_config=CacheConfig(block_size=16, cache_dtype="bfloat16"),
        device_config=DeviceConfig(device="cpu"),
        parallel_config=ParallelConfig(),
        kernel_config=KernelConfig(enable_jit_warmup=False),
    )
    model_cls, _ = ModelRegistry.resolve_model_cls(
        model_config.architectures, model_config
    )
    assert model_cls.__name__ == "NexN3ForCausalLM"
    assert not supports_lora(model_cls)
    assert not supports_eagle3(model_cls)
    assert supports_lora(DeepseekV4ForCausalLM)
    assert supports_eagle3(DeepseekV4ForCausalLM)

    monkeypatch.setattr(current_platform, "device_type", "cpu")
    monkeypatch.setattr(current_platform, "is_cpu", lambda: True)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: None)
    monkeypatch.setattr(torch.cuda, "Event", lambda: None)

    port = get_open_port()
    try:
        with (
            set_current_vllm_config(vllm_config),
            set_default_torch_dtype(torch.bfloat16),
        ):
            init_distributed_environment(
                1, 0, f"tcp://127.0.0.1:{port}", 0, backend="gloo"
            )
            initialize_model_parallel(1, 1)
            model = model_cls(vllm_config=vllm_config, prefix="")

        params = dict(model.named_parameters())
        assert params["model.hc_head_fn"].dtype == torch.float32
        assert params["model.layers.0.hc_attn_fn"].dtype == torch.float32
        assert params["model.layers.0.attn.attn_sink"].dtype == torch.float32
        assert params["model.layers.1.ffn.gate.e_score_correction_bias"].dtype == (
            torch.float32
        )
        assert params["model.layers.1.ffn.gate.weight"].dtype == torch.bfloat16
        assert params["model.layers.1.attn.compressor.ape"].dtype == torch.bfloat16
        assert (
            params["model.layers.1.attn.compressor.fused_wkv_wgate.weight"].dtype
            == torch.bfloat16
        )
        assert (
            params["model.layers.1.ffn.experts.routed_experts.w13_weight"].dtype
            == torch.bfloat16
        )

        weights, sentinels = _build_mini_nex_n3_checkpoint_weights(model)
        loaded = model.load_weights(weights)
        assert loaded == set(params.keys())

        torch.testing.assert_close(
            params["model.layers.0.ffn.down_proj.weight"],
            sentinels["model.layers.0.ffn.down_proj.weight"],
            atol=0,
            rtol=0,
        )
        w13 = params["model.layers.1.ffn.experts.routed_experts.w13_weight"]
        w2 = params["model.layers.1.ffn.experts.routed_experts.w2_weight"]
        half = w13.shape[1] // 2
        for e in range(4):
            torch.testing.assert_close(
                w13[e, :half], sentinels[f"model.layers.1.ffn.e{e}.w1"], atol=0, rtol=0
            )
            torch.testing.assert_close(
                w13[e, half:], sentinels[f"model.layers.1.ffn.e{e}.w3"], atol=0, rtol=0
            )
            torch.testing.assert_close(
                w2[e], sentinels[f"model.layers.1.ffn.e{e}.w2"], atol=0, rtol=0
            )
    finally:
        cleanup_dist_env_and_memory()


def test_nex_n3_cuda_guards_reject_pre_sm90_and_unsupported_compressor(
    tmp_path, monkeypatch
):
    """Pre-SM90 CUDA GPUs and unsupported compressor shapes fail fast at init."""
    (tmp_path / "config.json").write_text(json.dumps(_mini_nex_n3_config_dict()))
    model_config = ModelConfig(
        model=str(tmp_path),
        max_model_len=256,
        dtype="bfloat16",
        trust_remote_code=False,
    )
    vllm_config = VllmConfig(
        model_config=model_config,
        cache_config=CacheConfig(block_size=16, cache_dtype="bfloat16"),
        device_config=DeviceConfig(device="cpu"),
        parallel_config=ParallelConfig(),
    )

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "has_device_capability", lambda cap: False)
    with pytest.raises(NotImplementedError, match="SM90"):
        NexN3Model(vllm_config=vllm_config, prefix="model")

    monkeypatch.setattr(current_platform, "has_device_capability", lambda cap: True)
    with pytest.raises(NotImplementedError, match="compress_ratio=64"):
        NexN3Compressor(
            vllm_config=vllm_config,
            compress_ratio=64,
            hidden_size=128,
            head_dim=512,
            rope_head_dim=64,
            rms_norm_eps=1e-6,
            prefix="model.layers.0.attn.compressor",
        )


def test_nex_n3_parallel_guards_and_sp_wiring(tmp_path, monkeypatch):
    """Allow TP>1+EP (with SP), DP>1 without EP, and fixed-EP EPLB; reject DCP."""
    (tmp_path / "config.json").write_text(json.dumps(_mini_nex_n3_config_dict()))
    model_config = ModelConfig(
        model=str(tmp_path),
        max_model_len=256,
        dtype="bfloat16",
        trust_remote_code=False,
    )
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "has_device_capability", lambda cap: True)
    monkeypatch.setattr(current_platform, "supports_eplb", lambda: True)
    monkeypatch.setattr(current_platform, "device_count", lambda: 8, raising=False)

    def make_config(**parallel_kwargs):
        return VllmConfig(
            model_config=model_config,
            cache_config=CacheConfig(block_size=16, cache_dtype="bfloat16"),
            device_config=DeviceConfig(device="cpu"),
            parallel_config=ParallelConfig(**parallel_kwargs),
            kernel_config=KernelConfig(enable_jit_warmup=False),
        )

    with pytest.raises(NotImplementedError, match="DCP"):
        NexN3Model(
            vllm_config=make_config(
                tensor_parallel_size=2, decode_context_parallel_size=2
            ),
            prefix="model",
        )

    elastic_cfg = make_config(
        data_parallel_size=2, enable_expert_parallel=True, enable_eplb=True
    )
    elastic_cfg.parallel_config.enable_elastic_ep = True
    with pytest.raises(NotImplementedError, match="fixed EP group"):
        NexN3Model(vllm_config=elastic_cfg, prefix="model")

    # Verify allowed configs pass NexN3Model guards before reaching super().__init__.
    seen: list[tuple[int, int, bool, bool]] = []

    def fake_super_init(self, *, vllm_config, prefix=""):
        p = vllm_config.parallel_config
        seen.append(
            (
                p.tensor_parallel_size,
                p.data_parallel_size,
                p.enable_expert_parallel,
                p.enable_eplb,
            )
        )

    monkeypatch.setattr(
        "vllm.models.deepseek_v4.nvidia.model.DeepseekV4Model.__init__",
        fake_super_init,
    )
    NexN3Model(
        vllm_config=make_config(
            tensor_parallel_size=2,
            data_parallel_size=2,
            enable_expert_parallel=True,
            enable_eplb=True,
        ),
        prefix="model",
    )
    NexN3Model(
        vllm_config=make_config(
            tensor_parallel_size=1,
            data_parallel_size=2,
            enable_expert_parallel=False,
        ),
        prefix="model",
    )
    assert seen == [(2, 2, True, True), (1, 2, False, False)]


def _eplb_redundant_worker(rank: int, model_dir: str, port: int) -> None:
    """Worker verifying real EP=2 + EPLB redundant-expert weight loading."""
    current_platform.is_cuda = lambda: False  # type: ignore[method-assign]
    current_platform.is_cuda_alike = lambda: False  # type: ignore[method-assign]
    current_platform.supports_eplb = lambda: True  # type: ignore[method-assign]

    model_config = ModelConfig(
        model=model_dir,
        max_model_len=256,
        dtype="bfloat16",
        trust_remote_code=False,
    )
    vllm_config = VllmConfig(
        model_config=model_config,
        cache_config=CacheConfig(block_size=16, cache_dtype="bfloat16"),
        device_config=DeviceConfig(device="cpu"),
        parallel_config=ParallelConfig(
            tensor_parallel_size=2,
            enable_expert_parallel=True,
            all2all_backend="allgather_reducescatter",
            enable_eplb=True,
            eplb_config=EPLBConfig(num_redundant_experts=6),
        ),
        kernel_config=KernelConfig(enable_jit_warmup=False),
    )
    model_cls, _ = ModelRegistry.resolve_model_cls(
        model_config.architectures, model_config
    )

    current_platform.device_type = "cpu"
    current_platform.is_cpu = lambda: True  # type: ignore[method-assign]
    current_platform.get_device_communicator_cls = (  # type: ignore[method-assign]
        lambda: (
            "vllm.distributed.device_communicators."
            "base_device_communicator.DeviceCommunicatorBase"
        )
    )
    torch.cuda.Stream = lambda: None  # type: ignore[misc,assignment]
    torch.cuda.Event = lambda: None  # type: ignore[misc,assignment]

    try:
        with (
            set_current_vllm_config(vllm_config),
            set_default_torch_dtype(torch.bfloat16),
        ):
            init_distributed_environment(
                2, rank, f"tcp://127.0.0.1:{port}", rank, backend="gloo"
            )
            initialize_model_parallel(tensor_model_parallel_size=2)
            model = model_cls(vllm_config=vllm_config, prefix="")

        param_name = "model.layers.1.ffn.experts.routed_experts.w13_weight"
        w13 = dict(model.named_parameters())[param_name]
        # 4 logical experts + 6 redundant across EP2 => 5 local physical slots.
        assert w13.shape[0] == 5
        w13.data.fill_(-1.0)

        half = w13.shape[1] // 2
        expected = torch.full((half, w13.shape[2]), 3.5, dtype=w13.dtype)
        loaded = model.load_weights([("layers.1.ffn.experts.0.w1.weight", expected)])

        assert param_name in loaded
        # Logical expert 0 maps to physical slots 0, 4 (rank 0) and 8 (rank 1).
        expected_slots = (0, 4) if rank == 0 else (3,)
        sentinel = torch.full_like(expected, -1.0)
        for slot in range(w13.shape[0]):
            target = expected if slot in expected_slots else sentinel
            torch.testing.assert_close(w13[slot, :half], target, atol=0, rtol=0)
    finally:
        cleanup_dist_env_and_memory()


@pytest.mark.skipif(
    current_platform.is_cpu(),
    reason="Standalone CPU runner rejects EPLB in VllmConfig",
)
def test_nex_n3_loads_all_local_eplb_redundant_experts(tmp_path):
    """Real EP2+EPLB model loads every local physical replica of an expert."""
    (tmp_path / "config.json").write_text(json.dumps(_mini_nex_n3_config_dict()))
    torch.multiprocessing.spawn(
        _eplb_redundant_worker,
        args=(str(tmp_path), get_open_port()),
        nprocs=2,
        join=True,
    )
