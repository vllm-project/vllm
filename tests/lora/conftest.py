# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import tempfile
from collections import OrderedDict
from dataclasses import replace
from importlib import reload
from itertools import count
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn
from transformers import PreTrainedConfig

from vllm.config.lora import LoRAConfig
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.lora.layers import FusedMoE3DWithLoRA, FusedMoEWithLoRA
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
    FusedTopKRouter,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.interfaces import SupportsLoRA
from vllm.platforms import current_platform
from vllm.transformers_utils.repo_utils import hf_api


@pytest.fixture
def moe_lora_layer():
    """Construct a real local MoE layer with explicit TP/EP storage metadata."""
    layer_ids = count()

    def create(layout="gated", parallel="none", device="cpu"):
        cls = FusedMoE3DWithLoRA if layout.startswith("3d") else FusedMoEWithLoRA
        pc = FusedMoEParallelConfig.make_no_parallel()
        if parallel in ("tp", "sharded"):
            pc = replace(pc, tp_size=2, tp_rank=1)
        elif parallel == "ep":
            pc = replace(pc, ep_size=2, ep_rank=1, use_ep=True)
        moe_config = FusedMoEConfig(
            num_experts=4,
            experts_per_token=2,
            hidden_dim=16,
            intermediate_size=32,
            num_local_experts=2 if pc.use_ep else 4,
            num_logical_experts=4,
            activation=MoEActivation.SILU_NO_MUL
            if layout == "non_gated"
            else MoEActivation.SILU,
            device=device,
            routing_method=RoutingMethodType.Default,
            moe_parallel_config=pc,
            in_dtype=torch.float32,
            is_lora_enabled=True,
            moe_backend="triton",
            max_num_tokens=16,
        )
        layer_name = f"slot_test.experts_{next(layer_ids)}"
        with torch.device(device):
            expert_map = ExpertMapManager(
                max_num_batched_tokens=16,
                top_k=2,
                global_num_experts=4,
                num_redundant_experts=0,
                num_expert_group=None,
                moe_parallel_config=pc,
                placement_strategy="linear",
                enable_eplb=False,
            )
            experts = RoutedExperts(
                layer_name,
                torch.float32,
                moe_config,
                quant_config=None,
                expert_map_manager=expert_map,
                ckpt_up_proj_name=None if layout == "non_gated" else "up_proj",
            )
            experts.quant_method.process_weights_after_loading(experts)
            runner = MoERunner(
                layer_name,
                moe_config,
                FusedTopKRouter(top_k=2, global_num_experts=4),
                experts,
            )
            layer = cls(runner)
        layer.create_lora_weights(
            2,
            LoRAConfig(
                max_lora_rank=8,
                max_loras=2,
                lora_dtype=torch.float32,
                fully_sharded_loras=parallel == "sharded",
                enable_moe_shared_loras=layout == "shared",
            ),
            model_config=PreTrainedConfig(
                architectures=[
                    "GptOssForCausalLM"
                    if layout == "3d_interleaved"
                    else "Qwen3MoeForCausalLM"
                ]
            ),
        )
        return layer

    return create


@pytest.fixture()
def should_do_global_cleanup_after_test(request) -> bool:
    """Allow subdirectories to skip global cleanup by overriding this fixture.
    This can provide a ~10x speedup for non-GPU unit tests since they don't need
    to initialize torch.
    """
    return not request.node.get_closest_marker("skip_global_cleanup")


@pytest.fixture(autouse=True)
def cleanup_fixture(should_do_global_cleanup_after_test: bool):
    yield
    if should_do_global_cleanup_after_test:
        cleanup_dist_env_and_memory(shutdown_ray=True)


@pytest.fixture
def maybe_enable_lora_dual_stream(monkeypatch: pytest.MonkeyPatch):
    if current_platform.is_cuda():
        monkeypatch.setenv("VLLM_LORA_ENABLE_DUAL_STREAM", "1")
        import vllm.lora.layers.base_linear

        if not hasattr(vllm.lora.layers.base_linear, "lora_linear_async"):
            # Reload the module to ensure the environment variable takes effect.
            reload(vllm.lora.layers.base_linear)
    yield


@pytest.fixture
def dist_init():
    from tests.utils import ensure_current_vllm_config

    temp_file = tempfile.mkstemp()[1]

    backend = "gloo" if current_platform.is_tpu() else current_platform.dist_backend

    with ensure_current_vllm_config():
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"file://{temp_file}",
            local_rank=0,
            backend=backend,
        )
        initialize_model_parallel(1, 1)
        yield
    cleanup_dist_env_and_memory(shutdown_ray=True)


class DummyLoRAModel(nn.Sequential, SupportsLoRA):
    embedding_modules = {"lm_head": "lm_head"}


@pytest.fixture
def dummy_model(default_vllm_config) -> nn.Module:
    model = DummyLoRAModel(
        OrderedDict(
            [
                ("dense1", ColumnParallelLinear(764, 100)),
                ("dense2", RowParallelLinear(100, 50)),
                (
                    "layer1",
                    nn.Sequential(
                        OrderedDict(
                            [
                                ("dense1", ColumnParallelLinear(100, 10)),
                                ("dense2", RowParallelLinear(10, 50)),
                            ]
                        )
                    ),
                ),
                ("act2", nn.ReLU()),
                ("output", ColumnParallelLinear(50, 10)),
                ("outact", nn.Sigmoid()),
                # Special handling for lm_head & sampler
                ("lm_head", ParallelLMHead(32064, 10)),
                ("logits_processor", LogitsProcessor(32064)),
            ]
        )
    )
    model.config = MagicMock()
    model.unpadded_vocab_size = 32064
    return model


@pytest.fixture
def dummy_model_gate_up(default_vllm_config) -> nn.Module:
    model = DummyLoRAModel(
        OrderedDict(
            [
                ("dense1", ColumnParallelLinear(764, 100)),
                ("dense2", RowParallelLinear(100, 50)),
                (
                    "layer1",
                    nn.Sequential(
                        OrderedDict(
                            [
                                ("dense1", ColumnParallelLinear(100, 10)),
                                ("dense2", RowParallelLinear(10, 50)),
                            ]
                        )
                    ),
                ),
                ("act2", nn.ReLU()),
                ("gate_up_proj", MergedColumnParallelLinear(50, [5, 5])),
                ("outact", nn.Sigmoid()),
                # Special handling for lm_head & sampler
                ("lm_head", ParallelLMHead(32064, 10)),
                ("logits_processor", LogitsProcessor(32064)),
            ]
        )
    )
    model.config = MagicMock()
    model.packed_modules_mapping = {
        "gate_up_proj": [
            "gate_proj",
            "up_proj",
        ],
    }
    model.unpadded_vocab_size = 32064

    return model


@pytest.fixture(scope="session")
def mixtral_lora_files():
    # Note: this module has incorrect adapter_config.json to test
    # https://github.com/vllm-project/vllm/pull/5909/files.
    return hf_api().snapshot_download(repo_id="vllm-project/mixtral-lora")


@pytest.fixture(scope="session")
def chatglm3_lora_files():
    return hf_api().snapshot_download(repo_id="vllm-project/chatglm3-text2sql-spider")


@pytest.fixture(scope="session")
def baichuan_lora_files():
    return hf_api().snapshot_download(repo_id="vllm-project/baichuan7b-text2sql-spider")


@pytest.fixture(scope="session")
def baichuan_zero_lora_files():
    # all the lora_B weights are initialized to zero.
    return hf_api().snapshot_download(repo_id="vllm-project/baichuan7b-zero-init")


@pytest.fixture(scope="session")
def baichuan_regex_lora_files():
    return hf_api().snapshot_download(
        repo_id="vllm-project/baichuan-7b-lora-zero-regex"
    )


@pytest.fixture(scope="session")
def ilama_lora_files():
    return hf_api().snapshot_download(repo_id="vllm-project/ilama-text2sql-spider")


@pytest.fixture(scope="session")
def minicpmv_lora_files():
    return hf_api().snapshot_download(repo_id="vllm-project/minicpmv25-lora-pokemon")


@pytest.fixture(scope="session")
def qwen2vl_lora_files():
    return hf_api().snapshot_download(repo_id="vllm-project/qwen2-vl-lora-pokemon")


@pytest.fixture(scope="session")
def qwen25vl_lora_files():
    return hf_api().snapshot_download(repo_id="vllm-project/qwen25-vl-lora-pokemon")


@pytest.fixture(scope="session")
def qwen2vl_language_lora_files():
    return hf_api().snapshot_download(
        repo_id="vllm-project/qwen2vl-flickr-lora-language"
    )


@pytest.fixture(scope="session")
def qwen2vl_vision_tower_connector_lora_files():
    return hf_api().snapshot_download(
        repo_id="vllm-project/qwen2vl-flickr-lora-tower-connector"
    )


@pytest.fixture(scope="session")
def qwen2vl_vision_tower_lora_files():
    return hf_api().snapshot_download(repo_id="vllm-project/qwen2vl-flickr-lora-tower")


@pytest.fixture(scope="session")
def qwen25vl_vision_lora_files():
    return hf_api().snapshot_download(
        repo_id="vllm-project/qwen2.5-3b-vl-lora-vision-connector"
    )


@pytest.fixture(scope="session")
def qwen3vl_vision_lora_files():
    return hf_api().snapshot_download(
        repo_id="vllm-project/qwen3-4b-vl-lora-vision-connector"
    )


@pytest.fixture(scope="session")
def gemma4_vision_lora_files():
    return hf_api().snapshot_download(repo_id="vllm-project/gemma4-e2b-it-lora-pokemon")


@pytest.fixture(scope="session")
def qwen3_meowing_lora_files():
    """Download Qwen3 Meow LoRA files once per test session."""
    return hf_api().snapshot_download(repo_id="vllm-project/Qwen3-0.6B-Meow-LoRA")


@pytest.fixture(scope="session")
def qwen3_woofing_lora_files():
    """Download Qwen3 Woof LoRA files once per test session."""
    return hf_api().snapshot_download(repo_id="vllm-project/Qwen3-0.6B-Woof-LoRA")


@pytest.fixture(scope="session")
def qwen3_guard_star_trek_lora_files():
    return hf_api().snapshot_download(
        repo_id="vllm-project/Qwen3Guard-StarTrek-Classification-0.6B",
        allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
    )


@pytest.fixture(scope="session")
def qwen3_guard_new_zealand_lora_files():
    return hf_api().snapshot_download(
        repo_id="vllm-project/Qwen3Guard-NewZealand-Classification-0.6B",
        allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
    )


@pytest.fixture(scope="session")
def skywork_qwen3_reward_lora_files():
    return hf_api().snapshot_download(
        repo_id="vllm-project/skywork-qwen3-0.6b-reward-lora",
        allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
    )


@pytest.fixture(scope="session")
def deepseekv2_lora_files():
    return hf_api().snapshot_download(
        repo_id="vllm-project/DeepSeek-V2-Lite-Chat-All-LoRA"
    )


@pytest.fixture(scope="session")
def gptoss20b_lora_files():
    return hf_api().snapshot_download(
        repo_id="vllm-project/gpt-oss-20b-lora-adapter-text2sql"
    )


@pytest.fixture(scope="session")
def qwen3moe_lora_files():
    return hf_api().snapshot_download(repo_id="vllm-project/qwen3-moe-text2sql-spider")


@pytest.fixture(scope="session")
def olmoe_lora_files():
    return hf_api().snapshot_download(
        repo_id="vllm-project/olmoe-instruct-text2sql-spider"
    )


@pytest.fixture(scope="session")
def qwen3_lora_files():
    return hf_api().snapshot_download(repo_id="vllm-project/self_cognition_Alice")


@pytest.fixture(scope="session")
def llama32_lora_huggingface_id():
    # huggingface repo id is used to test lora runtime downloading.
    return "vllm-project/llama32-3b-text2sql-spider"


@pytest.fixture(scope="session")
def llama32_lora_files(llama32_lora_huggingface_id):
    return hf_api().snapshot_download(repo_id=llama32_lora_huggingface_id)


@pytest.fixture(scope="session")
def whisper_lora_files():
    return hf_api().snapshot_download(
        repo_id="vllm-project/whisper-small-mandarin-lora"
    )


@pytest.fixture(scope="session")
def qwen35_text_lora_files():
    return hf_api().snapshot_download(
        repo_id="vllm-project/qwen35-4b-text-only-sql-lora"
    )


@pytest.fixture(scope="session")
def qwen35_vl_lora_files():
    return hf_api().snapshot_download(
        repo_id="vllm-project/qwen35-4b-all-linear-pokemon-lora"
    )


@pytest.fixture(scope="session")
def qwen36_moe_2d_lora_files():
    return hf_api().snapshot_download(
        repo_id="vllm-project/qwen36-35ba3b-2d-weights-poken-lora"
    )


@pytest.fixture(scope="session")
def qwen36_moe_3d_lora_files():
    return hf_api().snapshot_download(
        repo_id="vllm-project/qwen36-35ba3b-moe-all-linear-poken-lora"
    )


@pytest.fixture
def reset_default_device():
    """Some tests, such as `test_punica_ops.py`, explicitly set the
    default device, which can affect subsequent tests. Adding this fixture
    helps avoid this problem.
    """
    original_device = torch.get_default_device()
    yield
    torch.set_default_device(original_device)
