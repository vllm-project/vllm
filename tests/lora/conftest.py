# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import tempfile
from collections import OrderedDict
from importlib import reload
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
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
    return hf_api().snapshot_download(repo_id="vllm/mixtral-lora")


@pytest.fixture(scope="session")
def chatglm3_lora_files():
    return hf_api().snapshot_download(repo_id="vllm/chatglm3-text2sql-spider")


@pytest.fixture(scope="session")
def baichuan_lora_files():
    return hf_api().snapshot_download(repo_id="vllm/baichuan7b-text2sql-spider")


@pytest.fixture(scope="session")
def baichuan_zero_lora_files():
    # all the lora_B weights are initialized to zero.
    return hf_api().snapshot_download(repo_id="vllm/baichuan7b-zero-init")


@pytest.fixture(scope="session")
def baichuan_regex_lora_files():
    return hf_api().snapshot_download(repo_id="vllm/baichuan-7b-lora-zero-regex")


@pytest.fixture(scope="session")
def ilama_lora_files():
    return hf_api().snapshot_download(repo_id="vllm/ilama-text2sql-spider")


@pytest.fixture(scope="session")
def minicpmv_lora_files():
    return hf_api().snapshot_download(repo_id="vllm/minicpmv25-lora-pokemon")


@pytest.fixture(scope="session")
def qwen2vl_lora_files():
    return hf_api().snapshot_download(repo_id="vllm/qwen2-vl-lora-pokemon")


@pytest.fixture(scope="session")
def qwen25vl_lora_files():
    return hf_api().snapshot_download(repo_id="vllm/qwen25-vl-lora-pokemon")


@pytest.fixture(scope="session")
def qwen2vl_language_lora_files():
    return hf_api().snapshot_download(repo_id="vllm/qwen2vl-flickr-lora-language")


@pytest.fixture(scope="session")
def qwen2vl_vision_tower_connector_lora_files():
    return hf_api().snapshot_download(
        repo_id="vllm/qwen2vl-flickr-lora-tower-connector"
    )


@pytest.fixture(scope="session")
def qwen2vl_vision_tower_lora_files():
    return hf_api().snapshot_download(repo_id="vllm/qwen2vl-flickr-lora-tower")


@pytest.fixture(scope="session")
def qwen25vl_vision_lora_files():
    return hf_api().snapshot_download(
        repo_id="vllm/qwen2.5-3b-vl-lora-vision-connector"
    )


@pytest.fixture(scope="session")
def qwen3vl_vision_lora_files():
    return hf_api().snapshot_download(repo_id="vllm/qwen3-4b-vl-lora-vision-connector")


@pytest.fixture(scope="session")
def gemma4_vision_lora_files():
    return hf_api().snapshot_download(repo_id="vllm/gemma4-e2b-it-lora-pokemon")


@pytest.fixture(scope="session")
def paddleocr_vl_tower_connector_lora_files(tmp_path_factory):
    """Write a tiny projector-only PEFT adapter (no Hub download).

    Shapes match PaddleOCR-VL-1.6 @ c5630aba… (vision 1152, merge 2×2,
    text 1024). Non-zero B weights so greedy decode can differ from base.
    """
    rank = 8
    vision_hidden = 1152
    merge = 2
    text_hidden = 1024
    projector_hidden = vision_hidden * merge * merge

    root = tmp_path_factory.mktemp("paddleocr_vl_tower_connector_lora")
    adapter_config = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": 16,
        "lora_dropout": 0.0,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": ["linear_1", "linear_2"],
        "base_model_name_or_path": "PaddlePaddle/PaddleOCR-VL-1.6",
    }
    (root / "adapter_config.json").write_text(
        json.dumps(adapter_config, indent=2),
        encoding="utf-8",
    )

    torch.manual_seed(0)
    tensors: dict[str, torch.Tensor] = {}
    # PEFT keys as trained against the native transformers class:
    # model.projector.* → vLLM mlp_AR.* via hf_to_vllm_mapper.
    for name, in_f, out_f in (
        ("linear_1", projector_hidden, projector_hidden),
        ("linear_2", projector_hidden, text_hidden),
    ):
        prefix = f"base_model.model.model.projector.{name}"
        tensors[f"{prefix}.lora_A.weight"] = torch.randn(
            rank, in_f, dtype=torch.float16
        )
        tensors[f"{prefix}.lora_B.weight"] = (
            torch.randn(out_f, rank, dtype=torch.float16) * 0.1
        )
    save_file(tensors, str(root / "adapter_model.safetensors"))
    return str(root)


@pytest.fixture(scope="session")
def qwen3_meowing_lora_files():
    """Download Qwen3 Meow LoRA files once per test session."""
    return hf_api().snapshot_download(repo_id="vllm/Qwen3-0.6B-Meow-LoRA")


@pytest.fixture(scope="session")
def qwen3_woofing_lora_files():
    """Download Qwen3 Woof LoRA files once per test session."""
    return hf_api().snapshot_download(repo_id="vllm/Qwen3-0.6B-Woof-LoRA")


@pytest.fixture(scope="session")
def qwen3_guard_star_trek_lora_files():
    return hf_api().snapshot_download(
        repo_id="vllm/Qwen3Guard-StarTrek-Classification-0.6B",
        allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
    )


@pytest.fixture(scope="session")
def qwen3_guard_new_zealand_lora_files():
    return hf_api().snapshot_download(
        repo_id="vllm/Qwen3Guard-NewZealand-Classification-0.6B",
        allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
    )


@pytest.fixture(scope="session")
def skywork_qwen3_reward_lora_files():
    return hf_api().snapshot_download(
        repo_id="vllm/skywork-qwen3-0.6b-reward-lora",
        allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
    )


@pytest.fixture(scope="session")
def deepseekv2_lora_files():
    return hf_api().snapshot_download(repo_id="vllm/DeepSeek-V2-Lite-Chat-All-LoRA")


@pytest.fixture(scope="session")
def gptoss20b_lora_files():
    return hf_api().snapshot_download(repo_id="vllm/gpt-oss-20b-lora-adapter-text2sql")


@pytest.fixture(scope="session")
def qwen3moe_lora_files():
    return hf_api().snapshot_download(repo_id="vllm/qwen3-moe-text2sql-spider")


@pytest.fixture(scope="session")
def olmoe_lora_files():
    return hf_api().snapshot_download(repo_id="vllm/olmoe-instruct-text2sql-spider")


@pytest.fixture(scope="session")
def qwen3_lora_files():
    return hf_api().snapshot_download(repo_id="vllm/self_cognition_Alice")


@pytest.fixture(scope="session")
def llama32_lora_huggingface_id():
    # huggingface repo id is used to test lora runtime downloading.
    return "vllm/llama32-3b-text2sql-spider"


@pytest.fixture(scope="session")
def llama32_lora_files(llama32_lora_huggingface_id):
    return hf_api().snapshot_download(repo_id=llama32_lora_huggingface_id)


@pytest.fixture(scope="session")
def whisper_lora_files():
    return hf_api().snapshot_download(repo_id="vllm/whisper-small-mandarin-lora")


@pytest.fixture(scope="session")
def qwen35_text_lora_files():
    return hf_api().snapshot_download(repo_id="vllm/qwen35-4b-text-only-sql-lora")


@pytest.fixture(scope="session")
def qwen35_vl_lora_files():
    return hf_api().snapshot_download(repo_id="vllm/qwen35-4b-all-linear-pokemon-lora")


@pytest.fixture(scope="session")
def qwen36_moe_2d_lora_files():
    return hf_api().snapshot_download(
        repo_id="vllm/qwen36-35ba3b-2d-weights-poken-lora"
    )


@pytest.fixture(scope="session")
def qwen36_moe_3d_lora_files():
    return hf_api().snapshot_download(
        repo_id="vllm/qwen36-35ba3b-moe-all-linear-poken-lora"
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
