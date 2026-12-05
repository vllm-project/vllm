# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from transformers import LlamaConfig

from vllm.config import (
    CacheConfig,
    CompilationConfig,
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.utils import AttentionGroup

SEQ_LEN = 192
WINDOW = 128
HEAD_SIZE = 128
BLOCK_SIZE = 16


@pytest.fixture(scope="module")
def tiny_llama(tmp_path_factory):
    model_path = tmp_path_factory.mktemp("rswa-llama")
    LlamaConfig(
        vocab_size=128,
        hidden_size=HEAD_SIZE,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        max_position_embeddings=SEQ_LEN,
        architectures=["LlamaForCausalLM"],
    ).save_pretrained(model_path)
    return model_path


def _attention_config(model_path, window):
    return VllmConfig(
        model_config=ModelConfig(
            model=str(model_path),
            dtype="float16",
            hf_overrides={"rswa_window": window},
        ),
        scheduler_config=SchedulerConfig(
            max_model_len=SEQ_LEN,
            is_encoder_decoder=False,
            max_num_seqs=2,
            max_num_batched_tokens=SEQ_LEN,
        ),
        cache_config=CacheConfig(block_size=BLOCK_SIZE),
        compilation_config=CompilationConfig(
            mode=CompilationMode.NONE,
            cudagraph_mode=CUDAGraphMode.NONE,
            use_breakable_cudagraph=False,
        ),
    )


@pytest.mark.parametrize("for_capture", [False, True])
@pytest.mark.parametrize("window", [None, WINDOW])
@pytest.mark.parametrize("has_prompt_lens", [False, True])
def test_prepare_attn_stages_missing_rswa_lengths_for_capture(
    tiny_llama, for_capture, window, has_prompt_lens
):
    device = torch.device("cpu")
    config = _attention_config(tiny_llama, window)
    state = DefaultModelState(config, torch.nn.Identity(), None, device)
    buffers = InputBuffers(2, 2, device)
    batch = InputBatch.make_dummy(2, 2, buffers, max_query_len=1)
    if has_prompt_lens:
        batch.prompt_lens = torch.tensor([32, 64], dtype=torch.int32, device=device)

    layer_name = "model.layers.0.self_attn.attn"
    spec = AttentionSpec(
        block_size=BLOCK_SIZE, num_kv_heads=1, head_size=HEAD_SIZE, dtype=torch.float16
    )
    kv_group = KVCacheGroup.from_layers(
        {layer_name: FullAttentionManager.layer_config(spec)}
    )
    kv_config = KVCacheConfig(1, [], [kv_group])
    group = AttentionGroup(TritonAttentionBackend, [layer_name], spec, 0)
    group.create_metadata_builders(config, device)
    table = torch.zeros(2, SEQ_LEN // BLOCK_SIZE, dtype=torch.int32, device=device)
    slots = torch.full((1, 2), -1, dtype=torch.int64, device=device)
    metadata = state.prepare_attn(
        batch,
        CUDAGraphMode.FULL,
        (table,),
        slots,
        [[group]],
        kv_config,
        for_capture=for_capture,
    )[layer_name]

    if window is None or (not for_capture and not has_prompt_lens):
        assert metadata.rswa_prefix_lens is None
    else:
        assert metadata.rswa_prefix_lens is not None
        expected = [32, 64] if has_prompt_lens else [0, 0]
        torch.testing.assert_close(
            metadata.rswa_prefix_lens,
            torch.tensor(expected, dtype=torch.int32, device=device),
        )
