# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from pathlib import Path

import pytest
import torch

from tests.kernels.attention.test_rocm_aiter_unified_attn import (
    DEFAULT_ATOL,
    DEFAULT_RTOL,
    _make_case,
    _run_aiter_unified_attention,
)
from tests.v1.attention.test_attention_backends import MockAttentionLayer
from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_standard_kv_cache_spec,
    create_vllm_config,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backends.rocm_aiter_unified_attn import (
    RocmAiterUnifiedAttentionImpl,
    RocmAiterUnifiedAttentionMetadataBuilder,
)

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm-specific tests"
)

BATCH_SPEC = BatchSpec(seq_lens=[2048, 1024, 32], query_lens=[1, 1, 8])


def _make_builder(tmp_path: Path) -> RocmAiterUnifiedAttentionMetadataBuilder:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 512,
                "head_dim": 64,
                "intermediate_size": 1024,
                "max_position_embeddings": 8192,
                "model_type": "llama",
                "num_attention_heads": 8,
                "num_hidden_layers": 1,
                "num_key_value_heads": 8,
                "torch_dtype": "bfloat16",
                "vocab_size": 128,
            }
        )
    )
    config = create_vllm_config(
        model_name=str(model_dir), max_model_len=8192, dtype=torch.bfloat16
    )
    spec = create_standard_kv_cache_spec(config)
    return RocmAiterUnifiedAttentionMetadataBuilder(
        spec, ["layer.0"], config, torch.device("cpu")
    )


def _make_impl() -> RocmAiterUnifiedAttentionImpl:
    return RocmAiterUnifiedAttentionImpl(
        num_heads=8,
        head_size=64,
        scale=64**-0.5,
        num_kv_heads=8,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )


@pytest.mark.parametrize("with_cpu_seq_lens", [True, False])
def test_mixed_batch_prefill_launch_uses_prefill_maximum(
    tmp_path: Path, with_cpu_seq_lens: bool
) -> None:
    builder = _make_builder(tmp_path)
    common = create_common_attn_metadata(BATCH_SPEC, 16, torch.device("cpu"))
    if not with_cpu_seq_lens:
        common.seq_lens_cpu_upper_bound = None
    metadata = builder.build(0, common)
    expected_prefill_max = 32 if with_cpu_seq_lens else 2048

    impl = _make_impl()
    launches = []
    impl.unified_attention = lambda **kwargs: launches.append(kwargs)
    query = torch.randn(10, 8, 64, dtype=torch.bfloat16)
    key_cache = torch.randn(16, 16, 8, 64, dtype=torch.bfloat16)
    value_cache = torch.randn_like(key_cache)
    kv_cache = torch.cat((key_cache, value_cache), dim=-1).transpose(1, 2)
    output = torch.empty_like(query)

    impl.forward(
        MockAttentionLayer(torch.device("cpu")),
        query,
        query,
        query,
        kv_cache,
        metadata,
        output,
    )

    assert len(launches) == 2
    decode_launch, prefill_launch = launches
    assert decode_launch["max_seqlen_k"] == 2048
    assert prefill_launch["max_seqlen_k"] == expected_prefill_max
    assert prefill_launch["max_seqlen_q"] == 8
    assert metadata.prefill_max_seqlen_k == expected_prefill_max


def test_cudagraph_capture_is_decode_only(tmp_path: Path) -> None:
    builder = _make_builder(tmp_path)
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[32, 2048], query_lens=[1, 1]),
        16,
        torch.device("cpu"),
    )

    metadata = builder.build_for_cudagraph_capture(common)

    assert metadata.num_decodes == 0
    assert metadata.prefill_max_seqlen_k is None
    assert metadata.seq_lens.tolist() == [1, 1]


@torch.inference_mode()
def test_prefill_only_maximum_preserves_output(tmp_path: Path) -> None:
    set_random_seed(0)
    case = _make_case(
        seq_lens=[(1, 2048), (1, 1024), (8, 32)],
        head_size=64,
        block_size=16,
        dtype=torch.bfloat16,
        num_blocks=512,
    )
    common = create_common_attn_metadata(BATCH_SPEC, 16, torch.device("cuda"))
    common.block_table_tensor = case["block_tables"]
    common.slot_mapping = torch.empty(10, dtype=torch.int64, device="cuda")
    metadata = _make_builder(tmp_path).build(0, common)
    assert metadata.prefill_max_seqlen_k == 32

    impl = _make_impl()
    kv_cache = torch.cat((case["key_cache"], case["value_cache"]), dim=-1).transpose(
        1, 2
    )
    output = torch.empty_like(case["query"])
    impl.forward(
        MockAttentionLayer(torch.device("cuda")),
        case["query"],
        case["query"],
        case["query"],
        kv_cache,
        metadata,
        output,
    )

    whole_step_prefill = dict(
        case,
        kernel_query=case["kernel_query"][2:],
        query=case["query"][2:],
        cu_seqlens_q=case["cu_seqlens_q"][2:] - 2,
        seq_lens_tensor=case["seq_lens_tensor"][2:],
        block_tables=case["block_tables"][2:],
        max_query_len=8,
        max_kv_len=2048,
    )
    reference = _run_aiter_unified_attention(whole_step_prefill)
    torch.testing.assert_close(
        output[2:], reference, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL
    )
