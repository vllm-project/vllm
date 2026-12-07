# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the XPU Qwen4Exp n-gram (PLE) embedding.

The shared n-gram id kernel is covered on XPU by
`test_ple.py::test_fused_ngram_ids_correctness`.
"""

from itertools import accumulate

import pytest
import torch
from transformers import Qwen4ExpTextConfig

from tests.utils import (
    init_test_distributed_environment,
    spawn_new_process_for_each_test,
)
from vllm.config import EngramConfig, VllmConfig, set_current_vllm_config
from vllm.models.qwen4_exp.xpu.ngram_embedding import Qwen4ExpNGramEmbedding
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.utils.network_utils import get_open_port
from vllm.v1.worker.xpu_model_runner import _torch_cuda_wrapper

pytestmark = pytest.mark.skipif(
    not current_platform.is_xpu() or not HAS_TRITON,
    reason="XPU PLE requires XPU and Triton",
)

DEVICE = "xpu:0"


def _build_ngram_embedding(
    *,
    cpu_offload: bool,
    ple_embedding_dtype: str | None = None,
    device: str = DEVICE,
) -> Qwen4ExpNGramEmbedding:
    vllm_config = VllmConfig()
    vllm_config.engram_config = EngramConfig(cpu_offload=cpu_offload)
    config = Qwen4ExpTextConfig(
        ngram_size=3,
        heads_per_ngram=1,
        ngram_vocab_size_base=5,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=2,
        ple_embed_dim=6,
        ple_embedding_dtype=ple_embedding_dtype,
        eos_token_id=0,
        vocab_size=64,
    )
    with set_current_vllm_config(vllm_config), torch.device(device):
        return Qwen4ExpNGramEmbedding(
            config,
            embedding_dim=config.ple_embed_dim,
            ple_dense_layer_id=0,
            data_parallel_rank=0,
            max_total_tokens=4,
            prefix="test.ple_embedding",
            params_dtype=torch.bfloat16,
        )


@pytest.mark.parametrize(
    ("query_lens", "contexts"),
    [([3, 1], [[5, 6], [0, 7]]), ([1, 0, 2], [[1, 2], [3, 4], [0, 0]])],
    ids=["two-requests", "empty-request"],
)
def test_compute_ngram_ids_triton_matches_cpu_path(
    dist_init: None, query_lens: list[int], contexts: list[list[int]]
) -> None:
    """XPU inputs take the Triton kernel, CPU inputs the torch path."""
    module = _build_ngram_embedding(cpu_offload=False)
    cpu_module = _build_ngram_embedding(cpu_offload=False, device="cpu")
    query_start_loc = torch.tensor([0, *accumulate(query_lens)], dtype=torch.int32)
    input_ids = torch.tensor([9, 0, 11, 12][: sum(query_lens)], dtype=torch.int32)
    ngram_context = torch.tensor(contexts, dtype=torch.int32)

    expected = cpu_module.compute_ngram_ids(input_ids, query_start_loc, ngram_context)
    actual = module.compute_ngram_ids(
        input_ids.to(DEVICE), query_start_loc.to(DEVICE), ngram_context.to(DEVICE)
    )

    assert torch.equal(actual.cpu(), expected)


@pytest.mark.parametrize(
    "ple_embedding_dtype", [None, "float8_e4m3fn"], ids=["bf16", "fp8"]
)
@pytest.mark.parametrize("cpu_offload", [True, False], ids=["host", "device"])
def test_ngram_embedding_returns_loaded_rows(
    dist_init: None, cpu_offload: bool, ple_embedding_dtype: str | None
) -> None:
    """With the table on the host (Engram cpu_offload) or on the device, the
    lookup returns the checkpoint rows of the hashed n-grams, bit for bit."""
    module = _build_ngram_embedding(
        cpu_offload=cpu_offload, ple_embedding_dtype=ple_embedding_dtype
    )
    weight = module.ngram_embedding.weight
    assert (weight.device.type == "cpu") is cpu_offload

    torch.manual_seed(0)
    rows = module.ngram_embedding.org_vocab_size
    table = torch.randn(rows, module.head_dim).to(weight.dtype)
    shard_rows = -(-rows // module.split_ngram_parts)
    module.load_weights(
        (f"ngram_embedding.shard_{i}.weight", shard)
        for i, shard in enumerate(table.split(shard_rows))
    )
    module.process_weights_after_loading()
    query_start_loc = torch.tensor([0, 3, 4], dtype=torch.int32, device=DEVICE)
    input_ids = torch.tensor([9, 0, 11, 12], dtype=torch.int32, device=DEVICE)
    ngram_context = torch.tensor([[5, 6], [0, 7]], dtype=torch.int32, device=DEVICE)
    hidden_states = torch.zeros(4, module.embedding_dim, device=DEVICE)

    # As the model under XPUModelRunner does: start the (host-table) lookup on
    # a side stream, then read it in forward.
    with _torch_cuda_wrapper():
        module.start_prefetch(input_ids, query_start_loc, ngram_context)
        output = module(hidden_states, input_ids, query_start_loc, ngram_context)

    ngram_ids = module.compute_ngram_ids(input_ids, query_start_loc, ngram_context)
    expected = table[ngram_ids.cpu()].flatten(-2)
    assert output.dtype == weight.dtype
    assert torch.equal(output.cpu().view(torch.uint8), expected.view(torch.uint8))


@spawn_new_process_for_each_test
def _build_host_table_and_check_allocator_settings(expected: dict[str, str]) -> None:
    init_test_distributed_environment(1, 1, 0, str(get_open_port()), local_rank=0)
    module = _build_ngram_embedding(cpu_offload=True)
    assert module.ngram_embedding.weight.is_pinned()
    conf = torch._C._accelerator_getAllocatorSettings()
    assert dict(field.split(":", 1) for field in conf.split(",")) == expected


@pytest.mark.parametrize(
    ("user_conf", "expected"),
    [
        (None, {"pinned_max_round_threshold_mb": "1024"}),
        (
            "pinned_max_round_threshold_mb:4096",
            {"pinned_max_round_threshold_mb": "4096"},
        ),
        (
            "expandable_segments:True",
            {"expandable_segments": "True", "pinned_max_round_threshold_mb": "1024"},
        ),
    ],
    ids=["default", "user_configured", "keeps_other_fields"],
)
def test_host_table_disables_large_pinned_rounding(
    monkeypatch: pytest.MonkeyPatch, user_conf: str | None, expected: dict[str, str]
) -> None:
    """The pinned-host table sets an exact-size pinned threshold unless the user
    set one, and keeps the other allocator fields. Runs in a fresh process
    because the allocator config is process-wide."""
    if user_conf is None:
        monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    else:
        monkeypatch.setenv("PYTORCH_ALLOC_CONF", user_conf)
    _build_host_table_and_check_allocator_settings(expected)
