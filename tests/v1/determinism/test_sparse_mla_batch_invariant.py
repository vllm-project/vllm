# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm import SamplingParams
from vllm.model_executor.layers.indexer_topk import top_k_per_row_batch_invariant
from vllm.platforms import current_platform


@pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA")
@pytest.mark.parametrize("k", [2048, 4608, 6144])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_stable_topk(k, dtype):
    # k=4608 splits the +/-0.0 tie group.
    pattern = [0.0, -0.0, torch.nan, -torch.inf, torch.inf, -1.0] * 1536
    scores = torch.tensor(pattern, dtype=dtype)
    ends = torch.tensor([0, k - 1, scores.numel()], dtype=torch.int32, device="cuda")
    out = scores.new_empty((3, k), dtype=torch.int32, device="cuda")
    top_k_per_row_batch_invariant(scores.cuda().expand(3, -1), ends, out, k)
    for row, end in zip(out.tolist(), ends.tolist()):
        cols = scores[:end].argsort(descending=True, stable=True)[:k].tolist()
        assert row == sorted(cols) + [-1] * (k - len(cols))


@pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA")
def test_stable_topk_large_batch_and_strided_ends():
    scores = torch.zeros((129, 256), dtype=torch.float32, device="cuda")
    ends_2d = torch.full((129, 2), 100, dtype=torch.int32, device="cuda")
    out = torch.empty((129, 64), dtype=torch.int32, device="cuda")
    top_k_per_row_batch_invariant(scores, ends_2d[:, 0], out, 64)
    assert torch.equal(out, torch.arange(64, device="cuda").expand(129, -1).int())


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100), reason="needs SM10x"
)
def test_sparse_mla_llm_greedy_batch_invariance(tmp_path, vllm_runner, monkeypatch):
    from transformers import DeepseekV32Config

    pytest.importorskip("flashinfer.batch_invariant.mla")
    monkeypatch.setenv("VLLM_GPU_SYNC_CHECK", "error")
    DeepseekV32Config(
        architectures=["DeepseekV32ForCausalLM"],
        num_hidden_layers=2,
        first_k_dense_replace=2,
        num_attention_heads=32,
        num_key_value_heads=32,
        vocab_size=4096,
    ).save_pretrained(tmp_path)
    prompts = [
        {"prompt_token_ids": [2 + (i * 37 + j * 19) % 3900 for i in range(n)]}
        for j, n in enumerate((128, 384, 1024, 2100, 2432, 512))
    ]
    sampling = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True, logprobs=1)
    with vllm_runner(
        str(tmp_path),
        load_format="dummy",
        dtype="bfloat16",
        skip_tokenizer_init=True,
        block_size=64,
        max_model_len=4096,
        max_num_batched_tokens=2048,
        max_num_seqs=8,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        gpu_memory_utilization=0.25,
        attention_config={"backend": "FLASHINFER_MLA_SPARSE"},
    ) as runner:
        solos = [
            runner.llm.generate([prompts[i]], sampling)[0].outputs[0] for i in (1, 4)
        ]
        mixed = runner.llm.generate(prompts, sampling)
        for i, solo in zip((1, 4), solos):
            got = mixed[i].outputs[0]
            assert len(solo.token_ids) == 8 and solo.token_ids == got.token_ids
            assert solo.logprobs and solo.logprobs == got.logprobs
