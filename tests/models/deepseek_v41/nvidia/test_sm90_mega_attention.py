# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serve the first three checkpoint layers on one Hopper, including C2 and SWA."""

import json
from pathlib import Path

import pytest

from tests.models.utils import check_logprobs_close
from vllm import SamplingParams
from vllm.inputs import TokensPrompt
from vllm.platforms import current_platform
from vllm.transformers_utils.repo_utils import hf_api


def _checkpoint(directory: Path) -> str:
    repo = "deepseek-ai/DeepSeek-V4.1-Flash"
    index_name = "model.safetensors.index.json"
    api = hf_api()
    index = Path(api.hf_hub_download(repo_id=repo, filename=index_name))
    weights = {
        name: shard
        for name, shard in json.loads(index.read_text())["weight_map"].items()
        if not name.startswith(("layers.", "mtp."))
        or (
            name.startswith(("layers.0.", "layers.1.", "layers.2."))
            and ".engram." not in name
        )
    }
    files = {"tokenizer.json", "tokenizer_config.json", "encoding", *weights.values()}
    src = Path(
        api.snapshot_download(
            repo_id=repo,
            revision=index.parent.name,
            allow_patterns=["config.json", "encoding/**", *files],
        )
    )
    config = json.loads((src / "config.json").read_text())
    config["text_config"].update(
        num_hidden_layers=3,
        compress_ratios=[0, 0, 2],
        kv_source_layer_ids=[2],
        index_source_layer_ids=[2],
        candidate_source_layer_id=-1,
        candidate_topk_blocks=0,
        engram_layer_ids=[],
        engram_num_embeddings=[],
        num_nextn_predict_layers=0,
    )
    (directory / "config.json").write_text(json.dumps(config))
    (directory / index_name).write_text(json.dumps({"weight_map": weights}))
    for name in files:
        (directory / name).symlink_to(src / name)
    return str(directory)


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(90),
    reason="requires Hopper",
)
def test_sm90_mega_prefill_and_decode_match_split_kv(vllm_runner, tmp_path):
    """The long prompt shares chunked prefill steps with the short prompt's decode."""
    from vllm.models.deepseek_v41.nvidia.flash_mla_mega_attn_sm90 import (
        sm90_mega_attn_unavailable_reason,
    )

    if reason := sm90_mega_attn_unavailable_reason():
        pytest.skip(reason)
    model = _checkpoint(tmp_path)
    prompts = [
        TokensPrompt(prompt_token_ids=[100 + i % 200 for i in range(n)])
        for n in (93, 1285)  # C2 reaches the full 512 compressed slots.
    ]

    def generate(backend: str):
        with vllm_runner(
            model,
            attention_backend=backend,
            language_model_only=True,
            tokenizer_mode="deepseek_v41",
            kv_cache_dtype="fp8",
            block_size=None,
            max_model_len=2048,
            max_num_batched_tokens=256,
            max_num_seqs=4,
            enable_chunked_prefill=True,
            enable_prefix_caching=False,
            enforce_eager=False,
            gpu_memory_utilization=0.65,
            seed=17,
        ) as runner:
            outputs = runner.llm.generate(
                prompts,
                SamplingParams(
                    temperature=0, max_tokens=6, ignore_eos=True, logprobs=5
                ),
            )
            return [
                (list(o.token_ids), o.text, o.logprobs)
                for req in outputs
                for o in req.outputs
            ]

    check_logprobs_close(
        outputs_0_lst=generate("FLASHMLA_SPARSE_DSV41"),
        outputs_1_lst=generate("FLASHMLA_MEGA_ATTN_DSV41"),
        name_0="FlashMLA split-KV",
        name_1="SM90 MegaAttention",
    )
