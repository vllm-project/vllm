# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expert parallelism through the engine on tiny Nemotron models."""

import random

from tests.conftest import VllmRunner
from tests.models.nemotron_shortcut.utils import (
    make_config,
    save_checkpoint_config,
)
from tests.utils import multi_gpu_marks
from vllm import SamplingParams

pytestmark = multi_gpu_marks(num_gpus=2)

VOCAB = 32
rng = random.Random(0)
# The last token id is the image token, so the prompts do not use it.
PROMPTS = [[rng.randrange(VOCAB - 1) for _ in range(n)] for n in (7, 300)]


def test_auto_ep_matches_explicit_backend(tmp_path, monkeypatch) -> None:
    """Automatic EP selection must use AG/RS and preserve generated tokens."""
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    text = make_config(
        layer_types=["linear_attention", "shortcut_moe_attn"],
        vocab_size=VOCAB,
        hidden_size=256,
        num_attention_heads=4,
        head_dim=64,
        moe_latent_size=256,
        moe_intermediate_size=512,
        moe_shared_expert_intermediate_size=512,
        gdp_num_heads=8,
        gdp_num_groups=8,
        gdp_head_dim=64,
        gdp_key_head_dim=128,
        max_position_embeddings=512,
        tie_word_embeddings=False,
    )
    save_checkpoint_config(tmp_path, text, image_token_id=VOCAB - 1)
    results = []
    for backend in ("allgather_reducescatter", "auto"):
        with VllmRunner(
            str(tmp_path),
            trust_remote_code=True,
            load_format="dummy",
            skip_tokenizer_init=True,
            tensor_parallel_size=2,
            enable_expert_parallel=True,
            all2all_backend=backend,
            dtype="bfloat16",
            max_model_len=512,
            max_num_seqs=2,
            enable_chunked_prefill=True,
            block_size=None,
            enforce_eager=True,
            limit_mm_per_prompt={"image": 0, "video": 0},
        ) as vllm:
            config = vllm.llm.llm_engine.vllm_config
            assert config.parallel_config.all2all_backend == "allgather_reducescatter"
            outputs = vllm.llm.generate(
                [{"prompt_token_ids": p} for p in PROMPTS],
                SamplingParams(temperature=0, max_tokens=8, ignore_eos=True),
            )
            tokens = [output.outputs[0].token_ids for output in outputs]
            assert all(len(ids) == 8 for ids in tokens)
            results.append(tokens)
    assert results[0] == results[1]
