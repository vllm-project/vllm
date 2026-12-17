# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ColQwen3 must apply the projection bias stored in the checkpoint.

`TomoroAI/tomoro-colqwen3-embed-4b` ships a non-zero `embedding_proj_layer.bias`
(loaded into `custom_text_proj.bias`). Dropping it, as `bias=False` did, shifts
every projected token vector by ~1e-4 before L2 normalization.

The comparison runs in float32 on the FLEX_ATTENTION backend so that the
numerical noise against the checkpoint's own HF runtime stays around 1e-6,
well below the shift caused by a missing bias.
"""

import torch
from transformers import AutoModel, AutoTokenizer

from vllm.distributed import cleanup_dist_env_and_memory

from ....conftest import VllmRunner

MODEL = "TomoroAI/tomoro-colqwen3-embed-4b"
TEXT = "What is the capital of France?"
DTYPE = "float32"
ATOL = 1e-5


def test_colqwen3_projection_bias(vllm_runner: VllmRunner) -> None:
    """Per-token embeddings must match the checkpoint's HF runtime."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    reference = (
        AutoModel.from_pretrained(
            MODEL,
            dtype=torch.float32,
            trust_remote_code=True,
        )
        .to(torch.device("cuda"))
        .eval()
    )
    inputs = tokenizer(TEXT, return_tensors="pt")
    inputs = {k: v.to(reference.device) for k, v in inputs.items()}
    with torch.inference_mode():
        expected = reference(**inputs).embeddings[0].float().cpu()
    del reference
    cleanup_dist_env_and_memory()

    with vllm_runner(
        MODEL,
        runner="pooling",
        dtype=DTYPE,
        max_model_len=4096,
        enforce_eager=True,
        gpu_memory_utilization=0.8,
        mm_encoder_attn_backend="TORCH_SDPA",
        attention_config={"backend": "FLEX_ATTENTION"},
    ) as vllm_model:
        outputs = vllm_model.token_embed([TEXT])

    embedding = torch.tensor(outputs[0])
    assert embedding.shape == expected.shape
    torch.testing.assert_close(embedding, expected, atol=ATOL, rtol=0)
