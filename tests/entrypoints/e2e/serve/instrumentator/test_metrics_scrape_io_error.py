# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from http import HTTPStatus

import pytest

from tests.utils import RemoteOpenAIServer


@pytest.mark.skip_rust_frontend(
    "multiprocess metrics scrape error handling is implemented in the Python frontend"
)
def test_openai_server_serves_completions_when_metrics_db_is_unreadable(tmp_path):
    """Exercise the scrape failure through the Python serving entrypoint."""
    import requests
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, TokenizersBackend

    model_path = tmp_path / "model"
    config = LlamaConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=128,
        vocab_size=32,
        bos_token_id=1,
        eos_token_id=2,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        LlamaForCausalLM(config).save_pretrained(model_path)
    tokenizer = Tokenizer(
        WordLevel({"<unk>": 0, "<s>": 1, "</s>": 2, "hello": 3}, unk_token="<unk>")
    )
    tokenizer.pre_tokenizer = Whitespace()
    TokenizersBackend(
        tokenizer_object=tokenizer, unk_token="<unk>", bos_token="<s>", eos_token="</s>"
    ).save_pretrained(model_path)

    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    with RemoteOpenAIServer(
        str(model_path),
        [
            "--enforce-eager",
            "--dtype",
            "float32",
            "--max-model-len",
            "64",
            "--max-num-seqs",
            "4",
        ],
        env_dict={
            "PROMETHEUS_MULTIPROC_DIR": str(metrics_dir),
            "VLLM_CPU_KVCACHE_SPACE": "1",
        },
    ) as server:
        url = server.url_for("metrics")
        assert requests.get(url, timeout=10).status_code == HTTPStatus.OK

        (metrics_dir / "counter_123.db").mkdir()
        response = requests.get(url, timeout=10)
        assert response.status_code == HTTPStatus.SERVICE_UNAVAILABLE
        assert "PROMETHEUS_MULTIPROC_DIR" in response.text

        completion = server.get_client().completions.create(
            model=str(model_path), prompt="hello", max_tokens=2, temperature=0
        )
        assert completion.usage is not None
        assert completion.usage.completion_tokens > 0
