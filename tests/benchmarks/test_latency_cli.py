# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import subprocess

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import LlamaConfig

MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"


@pytest.mark.benchmark
def test_bench_latency():
    command = [
        "vllm",
        "bench",
        "latency",
        "--model",
        MODEL_NAME,
        "--input-len",
        "32",
        "--output-len",
        "1",
        "--enforce-eager",
        "--load-format",
        "dummy",
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    print(result.stdout)
    print(result.stderr)

    assert result.returncode == 0, f"Benchmark failed: {result.stderr}"


@pytest.mark.benchmark
@pytest.mark.parametrize("mode", ["generate", "beam", "skip_tokenizer"])
def test_bench_latency_small_vocab(tmp_path, mode):
    """Small-vocabulary prompts reach inference and produce timing samples."""
    LlamaConfig(
        architectures=["LlamaForCausalLM"],
        vocab_size=1024,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=1,
        num_key_value_heads=1,
        max_position_embeddings=64,
    ).save_pretrained(tmp_path)
    Tokenizer(WordLevel({f"t{i}": i for i in range(1024)}, unk_token="t0")).save(
        str(tmp_path / "tokenizer.json")
    )
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "t0"})
    )
    output = tmp_path / "latency.json"
    command = [
        "vllm",
        "bench",
        "latency",
        "--model",
        str(tmp_path),
        "--load-format",
        "dummy",
        "--dtype",
        "float16",
        "--enforce-eager",
        "--disable-detokenize",
        "--max-model-len",
        "64",
        "--max-num-seqs",
        "2",
        "--max-num-batched-tokens",
        "64",
        "--kv-cache-memory-bytes",
        "16777216",
        "--batch-size",
        "2",
        "--input-len",
        "16",
        "--output-len",
        "2",
        "--num-iters-warmup",
        "1",
        "--num-iters",
        "1",
        "--seed",
        "0",
        "--output-json",
        str(output),
    ]
    if mode == "beam":
        command += ["--use-beam-search", "--n", "2"]
    elif mode == "skip_tokenizer":
        command += ["--skip-tokenizer-init"]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    latencies = json.loads(output.read_text())["latencies"]
    assert len(latencies) == 1
    assert latencies[0] > 0
