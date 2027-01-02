# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import subprocess
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import aiohttp
import pytest
import requests
import urllib3
from prometheus_client.parser import text_string_to_metric_families

from vllm.benchmarks.lib.endpoint_request_func import (
    RequestFuncInput,
    async_request_openai_chat_completions,
)
from vllm.benchmarks.serve import add_cli_args, compute_result_filename
from vllm.entrypoints.cli.benchmark.serve import BenchmarkServingSubcommand
from vllm.utils.argparse_utils import FlexibleArgumentParser

from ..utils import RemoteOpenAIServer

MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
def test_dataset_stats_plot_without_saving_results(tmp_path: Path) -> None:
    """A standalone dataset plot must resolve its configured output path."""
    parser = FlexibleArgumentParser()
    add_cli_args(parser)
    result_dir = tmp_path / "plots"
    args = parser.parse_args(
        [
            "--plot-dataset-stats",
            "--result-dir",
            str(result_dir),
            "--result-filename",
            "stats.json",
        ]
    )

    filename = compute_result_filename(args, MODEL_NAME, "", "20261018")

    assert filename == str(result_dir / "stats.json")
    assert result_dir.is_dir()


@pytest.mark.parametrize("percentiles", ["50,101", "-1", "nan", "inf", "50,"])
def test_invalid_percentiles_rejected_before_loading_dataset(tmp_path, percentiles):
    parser = FlexibleArgumentParser()
    BenchmarkServingSubcommand.add_cli_args(parser)
    args = parser.parse_args(
        [
            f"--metric-percentiles={percentiles}",
            "--model",
            "stub",
            "--skip-tokenizer-init",
            "--dataset-name",
            "custom",
            "--dataset-path",
            str(tmp_path / "missing.jsonl"),
        ]
    )
    with pytest.raises(ValueError, match="--metric-percentiles"):
        BenchmarkServingSubcommand.cmd(args)


def generate_self_signed_cert(cert_dir: Path) -> tuple[Path, Path]:
    """Generate a self-signed certificate for testing."""
    cert_file = cert_dir / "cert.pem"
    key_file = cert_dir / "key.pem"

    # Generate self-signed certificate using openssl
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-keyout",
            str(key_file),
            "-out",
            str(cert_file),
            "-days",
            "1",
            "-nodes",
            "-subj",
            "/CN=localhost",
        ],
        check=True,
        capture_output=True,
    )
    return cert_file, key_file


class RemoteOpenAIServerSSL(RemoteOpenAIServer):
    """RemoteOpenAIServer subclass that supports SSL with self-signed certs."""

    @property
    def url_root(self) -> str:
        return f"https://{self.host}:{self.port}"

    def _wait_for_server(self, *, url: str, timeout: float):
        """Override to use HTTPS with SSL verification disabled."""
        # Suppress InsecureRequestWarning for self-signed certs
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

        start = time.time()
        while True:
            try:
                if requests.get(url, verify=False).status_code == 200:
                    break
            except Exception:
                result = self._poll()
                if result is not None and result != 0:
                    raise RuntimeError("Server exited unexpectedly.") from None

                time.sleep(0.5)
                if time.time() - start > timeout:
                    raise RuntimeError("Server failed to start in time.") from None


@pytest.fixture(scope="function")
def server():
    args = ["--max-model-len", "1024", "--enforce-eager", "--load-format", "dummy"]

    with RemoteOpenAIServer(MODEL_NAME, args) as remote_server:
        yield remote_server


@pytest.fixture(scope="function")
def ssl_server():
    """Start a vLLM server with SSL enabled using a self-signed certificate."""
    with tempfile.TemporaryDirectory() as cert_dir:
        cert_file, key_file = generate_self_signed_cert(Path(cert_dir))
        args = [
            "--max-model-len",
            "1024",
            "--enforce-eager",
            "--load-format",
            "dummy",
            "--ssl-certfile",
            str(cert_file),
            "--ssl-keyfile",
            str(key_file),
        ]

        with RemoteOpenAIServerSSL(MODEL_NAME, args) as remote_server:
            yield remote_server


@pytest.mark.benchmark
def test_bench_serve(server):
    # Test default model detection and input/output len
    command = [
        "vllm",
        "bench",
        "serve",
        "--host",
        server.host,
        "--port",
        str(server.port),
        "--input-len",
        "32",
        "--output-len",
        "4",
        "--num-prompts",
        "5",
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    print(result.stdout)
    print(result.stderr)

    assert result.returncode == 0, f"Benchmark failed: {result.stderr}"


@pytest.mark.benchmark
def test_bench_serve_warmups_do_not_prime_prefix_cache(server):
    """The ready check and warmups resend the first prompt; they must not leave it
    in the prefix cache."""
    command = [
        "vllm",
        "bench",
        "serve",
        "--host",
        server.host,
        "--port",
        str(server.port),
        "--dataset-name",
        "random",
        "--random-input-len",
        "256",
        "--random-output-len",
        "4",
        "--num-prompts",
        "3",
        "--max-concurrency",
        "1",
        "--num-warmups",
        "2",
        "--ready-check-timeout-sec",
        "60",
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    print(result.stdout)
    print(result.stderr)

    assert result.returncode == 0, f"Benchmark failed: {result.stderr}"
    counters: dict[str, float] = {}
    metrics = requests.get(server.url_for("metrics")).text
    for family in text_string_to_metric_families(metrics):
        for sample in family.samples:
            counters[sample.name] = counters.get(sample.name, 0.0) + sample.value
    assert counters["vllm:prefix_cache_queries_total"] > 0
    assert counters["vllm:prefix_cache_hits_total"] == 0


@pytest.mark.benchmark
def test_bench_serve_insecure(ssl_server):
    """Test --insecure flag with an HTTPS server using a self-signed certificate."""
    base_url = f"https://{ssl_server.host}:{ssl_server.port}"
    command = [
        "vllm",
        "bench",
        "serve",
        "--base-url",
        base_url,
        "--input-len",
        "32",
        "--output-len",
        "4",
        "--num-prompts",
        "5",
        "--insecure",
        "--probe-request-rate",
        "5",
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    print(result.stdout)
    print(result.stderr)

    assert result.returncode == 0, f"Benchmark failed: {result.stderr}"
    # Probes use their own session, which must also honor --insecure.
    assert "Probe requests completed" in result.stdout


@pytest.mark.benchmark
def test_bench_serve_chat(server):
    command = [
        "vllm",
        "bench",
        "serve",
        "--model",
        MODEL_NAME,
        "--host",
        server.host,
        "--port",
        str(server.port),
        "--dataset-name",
        "random",
        "--random-input-len",
        "32",
        "--random-output-len",
        "4",
        "--num-prompts",
        "5",
        "--endpoint",
        "/v1/chat/completions",
        "--backend",
        "openai-chat",
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    print(result.stdout)
    print(result.stderr)

    assert result.returncode == 0, f"Benchmark failed: {result.stderr}"


@pytest.mark.asyncio
async def test_chat_benchmark_requests_logprobs():
    model = "HuggingFaceTB/SmolLM2-135M-Instruct"
    server_args = [
        "--host",
        "127.0.0.1",
        "--dtype",
        "float16",
        "--max-model-len",
        "128",
        "--max-num-seqs",
        "4",
        "--enforce-eager",
        "--load-format",
        "dummy",
    ]
    chunks: list[bytes] = []
    trace = aiohttp.TraceConfig()

    async def record_chunk(_session, _context, params):
        chunks.append(params.chunk)

    trace.on_request_chunk_sent.append(record_chunk)
    with RemoteOpenAIServer(model, server_args) as server:
        request = RequestFuncInput(
            prompt="Finish this sentence: the sky is",
            api_url=server.url_for("v1/chat/completions"),
            prompt_len=8,
            output_len=2,
            model=model,
            ignore_eos=True,
        )
        async with aiohttp.ClientSession(trace_configs=[trace]) as session:
            for logprobs in (2, 0, None):
                chunks.clear()
                output = await async_request_openai_chat_completions(
                    replace(request, logprobs=logprobs), session
                )
                assert output.success, output.error
                payload = json.loads(b"".join(chunks))
                if logprobs is None:
                    assert "logprobs" not in payload
                    assert "top_logprobs" not in payload
                else:
                    assert payload.get("logprobs") is True
                    assert payload.get("top_logprobs") == logprobs


def test_parse_spec_decode_metrics_per_position_drafts():
    """The per-position draft counter is parsed per position and kept out of
    the draft-token total it shares a prefix with."""
    from vllm.benchmarks.serve import parse_spec_decode_metrics

    text = """
# TYPE vllm:spec_decode_num_drafts_total counter
vllm:spec_decode_num_drafts_total{engine="0"} 10.0
vllm:spec_decode_num_draft_tokens_total{engine="0"} 25.0
vllm:spec_decode_num_accepted_tokens_total{engine="0"} 12.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="0"} 8.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="1"} 4.0
vllm:spec_decode_num_draft_tokens_per_pos_total{engine="0",position="0"} 10.0
vllm:spec_decode_num_draft_tokens_per_pos_total{engine="0",position="1"} 10.0
vllm:spec_decode_num_draft_tokens_per_pos_total{engine="0",position="2"} 5.0
"""
    metrics = parse_spec_decode_metrics(text)
    assert metrics is not None
    assert metrics.num_draft_tokens == 25
    assert metrics.draft_per_pos == {0: 10, 1: 10, 2: 5}
    assert metrics.accepted_per_pos == {0: 8, 1: 4}
