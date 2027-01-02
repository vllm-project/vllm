# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for `vllm bench throughput` CLI.

Throughput reuses `bench serve`'s `datasets.get_samples` dispatch; the
LoRA-assignment and MMVU cases below cover the pieces that are throughput-only
(serve has no analogue), keeping the two benchmarks aligned without duplicating
serve-side dataset coverage.
"""

import json
import os
import subprocess
import sys
import warnings
from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    AutoTokenizer,
    GPT2Config,
    GPT2LMHeadModel,
    PreTrainedTokenizerBase,
    TokenizersBackend,
)

from vllm.benchmarks.datasets import SampleRequest
from vllm.benchmarks.throughput import (
    _count_hf_output_tokens,
    _run_hf_requests,
    _run_vllm_chat_requests,
    _to_serve_args,
    add_cli_args,
    assign_loras,
    get_requests,
    validate_args,
)
from vllm.platforms import current_platform
from vllm.utils.argparse_utils import FlexibleArgumentParser

MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"


@pytest.mark.benchmark
def test_bench_throughput():
    command = [
        "vllm",
        "bench",
        "throughput",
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


@pytest.fixture
def tiny_hf_throughput_model():
    backend = Tokenizer(
        WordLevel({"<eos>": 0, "a": 1, "b": 2, "c": 3, "<unk>": 4}, unk_token="<unk>")
    )
    backend.pre_tokenizer = Whitespace()
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=5,
            n_embd=8,
            n_head=1,
            n_layer=1,
            n_positions=8,
            bos_token_id=0,
            eos_token_id=0,
            pad_token_id=0,
        )
    ).eval()
    # One candidate makes sampling deterministic. At position 2, the positional
    # embedding overrides the input token. Without the mask, left-padded "a"
    # would use position 2 instead of position 0.
    model.generation_config.do_sample = True
    model.generation_config.top_k = 1
    with torch.no_grad():
        for weight in model.parameters():
            weight.zero_()
        model.transformer.wte.weight.copy_(torch.eye(5, 8))
        model.transformer.wpe.weight[2, 3] = 4
        model.transformer.ln_f.weight.fill_(1)
    return model, backend


class RecordingTokenizer(TokenizersBackend):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.generated: list[list[int]] = []
        self.batch_sizes: list[int] = []

    def batch_decode(self, sequences, **kwargs):
        self.generated.extend(sequences)
        self.batch_sizes.append(len(sequences))
        return super().batch_decode(sequences, **kwargs)


def test_hf_throughput_mixed_length_generation(tiny_hf_throughput_model):
    # The shorter prompt generates from its real last token and position.
    model, backend = tiny_hf_throughput_model

    tokenizer = RecordingTokenizer(
        tokenizer_object=backend,
        eos_token="<eos>",
        pad_token="<eos>",
        unk_token="<unk>",
        padding_side="right",
    )
    _run_hf_requests(
        model.to(current_platform.device_type),
        tokenizer,
        [SampleRequest("a", 1, 1), SampleRequest("a b c", 3, 1)],
        n=1,
        max_batch_size=2,
        disable_detokenize=False,
    )
    assert [row[-1] for row in tokenizer.generated] == [1, 3]
    assert tokenizer.padding_side == "right"


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("pad_mode", ["distinct", "eos", "no_eos"])
@pytest.mark.parametrize("disable_detokenize", [False, True])
def test_hf_throughput_per_request_output_len(
    tiny_hf_throughput_model, n, pad_mode, disable_detokenize
):
    model, backend = tiny_hf_throughput_model
    has_eos = pad_mode != "no_eos"
    if not has_eos:
        model.config.eos_token_id = None
        model.generation_config.eos_token_id = None

    tokenizer = RecordingTokenizer(
        tokenizer_object=backend,
        eos_token="<eos>",
        pad_token="<eos>" if pad_mode == "eos" else "<unk>",
        unk_token="<unk>",
    )
    requests = [SampleRequest("a", 1, 1), SampleRequest("a b", 2, 3)]
    if has_eos:
        requests.append(SampleRequest("<eos>", 1, 3))
    requests.append(SampleRequest("b", 1, 1))
    _, output_tokens = _run_hf_requests(
        model.to(current_platform.device_type),
        tokenizer,
        requests,
        n=n,
        max_batch_size=3 if has_eos else 2,
        disable_detokenize=disable_detokenize,
    )
    assert output_tokens == (6 if has_eos else 5) * n
    if not disable_detokenize:
        # Finished rows are padded to the longest request, but not counted.
        pad = tokenizer.pad_token_id
        short = [pad, 1, 1, pad, pad] if has_eos else [1, 1]
        long = [1, 2, 2, 3, 3]
        expected = [short] * n + [long] * n
        if has_eos:
            expected += [[pad, 0, 0, pad, pad]] * n
        assert tokenizer.generated == expected + [[2, 2]] * n


def test_hf_throughput_batches_equal_lengths_without_eos(tiny_hf_throughput_model):
    model, backend = tiny_hf_throughput_model
    model.config.eos_token_id = None
    model.generation_config.eos_token_id = None
    tokenizer = RecordingTokenizer(
        tokenizer_object=backend,
        eos_token="<eos>",
        pad_token="<unk>",
        unk_token="<unk>",
    )
    requests = [
        SampleRequest("a", 1, 1),
        SampleRequest("b", 1, 1),
        SampleRequest("a b", 2, 3),
    ]
    _, output_tokens = _run_hf_requests(
        model.to(current_platform.device_type),
        tokenizer,
        requests,
        n=1,
        max_batch_size=2,
        disable_detokenize=False,
    )
    assert output_tokens == 5
    assert tokenizer.batch_sizes == [2, 1]


def test_hf_throughput_cli_tokenizer_without_pad_token(
    tmp_path, tiny_hf_throughput_model
):
    model, backend = tiny_hf_throughput_model
    model_path = tmp_path / "model"
    model.save_pretrained(model_path)
    TokenizersBackend(
        tokenizer_object=backend,
        eos_token="<eos>",
        unk_token="<unk>",
    ).save_pretrained(model_path)
    dataset = tmp_path / "prompts.json"
    dataset.write_text(
        json.dumps(
            [
                {"conversations": [{"value": prompt}, {"value": "a"}]}
                for prompt in ("a b a b", "a b c a b")
            ]
        ),
        encoding="utf-8",
    )
    results = tmp_path / "results.json"
    command = [
        "vllm",
        "bench",
        "throughput",
        "--backend",
        "hf",
        "--model",
        str(model_path),
        "--dataset-name",
        "sharegpt",
        "--dataset-path",
        str(dataset),
        "--num-prompts",
        "2",
        "--output-len",
        "1",
        "--hf-max-batch-size",
        "2",
        "--dtype",
        "float32",
        "--output-json",
        str(results),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(results.read_text(encoding="utf-8"))["num_requests"] == 2


@pytest.mark.parametrize(("eos_token_id", "output_tokens"), [(None, 24), (2, 6)])
def test_bench_throughput_hf_counts_all_generated_sequences(
    tmp_path, eos_token_id, output_tokens
):
    vocab = {"[PAD]": 0, "[UNK]": 1, **{f"word{i}": i + 2 for i in range(62)}}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    TokenizersBackend(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]"
    ).save_pretrained(tmp_path)
    config = GPT2Config(
        vocab_size=len(vocab),
        n_positions=32,
        n_embd=16,
        n_head=1,
        n_layer=1,
        pad_token_id=0,
        bos_token_id=None,
        eos_token_id=eos_token_id,
    )
    model = GPT2LMHeadModel(config)
    extra_args = []
    if eos_token_id is not None:
        assert model.generation_config is not None
        model.generation_config.return_dict_in_generate = True
        model.generation_config.suppress_tokens = [
            token_id for token_id in vocab.values() if token_id != eos_token_id
        ]
        extra_args.append("--disable-detokenize")
    model.save_pretrained(tmp_path)
    output_path = tmp_path / "throughput.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "vllm.entrypoints.cli.main",
            "bench",
            "throughput",
            "--backend",
            "hf",
            "--model",
            str(tmp_path),
            "--hf-max-batch-size",
            "2",
            "--dataset-name",
            "random",
            "--num-prompts",
            "2",
            "--random-input-len",
            "8",
            "--random-output-len",
            "4",
            "--random-range-ratio",
            "0",
            "--n",
            "3",
            "--dtype",
            "float32",
            "--output-json",
            str(output_path),
            *extra_args,
        ],
        env={**os.environ, "VLLM_TARGET_DEVICE": "cpu", "OMP_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
    )
    print(result.stdout)
    print(result.stderr)

    assert result.returncode == 0, f"Benchmark failed: {result.stderr}"
    assert f"Total num output tokens:  {output_tokens}\n" in result.stdout
    assert json.loads(output_path.read_text())["total_num_tokens"] == 16 + output_tokens


def test_hf_output_count_includes_eos_and_excludes_trailing_padding():
    sequences = [
        [5, 9, 1, 5, 5, 5],
        [5, 9, 6, 5, 5, 5],
        [5, 9, 1, 2, 3, 4],
    ]
    assert _count_hf_output_tokens(sequences, prompt_width=2, eos_token_ids={5, 6}) == 7


def test_bench_throughput_accepts_custom_audio_args():
    parser = FlexibleArgumentParser()
    add_cli_args(parser)

    args = parser.parse_args(
        [
            "--dataset-name",
            "custom_audio",
            "--dataset-path",
            "audio.jsonl",
            "--no-oversample",
            "--custom-output-len",
            "32",
            "--enable-multimodal-chat",
        ]
    )

    assert args.dataset_name == "custom_audio"
    assert args.no_oversample
    assert args.custom_output_len == 32
    assert args.enable_multimodal_chat


def test_vllm_chat_requests_include_multimodal_content():
    class FakeLLM:
        def __init__(self):
            self.prompts = None

        def chat(self, prompts, sampling_params, use_tqdm):
            del sampling_params, use_tqdm
            self.prompts = prompts
            return []

    llm = FakeLLM()
    audio_content = {
        "type": "input_audio",
        "input_audio": {"data": "abc", "format": "wav"},
    }
    request = SampleRequest(
        prompt="Transcribe this audio.",
        prompt_len=1,
        expected_output_len=8,
        multi_modal_data=audio_content,
    )

    _run_vllm_chat_requests(
        llm,
        [request],
        n=1,
        disable_detokenize=False,
        do_profile=False,
        prequeue_requests=False,
    )

    assert llm.prompts == [
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Transcribe this audio."},
                    audio_content,
                ],
            }
        ]
    ]


@pytest.fixture(scope="session")
def hf_tokenizer() -> PreTrainedTokenizerBase:
    # Small, commonly available tokenizer.
    return AutoTokenizer.from_pretrained("openai-community/gpt2")


# -----------------------------
# LoRA assignment (throughput-only post-processing)
# -----------------------------


def _sr(i: int) -> SampleRequest:
    return SampleRequest(prompt=f"prompt {i}", prompt_len=4, expected_output_len=2)


def _lora_args(
    *,
    lora_path: str | None,
    max_loras: int,
    lora_assignment: str = "random",
) -> SimpleNamespace:
    return SimpleNamespace(
        lora_path=lora_path,
        max_loras=max_loras,
        lora_assignment=lora_assignment,
    )


@pytest.mark.benchmark
def test_assign_loras_noop_without_lora_path() -> None:
    """No lora_path -> requests returned unchanged, no LoRA attached."""
    reqs = [_sr(i) for i in range(5)]
    out = assign_loras(reqs, _lora_args(lora_path=None, max_loras=4))
    assert out is reqs
    assert all(r.lora_request is None for r in out)


@pytest.mark.benchmark
def test_assign_loras_round_robin() -> None:
    """Round-robin assigns deterministic index % max_loras + 1 IDs."""
    reqs = [_sr(i) for i in range(6)]
    out = assign_loras(
        reqs,
        _lora_args(lora_path="/tmp/lora", max_loras=3, lora_assignment="round-robin"),
    )
    assert [r.lora_request.lora_int_id for r in out] == [1, 2, 3, 1, 2, 3]


@pytest.mark.benchmark
def test_assign_loras_random_in_range() -> None:
    """Random assignment stays in [1, max_loras] and covers all IDs."""
    reqs = [_sr(i) for i in range(200)]
    out = assign_loras(
        reqs,
        _lora_args(lora_path="/tmp/lora", max_loras=5, lora_assignment="random"),
    )
    ids = [r.lora_request.lora_int_id for r in out]
    assert all(1 <= i <= 5 for i in ids)
    assert len(set(ids)) == 5


# -----------------------------
# Issue #50838: MMVU via throughput
# -----------------------------


@pytest.mark.benchmark
def test_get_requests_resolves_mmvu(
    monkeypatch: pytest.MonkeyPatch,
    hf_tokenizer: PreTrainedTokenizerBase,
) -> None:
    """Issue #50838: --dataset-path yale-nlp/MMVU is accepted by throughput.

    Previously throughput's validate_args rejected MMVU ("is not supported by
    hf dataset"). It now resolves through the shared get_samples. The HF
    download is stubbed so the resolution + dispatch path is exercised without
    network access.
    """
    import vllm.benchmarks.datasets.datasets as dsmod

    class _StubMMVUDataset:
        # MMVU is multimodal in content but, like the real class, does not set
        # IS_MULTIMODAL -- so it is not subject to the backend gate.
        IS_MULTIMODAL = False
        SUPPORTED_DATASET_PATHS = {"yale-nlp/MMVU": lambda x: x["question"]}

        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

        def sample(self, *, num_requests, tokenizer, **kwargs):  # noqa: ARG002
            return [
                SampleRequest(prompt="q", prompt_len=1, expected_output_len=1)
                for _ in range(num_requests)
            ]

    monkeypatch.setattr(dsmod, "MMVUDataset", _StubMMVUDataset)

    parser = FlexibleArgumentParser()
    add_cli_args(parser)
    args = parser.parse_args(
        [
            "--dataset-name",
            "hf",
            "--dataset-path",
            "yale-nlp/MMVU",
            "--backend",
            "vllm-chat",
            "--num-prompts",
            "3",
        ]
    )
    requests = get_requests(args, hf_tokenizer)
    assert len(requests) == 3
    assert all(isinstance(r, SampleRequest) for r in requests)


@pytest.mark.benchmark
def test_get_requests_allows_multimodal_on_plain_vllm_backend(
    monkeypatch: pytest.MonkeyPatch,
    hf_tokenizer: PreTrainedTokenizerBase,
) -> None:
    """Regression: --backend vllm must accept multimodal datasets such as ASR.

    _run_vllm_requests forwards multi_modal_data straight to LLM.generate, so
    the vllm-chat-only gate in get_samples rejected a backend that always
    worked.
    """
    import vllm.benchmarks.datasets.datasets as dsmod

    class _StubASRDataset:
        IS_MULTIMODAL = True
        SUPPORTED_DATASET_PATHS = {"openslr/librispeech_asr"}

        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

        def sample(self, *, num_requests, tokenizer, **kwargs):  # noqa: ARG002
            return [
                SampleRequest(prompt="q", prompt_len=1, expected_output_len=1)
                for _ in range(num_requests)
            ]

    monkeypatch.setattr(dsmod, "ASRDataset", _StubASRDataset)

    parser = FlexibleArgumentParser()
    add_cli_args(parser)
    args = parser.parse_args(
        [
            "--dataset-name",
            "hf",
            "--dataset-path",
            "openslr/librispeech_asr",
            "--backend",
            "vllm",
            "--num-prompts",
            "3",
        ]
    )
    requests = get_requests(args, hf_tokenizer)
    assert len(requests) == 3
    assert all(isinstance(r, SampleRequest) for r in requests)


def test_to_serve_args_supports_mm_processor_flags() -> None:
    """The adapter must serve callers without throughput's legacy flags.

    `bench mm-processor` exposes neither --input-len/--output-len/--prefix-len
    nor --backend, and leaves --random-prefix-len at its default of 0. The
    adapter must not read the legacy flags unconditionally, and must keep the
    explicit 0 instead of coercing it to None (which later crashed
    RandomMultiModalDataset.get_prefix on `None <= 0`).
    """
    args = Namespace(
        random_input_len=32,
        random_output_len=1,
        random_prefix_len=0,
    )
    serve_args = _to_serve_args(args)

    assert serve_args.random_input_len == 32
    assert serve_args.random_output_len == 1
    assert serve_args.random_prefix_len == 0
    assert serve_args.backend == "vllm-chat"
    assert serve_args.enable_multimodal_chat
    assert serve_args.no_oversample is False


def test_to_serve_args_keeps_legacy_flag_fallback() -> None:
    """Callers that only set the legacy flags still get them mapped."""
    args = Namespace(
        input_len=256,
        output_len=8,
        prefix_len=16,
        backend="vllm",
    )
    serve_args = _to_serve_args(args)

    assert serve_args.random_input_len == 256
    assert serve_args.random_output_len == 8
    assert serve_args.random_prefix_len == 16
    assert serve_args.backend == "vllm"
    assert not serve_args.enable_multimodal_chat


def _parse_throughput_args(*argv: str) -> Namespace:
    parser = FlexibleArgumentParser()
    add_cli_args(parser)
    return parser.parse_args(["--model", MODEL_NAME, *argv])


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        # Neither flag: the RandomDataset defaults.
        ([], (1024, 128, 0)),
        # Legacy flags alone are honored.
        (
            ["--input-len", "2048", "--output-len", "512", "--prefix-len", "64"],
            (2048, 512, 64),
        ),
        # Explicit --random-* wins, including an explicit 0.
        (
            [
                "--input-len",
                "2048",
                "--random-input-len",
                "300",
                "--prefix-len",
                "64",
                "--random-prefix-len",
                "0",
            ],
            (300, 128, 0),
        ),
    ],
)
def test_parsed_lengths_follow_flag_precedence(argv, expected) -> None:
    """Lengths from the real parser: --random-* > legacy flags > defaults."""
    serve_args = _to_serve_args(_parse_throughput_args(*argv))

    assert (
        serve_args.random_input_len,
        serve_args.random_output_len,
        serve_args.random_prefix_len,
    ) == expected


@pytest.mark.parametrize(
    "argv",
    [
        ["--input-len", "32", "--output-len", "1", "--prefix-len", "8"],
        ["--random-input-len", "32", "--random-output-len", "1"],
        ["--random-prefix-len", "64"],
        ["--random-prefix-len", "0"],
    ],
)
def test_one_flag_per_length_does_not_warn(argv) -> None:
    """Only the legacy or only the --random-* flag: no "Both ... are specified"."""
    args = _parse_throughput_args(*argv)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validate_args(args)

    assert not [str(w.message) for w in caught if "are specified" in str(w.message)]


@pytest.mark.benchmark
def test_get_requests_random_mm_with_mm_processor_args(
    hf_tokenizer: PreTrainedTokenizerBase,
) -> None:
    """Regression: bench mm-processor's random-mm sampling must not crash.

    get_requests feeds mm-processor's parsed args (no legacy length/backend
    flags) through the shared get_samples dispatch. With the default
    --random-prefix-len 0 this previously crashed inside
    RandomMultiModalDataset.get_prefix with a TypeError.
    """
    from vllm.benchmarks.mm_processor import add_cli_args as add_mm_cli_args

    parser = FlexibleArgumentParser()
    add_mm_cli_args(parser)
    args = parser.parse_args(
        [
            "--dataset-name",
            "random-mm",
            "--num-prompts",
            "3",
            "--random-input-len",
            "32",
            "--random-output-len",
            "1",
            "--random-mm-base-items-per-request",
            "1",
            "--random-mm-num-mm-items-range-ratio",
            "0",
            "--random-mm-limit-mm-per-prompt",
            '{"image": 1}',
            "--random-mm-bucket-config",
            "{(224, 224, 1): 1.0}",
        ]
    )

    requests = get_requests(args, hf_tokenizer)
    assert len(requests) == 3
    assert all(isinstance(r, SampleRequest) for r in requests)
    # mm-processor drives llm.chat, so prompts must be chat-formatted with
    # multimodal content attached.
    for req in requests:
        assert isinstance(req.prompt, list)
        assert req.prompt[0]["role"] == "user"
        assert any(item.get("type") == "image_url" for item in req.prompt[0]["content"])


@pytest.mark.parametrize("backend", ["vllm", "vllm-chat"])
@pytest.mark.parametrize("measure_energy", [False, True])
def test_throughput_energy_excludes_loading_and_warmup(
    monkeypatch, tmp_path, backend, measure_energy
):
    import json

    import vllm
    from vllm.benchmarks import throughput
    from vllm.benchmarks.lib import energy
    from vllm.outputs import CompletionOutput, RequestOutput

    events = []
    counters = iter([1000, 3000])

    class FakeNvml:
        NVMLError = RuntimeError

        def nvmlInit(self):
            events.append("energy-start")

        def nvmlDeviceGetHandleByIndex(self, index):
            assert index == 2
            return index

        def nvmlDeviceGetTotalEnergyConsumption(self, handle):
            return next(counters)

        def nvmlShutdown(self):
            events.append("energy-stop")

    class FakeLLM:
        llm_engine = SimpleNamespace(model_config=SimpleNamespace(max_model_len=32))

        @classmethod
        def from_engine_args(cls, args):
            events.append("load")
            return cls()

        def generate(self, *args, **kwargs):
            events.append("generate")
            return [
                RequestOutput(
                    request_id="request",
                    prompt="prompt",
                    prompt_token_ids=[1],
                    prompt_logprobs=None,
                    outputs=[CompletionOutput(0, "answer", [2, 3], None, None)],
                    finished=True,
                )
            ]

        chat = generate

    monkeypatch.setitem(vllm.__dict__, "LLM", FakeLLM)
    monkeypatch.setattr(energy, "import_pynvml", lambda: FakeNvml())
    monkeypatch.setattr(
        energy, "time", SimpleNamespace(perf_counter=iter([10.0, 12.0]).__next__)
    )
    monkeypatch.setattr(throughput, "get_tokenizer", lambda *a, **kw: object())
    monkeypatch.setattr(throughput, "get_requests", lambda *a: [_sr(0)])
    output = tmp_path / "results.json"
    parser = FlexibleArgumentParser()
    add_cli_args(parser)
    cli = [
        "--backend",
        backend,
        "--model",
        "test-model",
        "--input-len",
        "4",
        "--output-len",
        "2",
        "--num-prompts",
        "1",
        "--num-warmups",
        "1",
        "--output-json",
        str(output),
    ]
    if measure_energy:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
        cli += ["--energy-gpu-ids", "0"]
    throughput.main(parser.parse_args(cli))

    results = json.loads(output.read_text())
    if measure_energy:
        assert events == ["load", "generate", "energy-start", "generate", "energy-stop"]
        assert results["energy_gpu_ids"] == [2]
        assert results["gpu_energy_j"] == 2.0
        assert results["gpu_avg_power_w"] == 1.0
        assert results["gpu_energy_per_output_token_j"] == 1.0
    else:
        assert events == ["load", "generate", "generate"]
        assert not any("energy" in key for key in results)


def test_throughput_energy_rejects_invisible_ordinal_before_model_load(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    parser = FlexibleArgumentParser()
    add_cli_args(parser)
    args = parser.parse_args(
        ["--energy-gpu-ids", "1", "--input-len", "4", "--output-len", "2"]
    )
    with pytest.raises(ValueError, match="out of range for CUDA_VISIBLE_DEVICES"):
        validate_args(args)


@pytest.mark.parametrize("extra_args", [["--async-engine"], ["--backend", "hf"]])
def test_throughput_energy_rejects_unsupported_backends(extra_args):
    from vllm.benchmarks.throughput import validate_args

    parser = FlexibleArgumentParser()
    add_cli_args(parser)
    args = parser.parse_args(["--energy-gpu-ids", "0", *extra_args])
    with pytest.raises(ValueError, match="synchronous"):
        validate_args(args)


@pytest.mark.benchmark
def test_get_requests_hf_dataset_with_mm_processor_args(
    monkeypatch: pytest.MonkeyPatch,
    hf_tokenizer: PreTrainedTokenizerBase,
) -> None:
    """Regression: bench mm-processor's HF sampling must not crash.

    bench mm-processor has no --hf-name, and get_samples reads args.hf_name when
    it builds any HF dataset. Only the HF download is stubbed.
    """
    import vllm.benchmarks.datasets.datasets as dsmod
    from vllm.benchmarks.mm_processor import add_cli_args as add_mm_cli_args

    class _DownloadedDataset(list):
        def shuffle(self, seed: int) -> "_DownloadedDataset":  # noqa: ARG002
            return self

    item = {
        "conversation": [[{"content": "What is this?"}]],
        "images": [Image.new("RGB", (8, 8))],
    }
    monkeypatch.setattr(
        dsmod, "load_dataset", lambda *_, **__: _DownloadedDataset([item] * 3)
    )

    parser = FlexibleArgumentParser()
    add_mm_cli_args(parser)
    args = parser.parse_args(
        [
            "--dataset-name",
            "hf",
            "--dataset-path",
            "lmarena-ai/VisionArena-Chat",
            "--hf-split",
            "train",
            "--num-prompts",
            "3",
        ]
    )

    requests = get_requests(args, hf_tokenizer)

    assert len(requests) == 3
    for req in requests:
        assert isinstance(req.prompt, list)
        assert req.prompt[0]["role"] == "user"
        content_types = {part["type"] for part in req.prompt[0]["content"]}
        assert content_types == {"text", "image_url"}


@pytest.mark.benchmark
@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], 128),
        (["--output-len", "64"], 64),
        (["--output-len", "64", "--prefix-repetition-output-len", "32"], 32),
    ],
)
def test_get_requests_prefix_repetition_output_len(
    argv, expected, hf_tokenizer: PreTrainedTokenizerBase
) -> None:
    """--prefix-repetition-output-len > --output-len > the dataset default."""
    args = _parse_throughput_args(
        "--dataset-name", "prefix_repetition", "--num-prompts", "20", *argv
    )
    requests = get_requests(args, hf_tokenizer)

    assert len(requests) == 20
    assert all(r.expected_output_len == expected for r in requests)


@pytest.mark.benchmark
@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--output-len", "64"], 64),
        (["--output-len", "64", "--custom-output-len", "32"], 32),
    ],
)
def test_get_requests_custom_audio_output_len(
    argv, expected, hf_tokenizer: PreTrainedTokenizerBase, tmp_path
) -> None:
    """--custom-output-len > --output-len for custom_audio."""
    row = {
        "prompt": "Transcribe the audio.",
        "audio": {"array": [0.0] * 160, "sampling_rate": 16000},
    }
    dataset_path = tmp_path / "audio.jsonl"
    dataset_path.write_text(json.dumps(row) + "\n")
    args = _parse_throughput_args(
        "--dataset-name",
        "custom_audio",
        "--dataset-path",
        str(dataset_path),
        "--num-prompts",
        "1",
        *argv,
    )
    requests = get_requests(args, hf_tokenizer)

    assert [r.expected_output_len for r in requests] == [expected]
