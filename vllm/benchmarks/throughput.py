# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark offline inference throughput."""

import argparse
import json
import os
import random
import time
import warnings
from contextlib import nullcontext
from typing import Any

import torch
import uvloop
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    PreTrainedTokenizerBase,
    StoppingCriteria,
    StoppingCriteriaList,
)

from vllm.benchmarks.datasets import (
    BenchmarkDataset,
    PrefixRepetitionRandomDataset,
    RandomDataset,
    SampleRequest,
    add_random_dataset_base_args,
    add_random_multimodal_dataset_args,
    get_samples,
)
from vllm.benchmarks.lib.energy import GpuEnergyMeter
from vllm.benchmarks.lib.utils import convert_to_pytorch_benchmark_format, write_to_json
from vllm.engine.arg_utils import AsyncEngineArgs, EngineArgs
from vllm.inputs import TextPrompt, TokensPrompt
from vllm.lora.request import LoRARequest
from vllm.outputs import RequestOutput
from vllm.platforms import current_platform
from vllm.sampling_params import BeamSearchParams
from vllm.tokenizers import TokenizerLike, get_tokenizer
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.utils.async_utils import merge_async_iterators


def run_vllm(
    requests: list[SampleRequest],
    n: int,
    engine_args: EngineArgs,
    do_profile: bool,
    disable_detokenize: bool = False,
    warmup_requests: list[SampleRequest] | None = None,
    prequeue_requests: bool = False,
    energy_meter: GpuEnergyMeter | None = None,
) -> tuple[float, list[RequestOutput] | None]:
    from vllm import LLM

    llm = LLM.from_engine_args(engine_args)
    all_requests = list(warmup_requests or []) + requests
    assert all(
        llm.llm_engine.model_config.max_model_len
        >= (request.prompt_len + request.expected_output_len)
        for request in all_requests
    ), (
        "Please ensure that max_model_len is greater than the sum of"
        " prompt_len and expected_output_len for all requests."
    )

    if warmup_requests:
        print(f"Warming up with {len(warmup_requests)} requests...")
        _run_vllm_requests(
            llm,
            warmup_requests,
            n,
            disable_detokenize,
            do_profile=False,
            prequeue_requests=prequeue_requests,
            enable_lora=engine_args.enable_lora,
        )

    measurement = energy_meter.measure() if energy_meter is not None else nullcontext()
    with measurement:
        return _run_vllm_requests(
            llm,
            requests,
            n,
            disable_detokenize,
            do_profile=do_profile,
            prequeue_requests=prequeue_requests,
            enable_lora=engine_args.enable_lora,
        )


def _run_vllm_requests(
    llm: Any,
    requests: list[SampleRequest],
    n: int,
    disable_detokenize: bool,
    do_profile: bool,
    prequeue_requests: bool,
    enable_lora: bool | None,
) -> tuple[float, list[RequestOutput] | None]:
    from vllm import SamplingParams

    prompts: list[TextPrompt | TokensPrompt] = []
    sampling_params: list[SamplingParams] = []
    lora_requests: list[LoRARequest | None] | None = [] if enable_lora else None
    for request in requests:
        if isinstance(request.prompt, dict) and "prompt_token_ids" in request.prompt:
            prompt_token_ids = request.prompt["prompt_token_ids"]
            assert isinstance(prompt_token_ids, list)
            prompt = TokensPrompt(prompt_token_ids=prompt_token_ids)
        else:
            assert isinstance(request.prompt, str)
            prompt = TextPrompt(prompt=request.prompt)
        if request.multi_modal_data:
            assert isinstance(request.multi_modal_data, dict)
            prompt["multi_modal_data"] = request.multi_modal_data
        prompts.append(prompt)

        sampling_params.append(
            SamplingParams(
                n=n,
                temperature=1.0,
                top_p=1.0,
                ignore_eos=True,
                max_tokens=request.expected_output_len,
                detokenize=not disable_detokenize,
            )
        )
        if lora_requests is not None:
            lora_requests.append(request.lora_request)

    use_beam_search = False

    outputs = None
    if not use_beam_search:
        if prequeue_requests:
            llm.sleep(level=0, mode="abort")

        start = time.perf_counter()
        if do_profile:
            llm.start_profile()

        if prequeue_requests:
            try:
                llm.enqueue(
                    prompts,
                    sampling_params,
                    lora_request=lora_requests,
                    use_tqdm=True,
                )
            finally:
                llm.wake_up(tags=["scheduling"])
            outputs = llm.wait_for_completion(output_type=RequestOutput, use_tqdm=True)
        else:
            outputs = llm.generate(
                prompts, sampling_params, lora_request=lora_requests, use_tqdm=True
            )

        if do_profile:
            llm.stop_profile()
        end = time.perf_counter()
    else:
        assert lora_requests is None, "BeamSearch API does not support LoRA"
        beam_prompts: list[TextPrompt | TokensPrompt] = []
        for request in requests:
            if isinstance(request.prompt, str):
                beam_prompts.append(TextPrompt(prompt=request.prompt))
            elif (
                isinstance(request.prompt, dict)
                and "prompt_token_ids" in request.prompt
            ):
                token_ids = request.prompt["prompt_token_ids"]
                assert isinstance(token_ids, list)
                beam_prompts.append(TokensPrompt(prompt_token_ids=token_ids))
            else:
                # Fallback: convert to string
                beam_prompts.append(TextPrompt(prompt=str(request.prompt)))
        # output_len should be the same for all requests.
        output_len = requests[0].expected_output_len
        for request in requests:
            assert request.expected_output_len == output_len
        start = time.perf_counter()
        if do_profile:
            llm.start_profile()
        llm.beam_search(
            beam_prompts,
            BeamSearchParams(
                beam_width=n,
                max_tokens=output_len,
                ignore_eos=True,
                watermarking=False,
            ),
        )
        if do_profile:
            llm.stop_profile()
        end = time.perf_counter()
    return end - start, outputs


def run_vllm_chat(
    requests: list[SampleRequest],
    n: int,
    engine_args: EngineArgs,
    do_profile: bool,
    disable_detokenize: bool = False,
    warmup_requests: list[SampleRequest] | None = None,
    prequeue_requests: bool = False,
    energy_meter: GpuEnergyMeter | None = None,
) -> tuple[float, list[RequestOutput]]:
    """Run vLLM chat benchmark. This function is recommended ONLY for benchmarking
    multimodal models as it properly handles multimodal inputs and chat
    formatting. For non-multimodal models, use run_vllm() instead.
    """
    from vllm import LLM

    llm = LLM.from_engine_args(engine_args)

    all_requests = list(warmup_requests or []) + requests
    assert all(
        llm.llm_engine.model_config.max_model_len
        >= (request.prompt_len + request.expected_output_len)
        for request in all_requests
    ), (
        "Please ensure that max_model_len is greater than the sum of "
        "prompt_len and expected_output_len for all requests."
    )

    if warmup_requests:
        print(f"Warming up with {len(warmup_requests)} requests...")
        _run_vllm_chat_requests(
            llm,
            warmup_requests,
            n,
            disable_detokenize,
            do_profile=False,
            prequeue_requests=prequeue_requests,
        )

    measurement = energy_meter.measure() if energy_meter is not None else nullcontext()
    with measurement:
        return _run_vllm_chat_requests(
            llm,
            requests,
            n,
            disable_detokenize,
            do_profile=do_profile,
            prequeue_requests=prequeue_requests,
        )


def _run_vllm_chat_requests(
    llm: Any,
    requests: list[SampleRequest],
    n: int,
    disable_detokenize: bool,
    do_profile: bool,
    prequeue_requests: bool,
) -> tuple[float, list[RequestOutput]]:
    from vllm import SamplingParams

    prompts = []
    sampling_params: list[SamplingParams] = []
    for request in requests:
        if isinstance(request.prompt, list):
            prompts.append(request.prompt)
        else:
            content: list[dict[str, Any]] = [{"type": "text", "text": request.prompt}]
            if request.multi_modal_data is not None:
                if isinstance(request.multi_modal_data, list):
                    content.extend(request.multi_modal_data)
                elif isinstance(request.multi_modal_data, dict):
                    content.append(request.multi_modal_data)
                else:
                    raise TypeError(
                        "Could not process multimodal content of type: "
                        f"{type(request.multi_modal_data)}"
                    )
            prompts.append([{"role": "user", "content": content}])
        sampling_params.append(
            SamplingParams(
                n=n,
                temperature=1.0,
                top_p=1.0,
                ignore_eos=True,
                max_tokens=request.expected_output_len,
                detokenize=not disable_detokenize,
            )
        )

    if prequeue_requests:
        llm.sleep(level=0, mode="abort")

    start = time.perf_counter()
    if do_profile:
        llm.start_profile()

    if prequeue_requests:
        try:
            llm.enqueue_chat(prompts, sampling_params, use_tqdm=True)
        finally:
            llm.wake_up(tags=["scheduling"])
        outputs = llm.wait_for_completion(output_type=RequestOutput, use_tqdm=True)
    else:
        outputs = llm.chat(prompts, sampling_params, use_tqdm=True)  # type: ignore[arg-type]

    if do_profile:
        llm.stop_profile()

    end = time.perf_counter()
    return end - start, outputs


async def run_vllm_async(
    requests: list[SampleRequest],
    n: int,
    engine_args: AsyncEngineArgs,
    do_profile: bool,
    disable_detokenize: bool = False,
    warmup_requests: list[SampleRequest] | None = None,
) -> float:
    from vllm.entrypoints.launchers.api_server.entry import (
        build_async_engine_client_from_engine_args,
    )

    async with build_async_engine_client_from_engine_args(
        engine_args,
    ) as llm:
        model_config = llm.model_config
        all_requests = list(warmup_requests or []) + requests
        assert all(
            model_config.max_model_len
            >= (request.prompt_len + request.expected_output_len)
            for request in all_requests
        ), (
            "Please ensure that max_model_len is greater than the sum of"
            " prompt_len and expected_output_len for all requests."
        )

        if warmup_requests:
            print(f"Warming up with {len(warmup_requests)} requests...")
            await _run_vllm_async_requests(
                llm,
                warmup_requests,
                n,
                disable_detokenize,
                do_profile=False,
                request_id_prefix="warmup",
            )

        elapsed_time, _ = await _run_vllm_async_requests(
            llm,
            requests,
            n,
            disable_detokenize,
            do_profile=do_profile,
            request_id_prefix="test",
        )
        return elapsed_time


async def _run_vllm_async_requests(
    llm: Any,
    requests: list[SampleRequest],
    n: int,
    disable_detokenize: bool,
    do_profile: bool,
    request_id_prefix: str,
) -> tuple[float, None]:
    from vllm import SamplingParams

    prompts: list[TextPrompt | TokensPrompt] = []
    sampling_params: list[SamplingParams] = []
    lora_requests: list[LoRARequest | None] = []
    for request in requests:
        if isinstance(request.prompt, dict) and "prompt_token_ids" in request.prompt:
            prompt_token_ids = request.prompt["prompt_token_ids"]
            assert isinstance(prompt_token_ids, list)
            prompt = TokensPrompt(prompt_token_ids=prompt_token_ids)
        else:
            assert isinstance(request.prompt, str)
            prompt = TextPrompt(prompt=request.prompt)

        if request.multi_modal_data:
            assert isinstance(request.multi_modal_data, dict)
            prompt["multi_modal_data"] = request.multi_modal_data

        sampling_params.append(
            SamplingParams(
                n=n,
                temperature=1.0,
                top_p=1.0,
                ignore_eos=True,
                max_tokens=request.expected_output_len,
                detokenize=not disable_detokenize,
            )
        )
        prompts.append(prompt)
        lora_requests.append(request.lora_request)

    generators = []
    start = time.perf_counter()
    if do_profile:
        await llm.start_profile()
    for i, (prompt_item, sp, lr) in enumerate(
        zip(prompts, sampling_params, lora_requests)
    ):
        generator = llm.generate(
            prompt_item, sp, lora_request=lr, request_id=f"{request_id_prefix}{i}"
        )
        generators.append(generator)
    all_gens = merge_async_iterators(*generators)
    async for _i, _res in all_gens:
        pass
    if do_profile:
        await llm.stop_profile()
    end = time.perf_counter()
    return end - start, None


def run_hf(
    requests: list[SampleRequest],
    model: str,
    tokenizer: TokenizerLike,
    n: int,
    max_batch_size: int,
    trust_remote_code: bool,
    disable_detokenize: bool = False,
    dtype: torch.dtype | None = torch.float16,
    enable_torch_compile: bool = False,
    warmup_requests: list[SampleRequest] | None = None,
) -> tuple[float, int]:
    assert isinstance(tokenizer, PreTrainedTokenizerBase), (
        "the hf backend only supports HF tokenizers"
    )
    llm = AutoModelForCausalLM.from_pretrained(
        model, dtype=dtype, trust_remote_code=trust_remote_code
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    llm = llm.to(current_platform.device_type)
    if enable_torch_compile:
        llm = torch.compile(llm)

    if warmup_requests:
        print(f"Warming up with {len(warmup_requests)} requests...")
        _run_hf_requests(
            llm,
            tokenizer,
            warmup_requests,
            n,
            max_batch_size,
            disable_detokenize,
        )

    return _run_hf_requests(
        llm, tokenizer, requests, n, max_batch_size, disable_detokenize
    )


def _count_hf_output_tokens(
    sequences: list[list[int]],
    prompt_width: int,
    eos_token_ids: set[int],
    max_output_lengths: list[int] | None = None,
) -> int:
    count = 0
    for i, sequence in enumerate(sequences):
        end = (
            prompt_width + max_output_lengths[i]
            if max_output_lengths is not None
            else None
        )
        for token_id in sequence[prompt_width:end]:
            count += 1
            if token_id in eos_token_ids:
                break
    return count


class _RequestLengthCriteria(StoppingCriteria):
    def __init__(self, max_lengths: torch.Tensor):
        self.max_lengths = max_lengths

    def __call__(self, input_ids, scores, **kwargs):
        return input_ids.shape[-1] >= self.max_lengths


def _run_hf_requests(
    llm: Any,
    tokenizer: PreTrainedTokenizerBase,
    requests: list[SampleRequest],
    n: int,
    max_batch_size: int,
    disable_detokenize: bool,
) -> tuple[float, int]:
    eos = llm.generation_config.eos_token_id
    eos_token_ids: set[int] = {eos} if isinstance(eos, int) else set(eos or ())
    output_tokens = 0
    accounting_time = 0.0
    pbar = tqdm(total=len(requests))
    start = time.perf_counter()
    batch: list[str] = []
    output_lengths: list[int] = []
    max_prompt_len = 0
    max_output_len = 0
    for i in range(len(requests)):
        prompt = requests[i].prompt
        prompt_len = requests[i].prompt_len
        output_len = requests[i].expected_output_len
        # Add the prompt to the batch.
        assert isinstance(prompt, str), "Prompt must be a string for HF backend"
        batch.append(prompt)
        output_lengths.append(output_len)
        max_prompt_len = max(max_prompt_len, prompt_len)
        max_output_len = max(max_output_len, output_len)
        if len(batch) < max_batch_size and i != len(requests) - 1:
            # Check if we can add more requests to the batch.
            next_prompt_len = requests[i + 1].prompt_len
            next_output_len = requests[i + 1].expected_output_len
            # HF only pads finished sequences when EOS stopping is enabled.
            compatible_lengths = (
                bool(eos_token_ids) or next_output_len == max_output_len
            )
            if (
                compatible_lengths
                and (
                    max(max_prompt_len, next_prompt_len)
                    + max(max_output_len, next_output_len)
                )
                <= 2048
            ):
                # We can add more requests to the batch.
                continue

        # Decoder-only generation takes next-token logits from the final column.
        inputs = tokenizer(
            batch,
            padding=True,
            padding_side="left",
            return_attention_mask=True,
            return_tensors="pt",
        )
        input_ids = inputs.input_ids.to(current_platform.device_type)
        # Generation expands each prompt into n consecutive rows.
        max_lengths_per_sequence = [
            length for length in output_lengths for _ in range(n)
        ]
        stopping_criteria = None
        if min(output_lengths) != max_output_len:
            max_lengths = torch.tensor(
                [input_ids.shape[-1] + length for length in max_lengths_per_sequence],
                device=input_ids.device,
            )
            stopping_criteria = StoppingCriteriaList(
                [_RequestLengthCriteria(max_lengths)]
            )
        outputs = llm.generate(
            input_ids=input_ids,
            attention_mask=inputs.attention_mask.to(current_platform.device_type),
            pad_token_id=tokenizer.pad_token_id,
            do_sample=True,
            num_return_sequences=n,
            temperature=1.0,
            top_p=1.0,
            use_cache=True,
            max_new_tokens=max_output_len,
            stopping_criteria=stopping_criteria,
        )
        sequences = outputs if isinstance(outputs, torch.Tensor) else outputs.sequences
        decoded_ids = None
        if not disable_detokenize:
            # Include the decoding time.
            decoded_ids = sequences.tolist()
            tokenizer.batch_decode(decoded_ids, skip_special_tokens=True)

        # Keep reporting work outside the measured throughput.
        accounting_start = time.perf_counter()
        prompt_width = inputs.input_ids.shape[1]
        if not eos_token_ids:
            output_tokens += sequences.shape[0] * (sequences.shape[1] - prompt_width)
        else:
            # Length-stopped rows can have padding before the first EOS.
            if decoded_ids is None:
                output_tokens += _count_hf_output_tokens(
                    sequences[:, prompt_width:].tolist(),
                    0,
                    eos_token_ids,
                    max_lengths_per_sequence,
                )
            else:
                output_tokens += _count_hf_output_tokens(
                    decoded_ids, prompt_width, eos_token_ids, max_lengths_per_sequence
                )
        accounting_time += time.perf_counter() - accounting_start
        pbar.update(len(batch))

        # Clear the batch.
        batch = []
        output_lengths = []
        max_prompt_len = 0
        max_output_len = 0
    pbar.close()
    end = time.perf_counter()
    return end - start - accounting_time, output_tokens


def save_to_pytorch_benchmark_format(
    args: argparse.Namespace, results: dict[str, Any]
) -> None:
    pt_records = convert_to_pytorch_benchmark_format(
        args=args,
        metrics={
            "requests_per_second": [results["requests_per_second"]],
            "tokens_per_second": [results["tokens_per_second"]],
        },
        extra_info={
            k: results[k] for k in ["elapsed_time", "num_requests", "total_num_tokens"]
        },
    )
    if pt_records:
        # Don't use json suffix here as we don't want CI to pick it up
        pt_file = f"{os.path.splitext(args.output_json)[0]}.pytorch.json"
        write_to_json(pt_file, pt_records)


# Dataset length -> (general option it overrides, value when neither is set).
_DATASET_LEN_FALLBACKS = {
    "random_input_len": ("input_len", RandomDataset.DEFAULT_INPUT_LEN),
    "random_output_len": ("output_len", RandomDataset.DEFAULT_OUTPUT_LEN),
    "random_prefix_len": ("prefix_len", RandomDataset.DEFAULT_PREFIX_LEN),
    "custom_output_len": ("output_len", None),
    "prefix_repetition_output_len": (
        "output_len",
        PrefixRepetitionRandomDataset.DEFAULT_OUTPUT_LEN,
    ),
}


def _to_serve_args(args: argparse.Namespace) -> argparse.Namespace:
    """Translate throughput args into a namespace the shared get_samples reads.

    `get_samples` (used by `bench serve`) expects ~45 attributes; the
    throughput CLI exposes most of them under the same names, and this adapter
    fills the rest while preserving throughput's existing flag names so no
    script breaks.

    Args:
        args: parsed throughput CLI namespace.

    Returns:
        A namespace satisfying get_samples's attribute reads.

    """
    d = vars(args).copy()
    # Prefer the dataset-specific flag over legacy --input/output/prefix-len,
    # then the dataset default. Callers without the legacy flags (e.g. bench
    # mm-processor) omit them, so read them optionally. Identity checks, not
    # truthiness: an explicit 0 must not fall through to them.
    for name, (legacy, default) in _DATASET_LEN_FALLBACKS.items():
        value = getattr(args, name, None)
        if value is None:
            value = getattr(args, legacy, None)
        d[name] = default if value is None else value
    output_len = getattr(args, "output_len", None)
    # --output-len maps to the per-dataset output-len entry points get_samples
    # reads. None passes through (each dataset applies its own default),
    # matching prior throughput behaviour of omitting output_len when unset.
    d["hf_output_len"] = output_len
    d["sharegpt_output_len"] = output_len
    # Explicit --enable-multimodal-chat wins; otherwise auto-enable for the
    # multimodal chat backend (preserves today's vllm-chat handling). Callers
    # without a --backend flag (e.g. bench mm-processor) drive every request
    # through llm.chat, so default to the vllm-chat behaviour.
    backend = getattr(args, "backend", "vllm-chat")
    d["backend"] = backend
    d["enable_multimodal_chat"] = bool(
        getattr(args, "enable_multimodal_chat", False) or backend == "vllm-chat"
    )
    # serve-only attrs throughput never exposed; keep serve's defaults.
    d.setdefault("hf_name", None)
    d.setdefault("disable_shuffle", False)
    d.setdefault("skip_chat_template", False)
    d.setdefault("no_stream", False)
    d.setdefault("no_oversample", False)
    d.setdefault("request_id_prefix", "")
    d.setdefault("chat_template_kwargs", None)
    d.setdefault("blazedit_min_distance", 0.0)
    d.setdefault("blazedit_max_distance", 1.0)
    return argparse.Namespace(**d)


def get_requests(args, tokenizer):
    serve_args = _to_serve_args(args)
    # Both offline vLLM backends forward multi_modal_data to the engine;
    # "hf" and "mii" are text-only and get rejected inside get_samples.
    mm_backends = ("vllm", "vllm-chat")
    requests = get_samples(serve_args, tokenizer, multimodal_backends=mm_backends)
    requests = assign_loras(requests, args)
    requests = filter_requests_for_dp(requests, args.data_parallel_size)
    return requests


def filter_requests_for_dp(requests, data_parallel_size):
    # Note(zhuohan): The way we get data_parallel_rank is hacky and only
    # works for external launcher mode. Should be cleaned up and deprecated
    # in the future with a better vLLM distributed process design.
    if data_parallel_size == 1:
        return requests

    global_rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    data_parallel_rank = global_rank // (world_size // data_parallel_size)
    return [
        r
        for i, r in enumerate(requests)
        if i % data_parallel_size == data_parallel_rank
    ]


def assign_loras(requests, args):
    """Attach a LoRA request to each sample (throughput-only post-processing).

    The shared `datasets.get_samples` path carries no LoRA information, so
    LoRA assignment is applied here, uniformly across every dataset type. No-op
    when `--lora-path` is unset.
    """
    lora_path = getattr(args, "lora_path", None)
    if not lora_path:
        return requests
    max_loras = args.max_loras
    lora_assignment = getattr(args, "lora_assignment", "random")
    for i, req in enumerate(requests):
        req.lora_request = BenchmarkDataset.get_lora_request(
            index=i,
            max_loras=max_loras,
            lora_path=lora_path,
            lora_assignment=lora_assignment,
        )
    return requests


def validate_args(args):
    """Validate command-line arguments."""
    # === Defaulting ===
    if not getattr(args, "tokenizer", None):
        args.tokenizer = args.model

    # === Backend Validation ===
    valid_backends = {"vllm", "hf", "mii", "vllm-chat"}
    if args.backend not in valid_backends:
        raise ValueError(f"Unsupported backend: {args.backend}")
    if args.prequeue_requests and args.backend not in {"vllm", "vllm-chat"}:
        raise ValueError("--prequeue-requests requires --backend vllm or vllm-chat")
    if args.prequeue_requests and args.async_engine:
        raise ValueError("--prequeue-requests is not supported with --async-engine")

    if getattr(args, "energy_gpu_ids", None) is not None:
        if args.backend not in {"vllm", "vllm-chat"} or args.async_engine:
            raise ValueError(
                "--energy-gpu-ids requires the synchronous vllm or vllm-chat backend"
            )
        GpuEnergyMeter(args.energy_gpu_ids)

    # === Dataset Configuration ===
    if not args.dataset_path and args.dataset_name != "prefix_repetition":
        print("When dataset path is not set, it will default to random dataset")
        args.dataset_name = "random"

    # === Dataset Name Specific Checks ===
    # --hf-subset and --hf-split: only used
    # when dataset_name is 'hf'
    if args.dataset_name != "hf" and (
        getattr(args, "hf_subset", None) is not None
        or getattr(args, "hf_split", None) is not None
    ):
        warnings.warn(
            "--hf-subset and --hf-split will be ignored \
                since --dataset-name is not 'hf'.",
            stacklevel=2,
        )

    # --random-range-ratio: only used when dataset_name is 'random',
    # 'random-mm', or 'random-rerank'
    if (
        args.dataset_name not in {"random", "random-mm", "random-rerank"}
        and args.random_range_ratio is not None
    ):
        warnings.warn(
            "--random-range-ratio will be ignored since \
                --dataset-name is not 'random', 'random-mm', or 'random-rerank'.",
            stacklevel=2,
        )

    # --random-batch-size: only used when dataset_name is 'random-rerank'
    if (
        args.dataset_name != "random-rerank"
        and getattr(args, "random_batch_size", None) is not None
    ) and args.random_batch_size != 1:
        warnings.warn(
            "--random-batch-size will be ignored since \
                    --dataset-name is not 'random-rerank'.",
            stacklevel=2,
        )

    # --no-reranker: only used when dataset_name is 'random-rerank'
    if args.dataset_name != "random-rerank" and getattr(args, "no_reranker", False):
        warnings.warn(
            "--no-reranker will be ignored since \
                --dataset-name is not 'random-rerank'.",
            stacklevel=2,
        )

    # --prefix-len: only used when dataset_name is 'random', 'random-mm',
    # or not set.
    if (
        args.dataset_name not in {"random", "random-mm", None}
        and args.prefix_len is not None
    ):
        warnings.warn(
            "--prefix-len will be ignored since --dataset-name\
                 is not 'random', 'random-mm', or not set.",
            stacklevel=2,
        )

    # === Random Dataset Argument Conflict Detection ===
    # Check for conflicts between regular and random arguments when using
    # random datasets
    if args.dataset_name in {"random", "random-mm", "random-rerank"}:
        random_input_len = getattr(args, "random_input_len", None)
        random_output_len = getattr(args, "random_output_len", None)
        random_prefix_len = getattr(args, "random_prefix_len", None)

        if args.input_len is not None and random_input_len is not None:
            warnings.warn(
                "Both --input-len and --random-input-len are specified. "
                "The random version (--random-input-len) will be preferred "
                "in this run.",
                stacklevel=2,
            )
        if args.output_len is not None and random_output_len is not None:
            warnings.warn(
                "Both --output-len and --random-output-len are specified. "
                "The random version (--random-output-len) will be preferred "
                "in this run.",
                stacklevel=2,
            )
        if args.prefix_len is not None and random_prefix_len is not None:
            warnings.warn(
                "Both --prefix-len and --random-prefix-len are specified. "
                "The random version (--random-prefix-len) will be preferred "
                "in this run.",
                stacklevel=2,
            )

    # === LoRA Settings ===
    if getattr(args, "enable_lora", False) and args.backend != "vllm":
        raise ValueError("LoRA benchmarking is only supported for vLLM backend")
    if getattr(args, "enable_lora", False) and args.lora_path is None:
        raise ValueError("LoRA path must be provided when enable_lora is True")

    # === Backend-specific Validations ===
    if args.backend == "hf" and args.hf_max_batch_size is None:
        raise ValueError("HF max batch size is required for HF backend")
    if args.backend != "hf" and args.hf_max_batch_size is not None:
        raise ValueError("HF max batch size is only for HF backend.")

    if (
        args.backend in {"hf", "mii"}
        and getattr(args, "quantization", None) is not None
    ):
        raise ValueError("Quantization is only for vLLM backend.")

    if args.backend == "mii" and args.dtype != "auto":
        raise ValueError("dtype must be auto for MII backend.")
    if args.backend == "mii" and args.n != 1:
        raise ValueError("n must be 1 for MII backend.")
    if args.backend == "mii" and args.tokenizer != args.model:
        raise ValueError("Tokenizer must be the same as the model for MII backend.")

    if args.data_parallel_size > 1 and (
        args.distributed_executor_backend != "external_launcher" or args.async_engine
    ):
        # --data-parallel is not supported fully.
        # Old issue: https://github.com/vllm-project/vllm/issues/16222
        # Currently we only support data parallel with external launcher
        # mode (i.e., launch with toruchrun).
        raise ValueError(
            "Data parallel is only supported with external launcher mode "
            "with synchronous engine in offline benchmark, "
            "please use benchmark serving instead"
        )


def add_cli_args(parser: FlexibleArgumentParser):
    parser.add_argument(
        "--energy-gpu-ids",
        type=str,
        nargs="+",
        default=None,
        help="Measure whole-device energy for CUDA-visible GPU ordinals or GPU/MIG "
        "UUIDs. Numeric IDs follow CUDA_VISIBLE_DEVICES mapping. Requires "
        "energy-counter support. "
        "Excludes model loading and warmup; includes request preparation. "
        "Only supported by synchronous vllm and vllm-chat backends.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["vllm", "hf", "mii", "vllm-chat"],
        default="vllm",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        choices=[
            "sharegpt",
            "random",
            "burstgpt",
            "hf",
            "prefix_repetition",
            "random-mm",
            "random-rerank",
            "custom_audio",
        ],
        help="Name of the dataset to benchmark on.",
        default="sharegpt",
    )
    parser.add_argument(
        "--dataset-path", type=str, default=None, help="Path to the dataset"
    )
    parser.add_argument(
        "--no-oversample",
        action="store_true",
        help="Do not oversample if the dataset has fewer samples than num-prompts.",
    )
    parser.add_argument(
        "--enable-multimodal-chat",
        action="store_true",
        help="Enable multimodal chat transformation for datasets that support it.",
    )
    parser.add_argument(
        "--custom-output-len",
        type=int,
        default=None,
        help="Number of output tokens per request for custom datasets.",
    )
    parser.add_argument(
        "--input-len",
        type=int,
        default=None,
        help="Input prompt length for each request. For random datasets, "
        "--random-input-len takes precedence; if neither is set, "
        f"{RandomDataset.DEFAULT_INPUT_LEN}.",
    )
    parser.add_argument(
        "--output-len",
        type=int,
        default=None,
        help="Output length for each request. Overrides the "
        "output length from the dataset. For random datasets, "
        "--random-output-len takes precedence; if neither is set, "
        f"{RandomDataset.DEFAULT_OUTPUT_LEN}.",
    )
    parser.add_argument(
        "--n", type=int, default=1, help="Number of generated sequences per prompt."
    )
    parser.add_argument(
        "--num-prompts", type=int, default=1000, help="Number of prompts to process."
    )
    parser.add_argument(
        "--num-warmups",
        type=int,
        default=0,
        help="Number of warmup prompts to process before the timed benchmark.",
    )
    parser.add_argument(
        "--hf-max-batch-size",
        type=int,
        default=None,
        help="Maximum batch size for HF backend.",
    )
    parser.add_argument(
        "--hf-enable-torch-compile",
        action="store_true",
        default=False,
        help="Enable Torch compile for HF backend.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Path to save the throughput results in JSON format.",
    )
    parser.add_argument(
        "--async-engine",
        action="store_true",
        default=False,
        help="Use vLLM async engine rather than LLM class.",
    )
    parser.add_argument(
        "--prequeue-requests",
        action="store_true",
        default=False,
        help=(
            "For the vLLM backends, enqueue all requests before allowing the "
            "scheduler to process them. This can improve benchmark "
            "reproducibility by removing overlap between request rendering "
            "and engine scheduling, but may reduce measured throughput. "
            "Request rendering is typically fast relative to scheduling and "
            "processing; the intended use case of this flag is multimodal "
            "benchmarks with time-consuming image rendering."
        ),
    )
    parser.add_argument(
        "--disable-detokenize",
        action="store_true",
        help=(
            "Do not detokenize the response (i.e. do not include "
            "detokenization time in the measurement)"
        ),
    )
    # LoRA
    parser.add_argument(
        "--lora-path",
        type=str,
        default=None,
        help="Path to the lora adapters to use. This can be an absolute path, "
        "a relative path, or a Hugging Face model identifier.",
    )
    parser.add_argument(
        "--lora-assignment",
        type=str,
        default="random",
        choices=["random", "round-robin"],
        help="Strategy for assigning LoRA adapters to requests. "
        "'random' (default) selects a LoRA at random for each request. "
        "'round-robin' cycles through LoRAs deterministically.",
    )
    parser.add_argument(
        "--prefix-len",
        type=int,
        default=None,
        help="Number of fixed prefix tokens before the random "
        "context in a request. --random-prefix-len takes precedence; if "
        f"neither is set, {RandomDataset.DEFAULT_PREFIX_LEN}.",
    )

    # hf dataset
    parser.add_argument(
        "--hf-subset",
        type=str,
        default=None,
        help="Subset of the HF dataset.",
    )
    parser.add_argument(
        "--hf-split",
        type=str,
        default=None,
        help="Split of the HF dataset.",
    )
    parser.add_argument(
        "--hf-name",
        type=str,
        default=None,
        help=(
            "Name of the dataset on HuggingFace "
            "(e.g., 'lmms-lab/LLaVA-OneVision-Data'). "
            "Specify this when --dataset-path is a local filesystem path "
            "so the benchmark can identify the correct dataset class."
        ),
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        default=False,
        help="Use vLLM Profiling. --profiler-config must be provided on the server.",
    )

    # prefix repetition dataset
    parser.add_argument(
        "--prefix-repetition-prefix-len",
        type=int,
        default=PrefixRepetitionRandomDataset.DEFAULT_PREFIX_LEN,
        help="Number of prefix tokens per request, used only for prefix "
        "repetition dataset.",
    )
    parser.add_argument(
        "--prefix-repetition-suffix-len",
        type=int,
        default=PrefixRepetitionRandomDataset.DEFAULT_SUFFIX_LEN,
        help="Number of suffix tokens per request, used only for prefix "
        "repetition dataset. Total input length is prefix_len + suffix_len.",
    )
    parser.add_argument(
        "--prefix-repetition-num-prefixes",
        type=int,
        default=PrefixRepetitionRandomDataset.DEFAULT_NUM_PREFIXES,
        help="Number of prefixes to generate, used only for prefix repetition "
        "dataset. Prompts per prefix is num_requests // num_prefixes.",
    )
    parser.add_argument(
        "--prefix-repetition-output-len",
        type=int,
        default=None,
        help="Number of output tokens per request, used only for prefix "
        "repetition dataset.",
    )

    # (random, random-mm, random-rerank)
    add_random_dataset_base_args(parser)
    # Unset unless passed, so the legacy --input-len/--output-len/--prefix-len
    # apply when given; _to_serve_args falls back to the dataset defaults.
    for action in parser._actions:
        if action.dest in _DATASET_LEN_FALLBACKS:
            legacy, default = _DATASET_LEN_FALLBACKS[action.dest]
            action.default = None
            fallback = "" if default is None else f"; if neither is set, {default}"
            action.help = (
                f"{action.help} Takes precedence over "
                f"--{legacy.replace('_', '-')}{fallback}."
            )
    add_random_multimodal_dataset_args(parser)

    # ASR dataset
    parser.add_argument(
        "--asr-min-audio-len-sec",
        type=float,
        default=0.0,
        help="Minimum audio duration in seconds for ASR dataset filtering.",
    )
    parser.add_argument(
        "--asr-max-audio-len-sec",
        type=float,
        default=float("inf"),
        help="Maximum audio duration in seconds for ASR dataset filtering.",
    )

    parser = AsyncEngineArgs.add_cli_args(parser)


def main(args: argparse.Namespace):
    validate_args(args)
    energy_gpu_ids = getattr(args, "energy_gpu_ids", None)
    energy_meter = (
        GpuEnergyMeter(energy_gpu_ids) if energy_gpu_ids is not None else None
    )
    if args.seed is None:
        args.seed = 0
    random.seed(args.seed)
    # Sample the requests.
    if (
        args.backend == "hf" or args.backend == "mii"
    ) and args.tokenizer_mode == "auto":
        # mistral_common tokenizer is only supported on vllm and vllm-chat backends;
        # for hf and mii backends, we use hf tokenizer
        args.tokenizer_mode = "hf"
    tokenizer = get_tokenizer(
        args.tokenizer,
        tokenizer_mode=args.tokenizer_mode,
        trust_remote_code=args.trust_remote_code,
    )
    num_warmups = args.num_warmups
    warmup_requests: list[SampleRequest] | None = None
    if num_warmups > 0:
        warmup_args = argparse.Namespace(**vars(args))
        warmup_args.num_prompts = num_warmups
        warmup_args.seed += 1
        warmup_requests = get_requests(warmup_args, tokenizer)

    requests = get_requests(args, tokenizer)
    is_multi_modal = any(request.multi_modal_data is not None for request in requests)
    request_outputs: list[RequestOutput] | None = None
    hf_output_tokens: int | None = None
    if args.backend == "vllm":
        if args.async_engine:
            elapsed_time = uvloop.run(
                run_vllm_async(
                    requests,
                    args.n,
                    AsyncEngineArgs.from_cli_args(args),
                    disable_detokenize=args.disable_detokenize,
                    do_profile=args.profile,
                    warmup_requests=warmup_requests,
                )
            )
        else:
            elapsed_time, request_outputs = run_vllm(
                requests,
                args.n,
                EngineArgs.from_cli_args(args),
                disable_detokenize=args.disable_detokenize,
                do_profile=args.profile,
                warmup_requests=warmup_requests,
                prequeue_requests=args.prequeue_requests,
                energy_meter=energy_meter,
            )
    elif args.backend == "hf":
        assert args.tensor_parallel_size == 1
        if args.profile:
            raise NotImplementedError("Profiling not implemented yet for backend='hf'.")
        elapsed_time, hf_output_tokens = run_hf(
            requests,
            args.model,
            tokenizer,
            args.n,
            args.hf_max_batch_size,
            args.trust_remote_code,
            args.disable_detokenize,
            dtype=args.dtype,
            enable_torch_compile=args.hf_enable_torch_compile,
            warmup_requests=warmup_requests,
        )
    elif args.backend == "vllm-chat":
        elapsed_time, request_outputs = run_vllm_chat(
            requests,
            args.n,
            EngineArgs.from_cli_args(args),
            disable_detokenize=args.disable_detokenize,
            do_profile=args.profile,
            warmup_requests=warmup_requests,
            prequeue_requests=args.prequeue_requests,
            energy_meter=energy_meter,
        )
    else:
        raise ValueError(f"Unknown backend: {args.backend}")

    if request_outputs:
        # Note: with the vllm and vllm-chat backends,
        # we have request_outputs, which we use to count tokens.
        total_prompt_tokens = 0
        total_output_tokens = 0
        for ro in request_outputs:
            if not isinstance(ro, RequestOutput):
                continue
            total_prompt_tokens += (
                len(ro.prompt_token_ids) if ro.prompt_token_ids else 0
            )
            total_output_tokens += sum(
                len(o.token_ids)
                for o in ro.outputs
                if o is not None and o.token_ids is not None
            )
    else:
        total_prompt_tokens = sum(r.prompt_len for r in requests)
        total_output_tokens = (
            hf_output_tokens
            if hf_output_tokens is not None
            else sum(r.expected_output_len for r in requests)
        )
    total_num_tokens = total_prompt_tokens + total_output_tokens

    if is_multi_modal and args.backend != "vllm-chat":
        print(
            "\033[91mWARNING\033[0m: Multi-modal request with "
            f"{args.backend} backend detected. The "
            "following metrics are not accurate because image tokens are not"
            " counted. See vllm-project/vllm/issues/9778 for details."
        )
        # TODO(vllm-project/vllm/issues/9778): Count multi-modal token length.
        # vllm-chat backend counts the image tokens now

    print(
        f"Throughput: {len(requests) / elapsed_time:.2f} requests/s, "
        f"{total_num_tokens / elapsed_time:.2f} total tokens/s, "
        f"{total_output_tokens / elapsed_time:.2f} output tokens/s"
    )
    print(f"Total num prompt tokens:  {total_prompt_tokens}")
    print(f"Total num output tokens:  {total_output_tokens}")

    energy_results = (
        energy_meter.get_results(total_output_tokens) if energy_meter else {}
    )
    if energy_results:
        print(f"GPU energy: {energy_results['gpu_energy_j']:.3f} J")
        print(f"Average total GPU power: {energy_results['gpu_avg_power_w']:.3f} W")
        if (
            energy_per_token := energy_results["gpu_energy_per_output_token_j"]
        ) is not None:
            print(f"GPU energy per output token: {energy_per_token:.6f} J/token")

    # Output JSON results if specified
    if args.output_json:
        results = {
            "model_id": args.model,
            "elapsed_time": elapsed_time,
            "num_requests": len(requests),
            "total_num_tokens": total_num_tokens,
            "requests_per_second": len(requests) / elapsed_time,
            "tokens_per_second": total_num_tokens / elapsed_time,
        }
        results.update(energy_results)
        with open(args.output_json, "w") as f:
            json.dump(results, f, indent=4)
        save_to_pytorch_benchmark_format(args, results)
