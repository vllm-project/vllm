# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import pathlib
from copy import deepcopy

from tblib import pickling_support

# ruff: noqa

# Install support for pickling exceptions so that we can nicely propagate
# failures from tests running in a subprocess.
# This should be run before any custom exception subclasses are defined.
pickling_support.install()

import os


def _cgroup_v2_cpu_quota() -> int | None:
    try:
        with open("/sys/fs/cgroup/cpu.max") as f:
            quota, period = f.read().split()
    except (OSError, ValueError):
        return None
    return None if quota == "max" else max(1, int(quota) // int(period))


# torch sizes its CPU thread pool from OMP_NUM_THREADS on first use, otherwise
# from the physical core count, which ignores the container's CPU quota and
# gets parallel CPU ops throttled. Size it before torch loads and for this
# process only: torch.set_num_threads() here breaks tests that fork, and a
# leftover OMP_NUM_THREADS would override how vLLM sizes its own workers.
_cpu_quota = _cgroup_v2_cpu_quota()
if (
    "OMP_NUM_THREADS" not in os.environ
    and _cpu_quota is not None
    and _cpu_quota < len(os.sched_getaffinity(0))
):
    os.environ["OMP_NUM_THREADS"] = str(_cpu_quota)
    import torch

    torch.get_num_threads()
    del os.environ["OMP_NUM_THREADS"]

import http.server
import json
import math
import mimetypes
import socket
import tempfile
import threading
from collections.abc import Generator
from contextlib import nullcontext
from enum import Enum
from typing import Any, Callable, TypedDict, TypeVar, cast, TYPE_CHECKING, Optional

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.transformers_utils.repo_utils import hf_api
from PIL import Image
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BatchEncoding,
    BatchFeature,
)
from transformers.models.auto.auto_factory import _BaseAutoModelClass

from tests.models.utils import (
    TokensTextLogprobs,
    TokensTextLogprobsPromptLogprobs,
    softmax,
)
from vllm import LLM, SamplingParams, envs
from vllm.assets.audio import AudioAsset
from vllm.assets.image import ImageAsset
from vllm.assets.video import VideoAsset
from vllm.config.cache import CacheConfig
from vllm.config.model import ConvertOption, RunnerOption, _get_and_verify_dtype
from vllm.connections import global_http_connection
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.logger import init_logger
from vllm.logprobs import Logprob
from vllm.multimodal.media import MediaWithBytes
from vllm.multimodal.utils import fetch_image
from vllm.outputs import EmbeddingOutput, RequestOutput
from vllm.platforms import current_platform
from vllm.sampling_params import BeamSearchParams
from vllm.transformers_utils.repo_utils import with_retry
from vllm.transformers_utils.utils import maybe_model_redirect
from vllm.utils.collection_utils import is_list_of
from vllm.utils.torch_utils import (
    _cgroup_cpu_limit,
    available_cpu_count,
    set_default_torch_num_threads,
)

from torch._inductor.utils import fresh_cache


if TYPE_CHECKING:
    from transformers import PythonBackend, TokenizersBackend
    from transformers.generation.utils import GenerateOutput


logger = init_logger(__name__)


@pytest.fixture
def sample_json_schema():
    return {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "skills": {
                "type": "array",
                "items": {
                    "type": "string",
                },
            },
            "grade": {
                "type": "string",
                "pattern": "^[A-D]$",
            },
            "email": {
                "type": "string",
                "pattern": "^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}$",
            },
            "work_history": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "company": {"type": "string"},
                        "duration": {
                            "type": "number",
                            "minimum": 0.0,
                            "maximum": 100.0,
                        },
                        "position": {"type": "string"},
                    },
                    "required": ["company", "duration", "position"],
                    "additionalProperties": False,
                },
                "minItems": 0,
                "maxItems": 3,
            },
        },
        "required": ["name", "age", "skills", "grade", "email", "work_history"],
        "additionalProperties": False,
        "minProperties": 1,
        "maxProperties": 10,
    }


_TEST_DIR = os.path.dirname(__file__)
_TEST_PROMPTS = [os.path.join(_TEST_DIR, "prompts", "example.txt")]
_LONG_PROMPTS = [os.path.join(_TEST_DIR, "prompts", "summary.txt")]

_M = TypeVar("_M")

_PromptMultiModalInput = list[_M] | list[list[_M]]

PromptImageInput = _PromptMultiModalInput[Image.Image]
PromptAudioInput = _PromptMultiModalInput[tuple[np.ndarray, int]]
PromptVideoInput = _PromptMultiModalInput[np.ndarray]


def _read_prompts(filename: str) -> list[str]:
    with open(filename) as f:
        prompts = f.readlines()
        return prompts


class ImageAssetPrompts(TypedDict):
    stop_sign: str
    cherry_blossom: str


class ImageTestAssets(list[ImageAsset]):
    def __init__(self) -> None:
        super().__init__(
            [
                ImageAsset("stop_sign"),
                ImageAsset("cherry_blossom"),
            ]
        )

    def prompts(self, prompts: ImageAssetPrompts) -> list[str]:
        """
        Convenience method to define the prompt for each test image.

        The order of the returned prompts matches the order of the
        assets when iterating through this object.
        """
        return [prompts["stop_sign"], prompts["cherry_blossom"]]


class VideoAssetPrompts(TypedDict):
    baby_reading: str


class VideoTestAssets(list[VideoAsset]):
    def __init__(self) -> None:
        super().__init__(
            [
                VideoAsset("baby_reading"),
            ]
        )

    def prompts(self, prompts: VideoAssetPrompts) -> list[str]:
        return [prompts["baby_reading"]]


class AudioAssetPrompts(TypedDict):
    mary_had_lamb: str
    winning_call: str


class AudioTestAssets(list[AudioAsset]):
    def __init__(self) -> None:
        super().__init__(
            [
                AudioAsset("mary_had_lamb"),
                AudioAsset("winning_call"),
            ]
        )

    def prompts(self, prompts: AudioAssetPrompts) -> list[str]:
        return [prompts["mary_had_lamb"], prompts["winning_call"]]


IMAGE_ASSETS = ImageTestAssets()
"""Singleton instance of {class}`ImageTestAssets`."""
VIDEO_ASSETS = VideoTestAssets()
"""Singleton instance of {class}`VideoTestAssets`."""
AUDIO_ASSETS = AudioTestAssets()
"""Singleton instance of {class}`AudioTestAssets`."""


@pytest.fixture(autouse=True)
def init_test_http_connection():
    # pytest_asyncio may use a different event loop per test
    # so we need to make sure the async client is created anew
    global_http_connection.reuse_client = False


@pytest.fixture
def dist_init():
    from tests.utils import ensure_current_vllm_config

    # Close the fd returned by mkstemp; FileStore opens the path itself.
    # Leaving it open leaks one FD per test and eventually exhausts the
    # ulimit, causing FileStore's destructor to throw c10::DistStoreError
    # ("Too many open files") during gc and abort the process.
    fd, temp_file = tempfile.mkstemp()
    os.close(fd)

    try:
        with ensure_current_vllm_config():
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"file://{temp_file}",
                local_rank=0,
                backend=current_platform.dist_backend,
            )
            initialize_model_parallel(1, 1)
            yield
        cleanup_dist_env_and_memory()
    finally:
        with contextlib.suppress(OSError):
            os.unlink(temp_file)


@pytest.fixture
def default_vllm_config():
    """Set a default VllmConfig for tests that directly test CustomOps or pathways
    that use get_current_vllm_config() outside of a full engine context.
    """
    from vllm.config import VllmConfig, set_current_vllm_config

    config = VllmConfig()
    with set_current_vllm_config(config):
        yield config


@pytest.fixture()
def should_do_global_cleanup_after_test(request) -> bool:
    """Allow subdirectories to skip global cleanup by overriding this fixture.
    This can provide a ~10x speedup for non-GPU unit tests since they don't need
    to initialize torch.
    """

    return not request.node.get_closest_marker("skip_global_cleanup")


@pytest.fixture(autouse=True)
def cleanup_fixture(should_do_global_cleanup_after_test: bool):
    yield
    if should_do_global_cleanup_after_test:
        cleanup_dist_env_and_memory()


@pytest.fixture
def workspace_init():
    """Initialize the workspace manager for tests that need it.

    This fixture initializes the workspace manager with the current
    platform's accelerator device if available, and resets it after the test
    completes. Tests that create a full vLLM engine should NOT use this
    fixture as the engine will initialize the workspace manager itself.
    """
    from vllm.v1.worker.workspace import (
        init_workspace_manager,
        reset_workspace_manager,
    )

    if torch.accelerator.is_available():
        init_workspace_manager(torch.device(0))
    yield
    reset_workspace_manager()


def narrow_dummy_fp8_init(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep dummy FP8 weights within +-1, as before full-range dummy FP8 codes.

    For tests that compare dummy-weight outputs of paths that are not bitwise
    equivalent (greedy tokens across engines, fused vs. unfused kernels).
    Full-range FP8 codes, NVFP4 block scales included, scale up activations,
    so rounding noise flips near-tied greedy tokens or exceeds absolute
    tolerances. The patch applies to this process only, so the engine core
    runs in process; the model must also run in it (one worker, no
    multiprocessing executor).
    """
    from vllm.model_executor.model_loader import dummy_loader

    original = dummy_loader.initialize_single_dummy_weight

    def initialize(param: torch.Tensor, *args, **kwargs) -> None:
        if param.is_floating_point() and torch.finfo(param.dtype).bits == 8:
            kwargs.setdefault("low", -1.0)
            kwargs.setdefault("high", 1.0)
        original(param, *args, **kwargs)

    monkeypatch.setattr(dummy_loader, "initialize_single_dummy_weight", initialize)
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")


@pytest.fixture
def narrow_dummy_fp8_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    narrow_dummy_fp8_init(monkeypatch)


@pytest.fixture(scope="session", autouse=True)
def release_dynamo_tracked_fakes():
    """Clear ShapeEnv.tracked_fakes once Dynamo has built a frame's guards.

    The tracked FakeTensors and their ShapeEnv form a cycle through C++ SymInts
    that gc cannot collect. torch only clears the list for registered backends
    (https://github.com/pytorch/pytorch/pull/193015, torch >= 2.15), not for
    the callable backends the tests compile with.
    """
    from torch._dynamo import convert_frame

    original = convert_frame.clear_compile_context_weakrefs

    def clear_compile_context_weakrefs(tracer_output, compiler_fn):
        original(tracer_output, compiler_fn)
        output_graph = tracer_output and tracer_output.output_graph_for_cleanup
        if output_graph is not None and not output_graph.export:
            output_graph.tracked_fakes.clear()

    convert_frame.clear_compile_context_weakrefs = clear_compile_context_weakrefs
    yield
    convert_frame.clear_compile_context_weakrefs = original


@pytest.fixture(autouse=True)
def dynamo_reset():
    yield
    torch._dynamo.reset()

    # These caches are unbounded or keyed by pattern and ShapeEnv objects, so in
    # a process that compiles once per test they grow until every full
    # gc.collect() takes seconds.
    from torch._inductor.pattern_matcher import PatternPrettyPrinter
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    PatternPrettyPrinter.run.cache_clear()
    for attr in vars(ShapeEnv).values():
        if hasattr(attr, "cache_clear"):
            attr.cache_clear()


@pytest.fixture
def example_prompts() -> list[str]:
    return [prompt for filename in _TEST_PROMPTS for prompt in _read_prompts(filename)]


@pytest.fixture(scope="session")
def image_assets() -> ImageTestAssets:
    return IMAGE_ASSETS


@pytest.fixture(scope="session")
def video_assets() -> VideoTestAssets:
    return VIDEO_ASSETS


@pytest.fixture(scope="session")
def audio_assets() -> AudioTestAssets:
    return AUDIO_ASSETS


_T = TypeVar("_T", nn.Module, torch.Tensor, BatchEncoding, BatchFeature, dict)
_R = TypeVar("_R")


def _fix_v4_tied_weights_keys(model_cls: type) -> None:
    """Convert a v4 list-format _tied_weights_keys to the transformers v5 dict form."""
    tied = getattr(model_cls, "_tied_weights_keys", None)
    if not isinstance(tied, list) or not tied:
        return
    result = {
        k: "model.embed_tokens.weight"
        for k in tied
        if "lm_head" in k and k.endswith(".weight")
    }
    if result:
        setattr(model_cls, "_tied_weights_keys", result)


class HfRunner:
    def get_default_device(self):
        from vllm.platforms import current_platform

        return "cpu" if current_platform.is_cpu() else current_platform.device_type

    def wrap_device(self, x: _T, device: str | None = None) -> _T:
        if x is None or isinstance(x, (bool,)):
            return x

        if device is None:
            device = self.device

        if isinstance(x, dict):
            return {k: self.wrap_device(v, device) for k, v in x.items()}

        if hasattr(x, "device") and x.device.type == device:
            return x

        return x.to(device)

    def __init__(
        self,
        model_name: str,
        dtype: str = "auto",
        *,
        revision: str | None = None,
        model_kwargs: dict[str, Any] | None = None,
        trust_remote_code: bool = False,
        is_sentence_transformer: bool = False,
        is_cross_encoder: bool = False,
        skip_tokenizer_init: bool = False,
        auto_cls: type[_BaseAutoModelClass] = AutoModelForCausalLM,
        tokenizer_name: str | None = None,
        processor: Any | None = None,
        # Set this to avoid hanging issue
        default_torch_num_threads: int | None = None,
    ) -> None:
        init_ctx = (
            nullcontext()
            if default_torch_num_threads is None
            else set_default_torch_num_threads(default_torch_num_threads)
        )

        with init_ctx:
            self._init(
                model_name=model_name,
                dtype=dtype,
                revision=revision,
                model_kwargs=model_kwargs,
                trust_remote_code=trust_remote_code,
                is_sentence_transformer=is_sentence_transformer,
                is_cross_encoder=is_cross_encoder,
                skip_tokenizer_init=skip_tokenizer_init,
                auto_cls=auto_cls,
                tokenizer_name=tokenizer_name,
                processor=processor,
            )

    def _init(
        self,
        model_name: str,
        dtype: str = "auto",
        *,
        revision: str | None = None,
        model_kwargs: dict[str, Any] | None = None,
        trust_remote_code: bool = False,
        is_sentence_transformer: bool = False,
        is_cross_encoder: bool = False,
        skip_tokenizer_init: bool = False,
        auto_cls: type[_BaseAutoModelClass] = AutoModelForCausalLM,
        tokenizer_name: str | None = None,
        processor: Any | None = None,
    ) -> None:
        model_name = maybe_model_redirect(model_name)
        self.model_name = model_name

        self.config = AutoConfig.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
        )
        # HF runner should use the HF config so that it's consistent with the HF model
        if self.config.__module__.startswith("vllm.transformers_utils.configs"):
            from transformers.models.auto.configuration_auto import CONFIG_MAPPING

            del CONFIG_MAPPING._extra_content[self.config.model_type]
            self.config = AutoConfig.from_pretrained(
                model_name,
                trust_remote_code=trust_remote_code,
            )
        self.device = self.get_default_device()
        self.dtype = dtype = _get_and_verify_dtype(
            self.model_name,
            self.config,
            dtype=dtype,
            is_pooling_model=is_sentence_transformer or is_cross_encoder,
            config_format="hf",
        )

        model_kwargs = model_kwargs if model_kwargs is not None else {}
        model_kwargs.setdefault("dtype", dtype)

        if is_sentence_transformer:
            # Lazy init required for AMD CI
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(
                model_name,
                revision=revision,
                device=self.device,
                model_kwargs=model_kwargs,
                trust_remote_code=trust_remote_code,
            )
        elif is_cross_encoder:
            # Lazy init required for AMD CI
            from sentence_transformers import CrossEncoder

            self.model = CrossEncoder(
                model_name,
                revision=revision,
                device=self.device,
                automodel_args=model_kwargs,
                trust_remote_code=trust_remote_code,
            )
        else:
            if trust_remote_code and hasattr(self.config, "auto_map"):
                cls_ref = self.config.auto_map.get(auto_cls.__name__)
                if cls_ref is not None:
                    from vllm.transformers_utils.dynamic_module import (
                        try_get_class_from_dynamic_module,
                    )

                    model_cls = try_get_class_from_dynamic_module(
                        cls_ref,
                        model_name,
                        trust_remote_code=trust_remote_code,
                        warn_on_fail=False,
                    )
                    if model_cls is not None:
                        _fix_v4_tied_weights_keys(model_cls)

            from transformers.integrations import is_deepspeed_zero3_enabled

            # On ROCm, avoid a converted CPU copy when downcasting FP32 references.
            # Same-dtype CPU loads can stay lazily mapped and use less host RAM.
            # Leave customized, remote, and quantized loading unchanged.
            if (
                current_platform.is_rocm()
                and self.device == "cuda"
                and auto_cls is AutoModelForCausalLM
                and revision is None
                and model_kwargs.keys() == {"dtype"}
                and self.config.dtype == torch.float32
                and model_kwargs["dtype"] in (torch.float16, torch.bfloat16)
                and not (trust_remote_code and hasattr(self.config, "auto_map"))
                and getattr(self.config, "quantization_config", None) is None
                and getattr(
                    self.config.get_text_config(decoder=True),
                    "quantization_config",
                    None,
                )
                is None
                and not is_deepspeed_zero3_enabled()
            ):
                model_kwargs = {
                    **model_kwargs,
                    "device_map": torch.device(
                        "cuda", torch.accelerator.current_device_index()
                    ),
                }

            # aiter-rope launches on the wrong GPU when the model is split across
            # devices: https://github.com/huggingface/kernels-community/pull/1406
            if current_platform.is_rocm() and model_kwargs.get("device_map") == "auto":
                model_kwargs = {**model_kwargs, "use_kernels": False}

            model = cast(
                nn.Module,
                auto_cls.from_pretrained(
                    model_name,
                    revision=revision,
                    trust_remote_code=trust_remote_code,
                    **model_kwargs,
                ),
            )

            # In case some unquantized custom models are not in the same dtype.
            if getattr(model, "quantization_method", None) is None and any(
                p.dtype != self.dtype for p in model.parameters()
            ):
                for parameter in model.parameters():
                    if parameter.is_floating_point() or parameter.is_complex():
                        parameter.data = parameter.data.to(dtype=self.dtype)

            if len({p.device for p in model.parameters()}) < 2:
                model = model.to(device=self.device)

            self.model = model

        if not skip_tokenizer_init:
            self.tokenizer: "PythonBackend | TokenizersBackend" = (
                AutoTokenizer.from_pretrained(
                    tokenizer_name or model_name,
                    trust_remote_code=trust_remote_code,
                )
            )

        if processor is not None:
            self.processor = processor
        else:
            # don't put this import at the top level
            # it will call torch.accelerator.device_count()
            from transformers import AutoProcessor

            # A concurrent refresh of the shared HF cache can briefly hide
            # processor configuration files. Retry just as model config loading
            # does in vllm.transformers_utils.config.
            self.processor = with_retry(
                lambda: AutoProcessor.from_pretrained(
                    model_name,
                    trust_remote_code=trust_remote_code,
                ),
                f"Error loading processor for {model_name}",
            )
        if skip_tokenizer_init:
            if self.processor is None:
                raise ValueError(
                    "skip_tokenizer_init=True requires processor initialization."
                )
            self.tokenizer = self.processor.tokenizer

    def get_inputs(
        self,
        prompts: list[str] | list[list[int]],
        images: PromptImageInput | None = None,
        videos: PromptVideoInput | None = None,
        audios: PromptAudioInput | None = None,
        tokenization_kwargs: dict[str, Any] | None = None,
    ) -> list[BatchFeature | BatchEncoding | dict[str, torch.Tensor]]:
        if images is not None:
            assert len(prompts) == len(images)

        if videos is not None:
            assert len(prompts) == len(videos)

        if audios is not None:
            assert len(prompts) == len(audios)

        all_inputs: list[BatchFeature | BatchEncoding | dict[str, torch.Tensor]] = []
        for i, prompt in enumerate(prompts):
            if isinstance(prompt, str):
                if self.processor is None:
                    raise RuntimeError(
                        "HfRunner.processor is not initialized. "
                        "Pass processor=... to HfRunner or set "
                        "hf_model.processor before generation."
                    )
                # Create a copy to avoid modifying the original dict
                processor_kwargs = (
                    tokenization_kwargs.copy()
                    if tokenization_kwargs is not None
                    else {}
                )
                processor_kwargs.update(
                    {
                        "text": prompt,
                        "return_tensors": "pt",
                    }
                )
                if images is not None and (image := images[i]) is not None:
                    processor_kwargs["images"] = image
                if videos is not None and (video := videos[i]) is not None:
                    processor_kwargs["videos"] = video
                if audios is not None and (audio_inputs := audios[i]) is not None:
                    # HACK - not all processors take sampling_rate; we should
                    # clean this up in the future.
                    if len(audio_inputs) == 2:
                        audio, sr = audio_inputs
                        processor_kwargs["audio"] = audio
                        processor_kwargs["sampling_rate"] = sr
                    else:
                        processor_kwargs["audio"] = audio_inputs

                inputs = self.processor(**processor_kwargs)
                if isinstance(inputs, BatchFeature):
                    inputs = inputs.to(dtype=self.dtype)
                all_inputs.append(inputs)
            else:
                # check that prompt is (batched) list of integers (token ids)
                if not is_list_of(prompt, typ=int, check="all"):
                    raise ValueError(
                        "Prompt must be a list of ints corresponding to the prompt token ids."
                    )
                # check that no multimodal input is provided
                if images or videos or audios:
                    raise ValueError(
                        "When providing prompt token ids multimodal inputs are not supported."
                    )
                input_dict = {
                    "input_ids": torch.tensor(prompt, dtype=torch.long).unsqueeze(0),
                }
                all_inputs.append(input_dict)

        return all_inputs

    def get_prompt_embeddings(self, prompts: list[str]) -> list[torch.Tensor]:
        all_inputs = self.get_inputs(prompts)
        embeddings = []
        for inputs in all_inputs:
            input_ids = self.wrap_device(inputs)["input_ids"]
            embedding = self.model.get_input_embeddings()(input_ids).squeeze(0)
            embeddings.append(embedding)
        return embeddings

    def classify(self, prompts: list[str]) -> list[list[float]]:
        # output is final logits
        all_inputs = self.get_inputs(prompts)
        outputs: list[list[float]] = []
        problem_type = getattr(self.config, "problem_type", "")

        for inputs in all_inputs:
            output = self.model(**self.wrap_device(inputs))

            assert isinstance(output.logits, torch.Tensor)

            if problem_type == "regression":
                logits = output.logits[0].tolist()
            elif problem_type == "multi_label_classification":
                logits = output.logits.sigmoid()[0].tolist()
            else:
                logits = softmax(output.logits)[0].tolist()
            outputs.append(logits)

        return outputs

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        images: PromptImageInput | None = None,
        videos: PromptVideoInput | None = None,
        audios: PromptAudioInput | None = None,
        **kwargs: Any,
    ) -> list[tuple[list[list[int]], list[str]]]:
        all_inputs = self.get_inputs(
            prompts, images=images, videos=videos, audios=audios
        )

        outputs: list[tuple[list[list[int]], list[str]]] = []
        for inputs in all_inputs:
            generate_kwargs = dict(kwargs)
            generate_kwargs.setdefault("tokenizer", self.tokenizer)
            output_ids: torch.Tensor = self.model.generate(
                **self.wrap_device(inputs),
                use_cache=True,
                **generate_kwargs,
            )
            if self.processor is None:
                raise RuntimeError(
                    "HfRunner.processor is not initialized; cannot decode output."
                )
            output_str = self.processor.batch_decode(
                output_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            outputs.append((output_ids.cpu().tolist(), output_str))
        return outputs

    def generate_greedy(
        self,
        prompts: list[str] | list[list[int]],
        max_tokens: int,
        images: PromptImageInput | None = None,
        videos: PromptVideoInput | None = None,
        audios: PromptAudioInput | None = None,
        **kwargs: Any,
    ) -> list[tuple[list[int], str]]:
        outputs = self.generate(
            prompts,
            do_sample=False,
            max_new_tokens=max_tokens,
            images=images,
            videos=videos,
            audios=audios,
            **kwargs,
        )

        return [(output_ids[0], output_str[0]) for output_ids, output_str in outputs]

    def generate_beam_search(
        self,
        prompts: list[str],
        beam_width: int,
        max_tokens: int,
        images: PromptImageInput | None = None,
        videos: PromptVideoInput | None = None,
        audios: PromptAudioInput | None = None,
    ) -> list[tuple[list[list[int]], list[str]]]:
        outputs = self.generate(
            prompts,
            do_sample=False,
            max_new_tokens=max_tokens,
            num_beams=beam_width,
            num_return_sequences=beam_width,
            images=images,
            videos=videos,
            audios=audios,
        )

        for i in range(len(outputs)):
            output_ids, output_str = outputs[i]
            for j in range(len(output_ids)):
                output_ids[j] = [
                    x for x in output_ids[j] if x != self.tokenizer.pad_token_id
                ]
            outputs[i] = (output_ids, output_str)
        return outputs

    def generate_greedy_logprobs(
        self,
        prompts: list[str],
        max_tokens: int,
        images: PromptImageInput | None = None,
        videos: PromptVideoInput | None = None,
        audios: PromptAudioInput | None = None,
        **kwargs: Any,
    ) -> list[list[torch.Tensor]]:
        all_inputs = self.get_inputs(
            prompts, images=images, videos=videos, audios=audios
        )

        all_logprobs: list[list[torch.Tensor]] = []
        for inputs in all_inputs:
            generate_kwargs = dict(kwargs)
            generate_kwargs.setdefault("tokenizer", self.tokenizer)
            output: "GenerateOutput" = self.model.generate(
                **self.wrap_device(inputs),
                use_cache=True,
                do_sample=False,
                max_new_tokens=max_tokens,
                output_hidden_states=True,
                return_dict_in_generate=True,
                **generate_kwargs,
            )
            seq_logprobs = self._hidden_states_to_seq_logprobs(output.hidden_states)
            all_logprobs.append(seq_logprobs)
        return all_logprobs

    def _hidden_states_to_seq_logprobs(
        self,
        hidden_states: tuple[tuple[torch.Tensor, ...], ...],
    ) -> list[torch.Tensor]:
        output_embeddings = self.model.get_output_embeddings()

        seq_logprobs: list[torch.Tensor] = []
        for _, hidden_state in enumerate(hidden_states):
            last_hidden_states = hidden_state[-1][0]
            logits = torch.matmul(
                last_hidden_states.to(
                    device=output_embeddings.weight.device,
                    dtype=output_embeddings.weight.dtype,
                ),
                output_embeddings.weight.t(),
            )
            if getattr(output_embeddings, "bias", None) is not None:
                logits += output_embeddings.bias.unsqueeze(0)
            logprobs = F.log_softmax(logits, dim=-1, dtype=torch.float32)
            seq_logprobs.append(logprobs)

        return seq_logprobs

    def _hidden_states_to_logprobs(
        self,
        hidden_states: tuple[tuple[torch.Tensor, ...], ...],
        num_logprobs: int | None,
    ) -> tuple[list[dict[int, float]], int]:
        seq_logprobs = self._hidden_states_to_seq_logprobs(hidden_states)
        output_len = len(hidden_states)

        # convert to dict
        seq_logprobs_lst: list[dict[int, float]] = []
        for tok_logprobs in seq_logprobs:
            # Keep only the last position: the first step (and every step when
            # use_cache=False) also returns logprobs for the preceding tokens.
            tok_logprobs = tok_logprobs[-1, :].reshape(1, -1)
            topk = tok_logprobs.topk(num_logprobs)

            tok_logprobs_dct = {}
            for token_id, logprob in zip(topk.indices[0], topk.values[0]):
                tok_logprobs_dct[token_id.item()] = logprob.item()

            seq_logprobs_lst.append(tok_logprobs_dct)

        return (
            seq_logprobs_lst,
            output_len,
        )

    def generate_greedy_logprobs_limit(
        self,
        prompts: list[str],
        max_tokens: int,
        num_logprobs: int | None,
        images: PromptImageInput | None = None,
        audios: PromptAudioInput | None = None,
        videos: PromptVideoInput | None = None,
        use_cache: bool = True,
        tokenization_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> list[TokensTextLogprobs]:
        all_inputs = self.get_inputs(
            prompts,
            images=images,
            videos=videos,
            audios=audios,
            tokenization_kwargs=tokenization_kwargs,
        )

        all_logprobs: list[list[dict[int, float]]] = []
        all_output_ids: list[list[int]] = []
        all_output_strs: list[str] = []

        for inputs in all_inputs:
            generate_kwargs = dict(kwargs)
            generate_kwargs.setdefault("tokenizer", self.tokenizer)
            output: "GenerateOutput" = self.model.generate(
                **self.wrap_device(inputs),
                use_cache=use_cache,
                do_sample=False,
                max_new_tokens=max_tokens,
                output_hidden_states=True,
                return_dict_in_generate=True,
                **generate_kwargs,
            )

            # Encoder-decoder models return decoder_hidden_states instead of
            # hidden_states
            hidden_states = (
                getattr(output, "hidden_states", None) or output.decoder_hidden_states
            )

            (
                seq_logprobs_lst,
                output_len,
            ) = self._hidden_states_to_logprobs(hidden_states, num_logprobs)

            all_logprobs.append(seq_logprobs_lst)
            seq_ids = output.sequences[0]
            output_len = len(seq_logprobs_lst)
            output_ids = seq_ids[-output_len:]
            all_output_ids.append(output_ids.tolist())
            all_output_strs.append(self.tokenizer.decode(output_ids))

        outputs = zip(all_output_ids, all_output_strs, all_logprobs)
        return [
            (output_ids, output_str, output_logprobs)
            for output_ids, output_str, output_logprobs in outputs
        ]

    def encode(self, prompts: list[str], *args, **kwargs) -> list[list[torch.Tensor]]:
        return self.model.encode(prompts, *args, **kwargs)

    def predict(self, prompts: list[list[str]], *args, **kwargs) -> torch.Tensor:
        return self.model.predict(prompts, *args, convert_to_tensor=True, **kwargs)

    def __enter__(self):
        if current_platform.is_rocm() or current_platform.is_xpu():
            # Record starting memory usage stats on ROCm/XPU so that we can
            # wait for memory to roughly settle back below these levels on
            # shutdown. This is helpful in cases where the HfRunner is
            # initialized after significant GPU memory is already occupied,
            # e.g. in
            # tests/basic_correctness/models/test_basic_correctness.py::test_models_distributed
            # where vllm worker processes are still alive and holding GPU
            # memory when hf_runner.__exit__ is called.
            from tests.utils import record_gpu_memory_usage_stats

            if (device_count := current_platform.device_count()) > 0:
                devices = list(range(device_count))
                mem_usage_stats = record_gpu_memory_usage_stats(devices=devices)
                self.threshold_ratios = {
                    device: 0.05 + mem_used / mem_tot
                    for device, (mem_used, mem_tot) in mem_usage_stats.items()
                }
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        from tests.utils import wait_for_memory_to_settle

        del self.model
        cleanup_dist_env_and_memory()
        # ROCm/XPU free VRAM lazily; wait so a runner started right after this
        # HF model exits does not OOM on its startup memory guard.
        wait_for_memory_to_settle(
            threshold_ratio=getattr(self, "threshold_ratios", None)
        )
        if hasattr(self, "threshold_ratios"):
            del self.threshold_ratios


@pytest.fixture(scope="session")
def hf_runner():
    return HfRunner


def _default_block_size() -> int:
    if current_platform.is_xpu():
        return 64
    if current_platform.is_cpu():
        return 128
    return 16


class VllmRunner:
    """
    The default value of some arguments have been modified from
    {class}`~vllm.LLM` as follows:

    - `seed`: Set to `0` instead of `None` for test reproducibility.
    - `max_model_len`: Set to `1024` instead of `None` to reduce memory usage.
    - `block_size`: To reduce memory usage, set default to `64` if on XPU
        devices, otherwise default to `16`.
    - `enable_chunked_prefill`: Set to `False` instead of `None` for
      test reproducibility.
    - `enforce_eager`: Set to `False` to test CUDA graph.
    - `kernel_config.enable_jit_warmup`: Set to `False` to reduce test startup
      time.
    """

    def __init__(
        self,
        model_name: str,
        runner: RunnerOption = "auto",
        convert: ConvertOption = "auto",
        tokenizer_name: str | None = None,
        tokenizer_mode: str = "auto",
        trust_remote_code: bool = False,
        seed: int = 0,
        max_model_len: int | None = 1024,
        dtype: str = "auto",
        disable_log_stats: bool = True,
        tensor_parallel_size: int = 1,
        block_size: int = _default_block_size(),
        enable_chunked_prefill: bool | None = False,
        enforce_eager: bool | None = False,
        # Set this to avoid hanging issue
        default_torch_num_threads: int | None = None,
        **kwargs,
    ) -> None:
        init_ctx = (
            nullcontext()
            if default_torch_num_threads is None
            else set_default_torch_num_threads(default_torch_num_threads)
        )

        kwargs.setdefault("kernel_config", {"enable_jit_warmup": False})

        if not kwargs.get("compilation_config", None):
            # Note(@tdoublep): This is set to 4 because some tests (e.g., hybrid
            # model tests) may set max_num_seqs=4. If min cudagraph_capture_size is
            # set to larger than max_num_seqs, then it will lead to *no* graphs
            # being captured which can trigger edge cases that we don't handle yet.
            kwargs["compilation_config"] = {"cudagraph_capture_sizes": [4]}

            # Make sure we have atleast one cudagraph large enough for a single decode.
            if (speculative_config := kwargs.get("speculative_config")) and (
                num_speculative_tokens := speculative_config["num_speculative_tokens"]
            ):
                kwargs["compilation_config"]["cudagraph_capture_sizes"].append(
                    num_speculative_tokens + 1
                )

        from vllm.platforms import current_platform

        # Only wait on the devices this engine will actually occupy. On a shared
        # node the visible set can include GPUs owned by other processes that
        # never free, which would otherwise time out the settle wait below.
        # ``device_ids`` may pin the engine to specific, possibly non-contiguous
        # GPUs; see ``resolve_engine_devices``.
        from tests.utils import resolve_engine_devices

        device_ids = kwargs.get("device_ids")
        num_engine_devices = (
            tensor_parallel_size
            * int(kwargs.get("pipeline_parallel_size", 1))
            * int(kwargs.get("prefill_context_parallel_size", 1))
            * int(kwargs.get("data_parallel_size", 1))
        )
        engine_devices = resolve_engine_devices(device_ids, num_engine_devices)
        pinned = bool(device_ids) and all(
            isinstance(d, int) for d in (device_ids or [])
        )
        self._engine_device_ids: list[int] | None = (
            list(engine_devices) if pinned else None
        )

        if current_platform.is_rocm():
            # An unset utilization resolves to 1.0 with the extensible KV cache,
            # which no longer needs the memory free up front; wait for the
            # standard fraction in that case.
            gpu_memory_utilization = (
                kwargs.get("gpu_memory_utilization")
                or CacheConfig.DEFAULT_GPU_MEMORY_UTILIZATION
            )
            # V1 startup requires free_memory >= total * gpu_memory_utilization.
            # ROCm CI can hand a test a device that is still lazily releasing
            # VRAM from a previous process, so wait before constructing LLM.
            from tests.utils import wait_for_memory_to_settle

            wait_for_memory_to_settle(
                threshold_ratio=1.0 - gpu_memory_utilization,
                devices=engine_devices,
            )
        elif current_platform.is_xpu():
            # The XPU/oneAPI runtime keeps ~1 GiB of context resident in the
            # parent pytest process for its whole lifetime (grown by in-process
            # HfRunner models), and distributed tests additionally allocate a
            # CCL context in the engine subprocess. The default utilization of
            # 0.92 leaves too little headroom for both, so lower it on XPU when
            # the caller did not request an explicit value.
            if kwargs.get("gpu_memory_utilization") is None:
                kwargs["gpu_memory_utilization"] = 0.9
            gpu_memory_utilization = kwargs["gpu_memory_utilization"]
            # XPU (Level Zero) can also release device memory lazily after a
            # previous engine shuts down, so wait before constructing LLM.
            from tests.utils import wait_for_memory_to_settle

            wait_for_memory_to_settle(
                threshold_ratio=1.0 - gpu_memory_utilization,
                devices=engine_devices,
            )

        with init_ctx:
            self.llm = LLM(
                model=model_name,
                runner=runner,
                convert=convert,
                tokenizer=tokenizer_name,
                tokenizer_mode=tokenizer_mode,
                trust_remote_code=trust_remote_code,
                dtype=dtype,
                seed=seed,
                enforce_eager=enforce_eager,
                disable_log_stats=disable_log_stats,
                tensor_parallel_size=tensor_parallel_size,
                max_model_len=max_model_len,
                block_size=block_size,
                enable_chunked_prefill=enable_chunked_prefill,
                **kwargs,
            )

    def get_inputs(
        self,
        prompts: list[str]
        | list[torch.Tensor]
        | list[list[int]]
        | list[dict[str, Any]],
        images: PromptImageInput | None = None,
        videos: PromptVideoInput | None = None,
        audios: PromptAudioInput | None = None,
    ) -> list[dict[str, Any]]:
        if any(
            x is not None and len(x) != len(prompts) for x in [images, videos, audios]
        ):
            raise ValueError(
                "All non-None multimodal inputs must have the same length as prompts"
            )

        inputs = list[dict[str, Any]]()
        for i, prompt in enumerate(prompts):
            # If we're passing an encoder/decoder prompt, we assume it
            # already contains the multimodal data in the prompt
            if isinstance(prompt, dict):
                assert images is None and audios is None and videos is None
                inputs.append(prompt.copy())
            else:
                prompt_dict = dict[str, Any]()
                if isinstance(prompt, str):
                    prompt_dict["prompt"] = prompt
                elif isinstance(prompt, list):
                    prompt_dict["prompt_token_ids"] = prompt
                else:
                    prompt_dict["prompt_embeds"] = prompt

                multi_modal_data = dict[str, Any]()
                if images is not None and (image := images[i]) is not None:
                    multi_modal_data["image"] = image
                if videos is not None and (video := videos[i]) is not None:
                    multi_modal_data["video"] = video
                if audios is not None and (audio := audios[i]) is not None:
                    multi_modal_data["audio"] = audio

                if multi_modal_data:
                    prompt_dict["multi_modal_data"] = multi_modal_data

                inputs.append(prompt_dict)

        return inputs

    def generate(
        self,
        prompts: list[str] | list[torch.Tensor] | list[list[int]],
        sampling_params: SamplingParams,
        images: PromptImageInput | None = None,
        videos: PromptVideoInput | None = None,
        audios: PromptAudioInput | None = None,
        return_logprobs: bool = False,
        **kwargs: Any,
    ) -> list[tuple[list[list[int]], list[str]]] | tuple[list, list]:
        inputs = self.get_inputs(prompts, images=images, videos=videos, audios=audios)

        req_outputs = self.llm.generate(
            inputs, sampling_params=sampling_params, **kwargs
        )

        outputs: list[tuple[list[list[int]], list[str]]] = []
        logprobs = []
        for req_output in req_outputs:
            prompt_str = req_output.prompt
            prompt_ids = req_output.prompt_token_ids
            assert prompt_ids is not None
            req_sample_output_ids: list[list[int]] = []
            req_sample_output_strs: list[str] = []
            req_logprobs: list[dict[int, Logprob] | None] = []
            if req_output.prompt_logprobs:
                req_logprobs.extend(req_output.prompt_logprobs)
            for sample in req_output.outputs:
                output_str = sample.text
                output_ids = list(sample.token_ids)
                req_sample_output_ids.append(prompt_ids + output_ids)
                req_sample_output_strs.append((prompt_str or "") + output_str)
                if sample.logprobs:
                    req_logprobs.extend(sample.logprobs)
            outputs.append((req_sample_output_ids, req_sample_output_strs))
            logprobs.append(req_logprobs)
        return outputs if not return_logprobs else (outputs, logprobs)

    @staticmethod
    def _final_steps_generate_w_logprobs(
        req_outputs: list[RequestOutput],
        include_prompt_token_ids: bool = False,
    ) -> list[TokensTextLogprobsPromptLogprobs]:
        outputs: list[TokensTextLogprobsPromptLogprobs] = []
        for req_output in req_outputs:
            assert len(req_output.outputs) > 0
            for sample in req_output.outputs:
                output_str = sample.text
                output_ids = list(sample.token_ids)
                output_logprobs = sample.logprobs
            if include_prompt_token_ids:
                outputs.append(
                    (
                        output_ids,
                        output_str,
                        output_logprobs,
                        req_output.prompt_token_ids,
                        req_output.prompt_logprobs,
                    )
                )
            else:
                outputs.append(
                    (
                        output_ids,
                        output_str,
                        output_logprobs,
                        req_output.prompt_logprobs,
                    )
                )

        return outputs

    def generate_w_logprobs(
        self,
        prompts: list[str],
        sampling_params: SamplingParams,
        images: PromptImageInput | None = None,
        audios: PromptAudioInput | None = None,
        videos: PromptVideoInput | None = None,
        include_prompt_token_ids: bool = False,
        **kwargs: Any,
    ) -> list[TokensTextLogprobs] | list[TokensTextLogprobsPromptLogprobs]:
        inputs = self.get_inputs(prompts, images=images, videos=videos, audios=audios)

        req_outputs = self.llm.generate(
            inputs, sampling_params=sampling_params, **kwargs
        )

        toks_str_logsprobs_prompt_logprobs = self._final_steps_generate_w_logprobs(
            req_outputs, include_prompt_token_ids
        )
        # Omit prompt logprobs if not required by sampling params
        return (
            [x[0:-1] for x in toks_str_logsprobs_prompt_logprobs]
            if sampling_params.prompt_logprobs is None
            else toks_str_logsprobs_prompt_logprobs
        )

    def generate_greedy(
        self,
        prompts: list[str] | list[torch.Tensor] | list[list[int]],
        max_tokens: int,
        images: PromptImageInput | None = None,
        videos: PromptVideoInput | None = None,
        audios: PromptAudioInput | None = None,
        **kwargs: Any,
    ) -> list[tuple[list[int], str]]:
        greedy_params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
        outputs = self.generate(
            prompts,
            greedy_params,
            images=images,
            videos=videos,
            audios=audios,
            **kwargs,
        )
        return [(output_ids[0], output_str[0]) for output_ids, output_str in outputs]

    def generate_greedy_logprobs(
        self,
        prompts: list[str],
        max_tokens: int,
        num_logprobs: int | None,
        num_prompt_logprobs: int | None = None,
        images: PromptImageInput | None = None,
        audios: PromptAudioInput | None = None,
        videos: PromptVideoInput | None = None,
        stop_token_ids: list[int] | None = None,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> list[TokensTextLogprobs] | list[TokensTextLogprobsPromptLogprobs]:
        greedy_logprobs_params = SamplingParams(
            temperature=0.0,
            max_tokens=max_tokens,
            logprobs=num_logprobs,
            prompt_logprobs=num_prompt_logprobs,
            stop_token_ids=stop_token_ids,
            stop=stop,
        )

        return self.generate_w_logprobs(
            prompts,
            greedy_logprobs_params,
            images=images,
            audios=audios,
            videos=videos,
            **kwargs,
        )

    def generate_prompt_perplexity(
        self, prompts: list[str], mask: Optional[list[str]] = None
    ) -> list[float]:
        """
        Return the perplexity score associated with generating the prompts

        :param prompts: list of prompts to score
        :return: perplexity score of each prompt
        """
        outputs = self.generate_greedy_logprobs(
            prompts, max_tokens=1, num_logprobs=None, num_prompt_logprobs=0
        )

        mask_prefix_lens = (
            [len(self.llm.get_tokenizer()(prefix)["input_ids"]) for prefix in mask]
            if mask is not None
            else [0 for _ in range(len(prompts))]
        )

        perplexities = []
        for output, mask_prefix_len in zip(outputs, mask_prefix_lens):
            output = cast(TokensTextLogprobsPromptLogprobs, output)
            token_datas = cast(list[dict[int, Logprob] | None], output[3])
            assert token_datas[0] is None

            token_log_probs = []
            for token_data in token_datas[mask_prefix_len + 1 :]:
                assert token_data is not None
                assert len(token_data) == 1
                token_log_prob = list(token_data.values())[0].logprob
                token_log_probs.append(token_log_prob)

            perplexity = math.exp(-sum(token_log_probs) / len(token_log_probs))
            perplexities.append(perplexity)

        return perplexities

    def generate_beam_search(
        self,
        prompts: list[str],
        beam_width: int,
        max_tokens: int,
        images: PromptImageInput | None = None,
        videos: PromptVideoInput | None = None,
        audios: PromptAudioInput | None = None,
        concurrency_limit: int | None = None,
    ) -> list[tuple[list[list[int]], list[str]]]:
        inputs = self.get_inputs(prompts, images=images, videos=videos, audios=audios)

        outputs = self.llm.beam_search(
            inputs,
            BeamSearchParams(beam_width=beam_width, max_tokens=max_tokens),
            concurrency_limit=concurrency_limit,
        )
        returned_outputs = []
        for output in outputs:
            token_ids = [x.tokens for x in output.sequences]
            texts: list[str] = []
            for x in output.sequences:
                assert x.text is not None
                texts.append(x.text)
            returned_outputs.append((token_ids, texts))
        return returned_outputs

    def classify(self, prompts: list[str]) -> list[list[float]]:
        req_outputs = self.llm.classify(prompts)
        return [req_output.outputs.probs for req_output in req_outputs]

    def embed(
        self,
        prompts: list[str],
        images: PromptImageInput | None = None,
        videos: PromptVideoInput | None = None,
        audios: PromptAudioInput | None = None,
        *args,
        **kwargs,
    ) -> list[list[float]]:
        inputs = self.get_inputs(prompts, images=images, videos=videos, audios=audios)

        req_outputs = self.llm.embed(inputs, *args, **kwargs)
        embeddings: list[list[float]] = []
        for req_output in req_outputs:
            assert isinstance(req_output.outputs, EmbeddingOutput)
            embeddings.append(req_output.outputs.embedding)
        return embeddings

    def token_embed(self, prompts: list[str]) -> list[list[float]]:
        req_outputs = self.llm.encode(prompts, pooling_task="token_embed")
        return [req_output.outputs.data for req_output in req_outputs]

    def token_classify(self, prompts: list[str]) -> list[list[float]]:
        req_outputs = self.llm.encode(prompts, pooling_task="token_classify")
        return [req_output.outputs.data for req_output in req_outputs]

    def score(
        self,
        text_1: list[str] | str,
        text_2: list[str] | str,
        *args,
        **kwargs,
    ) -> list[float]:
        req_outputs = self.llm.score(text_1, text_2, *args, **kwargs)
        return [req_output.outputs.score for req_output in req_outputs]

    def apply_model(self, func: Callable[[nn.Module], _R]) -> list[_R]:
        return self.llm.apply_model(func)

    def get_llm(self) -> LLM:
        return self.llm

    def collective_rpc(self, *args, **kwargs):
        return self.llm.collective_rpc(*args, **kwargs)

    def __enter__(self):
        return self

    def _wait_for_memory_release(
        self, gpu_memory_utilization: float, devices: list[int] | None = None
    ) -> None:
        from tests.utils import wait_for_memory_to_settle

        # V1 startup requires free_memory >= total * gpu_memory_utilization.
        # Wait for the complementary used-memory ratio so the next runner does
        # not fail the startup guard immediately after this runner exits. The
        # wait is bounded so cleanup failures fail this test instead of hanging.
        wait_for_memory_to_settle(
            threshold_ratio=1.0 - gpu_memory_utilization,
            devices=devices,
        )

    def __exit__(self, exc_type, exc_value, traceback):
        # Explicitly shutdown the engine core to release GPU resources
        # This is needed because when executing consecutive tests, the GC
        # might not be fast enough in shutting down the llm engine. This can lead to OOMs
        # because when the next test starts some GPU memory is still in use.
        vllm_config = self.llm.llm_engine.vllm_config
        gpu_memory_utilization = (
            vllm_config.cache_config.gpu_memory_utilization
            or CacheConfig.DEFAULT_GPU_MEMORY_UTILIZATION
        )
        # Only wait on the devices this engine occupied so the settle wait does
        # not block on GPUs owned by other processes sharing the node. Reuse the
        # visible-set indices resolved at construction (``device_ids`` when
        # pinned, possibly non-contiguous), falling back to the contiguous range
        # ``[0, world_size_across_dp)``.
        from tests.utils import resolve_engine_devices

        engine_devices = resolve_engine_devices(
            self._engine_device_ids,
            vllm_config.parallel_config.world_size_across_dp,
        )
        from vllm.platforms import current_platform

        try:
            # Give the engine core time to run its own graceful shutdown
            # (model_executor teardown + empty_cache + process-group destroy)
            # before the process manager SIGKILLs it at the default 5s. On ROCm
            # a hard kill leaves the whole allocation for the driver's slow async
            # VRAM reclamation, which starves the next test's startup.
            shutdown_timeout = 60.0 if current_platform.is_rocm() else None
            self.llm.llm_engine.engine_core.shutdown(timeout=shutdown_timeout)
        except Exception:
            # Don't fail the test on shutdown errors since cleanup will still
            # proceed, but don't hide them either: a failure here usually
            # means the engine's GPU memory was never released.
            logger.exception("Engine core shutdown raised; GPU memory may leak")
        del self.llm
        torch._dynamo.reset()
        cleanup_dist_env_and_memory()
        self._wait_for_memory_release(gpu_memory_utilization, devices=engine_devices)


@pytest.fixture(scope="session")
def vllm_runner():
    return VllmRunner


@pytest.fixture()
def temporary_enable_log_propagate(monkeypatch):
    import logging

    from vllm.logger import DEFAULT_LOGGING_CONFIG

    # The first LLM init in a process reapplies DEFAULT_LOGGING_CONFIG, which
    # would otherwise turn propagation back off mid-test.
    monkeypatch.setitem(DEFAULT_LOGGING_CONFIG["loggers"]["vllm"], "propagate", True)
    monkeypatch.setattr(logging.getLogger("vllm"), "propagate", True)


@pytest.fixture()
def caplog_vllm(temporary_enable_log_propagate, caplog):
    # caplog depends on logs propagated to the root logger. The vLLM logger
    # inherits this INFO level until runtime initialization configures it.
    import logging

    with caplog.at_level(logging.INFO):
        yield caplog


@pytest.fixture()
def caplog_mp_fork():
    """
    This fixture enables capturing logs from a forked MP subprocess.
    It should be used in conjunction with caplog_vllm.

    By default, subprocess logs do not go through the parent process.
    We instead create a queue listener in the parent process which
    forwards logs to the logger's other handlers, and add a QueueHandler
    to the root logger. Forked subprocesses will inherit the root logger
    and pass their messages to the queue, which the listener will forward
    to the root logger, which can be captured by caplog.

    Note that this workaround only works for fork; with spawn, the subprocess
    reinitializes logging and does not automatically inherit the queue.
    We'd have to manually pass the queue to the subprocess at the spawn point.
    See caplog_mp_spawn below.
    """

    @contextlib.contextmanager
    def ctx():
        import logging.handlers
        import multiprocessing as mp

        logger_queue: mp.Queue[logging.LogRecord] = mp.Queue()
        logger = logging.getLogger()
        handlers = logger.handlers

        # The listener works on a background thread, not inherited by the child.
        queue_listener = logging.handlers.QueueListener(logger_queue, *handlers)
        queue_listener.start()

        # Add queue handler after creating the listener to avoid cycle
        logger.addHandler(logging.handlers.QueueHandler(logger_queue))
        yield
        queue_listener.stop()

    return ctx


class LogHolder:
    def __init__(self):
        self.text = None


@pytest.fixture()
def caplog_mp_spawn(tmp_path, monkeypatch):
    """
    This fixture enables capturing logs from a forked MP subprocess.
    It does not require caplog_vllm (but it only contains logs from the child).

    By default, subprocess logs do not go through the parent process.
    We instead add a FileHandler to the config so the spawned child process
    writes its logs to a temp file.
    In the parent, we read the file and return the contents.

    Note: this method could be extended to fork by either reconfiguring logging
    in the parent or using a SocketHandler:
    https://docs.python.org/3/howto/logging-cookbook.html#sending-and-receiving-logging-events-across-a-network # noqa: E501
    """

    @contextlib.contextmanager
    def ctx(level: int | str):
        from vllm.logger import DEFAULT_LOGGING_CONFIG

        config_path = tmp_path / "vllm_logging_config.json"
        log_path = tmp_path / "vllm.log"
        log_holder = LogHolder()

        config = deepcopy(DEFAULT_LOGGING_CONFIG)
        if envs.VLLM_LOGGING_CONFIG_PATH:
            path = pathlib.Path(envs.VLLM_LOGGING_CONFIG_PATH)
            assert path.exists()
            config = json.loads(path.read_text())

        config["loggers"]["vllm"]["handlers"] += ["vllm_file"]
        config["handlers"]["vllm_file"] = {
            "class": "logging.FileHandler",
            "formatter": "vllm",
            "level": level,
            "filename": log_path.as_posix(),
        }
        config["loggers"]["vllm"]["level"] = level

        config_path.write_text(json.dumps(config))

        with monkeypatch.context() as monkeypatch_ctx:
            monkeypatch_ctx.setenv("VLLM_LOGGING_CONFIG_PATH", config_path.as_posix())
            monkeypatch_ctx.setenv("VLLM_CONFIGURE_LOGGING", "1")
            yield log_holder

        log_holder.text = log_path.read_text()

    return ctx


@pytest.fixture(scope="session")
def num_gpus_available():
    """Get number of GPUs without initializing the CUDA context
    in current process."""

    from vllm.platforms import current_platform

    return current_platform.device_count()


temp_dir = tempfile.gettempdir()
_dummy_opt_path = os.path.join(temp_dir, "dummy_opt")
_dummy_llava_path = os.path.join(temp_dir, "dummy_llava")
_dummy_gemma2_embedding_path = os.path.join(temp_dir, "dummy_gemma2_embedding")


@pytest.fixture
def dummy_opt_path():
    json_path = os.path.join(_dummy_opt_path, "config.json")
    if not os.path.exists(_dummy_opt_path):
        hf_api().snapshot_download(
            repo_id="facebook/opt-125m",
            local_dir=_dummy_opt_path,
            ignore_patterns=["*.bin", "*.bin.index.json", "*.pt", "*.h5", "*.msgpack"],
        )
        assert os.path.exists(json_path)
        with open(json_path) as f:
            config = json.load(f)
        config["architectures"] = ["MyOPTForCausalLM"]
        with open(json_path, "w") as f:
            json.dump(config, f)
    return _dummy_opt_path


@pytest.fixture
def dummy_llava_path():
    json_path = os.path.join(_dummy_llava_path, "config.json")
    if not os.path.exists(_dummy_llava_path):
        hf_api().snapshot_download(
            repo_id="llava-hf/llava-1.5-7b-hf",
            local_dir=_dummy_llava_path,
            ignore_patterns=[
                "*.bin",
                "*.bin.index.json",
                "*.pt",
                "*.h5",
                "*.msgpack",
                "*.safetensors",
            ],
        )
        assert os.path.exists(json_path)
        with open(json_path) as f:
            config = json.load(f)
        config["architectures"] = ["MyLlava"]
        with open(json_path, "w") as f:
            json.dump(config, f)
    return _dummy_llava_path


@pytest.fixture
def dummy_gemma2_embedding_path():
    json_path = os.path.join(_dummy_gemma2_embedding_path, "config.json")
    if not os.path.exists(_dummy_gemma2_embedding_path):
        hf_api().snapshot_download(
            repo_id="BAAI/bge-multilingual-gemma2",
            local_dir=_dummy_gemma2_embedding_path,
            ignore_patterns=[
                "*.bin",
                "*.bin.index.json",
                "*.pt",
                "*.h5",
                "*.msgpack",
                "*.safetensors",
            ],
        )
        assert os.path.exists(json_path)
        with open(json_path) as f:
            config = json.load(f)
        config["architectures"] = ["MyGemma2Embedding"]
        with open(json_path, "w") as f:
            json.dump(config, f)
    return _dummy_gemma2_embedding_path


# Add the flag `--optional` to allow run tests
# that are marked with @pytest.mark.optional
def pytest_addoption(parser):
    parser.addoption(
        "--optional", action="store_true", default=False, help="run optional test"
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--optional"):
        # --optional given in cli: do not skip optional tests
        return
    skip_optional = pytest.mark.skip(reason="need --optional option to run")
    for item in items:
        if "optional" in item.keywords:
            item.add_marker(skip_optional)


def pytest_report_header(config):
    return (
        f"CPUs: cpu_count {os.cpu_count()}, usable {available_cpu_count()}, "
        f"cgroup quota {_cgroup_cpu_limit()}, torch threads {torch.get_num_threads()}"
    )


@pytest.fixture(scope="session")
def cli_config_file():
    """Return the path to the CLI config file."""
    return os.path.join(_TEST_DIR, "config", "test_config.yaml")


@pytest.fixture(scope="session")
def cli_config_file_with_model():
    """Return the path to the CLI config file with model."""
    return os.path.join(_TEST_DIR, "config", "test_config_with_model.yaml")


class AssetHandler(http.server.BaseHTTPRequestHandler):
    # _IMAGE_CACHE : Dict[str, bytes] = {}

    def log_message(self, *args, **kwargs):
        pass

    def do_GET(self):
        # Accepts paths like: /1280px-Venn_diagram_rgb.jpg
        filename = self.path.lstrip("/")
        if not filename or "." not in filename:
            self.send_error(404, "Missing filename (expected /<name>.<ext>)")
            return

        base, ext = filename.rsplit(".", 1)
        ext = ext.lower()

        if ext not in ["jpg", "png"]:
            self.send_error(404, f"Unsupported extension: .{ext}")
            return

        try:
            data = ImageAsset(base).read_bytes(ext=ext)
        except Exception as e:
            self.send_error(500, f"Failed to load asset: {ext} {base} {e} ")
            return

        ctype, _ = mimetypes.guess_type(filename)
        if ctype is None:
            ctype = {"jpg": "image/jpg", "png": "image/png"}[ext]
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError) as e:
            logger.debug(
                "Client disconnected while serving test asset %s: %r", filename, e
            )
            self.close_connection = True


def _find_free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def reserve_ports():
    """Return a function that holds free ports until teardown.

    Releasing a probe socket before the engine binds lets any other
    ephemeral bind or connect (NIXL/UCX, torch.distributed, another engine)
    take the port. The held sockets bind the wildcard address, set
    `SO_REUSEADDR` and never listen, so the kernel skips their ports for
    ephemeral allocation on any local address while libzmq, which also sets
    `SO_REUSEADDR`, can still bind them.
    """
    with contextlib.ExitStack() as stack:

        def reserve(count: int) -> list[int]:
            ports = []
            for _ in range(count):
                sock = stack.enter_context(socket.socket())
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("", 0))
                ports.append(sock.getsockname()[1])
            return ports

        yield reserve


class LocalAssetServer:
    address: str
    port: int
    server: http.server.ThreadingHTTPServer | None
    thread: threading.Thread | None

    def __init__(self, address: str = "127.0.0.1") -> None:
        self.address = address
        self.port = -1
        self.server = None
        self.thread = None

    def __enter__(self):
        self.port = _find_free_port()
        self.server = http.server.ThreadingHTTPServer(
            (self.address, self.port), AssetHandler
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.server:
            self.server.shutdown()
            del self.server

        if self.thread:
            self.thread.join()
            del self.thread

        if exc_type is None:
            return None

        return False

    @property
    def base_url(self) -> str:
        assert self.port is not None
        return f"http://{self.address}:{self.port}"

    def url_for(self, name: str) -> str:
        """e.g., name='RGBA_comp.png' -> 'http://127.0.0.1:PORT/RGBA_comp.png'"""
        return f"{self.base_url}/{name}"

    def get_image_asset(self, name: str) -> Image.Image:
        image = fetch_image(self.url_for(name))
        # Unwrap MediaWithBytes if present
        if isinstance(image, MediaWithBytes):
            image = image.media
        return image


@pytest.fixture(scope="session")
def local_asset_server() -> Generator[LocalAssetServer, None, None]:
    """
    Starts a thread based HTTP server bound to 127.0.0.1 on a random free port.
    The server currently servers images at:
    http://127.0.0.1:<port>/<name>.<ext>
    """
    with LocalAssetServer() as srv:
        yield srv


@pytest.fixture
def image_url(request, local_asset_server) -> str:
    # request.param is one of the IMAGE_ASSETS filenames
    name = request.param
    return local_asset_server.url_for(name)


@pytest.fixture
def image_urls(request, local_asset_server) -> list[str]:
    """Indirect fixture: takes a list of names, returns list of full URLs."""
    names: list[str] = request.param
    return [local_asset_server.url_for(name) for name in names]


@pytest.fixture
def disable_deepgemm_ue8m0(monkeypatch):
    from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used

    with monkeypatch.context() as monkeypatch_ctx:
        monkeypatch_ctx.setenv("VLLM_USE_DEEP_GEMM_E8M0", "0")
        is_deep_gemm_e8m0_used.cache_clear()
        yield
        # Clear cache so the next time it is used it is processed with the
        # default VLLM_USE_DEEP_GEMM_E8M0  setting.
        is_deep_gemm_e8m0_used.cache_clear()


@pytest.fixture
def gpu_memory_cleared():
    """Wait for prior tests to release GPU memory on gfx950."""
    if not current_platform.is_rocm():
        return

    from tests.utils import wait_for_gpu_memory_to_clear
    from vllm.platforms.rocm import on_gfx950

    if on_gfx950():
        wait_for_gpu_memory_to_clear(
            devices=[0],
            threshold_ratio=0.08,
            timeout_s=30,
            stable_duration_s=1,
        )


def _should_clean_gpu_memory_between_tests() -> bool:
    # This must stay opt-in: a function-scoped fixture cannot distinguish
    # stale VRAM from allocations owned by longer-lived module/session fixtures.
    return os.getenv("VLLM_TEST_CLEAN_GPU_MEMORY", "0") == "1"


@pytest.fixture(autouse=True)
def clean_gpu_memory_between_tests():
    if not _should_clean_gpu_memory_between_tests():
        yield
        return

    import gc

    from tests.utils import wait_for_gpu_memory_to_clear, wait_for_memory_to_settle

    num_gpus = torch.accelerator.device_count()

    def _wait_for_settled_gpu_memory() -> None:
        if num_gpus <= 0:
            return
        try:
            if current_platform.is_rocm():
                wait_for_memory_to_settle()
            else:
                wait_for_gpu_memory_to_clear(
                    devices=list(range(num_gpus)),
                    threshold_ratio=0.1,
                )
        except ValueError as e:
            logger.info("Failed to clean GPU memory: %s", e)

    _wait_for_settled_gpu_memory()

    yield

    if torch.cuda.is_available():
        torch.accelerator.empty_cache()
        gc.collect()
    _wait_for_settled_gpu_memory()


@pytest.fixture
def use_fresh_inductor_cache():
    """
    Use a fresh inductor cache for the test.
    This is useful to ensure that the test is not affected by the
    previous test calls.
    """
    with fresh_cache():
        yield


@pytest.fixture
def disable_vllm_compile_cache(monkeypatch, use_fresh_inductor_cache):
    """
    Use a fresh inductor cache AND disable vLLM's on-disk torch.compile cache.

    This forces compilation (and any custom compile passes) to actually run
    instead of being served from a warm cache left behind by previous runs
    (e.g. on persistent CI agents). Use this for tests that inspect what
    happens during compilation; use `use_fresh_inductor_cache` (or
    `fresh_vllm_cache`) instead when the vLLM compile cache must stay
    enabled (e.g. cache save/load tests).
    """
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "1")
    yield


@pytest.fixture
def fresh_vllm_cache(monkeypatch, use_fresh_inductor_cache):
    """Temporary VLLM_CACHE_ROOT combined with a fresh inductor cache."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        monkeypatch.setenv("VLLM_CACHE_ROOT", tmp_dir)
        yield tmp_dir


@pytest.fixture(scope="function")
def enable_pickle(monkeypatch):
    """`LLM.apply_model` requires pickling a function."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")


@pytest.fixture(scope="function")
def disable_log_dedup(monkeypatch):
    """
    Disable log deduplication such that warning_once and info_once always print.
    """

    # Patch logger._print_warning_once to remove the lru_cache decorator
    from vllm import logger

    original_print_warning_once = logger._print_warning_once
    original_print_info_once = logger._print_info_once
    original_print_debug_once = logger._print_debug_once

    logger._print_warning_once = original_print_warning_once.__wrapped__
    logger._print_info_once = original_print_info_once.__wrapped__
    logger._print_debug_once = original_print_debug_once.__wrapped__

    yield
    logger._print_warning_once = original_print_warning_once
    logger._print_info_once = original_print_info_once
    logger._print_debug_once = original_print_debug_once


@pytest.fixture(scope="function")
def fake_vllm_ir(monkeypatch):
    """
    Pytest fixture to allow isolated IR op registration in tests.

    Replaces IrOp.registry with an empty dict and swaps `vllm_ir_torch_lib` for a
    fresh `Library` with a unique namespace per test (see `Library.ns`).

    Torch keeps registrations for the process lifetime; reusing the fragment
    name `vllm_ir` and defining the same op string again can segfault. A
    random library name keeps each fixture run on a disjoint namespace.

    The test Library is kept alive until after monkeypatch teardown so PyTorch's
    C++ state is not freed while references may still exist.

    Usage:
        def test_my_ir_op(fake_vllm_ir):
            @vllm.ir.register_op
            def my_test_op(x: torch.Tensor) -> torch.Tensor:
                return x * 2

            result = my_test_op(torch.tensor([1, 2, 3]))
            # Registry and library cleaned up automatically after the test
    """
    import secrets

    from torch.library import Library
    from vllm.ir.op import IrOp

    monkeypatch.setattr(IrOp, "registry", {})

    # Keep a local reference so the Library is not GC'd before monkeypatch
    # teardown restores the original reference.
    test_lib = Library(f"vllm_ir_{secrets.token_hex(8)}", "FRAGMENT")
    monkeypatch.setattr("vllm.ir.op.vllm_ir_torch_lib", test_lib)

    yield

    del test_lib


@pytest.fixture
def gpu_model_runner_for_requests(dist_init, tmp_path):
    """A real MRv2 runner with small request buffers, without loading weights."""
    from transformers import OPTConfig

    from vllm.config import ModelConfig, SchedulerConfig, VllmConfig
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    OPTConfig(
        architectures=["OPTForCausalLM"],
        hidden_size=32,
        ffn_dim=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        vocab_size=32000,
    ).save_pretrained(tmp_path)
    config = VllmConfig(
        model_config=ModelConfig(model=str(tmp_path), max_model_len=1024),
        scheduler_config=SchedulerConfig(
            is_encoder_decoder=False,
            max_num_seqs=10,
            max_num_batched_tokens=64,
            max_model_len=1024,
        ),
    )
    device = torch.device(current_platform.device_type)
    runner = GPUModelRunner(config, device)
    runner.model_state = DefaultModelState(config, nn.Module(), None, device)
    runner.block_tables = BlockTables(
        block_sizes=[16],
        max_num_reqs=10,
        max_num_batched_tokens=64,
        max_num_blocks_per_group=[64],
        device=device,
    )
    return runner
