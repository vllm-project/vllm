#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tune FlashInfer `mm_bf16` for every BF16 GEMM shape of a model.

The (N, K) shapes are read from the safetensors headers of the model on the
Hugging Face Hub (BF16 2D weights only, no weights are downloaded). Tensor
parallelism is applied by layer name: q/k/v, gate, up, in_proj* and lm_head
divide N by TP; o_proj, down_proj and out_proj divide K. Fused layers (qkv,
gate_up, in_proj_qkvz, in_proj_ba) are tuned as well as their parts.

Every shape is tuned with `mm_bf16(pdl=True, backend="auto")` for the M buckets
below (the sizes vLLM captures CUDA graphs for), each profiled and keyed on its
own (`autotune(tuning_buckets=..., round_up=True)`, as vLLM looks them up; this
needs flashinfer-ai/flashinfer#10475), and the winners are written to a
FlashInfer autotune JSON file. Put the file into
`vllm/model_executor/layers/gemmbf16_configs` and start vLLM with
`--linear-backend flashinfer`: matching shapes are then not tuned again at warmup.

Usage:
    python tools/tune_flashinfer_bf16_gemm.py --model M --tp 1 --out F.json
    python tools/tune_flashinfer_bf16_gemm.py --model M --tp 4 --mtp 1 2 3 --out F.json
    python tools/tune_flashinfer_bf16_gemm.py --model M --tp 1 4 --out F.json
    python tools/tune_flashinfer_bf16_gemm.py --model M --tp 1 --gpus 8 --out F.json
    python tools/tune_flashinfer_bf16_gemm.py --validate-only --model M --out F.json

--tp only selects the shapes (how the weights are split); the GEMMs are tuned one
at a time, so any TP size can be tuned on one GPU. With --gpus N the shapes are
split over N worker processes, one per GPU, and the results are merged into one
file.

If the output file already exists, the (N, K, M) points it holds are kept and only
the missing ones are measured, so the script can be restarted after an
interruption or run again with more --mtp values. The winners of every shape are
saved as soon as they pass validation (with --gpus, into `<out>.parts/` until the
final merge); a winner that is not validated yet is not saved.

Profiling: FlashInfer's v1 autotuner enumerates the runners and tactics, prepares
the inputs, picks the winners and writes the file; only its per-tactic timing is
replaced (`throttle_aware_profiling`). On a power-limited GPU the SM clock drops
under load and recovers after a short idle, so back-to-back cold-L2 timing ranks
tactics partly by when they were measured. Every sample here is one isolated
CUDA graph replay on a cold L2, taken after NVML has confirmed that the SM clock
recovered, and a tactic's time is the median of all its samples. The clock wait,
the L2 flush and the launch are outside the timed interval. A sample whose clock
cannot be confirmed stops the shape: the comparison is not finished, so no winner
of it is saved, and the shape is tried again.

Validation: every winner is checked right after its shape is tuned, outside the
timed profiling, and the final file again in a separate clean process. A check
runs the tuned M through `mm_bf16` with tuning off and the production settings,
and records what actually happens: the autotuner's selection and cache misses,
any profiling, the runner and tactic handed to the backend, whether cuBLASLt ran
the descriptor, which cuDNN plan executed and whether it failed and fell back.
It passes only if the expected runner and tactic ran, nothing was profiled, no
fallback happened and the result matches `torch.mm`. A point that fails is
reported and left out of the file, so a rerun tunes it again, and the script
exits with a nonzero status. The final check covers the whole expected schedule,
every shape at every M bucket: a missing shape or point fails it too.
`--validate-only` checks an existing file the same way without changing it; it
needs the expected shapes (--model and --tp, or --shapes-json) and the --mtp of
the tuning.

Files tuned by earlier versions of this script (FlashInfer's own cold-L2 timing)
are not upgraded in place: the points a file already holds are kept and never
measured again. Regenerate them from scratch: remove the output file and its
`<out>.parts/` directory before running.
"""

import argparse
import contextlib
import gc
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import warnings
from datetime import timedelta

import regex as re
import torch

# NVML clocks event reasons that hold the SM clock below its maximum under load:
# SW power cap, HW slowdown, SW thermal, HW thermal, HW power brake.
NVML_CLOCK_LIMIT_REASONS = 0x4 | 0x8 | 0x20 | 0x40 | 0x80
NVML_GPU_IDLE_REASON = 0x1
# Longest wait for the SM clock before one sample.
CLOCK_TIMEOUT_S = 2.0
# Attempts per shape when the clock cannot be confirmed.
CLOCK_ATTEMPTS = 3

EXTRA_SHAPES = {
    "Qwen/Qwen3.5-397B-A17B": [
        (4608, 4096, (4,)),
    ],
    "Qwen/Qwen3.8-Flash-Next": [
        (320, 2560, (8,)),
        (336, 10240, (1, 2, 4, 8)),
        (1280, 2560, (2,)),
        (4224, 2560, (4,)),
        (12800, 2560, (1, 2, 4, 8)),
        (13952, 2560, (1,)),
    ],
    "deepseek-ai/DeepSeek-V4-Pro": [
        (512, 7168, (1, 8)),
        (1024, 7168, (2, 4)),
        (2048, 7168, (1, 2, 4, 8)),
        (7168, 384, (1, 4)),
        (7168, 512, (1, 4)),
        (7168, 1024, (1, 4)),
        (7168, 2048, (1, 4)),
        (16160, 7168, (8,)),
        (32320, 7168, (4,)),
        (64640, 7168, (2,)),
    ],
    "deepseek-ai/DeepSeek-V4.1-Flash": [
        (1024, 5120, (1, 2, 4, 8)),
        (5120, 384, (1, 4)),
        (5120, 512, (4,)),
        (5120, 1024, (1, 4)),
        (16160, 5120, (8,)),
        (32320, 5120, (4,)),
        (64640, 5120, (2,)),
    ],
    "meta-models/Muse-Spark-Open-816B-A42B": [
        (1024, 8192, (4,)),
        (2304, 8192, (8,)),
        (4608, 8192, (4,)),
        (9216, 8192, (2,)),
        (18432, 8192, (1,)),
    ],
    "meta-models/Muse-Spark-Open-816B-A42B-NVFP4": [
        (1024, 8192, (4,)),
        (2304, 8192, (8,)),
        (4608, 8192, (4,)),
        (9216, 8192, (2,)),
        (18432, 8192, (1,)),
    ],
    "moonshotai/Kimi-K3": [
        (24, 128, (4,)),
        (24, 512, (4,)),
        (96, 128, (1,)),
        (96, 512, (1,)),
        (1536, 128, (8,)),
        (2112, 7168, (1, 2, 4, 8)),
        (3072, 128, (4,)),
        (6144, 128, (2,)),
        (7168, 896, (1, 4)),
        (12448, 7168, (4,)),
        (49376, 7168, (1,)),
    ],
    "nvidia/DeepSeek-V4-Pro-NVFP4": [
        (512, 7168, (1, 2, 4)),
        (1024, 7168, (8,)),
        (2048, 7168, (1, 2, 4, 8)),
        (7168, 384, (1, 4)),
        (7168, 512, (1, 4)),
        (7168, 1024, (1, 4)),
        (7168, 2048, (1, 4)),
        (16160, 7168, (8,)),
        (32320, 7168, (4,)),
        (64640, 7168, (2,)),
    ],
    "nvidia/DeepSeek-V4.1-Flash-NVFP4": [
        (1024, 5120, (1, 2, 4, 8)),
        (5120, 384, (1, 4)),
        (5120, 512, (4,)),
        (5120, 1024, (1, 4)),
        (16160, 5120, (8,)),
        (32320, 5120, (4,)),
        (64640, 5120, (2,)),
    ],
    "nvidia/GLM-5.3-NVFP4": [
        (16, 192, (4,)),
        (16, 512, (4,)),
        (64, 192, (1,)),
        (64, 512, (1,)),
        (160, 6144, (1, 2, 4, 8)),
        (2624, 6144, (1, 2, 4, 8)),
        (6144, 256, (1, 4)),
        (8192, 2048, (4,)),
    ],
    "nvidia/Kimi-K3-NVFP4": [
        (24, 128, (4,)),
        (24, 512, (4,)),
        (96, 128, (1,)),
        (96, 512, (1,)),
        (7168, 896, (1, 4)),
        (7168, 1536, (8,)),
        (7168, 3072, (4,)),
        (7168, 6144, (2,)),
    ],
    "nvidia/Qwen3.5-397B-A17B-NVFP4": [
        (4608, 4096, (4,)),
    ],
    "nvidia/Qwen3.8-Flash-Next-NVFP4": [
        (320, 2560, (8,)),
        (336, 10240, (1, 2, 4, 8)),
        (1280, 2560, (2,)),
        (4224, 2560, (4,)),
        (12800, 2560, (1, 2, 4, 8)),
        (13952, 2560, (1,)),
    ],
    "zai-org/GLM-5.3": [
        (16, 192, (4,)),
        (16, 512, (4,)),
        (64, 192, (1,)),
        (64, 512, (1,)),
        (160, 6144, (1, 2, 4, 8)),
        (6144, 256, (1, 4)),
    ],
}


COLUMN_PARALLEL = {
    "q_proj",
    "k_proj",
    "v_proj",
    "qkv_proj",
    "gate_proj",
    "up_proj",
    "gate_up_proj",
    "w1",
    "w3",
    "fc1",
    "linear_fc1",
    "q_b_proj",
    "kv_b_proj",
    "lm_head",
    "fc",
}
ROW_PARALLEL = {"o_proj", "down_proj", "out_proj", "w2", "fc2", "linear_fc2"}
FUSED_LAYERS = (
    ("q_proj", "k_proj", "v_proj"),
    ("gate_proj", "up_proj"),
    ("in_proj_qkv", "in_proj_z"),
    ("in_proj_b", "in_proj_a"),
    ("w1", "w3"),
)
SKIPPED_NAMES = ("visual", "vision", "embed_tokens", "experts.")
VOCAB_PADDING = 64


def hf_linear_weights(model: str) -> dict[str, tuple[int, int]]:
    from huggingface_hub import get_safetensors_metadata

    weights: dict[str, tuple[int, int]] = {}
    meta = get_safetensors_metadata(model)
    for file_meta in meta.files_metadata.values():
        for name, tensor in file_meta.tensors.items():
            if (
                name.endswith(".weight")
                and len(tensor.shape) == 2
                and (tensor.dtype == "BF16")
            ):
                weights[name.removesuffix(".weight")] = (
                    tensor.shape[0],
                    tensor.shape[1],
                )
    embed = [v for k, v in weights.items() if k.endswith("embed_tokens")]
    weights = {
        k: v
        for k, v in weights.items()
        if "shared_experts." in k or not any(x in k for x in SKIPPED_NAMES)
    }
    if not any(k.split(".")[-1] == "lm_head" for k in weights) and embed:
        weights["lm_head"] = embed[0]
    return weights


def split_for_tp(leaf: str, n: int, k: int, tp: int) -> tuple[int, int]:
    if leaf == "lm_head":
        n = (n + VOCAB_PADDING - 1) // VOCAB_PADDING * VOCAB_PADDING
    if leaf in COLUMN_PARALLEL or leaf.startswith("in_proj"):
        return n // tp, k
    if leaf in ROW_PARALLEL:
        return n, k // tp
    return n, k


def shapes_from_hf(model: str, tps: list[int]) -> set[tuple[int, int]]:
    modules: dict[str, dict[str, tuple[int, int]]] = {}
    for name, (n, k) in hf_linear_weights(model).items():
        parent, _, leaf = name.rpartition(".")
        modules.setdefault(re.sub(r"\.\d+(?=\.|$)", ".#", parent), {})[leaf] = (n, k)
    shapes: set[tuple[int, int]] = set()
    for tp in tps:
        for leaves in modules.values():
            split = {leaf: split_for_tp(leaf, *nk, tp) for leaf, nk in leaves.items()}
            shapes.update(split.values())
            for group in FUSED_LAYERS:
                if (
                    all(g in split for g in group)
                    and len({split[g][1] for g in group}) == 1
                ):
                    shapes.add((sum(split[g][0] for g in group), split[group[0]][1]))
    if not shapes:
        raise SystemExit(f"no BF16 linear weights found for {model}")
    return shapes


def extra_shapes(model: str, tps: list[int]) -> set[tuple[int, int]]:
    return {
        (n, k)
        for n, k, shape_tps in EXTRA_SHAPES.get(model, [])
        if set(shape_tps) & set(tps)
    }


def collect_shapes(args: argparse.Namespace) -> list[tuple[int, int]]:
    if args.shapes_json:
        with open(args.shapes_json) as f:
            shapes = {(x[0], x[1]) for x in json.load(f)}
    else:
        shapes = shapes_from_hf(args.model, args.tp) | extra_shapes(args.model, args.tp)
    print(f"{len(shapes)} shapes")
    return sorted(shapes, key=lambda nk: -nk[0] * nk[1])


# CUDA graph token sizes of vLLM (`_set_cudagraph_sizes`) plus the default
# max_num_batched_tokens, which vLLM adds as one more bucket.
BASE_BUCKETS = (
    1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48, 56, 64,
    72, 80, 88, 96, 104, 112, 120, 128, 144, 160, 176, 192, 208, 224, 240, 256,
    272, 288, 304, 320, 336, 352, 384, 416, 448, 480, 512, 544, 576, 608, 640,
    672, 704, 736, 768, 800, 832, 864, 896, 928, 960, 992, 1024, 1280, 1536,
    1792, 2048, 2304, 2560, 2816, 3072, 3328, 3584, 3840, 4096, 4352, 4608,
    4864, 5120, 5376, 5632, 5888, 6144, 6400, 6656, 6912, 7168, 7424, 7680, 8192,
)  # fmt: skip
MAX_NUM_BATCHED_TOKENS = 16384
# Largest CUDA graph (tokens) on data center Blackwell; uniform decode graphs
# with speculative decoding are only captured up to it.
MAX_DECODE_GRAPH_TOKENS = 1024


def mtp_decode_buckets(num_speculative_tokens: int) -> set[int]:
    """Token counts of uniform decode batches with this many draft tokens.

    A decode step verifies `1 + num_speculative_tokens` tokens per request, so
    vLLM also captures n * (1 + num_speculative_tokens) tokens for the request
    counts n of its decode grid (1, 2, 4, then multiples of 8 up to 256 and of
    16 above), as long as they fit into the largest decode graph.
    """
    query_len = 1 + num_speculative_tokens
    max_requests = MAX_DECODE_GRAPH_TOKENS
    counts = {n for n in (1, 2, 4) if n <= max_requests}
    counts |= set(range(8, min(max_requests + 1, 256), 8))
    counts |= set(range(256, max_requests + 1, 16))
    counts.add(max_requests)
    sizes = {n * query_len for n in counts}
    return {m for m in sizes if m <= MAX_DECODE_GRAPH_TOKENS}


def extra_buckets(num_speculative_tokens: list[int]) -> set[int]:
    """Decode sizes of the given MTP depths that the base buckets do not have."""
    extra: set[int] = set()
    for k in num_speculative_tokens:
        extra |= mtp_decode_buckets(k)
    return extra - set(BASE_BUCKETS) - {MAX_NUM_BATCHED_TOKENS}


def buckets_for(num_speculative_tokens: list[int]) -> tuple[int, ...]:
    """M buckets to tune: the base ones, max_num_batched_tokens, and the decode
    sizes of MTP that are not among them. The draft model decodes one token per
    request, so the plain sizes stay. max_num_batched_tokens is not a decode
    size and is never scaled."""
    buckets = set(BASE_BUCKETS) | {MAX_NUM_BATCHED_TOKENS}
    buckets |= extra_buckets(num_speculative_tokens)
    return tuple(sorted(buckets))


def tuning_buckets(args: argparse.Namespace) -> tuple[int, ...]:
    if args.buckets:
        return tuple(sorted({int(m) for m in args.buckets.split(",")}))
    return buckets_for(args.mtp)


_POINT = re.compile(r"\(\((\d+), (\d+)\), \((\d+), (\d+)\)")


def read_json(path: str, default):
    if not os.path.isfile(path):
        return default
    with open(path) as f:
        return json.load(f)


def point_of(key: str) -> tuple[int, int, int] | None:
    """The (N, K, M) of a bf16 GEMM entry's file key, else None."""
    if not key.startswith("('bf16_gemm_pdl'"):
        return None
    match = _POINT.search(key)
    if match and match.group(2) == match.group(3):
        m, k, _, n = map(int, match.groups())
        return (n, k, m)
    return None


def measured_points(path: str) -> set[tuple[int, int, int]]:
    """(N, K, M) points that a tuning file already holds a winner for."""
    return points_of(read_json(path, {}))


def points_of(data: dict) -> set[tuple[int, int, int]]:
    return {p for p in map(point_of, data) if p is not None}


class ClockNotRecovered(BaseException):
    """The SM clock could not be confirmed as recovered before a sample.

    A BaseException: FlashInfer skips a tactic whose profiling raises an
    Exception and caches the best of the others, which would save a winner of
    an incomplete comparison.
    """


class SmClock:
    """NVML view of one GPU's SM clock."""

    def __init__(self, device_index: int) -> None:
        import pynvml

        self._nvml = pynvml
        pynvml.nvmlInit()
        uuid = str(torch.cuda.get_device_properties(device_index).uuid)
        if not uuid.startswith("GPU-"):
            uuid = "GPU-" + uuid
        self._handle = pynvml.nvmlDeviceGetHandleByUUID(uuid)
        self._reasons = getattr(
            pynvml,
            "nvmlDeviceGetCurrentClocksEventReasons",
            getattr(pynvml, "nvmlDeviceGetCurrentClocksThrottleReasons", None),
        )
        self.max_mhz = pynvml.nvmlDeviceGetMaxClockInfo(
            self._handle, pynvml.NVML_CLOCK_SM
        )
        # Samples taken, total and longest wait (s), lowest clock confirmed (MHz).
        self.samples = 0
        self.wait_s = 0.0
        self.max_wait_s = 0.0
        self.min_confirmed_mhz = self.max_mhz

    def state(self) -> tuple[int, int]:
        """(SM clock in MHz, active clocks event reasons)."""
        nvml = self._nvml
        return (
            nvml.nvmlDeviceGetClockInfo(self._handle, nvml.NVML_CLOCK_SM),
            int(self._reasons(self._handle)),
        )

    def wait(self, timeout_s: float = CLOCK_TIMEOUT_S, tolerance_mhz: int = 15) -> bool:
        """Idle until the SM clock has recovered from power or thermal limiting:
        no limiting reason and the clock at its maximum (within one clock step)
        or the GPU idle, for three polls in a row. False after `timeout_s`."""
        start = time.perf_counter()
        stable = 0
        lowest = self.max_mhz
        while True:
            sm_mhz, reasons = self.state()
            recovered = not (reasons & NVML_CLOCK_LIMIT_REASONS) and (
                sm_mhz >= self.max_mhz - tolerance_mhz
                or bool(reasons & NVML_GPU_IDLE_REASON)
            )
            if recovered:
                stable += 1
                lowest = min(lowest, sm_mhz)
            else:
                stable = 0
                lowest = self.max_mhz
            waited = time.perf_counter() - start
            if stable >= 3:
                self.wait_s += waited
                self.max_wait_s = max(self.max_wait_s, waited)
                self.min_confirmed_mhz = min(self.min_confirmed_mhz, lowest)
                return True
            if waited >= timeout_s:
                return False
            time.sleep(0.002)


def _confirm_clock(clock: SmClock) -> None:
    """Wait for the SM clock before a sample, or raise ClockNotRecovered.

    An NVML read error is raised as ClockNotRecovered too (with the error as its
    cause): as an Exception, FlashInfer would skip the tactic and cache the best
    of the others.
    """
    try:
        if clock.wait():
            return
        sm_mhz, reasons = clock.state()
    except Exception as e:
        raise ClockNotRecovered(f"cannot read the SM clock from NVML: {e!r}") from e
    raise ClockNotRecovered(
        f"SM clock not recovered within {CLOCK_TIMEOUT_S} s ({sm_mhz} of "
        f"{clock.max_mhz} MHz, clocks event reasons {reasons:#x})"
    )


@contextlib.contextmanager
def throttle_aware_profiling(clock: SmClock):
    """Replace the timing of FlashInfer's v1 autotuner for cold-L2 CUDA graph
    profiling (what `mm_bf16` tunes with) for the duration of the block.

    Everything else stays FlashInfer's: tactic enumeration, input preparation
    and rotating batches, warmup under the profiling scope, winner selection
    (including near-tie re-measurement, which also comes here), cache keys and
    the JSON file. Instead of a cold chain capped by a time budget, every one of
    the requested `profiling_repeat x cuda_graph_profile_replays` samples is a
    single graph replay on a cold L2, after the SM clock is confirmed recovered.
    The returned time is the median sample (milliseconds), as FlashInfer
    returns for its cold-L2 samples.
    """
    import flashinfer.autotuner.autotuner as fi_autotuner

    tuner_cls = fi_autotuner.AutoTuner
    original = tuner_cls._profile_single_kernel

    def profile(
        self,
        runner,
        inputs,
        tactic,
        tuning_config,
        input_tensor_batches=None,
        **kwargs,
    ):
        if not (tuning_config.use_cold_l2_cache and tuning_config.use_cuda_graph):
            return original(
                self,
                runner,
                inputs,
                tactic,
                tuning_config,
                input_tensor_batches=input_tensor_batches,
                **kwargs,
            )
        if fi_autotuner._tune_process_group is not None:
            raise RuntimeError("tuned GEMMs must not use an autotune process group")
        replays = tuning_config.cuda_graph_profile_replays
        if replays < 1:
            raise ValueError("cuda_graph_profile_replays must be at least one")
        num_samples = self._get_profiling_repeat(tuning_config) * replays
        if input_tensor_batches is None:
            input_tensor_batches = (
                self._prepare_input_tensors_with_batches(inputs, tuning_config)
                if tuning_config.profile_arena_input_indices
                or tuning_config.value_aware_input_indices
                else [inputs]
            )
        profile_inputs = input_tensor_batches[-1]
        device = next(
            t.device for t in inputs if isinstance(t, torch.Tensor) and t.is_cuda
        )
        # As in FlashInfer: load the delay kernel before the warmup.
        fi_autotuner.get_trtllm_utils_module()
        l2_flush = fi_autotuner.make_l2_flush(
            2 * self._get_l2_cache_size_in_bytes(device.index), device
        )
        stream = torch.cuda.current_stream()
        graph = torch.cuda.CUDAGraph()
        samples = []
        with fi_autotuner._profile_measurement_scope(), torch.cuda.stream(stream):
            for _ in range(self.warmup):
                runner(profile_inputs, tactic=tactic, **kwargs)
            with torch.cuda.graph(graph, pool=fi_autotuner.profile_graph_pool()):
                runner(profile_inputs, tactic=tactic, **kwargs)
            graph.replay()
            stream.synchronize()
            for _ in range(num_samples):
                _confirm_clock(clock)
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                # The delay kernel hides the launch; the flush is not timed.
                fi_autotuner.delay_kernel(self._CUDA_GRAPH_DELAY_MICRO_SECS)
                l2_flush()
                start.record(stream)
                graph.replay()
                end.record(stream)
                stream.synchronize()
                samples.append(start.elapsed_time(end))
                clock.samples += 1
        return statistics.median(samples)

    tuner_cls._profile_single_kernel = profile
    try:
        yield
    finally:
        tuner_cls._profile_single_kernel = original


# Relative L2 error against torch.mm above which a result counts as wrong.
VALIDATION_RTOL = 1e-2
# Messages FlashInfer emits when a tactic does not run as selected.
_FALLBACK_MESSAGES = (
    "falling back",
    "fall back",
    "rejected",
    "did not match",
    "failed",
)


def _norm(tactic):
    """A tactic as nested tuples, so JSON lists, tuples and dataclasses compare."""
    if hasattr(tactic, "__dataclass_fields__"):
        tactic = tuple(getattr(tactic, f) for f in tactic.__dataclass_fields__)
    if isinstance(tactic, (list, tuple)):
        return tuple(_norm(x) for x in tactic)
    return tactic


@contextlib.contextmanager
def execution_trace():
    """Record what one `mm_bf16` call actually did, for `check_execution`.

    Wraps, for the duration of the block, the FlashInfer functions on the path
    from the autotuner's lookup to the kernel launch; each wrapper calls the
    original unchanged. Yields the list of events of the block.
    """
    import flashinfer.gemm.gemm_base as gb
    from flashinfer.autotuner import AutoTuner, TunableRunner

    events: list[tuple] = []
    tuner = AutoTuner.get()
    tuner_cls = type(tuner)
    saved = {
        "choose_one": tuner.choose_one,
        "profile": tuner_cls._profile_single_kernel,
        "call": TunableRunner.__call__,
        "lt": gb._check_cublaslt_descriptor_ran,
        "plan": gb._get_cudnn_plan_index_for_tactic,
        "exec": gb.execute_cudnn_gemm_bf16_graph_override_shape,
        "plain": gb._cudnn_gemm_bf16,
    }

    def choose_one(custom_op, runners, config, inputs, *a, **kw):
        misses = tuner.stats.cache_misses
        runner, tactic = saved["choose_one"](
            custom_op, runners, config, inputs, *a, **kw
        )
        events.append(
            (
                "chosen",
                type(runner).__name__,
                _norm(tactic),
                tuner.stats.cache_misses - misses,
            )
        )
        return runner, tactic

    def profile(self, *a, **kw):
        events.append(("profiled",))
        return saved["profile"](self, *a, **kw)

    def call(self, inputs, **kw):
        events.append(("ran", type(self).__name__, _norm(kw.get("tactic", -1))))
        return saved["call"](self, inputs, **kw)

    def lt(used_descriptor, tactic):
        events.append(("cublaslt_descriptor_used", bool(used_descriptor)))
        return saved["lt"](used_descriptor, tactic)

    def plan(graph, tactic):
        index = saved["plan"](graph, tactic)
        executed = None
        if index >= 0:
            try:
                engine, knobs = graph.get_engine_and_knobs_at_index(index)
                items = (knobs or {}).items()
                executed = (
                    int(engine),
                    tuple(sorted((int(a), int(b)) for a, b in items)),
                )
            except (AttributeError, RuntimeError) as e:
                executed = f"unknown ({e})"
        events.append(("cudnn_plan", index, executed))
        return index

    def execute(*a, **kw):
        try:
            return saved["exec"](*a, **kw)
        except Exception as e:
            events.append(("cudnn_failed", f"{type(e).__name__}: {e}"[:300]))
            raise

    def plain(*a, **kw):
        events.append(("cudnn_fallback_graph",))
        return saved["plain"](*a, **kw)

    tuner.choose_one = choose_one
    tuner_cls._profile_single_kernel = profile
    TunableRunner.__call__ = call
    gb._check_cublaslt_descriptor_ran = lt
    gb._get_cudnn_plan_index_for_tactic = plan
    gb.execute_cudnn_gemm_bf16_graph_override_shape = execute
    gb._cudnn_gemm_bf16 = plain
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            yield events
        events.extend(("warning", str(w.message)[:300]) for w in caught)
    finally:
        del tuner.choose_one
        tuner_cls._profile_single_kernel = saved["profile"]
        TunableRunner.__call__ = saved["call"]
        gb._check_cublaslt_descriptor_ran = saved["lt"]
        gb._get_cudnn_plan_index_for_tactic = saved["plan"]
        gb.execute_cudnn_gemm_bf16_graph_override_shape = saved["exec"]
        gb._cudnn_gemm_bf16 = saved["plain"]


def check_execution(expected: tuple, events: list[tuple], rel_err: float) -> list[str]:
    """Why a traced call did not run the expected (runner, tactic) correctly;
    empty if it did."""
    runner, tactic = expected[0], _norm(expected[1])
    problems = []
    chosen = [e for e in events if e[0] == "chosen"]
    ran = [e for e in events if e[0] == "ran"]
    if not chosen:
        problems.append("the autotuner made no selection")
    elif chosen[0][3] or (chosen[0][2] == -1 and tactic != -1):
        problems.append(
            "the autotuner found no cache entry (cache miss): "
            f"{chosen[0][1]} {chosen[0][2]}"
        )
    elif chosen[0][1:3] != (runner, tactic):
        problems.append(f"the autotuner selected {chosen[0][1]} {chosen[0][2]}")
    if any(e[0] == "profiled" for e in events):
        problems.append("profiling ran during the check")
    if not ran:
        problems.append("no runner was called")
    elif ran[0][1:] != (runner, tactic):
        problems.append(f"{ran[0][1]} {ran[0][2]} ran instead")
    for e in events:
        if e[0] == "cublaslt_descriptor_used" and not e[1]:
            problems.append(
                "cuBLASLt rejected the descriptor; its heuristic default ran"
            )
        elif (
            e[0] == "cudnn_plan"
            and e[2] is not None
            and runner == "CudnnBf16GemmRunner"
            and e[2] != tactic
        ):
            problems.append(f"cuDNN executed plan {e[2]}")
        elif e[0] == "cudnn_plan" and e[1] < 0 and tactic != -1:
            problems.append("cuDNN built no plan for the tactic; its default plan ran")
        elif e[0] == "cudnn_failed":
            problems.append(f"cuDNN execution failed: {e[1]}")
        elif e[0] == "cudnn_fallback_graph":
            problems.append("cuDNN fell back to its default graph")
        elif e[0] == "warning" and any(m in e[1].lower() for m in _FALLBACK_MESSAGES):
            problems.append(f"FlashInfer warned: {e[1]}")
    if not rel_err <= VALIDATION_RTOL:  # also catches NaN
        problems.append(f"relative error {rel_err:.3g} against torch.mm")
    return list(dict.fromkeys(problems))


def validation_context(buckets: tuple[int, ...]):
    """The lookup context of vLLM's bf16 GEMMs: tuning off, every bucket a key."""
    from flashinfer import autotune

    return autotune(tune_mode=False, tuning_buckets=buckets, round_up=True)


def validate_point(
    a: torch.Tensor, w: torch.Tensor, m: int, expected: tuple
) -> list[str]:
    """Run one tuned point as vLLM would and check what ran (`check_execution`)."""
    from flashinfer import mm_bf16

    with execution_trace() as events:
        try:
            out = mm_bf16(
                a[:m], w.T, None, pdl=True, out_dtype=torch.bfloat16, backend="auto"
            )
            torch.accelerator.synchronize()
        except Exception as e:
            return [f"mm_bf16 raised {type(e).__name__}: {e}"[:400]]
    ref = torch.mm(a[:m], w.T).float()
    rel_err = ((out.float() - ref).norm() / ref.norm().clamp_min(1e-30)).item()
    return check_execution(expected, events, rel_err)


def tuned_entries(path: str) -> dict[tuple[int, int, int], tuple[str, str, object]]:
    """(N, K, M) -> (file key, runner, tactic) of the bf16 GEMM entries of a file."""
    return entries_of(read_json(path, {}))


def entries_of(
    data: dict, loaded: dict | None = None
) -> dict[tuple[int, int, int], tuple[str, str, object]]:
    """The file key includes the runner, so a point can have one entry per
    runner; given the `loaded` file, the one not from it (the tuner's own
    result, which its lookup prefers) is taken."""
    from flashinfer.autotuner.autotuner import _json_to_tactic

    entries = {}
    for key, value in data.items():
        point = point_of(key)
        if point is None:
            continue
        fresh = loaded is not None and (loaded.get(key) or [None])[:2] != value[:2]
        if point not in entries or fresh:
            entries[point] = (key, value[0], _json_to_tactic(value[1]))
    return entries


def write_tuning_file(path: str, data: dict) -> None:
    """Write a FlashInfer autotune JSON file atomically, in its layout: metadata
    first, entries sorted, a generation hash of the content."""
    ordered: dict = {"_metadata": data.get("_metadata", {})}
    if data.get("_records"):
        ordered["_records"] = data["_records"]
    for key in sorted(k for k in data if not k.startswith("_")):
        ordered[key] = data[key]
    source = json.dumps(ordered, sort_keys=True, separators=(",", ":")).encode()
    ordered["_generation"] = hashlib.sha256(source).hexdigest()
    with open(f"{path}.tmp", "w") as f:
        dump_one_entry_per_line(ordered, f)
    os.replace(f"{path}.tmp", path)


def dump_one_entry_per_line(data: dict, f) -> None:
    """Write a JSON object with each top-level entry on its own line.

    Tuning files hold thousands of entries; `indent=2` would spread each
    tactic over a dozen lines."""
    lines = [f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in data.items()]
    f.write("{\n" + ",\n".join(lines) + "\n}\n")


def record_verdicts(path: str, verdicts: list[tuple[str, list, bool]]) -> None:
    """Append [key, [runner, tactic], passed, time] to `<path>.verdicts.json`.

    A --gpus worker starts from the merge of everything validated so far, so a
    winner it rejects can have copies in the output, the seed and the other
    workers' files; the parent removes every copy (`merged_configs`)."""
    log = f"{path}.verdicts.json"
    entries = read_json(log, [])
    entries += [[key, value, ok, time.time_ns()] for key, value, ok in verdicts]
    with open(f"{log}.tmp", "w") as f:
        json.dump(entries, f)
    os.replace(f"{log}.tmp", log)


def drop_entries(path: str, keys: set[str]) -> None:
    """Remove entries from a tuning file, so that they count as not measured."""
    with open(path) as f:
        data = json.load(f)
    if not keys & set(data):
        return
    for key in keys:
        data.pop(key, None)
    with open(f"{path}.tmp", "w") as f:
        dump_one_entry_per_line(data, f)
    os.replace(f"{path}.tmp", path)


def report_invalid(path: str, invalid: list[dict]) -> None:
    for x in invalid:
        print(
            f"INVALID M={x['m']} N={x['n']} K={x['k']}: expected {x['runner']} "
            f"{x['tactic']}: {'; '.join(x['problems'])}",
            flush=True,
        )
    with open(f"{path}.invalid.json", "w") as f:
        json.dump(invalid, f, indent=1, default=str)


def validate_shape(
    a: torch.Tensor,
    w: torch.Tensor,
    buckets: tuple[int, ...],
    entries: dict[tuple[int, int, int], tuple[str, str, object]],
) -> list[dict]:
    """Check every tuned M of one (N, K); the failures, as dicts."""
    n, k = w.shape
    invalid = []
    with torch.inference_mode(), validation_context(buckets):
        for m in buckets:
            entry = entries.get((n, k, m))
            if entry is None:
                problems = ["no entry in the tuning file"]
                runner, tactic, key = None, None, None
            else:
                key, runner, tactic = entry
                problems = validate_point(a, w, m, (runner, tactic))
            if problems:
                invalid.append(
                    dict(
                        m=m,
                        n=n,
                        k=k,
                        runner=runner,
                        tactic=tactic,
                        key=key,
                        problems=problems,
                    )
                )
    return invalid


def load_tuning_file(path: str, as_vllm: bool) -> bool:
    """Load a tuning file with FlashInfer's load_configs, or as vLLM serving
    does (`as_vllm`), which accepts other library versions than the tuning's."""
    from flashinfer.autotuner import AutoTuner

    if not as_vllm:
        return bool(AutoTuner.get().load_configs(path))
    import tempfile
    from pathlib import Path

    from vllm.utils.flashinfer import _bf16_tuning_path_for_this_gpu

    with tempfile.TemporaryDirectory() as workdir:
        copy = _bf16_tuning_path_for_this_gpu(Path(path), Path(workdir))
        return bool(AutoTuner.get().load_configs(str(copy)))


def validate_file(
    path: str,
    buckets: tuple[int, ...],
    shapes: list[tuple[int, int]],
    drop_invalid: bool,
    as_vllm: bool = False,
) -> int:
    """Check the whole expected schedule in this (fresh) process: every expected
    (N, K) at every bucket must be in the file and pass; other entries of the
    file are checked too. Returns the number of failures."""
    start = time.perf_counter()
    entries = tuned_entries(path)
    if not shapes or not buckets:
        print("INVALID: no expected shapes or buckets to check", flush=True)
        return 1
    if not entries:
        print(f"INVALID: {path} has no bf16 GEMM entries", flush=True)
        return 1
    if not load_tuning_file(path, as_vllm):
        print(f"INVALID: FlashInfer did not load {path}", flush=True)
        return max(1, len(entries))
    expected = set(shapes)
    invalid: list[dict] = []
    points = 0
    for n, k in sorted(expected | {(n, k) for n, k, _ in entries}):
        present = tuple(m for m in buckets if (n, k, m) in entries)
        checked = buckets if (n, k) in expected else present
        points += len(checked)
        if not present:
            gone = ["shape missing from the tuning file"]
            invalid += [
                dict(m=m, n=n, k=k, runner=None, tactic=None, key=None, problems=gone)
                for m in checked
            ]
            continue
        a = torch.randn(max(buckets), k, device="cuda", dtype=torch.bfloat16) * 0.1
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.1
        invalid += validate_shape(a, w, checked, entries)
        del a, w
    seconds = time.perf_counter() - start
    print(
        f"validated {points} points ({len(expected)} expected shapes x "
        f"{len(buckets)} buckets) of {path} in a fresh process "
        f"in {seconds:.1f} s: {len(invalid)} invalid",
        flush=True,
    )
    if invalid:
        report_invalid(path, invalid)
        if drop_invalid:
            drop_entries(path, {x["key"] for x in invalid if x["key"]})
    return len(invalid)


def bucket_args(args: argparse.Namespace) -> list[str]:
    """The options that select the M buckets, for a child process."""
    extra = ["--buckets", args.buckets] if args.buckets else []
    return ["--mtp", *map(str, args.mtp), *extra]


def validate_in_fresh_process(
    args: argparse.Namespace, shapes: list[tuple[int, int]]
) -> None:
    """Check the final file in a clean process: no autotuner state, cuDNN graph or
    cuBLASLt algorithm cache of the tuning process. The expected schedule is
    every shape of the run at every bucket, so a missing shape or point fails.
    Points that fail are removed from the file (a rerun tunes them again) and
    the script exits nonzero."""
    shapes_file = f"{args.out}.expected-shapes.json"
    with open(shapes_file, "w") as f:
        json.dump(shapes, f)
    command = [
        sys.executable,
        __file__,
        "--validate-only",
        "--drop-invalid",
        "--shapes-json",
        shapes_file,
        *bucket_args(args),
        "--out",
        args.out,
    ]
    try:
        code = subprocess.run(command).returncode
    finally:
        os.remove(shapes_file)
    if code:
        sys.exit(
            f"validation of {args.out} failed; rerun to tune the invalid points again"
        )


def tune(args: argparse.Namespace, shapes: list[tuple[int, int]]) -> None:
    from flashinfer import autotune, mm_bf16
    from flashinfer.autotuner import AutoTuner

    buckets = tuning_buckets(args)
    torch.accelerator.set_device_index(0)
    clock = SmClock(torch.accelerator.current_device_index())
    start = time.perf_counter()
    failed = []
    invalid: list[dict] = []
    validation_s = 0.0
    tuner = AutoTuner.get()
    # The points measured before are kept: those of the output, which only ever
    # gets validated winners; a --gpus worker loads the seed instead, the merge
    # of everything validated so far, as its part may hold winners that another
    # worker has rejected since.
    known = args.seed if args.worker else args.out
    loaded = read_json(known, {}) if known else {}
    if loaded:
        tuner.load_configs(known)
    # The tuner's state is saved here, not into the output, which receives a
    # shape's winners only after they pass: a run stopped in between leaves the
    # new winners out, so the next one tunes them again.
    scratch = f"{args.out}.scratch.json"

    for i, (n, k) in enumerate(shapes):
        t = time.perf_counter()
        samples, waited = clock.samples, clock.wait_s
        a = torch.randn(buckets[-1], k, device="cuda", dtype=torch.bfloat16) * 0.1
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.1
        with (
            torch.inference_mode(),
            throttle_aware_profiling(clock),
            # Every bucket is profiled and keyed on its own, as vLLM looks it up.
            autotune(tune_mode=True, tuning_buckets=buckets, round_up=True),
        ):
            for attempt in range(1, CLOCK_ATTEMPTS + 1):
                try:
                    mm_bf16(
                        a, w.T, None, pdl=True, out_dtype=torch.bfloat16, backend="auto"
                    )
                    torch.accelerator.synchronize()
                    break
                except ClockNotRecovered as e:
                    # The M buckets compared before stay cached; the interrupted
                    # one is measured again from scratch.
                    torch.accelerator.synchronize()
                    print(f"n={n} k={k} attempt {attempt}: {e}", flush=True)
            else:
                failed.append((n, k))
        with contextlib.suppress(FileNotFoundError):
            os.remove(scratch)  # save_configs merges an existing file in
        tuner.save_configs(scratch)
        state = read_json(scratch, {})
        entries = {
            p: e for p, e in entries_of(state, loaded).items() if p[:2] == (n, k)
        }
        # Check the shape's winners, new and loaded, before they count as
        # measured: tuning off, as vLLM runs them, outside the timed profiling.
        v = time.perf_counter()
        bad = validate_shape(
            a, w, tuple(m for m in buckets if (n, k, m) in entries), entries
        )
        validation_s += time.perf_counter() - v
        invalid += bad
        rejected = {x["key"] for x in bad}
        keys = [key for key, _, _ in entries.values()]
        if args.worker:
            # Before the part is written: a rejection must not be lost.
            record_verdicts(
                args.out, [(key, state[key][:2], key not in rejected) for key in keys]
            )
        out = read_json(args.out, {})
        out.setdefault("_metadata", state.get("_metadata", {}))
        if state.get("_records"):
            out["_records"] = state["_records"]
        # One entry per point: FlashInfer would take any other runner's entry
        # of it first. Rejected winners are left out.
        for key in [x for x in out if point_of(x) in entries]:
            del out[key]
        out.update({key: state[key] for key in keys if key not in rejected})
        write_tuning_file(args.out, out)
        seconds = round(time.perf_counter() - t, 1)
        print(
            f"[{i + 1}/{len(shapes)}] n={n} k={k} {seconds} s, "
            f"{clock.samples - samples} samples after "
            f"{clock.wait_s - waited:.1f} s of clock waits, validated in "
            f"{time.perf_counter() - v:.1f} s ({len(bad)} invalid)",
            flush=True,
        )
        del a, w
        torch.accelerator.empty_cache()
    total = time.perf_counter() - start
    elapsed = timedelta(seconds=round(total))
    print(
        f"tuned {len(shapes) - len(failed)} shapes in {elapsed} ({total:.0f} s) -> "
        f"{args.out}; {clock.samples} samples, every one after a confirmed SM clock "
        f"(lowest {clock.min_confirmed_mhz} of {clock.max_mhz} MHz, longest wait "
        f"{clock.max_wait_s:.2f} s); winner validation {validation_s:.1f} s"
    )
    release_cudnn_graphs()
    with contextlib.suppress(FileNotFoundError):
        os.remove(scratch)
    if invalid:
        report_invalid(args.out, invalid)
    if failed or invalid:
        sys.exit(
            f"SM clock not recovered for {failed}, {len(invalid)} winners invalid; "
            "those M buckets have no winner in the file. Rerun to tune them again."
        )


def split_shapes(
    shapes: list[tuple[int, int]], parts: int
) -> list[list[tuple[int, int]]]:
    """Greedy balance of the shapes over `parts` workers by weight size."""
    groups: list[list[tuple[int, int]]] = [[] for _ in range(parts)]
    load = [0] * parts
    for n, k in sorted(shapes, key=lambda nk: -nk[0] * nk[1]):
        i = load.index(min(load))
        groups[i].append((n, k))
        load[i] += n * k + (1 << 24)
    return [g for g in groups if g]


def merged_configs(paths: list[str], verdict_logs: list[str]) -> dict:
    """Merge FlashInfer autotune JSON files. A winner whose last verdict
    (`record_verdicts`) rejects it is left out wherever it appears; of the
    entries of one point, the one validated last wins, else the later file's."""
    last: dict[tuple[str, str], tuple[int, bool]] = {}
    for log in verdict_logs:
        for key, value, ok, t in read_json(log, []):
            ident = (key, json.dumps(value))
            if ident not in last or t >= last[ident][0]:
                last[ident] = (t, ok)
    metadata: dict = {}
    records: dict = {}
    configs: dict = {}
    # Per point, not per key: the key includes the runner (`entries_of`).
    rank: dict[object, tuple[int, int]] = {}
    chosen: dict[object, str] = {}
    for i, path in enumerate(paths):
        data = read_json(path, {})
        metadata = metadata or data.get("_metadata", {})
        for namespace, items in data.get("_records", {}).items():
            records.setdefault(namespace, {}).update(items)
        for key, value in data.items():
            if key.startswith("_"):
                continue
            # FlashInfer reads only the runner and the tactic of an entry; the
            # profiling policy and the timings after them are not used at serving.
            value = value[:2]
            t, ok = last.get((key, json.dumps(value)), (-1, True))
            slot = point_of(key) or key
            if ok and (slot not in rank or (t, i) >= rank[slot]):
                configs.pop(chosen.get(slot, key), None)
                configs[key], rank[slot], chosen[slot] = value, (t, i), key
    return {"_metadata": metadata, "_records": records, **configs}


def merge_tuning_files(
    paths: list[str], out: str, verdict_logs: list[str] | None = None
) -> None:
    write_tuning_file(out, merged_configs(paths, verdict_logs or []))


def known_sources(out: str) -> tuple[list[str], list[str]]:
    """The files a run continues from, oldest first: the output and, after an
    interrupted --gpus run, its seed and the workers' parts; and the workers'
    verdict logs."""
    parts_dir = f"{out}.parts"
    names = sorted(os.listdir(parts_dir)) if os.path.isdir(parts_dir) else []
    seed = os.path.join(parts_dir, "seed.json")
    sources = [p for p in (out, seed) if os.path.isfile(p)]
    sources += [
        os.path.join(parts_dir, x) for x in names if re.fullmatch(r"part-\d+\.json", x)
    ]
    logs = [
        os.path.join(parts_dir, x)
        for x in names
        if re.fullmatch(r"part-\d+\.json\.verdicts\.json", x)
    ]
    return sources, logs


def tune_on_gpus(args: argparse.Namespace, shapes: list[tuple[int, int]]) -> None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible else [str(i) for i in range(args.gpus)]
    if len(devices) < args.gpus:
        sys.exit(f"--gpus {args.gpus} but only {len(devices)} GPUs are visible")
    groups = split_shapes(shapes, args.gpus)
    start = time.perf_counter()
    # The parts and the workers' verdicts stay next to the output until the final
    # merge, so an interrupted run is continued from them. Every worker starts
    # from the merge of everything validated so far (the seed, read only) and
    # writes only the winners it validated into its part.
    parts_dir = f"{args.out}.parts"
    os.makedirs(parts_dir, exist_ok=True)
    seed = os.path.join(parts_dir, "seed.json")
    sources, logs = known_sources(args.out)
    if sources:
        merge_tuning_files(sources, seed, logs)
    workers = []
    for i, group in enumerate(groups):
        shapes_file = os.path.join(parts_dir, f"shapes-{i}.json")
        out_file = os.path.join(parts_dir, f"part-{i}.json")
        with open(shapes_file, "w") as f:
            json.dump(group, f)
        command = [
            sys.executable,
            __file__,
            "--shapes-json",
            shapes_file,
            "--worker",
            *bucket_args(args),
            *(["--seed", seed] if sources else []),
            "--out",
            out_file,
        ]
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": devices[i]}
        print(f"GPU {devices[i]}: {len(group)} shapes", flush=True)
        workers.append(subprocess.Popen(command, env=env))
    codes = [worker.wait() for worker in workers]
    if any(codes):
        sys.exit(f"worker exit codes: {codes}; rerun to continue from {parts_dir}")
    sources, logs = known_sources(args.out)
    merge_tuning_files(sources, args.out, logs)
    for name in os.listdir(parts_dir):
        os.remove(os.path.join(parts_dir, name))
    os.rmdir(parts_dir)
    total = time.perf_counter() - start
    elapsed = timedelta(seconds=round(total))
    print(
        f"tuned {len(shapes)} shapes on {len(groups)} GPUs in {elapsed} -> {args.out}"
    )


def release_cudnn_graphs() -> None:
    from flashinfer.gemm.gemm_base import clear_cudnn_graph_cache

    clear_cudnn_graph_cache()
    for name, module in list(sys.modules.items()):
        if name.startswith("flashinfer"):
            for obj in list(vars(module).values()):
                if hasattr(obj, "cache_clear"):
                    obj.cache_clear()
    gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default="", help="Hugging Face model name")
    parser.add_argument("--tp", type=int, nargs="+", default=[1])
    parser.add_argument(
        "--gpus", type=int, default=1, help="tune on this many GPUs in parallel"
    )
    parser.add_argument("--out", required=True, help="output FlashInfer tuning JSON")
    parser.add_argument(
        "--mtp",
        type=int,
        nargs="*",
        default=[],
        metavar="K",
        help="num_speculative_tokens of MTP, e.g. --mtp 1 2 3: also tune the "
        "decode sizes n * (1 + K) that the base buckets do not have",
    )
    parser.add_argument(
        "--shapes-json", default="", help="JSON list of [n, k] replacing the model"
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="check the expected schedule in --out (as run after tuning): every "
        "shape of --model/--tp or --shapes-json at every bucket of --mtp, which "
        "must match the tuning; exit nonzero if a point is missing or fails",
    )
    # Internal: a --gpus worker (the parent validates the merged file), and
    # removal of invalid points by the fresh-process validation after tuning.
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--drop-invalid", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--as-vllm",
        action="store_true",
        help="with --validate-only: load the file as vLLM serving does, which "
        "accepts library versions other than the tuning's (only the GPU must match)",
    )
    # Internal: the merged winners a --gpus worker starts from (read only), and
    # (tests) a comma-separated list of M buckets instead of --mtp's.
    parser.add_argument("--seed", default="", help=argparse.SUPPRESS)
    parser.add_argument("--buckets", default="", help=argparse.SUPPRESS)
    args = parser.parse_args()
    from vllm.utils.flashinfer import _flashinfer_keys_tuning_buckets

    if not _flashinfer_keys_tuning_buckets():
        sys.exit(
            "This FlashInfer's autotune(tuning_buckets=...) does not make every "
            "listed size a cache key of its own (flashinfer-ai/flashinfer#10475): "
            "M buckets would share winners."
        )
    if args.validate_only:
        if not (args.model or args.shapes_json):
            parser.error(
                "--validate-only needs the expected shapes: --model and --tp as "
                "tuned, or --shapes-json"
            )
        shapes = collect_shapes(args)
        torch.accelerator.set_device_index(0)
        invalid = validate_file(
            args.out, tuning_buckets(args), shapes, args.drop_invalid, args.as_vllm
        )
        sys.exit(1 if invalid else 0)
    shapes = collect_shapes(args)
    buckets = tuning_buckets(args)
    extra = sorted(extra_buckets(args.mtp))
    print(f"{len(buckets)} M buckets, {len(extra)} from --mtp {args.mtp}: {extra}")
    # Without the rejected winners of an interrupted --gpus run (`merged_configs`);
    # a worker goes by its seed, which is that merge.
    sources, logs = ([args.seed], []) if args.worker else known_sources(args.out)
    measured = points_of(merged_configs(sources, logs))
    resume = os.path.isdir(f"{args.out}.parts")
    todo = [
        (n, k) for n, k in shapes if any((n, k, m) not in measured for m in buckets)
    ]
    points = len(shapes) * len(buckets)
    done = sum((n, k, m) in measured for n, k in shapes for m in buckets)
    print(
        f"{done} of {points} points already measured, {len(todo)} of "
        f"{len(shapes)} shapes still have something to measure"
    )
    if (todo or resume) and (args.gpus > 1 or resume):
        # An interrupted --gpus run is finished the same way, merge included.
        tune_on_gpus(args, todo)
    elif todo:
        tune(args, todo)
    if not args.worker:
        validate_in_fresh_process(args, shapes)


if __name__ == "__main__":
    main()
