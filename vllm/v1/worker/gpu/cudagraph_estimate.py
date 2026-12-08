# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reuse MRV2's throwaway capture estimate across fixed-KV engine starts."""

import hashlib
import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from filelock import FileLock

import vllm.envs as envs
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.config.utils import hash_factors, normalize_value
from vllm.distributed.parallel_state import (
    get_node_count,
    get_tp_group,
    get_world_group,
)
from vllm.distributed.utils import all_reduce_int
from vllm.logger import init_logger
from vllm.utils.file_utils import atomic_writer

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = init_logger(__name__)
_CODE_SUFFIXES = {
    ".py",
    ".so",
    ".cu",
    ".cuh",
    ".c",
    ".cc",
    ".cpp",
    ".h",
    ".hpp",
    ".inc",
    ".inl",
    ".ptx",
    ".cubin",
    ".fatbin",
    ".jinja",
}


def _hash_sources(files: dict[str, Path]) -> str:
    contents: dict[str, object] = {}
    for name, path in files.items():
        with path.open("rb") as f:
            contents[name] = hashlib.file_digest(f, "sha256").hexdigest()
    return hash_factors(contents)


def _installed_digest(files: dict[str, Path], memo: Path) -> str:
    # Same-mount optimization only. A write changes the inode change time
    # even if it preserves size and restores the old modification time. No
    # filesystem metadata enters the digest returned to the portable key.
    stats = {}
    for name, path in files.items():
        st = path.stat()
        stats[name] = (st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns)
    stamp = hash_factors(dict(stats))
    try:
        memo.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(memo) + ".lock"):
            try:
                saved = json.loads(memo.read_bytes())
                if isinstance(saved, dict) and saved.get("stamp") == stamp:
                    value = saved.get("digest")
                    if (
                        isinstance(value, str)
                        and len(value) == 64
                        and len(bytes.fromhex(value)) == 32
                    ):
                        return value
            except (FileNotFoundError, ValueError, RecursionError):
                pass
            digest = _hash_sources(files)
            try:
                with atomic_writer(memo) as f:
                    json.dump({"stamp": stamp, "digest": digest}, f)
            except OSError as exc:
                logger.debug("Cannot memoize the CUDA graph build digest: %s", exc)
            return digest
    except OSError:
        # A read-only cache can still supply the portable estimate.
        return _hash_sources(files)


@cache
def _code_identity() -> str:
    files = {}
    for name in (
        "vllm",
        "flashinfer",
        "cutlass",
        "tvm_ffi",
        "triton",
        "transformers",
        "flash_attn",
        "flashinfer_cubin",
        "flashinfer_jit_cache",
    ):
        spec = find_spec(name)
        if spec is None:
            continue
        for i, root in enumerate(spec.submodule_search_locations or ()):
            for path in Path(root).rglob("*"):
                if path.suffix in _CODE_SUFFIXES:
                    files[f"{name}/{i}/{path.relative_to(root).as_posix()}"] = path
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        mount = os.readlink("/proc/self/ns/mnt")
    except OSError:
        return _hash_sources(files)
    # Workers in this installation share the first byte scan. A copied
    # cache in another mount computes its own digest and can hit the same key.
    namespace = hash_factors({"boot": boot, "mount": mount})
    memo = Path(envs.VLLM_CACHE_ROOT) / "local_build_digests" / f"{namespace}.json"
    return _installed_digest(files, memo)


def _config_factors(config: VllmConfig) -> dict:
    factors = config.compile_factors()
    model = config.model_config
    spec = config.speculative_config
    # The model source locations in compile_factors are not inputs to a
    # capture. Keep the resolved architecture (including any HF overrides).
    models = [factors["model"]]
    draft = factors["speculative"]
    if isinstance(draft, dict) and draft.get("draft_model_config"):
        models.append(draft["draft_model_config"])
    for fields in models:
        assert isinstance(fields, dict)
        for name in ("model", "model_weights", "generation_config"):
            fields.pop(name, None)
        for name in ("hf_config", "hf_text_config"):
            value = fields.get(name)
            if isinstance(value, str):
                value = json.loads(value)
            if isinstance(value, dict):
                fields[name] = {k: v for k, v in value.items() if k != "_name_or_path"}

    scheduler = config.scheduler_config
    mm = model.multimodal_config
    return {
        "config": factors,
        "sizing": (
            scheduler.max_num_scheduled_tokens,
            scheduler.max_num_encoder_input_tokens,
            scheduler.encoder_cache_size,
            config.cache_config.gpu_memory_utilization,
            config.cache_config.num_gpu_blocks_override,
        ),
        "custom_all_reduce": not config.parallel_config.disable_custom_all_reduce,
        "specialize_active_lora": config.lora_config
        and config.lora_config.specialize_active_lora,
        "draft": spec
        and (
            spec.method,
            spec.num_speculative_tokens,
            spec.draft_tensor_parallel_size,
            spec.enforce_eager,
            spec.parallel_drafting,
            normalize_value(spec.attention_backend),
            spec.kv_cache_dtype,
            spec.moe_backend,
            spec.enable_adaptive_verification,
            spec.num_speculative_tokens_per_batch_size,
        ),
        "encoder": mm
        and (
            mm.compile_factors(),
            normalize_value(mm.limit_per_prompt),
            normalize_value(mm.mm_processor_kwargs),
            mm.skip_mm_profiling,
            mm.video_pruning_rate,
            mm.video_pruning_method,
        ),
    }


def _device_identity(device: torch.device) -> tuple:
    from vllm.platforms.cuda import pynvml, with_nvml_context

    props = torch.cuda.get_device_properties(device)
    return (
        props.name,
        props.major,
        props.minor,
        props.total_memory,
        props.multi_processor_count,
        str(with_nvml_context(pynvml.nvmlSystemGetDriverVersion)()),
    )


def _runtime_factors(runner: "GPUModelRunner") -> dict:
    from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
    from vllm.model_inspection import collect_layer_backends
    from vllm.utils.flashinfer import has_flashinfer

    models = []
    for model in (runner.get_model(), runner.get_draft_model()):
        if model is not None:
            if any(
                not type(layer).__module__.startswith(
                    ("vllm.", "torch.", "transformers.")
                )
                for layer in model.modules()
            ):
                raise ValueError("unidentified external model implementation")
            models.append(
                (
                    normalize_value(type(model)),
                    normalize_value(collect_layer_backends(model)),
                )
            )
    comm = get_tp_group().device_communicator
    collectives: dict = {}
    if isinstance(comm, CudaCommunicator):
        ar = comm.ca_comm
        collectives = {
            "active": comm.active_all_reduce_backends(),
            "custom": (ar.fully_connected, ar.max_size)
            if ar and not ar.disabled
            else None,
        }
    return {
        "models": models,
        "collectives": collectives,
        "nodes": get_node_count(),
        "flashinfer_available": has_flashinfer(),
    }


def _estimate_path(
    config: VllmConfig, device: torch.device, rank: int, runtime: dict
) -> Path:
    environment = envs.compile_factors()
    for name in ("CUDA_HOME", "VLLM_LORA_RESOLVER_CACHE_DIR", "VLLM_NCCL_INCLUDE_PATH"):
        environment.pop(name, None)
    for name in ("VLLM_NCCL_SO_PATH", "VLLM_CUDART_SO_PATH"):
        path = environment.pop(name, None)
        if path:
            with open(str(path), "rb") as f:
                environment[name] = hashlib.file_digest(f, "sha256").hexdigest()
    # Library controls read outside vLLM. Ignore rendezvous, cache locations
    # and launcher metadata, which can change during a single process's boot.
    for name in (
        "PYTORCH_ALLOC_CONF",
        "PYTORCH_CUDA_ALLOC_CONF",
        "PYTORCH_NO_CUDA_MEMORY_CACHING",
        "CUDA_MODULE_LOADING",
        "CUBLAS_WORKSPACE_CONFIG",
        "CUDA_DEVICE_MAX_CONNECTIONS",
        "NCCL_ALGO",
        "NCCL_PROTO",
        "NCCL_BUFFSIZE",
        "NCCL_MIN_NCHANNELS",
        "NCCL_MAX_NCHANNELS",
    ):
        environment[name] = os.environ.get(name)
    environment["pp_transport"] = envs.VLLM_PP_TRANSPORT
    factors = {
        "schema": 1,
        "runtime": runtime,
        **_config_factors(config),
        "code": _code_identity(),
        "env": environment,
        "gpu": _device_identity(device),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "torch_commit": torch.version.git_version,
        "nccl": torch.cuda.nccl.version(),
        "rank": rank,
        "dp_rank": config.parallel_config.data_parallel_rank,
    }
    # Extensions may supply opaque config with filesystem inputs. A pathname
    # cannot identify those contents across hosts. Profile such configs.
    if '"/' in json.dumps(factors):
        raise ValueError("unresolved filesystem input in capture configuration")
    key = hash_factors(factors)
    return Path(envs.VLLM_CACHE_ROOT) / "cudagraph_memory_estimate" / f"{key}.json"


@dataclass
class CUDAGraphEstimate:
    path: Path | None
    estimated: int = 0
    captured: int = 0

    @classmethod
    def for_rank(cls, runner: "GPUModelRunner") -> "CUDAGraphEstimate":
        if not envs.VLLM_CUDAGRAPH_MEMORY_ESTIMATE_CACHE:
            return cls(None)  # A rank with caching disabled still votes a miss.
        try:
            config = runner.vllm_config
            # This can be rank-local (encoder graphs under PP). Still vote,
            # but avoid hashing a build to cache an empty capture.
            if (
                runner.compilation_config.cudagraph_mode == CUDAGraphMode.NONE
                and not runner.needs_cudagraph_capture()
            ):
                return cls(None)
            return cls(
                _estimate_path(
                    config,
                    runner.device,
                    get_world_group().rank,
                    _runtime_factors(runner),
                )
            )
        except Exception as exc:
            # This rank must still vote a miss if it can't build the key.
            logger.warning("Cannot key CUDA graph estimate: %s", exc)
            return cls(None)

    def _load(self) -> bool:
        if self.path is None:
            return False
        try:
            entry = json.loads(self.path.read_bytes())
            if not isinstance(entry, dict) or entry.get("key") != self.path.stem:
                return False
            estimate, actual = entry.get("estimate"), entry.get("captured")
            if (
                type(estimate) is not int
                or not 0 < estimate < (1 << 63)
                or type(actual) is not int
                or not 0 < actual < (1 << 63)
            ):
                return False
            self.estimated, self.captured = estimate, actual
            return True
        except FileNotFoundError:
            return False
        except (ValueError, OSError, RecursionError) as exc:
            logger.warning("Ignoring CUDA graph estimate %s: %s", self.path, exc)
            return False

    def profile(
        self, measure: Callable[[], int], group: torch.distributed.ProcessGroup | None
    ) -> int:
        # A partial hit would leave the profiling ranks alone in TP/EP collectives.
        if all_reduce_int(group, int(self._load())):
            logger.info("Reusing CUDA graph memory estimate from %s", self.path)
        else:
            if self.path is not None:
                logger.info("Profiling CUDA graph memory after cache miss")
            self.captured = 0
            self.estimated = measure()
        return self.estimated

    @contextmanager
    def invalidate_on_capture_error(self) -> Iterator[None]:
        try:
            yield
        except Exception:
            if self.captured:
                self._update(invalidate=True)
            raise

    def confirm(self, actual: int) -> None:
        if self.path is None or self.estimated <= 0 or actual <= 0:
            return
        if self.captured:
            # On the seed start, throwaway sample capture initializes persistent
            # CUDA driver/library state before real capture, so self.captured can
            # be smaller than a warm start's first-capture delta while still well
            # within self.estimated. Evict only when actual exceeds both the
            # reserved estimate and 10% headroom over self.captured.
            if 10 * actual > max(10 * self.estimated, 11 * self.captured):
                logger.warning(
                    "CUDA graph capture (%d bytes) exceeded estimate (%d bytes) "
                    "and saved capture (%d bytes), discarding estimate",
                    actual,
                    self.estimated,
                    self.captured,
                )
                self._update(invalidate=True)
        else:
            self.captured = actual
            self._update(invalidate=False)

    def _update(self, *, invalidate: bool) -> None:
        assert self.path is not None
        entry = {
            "key": self.path.stem,
            "estimate": self.estimated,
            "captured": self.captured,
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Readers never lock. Serialize the compare-and-remove with other
            # publishers so a failing boot cannot evict a newer measurement.
            with FileLock(str(self.path) + ".lock", timeout=0):
                if invalidate:
                    if json.loads(self.path.read_bytes()) == entry:
                        self.path.unlink()
                else:
                    with atomic_writer(self.path) as f:
                        json.dump(entry, f)
        except FileNotFoundError:
            pass
        except (ValueError, OSError, RecursionError) as exc:
            logger.warning("Cannot update CUDA graph estimate %s: %s", self.path, exc)
