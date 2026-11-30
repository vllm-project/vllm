#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import sys
from dataclasses import dataclass, field

import regex as re

# Hub entry points that must go through the vLLM-tagged repo_utils helpers.
_HF_NAMES = (
    r"HfApi|HfFileSystem|hf_hub_download|snapshot_download"
    r"|list_repo_files|file_exists|try_to_load_from_cache"
    r"|list_repo_refs|repo_exists"
)

# Transformers v4 names kept as aliases in v5.
_TRANSFORMERS_LEGACY_NAMES = (
    r"PretrainedConfig|PreTrainedTokenizer|PreTrainedTokenizerFast"
    r"|BaseImageProcessorFast|\w+ImageProcessorFast"
)
_TRANSFORMERS_LEGACY_MODULES = (
    r"tokenization_utils|tokenization_utils_fast|image_processing_utils_fast"
    r"|models\.\w+\.\w+_fast"
)

_TORCH_CUDA_NAMES = (
    r"empty_cache|synchronize|device_count|current_device|memory_reserved"
    r"|memory_allocated|max_memory_allocated|max_memory_reserved"
    r"|reset_peak_memory_stats|memory_stats|mem_get_info|set_device|device"
)
_TORCH_CUDA_ALLOWED_DIRS = {"vllm/platforms/", "vllm/device_allocator/"}
_TORCH_CUDA_ALLOWED_FILES = {
    "vllm/distributed/weight_transfer/ipc_engine.py",
    "vllm/distributed/weight_transfer/sharded_rdt_engine.py",
    "tests/distributed/test_packed_tensor.py",
    # Wraps (rather than calls) the torch.cuda sync APIs.
    "vllm/v1/conf_compute_utils.py",
}


@dataclass(slots=True)
class ForbiddenString:
    pattern: str
    tip: str
    allowed_pattern: re.Pattern = re.compile(r"^$")  # matches nothing by default
    allowed_files: set[str] = field(default_factory=set)
    allowed_dirs: set[str] = field(default_factory=set)


CHECK_STRINGS = {
    "pickle/cloudpickle": ForbiddenString(
        pattern=(
            r"^\s*(import\s+(pickle|cloudpickle)(\s|$|\sas)"
            r"|from\s+(pickle|cloudpickle)\s+import\b)"
        ),
        tip=(
            "Avoid using pickle or cloudpickle or add this file to "
            "tools/pre_commit/check_forbidden_strings.py."
        ),
        allowed_files={
            # pickle
            "vllm/multimodal/hasher.py",
            "vllm/transformers_utils/config.py",
            "vllm/model_executor/models/registry.py",
            "vllm/compilation/caching.py",
            "vllm/env_override.py",
            "vllm/compilation/piecewise_backend.py",
            "vllm/distributed/utils.py",
            "vllm/distributed/parallel_state.py",
            "vllm/distributed/device_communicators/all_reduce_utils.py",
            "vllm/distributed/device_communicators/shm_broadcast.py",
            "vllm/distributed/device_communicators/shm_object_storage.py",
            "vllm/distributed/device_communicators/shm_tensor_arena.py",
            "vllm/distributed/weight_transfer/ipc_engine.py",
            "vllm/distributed/weight_transfer/clients.py",
            "examples/rl/rlhf_http_ipc_no_vllm.py",
            "vllm/model_executor/model_loader/weight_cache/ipc_backends/serial_utils.py",
            "tests/distributed/test_shm_broadcast.py",
            "tests/distributed/test_weight_transfer.py",
            "vllm/utils/hashing.py",
            "vllm/v1/token_buffer.py",
            "tests/v1/test_request.py",
            "tests/multimodal/media/test_base.py",
            "tests/tokenizers_/test_hf.py",
            "tests/utils_/test_hashing.py",
            "tests/compile/test_aot_compile.py",
            "benchmarks/kernels/graph_machete_bench.py",
            "benchmarks/kernels/benchmark_lora.py",
            "benchmarks/kernels/benchmark_machete.py",
            "benchmarks/fused_kernels/layernorm_rms_benchmarks.py",
            # cloudpickle
            # Only a trusted, inherited pipe connects the worker and planner.
            "vllm/distributed/eplb/policy_process.py",
            "vllm/v1/executor/multiproc_executor.py",
            "vllm/entrypoints/llm.py",
            "tests/utils.py",
            # pickle and cloudpickle
            "vllm/v1/serial_utils.py",
        },
    ),
    "base64": ForbiddenString(
        pattern=r"^\s*(?:import\s+base64(?:$|\s|,)|from\s+base64\s+import)",
        tip=(
            "Replace 'import base64' with 'import pybase64' "
            "or 'import pybase64 as base64'."
        ),
        allowed_pattern=re.compile(r"^\s*import\s+pybase64(\s*|\s+as\s+base64\s*)$"),
    ),
    "re": ForbiddenString(
        # regex has no equivalent of the private sre modules
        pattern=(
            r"^\s*(?:import\s+re(?:$|\s|,)"
            r"|from\s+re\s+import(?!(?:\s*,?\s*_(?:constants|parser))+\s*(?:#.*)?$))"
        ),
        tip="Replace 'import re' with 'import regex as re' or 'import regex'.",
        allowed_pattern=re.compile(r"^\s*import\s+regex(\s*|\s+as\s+re\s*)$"),
        allowed_files={"setup.py"},
    ),
    "triton": ForbiddenString(
        pattern=r"^(from|import)\s+triton(\s|\.|$)",
        tip="Use 'from vllm.triton_utils import triton' instead.",
        allowed_pattern=re.compile(
            "from vllm.triton_utils import (triton|tl|tl, triton)"
        ),
        allowed_files={"vllm/triton_utils/importing.py"},
    ),
    "tilelang": ForbiddenString(
        pattern=r"^(from|import)\s+tilelang(\s|\.|$)",
        tip="Use 'from vllm.tilelang_utils import tilelang, T' instead.",
        allowed_pattern=re.compile(
            r"from\s+vllm\.tilelang_utils\s+import\s+"
            r"(tilelang|T|T, tilelang|tilelang, T)\b"
        ),
        allowed_files={"vllm/tilelang_utils/__init__.py"},
    ),
    "huggingface_hub repo API": ForbiddenString(
        # Catch `from huggingface_hub import <fn>`, including parenthesized,
        # multi-line imports.
        pattern=(
            r"^\s*from\s+huggingface_hub\s+import\s*\([^)]*\b(?:" + _HF_NAMES + r")\b"
            r"|"
            r"^\s*from\s+huggingface_hub\s+import\b[^\n]*\b(?:" + _HF_NAMES + r")\b"
        ),
        tip=(
            "Use the shared, vLLM-tagged helpers from "
            "vllm.transformers_utils.repo_utils (e.g. hf_api(), hf_fs(), "
            "list_repo_files, file_exists) instead of calling "
            "huggingface_hub directly."
        ),
        allowed_files={"vllm/transformers_utils/repo_utils.py"},
        allowed_dirs={"examples/"},
    ),
    # A test that downloads to its own directory fetches the files on every CI run.
    "Hub download outside the cache": ForbiddenString(
        pattern=(
            r"\bsnapshot_download\([^)]*\blocal_dir\s*="
            r"|"
            r"\bdownload_weights_from_hf\([^)]*\bcache_dir\s*=\s*(?!None\b)"
        ),
        tip=(
            "Load Hub files through the shared cache: leave out local_dir, pass "
            "cache_dir=None, and copy from the returned snapshot if the test "
            "needs a writable directory. If the download must skip the cache, "
            "add this file to tools/pre_commit/check_forbidden_strings.py."
        ),
        allowed_files={
            # Small config and tokenizer files only.
            "tests/conftest.py",
            "tests/entrypoints/openai/completion/test_token_in_token_out.py",
            # Tests the download into an empty cache.
            "tests/model_executor/test_weight_utils.py",
        },
        allowed_dirs={"vllm/", "examples/", "benchmarks/", "tools/"},
    ),
    "transformers legacy names": ForbiddenString(
        pattern=(
            r"^\s*from\s+transformers(?:\.[\w.]+)?\s+import\s*\([^)]*\b(?:"
            + _TRANSFORMERS_LEGACY_NAMES
            + r")\b"
            r"|"
            r"^\s*from\s+transformers(?:\.[\w.]+)?\s+import\b[^\n]*\b(?:"
            + _TRANSFORMERS_LEGACY_NAMES
            + r")\b"
            r"|"
            r"^\s*(?:from|import)\s+transformers\.(?:"
            + _TRANSFORMERS_LEGACY_MODULES
            + r")\b"
        ),
        tip=(
            "Use the Transformers v5 names, e.g. PreTrainedConfig, PythonBackend, "
            "TokenizersBackend, TorchvisionBackend, tokenization_utils_tokenizers, "
            "tokenization_utils_sentencepiece and image_processing_backends."
        ),
    ),
    "rope_scaling": ForbiddenString(
        pattern=r"\brope_scaling\b",
        tip=(
            "`rope_scaling` is deprecated in Transformers v5, use `rope_parameters`. "
            "Checkpoints with `rope_scaling` are already converted by "
            "`PreTrainedConfig.convert_rope_params_to_dict` in Transformers and "
            "normalised by `patch_rope_parameters` in "
            "vllm/transformers_utils/config.py."
        ),
    ),
    "torch.cuda": ForbiddenString(
        pattern=r"\btorch\.cuda\.(?:" + _TORCH_CUDA_NAMES + r")\b",
        tip=(
            "Please refer RFC https://github.com/vllm-project/vllm/issues/30679, "
            "use torch.accelerator API instead."
        ),
        allowed_files=_TORCH_CUDA_ALLOWED_FILES,
        allowed_dirs=_TORCH_CUDA_ALLOWED_DIRS,
    ),
    "torch.cuda.manual_seed": ForbiddenString(
        pattern=r"\btorch\.cuda\.manual_seed(?:_all)?\b",
        tip="Use set_random_seed instead.",
        allowed_files=_TORCH_CUDA_ALLOWED_FILES,
        allowed_dirs=_TORCH_CUDA_ALLOWED_DIRS,
    ),
    # Platform.__getattr__ forwards this to torch.cuda.mem_get_info.
    "current_platform.mem_get_info": ForbiddenString(
        pattern=r"\bcurrent_platform\.mem_get_info\(",
        tip="Use torch.accelerator.get_memory_info() instead.",
        allowed_files=_TORCH_CUDA_ALLOWED_FILES
        | {
            # Predate this check; migrate to torch.accelerator.get_memory_info
            # and drop from this list.
            "tests/kernels/core/test_mrope.py",
            "tests/kernels/fla/test_chunk_int64_offsets.py",
            "tests/kernels/fla/test_fla_layernorm_guard.py",
            "tests/kernels/fla/test_fused_gdn_post_conv.py",
            "tests/kernels/mamba/test_checkpoint_exporter.py",
            "tests/kernels/test_fused_qk_norm_rope_gate.py",
            "tests/kernels/turboquant/test_flydsl_turboquant_decode.py",
        },
        allowed_dirs=_TORCH_CUDA_ALLOWED_DIRS,
    ),
}


def check_file(path: str) -> int:
    with open(path, encoding="utf-8") as f:
        content = f.read()
    return_code = 0
    # Check all patterns in the whole file
    for name, forbidden_string in CHECK_STRINGS.items():
        # Skip files that are allowed for this rule
        if path in forbidden_string.allowed_files:
            continue
        # Skip directories that are allowed for this rule
        if any(path.startswith(prefix) for prefix in forbidden_string.allowed_dirs):
            continue
        # Search for forbidden strings
        for match in re.finditer(forbidden_string.pattern, content, re.MULTILINE):
            # Check if it's allowed
            if forbidden_string.allowed_pattern.match(match.group()):
                continue
            # Skip matches inside a comment
            line_start = content.rfind("\n", 0, match.start()) + 1
            if "#" in content[line_start : match.start()]:
                continue
            # Calculate line number from match position
            line_num = content[: match.start() + 1].count("\n") + 1
            print(
                f"{path}:{line_num}: "
                "\033[91merror:\033[0m "  # red color
                f"Found forbidden string: {name}. {forbidden_string.tip}"
            )
            return_code = 1
    return return_code


def main():
    returncode = 0
    for path in sys.argv[1:]:
        # The rules necessarily contain the strings they forbid
        if os.path.samefile(path, __file__):
            continue
        returncode |= check_file(path)
    return returncode


def test_regex():
    def matches(rule: str, content: str) -> bool:
        return bool(re.search(CHECK_STRINGS[rule].pattern, content, re.MULTILINE))

    pickle_cases = [
        # Should match
        ("import pickle", True),
        ("import cloudpickle", True),
        ("import pickle as pkl", True),
        ("import cloudpickle as cpkl", True),
        ("from pickle import *", True),
        ("from cloudpickle import dumps", True),
        ("from pickle import dumps, loads", True),
        ("from cloudpickle import (dumps, loads)", True),
        ("    import pickle", True),
        ("\timport cloudpickle", True),
        ("from   pickle   import   loads", True),
        # Should not match
        ("import somethingelse", False),
        ("from somethingelse import pickle", False),
        ("# import pickle", False),
        ("print('import pickle')", False),
        ("import pickleas as asdf", False),
    ]
    for i, (content, should_match) in enumerate(pickle_cases):
        result = matches("pickle/cloudpickle", content)
        assert result == should_match, (
            f"pickle case {i} failed: {content!r} "
            f"(expected {should_match}, got {result})"
        )

    tilelang_cases = [
        # Should match
        ("import tilelang", True),
        ("import tilelang.language as T", True),
        ("from tilelang.jit import JITImpl", True),
        ("from tilelang.jit.kernel import JITKernel", True),
        # Should not match: indented (local) imports are allowed, mirroring
        # the "triton" rule, so mocked-module test imports are not flagged.
        ("    import tilelang", False),
        ("        from tilelang.jit import JITImpl", False),
        ("from vllm.tilelang_utils import tilelang", False),
        ("from vllm.tilelang_utils import T", False),
        ("from vllm.tilelang_utils import T, tilelang", False),
        ("from vllm.tilelang_utils import tilelang, T", False),
        ("import tilelang_kernels", False),
    ]
    for i, (content, should_match) in enumerate(tilelang_cases):
        result = matches("tilelang", content)
        assert result == should_match, (
            f"tilelang case {i} failed: {content!r} "
            f"(expected {should_match}, got {result})"
        )

    hf_cases = [
        # Should match
        ("from huggingface_hub import snapshot_download", True),
        ("from huggingface_hub import hf_hub_download", True),
        ("from huggingface_hub import HfApi", True),
        ("from huggingface_hub import HfFileSystem", True),
        ("from huggingface_hub import list_repo_files", True),
        ("from huggingface_hub import try_to_load_from_cache", True),
        ("    from huggingface_hub import snapshot_download", True),
        ("from huggingface_hub import PyTorchModelHubMixin, hf_hub_download", True),
        ("from huggingface_hub import (snapshot_download)", True),
        # Parenthesized multi-line import must not bypass the hook
        ("from huggingface_hub import (\n    snapshot_download,\n)", True),
        (
            "from huggingface_hub import (\n    PyTorchModelHubMixin,\n    HfApi,\n)",
            True,
        ),
        # Should not match
        ("import huggingface_hub", False),
        ("import huggingface_hub as hf", False),
        ("from huggingface_hub import PyTorchModelHubMixin", False),
        ("from huggingface_hub.constants import HF_HUB_CACHE", False),
        ("from huggingface_hub.utils import EntryNotFoundError", False),
        ("from vllm.transformers_utils.repo_utils import hf_api", False),
        ("from huggingface_hub import (\n    PyTorchModelHubMixin,\n)", False),
        ("# from huggingface_hub import snapshot_download", False),
    ]
    for i, (content, should_match) in enumerate(hf_cases):
        result = matches("huggingface_hub repo API", content)
        assert result == should_match, (
            f"huggingface_hub case {i} failed: {content!r} "
            f"(expected {should_match}, got {result})"
        )

    hub_cache_cases = [
        # Should match
        ('hf_api().snapshot_download(repo_id="a/b", local_dir=tmp)', True),
        ('snapshot_download(\n    repo_id="a/b",\n    local_dir=str(tmp),\n)', True),
        ('download_weights_from_hf("a/b", allow_patterns=p, cache_dir=tmpdir)', True),
        ('download_weights_from_hf(\n    "a/b",\n    cache_dir=tmpdir,\n)', True),
        # Should not match
        ('hf_api().snapshot_download(repo_id="a/b", allow_patterns=p)', False),
        ('download_weights_from_hf("a/b", allow_patterns=p, cache_dir=None)', False),
        ('download_weights_from_hf(\n    "a/b",\n    cache_dir=None,\n)', False),
        ("local_dir = hf_api().snapshot_download(repo_id=repo)", False),
    ]
    for i, (content, should_match) in enumerate(hub_cache_cases):
        result = matches("Hub download outside the cache", content)
        assert result == should_match, (
            f"Hub cache case {i} failed: {content!r} "
            f"(expected {should_match}, got {result})"
        )

    transformers_cases = [
        # Should match
        ("from transformers import PretrainedConfig", True),
        ("from transformers import AutoConfig, PretrainedConfig", True),
        ("from transformers import PreTrainedTokenizer", True),
        ("from transformers import PreTrainedTokenizerFast", True),
        ("from transformers.models.siglip import SiglipImageProcessorFast", True),
        ("from transformers import (\n    PreTrainedTokenizerFast,\n)", True),
        ("from transformers.configuration_utils import PretrainedConfig", True),
        ("    from transformers import PretrainedConfig", True),
        ("from transformers.tokenization_utils import AddedToken", True),
        ("from transformers.tokenization_utils_fast import X", True),
        ("from transformers.image_processing_utils_fast import X", True),
        (
            "from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import X",
            True,
        ),
        ("import transformers.tokenization_utils_fast", True),
        # Should not match
        ("from transformers import PreTrainedConfig", False),
        ("from transformers import PreTrainedTokenizerBase", False),
        ("from transformers import PythonBackend, TokenizersBackend", False),
        ("from transformers.tokenization_utils_base import BatchEncoding", False),
        ("from transformers.tokenization_utils_tokenizers import X", False),
        (
            "from transformers.image_processing_backends import TorchvisionBackend",
            False,
        ),
        ("from transformers.models.qwen2_vl import Qwen2VLImageProcessor", False),
        ("from vllm.foo import GLM4VImageProcessorFast", False),
        ("from transformers import (\n    PreTrainedConfig,\n)", False),
        ("# from transformers import PretrainedConfig", False),
    ]
    for i, (content, should_match) in enumerate(transformers_cases):
        result = matches("transformers legacy names", content)
        assert result == should_match, (
            f"transformers case {i} failed: {content!r} "
            f"(expected {should_match}, got {result})"
        )

    rope_cases = [
        # Should match
        ('getattr(config, "rope_scaling", None)', True),
        ("config.rope_scaling", True),
        ("rope_scaling = None", True),
        # Should not match
        ("config.rope_parameters", False),
        ('getattr(config, "_rope_scaling", None)', False),
        ("rope_scaling_layers = None", False),
    ]
    for i, (content, should_match) in enumerate(rope_cases):
        result = matches("rope_scaling", content)
        assert result == should_match, (
            f"rope_scaling case {i} failed: {content!r} "
            f"(expected {should_match}, got {result})"
        )

    torch_cuda_cases = [
        # Should match
        ("torch.cuda", "torch.cuda.synchronize()", True),
        ("torch.cuda", "with torch.cuda.device(idx):", True),
        ("torch.cuda", "ctx = torch.cuda.device", True),
        ("torch.cuda", "torch.cuda.device(\n    idx)", True),
        ("torch.cuda.manual_seed", "torch.cuda.manual_seed_all(0)", True),
        ("current_platform.mem_get_info", "current_platform.mem_get_info()", True),
        # Should not match
        ("torch.cuda", "torch.accelerator.synchronize()", False),
        ("torch.cuda", "torch.cuda.device_capability", False),
        ("torch.cuda", "torch.cuda.Stream()", False),
        ("current_platform.mem_get_info", "def mem_get_info(self):", False),
    ]
    for i, (rule, content, should_match) in enumerate(torch_cuda_cases):
        result = matches(rule, content)
        assert result == should_match, (
            f"torch.cuda case {i} failed: {content!r} "
            f"(expected {should_match}, got {result})"
        )

    print("All regex tests passed.")


if __name__ == "__main__":
    if "--test-regex" in sys.argv:
        test_regex()
    else:
        sys.exit(main())
