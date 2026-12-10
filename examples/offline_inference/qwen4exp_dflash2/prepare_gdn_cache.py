"""Prepare FlashInfer's Qwen4Exp SM120 GDN prefill cache on an x86 CPU host."""

import argparse
import hashlib
import json
import os
import platform
import tempfile
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def prebuild(workspace, check_only):
    import cutlass.cute as cute
    import torch
    from cutlass.base_dsl.runtime import cuda as cuda_helpers
    from flashinfer.gdn_kernels import (
        chunk_gated_delta_rule_sm120,
        cp_delta_rule_dsl_sm120,
    )
    from flashinfer.gdn_kernels.delta_rule_dsl import delta_rule_cp_sm120 as cp
    from flashinfer.gdn_kernels.delta_rule_dsl import delta_rule_sm120 as regular
    from flashinfer.jit import cute_dsl_core as cache

    if torch.cuda.is_available():
        raise RuntimeError("The cross-compiler must run with CUDA devices hidden.")

    # These two hardware queries are used by the pinned SM120 launch planners.
    # Both values are for the RTX PRO 6000 Blackwell Server Edition profile.
    def device_attribute(attribute, device_id=0):
        expected = cuda_helpers.cuda.CUdevice_attribute
        if (
            attribute
            != expected.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR
        ):
            raise ValueError(
                f"Unsupported cross-compilation device attribute {attribute}"
            )
        return 102400

    from_dlpack = cute.runtime.from_dlpack
    build_and_load = cache.build_and_load_cute_dsl_kernel
    artifacts = {}

    def cross_compile_tensor(tensor, **kwargs):
        return CompilerTensor(from_dlpack(tensor, **kwargs), kwargs["assumed_align"])

    def compile_without_launch(module, name, compile_fn, key_files, **kwargs):
        # Preserve FlashInfer's source key, compiler-stack fingerprint and own
        # export/reload path. The only suppressed operation is launching on a GPU.
        build_and_load(module, name, compile_fn, key_files, **kwargs)
        spec = cache.JitSpecCuteDsl(
            module, name, compile_fn, cache._hash_source_files(tuple(key_files))
        )
        if not spec.is_compiled or spec.try_load() is None:
            raise RuntimeError(f"Failed to reload compiled GDN object {name}")
        path = spec.object_path
        artifacts[name] = {
            "path": str(path.relative_to(workspace)),
            "symbol": spec.symbol,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "fingerprint": json.loads(spec.meta_path.read_text()),
        }
        return lambda *arguments: None

    with ExitStack() as hooks:
        for owner, attr, override in (
            (cute.runtime, "from_dlpack", cross_compile_tensor),
            (cache, "build_and_load_cute_dsl_kernel", compile_without_launch),
            (torch.cuda, "current_stream", lambda *a: SimpleNamespace(cuda_stream=0)),
            (torch.cuda, "get_device_capability", lambda *a: (12, 0)),
            (
                cp,
                "get_device_name",
                lambda _: "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            ),
            (cp, "get_compute_capability", lambda _: (12, 0)),
            (cp, "get_device_sm_count", lambda _: 188),
            (regular, "get_device_sm_count", lambda _: 188),
            (cuda_helpers, "get_device_attribute", device_attribute),
        ):
            hooks.enter_context(patch.object(owner, attr, override))

        tokens, key_heads, value_heads, dim = 64, 16, 48, 128
        q, k = (
            torch.empty(tokens, key_heads, dim, dtype=torch.bfloat16) for _ in range(2)
        )
        v, out = (
            torch.empty(tokens, value_heads, dim, dtype=torch.bfloat16)
            for _ in range(2)
        )
        g, beta = (
            torch.empty(tokens, value_heads, dtype=torch.float32) for _ in range(2)
        )
        state, initial = (torch.empty(1, value_heads, dim, dim) for _ in range(2))
        offsets = torch.tensor([0, tokens], dtype=torch.int32)
        checkpoint = {
            "state_checkpoints": torch.empty_like(state),
            "checkpoint_cu_starts": torch.tensor([0, 1], dtype=torch.int64),
            "checkpoint_every_n_tokens": tokens,
        }
        slots = {
            **checkpoint,
            "checkpoint_state_indices": torch.tensor([0], dtype=torch.int64),
        }
        for options in ({}, checkpoint, slots):
            chunk_gated_delta_rule_sm120(
                out, state, q, k, v, initial, g, beta, offsets, dim**-0.5, **options
            )
        for options in ({}, checkpoint):
            cp_delta_rule_dsl_sm120(
                out,
                state,
                q,
                k,
                v,
                g,
                beta,
                offsets,
                dim**-0.5,
                initial_state=initial,
                max_seqlen=tokens,
                cp_chunk_len=tokens,
                **options,
            )
    return {
        "flashinfer": version("flashinfer-python"),
        "sm": "120a",
        "check_only": check_only,
        "objects": artifacts,
    }


class CompilerTensor:
    """Use CuTe's layout masks to represent an input as a compile-only GPU tensor."""

    def __init__(self, tensor, alignment):
        self.tensor = tensor
        self.alignment = alignment

    def mark_layout_dynamic(self, leading_dim=None):
        import cutlass.cute as cute

        view = self.tensor.mark_layout_dynamic(leading_dim=leading_dim)
        shape = tuple(
            cute.sym_int32() if dynamic else size
            for size, dynamic in zip(view.shape, view.dynamic_shapes_mask)
        )
        stride = tuple(
            cute.sym_int64() if dynamic else step
            for step, dynamic in zip(view.stride, view.dynamic_strides_mask)
        )
        return cute.runtime.make_fake_tensor(
            view.element_type, shape, stride, assumed_align=self.alignment
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Load every required object with FlashInfer JIT disabled",
    )
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        parser.error("This locked profile requires Linux x86_64.")
    if version("flashinfer-python") != "0.7.6.post1":
        parser.error(
            "Install the example's FlashInfer 0.7.6.post1 lock before "
            "preparing this cache."
        )
    workspace = args.workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        FLASHINFER_WORKSPACE_BASE=str(workspace),
        FLASHINFER_CUDA_ARCH_LIST="12.0f",
        CUTE_DSL_ARCH="sm_120a",
    )
    if args.check_only:
        os.environ["FLASHINFER_DISABLE_JIT"] = "1"
    else:
        os.environ.pop("FLASHINFER_DISABLE_JIT", None)
    result = prebuild(workspace, args.check_only)
    if len(result["objects"]) != 8:
        raise RuntimeError(
            f"Expected eight GDN specializations, got {list(result['objects'])}"
        )
    output = workspace / (
        "qwen4exp-gdn-checked.json" if args.check_only else "qwen4exp-gdn.json"
    )
    with tempfile.NamedTemporaryFile("w", dir=workspace, delete=False) as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    os.replace(stream.name, output)
    print(f"{len(result['objects'])} GDN objects verified, manifest {output}")


if __name__ == "__main__":
    main()
