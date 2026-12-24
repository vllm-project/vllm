# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer patch: MXFP8 DA MoE bodies with `do_finalize=False` (SM100).

usage: python flashinfer_mxfp8_da_patch.py [--check]

FlashInfer 0.7.3's TRT-LLM-gen MXFP8 "DA" MoE body (caller-built routing
metadata, used by ZAYA1's 1-CTA CuTeDSL router in `cutedsl_moe_routing.py`)
rejects `do_finalize=False` and never returns the unfinalized GEMM2 buffers,
so the fused finalize + residual RMSNorm cannot follow it. Upstream fix:
https://github.com/flashinfer-ai/flashinfer/pull/10338. This module applies the
same three edits to `csrc/trtllm_fused_moe_kernel_launcher.cu`:

1. drop the two `TVM_FFI_ICHECK(args->do_finalize)` guards;
2. bind `args->gemm2_bias` in `run_mxfp8_da_body`;
3. return `{gemm2_output, expert_weights, expanded_idx_to_permuted_idx}`
   from `trtllm_fp8_block_scale_moe`'s MXFP8 DA branch when `!do_finalize`.

The result is byte-identical to flashinfer#10338 on the file it was cut from,
and applies to 0.7.3's copy. A source that is neither stock nor patched is
refused, never half-patched.

It is stdlib-only so the image build can run it by path before vLLM is
installed. As a script it patches the installed `flashinfer` package in place
(idempotent; exits non-zero on an unrecognized source). At runtime
`cutedsl_moe_routing.get_mxfp8_da_moe_op` uses the same functions: it loads
FlashInfer's own op when the installed source is patched, and otherwise
JIT-builds a patched copy in the FlashInfer workspace.

TODO(zaya): delete this module, the Dockerfile step and the JIT-copy path in
`cutedsl_moe_routing.py` once a FlashInfer release containing #10338 is
pinned in requirements/cuda.txt.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

UPSTREAM_PR = "https://github.com/flashinfer-ai/flashinfer/pull/10338"
LAUNCHER_REL = Path("data") / "csrc" / "trtllm_fused_moe_kernel_launcher.cu"

STOCK = "stock"
PATCHED = "patched"
UNKNOWN = "unknown"

_FINALIZE_CHECK = (
    "    TVM_FFI_ICHECK(args->do_finalize) << "
    '"MXFP8 DA bodies require finalized output.";\n'
)

_RUN_BODY = "  void run_mxfp8_da_body("
_RUN_BODY_END = "    moe_runner->run("
_BIAS_ANCHOR = (
    "    args->gemm2_weights_scale = "
    "static_cast<float*>(gemm2_weights_scale.data_ptr());\n"
)
_BIAS_BIND = (
    "    args->gemm2_bias =\n"
    "        gemm2_bias.has_value() ? "
    "static_cast<float*>(gemm2_bias.value().data_ptr()) : nullptr;\n"
)

_DISPATCH_OLD = (
    "      selected_launcher->run_deepseek_da_body("
    "routing, body, config, enable_pdl);\n"
    "    } else {\n"
    "      auto const body = MXFP8DABodyBuffers::from_ffi(da_body_workspace);\n"
    "      selected_launcher->run_mxfp8_da_body(routing, body, config, enable_pdl);\n"
    "    }\n"
    "    return {};\n"
)
_DISPATCH_NEW = (
    "      selected_launcher->run_deepseek_da_body("
    "routing, body, config, enable_pdl);\n"
    "      return {};\n"
    "    }\n"
    "    auto const body = MXFP8DABodyBuffers::from_ffi(da_body_workspace);\n"
    "    selected_launcher->run_mxfp8_da_body(routing, body, config, enable_pdl);\n"
    "    if (!do_finalize) {\n"
    "      return {body.gemm2_output, routing.expert_weights, "
    "routing.expanded_idx_to_permuted_idx};\n"
    "    }\n"
    "    return {};\n"
)


def _run_body_span(src: str) -> tuple[int, int] | None:
    """Character span of `run_mxfp8_da_body` up to its `moe_runner->run`."""
    if src.count(_RUN_BODY) != 1:
        return None
    start = src.index(_RUN_BODY)
    end = src.find(_RUN_BODY_END, start)
    return None if end < 0 else (start, end)


def patch_state(src: str) -> str:
    """Classify a launcher source as `STOCK`, `PATCHED` or `UNKNOWN`.

    `PATCHED` requires all three edits, not just a missing guard, so a
    refactored upstream file is never mistaken for one that returns the
    unfinalized buffers.
    """
    span = _run_body_span(src)
    if span is None:
        return UNKNOWN
    run_body = src[span[0] : span[1]]
    n_checks = src.count(_FINALIZE_CHECK)
    if (
        n_checks == 0
        and src.count(_DISPATCH_NEW) == 1
        and _DISPATCH_OLD not in src
        and _BIAS_BIND in run_body
    ):
        return PATCHED
    if (
        n_checks == 2
        and _FINALIZE_CHECK in run_body
        and src.count(_DISPATCH_OLD) == 1
        and _DISPATCH_NEW not in src
        and _BIAS_BIND not in run_body
        and run_body.count(_BIAS_ANCHOR) == 1
    ):
        return STOCK
    return UNKNOWN


def patch_source(src: str) -> str:
    """Return `src` with the flashinfer#10338 edits applied (idempotent)."""
    state = patch_state(src)
    if state == PATCHED:
        return src
    if state != STOCK:
        raise ValueError(
            "trtllm_fused_moe_kernel_launcher.cu matches neither stock FlashInfer "
            f"0.7.3 nor {UPSTREAM_PR}; not patching"
        )
    start, end = _run_body_span(src)  # ty: ignore[not-iterable]
    run_body = src[start:end].replace(_BIAS_ANCHOR, _BIAS_ANCHOR + _BIAS_BIND)
    out = src[:start] + run_body + src[end:]
    out = out.replace(_FINALIZE_CHECK, "").replace(_DISPATCH_OLD, _DISPATCH_NEW)
    assert patch_state(out) == PATCHED
    return out


def installed_launcher_path() -> Path | None:
    """Path of the installed FlashInfer launcher source, without importing it."""
    spec = importlib.util.find_spec("flashinfer")
    if spec is None or not spec.submodule_search_locations:
        return None
    path = Path(next(iter(spec.submodule_search_locations))) / LAUNCHER_REL
    return path if path.exists() else None


def main(argv: list[str]) -> int:
    check_only = argv == ["--check"]
    if argv and not check_only:
        print(__doc__, file=sys.stderr)
        return 2
    path = installed_launcher_path()
    if path is None:
        print(f"flashinfer {LAUNCHER_REL} not found", file=sys.stderr)
        return 1
    src = path.read_text()
    state = patch_state(src)
    if check_only or state != STOCK:
        print(f"{path}: {state}")
        return 0 if state == PATCHED else 1
    path.write_text(patch_source(src))
    print(f"{path}: patched ({UPSTREAM_PR})")
    if importlib.util.find_spec("flashinfer_jit_cache") is not None:
        print(
            "note: flashinfer-jit-cache is installed; its prebuilt "
            "trtllm_gen_fused_moe_sm100 op ignores this source, so vLLM "
            "JIT-builds a patched copy at startup instead",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
