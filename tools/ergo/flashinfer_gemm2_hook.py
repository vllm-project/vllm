# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Patch an installed FlashInfer for Ergo's sparse GEMM2 on SM100
(`vllm/models/ergo/nvidia/ops/sparse_down_sm100.py`). Idempotent.

    python tools/ergo/flashinfer_gemm2_hook.py <site-packages>/flashinfer

1. data/csrc/trtllm_fused_moe_runner.cu: when FI_ERGO_GEMM2_HOOK holds the hex
   address of an ErgoGemm2Hook (read per call), the hook runs after GEMM1
   instead of TRT-LLM's GEMM2 and finalize, in the same stream.
2. jit/env.py: FI_ERGO_FORCE_JIT=<module>[,<module>] skips the AOT artifacts of
   those modules, so the patched runner is JIT-compiled. Run vLLM with
   FI_ERGO_FORCE_JIT=fused_moe_trtllm_sm100.
"""

import re
import shutil
import sys
from pathlib import Path

DECL = r"""
// ERGO PATCH: FI_ERGO_GEMM2_HOOK=<hex address of an ErgoGemm2Hook>. After
// GEMM1 the hook (activation-sparse GEMM2 + post-expert finalize, launched in
// this stream with PDL) replaces mGemm2 and finalize. Read per call.
struct ErgoGemm2HookArgs {
  const void* g1;
  const void* g1sf;
  const int32_t* routing_expert_indexes;
  const int32_t* expanded_idx_to_permuted_idx;
  const void* expert_weights;
  int32_t expert_weights_fp32, num_tokens, top_k, local_expert_offset,
      local_num_experts, intermediate_size, hidden_size, rows;
  void* gemm2_output;
  void* output;
  int32_t do_finalize, enable_pdl;
  cudaStream_t stream;
};
typedef int (*ErgoGemm2Hook)(const ErgoGemm2HookArgs*);

"""

HOOK = r"""
  if (const char* ergoHook = std::getenv("FI_ERGO_GEMM2_HOOK")) {  // ERGO PATCH
    ErgoGemm2HookArgs h{};
    h.g1 = workspace.gemm1_output;
    h.g1sf = workspace.gemm1_output_scale;
    h.routing_expert_indexes = workspace.routing_expert_indexes;
    h.expanded_idx_to_permuted_idx = workspace.expanded_idx_to_permuted_idx;
    h.expert_weights = workspace.expert_weights;
    h.expert_weights_fp32 = args.mDtypeExpW == btg::Dtype::Fp32;
    h.num_tokens = args.num_tokens;
    h.top_k = totalExpertsPerToken;
    h.local_expert_offset = args.local_expert_offset;
    h.local_num_experts = totalLocalExperts;
    h.intermediate_size = args.intermediate_size;
    h.hidden_size = getGemm2OutputHiddenSize(args);
    h.rows = workspace.total_max_padded_tokens;
    h.gemm2_output = workspace.gemm2_output;
    h.output = args.output;
    h.do_finalize = args.do_finalize;
    h.enable_pdl = enable_pdl;
    h.stream = stream;
    auto const fn =
        reinterpret_cast<ErgoGemm2Hook>(std::strtoull(ergoHook, nullptr, 16));
    int const rc = fn(&h);
    FLASHINFER_CHECK(rc == 0, "FI_ERGO_GEMM2_HOOK failed with code ", rc);
    return;
  }
"""

ANCHOR = (
    "void Runner::run(MoERunnerArgs const& args, "
    "MoEWorkspace const& workspace, int device,"
)
# Names the hook block uses, in the runner or its header.
IDENTIFIERS = (
    "totalExpertsPerToken",
    "totalLocalExperts",
    "getGemm2OutputHiddenSize",
    "enable_pdl",
    "workspace.routing_expert_indexes",
    "workspace.expanded_idx_to_permuted_idx",
    "workspace.expert_weights",
    "workspace.total_max_padded_tokens",
    "args.mDtypeExpW",
)

FORCE_JIT = (
    "    import os as _ergo_os  # ERGO PATCH\n"
    "    if module_name in _ergo_os.environ.get(\n"
    '        "FI_ERGO_FORCE_JIT", ""\n'
    '    ).split(","):\n'
    "        return ()\n"
)


def patch_runner(pkg: Path) -> None:
    runner = pkg / "data/csrc/trtllm_fused_moe_runner.cu"
    s = runner.read_text()
    if "FI_ERGO_GEMM2_HOOK" in s:
        print("runner already patched")
        return
    assert s.count(ANCHOR) == 1, "Runner::run anchor"
    s = s.replace(ANCHOR, DECL + ANCHOR)
    i = s.index("mPermuteGemm1.run(", s.index(ANCHOR))
    j = s.index(");\n", i) + 3  # end of the GEMM1 launch statement
    gemm1 = s[i:j]
    assert "workspace.gemm1_output" in gemm1, gemm1
    assert "workspace.gemm1_output_scale" in gemm1, gemm1
    header = (pkg / "data/include/flashinfer/trtllm/fused_moe/runner.h").read_text()
    for ident in IDENTIFIERS:
        assert ident in s or ident.split(".")[-1] in header, ident
    s = s[:j] + HOOK + s[j:]
    if "#include <cstdlib>" not in s:
        s = "#include <cstdlib>\n" + s
    shutil.copy(runner, runner.with_name(runner.name + ".orig"))
    runner.write_text(s)
    print("patched", runner)


def patch_env(pkg: Path) -> None:
    env = pkg / "jit/env.py"
    s = env.read_text()
    if "FI_ERGO_FORCE_JIT" in s:
        print("env.py already patched")
        return
    m = re.search(r"def get_aot_artifacts\(module_name: str\)[^\n]*:\n", s)
    assert m, "get_aot_artifacts"
    end = m.end()
    # Keep a docstring first.
    doc = re.match(r'\s*""".*?"""\n', s[end:], re.S)
    if doc:
        end += doc.end()
    shutil.copy(env, env.with_name(env.name + ".orig"))
    env.write_text(s[:end] + FORCE_JIT + s[end:])
    print("patched", env)


if __name__ == "__main__":
    pkg = Path(sys.argv[1])
    patch_runner(pkg)
    patch_env(pkg)
