# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The flashinfer#10338 source patch (`flashinfer_mxfp8_da_patch`): applies all
three edits, is idempotent, refuses partial or unknown sources, and recognizes
the installed FlashInfer's launcher. CPU only."""

import pytest

from vllm.models.zaya.nvidia import flashinfer_mxfp8_da_patch as fp

# Trimmed from flashinfer 0.7.3 csrc/trtllm_fused_moe_kernel_launcher.cu: the
# prepare and run bodies share their tails, so the bias edit must land in run.
_BODY_TAIL = (
    "    args->gemm2_weights_scale = "
    "static_cast<float*>(gemm2_weights_scale.data_ptr());\n"
    "    // Launch the complete body after every dtype-specific scale pointer is"
    " bound.\n"
    "    moe_runner->run(*args, workspace, device_id, stream, moe_tactic);\n"
    "  }\n"
)
STOCK_SRC = (
    "  void prepare_mxfp8_da_body(int64_t moe_tactic) {\n"
    + fp._FINALIZE_CHECK
    + _BODY_TAIL
    + "  void run_mxfp8_da_body(RoutingMetadataBuffers const& routing_metadata,\n"
    + fp._FINALIZE_CHECK
    + _BODY_TAIL
    + "    if (quantization_type == Fp8QuantizationType::DeepSeekFp8) {\n"
    "      auto const body = DeepSeekFP8DABodyBuffers::from_ffi(da_body_workspace);\n"
    + fp._DISPATCH_OLD
)


def test_patch_applies_all_edits_once():
    assert fp.patch_state(STOCK_SRC) == fp.STOCK
    out = fp.patch_source(STOCK_SRC)
    assert fp.patch_state(out) == fp.PATCHED
    assert fp._FINALIZE_CHECK not in out
    assert out.count(fp._BIAS_BIND) == 1
    assert out.index(fp._BIAS_BIND) > out.index(fp._RUN_BODY)
    assert "return {body.gemm2_output, routing.expert_weights," in out
    assert fp.patch_source(out) == out


@pytest.mark.parametrize(
    "partial",
    [
        STOCK_SRC.replace(fp._FINALIZE_CHECK, ""),
        STOCK_SRC.replace(fp._DISPATCH_OLD, fp._DISPATCH_NEW),
        STOCK_SRC.replace(fp._RUN_BODY, "  void run_mxfp8_body("),
        "",
    ],
)
def test_partial_or_unknown_source_refused(partial):
    assert fp.patch_state(partial) == fp.UNKNOWN
    with pytest.raises(ValueError):
        fp.patch_source(partial)


def test_installed_flashinfer_recognized():
    path = fp.installed_launcher_path()
    if path is None:
        pytest.skip("flashinfer launcher source not installed")
        return
    src = path.read_text()
    state = fp.patch_state(src)
    assert state in (fp.STOCK, fp.PATCHED)
    assert fp.patch_state(fp.patch_source(src)) == fp.PATCHED
