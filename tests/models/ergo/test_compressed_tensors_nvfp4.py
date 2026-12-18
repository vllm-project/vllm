# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serves a compressed-tensors Ergo checkpoint with NVFP4 routed experts.

`inference-optimization/Ergo-9B-A7B-small-NVFP4-FP8` is the 4-layer,
16-expert toy sibling of `RedHatAI/Ergo-NVFP4`: NVFP4 W4A4 stacked routed
experts, FP8-block W8A8 attention and shared experts, BF16 remainder. Its
quantization config targets the transformers module names while the quantized
tensors keep the native Ergo names with the compressed-tensors parameter
suffixes, so serving it exercises the mapped loading path end to end: the
`SupportsQuant` config-target mapping, the pre-quantized stacked
`[E, out, in]` experts without load-time transposition, the FP8 shared
expert under its checkpoint names, and the decomposed fused-MoE backend that
Ergo's route re-finalization hook requires.

The toy model only reproduces its training data, so a correct load scores a
perplexity near one on a memorized line; corrupted expert weights, scales or
routes score orders of magnitude higher.
"""

import pytest

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="Ergo's NVFP4 experts serve on the SM100 fused-MoE kernels",
)

MODEL = "inference-optimization/Ergo-9B-A7B-small-NVFP4-FP8"
# A line the toy model memorized from its training data.
MEMORIZED_LINE = (
    "According to all known laws of aviation, there is no way a bee "
    "should be able to fly."
)
# A correct load scores ~1.0; transposed experts or unmatched quantization
# targets corrupt every route and score orders of magnitude higher.
EXPECTED_PERPLEXITY = 2.0


def _check_quant_methods(model) -> None:
    """The mapped targets must reach the quantized methods, not fall back."""
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
        CompressedTensorsLinearMethod,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_nvfp4 import (  # noqa: E501
        CompressedTensorsW4A4Nvfp4MoEMethod,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_fp8 import (  # noqa: E501
        CompressedTensorsW8A8Fp8,
    )

    moe = model.model.layers[1].feed_forward
    assert isinstance(
        moe.experts.routed_experts.quant_method, CompressedTensorsW4A4Nvfp4MoEMethod
    )
    # The FP8-block group targets both attention and the shared expert.
    for linear in (model.model.layers[1].attention.wqkv, moe.shared_expert.up_proj):
        assert isinstance(linear.quant_method, CompressedTensorsLinearMethod)
        assert isinstance(linear.scheme, CompressedTensorsW8A8Fp8)


def test_ergo_nvfp4_checkpoint_scores_memorized_line(vllm_runner, enable_pickle):
    with vllm_runner(
        MODEL,
        enforce_eager=True,
        enable_flashinfer_autotune=False,
    ) as llm:
        llm.apply_model(_check_quant_methods)
        perplexity = llm.generate_prompt_perplexity([MEMORIZED_LINE])[0]
    print(perplexity)
    assert perplexity <= EXPECTED_PERPLEXITY
