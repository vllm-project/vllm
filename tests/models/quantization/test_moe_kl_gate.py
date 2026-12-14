# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gate online-quantized MoE logprobs against a stored BF16 reference.

Quantization moves logprobs by a known amount, so an exact or top-k-set
comparison either fails or has to be loosened until it misses real bugs.
Instead, each candidate is scored on a frozen token set at the reference's
top-k ids plus the true next token, and four signals (mean KL over top-k +
tail, mean dNLL, top-1 flip rate within the reference top-k, KL p99) must
stay within a calibrated band of their stored expected values; non-finite
logprobs fail outright. Each band is
max(3 x median paired SE, 1.5 x largest |delta|) over known-good variants
(batching, chunk order, chunked prefill, CUDA graphs, attention backend,
restarts); see the reference JSON for provenance.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from tests.quantization.utils import is_quant_method_supported
from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used

from .kl_gate_utils import (
    gate_failures,
    load_reference,
    row_metrics,
    score_candidate,
    summarize,
)

DATA = Path(__file__).parent / "data"
GATE = json.loads((DATA / "olmoe_kl_gate.json").read_text())


@pytest.mark.quant_model
@pytest.mark.parametrize("quantization", list(GATE["candidates"]))
def test_moe_quant_kl_gate(vllm_runner, quantization: str) -> None:
    if quantization != "bf16" and not is_quant_method_supported(quantization):
        pytest.skip(f"{quantization} is not supported on this GPU type.")
    band = GATE["candidates"][quantization]
    if band.get("requires_deep_gemm_e8m0") and not is_deep_gemm_e8m0_used():
        # Its expected values are for DeepGEMM linears and MoE with E8M0 scales;
        # other block-FP8 paths have a different quantization error.
        pytest.skip(f"{quantization} needs DeepGEMM with E8M0 scales on this GPU.")
    ref = load_reference(DATA / GATE["reference"])
    with vllm_runner(
        GATE["model"],
        quantization=None if quantization == "bf16" else quantization,
        max_model_len=1024,
        max_logprobs=ref["topk_ids"].shape[1] + 1,
        enforce_eager=True,
        **band["engine_args"],
    ) as vllm_model:
        cand = score_candidate(vllm_model.llm, ref)
    bad = ~np.isfinite(cand)
    assert not bad.any(), (
        f"{quantization}: {int(bad.sum())} non-finite candidate logprobs "
        f"in {int(bad.any(1).sum())} of {len(cand)} rows"
    )
    got = summarize(row_metrics(ref, cand), ref["chunk_lens"] - 1)
    failed = gate_failures(got, band)
    shown = {s: tuple(round(x, 6) for x in v) for s, v in failed.items()}
    assert not failed, f"{quantization}: (got, expected, band) {shown}"
