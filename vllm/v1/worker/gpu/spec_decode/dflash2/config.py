# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig


class DFlash2SpeculatorConfig(DFlashSpeculatorConfig):
    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.dflash2.speculator.DFlash2Speculator"
    )
    supports_watermarking = True


class K3DFlash2SpeculatorConfig(DFlash2SpeculatorConfig):
    supports_watermarking = False
    supported_options = frozenset({"match_draft_top_p"})
    uses_separate_workspace_lane = True

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        from vllm import envs
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        if not envs.VLLM_KIMI_K3_AUX_ATTN_RES_STREAM:
            raise ValueError("K3 DFlash2 requires VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=1.")

        spec.kv_cache_dtype = spec.kv_cache_dtype or "fp8"
        if spec.kv_cache_dtype not in ("fp8", "fp8_e4m3"):
            raise ValueError("K3 DFlash2 requires an FP8 draft KV cache.")
        if spec.num_speculative_tokens > 7:
            raise ValueError("TokenSpeed MLA supports at most 8 draft query tokens.")
        if spec.attention_backend is None:
            spec.attention_backend = AttentionBackendEnum.TOKENSPEED_MLA
        if spec.attention_backend != AttentionBackendEnum.TOKENSPEED_MLA:
            raise ValueError("K3 DFlash2 requires TOKENSPEED_MLA for its draft window.")
        if (
            spec.draft_sample_method != "probabilistic"
            or spec.rejection_sample_method != "block"
        ):
            raise ValueError(
                "K3 DFlash2 requires probabilistic drafting and block rejection."
            )
