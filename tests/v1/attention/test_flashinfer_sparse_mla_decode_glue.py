# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests: selection of the FLASHINFER_MLA_SPARSE trtllm-gen cubin
warmup and its stock default.

It defaults to None ("auto"): on only when a `sm107_specialized` backend is
selected through `--additional-config`, so stock vLLM has no extra start-up
launches.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm.config.kernel import KernelConfig
from vllm.v1.attention.backends.mla import flashinfer_mla_sparse as fi


def _config(
    cubin_warmup=None,
    additional_config=None,
    max_num_seqs=64,
):
    return SimpleNamespace(
        kernel_config=SimpleNamespace(
            flashinfer_sparse_mla_cubin_warmup=cubin_warmup,
        ),
        additional_config=additional_config or {},
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=8192, max_num_seqs=max_num_seqs
        ),
    )


def test_kernel_config_defaults_are_auto():
    config = KernelConfig()
    assert config.flashinfer_sparse_mla_cubin_warmup is None
    # The warmup does not change compiled graphs.
    assert "flashinfer_sparse_mla_cubin_warmup" not in config.compile_factors()


def test_stock_is_off():
    config = _config()
    assert not fi.cubin_warmup_enabled(config)


@pytest.mark.parametrize("side", ["decode_backend", "prefill_backend"])
def test_sm107_specialized_selects_the_warmup(side):
    config = _config(additional_config={side: "sm107_specialized"})
    assert fi.cubin_warmup_enabled(config)


def test_other_backends_keep_stock():
    config = _config(additional_config={"decode_backend": "latency_specialized"})
    assert not fi.cubin_warmup_enabled(config)


def test_auto_cubin_warmup_off_at_one_sequence():
    config = _config(
        additional_config={"decode_backend": "sm107_specialized"}, max_num_seqs=1
    )
    assert not fi.cubin_warmup_enabled(config)


def test_explicit_values_override_auto():
    selected = {"decode_backend": "sm107_specialized"}
    assert fi.cubin_warmup_enabled(_config(cubin_warmup=True, max_num_seqs=1))
    assert not fi.cubin_warmup_enabled(
        _config(cubin_warmup=False, additional_config=selected)
    )


def _shape(**kw):
    return fi.TrtllmGenCubinShape(
        **(
            dict(
                num_heads=128,
                dtype=torch.float8_e4m3fn,
                kv_lora_rank=512,
                qk_nope_head_dim=128,
                qk_rope_head_dim=64,
                topk_capacity=2048,
                topk_lens=False,
            )
            | kw
        )
    )


def test_cubin_warmup_registry():
    with (
        patch.dict(fi._trtllm_gen_cubin_warmups, clear=True),
        patch.dict(fi._trtllm_gen_cubins_warmed, clear=True),
    ):
        # Nothing registered (stock): no FlashInfer import, no launch.
        assert fi.warm_trtllm_gen_cubins(torch.device("cpu")) == 0
        fi.register_trtllm_gen_cubin_warmup(_shape(), 0)
        assert not fi._trtllm_gen_cubin_warmups
        # Layers of one shape register once, at their largest row count.
        fi.register_trtllm_gen_cubin_warmup(_shape(), 512)
        fi.register_trtllm_gen_cubin_warmup(_shape(), 2048)
        fi.register_trtllm_gen_cubin_warmup(_shape(), 1024)
        fi.register_trtllm_gen_cubin_warmup(_shape(lse=False), 63)
        assert fi._trtllm_gen_cubin_warmups == {
            _shape(): 2048,
            _shape(lse=False): 63,
        }


def test_backend_warmup_is_noop_without_registrations():
    with (
        patch.dict(fi._trtllm_gen_cubin_warmups, clear=True),
        patch.object(fi, "_get_workspace_buffer") as workspace,
    ):
        fi.FlashInferMLASparseTRTLLMBackend.warmup(SimpleNamespace())
        workspace.assert_not_called()
