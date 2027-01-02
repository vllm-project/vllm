# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark ROCm decode MoE under expert parallelism: the layer output with
and without it, all-reduced and on a token-sharded stream."""

import json

import pytest
import torch

from vllm.platforms import current_platform

from ..models.test_muse_spark_rocm_mono import TINY_TEXT, _checkpoint_config
from ..utils import multi_gpu_test
from .eplb_utils import distributed_run, set_env_vars_and_device

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="Muse Spark ROCm model path"
)

# One MoE layer whose experts take the FlyDSL MXFP4 kernels.
TEXT = TINY_TEXT | {
    "hidden_size": 1024,
    "moe_hidden_size": 1024,
    "moe_intermediate_size": 1024,
    "num_local_experts": 16,
}


def _vllm_config(checkpoint: str, world_size: int):
    from vllm.config import ModelConfig, ParallelConfig, VllmConfig

    return VllmConfig(
        model_config=ModelConfig(
            model=checkpoint,
            tokenizer_mode="skip",
            dtype="bfloat16",
            max_model_len=4096,
            language_model_only=True,
            enforce_eager=True,
        ),
        parallel_config=ParallelConfig(
            tensor_parallel_size=world_size,
            enable_expert_parallel=True,
            distributed_executor_backend="mp",
        ),
    )


def _moe_layer(vllm_config):
    from vllm.config.load import LoadConfig
    from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.muse_spark.amd.model import MuseSparkMoE
    from vllm.models.muse_spark.common.layers import (
        materialize_residual_path_constants,
    )
    from vllm.utils.torch_utils import set_default_torch_dtype

    device = torch.device("cuda", torch.accelerator.current_device_index())
    with set_default_torch_dtype(torch.bfloat16), device:
        moe = MuseSparkMoE(vllm_config, layer_idx=1, prefix="layers.1.feed_forward")
    model_config = vllm_config.model_config
    DummyModelLoader(LoadConfig(load_format="dummy")).load_weights(moe, model_config)
    # Spread the router scores: the reference runs the router GEMM at another
    # token count, which must not flip near-tied expert choices.
    moe.router.weight.data.mul_(100)
    materialize_residual_path_constants(moe)
    process_weights_after_loading(moe, model_config, device)
    return moe


# AITER configs a tuned row can select whose stages the decode MoE cannot launch:
# a fused-quant stage 1 (quantized rows and scales) and a one-stage kernel.
UNLAUNCHABLE_CONFIGS = ["fused_quant_stage1", "one_stage"]


def _offer_unlaunchable_config(kind: str) -> None:
    """Make AITER's config lookup offer `kind` to the decode MoE (the lookup that
    asks for stages over its own pre-quantized rows); other callers keep the
    installed configs."""
    import functools

    import aiter.fused_moe as fm

    lookup = fm.get_2stage_cfgs
    name1 = "flydsl_moe1_afp4_wfp4_bf16_t32x128x256_w2"
    name2 = "flydsl_moe2_afp4_wfp4_bf16_t32x128x256_atomic_bnt2"
    stage2 = functools.partial(fm._flydsl_stage2_wrapper, kernelName=name2)
    fused1 = functools.partial(fm._flydsl_stage1_wrapper, kernelName=f"{name1}_fp4")
    metadata = {
        "fused_quant_stage1": fm.MOEMetadata(fused1, stage2, 32, 0, fuse_quant="fp4"),
        "one_stage": fm.MOEMetadata(
            functools.partial(fm.fused_moe_1stage, kernelName="fmoe_g1u1_fp4"),
            None,
            32,
            0,
            True,
        ),
    }[kind]

    def offer(*args, **kwargs):
        if kwargs.get("has_activation_scales"):
            return metadata
        return lookup(*args, **kwargs)

    fm.get_2stage_cfgs = offer


def decode_moe_matches_the_per_route_path(
    env: dict[str, str],
    world_size: int,
    checkpoint: str,
    sizes: list[int],
    config_kind: str | None = None,
) -> None:
    set_env_vars_and_device(env)
    if config_kind is not None:
        _offer_unlaunchable_config(config_kind)
    from vllm.config import set_current_vllm_config
    from vllm.distributed.parallel_state import ensure_model_parallel_initialized
    from vllm.forward_context import set_forward_context
    from vllm.models.muse_spark.amd.decode_moe import MAX_TOKENS
    from vllm.models.muse_spark.amd.model import TokenShard
    from vllm.v1.worker.workspace import init_workspace_manager

    config = _vllm_config(checkpoint, world_size)
    with set_current_vllm_config(config):
        ensure_model_parallel_initialized(world_size, 1)
        init_workspace_manager(torch.device("cuda", int(env["LOCAL_RANK"])))
        moe = _moe_layer(config)
    assert moe.decode_moe is not None
    assert moe.decode_moe.kernels(moe, MAX_TOKENS + 1) is None

    def run(x, shard=None):
        with set_forward_context(None, config):
            return moe(x, shard)

    generator = torch.Generator(device="cuda").manual_seed(0)
    outputs = []
    with torch.inference_mode():
        for num_tokens in sizes:
            if config_kind is None:
                assert moe.decode_moe.kernels(moe, num_tokens) is not None
            x = torch.randn(
                MAX_TOKENS + 1, TEXT["hidden_size"], device="cuda", generator=generator
            ).to(torch.bfloat16)
            # A call over MAX_TOKENS runs the per-route path; each token's MoE
            # output depends only on its own row.
            expected = run(x)[:num_tokens]
            x = x[:num_tokens]
            shard = TokenShard(num_tokens)
            outputs.append((run(x), expected))
            outputs.append((run(shard.local(x), shard), shard.local(expected)))
    # After the collectives: a rank that fails does not leave the other waiting.
    # The reference's expert kernels run another tile config, so the MXFP4
    # requantization of a row's stage-1 output can round a block differently.
    for output, expected in outputs:
        error = (output.float() - expected.float()).norm()
        assert error <= 1e-2 * expected.float().norm()


@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("config_kind", [None, *UNLAUNCHABLE_CONFIGS])
def test_muse_spark_decode_moe_matches_the_per_route_path(
    tmp_path, monkeypatch: pytest.MonkeyPatch, config_kind: str | None
) -> None:
    """All-reduced and token-sharded (reduce-scattered) MoE outputs of the decode
    MoE equal the per-route path's, also when AITER offers it stages it cannot
    launch."""
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("the decode MoE runs on gfx950")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    (tmp_path / "config.json").write_text(json.dumps(_checkpoint_config(TEXT)))
    distributed_run(
        decode_moe_matches_the_per_route_path,
        2,
        str(tmp_path),
        [1, 8, 37, 512, 513, 2048] if config_kind is None else [8, 513],
        config_kind,
    )


def prefill_moe_prequant_matches_the_per_route_path(
    env: dict[str, str], world_size: int, checkpoint: str
) -> None:
    set_env_vars_and_device(env)
    from vllm.config import set_current_vllm_config
    from vllm.distributed.parallel_state import ensure_model_parallel_initialized
    from vllm.forward_context import set_forward_context
    from vllm.models.muse_spark.amd import model as amd_model
    from vllm.models.muse_spark.amd import ulysses_sp as usp
    from vllm.models.muse_spark.amd.muse_moe_runner import MuseSparkAiterMxfp4Experts
    from vllm.v1.worker.workspace import init_workspace_manager

    config = _vllm_config(checkpoint, world_size)
    with set_current_vllm_config(config):
        ensure_model_parallel_initialized(world_size, 1)
        init_workspace_manager(torch.device("cuda", int(env["LOCAL_RANK"])))
        moe = _moe_layer(config)
    experts_cls = moe.experts.routed_experts.quant_method.experts_cls
    assert issubclass(experts_cls, MuseSparkAiterMxfp4Experts)

    # Count the steps that hand the experts MXFP4 rows quantized once a token.
    prequant_rows: list[int] = []
    attach = usp.attach_prequant
    usp.attach_prequant = lambda x, *a: (
        prequant_rows.append(x.shape[0]) or attach(x, *a)
    )
    min_routes = amd_model._PREQUANT_MIN_ROUTES

    def run(x, shard=None, prequant=True):
        # Without prequant, an unsharded step takes the per-route norm it replaces.
        amd_model._PREQUANT_MIN_ROUTES = min_routes if prequant else 1 << 62
        prequant_rows.clear()
        with set_forward_context(None, config):
            return moe(x, shard), list(prequant_rows)

    generator = torch.Generator(device="cuda").manual_seed(0)
    results = []
    with torch.inference_mode():
        # 4096 tokens x top-8 = min_routes keep the per-route norm; one more does not.
        for num_tokens in (4096, 4097):
            x = torch.randn(
                num_tokens, TEXT["hidden_size"], device="cuda", generator=generator
            ).to(torch.bfloat16)
            expected, _ = run(x, prequant=False)
            output, rows = run(x)
            once = [num_tokens] if num_tokens * moe.top_k > min_routes else []
            results.append((output, expected, rows, once, True))
            shard = amd_model.TokenShard(num_tokens)
            output, rows = run(shard.local(x), shard)
            results.append((output, shard.local(expected), rows, [num_tokens], False))
    # After the collectives: a rank that fails does not leave the other waiting.
    # A sharded step routes its own rows (a router GEMM over fewer tokens) and
    # reduce-scatters, so it only matches the unsharded reference closely.
    for output, expected, rows, expected_rows, exact in results:
        assert rows == expected_rows
        if exact:
            assert torch.equal(output, expected)
        else:
            error = (output.float() - expected.float()).norm()
            assert error <= 1e-2 * expected.float().norm()


@multi_gpu_test(num_gpus=2)
def test_muse_spark_prefill_moe_prequant_matches_the_per_route_path(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unsharded steps over 32768 routes quantize the MXFP4 MoE input once a token
    and give the bits of the per-route norm and quantization; token-sharded steps
    take the same path."""
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("the AITER MXFP4 experts run on gfx950")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    (tmp_path / "config.json").write_text(json.dumps(_checkpoint_config(TEXT)))
    distributed_run(prefill_moe_prequant_matches_the_per_route_path, 2, str(tmp_path))
