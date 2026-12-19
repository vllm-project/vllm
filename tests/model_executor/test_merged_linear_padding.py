# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Padding rows of a `MergedColumnParallelLinear(padding_size=...)` under
quantization: every parameter with one row per output row gets zero padding
rows (no init sentinel left for `process_weights_after_loading`), a per-shard
scale gets no extra value from the padding pseudo-shard, and the first
`sum(output_sizes)` output rows equal the same layer built without padding.

CPU only: the quantized cases compare the dequantized weights after
`process_weights_after_loading`, not a quantized GEMM.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

ROWS = (256, 4)  # the HC down + inject shards of Qwen4Exp's GatedResidual
HIDDEN = 128
PAD = (-sum(ROWS)) % 16  # 12, as GatedResidual pads


def _config(key, group_size=None):
    from vllm.model_executor.layers.linear import (
        LinearMethodBase,
        register_weight_loader_v2_supported_method,
    )
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizationConfig,
    )
    from vllm.model_executor.layers.quantization.modelopt import (
        SCHEME_FOR,
        WEIGHT,
        CkptCtx,
        Shapes,
    )

    scheme = SCHEME_FOR[key]
    ctx = CkptCtx(group_size=group_size)

    @register_weight_loader_v2_supported_method
    class _WeightOnly(LinearMethodBase):
        def create_weights(
            self,
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra,
        ):
            layer.logical_widths = output_partition_sizes
            shapes = Shapes(
                output_partition_sizes, input_size_per_partition, params_dtype
            )
            scheme.create_weights(layer, WEIGHT, ctx, shapes, extra["weight_loader"])

        def process_weights_after_loading(self, layer):
            scheme.process(layer, WEIGHT)

        def apply(self, layer, x, bias=None):
            raise NotImplementedError

    class _Config(QuantizationConfig):
        def get_name(self):
            return "padding_test"

        def get_supported_act_dtypes(self):
            return [torch.bfloat16]

        @classmethod
        def get_min_capability(cls):
            return 0

        @staticmethod
        def get_config_filenames():
            return []

        @classmethod
        def from_config(cls, config):
            return cls()

        def get_quant_method(self, layer, prefix):
            return _WeightOnly()

    return _Config()


def _merged(quant_config, padding_size):
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear

    return MergedColumnParallelLinear(
        HIDDEN,
        list(ROWS),
        padding_size=padding_size,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=quant_config,
        prefix="layers.0.attn_hyper_connection.input_mix_weight_down_block_inject",
        return_bias=False,
        disable_tp=True,
    )


def _load(linear, shards):
    for shard_id, tensors in enumerate(shards):
        for name, tensor in tensors.items():
            tensor = tensor.clone()
            tensor.shard_id = shard_id
            set(linear.load_weights([(name, tensor)]))
    assert linear.pop_missing_shards() == []


def _fp8_channel_shards():
    torch.manual_seed(0)
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    shards = []
    for rows in ROWS:
        w = torch.randn(rows, HIDDEN)
        scale = w.abs().amax(dim=1) / fp8_max
        q = (w / scale[:, None]).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
        shards.append({"weight": q, "weight_scale": scale})
    return shards


def _fp8_dequant(linear):
    # KFp8StaticChannel.process leaves weight as (K, N) and weight_scale (N,).
    return linear.weight.t().float() * linear.weight_scale.float().view(-1)[:, None]


def test_bf16_padding_rows_forward(dist_init) -> None:
    """Unquantized: the padded layer's first rows equal the unpadded layer's
    output, the padding rows are zero."""
    torch.manual_seed(0)
    shards = [{"weight": torch.randn(rows, HIDDEN).bfloat16()} for rows in ROWS]
    padded, ref = _merged(None, PAD), _merged(None, 0)
    _load(padded, shards)
    _load(ref, shards)
    assert not padded.weight[sum(ROWS) :].any()
    for layer in (padded, ref):
        layer.quant_method.process_weights_after_loading(layer)
    x = torch.randn(7, HIDDEN).bfloat16()
    out = padded(x)
    assert out.shape[-1] == sum(ROWS) + PAD
    torch.testing.assert_close(out[:, : sum(ROWS)], ref(x), atol=0, rtol=0)
    assert not out[:, sum(ROWS) :].any()


def test_fp8_channel_padding_rows_load(dist_init) -> None:
    """FP8 per-channel weight (the FP8 HC checkpoints of #72110): the padding
    rows of the channel scale are zero after the load, not the
    FP8_SCALE_SENTINEL they are created with, and the dequantized weight equals
    the unpadded layer's row for row."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        FP8_SCALE_SENTINEL,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8StaticChannelSym,
    )

    shards = _fp8_channel_shards()
    padded = _merged(_config(kFp8StaticChannelSym), PAD)
    ref = _merged(_config(kFp8StaticChannelSym), 0)
    assert padded.weight_scale.shape[0] == sum(ROWS) + PAD
    assert (padded.weight_scale[-PAD:] != FP8_SCALE_SENTINEL).all()

    _load(padded, shards)
    _load(ref, shards)
    assert not padded.weight_scale[sum(ROWS) :].any()
    assert not padded.weight.float()[sum(ROWS) :].any()

    padded.quant_method.process_weights_after_loading(padded)
    ref.quant_method.process_weights_after_loading(ref)
    w_pad, w_ref = _fp8_dequant(padded), _fp8_dequant(ref)
    torch.testing.assert_close(w_pad[: sum(ROWS)], w_ref, atol=0, rtol=0)
    assert not w_pad[sum(ROWS) :].any()
    x = torch.randn(5, HIDDEN)
    out = F.linear(x, w_pad)
    torch.testing.assert_close(out[:, : sum(ROWS)], F.linear(x, w_ref))
    assert not out[:, sum(ROWS) :].any()


def test_int8_group_padding_rows_load(dist_init) -> None:
    """INT8_PB_WO (another weight-only scheme with a NaN-initialised group
    scale): the padding rows are zero and process() passes."""
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kInt8Static,
    )

    group = 32
    torch.manual_seed(0)
    shards = [
        {
            "weight": torch.randint(-127, 128, (rows, HIDDEN), dtype=torch.int8),
            "weight_scale": torch.rand(rows, HIDDEN // group).half() + 0.01,
        }
        for rows in ROWS
    ]
    padded = _merged(_config(kInt8Static, group_size=group), PAD)
    ref = _merged(_config(kInt8Static, group_size=group), 0)
    _load(padded, shards)
    _load(ref, shards)
    assert not torch.isnan(padded.weight_scale.float()).any()
    assert not padded.weight_scale[sum(ROWS) :].any()
    padded.quant_method.process_weights_after_loading(padded)  # raised before
    torch.testing.assert_close(
        padded.weight_scale[: sum(ROWS)], ref.weight_scale, atol=0, rtol=0
    )
    torch.testing.assert_close(padded.weight[: sum(ROWS)], ref.weight, atol=0, rtol=0)


def _nvfp4_shards(global_scales):
    torch.manual_seed(0)
    return [
        {
            "weight": torch.randint(0, 256, (rows, HIDDEN // 2), dtype=torch.uint8),
            "weight_scale": torch.full((rows, HIDDEN // 16), 1.0).to(
                torch.float8_e4m3fn
            ),
            "weight_scale_2": torch.tensor(gs),
        }
        for rows, gs in zip(ROWS, global_scales)
    ]


def test_nvfp4_padding_slot_follows_loaded_shards(dist_init) -> None:
    """NVFP4 per-shard global scale: the padding slot is a copy of the last
    loaded shard's scale, so max() is the checkpoint's max."""
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kNvfp4Static,
    )

    padded = _merged(_config(kNvfp4Static, group_size=16), PAD)
    _load(padded, _nvfp4_shards((7.0e-4, 5.0e-4)))
    assert padded.weight_scale_2.tolist() == pytest.approx([7.0e-4, 5.0e-4, 5.0e-4])
    assert not padded.weight_scale.float()[sum(ROWS) :].any()
    padded.quant_method.process_weights_after_loading(padded)
    torch.testing.assert_close(padded.weight_global_scale, torch.tensor(7.0e-4))


def test_nvfp4_padding_slot_follows_a_direct_reload(dist_init, monkeypatch) -> None:
    """`VLLM_RELOAD_MODE=direct` does not zero-fill the per-shard global scale,
    so its padding slot must be mirrored again: through `load_weights` and
    through a load plan, where the mirror's read makes the name a fallback."""
    from vllm.distributed.weight_transfer.base import ParamMeta
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kNvfp4Static,
    )
    from vllm.model_executor.model_loader.reload import (
        finish_reload,
        lifecycle,
        load_planned,
        plan_loads,
        start_reload,
    )

    monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
    monkeypatch.setattr(lifecycle, "_weight_update_active", False)
    from vllm.model_executor.model_loader.utils import process_weights_after_loading

    config = SimpleNamespace(
        word_embeddings_untied_by_checkpoint=False, quantization=None, dtype=None
    )

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.hc = _merged(_config(kNvfp4Static, group_size=16), PAD)

        def load_weights(self, weights):
            for name, tensor in weights:
                _, shard, local = name.split(".")
                param = getattr(self.hc, local)
                param.weight_loader(param, tensor, int(shard))
            return {f"hc.{name.split('.')[-1]}" for name, _ in weights}

    def checkpoint(scales):
        return {
            f"hc.{k}.{name}": tensor
            for k, shard in enumerate(_nvfp4_shards(scales))
            for name, tensor in shard.items()
        }

    old, new = checkpoint((7.0e-4, 5.0e-4)), checkpoint((3.0e-4, 9.0e-4))
    model = _Model()
    model.load_weights(old.items())
    process_weights_after_loading(model, config, torch.device("cpu"))
    start_reload(model)
    model.load_weights(new.items())
    finish_reload(model, config, torch.device("cpu"))
    assert model.hc.weight_scale_2.tolist() == pytest.approx([3.0e-4, 9.0e-4, 9.0e-4])

    start_reload(model)
    plan = plan_loads(model, [ParamMeta(n, t.dtype, t.shape) for n, t in old.items()])
    assert plan.get_dest("hc.1.weight_scale_2") is None
    load_planned(model, plan, old.items())
    finish_reload(model, config, torch.device("cpu"))
    assert model.hc.weight_scale_2.tolist() == pytest.approx([7.0e-4, 5.0e-4, 5.0e-4])
    torch.testing.assert_close(model.hc.weight_global_scale, torch.tensor(7.0e-4))


def test_nvfp4_fused_on_disk_fills_the_padding_slot(dist_init) -> None:
    """A checkpoint that stores the merged layer fused (no shard id): one
    global scale fills every slot, the padding slot included."""
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kNvfp4Static,
    )

    fused = {
        name: torch.cat([s[name] for s in _nvfp4_shards((6.8e-4, 6.8e-4))])
        for name in ("weight", "weight_scale")
    }
    fused["weight_scale_2"] = torch.tensor(6.8e-4)
    padded = _merged(_config(kNvfp4Static, group_size=16), PAD)
    for name, tensor in fused.items():
        set(padded.load_weights([(name, tensor)]))
    assert padded.pop_missing_shards() == []
    assert (padded.weight_scale_2 == torch.tensor(6.8e-4)).all()
    assert not torch.isnan(padded.weight_scale.float()).any()
    assert not padded.weight_scale.float()[sum(ROWS) :].any()
    padded.quant_method.process_weights_after_loading(padded)
    torch.testing.assert_close(padded.weight_global_scale, torch.tensor(6.8e-4))


TP2_CASES = ("bf16", "fp8_channel", "int8_group", "nvfp4_sharded", "nvfp4_fused")


def _tp2_case(case):
    """Global checkpoint shards and the quant config of one TP2 case."""
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8StaticChannelSym,
        kInt8Static,
        kNvfp4Static,
    )

    torch.manual_seed(0)
    if case == "bf16":
        return [{"weight": torch.randn(rows, HIDDEN).bfloat16()} for rows in ROWS], None
    if case == "fp8_channel":
        return _fp8_channel_shards(), _config(kFp8StaticChannelSym)
    if case == "int8_group":
        shards = [
            {
                "weight": torch.randint(-127, 128, (rows, HIDDEN), dtype=torch.int8),
                "weight_scale": torch.rand(rows, HIDDEN // 32).half() + 0.01,
            }
            for rows in ROWS
        ]
        return shards, _config(kInt8Static, group_size=32)
    scales = (7.0e-4, 5.0e-4) if case == "nvfp4_sharded" else (6.8e-4, 6.8e-4)
    return _nvfp4_shards(scales), _config(kNvfp4Static, group_size=16)


def _tp2_worker(rank: int, world_size: int, port: int, case: str) -> None:
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear

    def merged(quant_config, padding_size):
        return MergedColumnParallelLinear(
            HIDDEN,
            list(ROWS),
            padding_size=padding_size,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=quant_config,
            prefix="layers.0.attn_hyper_connection.input_mix_weight_down_block_inject",
            return_bias=False,
        )

    def local(shards, name):
        # This rank's rows of every logical shard, in output order.
        return torch.cat([s[name].chunk(world_size, dim=0)[rank] for s in shards])

    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=world_size,
            rank=rank,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            local_rank=rank,
            backend="gloo",
        )
        initialize_model_parallel(world_size, 1)
        try:
            shards, quant_config = _tp2_case(case)
            padded, ref = merged(quant_config, PAD), merged(quant_config, 0)
            rows = sum(ROWS) // world_size  # 130 loaded rows, then PAD padding rows
            assert padded.weight.shape[0] == rows + PAD
            if case == "nvfp4_fused":
                fused = {
                    name: torch.cat([s[name] for s in shards])
                    for name in ("weight", "weight_scale")
                }
                fused["weight_scale_2"] = torch.tensor(6.8e-4)
                for layer in (padded, ref):
                    for name, tensor in fused.items():
                        set(layer.load_weights([(name, tensor.clone())]))
                    assert layer.pop_missing_shards() == []
            else:
                _load(padded, shards)
                _load(ref, shards)

            torch.testing.assert_close(padded.weight[:rows], ref.weight, atol=0, rtol=0)
            assert not padded.weight.float()[rows:].any()
            if case != "int8_group":  # INT8 weights are stored repacked
                torch.testing.assert_close(
                    padded.weight[:rows], local(shards, "weight"), atol=0, rtol=0
                )
            if case != "bf16":
                scale = padded.weight_scale
                assert not torch.isnan(scale.float()).any()
                assert not scale.float()[rows:].any()
                torch.testing.assert_close(
                    scale[:rows].float(),
                    local(shards, "weight_scale").to(scale.dtype).float(),
                    atol=0,
                    rtol=0,
                )
            if case == "nvfp4_sharded":
                assert padded.weight_scale_2.tolist() == pytest.approx(
                    [7.0e-4, 5.0e-4, 5.0e-4]
                )
            if case == "nvfp4_fused":
                assert (padded.weight_scale_2 == torch.tensor(6.8e-4)).all()

            for layer in (padded, ref):
                layer.quant_method.process_weights_after_loading(layer)
            if case == "bf16":
                x = torch.randn(5, HIDDEN).bfloat16()
                out = padded(x)
                torch.testing.assert_close(out[:, :rows], ref(x), atol=0, rtol=0)
                assert not out[:, rows:].any()
            elif case == "fp8_channel":
                w_pad, w_ref = _fp8_dequant(padded), _fp8_dequant(ref)
                torch.testing.assert_close(w_pad[:rows], w_ref, atol=0, rtol=0)
                assert not w_pad[rows:].any()
            elif case.startswith("nvfp4"):
                expected = 7.0e-4 if case == "nvfp4_sharded" else 6.8e-4
                torch.testing.assert_close(
                    padded.weight_global_scale, torch.tensor(expected)
                )
        finally:
            cleanup_dist_env_and_memory()


@pytest.mark.parametrize("case", TP2_CASES)
def test_tp2_padding_rows_per_rank(case) -> None:
    """Two CPU ranks on Gloo: each rank loads its slice of every shard, and its
    PAD padding rows at the end get the same treatment as with TP1."""
    import torch.multiprocessing as mp

    from vllm.utils.network_utils import get_open_port

    mp.spawn(_tp2_worker, args=(2, get_open_port(), case), nprocs=2, join=True)
