# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DP-axis projections must restore the token owner's rows and head order."""

import copy
from tempfile import TemporaryDirectory

import pytest
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

from vllm.config import (
    CompilationConfig,
    CompilationMode,
    CUDAGraphMode,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    ParallelGroup,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    get_tp_group,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    KimiK3MergedQKVGateLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn import (
    _KimiGDNMergedColumnParallelLinear,
)
from vllm.model_executor.layers.projection_tp import (
    idle_projection_context,
    pad_projection_input,
    projection_token_counts,
)
from vllm.model_executor.layers.quantization.online.fp8 import _is_tp_sharded
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    create_fp8_scale_parameter,
    create_fp8_weight_parameter,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    amax_for_tp_weight_quant,
)
from vllm.model_executor.model_loader import ShardedStateLoader
from vllm.model_executor.models.deepseek_v2 import DeepseekV2MLP
from vllm.model_executor.models.qwen3_moe import Qwen3MoeMLP
from vllm.model_executor.parameter import BlockQuantScaleParameter
from vllm.models.deepseek_v4.common.grouped_wo_a import DeepseekV4GroupedWoA
from vllm.models.deepseek_v4.nvidia.ops.o_proj import (
    _pack_grouped_fp8,
    _unpack_grouped_fp8,
)
from vllm.models.glm5next.common.kda import _Glm5NextMergedColumnParallelLinear
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port

HIDDEN = 16
PREFIX = "model.layers.0"


def _weight(rows, cols, seed, device):
    # Use exactly representable inputs so any reordering is observable.
    values = torch.arange(rows * cols, device=device).reshape(rows, cols)
    return ((values * (seed + 1) + seed) % 17 - 8).float() / 16


def _load(layer, weight, *shard):
    layer.weight.weight_loader(layer.weight, weight, *shard)


def _check_block_projections(attn, qkv_size, gate_size, device):
    """Dequantize actual block parameters without requiring an FP8 kernel."""
    block = [16, 8]
    qkv = [16 * qkv_size] * 3
    glm = _Glm5NextMergedColumnParallelLinear(
        HIDDEN,
        qkv + [8, 16, 16],
        replicated_shard_ids=(4, 5),
        tp_size=1,
        bias=True,
        prefix=f"{attn}.in_proj_qkvbfg_a",
    )
    kimi = _KimiGDNMergedColumnParallelLinear(
        HIDDEN,
        qkv + [16 * gate_size, 16, 8],
        replicated_shard_id=4,
        tp_size=1,
        bias=True,
        prefix=f"{attn}.in_proj_qkvgfab",
    )

    def dequantize(w, s):
        scales = s.repeat_interleave(block[0], 0).repeat_interleave(block[1], 1)
        return w.float() * scales[: w.shape[0]]

    for layer in (glm, kimi):
        layout = layer.dp_layout
        if layout is None:
            continue
        layer.weight_block_size = block
        shape = layer.weight.shape
        weight = create_fp8_weight_parameter(*shape, layer.weight_loader_v2)
        scale = create_fp8_scale_parameter(
            BlockQuantScaleParameter,
            layer.output_partition_sizes,
            HIDDEN,
            block,
            layer.weight_loader_v2,
        )
        layer.weight = weight
        layer.register_parameter("weight_scale_inv", scale)
        layer.update_param_tp_status()
        layer._configure_dp_block_scales(scale)
        widths = layout.widths
        weights = [
            _weight(w, HIDDEN, i, device).to(weight.dtype) for i, w in enumerate(widths)
        ]
        biases = [_weight(w, 1, i + 2, device).flatten() for i, w in enumerate(widths)]
        scales = [
            torch.arange(2 * ((w + 15) // 16), device=device).reshape(-1, 2).float()
            + i * 10
            + 1
            for i, w in enumerate(widths)
        ]
        ref = torch.cat([dequantize(w, s) for w, s in zip(weights, scales)])
        # The physical shard moves the short GLM beta behind f_a and g_a.
        # Exercise full and non-zero-start tuple loaders, including bias.
        for loader in (layer.weight_loader, layer.weight_loader_v2):
            weight.zero_()
            layer.bias.zero_()
            scale.zero_()
            loader(weight, torch.cat(weights))
            layer.weight_loader(layer.bias, torch.cat(biases))
            for start, stop in ((0, 4), (4, 6)):
                loader(scale, torch.cat(scales[start:stop]), tuple(range(start, stop)))
            x = _weight(3, HIDDEN, layout.group.rank_in_group + 1, device)
            full = layout.group.all_gather(x, dim=0)
            packed = F.linear(full, dequantize(weight, scale), layer.bias)
            actual = layout.restore(packed, len(x))
            torch.testing.assert_close(
                actual, F.linear(x, ref, torch.cat(biases)), rtol=0, atol=0
            )
            if layer is glm:
                with pytest.raises(ValueError, match="scales separately"):
                    loader(scale, torch.cat(scales))
        assert layer.weight.shape == shape
        with pytest.raises(ValueError, match="cannot split quantization blocks"):
            layout.align_block_scales(32)


def _check_deepseek_shared_expert(config):
    """Three FP8 blocks need two blocks per shard with shared TP=2, model TP=1."""
    from transformers import LlamaConfig

    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from vllm.model_executor.layers.quantization.online.requantization import (
        skip_checkpoint_backend_selection,
    )
    from vllm.models.deepseek_v4.nvidia import model as dsv4

    config = copy.copy(config)
    with TemporaryDirectory() as path:
        LlamaConfig(architectures=["LlamaForCausalLM"]).save_pretrained(path)
        config.model_config = ModelConfig(
            model=path, dtype="bfloat16", skip_tokenizer_init=True
        )
    with set_current_vllm_config(config), skip_checkpoint_backend_selection():
        mlp = dsv4.DeepseekV4MLP(
            128,
            384,
            "silu",
            quant_config=Fp8Config(weight_block_size=[128, 128]),
            prefix=f"{PREFIX}.ffn.shared_experts",
        )
    down = mlp.down_proj
    assert down.weight.shape == (128, 256)
    assert mlp.gate_up_proj.weight.shape == (512, 128)
    for name, cols in (("weight", 384), ("weight_scale_inv", 3)):
        param = getattr(down, name)
        src = _weight(param.shape[0], cols, 1, param.device).to(param.dtype)
        key = f".down_proj.{name}"
        padded = dsv4.pad_shared_expert_weight(
            down.quant_config, key, src, tp_size=down.tp_size
        )
        # A draft keeps its own TP=1 even with a sharded target in this process.
        assert dsv4.pad_shared_expert_weight(down.quant_config, key, src) is src
        param.weight_loader(param, padded)
        expected = F.pad(src.float(), (0, cols // 3)).chunk(2, 1)[down.tp_rank]
        assert torch.equal(param.float(), expected)

        gate_up = getattr(mlp.gate_up_proj, name)
        for shard, key in enumerate(("w1", "w3")):
            padded = dsv4.pad_shared_expert_weight(
                down.quant_config, f".{key}.{name}", src.T, tp_size=down.tp_size
            )
            gate_up.weight_loader(gate_up, padded, shard)
        assert torch.equal(gate_up.float(), expected.T.repeat(2, 1))


def _worker(rank, dp, qkv_size, gate_size, port):
    device = current_platform.device_type or "cpu"
    backend = current_platform.dist_backend or "gloo"
    if device != "cpu":
        torch.accelerator.set_device_index(rank)
    sizes = {
        ParallelGroup.O_PROJ: 2,
        ParallelGroup.MLP: dp,
        ParallelGroup.SHARED_EXPERT: 2,
        ParallelGroup.QKV_IPROJ: qkv_size,
        ParallelGroup.G_PROJ: gate_size,
    }
    config = VllmConfig(
        device_config=DeviceConfig(device=device),
        parallel_config=ParallelConfig(
            data_parallel_size=dp,
            data_parallel_rank=rank,
            distributed_executor_backend="mp",
            enable_expert_parallel=True,
            tensor_parallel_group_sizes=sizes,
        ),
        scheduler_config=SchedulerConfig(
            max_model_len=64,
            is_encoder_decoder=False,
            max_num_batched_tokens=64,
            max_num_seqs=8,
        ),
        compilation_config=CompilationConfig(
            mode=CompilationMode.NONE, custom_ops=["none"]
        ),
    )
    init_distributed_environment(
        world_size=dp,
        rank=rank,
        local_rank=rank,
        backend=backend,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
    )
    with set_current_vllm_config(config), torch.device(device), torch.inference_mode():
        initialize_model_parallel(backend=backend)
        _check_deepseek_shared_expert(config)
        _check_layers(rank, dp, qkv_size, gate_size, device, config)
    cleanup_dist_env_and_memory()


def _check_layers(rank, dp, qkv_size, gate_size, device, config):
    attn = f"{PREFIX}.self_attn"
    _check_block_projections(attn, qkv_size, gate_size, device)
    dense = DeepseekV2MLP(HIDDEN, 32, "silu", prefix=f"{PREFIX}.mlp")
    expert_gate = ReplicatedLinear(HIDDEN, 1, bias=False)
    gate_weight = _weight(1, HIDDEN, 5, device)
    _load(expert_gate, gate_weight)
    shared = Qwen3MoeMLP(
        HIDDEN,
        32,
        "silu",
        reduce_results=False,
        expert_gate=expert_gate,
        prefix=f"{PREFIX}.mlp.shared_expert",
    )
    gate, up = (_weight(32, HIDDEN, i, device) for i in (1, 2))
    down = _weight(HIDDEN, 32, 3, device)
    for mlp, size in ((dense, dp), (shared, 2)):
        assert mlp.gate_up_proj.weight.shape == (64 // size, HIDDEN)
        assert mlp.down_proj.weight.shape == (HIDDEN, 32 // size)
        _load(mlp.gate_up_proj, gate, 0)
        _load(mlp.gate_up_proj, up, 1)
        _load(mlp.down_proj, down)

    output = RowParallelLinear(HIDDEN, 24, bias=False, prefix=f"{attn}.o_proj")
    gdn = RowParallelLinear(
        HIDDEN, 24, bias=False, prefix=f"{PREFIX}.linear_attn.out_proj"
    )
    gate_proj = ColumnParallelLinear(HIDDEN, 24, bias=False, prefix=f"{attn}.g_proj")
    assert output.weight.shape == (24, HIDDEN // 2)
    assert gate_proj.weight.shape == (24 // gate_size, HIDDEN)
    weight = _weight(24, HIDDEN, 4, device)
    _load(output, weight)
    with TemporaryDirectory() as path, pytest.raises(ValueError, match="per-layer TP"):
        ShardedStateLoader.save_model(output, path)
    duplicate = RowParallelLinear(HIDDEN, 24, bias=False, prefix=f"{attn}.o_proj")
    _load(duplicate, -weight)
    # Models with the same checkpoint paths must resolve their own weights
    # under compilation and after an in-place reload.
    _load(output, 2 * weight)
    _load(gdn, weight)
    _load(gate_proj, weight)

    wo_a = DeepseekV4GroupedWoA(
        4,
        HIDDEN,
        n_groups=4,
        bias=False,
        return_bias=False,
        params_dtype=torch.bfloat16,
        prefix=f"{PREFIX}.attn.wo_a",
    )
    wo_b = RowParallelLinear(
        HIDDEN,
        HIDDEN,
        bias=False,
        return_bias=False,
        params_dtype=torch.bfloat16,
        prefix=f"{PREFIX}.attn.wo_b",
    )
    a = torch.eye(4, dtype=torch.bfloat16, device=device).repeat(4, 1)
    b = torch.eye(HIDDEN, dtype=torch.bfloat16, device=device).roll(5, dims=0)
    _load(wo_a, a)
    _load(wo_b, b)
    grouped = wo_a.bind_dp_projection(wo_b)
    assert wo_a.n_local_groups == 2 and wo_b.weight.shape[1] == HIDDEN // 2

    kimi = _KimiGDNMergedColumnParallelLinear(
        HIDDEN,
        [16, 16, 16, 16, 4, 4],
        replicated_shard_id=4,
        tp_size=1,
        padding_size=8,
        bias=False,
        prefix=f"{attn}.in_proj_qkvgfab",
    )
    glm = _Glm5NextMergedColumnParallelLinear(
        HIDDEN,
        [16, 16, 16, 4, 4, 4],
        replicated_shard_ids=(4, 5),
        tp_size=1,
        bias=False,
        prefix=f"{attn}.in_proj_qkvbfg_a",
    )
    low_rank = _KimiGDNMergedColumnParallelLinear(
        HIDDEN,
        [16, 16, 16, 4, 4],
        replicated_shard_id=4,
        tp_size=1,
        bias=False,
        prefix="model.layers.1.self_attn.in_proj_qkvgfab",
    )
    gate_b = ColumnParallelLinear(HIDDEN, 24, bias=False, prefix=f"{attn}.g_b_proj")
    _load(gate_b, weight)
    mla = KimiK3MergedQKVGateLinear(
        HIDDEN, 8, 4, 4, 4, 4, prefix=f"{attn}.fused_qkv_a_g_proj"
    )
    packed = []
    for layer, widths, pad in (
        (kimi, [16, 16, 16, 16, 4, 4], 8),
        (glm, [16, 16, 16, 4, 4, 4], 0),
        (low_rank, [16, 16, 16, 4, 4], 0),
        (mla, [8, 8, 16], 0),
    ):
        params = [_weight(w, HIDDEN, i, device) for i, w in enumerate(widths)]
        for i, w in enumerate(params):
            _load(layer, w, i)
        assert not layer.pop_missing_shards()
        if layer.dp_layout is not None:
            # Checkpoints can store fused QKV separately from the following
            # gate and replicated columns. The latter tuple starts above zero.
            expected = layer.weight.clone()
            split = 3 if len(widths) > 3 else 2
            for loader in (layer.weight_loader, layer.weight_loader_v2):
                layer.weight.zero_()
                for start, end in ((0, split), (split, len(widths))):
                    loader(
                        layer.weight,
                        torch.cat(params[start:end]),
                        tuple(range(start, end)),
                    )
                assert not layer.pop_missing_shards()
                torch.testing.assert_close(layer.weight, expected, atol=0, rtol=0)
        packed.append((layer, F.pad(torch.cat(params), (0, 0, 0, pad))))
    assert glm.weight.shape[0] == 52 // qkv_size + 8
    assert mla.weight.shape[0] == 16 + 16 // gate_size

    # Online FP8 and NVFP4 scales must use the weight's group, not model TP=1.
    for layer, size in (
        (output, 2),
        (wo_a, 2),
        (wo_b, 2),
        (dense.gate_up_proj, dp),
        (shared.down_proj, 2),
        (gate_proj, gate_size),
        (kimi, max(qkv_size, gate_size)),
    ):
        amax = torch.tensor([rank + 1.0], device=device)
        scale = amax_for_tp_weight_quant(
            amax, _is_tp_sharded(layer), group=getattr(layer, "parallel_group", None)
        )
        assert scale.item() == (rank // size + 1) * size

    if current_platform.is_cpu():
        for module in (
            dense,
            shared,
            output,
            duplicate,
            gdn,
            wo_b,
            gate_proj,
            gate_b,
            kimi,
            glm,
            low_rank,
            mla,
        ):
            for child in module.modules():
                if hasattr(child, "quant_method"):
                    child.quant_method.process_weights_after_loading(child)

    # Runtime configuration copies must not retain projection weights.
    config = copy.deepcopy(config)

    @torch.compile(backend="eager", dynamic=True, fullgraph=True)
    def compiled(x):
        return output(x)[0], duplicate(x)[0], dense(x), kimi(x)[0]

    for counts in ([1, 3, 6, 2], [0, 0, 3, 0], [4, 4, 4, 4], [5, 2, 0, 3]):
        lengths = torch.tensor(counts[:dp], dtype=torch.int32, device="cpu")
        n = counts[rank]
        x = _weight(n, HIDDEN, rank + 7, device)
        with set_forward_context(
            None, config, num_tokens=n, num_tokens_across_dp=lengths
        ):
            group = get_tp_group(ParallelGroup.O_PROJ)
            start = rank // 2 * 2
            assert projection_token_counts(group) == (
                n,
                max(1, *counts[start : start + 2]),
            )
            ref = F.linear(x, weight)
            torch.testing.assert_close(output(x)[0], 2 * ref, atol=0, rtol=0)
            torch.testing.assert_close(gdn(x)[0], ref, atol=0, rtol=0)
            torch.testing.assert_close(
                grouped.project(x.bfloat16()),
                x.bfloat16().roll(5, dims=1),
                atol=0,
                rtol=0,
            )
            torch.testing.assert_close(gate_proj(x)[0], ref, atol=0, rtol=0)
            torch.testing.assert_close(gate_b(x)[0], ref, atol=0, rtol=0)
            ref_mlp = F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)
            torch.testing.assert_close(dense(x), ref_mlp)
            ref_shared = torch.sigmoid(F.linear(x, gate_weight)) * ref_mlp
            torch.testing.assert_close(shared(x), ref_shared)
            for layer, weights in packed:
                torch.testing.assert_close(
                    layer(x)[0], F.linear(x, weights), atol=0, rtol=0
                )
            if dp == 2:
                torch.testing.assert_close(
                    compiled(x),
                    (2 * ref, -ref, ref_mlp, F.linear(x, packed[0][1])),
                )
    # A dummy rank still owns one physical row. Its uninitialized value must
    # not enter either the gather or the all-to-all, or change the return size.
    assert config.parallel_config.has_cross_dp_tp
    idle = rank % 2 == 0
    lengths = torch.tensor([1, 2] * (dp // 2), dtype=torch.int32, device="cpu")
    n = 1 if idle else 2
    x = _weight(n, HIDDEN, rank + 1, device)
    dummy = torch.full_like(x, torch.nan) if idle else x
    ref = F.linear(torch.zeros_like(x) if idle else x, weight)
    with set_forward_context(None, config, num_tokens=n, num_tokens_across_dp=lengths):
        with idle_projection_context(idle):
            padded = pad_projection_input(dummy, group)
            if idle:
                torch.testing.assert_close(padded, x.new_zeros((2, HIDDEN)))
            else:
                assert padded is x
            torch.testing.assert_close(output(dummy)[0], 2 * ref, atol=0, rtol=0)
            torch.testing.assert_close(gate_proj(dummy)[0], ref, atol=0, rtol=0)
        torch.testing.assert_close(output(x)[0], 2 * F.linear(x, weight))

    lengths = torch.full((dp,), 4, dtype=torch.int32, device="cpu")
    x = _weight(4, HIDDEN, rank + 1, device)
    with set_forward_context(
        None,
        config,
        num_tokens=4,
        num_tokens_across_dp=lengths,
        cudagraph_runtime_mode=CUDAGraphMode.FULL,
    ):
        with idle_projection_context(True):
            assert projection_token_counts(group) is None
            assert pad_projection_input(x, group) is x
        torch.testing.assert_close(
            output(x)[0], 2 * F.linear(x, weight), atol=0, rtol=0
        )


@pytest.mark.parametrize("dp,qkv_size,gate_size", [(2, 2, 2), (4, 4, 2)])
def test_projection_tp(dp, qkv_size, gate_size):
    if current_platform.get_native_projection_tp_groups():
        pytest.skip("The platform supplies its own projection layers.")
    if current_platform.device_type not in ("cpu", "") and (
        torch.accelerator.device_count() < dp
    ):
        pytest.skip(f"Requires {dp} accelerator devices")
    mp.spawn(_worker, args=(dp, qkv_size, gate_size, get_open_port()), nprocs=dp)


@pytest.mark.parametrize("dtype", [torch.int32, torch.float32])
def test_grouped_output_fp8_layout(dtype):
    """Pack FP8 and its scales together and restore DeepGEMM's physical layout."""
    data = torch.arange(2 * 7 * 128, dtype=torch.uint8).view(2, 7, 128)
    values = data.view(torch.float8_e4m3fn).transpose(0, 1)
    scales = torch.arange(2 * 8 * 7, dtype=dtype).view(2, 8, 7).permute(2, 0, 1)
    packed = _pack_grouped_fp8(values, scales)
    result, result_scales = _unpack_grouped_fp8(packed, 2, 128, dtype == torch.int32)
    assert result.stride() == values.stride()
    assert result_scales.stride() == (1, 64, 8)
    assert torch.equal(result.view(torch.uint8), values.view(torch.uint8))
    assert torch.equal(result_scales, scales)


def test_projection_config_rejects_absent_layers(tmp_path):
    """A switch for a missing layer must not silently do nothing."""
    from transformers import Qwen3MoeConfig

    if current_platform.get_native_projection_tp_groups():
        pytest.skip("The platform supplies its own projection validator.")
    Qwen3MoeConfig(
        architectures=["Qwen3MoeForCausalLM"], mlp_only_layers=[], decoder_sparse_step=1
    ).save_pretrained(tmp_path)
    model = ModelConfig(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        max_model_len=128,
        dtype="bfloat16",
        enforce_eager=True,
    )
    for group in (
        ParallelGroup.MLP,
        ParallelGroup.SHARED_EXPERT,
        ParallelGroup.QKV_IPROJ,
        ParallelGroup.G_PROJ,
    ):
        with pytest.raises(ValueError, match=rf"tp\.{group}"):
            VllmConfig(
                model_config=model,
                device_config=DeviceConfig(
                    device=current_platform.device_type or "cpu"
                ),
                parallel_config=ParallelConfig(
                    data_parallel_size=2,
                    distributed_executor_backend="mp",
                    tensor_parallel_group_sizes={group: 2},
                ),
            )
