# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark ROCm Ulysses prefill: option parsing, the all-to-all layouts on a
`TokenShard` (gloo, CPU) and, on gfx950 at TEP2, a random-weight model against
the token-sharded stream without Ulysses."""

import json
import time
import zlib
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.config import (
    CUDAGraphMode,
    DeviceConfig,
    LoRAConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.distributed import get_tp_group, parallel_state
from vllm.models.muse_spark.amd import ulysses_sp as usp
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port

from ..utils import multi_gpu_marks, multi_gpu_test
from .test_muse_spark_rocm_mono import CHECKPOINT_TEXT, TINY_TEXT, _checkpoint_config

if TYPE_CHECKING:
    from vllm import LLM

ON = {"ulysses_prefill": "full"}
OUTPUT_ONLY = {"ulysses_prefill": "output_only"}
MODES = [pytest.param(ON, id="qkv-o"), pytest.param(OUTPUT_ONLY, id="output-only")]
# TP sizes with a token count that is not a multiple of them (padded shards).
WORLDS = [(2, 8), (3, 11), (4, 13)]
HEAD_LAYOUTS = [(64, 3), (128, 2)]


def _config(additional_config: dict, max_num_batched_tokens: int = 8192) -> VllmConfig:
    return VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        parallel_config=ParallelConfig(
            tensor_parallel_size=4, distributed_executor_backend="mp"
        ),
        scheduler_config=SchedulerConfig(
            max_model_len=max_num_batched_tokens,
            max_num_batched_tokens=max_num_batched_tokens,
            is_encoder_decoder=False,
        ),
        additional_config=additional_config,
    )


def _all_steps_captured() -> VllmConfig:
    config = _config(ON)
    compilation = config.compilation_config
    compilation.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
    compilation.max_cudagraph_capture_size = 8192
    return config


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "options, match",
    [
        ({"ulysses_prefil": True}, "Unknown additional_config key"),
        ({"ulysses_prefill": True}, "must be one of 'off', 'full', 'output_only'"),
        ({"ulysses_prefill": "on"}, "must be one of"),
        ({"ulysses_prefill_output_only": True}, "Unknown additional_config key"),
    ],
)
def test_ulysses_prefill_rejects_invalid_options(options: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        usp.ulysses_prefill_enabled(_config(options), 1024)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "options, max_tokens, expected",
    [
        (ON, 8192, True),
        (ON, 2048, False),
        (OUTPUT_ONLY, 8192, False),
        ({}, 8192, False),
    ],
)
def test_ulysses_copy_engine_is_part_of_full_mode(
    options: dict, max_tokens: int, expected: bool, monkeypatch
) -> None:
    config = _config(options, max_tokens)
    assert usp.copy_engine_enabled(config, 1024) is expected
    # The test hook fails the copy-engine setup, so the copy engines are still tried.
    monkeypatch.setenv("VLLM_ROCM_MUSE_ULYSSES_FORCE_RCCL", "1")
    assert usp.copy_engine_enabled(config, 1024) is expected


@pytest.mark.cpu_test
def test_ulysses_prefill_refuses_lora() -> None:
    config = _config(ON)
    config.lora_config = LoRAConfig()
    with pytest.raises(ValueError, match="LoRA"):
        usp.ulysses_prefill_enabled(config, 1024)


def _layout_worker(rank: int, world_size: int, port: int, num_tokens: int) -> None:
    cols = 6
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size
    )
    # A real TP group, minus the device communicator so it runs on CPU.
    parallel_state._TP = parallel_state.GroupCoordinator(
        group_ranks=[list(range(world_size))],
        local_rank=0,
        torch_distributed_backend="gloo",
        use_device_communicator=False,
        group_name="tp",
    )
    from vllm.models.muse_spark.amd.model import TokenShard

    class _GlooTokenShard(TokenShard):
        """`TokenShard` whose gather runs on gloo (the custom op is GPU-only)."""

        def gather(self, x: torch.Tensor) -> torch.Tensor:
            out = x.new_empty((self.rows * self.world, *x.shape[1:]))
            dist.all_gather_into_tensor(
                out, x.contiguous(), group=get_tp_group().device_group
            )
            return out[: self.num_tokens]

    shard = _GlooTokenShard(num_tokens)
    shard_len = shard.rows
    padded_len = shard_len * world_size

    def global_tensor(seed: int, shape: tuple[int, ...]) -> torch.Tensor:
        gen = torch.Generator().manual_seed(seed)
        return torch.randn(shape, generator=gen).to(torch.bfloat16)

    # [rows, W*cols] token shards -> all tokens of this rank's columns.
    padded = torch.zeros(padded_len, world_size * cols, dtype=torch.bfloat16)
    padded[:num_tokens] = global_tensor(1, (num_tokens, world_size * cols))
    mine = shard.local(padded[:num_tokens]).contiguous()
    got = usp.a2a_tokens_to_heads(mine, cols, shard)
    assert torch.equal(got, padded[:num_tokens, rank * cols : (rank + 1) * cols])

    # [T, cols] of this rank's heads -> [rows, W*cols] of this rank's tokens.
    heads = [global_tensor(10 + r, (num_tokens, cols)) for r in range(world_size)]
    got = usp.a2a_heads_to_tokens(heads[rank], shard)
    ref = torch.zeros(padded_len, world_size * cols, dtype=torch.bfloat16)
    for r in range(world_size):
        ref[:num_tokens, r * cols : (r + 1) * cols] = heads[r]
    assert torch.equal(got, ref[rank * shard_len : (rank + 1) * shard_len])

    # Byte-typed gathers (the MXFP4 expert input) round-trip exactly.
    raw = torch.randint(0, 256, (shard_len, 16), dtype=torch.uint8)
    gathered = usp.gather_bytes(raw, shard)
    ref_bytes = [torch.empty_like(raw) for _ in range(world_size)]
    dist.all_gather(ref_bytes, raw, group=get_tp_group().device_group)
    assert torch.equal(gathered, torch.cat(ref_bytes)[:num_tokens])
    dist.destroy_process_group()


@pytest.mark.cpu_test
@pytest.mark.parametrize("world_size, num_tokens", WORLDS)
def test_token_shard_layouts_match_the_tp_layout(
    world_size: int, num_tokens: int
) -> None:
    """Both Ulysses all-to-all exchanges and the byte gather on a `TokenShard`,
    including a token count that is not a multiple of the TP size (padded shards)."""
    mp.spawn(
        _layout_worker,
        args=(world_size, get_open_port(), num_tokens),
        nprocs=world_size,
        join=True,
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize("tokens, k", [(1, 8), (5, 8), (7, 3)])
def test_expand_rows_repeats_each_row(tokens: int, k: int) -> None:
    for dtype, width in ((torch.bfloat16, 8), (torch.uint8, 32), (torch.uint8, 6)):
        x = torch.randint(0, 100, (tokens, width)).to(dtype)
        out = usp.expand_rows(x, k)
        assert out.is_contiguous()
        assert torch.equal(out, x.repeat_interleave(k, dim=0))


def _within_fp8_step(got: torch.Tensor, ref: torch.Tensor, head_dim: int) -> None:
    """Every value within half an E4M3 step (2^-4 relative) of its head's max."""
    ref = ref.float().view(ref.shape[0], -1, head_dim)
    bound = ref.abs().amax(dim=-1, keepdim=True) * 2**-4 + 1e-6
    assert ((got.float().view_as(ref) - ref).abs() <= bound).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton FP8 kernels")
@pytest.mark.parametrize("world_size, num_tokens", WORLDS)
@pytest.mark.parametrize("head_dim, heads_per_rank", HEAD_LAYOUTS)
def test_fp8_all_to_all_payloads_match_the_bf16_layouts(
    world_size: int, num_tokens: int, head_dim: int, heads_per_rank: int
) -> None:
    """The FP8 payloads of both Ulysses all-to-all exchanges (`ops.fp8_a2a`, packed as
    `a2a_tokens_to_heads` / `a2a_heads_to_tokens` pack them, the exchange done
    in-process) land where the BF16 exchanges put each value, within the FP8
    rounding of its (token, head) group; padding rows stay zero."""
    from vllm.models.muse_spark.amd.ops import fp8_a2a

    dev = "cuda"
    cols = heads_per_rank * head_dim
    rows = -(-num_tokens // world_size)
    gen = torch.Generator(device=dev).manual_seed(0)

    def exchange(sends: list[torch.Tensor]) -> list[torch.Tensor]:
        # all_to_all_single: rank r receives chunk r of every rank's send.
        chunks = [s.view(world_size, -1, s.shape[-1]) for s in sends]
        return [torch.cat([c[r] for c in chunks]) for r in range(world_size)]

    # Token shards [rows, W*cols] -> all tokens of the rank's columns.
    full = torch.randn(
        (rows * world_size, world_size * cols), device=dev, generator=gen
    ).to(torch.bfloat16)
    full[num_tokens:] = 0
    sends = [
        fp8_a2a.quant_pack(full[r * rows : (r + 1) * rows], world_size, rows, head_dim)
        for r in range(world_size)
    ]
    for r, recv in enumerate(exchange(sends)):
        got = fp8_a2a.dequant_unpack(
            recv[None], num_tokens, cols, head_dim, torch.bfloat16
        )
        _within_fp8_step(got, full[:num_tokens, r * cols : (r + 1) * cols], head_dim)

    # Each rank's heads [T, cols] -> the rank's token shard, all heads.
    heads = [
        torch.randn((num_tokens, cols), device=dev, generator=gen).to(torch.bfloat16)
        * (1 + r)
        for r in range(world_size)
    ]
    sends = [fp8_a2a.quant_pack(h, 1, rows * world_size, head_dim) for h in heads]
    ref = torch.zeros(
        (rows * world_size, world_size * cols), device=dev, dtype=torch.bfloat16
    )
    for r in range(world_size):
        ref[:num_tokens, r * cols : (r + 1) * cols] = heads[r]
    for r, recv in enumerate(exchange(sends)):
        got = fp8_a2a.dequant_unpack(
            recv.view(world_size, rows, -1), rows, cols, head_dim, torch.bfloat16
        )
        _within_fp8_step(got, ref[r * rows : (r + 1) * rows], head_dim)


def _o_gate_layouts() -> list:
    """`WORLDS` x `HEAD_LAYOUTS`, plus the checkpoint's attention at TEP4 and TEP8."""
    small = [(*w, *h) for w in WORLDS for h in HEAD_LAYOUTS]
    heads, head_dim = (CHECKPOINT_TEXT[k] for k in ("num_attention_heads", "head_dim"))
    full = [
        pytest.param(world, 37, head_dim, heads // world, id=f"checkpoint-tp{world}")
        for world in (4, 8)
    ]
    return small + full


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton FP8 kernels")
@pytest.mark.parametrize(
    "world_size, num_tokens, head_dim, heads_per_rank", _o_gate_layouts()
)
def test_fused_o_gate_matches_the_float_reference(
    world_size: int, num_tokens: int, head_dim: int, heads_per_rank: int
) -> None:
    """The fused heads->tokens unpack, O-norm, sigmoid O-gate and per-token FP8
    quantization (`fp8_a2a.dequant_norm_gate_quant`) lands within half an E4M3 step
    of the float32 chain on the received payload, and its scale is the row's
    absolute max over the FP8 max."""
    from vllm.models.muse_spark.amd.ops import fp8_a2a

    dev = "cuda"
    cols = heads_per_rank * head_dim
    rows = -(-num_tokens // world_size)
    width = world_size * cols
    num_heads = width // head_dim
    eps = 1e-5
    gen = torch.Generator(device=dev).manual_seed(0)
    heads = [
        torch.randn((num_tokens, cols), device=dev, generator=gen).to(torch.bfloat16)
        * (1 + r)
        for r in range(world_size)
    ]
    sends = [fp8_a2a.quant_pack(h, 1, rows * world_size, head_dim) for h in heads]
    chunks = [s.view(world_size, -1, s.shape[-1]) for s in sends]
    for r in range(world_size):
        packed = torch.cat([c[r] for c in chunks]).view(world_size, rows, -1)
        gate = (torch.randn((rows, width), device=dev, generator=gen) * 2).to(
            torch.bfloat16
        )
        assert fp8_a2a.supports_dequant_norm_gate_quant(num_heads, head_dim)
        q, s = fp8_a2a.dequant_norm_gate_quant(packed, rows, cols, head_dim, gate, eps)

        x = fp8_a2a.dequant_unpack(packed, rows, cols, head_dim, torch.float32)
        x = x.view(rows, num_heads, head_dim)
        ref = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
        ref = (ref * torch.sigmoid(gate.float().view_as(ref))).view(rows, width)
        fp8_max = torch.finfo(q.dtype).max
        amax = ref.abs().amax(-1).clamp_min(1e-12)
        torch.testing.assert_close(s.view(-1), amax / fp8_max, rtol=1e-5, atol=0)
        _within_fp8_step(q.float() * s, ref, width)


def _random_weights(model: torch.nn.Module) -> int:
    """Replace the BF16/FP32 weights with O(1) random ones (matrices scaled by
    1/sqrt(fan-in), vectors in [0.5, 1.5]; distinct per TP rank where TP-sharded),
    rebuild the Ulysses copies and return how many attention layers have them."""
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear,
        RowParallelLinear,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    sharded_types = (ColumnParallelLinear, RowParallelLinear, VocabParallelEmbedding)
    rank = get_tensor_model_parallel_rank()
    for prefix, module in model.named_modules():
        tag = rank if isinstance(module, sharded_types) else -1
        for name, param in module.named_parameters(recurse=False):
            if param.dtype not in (torch.bfloat16, torch.float32) or param.dim() == 0:
                continue
            seed = zlib.crc32(f"{prefix}.{name}:{tag}".encode())
            gen = torch.Generator(device=param.device).manual_seed(seed)
            if param.dim() == 1:
                param.data.uniform_(0.5, 1.5, generator=gen)
            else:
                param.data.normal_(generator=gen).mul_(param.shape[-1] ** -0.5)
    layers = [m for m in model.modules() if getattr(m, "ulysses_weights", None)]
    for layer in layers:
        layer.build_ulysses_weights()
    return len(layers)


LAYERS = 2
# One step of an odd token count: padded shards.
PROMPT = [t % 497 + 3 for t in range(2561)]


def _tiny_llm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    additional_config: dict,
    max_num_batched_tokens: int = 4096,
    init=_random_weights,
    num_layers: int = LAYERS,
    **kwargs,
) -> tuple["LLM", list[int]]:
    """Return a `num_layers`-layer Muse Spark at TEP2 with O(1) random weights
    (`init`, by default `_random_weights`) and each rank's count of layers with
    Ulysses copies; `kwargs` go to `LLM`. Skips unless gfx950."""
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    # `apply_model` and `collective_rpc` send functions to the TP workers.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    from vllm import LLM
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("Muse Spark on ROCm needs AITER's gfx950 kernels")
    text = TINY_TEXT | {
        "num_hidden_layers": num_layers,
        **{
            key: cast(list, TINY_TEXT[key])[:num_layers]
            for key in ("layer_types", "layer_rope_theta", "mlp_layer_types")
        },
    }
    max_model_len = max(4096, max_num_batched_tokens)
    text["max_position_embeddings"] = max_model_len
    (tmp_path / "config.json").write_text(json.dumps(_checkpoint_config(text)))
    llm = LLM(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        language_model_only=True,
        load_format="dummy",
        dtype="bfloat16",
        max_model_len=max_model_len,
        max_num_batched_tokens=max_num_batched_tokens,
        tensor_parallel_size=2,
        enable_expert_parallel=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        additional_config=additional_config,
        **kwargs,
    )
    return llm, llm.apply_model(init)


def _prompt_logprobs(llm, prompt: list[int] = PROMPT) -> torch.Tensor:
    from vllm import SamplingParams

    out = llm.generate(
        [{"prompt_token_ids": prompt}],
        SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=0),
    )[0]
    values = [
        lp[tok].logprob
        for tok, lp in zip(prompt[1:], out.prompt_logprobs[1:], strict=True)
    ]
    return torch.tensor(values)


@pytest.mark.skipif(
    not current_platform.is_rocm(), reason="Muse Spark Ulysses needs ROCm"
)
@pytest.mark.parametrize("rows", [1, 255, 256, 2096, 4096, 4100])
def test_ulysses_gemm_matches_the_dequantized_product(rows: int) -> None:
    """The FP8 GEMM agrees with the product of its dequantized operands, at row
    counts on and off 256-row multiples."""
    torch.manual_seed(rows)
    n, k = 1024, 2048
    x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.05
    wq = usp._quant_weight(weight)
    xq = usp.quant_rows(x)
    out = usp.gemm(xq, wq, torch.bfloat16)
    ref = (xq[0].float() * xq[1].float().view(-1, 1)) @ (
        wq[0].float() * wq[1].float().view(-1, 1)
    ).t()
    assert out.shape == (rows, n) and out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(
    not current_platform.is_rocm(), reason="Muse Spark Ulysses needs ROCm"
)
@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("options", MODES)
def test_ulysses_prefill_matches_the_token_sharded_stream(
    tmp_path, monkeypatch, options: dict
) -> None:
    """Prompt logprobs of one Ulysses step stay within the FP8 projection error of
    the stream without Ulysses. A wrong head or rank order moves them by far more.
    The reference sets the option with steps too small for the token-sharded
    stream, where it is ignored and builds no Ulysses copies."""
    llm, built = _tiny_llm(tmp_path, monkeypatch, ON, max_num_batched_tokens=512)
    assert built == [0, 0]
    reference = _prompt_logprobs(llm)
    del llm
    llm, _ = _tiny_llm(tmp_path, monkeypatch, options)
    assert llm.apply_model(_held_copies) == [[_copies(options)] * LAYERS] * 2
    llm.apply_model(_count_ulysses_exchanges)
    ulysses = _prompt_logprobs(llm)
    # Both streams can round alike, so check that the Ulysses exchange ran.
    assert all(llm.apply_model(_ulysses_exchanges))
    delta = (reference - ulysses).abs()
    assert delta.mean() < 0.06, delta.mean()


def _count_ulysses_exchanges(model: torch.nn.Module) -> None:
    """Count this worker's head-to-token all-to-all calls with FP8 payloads (those
    of every Ulysses mode) from here on."""
    exchange = usp.a2a_heads_to_tokens_packed
    model.ulysses_exchanges = 0

    def counted(*args, **kwargs):
        model.ulysses_exchanges += 1
        return exchange(*args, **kwargs)

    usp.a2a_heads_to_tokens_packed = counted


def _ulysses_exchanges(model: torch.nn.Module) -> int:
    return model.ulysses_exchanges


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.uint8) if t.element_size() == 1 else t


def _parts(w: "usp.UlyssesWeights") -> dict[str, list[torch.Tensor]]:
    return {
        part: [_bits(t) for t in getattr(w, part)]
        for part in ("qkv", "gate", "qkv_gate", "o")
        if getattr(w, part) is not None
    }


def _copies(options: dict, fp8: bool = False) -> list[str]:
    """The Ulysses copies a layer holds with `options` (`fp8`: FP8 `qkv_proj`)."""
    if options["ulysses_prefill"] == "output_only":
        return ["o"]
    return ["o", "qkv_gate"] if fp8 else ["gate", "o", "qkv"]


def _aliased(m: torch.nn.Module) -> bool:
    """Whether the layer's FP8 `qkv_proj` weight is the view of this rank's rows in
    its fused Ulysses copy."""
    from vllm.distributed import get_tensor_model_parallel_rank

    fused = m.ulysses_weights.qkv_gate
    if fused is None:
        return False
    w = m.qkv_proj.weight
    rows = w.shape[0] if w.is_contiguous() else w.shape[1]
    own = fused[0][get_tensor_model_parallel_rank() * rows]
    return w.data_ptr() == own.data_ptr()


def _held_copies(model: torch.nn.Module) -> list[list[str]]:
    return [
        sorted(_parts(m.ulysses_weights))
        for m in model.modules()
        if getattr(m, "ulysses_weights", None)
    ]


def _same(a: list[torch.Tensor], b: list[torch.Tensor]) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def _reload_attention(worker, exponent: int, output_only: bool) -> dict:
    """Reload every attention QKV and O weight (kernel format) with its columns
    scaled by 2**exponent and 2**-exponent alternately, which is exact in BF16 and
    changes the per-row FP8 payload, not only its scales; an FP8 weight instead has
    the sign of every other column flipped when `exponent` is nonzero (exact, and
    undone by the next flip). Returns the addresses of the Ulysses copies, the
    copies that differ from ones freshly built from the reloaded weights in the
    `output_only` mode, those the reload left unchanged, and the layers whose FP8
    `qkv_proj` weight views its rows in the fused copy."""
    model = worker.get_model()
    layers = [m for m in model.modules() if getattr(m, "ulysses_weights", None)]
    before = [
        {k: [t.clone() for t in v] for k, v in _parts(m.ulysses_weights).items()}
        for m in layers
    ]
    weights = []
    for name, param in model.named_parameters():
        if not name.endswith(("qkv_proj.weight", "o_proj.weight")):
            continue
        if param.element_size() == 1:
            bits = param.data.view(torch.uint8).clone()
            if exponent:
                bits[:, 1::2] ^= 0x80
            weights.append((name, bits.view(param.dtype)))
            continue
        cols = torch.arange(param.shape[1], device=param.device)
        scale = torch.exp2(exponent * (1 - 2 * (cols % 2)).float())
        weights.append((name, param * scale.to(param.dtype)))
    worker.reload_weights(weights_iterator=iter(weights), is_checkpoint_format=False)
    stale, unchanged = [], []
    for i, (m, old) in enumerate(zip(layers, before, strict=True)):
        held = _parts(m.ulysses_weights)
        fresh = _parts(
            usp.build_weights(
                m.qkv_proj,
                m.o_proj,
                m.q_size,
                m.kv_size,
                output_only,
                ring_order=m.ulysses_copy_engine,
            )
        )
        if held.keys() != fresh.keys():
            stale.append(f"{i}: {sorted(held)} != {sorted(fresh)}")
            continue
        stale += [f"{i}.{k}" for k in held if not _same(held[k], fresh[k])]
        unchanged += [f"{i}.{k}" for k in held if _same(held[k], old[k])]
    return {
        "ptrs": [t.data_ptr() for m in layers for t in m.ulysses_weights.tensors],
        "stale": stale,
        "unchanged": unchanged,
        "aliased": [i for i, m in enumerate(layers) if _aliased(m)],
    }


def _check_reloads(llm, options: dict, fp8: bool = False) -> None:
    """Reload the attention weights perturbed, then restored (`_reload_attention`):
    the copies stay in place and equal fresh ones, an FP8 `qkv_proj` stays aliased
    into its fused copy, and the logprobs move and come back."""
    output_only = options["ulysses_prefill"] == "output_only"
    aliased = list(range(LAYERS)) if fp8 and not output_only else []

    def reload(exponent: int) -> list[int]:
        result = llm.collective_rpc(_reload_attention, args=(exponent, output_only))
        assert [r["stale"] for r in result] == [[], []]
        assert [r["aliased"] for r in result] == [aliased] * 2
        if exponent:
            assert [r["unchanged"] for r in result] == [[], []]
        return [r["ptrs"] for r in result]

    ptrs = reload(0)
    original = _prompt_logprobs(llm)
    assert reload(1) == ptrs
    perturbed = _prompt_logprobs(llm)
    assert reload(-1) == ptrs
    restored = _prompt_logprobs(llm)
    assert (perturbed - original).abs().mean() > 0.1
    torch.testing.assert_close(restored, original, rtol=0, atol=1e-3)


@pytest.mark.skipif(
    not current_platform.is_rocm(), reason="Muse Spark Ulysses needs ROCm"
)
@multi_gpu_test(num_gpus=2)
def test_ulysses_prefill_follows_weight_reloads(tmp_path, monkeypatch) -> None:
    """A weight reload refills each Ulysses copy (qkv, gate, o) in place: every
    held copy equals one built fresh from the reloaded weights, and the Ulysses
    step changes with perturbed weights and returns to its logprobs with the
    original ones."""
    llm, built = _tiny_llm(tmp_path, monkeypatch, ON)
    assert built == [LAYERS] * 2
    _check_reloads(llm, ON)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton FP8 kernels")
@pytest.mark.parametrize("world_size, num_tokens", WORLDS)
@pytest.mark.parametrize("head_dim, heads_per_rank", HEAD_LAYOUTS)
def test_quant_pack_shift_and_row_window_place_the_plain_rows(
    world_size: int, num_tokens: int, head_dim: int, heads_per_rank: int
) -> None:
    """`quant_pack` into a buffer with a group shift, and in two row windows,
    writes the same bytes as the plain pack, at the shifted groups."""
    from vllm.models.muse_spark.amd.ops import fp8_a2a

    cols = heads_per_rank * head_dim
    rows = -(-num_tokens // world_size)
    gen = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn((rows, world_size * cols), device="cuda", generator=gen)
    x = x.to(torch.bfloat16)
    plain = fp8_a2a.quant_pack(x, world_size, rows, head_dim)
    for shift in range(world_size):
        out = torch.full_like(plain, 0xAB)
        h = rows // 2
        for r0, n in ((0, h), (h, rows - h)):
            fp8_a2a.quant_pack(
                x[r0 : r0 + n], world_size, rows, head_dim, out, shift, r0, n
            )
        assert torch.equal(out.roll(-shift, 0), plain)


def _route_inputs(num_tokens: int, top_k: int, hidden: int, num_experts: int):
    gen = torch.Generator(device="cuda").manual_seed(num_tokens)
    routed = torch.randn((num_tokens, top_k, hidden), device="cuda", generator=gen)
    weights = torch.rand((num_tokens, top_k), device="cuda", generator=gen)
    ids = torch.randint(0, num_experts, (num_tokens, top_k), device="cuda")
    expert_map = torch.full((num_experts,), -1, dtype=torch.int32, device="cuda")
    expert_map[::2] = torch.arange(len(expert_map[::2]), device="cuda").int()
    return routed.to(torch.bfloat16), weights, ids.int(), expert_map


def _unpack_int8(packed: torch.Tensor, hidden: int, group: int) -> torch.Tensor:
    values = packed[..., :hidden].view(torch.int8).float()
    scales = packed[..., hidden:].contiguous().view(torch.float32)
    return (values.unflatten(-1, (-1, group)) * scales[..., None]).flatten(-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels")
@pytest.mark.parametrize("weight_first", [False, True])
def test_packed_finalize_and_sum_match_the_float_reference(weight_first) -> None:
    """The INT8 finalize (`post_expert_finalize_packed`) lands within half an INT8
    step of the float32 finalize over the local routes, and `sum_groups` of
    packed rows equals the float32 sum of their dequantized values."""
    from vllm.models.muse_spark.amd.ops import fp8_a2a

    tokens, top_k, hidden, group, eps, center = 37, 4, 512, 64, 1e-5, 0.5
    routed, weights, ids, expert_map = _route_inputs(tokens, top_k, hidden, 16)
    norm_w = torch.rand(hidden, device="cuda")
    out = torch.empty(
        (tokens, fp8_a2a.row_bytes(hidden, group)), dtype=torch.uint8, device="cuda"
    )
    fp8_a2a.post_expert_finalize_packed(
        routed, norm_w, weights, eps, center, weight_first, ids, expert_map, out, group
    )
    x = routed.float()
    w = norm_w + center
    if weight_first:
        x = x * w
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    local = (expert_map[ids.long()] >= 0).float()
    ref = (x * (weights * local)[..., None]).sum(1)
    if not weight_first:
        ref = ref * w
    got = _unpack_int8(out, hidden, group)
    step = ref.unflatten(-1, (-1, group)).abs().amax(-1, keepdim=True) / 127
    err = (got - ref).unflatten(-1, (-1, group)).abs()
    assert (err <= step * 0.5001 + 1e-6).all()

    world, rows = 3, 5
    packs = [out[r * rows : (r + 1) * rows] for r in range(world)]
    recv = torch.stack([packs[r] for r in range(world)])
    own = 1
    send = torch.zeros_like(recv)
    send[own] = recv[own]
    recv[own] = 0
    total = sum(_unpack_int8(p, hidden, group) for p in packs)
    got = fp8_a2a.sum_groups(recv, send, own, hidden, group, torch.float32, False)
    torch.testing.assert_close(got, total, rtol=1e-6, atol=1e-6)
    q, s = fp8_a2a.sum_groups(recv, send, own, hidden, group, torch.float32, True)
    _within_fp8_step(q.float() * s, total, hidden)


def _ce_worker(rank: int, world_size: int, port: int, num_tokens: int) -> None:
    """Every copy-engine exchange against its RCCL form, over enough exchanges to
    wrap the signal rings; the chained reduce-scatter against its RCCL sum."""
    from vllm.config import set_current_vllm_config
    from vllm.distributed import init_distributed_environment
    from vllm.distributed.parallel_state import initialize_model_parallel
    from vllm.models.muse_spark.amd import ulysses_ce as uce
    from vllm.models.muse_spark.amd.model import UlyssesShard
    from vllm.models.muse_spark.amd.ops import fp8_a2a

    torch.accelerator.set_device_index(rank)
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size, rank, f"tcp://127.0.0.1:{port}", rank, backend="nccl"
        )
        initialize_model_parallel(tensor_model_parallel_size=world_size)
    head_dim, cols, hidden = 128, 3 * 128, 512
    ce = uce.CopyEngine(num_tokens, cols, cols, head_dim, hidden)
    gen = torch.Generator(device="cuda").manual_seed(rank)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(shape, device="cuda", generator=gen).to(torch.bfloat16)

    # An FP8 unpooler as the FP8 linear layers store it.
    torch.manual_seed(0)
    w, scale = usp._quant_weight(torch.randn(hidden, hidden, device="cuda") * 0.05)
    unpooler = torch.nn.Module()
    unpooler.weight = torch.nn.Parameter(w, requires_grad=False)
    unpooler.weight_scale = torch.nn.Parameter(scale.view(-1), requires_grad=False)
    chained, tp = 0, get_tp_group()
    for step in range(3 * 128 // 2 + 1):
        tokens = num_tokens - step % 3
        on, off = UlyssesShard(tokens, ce), UlyssesShard(tokens)
        assert on.copy_engine is ce and off.copy_engine is None
        rows = on.rows
        ys = rand(rows, world_size * cols)
        assert torch.equal(
            uce.tokens_to_heads(ys, cols, on, head_dim),
            uce.tokens_to_heads(ys, cols, off, head_dim),
        )
        y = rand(tokens, cols)
        (got, wait), (ref, _) = (
            uce.heads_to_tokens_packed(y, s, head_dim) for s in (on, off)
        )
        assert torch.equal(
            fp8_a2a.dequant_unpack(got, rows, cols, head_dim, y.dtype, wait),
            fp8_a2a.dequant_unpack(ref, rows, cols, head_dim, y.dtype),
        )
        if rows % 2 == 0:
            chunked = uce.ChunkedQKV(on, cols, head_dim)
            for c in range(2):
                chunked.add(c, rows // 2, ys[c * rows // 2 : (c + 1) * rows // 2])
            assert torch.equal(
                chunked.finish(rows // 2, ys.dtype),
                uce.tokens_to_heads(ys, cols, off, head_dim),
            )
        # The MoE rows: every rank packs all tokens; the sum lands on the shard.
        send = uce.rs_send_buffer(on, hidden)
        routed, weights, ids, expert_map = _route_inputs(tokens, 4, hidden, 16)
        fp8_a2a.post_expert_finalize_packed(
            routed, None, weights, 1e-5, 0.0, False, ids, expert_map, send, 64
        )
        sends = [torch.empty_like(send) for _ in range(world_size)]
        dist.all_gather(sends, send.clone(), group=tp.device_group)
        recv = torch.stack([s.view(world_size, rows, -1)[rank] for s in sends])
        own = send.view(world_size, rows, -1)
        ref = fp8_a2a.sum_groups(recv, own, rank, hidden, 64, torch.bfloat16, False)
        got = uce.reduce_scatter(send, on, hidden, torch.bfloat16, False)
        assert torch.equal(got, ref)
        on.chain_next = True
        if uce.chains(on):
            # Two exchanges of one kind need a collective between them, as the
            # layer's MoE all-gathers are in the model (`ulysses_ce`).
            dist.all_reduce(torch.zeros(1, device="cuda"), group=tp.device_group)
            # The two row halves of the chained reduce-scatter, each summed and
            # unpooled once its own flags land.
            pending = uce.start_chunked_reduce(
                send, on, hidden, unpooler, torch.bfloat16
            )
            h = rows // 2
            for c in range(2):
                xq, xs = fp8_a2a.sum_groups(
                    recv,
                    own,
                    rank,
                    hidden,
                    64,
                    torch.bfloat16,
                    True,
                    None,
                    (c * h, (c + 1) * h),
                )
                ref = uce.unpool_fp8(unpooler, xq, xs, torch.bfloat16)
                assert torch.equal(pending.reduce(c), ref)
            chained += 1
    assert chained > 0
    torch.accelerator.synchronize()
    dist.barrier()


@pytest.mark.skipif(
    not current_platform.is_rocm(), reason="Muse Spark copy engines need ROCm"
)
@pytest.mark.parametrize(
    "world_size",
    [
        pytest.param(2, marks=multi_gpu_marks(num_gpus=2)),
        pytest.param(4, marks=multi_gpu_marks(num_gpus=4)),
    ],
)
def test_copy_engine_exchanges_match_rccl(world_size: int) -> None:
    """The copy-engine exchanges (`ulysses_ce`) deliver what the RCCL exchanges
    do, bitwise, on padded and even shards and across signal-ring wraps, and do
    not hang."""
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("Muse Spark copy engines need gfx950")
    ctx = mp.get_context("spawn")
    port = get_open_port()
    procs = [
        ctx.Process(target=_ce_worker, args=(r, world_size, port, 4104))
        for r in range(world_size)
    ]
    for p in procs:
        p.start()
    # One deadline for all workers; a failed worker's peers would wait on it.
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline and any(p.is_alive() for p in procs):
        if any(p.exitcode for p in procs):
            break
        time.sleep(1)
    hung = [p.pid for p in procs if p.is_alive()]
    for p in procs:
        if p.is_alive():
            p.kill()
    assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]
    assert not hung, f"copy-engine exchanges hung (pids {hung})"


@pytest.mark.skipif(
    not current_platform.is_rocm(), reason="Muse Spark Ulysses needs ROCm"
)
@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("prompt_len", [5000, 5001])
def test_ulysses_copy_engine_matches_rccl(tmp_path, monkeypatch, prompt_len) -> None:
    """With FP8 qkv/pooler/unpooler, prompt logprobs of a copy-engine Ulysses step
    (QKV pipe, and on even shards the reduce-scatter chained into the next layer)
    stay within the INT8 reduce-scatter's error of the RCCL Ulysses step."""
    from .test_muse_spark_rocm_fp8_dense import FP8_DENSE, _random_weights_fp8

    prompt = [t % 497 + 3 for t in range(prompt_len)]

    def logprobs(on: bool) -> torch.Tensor:
        # Without the copy engines the setup fails and every exchange takes RCCL.
        if on:
            monkeypatch.delenv("VLLM_ROCM_MUSE_ULYSSES_FORCE_RCCL", raising=False)
        else:
            monkeypatch.setenv("VLLM_ROCM_MUSE_ULYSSES_FORCE_RCCL", "1")
        llm, _ = _tiny_llm(
            tmp_path,
            monkeypatch,
            ON,
            max_num_batched_tokens=8192,
            init=_random_weights_fp8,
            quantization_config=FP8_DENSE,
            # Layer 0 has the checkpoint's own experts: layer 1 chains into 2.
            num_layers=3,
        )
        llm.apply_model(_count_copy_engine_paths)
        values = _prompt_logprobs(llm, prompt)
        # Even shards chain the reduce-scatter into the next layer.
        expected = (on, on, on and prompt_len % 4 == 0)
        paths = llm.apply_model(_copy_engine_paths)
        assert paths == [expected] * 2, paths
        del llm
        return values

    reference = logprobs(False)
    delta = (reference - logprobs(True)).abs()
    print(f"copy engines vs RCCL: mean |delta logprob| {delta.mean():.4f}")
    assert delta.mean() < 0.06, delta.mean()


def _count_copy_engine_paths(model: torch.nn.Module) -> None:
    """Count this worker's pipelined QKV projections and chained reduce-scatters
    from here on."""
    from vllm.models.muse_spark.amd import ulysses_ce as uce

    model.ce_paths = {"pipelined": 0, "chained": 0}
    for name, fn in (
        ("pipelined", uce.qkv_pipelined),
        ("chained", uce.start_chunked_reduce),
    ):

        def counted(*args, _name=name, _fn=fn, **kwargs):
            model.ce_paths[_name] += 1
            return _fn(*args, **kwargs)

        setattr(uce, fn.__name__, counted)


def _copy_engine_paths(model: torch.nn.Module) -> tuple[bool, bool, bool]:
    """Whether the copy engines carried every exchange kind, and whether the QKV
    projection was pipelined and the reduce-scatter chained."""
    from vllm.models.muse_spark.amd.model import MuseSparkModel

    inner = next(m for m in model.modules() if isinstance(m, MuseSparkModel))
    ce = inner.copy_engine
    ran = ce is not None and all(x.calls > 0 for x in (ce.qkv, ce.o, ce.moe))
    return ran, model.ce_paths["pipelined"] > 0, model.ce_paths["chained"] > 0
