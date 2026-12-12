# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3.1 on the DeepGEMM NVFP4 MegaMoE layer: gating, the checkpoint
adapter, and the fused block against a dequantized reference."""

import gc
from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    DeepGemmMegaMoEExperts,
)
from vllm.models.minimax_m3.nvidia.model import (
    MEGA_MOE_FC2_INPUT_SCALE,
    _redirect_fused_shared_experts,
    _use_mega_moe,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="NVFP4 MegaMoE requires CUDA"
)


def _vllm_config(moe_backend: str, moe_quant_algo: str | None):
    return SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend=moe_backend),
        quant_config=SimpleNamespace(moe_quant_algo=moe_quant_algo),
        parallel_config=SimpleNamespace(enable_expert_parallel=True),
    )


@pytest.mark.parametrize(
    ("moe_backend", "moe_quant_algo", "expected"),
    [
        ("auto", "NVFP4", False),
        ("deep_gemm_mega_moe", "NVFP4", True),
        ("deep_gemm_mega_moe", None, NotImplementedError),
    ],
)
def test_mega_moe_is_gated_on_nvfp4_checkpoints(moe_backend, moe_quant_algo, expected):
    """MegaMoE is opt-in and refuses checkpoints whose experts are not NVFP4."""
    vllm_config = _vllm_config(moe_backend, moe_quant_algo)
    if expected is NotImplementedError:
        with pytest.raises(NotImplementedError, match="NVFP4 routed experts"):
            _use_mega_moe(vllm_config)
    else:
        assert _use_mega_moe(vllm_config) is expected


def _load_checkpoint(moe, tensors: dict[str, torch.Tensor]) -> None:
    """Load one MegaMoE block's tensors as `MiniMaxM3SparseForCausalLM` does."""
    model = SimpleNamespace(layers=[SimpleNamespace(block_sparse_moe=moe)])
    weights = _redirect_fused_shared_experts(tensors.items(), model)
    prefix = "layers.0.block_sparse_moe.experts."
    weights = ((name.removeprefix(prefix), tensor) for name, tensor in weights)
    loaded = set(moe.experts.load_weights(weights))
    assert loaded == {name for name, _ in moe.experts.named_parameters()}
    moe.experts.process_weights_after_loading()


def _fuse_experts(
    checkpoint: dict[str, torch.Tensor], prefix: str, num_experts: int
) -> dict[str, torch.Tensor]:
    """The Transformers v5 layout: `[E, ...]` experts, gate rows before up.

    Gate and up share one global scale per expert."""

    def stack(name: str, *shard_ids: str) -> torch.Tensor:
        def expert(e: int) -> torch.Tensor:
            shards = [checkpoint[f"{prefix}.experts.{e}.{s}.{name}"] for s in shard_ids]
            return torch.cat([torch.atleast_1d(shard) for shard in shards])

        return torch.stack([expert(e) for e in range(num_experts)])

    fused = {k: v for k, v in checkpoint.items() if ".experts." not in k}
    gate_up, down = f"{prefix}.experts.gate_up_proj", f"{prefix}.experts.down_proj"
    for name in ("weight_packed", "weight_scale"):
        fused[f"{gate_up}.{name}"] = stack(name, "w1", "w3")
        fused[f"{down}.{name}"] = stack(name, "w2")
    for name in ("weight_global_scale", "input_global_scale"):
        fused[f"{gate_up}.{name}"] = stack(name, "w1")
        fused[f"{down}.{name}"] = stack(name, "w2")
    shared = f"{prefix}.shared_experts"
    for name in ("weight", "weight_scale"):
        gate, up = (fused.pop(f"{shared}.{p}.{name}") for p in ("gate_proj", "up_proj"))
        fused[f"{shared}.gate_up_proj.{name}"] = torch.cat([gate, up])
    return fused


def _mega_moe_block(
    num_experts=8,
    top_k=2,
    hidden_size=512,
    intermediate_size=256,
    enable_eplb=False,
    num_redundant_experts=0,
):
    """An SM100 MiniMax-M3.1 MoE block on MegaMoE with an MXFP8 shared expert."""
    if not current_platform.is_device_capability_family(100):
        pytest.skip("DeepGEMM NVFP4 MegaMoE requires SM100")
    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.config.eplb import EPLBConfig
    from vllm.config.kernel import KernelConfig
    from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
    from vllm.models.minimax_m3.nvidia.model import MiniMaxM3MoE

    config = SimpleNamespace(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_local_experts=num_experts,
        num_experts_per_tok=top_k,
        scoring_func="sigmoid",
        routed_scaling_factor=2.0,
        hidden_act="swigluoai",
        swiglu_limit=7.0,
        swiglu_alpha=1.702,
    )
    quant_config = ModelOptMxFp8Config(
        is_checkpoint_mxfp8_serialized=True,
        kv_cache_quant_algo=None,
        exclude_modules=[],
        moe_quant_algo="NVFP4",
    )
    vllm_config = VllmConfig(
        kernel_config=KernelConfig(moe_backend="deep_gemm_mega_moe"),
        parallel_config=ParallelConfig(
            enable_eplb=enable_eplb,
            eplb_config=EPLBConfig(num_redundant_experts=num_redundant_experts),
        ),
    )
    vllm_config.scheduler_config.max_num_batched_tokens = 256
    with set_current_vllm_config(vllm_config), torch.device("cuda"):
        moe = MiniMaxM3MoE(
            config,
            layer_id=0,
            quant_config=quant_config,
            prefix="layers.0.block_sparse_moe",
            use_mega_moe=True,
        )
    assert isinstance(moe.experts, DeepGemmMegaMoEExperts)
    return moe, config


@pytest.mark.parametrize("fused", [True, False])
def test_mega_moe_allocates_the_shared_expert_once(dist_init, monkeypatch, fused):
    """The block builds a real shared MLP only when MegaMoE does not fuse it
    (e.g. an older DeepGEMM); a fused layer owns the only copy, and building
    the block leaves no discarded weights for the garbage collector."""
    if not fused:
        monkeypatch.setattr(
            DeepGemmMegaMoEExperts,
            "_kernel_fuses_shared_experts",
            lambda self, spec: False,
        )
    gc.collect()
    gc.disable()
    try:
        moe, _ = _mega_moe_block()
        allocated = torch.accelerator.memory_allocated()
        gc.collect()
    finally:
        gc.enable()
    assert torch.accelerator.memory_allocated() == allocated
    assert moe.experts.has_fused_shared_experts is fused
    assert (moe.shared_experts is None) is fused
    assert all(param.is_cuda for param in moe.parameters())


@pytest.mark.parametrize("fused_checkpoint", [False, True])
@pytest.mark.parametrize("num_tokens", [1, 45, 200])
def test_mega_moe_block_matches_the_qat_reference(
    dist_init, num_tokens, fused_checkpoint
):
    """A MiniMax-M3.1 MoE block on MegaMoE fuses its MXFP8 shared expert and,
    loaded from a compressed-tensors checkpoint, reproduces the QAT recipe:
    per-token FC1 input scales and the fixed FC2 input scale on the unweighted
    SwiGLU output. Routing weights scale the BF16 expert outputs in combine.
    Per-expert and Transformers v5 fused (RL weight sync) experts load alike."""
    from vllm.third_party.deep_gemm.utils import (
        cast_back_from_fp8,
        per_token_cast_to_fp8,
    )
    from vllm.third_party.deep_gemm.utils.nvfp4 import (
        cast_back_from_nvfp4,
        per_token_cast_to_nvfp4,
    )

    torch.manual_seed(0)
    moe, config = _mega_moe_block()
    assert moe.experts.has_fused_shared_experts and moe.shared_experts is None
    num_experts, top_k = config.num_local_experts, config.num_experts_per_tok
    hidden_size, intermediate_size = config.hidden_size, config.intermediate_size
    clamp, alpha, beta = config.swiglu_limit, config.swiglu_alpha, 1.0

    def nvfp4(n, k):
        weight = torch.randn(n, k, device="cuda") * k**-0.5
        global_scale = weight.abs().max().item() / (6 * 448)
        packed, sf = per_token_cast_to_nvfp4(weight, global_scale)
        dequant = cast_back_from_nvfp4(packed, sf, global_scale)
        return (
            packed.view(torch.uint8),
            sf.view(torch.float8_e4m3fn),
            torch.tensor(1 / global_scale),
            dequant,
        )

    def mxfp8(n, k):
        weight = torch.randn(n, k, device="cuda") * k**-0.5
        fp8, sf = per_token_cast_to_fp8(weight, use_ue8m0=True, gran_k=32)
        ue8m0 = (sf.view(torch.int32) >> 23).to(torch.uint8)
        return fp8, ue8m0, cast_back_from_fp8(fp8, sf, gran_k=32)

    prefix = "layers.0.block_sparse_moe"
    checkpoint: dict[str, torch.Tensor] = {}
    ref_w13, ref_w2 = [], []
    for e in range(num_experts):
        w13 = nvfp4(2 * intermediate_size, hidden_size)
        w2 = nvfp4(hidden_size, intermediate_size)
        for shard_id, rows, (packed, sf, global_scale, _) in (
            ("w1", slice(0, intermediate_size), w13),
            ("w3", slice(intermediate_size, None), w13),
            ("w2", slice(None), w2),
        ):
            name = f"{prefix}.experts.{e}.{shard_id}"
            checkpoint[f"{name}.weight_packed"] = packed[rows]
            checkpoint[f"{name}.weight_scale"] = sf[rows]
            checkpoint[f"{name}.weight_global_scale"] = global_scale
            # A placeholder the block must ignore.
            checkpoint[f"{name}.input_global_scale"] = torch.tensor(0.25)
        ref_w13.append(w13[3])
        ref_w2.append(w2[3])
    shared_ref = {}
    for proj, (n, k) in (
        ("gate_proj", (intermediate_size, hidden_size)),
        ("up_proj", (intermediate_size, hidden_size)),
        ("down_proj", (hidden_size, intermediate_size)),
    ):
        fp8, ue8m0, shared_ref[proj] = mxfp8(n, k)
        checkpoint[f"{prefix}.shared_experts.{proj}.weight"] = fp8
        checkpoint[f"{prefix}.shared_experts.{proj}.weight_scale"] = ue8m0
    if fused_checkpoint:
        checkpoint = _fuse_experts(checkpoint, prefix, num_experts)
    _load_checkpoint(moe, checkpoint)

    # Rows span six decades, which one tensor-wide input scale cannot cover.
    x = (
        torch.randn(num_tokens, hidden_size, device="cuda")
        * torch.logspace(-4, 2, num_tokens, device="cuda")[:, None]
    ).to(torch.bfloat16)
    scores = torch.randn(num_tokens, num_experts, device="cuda").sigmoid()
    topk_weights, topk_ids = scores.topk(top_k, dim=-1)
    topk_weights *= config.routed_scaling_factor / topk_weights.sum(-1, keepdim=True)
    out = moe.experts(x, topk_weights, topk_ids)

    def activation(h):
        gate, up = h.to(torch.bfloat16).float().chunk(2, dim=-1)
        gate = gate.clamp(max=clamp)
        up = up.clamp(-clamp, clamp)
        return gate * torch.sigmoid(alpha * gate) * (up + beta)

    def fp8_round_trip(h):
        return cast_back_from_fp8(
            *per_token_cast_to_fp8(h, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True),
            gran_k=32,
            use_packed_ue8m0=True,
        )

    x_scales = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-12) / 2688
    x_ref = cast_back_from_nvfp4(*per_token_cast_to_nvfp4(x.float() / x_scales))
    x_ref *= x_scales
    ref = torch.zeros(num_tokens, hidden_size, device="cuda")
    for e in range(num_experts):
        rows, slots = torch.where(topk_ids == e)
        if rows.numel() == 0:
            continue
        mid = activation(x_ref[rows] @ ref_w13[e].T)
        mid = cast_back_from_nvfp4(
            *per_token_cast_to_nvfp4(mid, MEGA_MOE_FC2_INPUT_SCALE),
            MEGA_MOE_FC2_INPUT_SCALE,
        )
        expert_out = (mid @ ref_w2[e].T).to(torch.bfloat16).float()
        ref.index_add_(0, rows, topk_weights[rows, slots, None] * expert_out)
    shared_w13 = torch.cat([shared_ref["gate_proj"], shared_ref["up_proj"]])
    shared_mid = fp8_round_trip(activation(fp8_round_trip(x) @ shared_w13.T))
    ref += (shared_mid @ shared_ref["down_proj"].T).to(torch.bfloat16).float()

    assert torch.isfinite(out).all()
    # Per row: a missing per-token scale would only show in the small rows.
    row_error = (out.float() - ref).norm(dim=-1) / ref.norm(dim=-1)
    assert row_error.max() < 0.02, row_error


def test_mega_moe_block_with_eplb_redundant_experts_matches_reference(dist_init):
    """Enabling EPLB with redundant experts loads both primary and replica
    slots, records token loads on replicas, and preserves exact output."""
    from vllm.distributed.eplb.eplb_state import EplbState
    from vllm.third_party.deep_gemm.utils import per_token_cast_to_fp8
    from vllm.third_party.deep_gemm.utils.nvfp4 import per_token_cast_to_nvfp4

    torch.manual_seed(7)
    num_redundant = 2
    moe_ref, cfg = _mega_moe_block(num_experts=8)
    moe_eplb, _ = _mega_moe_block(
        num_experts=8, enable_eplb=True, num_redundant_experts=num_redundant
    )
    assert moe_eplb.n_logical_experts == 8
    assert moe_eplb.n_redundant_experts == num_redundant
    assert moe_eplb.n_physical_experts == 8 + num_redundant
    assert moe_eplb.experts.num_local_experts == 8 + num_redundant

    hidden_size, intermediate_size = cfg.hidden_size, cfg.intermediate_size
    prefix = "layers.0.block_sparse_moe"
    checkpoint: dict[str, torch.Tensor] = {}
    for e in range(cfg.num_local_experts):
        for shard_id, n, k in (
            ("w1", intermediate_size, hidden_size),
            ("w3", intermediate_size, hidden_size),
            ("w2", hidden_size, intermediate_size),
        ):
            w = torch.randn(n, k, device="cuda") * k**-0.5
            gs = w.abs().max().item() / (6 * 448)
            packed, sf = per_token_cast_to_nvfp4(w, gs)
            name = f"{prefix}.experts.{e}.{shard_id}"
            checkpoint[f"{name}.weight_packed"] = packed.view(torch.uint8)
            checkpoint[f"{name}.weight_scale"] = sf.view(torch.float8_e4m3fn)
            checkpoint[f"{name}.weight_global_scale"] = torch.tensor(1 / gs)
            checkpoint[f"{name}.input_global_scale"] = torch.tensor(1.0)
    for proj, (n, k) in (
        ("gate_proj", (intermediate_size, hidden_size)),
        ("up_proj", (intermediate_size, hidden_size)),
        ("down_proj", (hidden_size, intermediate_size)),
    ):
        w = torch.randn(n, k, device="cuda") * k**-0.5
        fp8, sf = per_token_cast_to_fp8(w, use_ue8m0=True, gran_k=32)
        checkpoint[f"{prefix}.shared_experts.{proj}.weight"] = fp8
        checkpoint[f"{prefix}.shared_experts.{proj}.weight_scale"] = (
            sf.view(torch.int32) >> 23
        ).to(torch.uint8)

    _load_checkpoint(moe_ref, dict(checkpoint))
    _load_checkpoint(moe_eplb, dict(checkpoint))

    phys_to_log = EplbState.build_initial_global_physical_to_logical_map(
        8, num_redundant
    )
    max_replicas = 2
    log_to_phys = torch.full((8, max_replicas), -1, dtype=torch.long, device="cuda")
    replica_cnt = torch.zeros(8, dtype=torch.long, device="cuda")
    for phys_idx, log_idx in enumerate(phys_to_log):
        slot = int(replica_cnt[log_idx].item())
        log_to_phys[log_idx, slot] = phys_idx
        replica_cnt[log_idx] += 1
    load_view = torch.zeros(8 + num_redundant, dtype=torch.int64, device="cuda")
    moe_eplb.experts.set_eplb_state(
        moe_layer_idx=0,
        expert_load_view=load_view,
        logical_to_physical_map=log_to_phys,
        logical_replica_count=replica_cnt,
    )

    x = torch.randn(64, hidden_size, device="cuda", dtype=torch.bfloat16)
    scores = torch.randn(64, 8, device="cuda").sigmoid()
    topk_weights, topk_ids = scores.topk(cfg.num_experts_per_tok, dim=-1)
    topk_weights *= cfg.routed_scaling_factor / topk_weights.sum(-1, keepdim=True)
    # Ensure logical experts 0 and 1 (which have replicas at 8 and 9) receive traffic.
    topk_ids[:16, 0] = 0
    topk_ids[16:32, 0] = 1

    out_ref = moe_ref.experts(x, topk_weights, topk_ids)
    out_eplb = moe_eplb.experts(x, topk_weights, topk_ids)
    torch.testing.assert_close(out_eplb, out_ref, rtol=1e-2, atol=1e-2)
    assert int(load_view[8:].sum().item()) > 0
    weights_views = moe_eplb.experts.get_expert_weights()
    assert all(
        w.shape[0] == 8 + num_redundant and w.is_contiguous() for w in weights_views
    )


def test_minimax_m3_causal_lm_and_vl_register_with_eplb(dist_init, tmp_path):
    """`MiniMaxM3SparseForCausalLM` and `MiniMaxM3SparseForConditionalGeneration`
    expose `MixtureOfExperts` under `--enable-eplb`."""
    from transformers import MiniMaxM3VLConfig, MiniMaxM3VLTextConfig
    from vllm.config import (
        ModelConfig,
        ParallelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.config.eplb import EPLBConfig
    from vllm.config.kernel import KernelConfig
    from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
    from vllm.model_executor.models.interfaces import (
        get_mixture_of_experts_model,
        is_mixture_of_experts,
    )
    from vllm.models.minimax_m3.nvidia.model import (
        MiniMaxM3SparseForCausalLM,
        MiniMaxM3SparseForConditionalGeneration,
    )

    if not current_platform.is_device_capability_family(100):
        pytest.skip("DeepGEMM NVFP4 MegaMoE requires SM100")

    text_cfg = MiniMaxM3VLTextConfig(
        vocab_size=1024,
        hidden_size=512,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=128,
        num_local_experts=8,
        num_experts_per_tok=2,
        layer_types=["full_attention", "full_attention"],
        mlp_layer_types=["dense", "sparse"],
    )
    MiniMaxM3VLConfig(
        architectures=["MiniMaxM3SparseForConditionalGeneration"],
        text_config=text_cfg.to_dict(),
        vision_config={
            "hidden_size": 64,
            "intermediate_size": 128,
            "depth": 1,
            "num_heads": 2,
        },
    ).save_pretrained(tmp_path)
    model_cfg = ModelConfig(
        model=str(tmp_path),
        tokenizer=str(tmp_path),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=512,
    )

    def build_vllm_config(
        enable_eplb: bool, num_redundant: int = 0, elastic: bool = False
    ) -> VllmConfig:
        vcfg = VllmConfig(
            model_config=model_cfg,
            kernel_config=KernelConfig(moe_backend="deep_gemm_mega_moe"),
            parallel_config=ParallelConfig(
                enable_expert_parallel=True,
                enable_eplb=enable_eplb,
                enable_elastic_ep=elastic,
                eplb_config=EPLBConfig(num_redundant_experts=num_redundant),
            ),
        )
        vcfg.quant_config = ModelOptMxFp8Config(
            is_checkpoint_mxfp8_serialized=True,
            kv_cache_quant_algo=None,
            exclude_modules=[],
            moe_quant_algo="NVFP4",
        )
        vcfg.scheduler_config.max_num_batched_tokens = 256
        return vcfg

    vcfg_off = build_vllm_config(enable_eplb=False)
    with set_current_vllm_config(vcfg_off), torch.device("cuda"):
        model_off = MiniMaxM3SparseForCausalLM(vllm_config=vcfg_off)
    assert not is_mixture_of_experts(model_off)
    assert get_mixture_of_experts_model(model_off) is None

    vcfg_on = build_vllm_config(enable_eplb=True, num_redundant=2)
    with set_current_vllm_config(vcfg_on), torch.device("cuda"):
        vl_on = MiniMaxM3SparseForConditionalGeneration(vllm_config=vcfg_on)
    lm_on = get_mixture_of_experts_model(vl_on)
    assert lm_on is vl_on.get_language_model()
    assert is_mixture_of_experts(lm_on)
    assert lm_on.num_moe_layers == 1
    assert lm_on.num_logical_experts == 8
    assert lm_on.num_redundant_experts == 2
    assert lm_on.num_physical_experts == 10
    assert lm_on.num_local_physical_experts == 10

    vcfg_elastic = build_vllm_config(enable_eplb=True, elastic=True)
    with (
        pytest.raises(NotImplementedError, match="elastic EP"),
        set_current_vllm_config(vcfg_elastic),
        torch.device("cuda"),
    ):
        MiniMaxM3SparseForCausalLM(vllm_config=vcfg_elastic)
    with pytest.raises(NotImplementedError):
        lm_on.update_physical_experts_metadata(12, 12)


def test_minimax_m3_fused_moe_allows_uneven_ep_when_eplb_disabled(
    dist_init, monkeypatch
):
    """FusedMoE allows `num_experts % ep_size != 0` when `--enable-eplb` is off,
    and rejects it via `FusedMoEFactory` only when `--enable-eplb` is on."""
    import vllm.distributed.parallel_state as parallel_state
    from transformers import MiniMaxM3VLTextConfig
    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.models.minimax_m3.nvidia.model import MiniMaxM3MoE

    from tests.single_rank_group import SingleRankGroup

    class _ThreeRankEpGroup(SingleRankGroup):
        world_size = 3
        rank_in_group = 2
        is_first_rank = False

        def rank(self) -> int:
            return 2

        def size(self) -> int:
            return 3

    ep_group = _ThreeRankEpGroup()
    monkeypatch.setattr(parallel_state, "_EP", ep_group)
    monkeypatch.setattr(parallel_state, "_DP", ep_group)

    text_cfg = MiniMaxM3VLTextConfig(
        hidden_size=512,
        intermediate_size=256,
        num_local_experts=8,
        num_experts_per_tok=2,
    )

    def make_moe(enable_eplb: bool) -> MiniMaxM3MoE:
        vcfg = VllmConfig(
            parallel_config=ParallelConfig(
                data_parallel_size=3,
                enable_expert_parallel=True,
                enable_eplb=enable_eplb,
            )
        )
        vcfg.scheduler_config.max_num_batched_tokens = 256
        with set_current_vllm_config(vcfg), torch.device("meta"):
            return MiniMaxM3MoE(text_cfg, layer_id=0, use_mega_moe=False)

    moe_off = make_moe(enable_eplb=False)
    assert moe_off.n_physical_experts == 8
    assert (
        moe_off.n_local_physical_experts
        == moe_off.experts.routed_experts.local_num_experts
        == 2
    )

    with pytest.raises(ValueError, match="even distribution of experts"):
        make_moe(enable_eplb=True)
