# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import pytest
import torch
import torch.nn.functional as F

from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm.config import DeviceConfig, ModelConfig, VllmConfig, set_current_vllm_config
from vllm.exceptions import VLLMValidationError
from vllm.model_executor.layers.mamba.abstract import get_kv_cache_checkpoint_alignment
from vllm.model_executor.layers.mamba.gdn.gated_delta_product import (
    GatedDeltaProductAttention,
)
from vllm.model_executor.models.dory2 import (
    Dory2LoopConditioning,
    Dory2LoopSeam,
    fold_loop_conditioning,
)
from vllm.transformers_utils.configs.dory2 import (
    Dory2Config,
)


@pytest.mark.parametrize("seam", [False, True])
@torch.no_grad()
def test_loop_table_reload_preserves_captured_storage(seam):
    config = Dory2Config(
        hidden_size=8,
        loop_conditioning_hidden_size=4,
        loop_adapter_rank=0,
        n_recurrent_loops=2,
    )
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        module = (
            Dory2LoopSeam(config) if seam else Dory2LoopConditioning(config, "test")
        )
    steps = [0, 1, 0, 1, 2]
    conds = [torch.randn(4) for _ in steps]
    if isinstance(module, Dory2LoopSeam):
        module.update(conds, steps)
    else:
        module.update(conds)
    captured_table = module.table.view_as(module.table)
    before = captured_table.clone()
    pointer = captured_table.data_ptr()
    head = module.entry_beta if seam else module.beta_head
    head.bias.add_(1)
    if isinstance(module, Dory2LoopSeam):
        module.update(conds, steps)
    else:
        module.update(conds)
    assert module.table.data_ptr() == pointer
    torch.testing.assert_close(captured_table, module.table)
    torch.testing.assert_close(captured_table[:, 8:16], before[:, 8:16] + 1)
    assert "table" not in module.state_dict()


@override_parallel_groups(SingleRankGroup())
def test_gdp_loop_caches_share_layout_and_checkpoint_alignment(tmp_path):
    config = Dory2Config(
        architectures=["Dory2ForCausalLM"],
        hidden_size=128,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
    )
    config.save_pretrained(tmp_path)
    vllm_config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path), skip_tokenizer_init=True, max_model_len=128
        ),
        device_config=DeviceConfig(device="cpu"),
    )
    vllm_config.cache_config.mamba_block_size = 128
    with set_current_vllm_config(vllm_config):
        layer = GatedDeltaProductAttention(
            config,
            vllm_config,
            cache_prefixes=["model.layers.0.mixer", "model.layers.0.loop1"],
        )
    caches = list(vllm_config.compilation_config.static_forward_context.values())
    assert len(caches) == 2
    assert get_kv_cache_checkpoint_alignment(vllm_config) == 128
    spec = layer.get_kv_cache_spec(vllm_config)
    for cache in caches:
        assert cache.get_cache_checkpoint_alignment() == 64
        assert cache.get_kv_cache_spec(vllm_config) == spec
        assert cache.get_state_shape() == ((3, 896), (4, 32, 64))


@pytest.mark.parametrize("rank", [0, 4])
def test_fold_loop_conditioning_matches_conditioned_sublayer(rank):
    """Fold scale, shift, adapter and gate without a vLLM engine or device setup."""
    generator = torch.Generator().manual_seed(0)

    def rand(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.float64)

    hidden, inner = 8, 12
    w_in, w_out, x = rand(inner, hidden), rand(hidden, inner), rand(3, hidden)
    up, down = (rand(hidden, rank), rand(rank, hidden)) if rank else (None, None)
    for _ in range(5):
        scale, shift, gate, adapter_gate = (
            rand(hidden),
            rand(hidden),
            rand(hidden),
            rand(rank),
        )
        conditioned = scale * x + shift
        if rank:
            conditioned = conditioned + F.linear(
                adapter_gate * F.linear(conditioned, down), up
            )
        expected = gate * F.linear(F.relu(F.linear(conditioned, w_in)).square(), w_out)
        folded_in, bias, folded_out = fold_loop_conditioning(
            w_in, w_out, scale, shift, gate, adapter_gate if rank else None, up, down
        )
        actual = F.linear(F.relu(F.linear(x, folded_in, bias)).square(), folded_out)
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("fmt", ["NVFP4", "MXFP8"])
def test_packed_linear_rejects_unsupported_platform(monkeypatch, fmt):
    from vllm.model_executor.layers.quantization.utils import (
        marlin_utils_fp4,
        marlin_utils_fp8,
    )
    from vllm.model_executor.models.dory2 import install_packed_linear
    from vllm.platforms.cpu import CpuPlatform

    utils = marlin_utils_fp4 if fmt == "NVFP4" else marlin_utils_fp8
    monkeypatch.setattr(utils, "current_platform", CpuPlatform())
    layer = torch.nn.Linear(128, 64, bias=False)
    with pytest.raises(ValueError, match=rf"{fmt}.*Marlin"):
        install_packed_linear(layer, fmt)
    assert layer.weight.shape == (64, 128)


@torch.no_grad()
def test_fold_reads_packed_and_split_matrices():
    """Recover mixed projection rows through real kernels, including tile padding."""
    from vllm.model_executor.models.dory2 import (
        SplitProjection,
        dense_weight,
        install_packed_linear,
    )

    split = SplitProjection(("q", "k", "v"), (7, 13, 5), 128).to(
        device="cuda", dtype=torch.bfloat16
    )
    expected = []
    for part, fmt in zip(split.parts.values(), ("NVFP4", "MXFP8", "BF16")):
        n, k = part.weight.shape
        if fmt == "BF16":
            part.weight.fill_(0.25)
            expected.append(part.weight)
            continue
        install_packed_linear(part, fmt)
        codes = torch.arange(n * k, device="cuda").reshape(n, k)
        if fmt == "NVFP4":
            codes = codes.remainder(16)
            part.weight.copy_(codes[:, ::2] | (codes[:, 1::2] << 4))
            values = torch.tensor(
                [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
                device="cuda",
            )[codes]
            scales = (
                torch.arange(n, device="cuda")[:, None] + torch.arange(8, device="cuda")
            ).remainder(4).float() + 1
            part.weight_scale.copy_(scales)
            part.weight_scale_2.fill_(0.5)
            expected.append(
                (values * scales.repeat_interleave(16, -1) * 0.5).bfloat16()
            )
        else:
            values = codes.remainder(7).float()
            part.weight.copy_(values)
            scales = torch.arange(125, 129, device="cuda").expand(n, -1)
            part.weight_scale.copy_(scales)
            expected.append(
                (
                    values * torch.exp2(scales.float() - 127).repeat_interleave(32, -1)
                ).bfloat16()
            )
        part.quant_method.process_weights_after_loading(part)
    torch.testing.assert_close(dense_weight(split), torch.cat(expected), rtol=0, atol=0)


def _cache_layout(model):
    from vllm.model_executor.layers.attention import Attention
    from vllm.model_executor.layers.mamba.abstract import MambaBase

    return (
        sum(isinstance(m, Attention) for m in model.modules()),
        sum(isinstance(m, MambaBase) for m in model.modules()),
    )


@pytest.mark.usefixtures("enable_pickle")
@pytest.mark.parametrize("cache_mode", ["per_loop", "last_loop"])
@pytest.mark.parametrize("gdp_dims", [(64, 32), (128, 64)])
def test_loop_cache_modes(vllm_runner, tmp_path, cache_mode, gdp_dims):
    """Last-loop attention must retain independent GDP state through decoding."""
    from vllm import SamplingParams

    Dory2Config(
        architectures=["Dory2ForCausalLM"],
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        n_input_layers=0,
        n_recurrent_layers=2,
        n_output_layers=0,
        n_recurrent_loops=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=gdp_dims[0],
        linear_value_head_dim=gdp_dims[1],
        loop_conditioning_hidden_size=8,
        loop_adapter_rank=0,
    ).save_pretrained(tmp_path)
    with vllm_runner(
        str(tmp_path),
        load_format="dummy",
        skip_tokenizer_init=True,
        dtype="bfloat16",
        enforce_eager=True,
        max_model_len=64,
        max_num_seqs=2,
        enable_prefix_caching=False,
        hf_overrides={"recurrent_kv_cache_mode": cache_mode},
    ) as runner:
        outputs = runner.llm.generate(
            [{"prompt_token_ids": [1, 2, 3]}, {"prompt_token_ids": [4, 5]}],
            SamplingParams(temperature=0, max_tokens=4, ignore_eos=True, logprobs=1),
        )
        for output in outputs:
            completion = output.outputs[0]
            assert len(completion.token_ids) == 4
            assert all(
                torch.isfinite(torch.tensor(step[token].logprob))
                for token, step in zip(completion.token_ids, completion.logprobs)
            )
        attention_caches = 2 if cache_mode == "per_loop" else 1
        assert runner.apply_model(_cache_layout) == [(attention_caches, 2)]


def _set_test_weights(model):
    """Give a dummy-loaded model non-trivial weights, the same for every engine."""
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim >= 2:
                value = torch.randn(param.shape, generator=generator)
                param.copy_(value * 0.5 / param.shape[-1] ** 0.5)
            elif "norm" in name:
                param.fill_(1.0)
        model.process_weights_after_loading()


def _folded_matrix_error(model):
    """Largest relative error of a folded projection against the conditioned one
    (0.0 when the loop conditioning is not folded)."""
    worst = 0.0
    stages = model.model.stages
    with torch.no_grad():
        for stage in (*stages.loops, stages.output_block):
            for layer, folded in zip(stage.layers, stage.folded or ()):
                assert getattr(layer.mixer, "stash", None) is None
                w_in, w_out = layer.fold_weights()
                x = torch.randn(4, w_in.shape[1], device=w_in.device, dtype=w_in.dtype)
                y = torch.randn(4, w_out.shape[1], device=w_in.device, dtype=w_in.dtype)
                rows = torch.full((4,), folded.row, device=w_in.device)
                conditioned, gate = layer.loop_conditioning(x, rows)
                folded_in = F.linear(x, folded.w_in, folded.b_in)
                pairs = [
                    (F.linear(conditioned, w_in), folded_in),
                    (gate * F.linear(y, w_out), F.linear(y, folded.w_out)),
                ]
                for expected, actual in pairs:
                    error = (actual.float() - expected.float()).norm()
                    worst = max(worst, (error / expected.float().norm()).item())
    return worst


@pytest.mark.usefixtures("enable_pickle")
@pytest.mark.parametrize(
    "precision,enforce_eager,cache_mode",
    [
        ("BF16", True, "per_loop"),
        ("BF16", False, "per_loop"),
        ("BF16", True, "last_loop"),
        ("BF16", False, "last_loop"),
        ("NVFP4", True, "per_loop"),
        ("NVFP4", False, "last_loop"),
        pytest.param("NVFP4", False, "per_loop", marks=pytest.mark.slow_test),
        pytest.param("NVFP4", True, "last_loop", marks=pytest.mark.slow_test),
    ],
)
def test_folded_loop_conditioning_matches_conditioned_model(
    vllm_runner, tmp_path, precision, cache_mode, enforce_eager
):
    """Compare folded inference with conditioning, including the packed loader."""
    from tests.models.utils import check_logprobs_close
    from vllm import SamplingParams
    from vllm.inputs import PromptType

    packed = precision == "NVFP4"
    prompts: list[PromptType]
    if packed:
        model = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4"
        prompts = ["The capital of France is", "Compute 12 + 30. The answer is"]
    else:
        Dory2Config(
            architectures=["Dory2ForCausalLM"],
            vocab_size=64,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=8,
            layer_types=[
                "linear_attention",
                "mlp",
                "linear_attention",
                "full_attention",
                "mlp",
                "mlp",
                "full_attention",
                "linear_attention",
            ],
            n_input_layers=2,
            n_recurrent_layers=3,
            n_output_layers=3,
            n_recurrent_loops=3,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=64,
            linear_num_value_heads=4,
            linear_num_key_heads=2,
            linear_key_head_dim=64,
            linear_value_head_dim=32,
            loop_conditioning_hidden_size=8,
            loop_adapter_rank=8,
        ).save_pretrained(tmp_path)
        model = str(tmp_path)
        prompts = [{"prompt_token_ids": [1, 2, 3]}, {"prompt_token_ids": [4, 5]}]
    params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True, logprobs=5)
    results = []
    for fold in (False, True):
        with vllm_runner(
            model,
            load_format="auto" if packed else "dummy",
            skip_tokenizer_init=not packed,
            dtype="bfloat16",
            enforce_eager=enforce_eager,
            max_model_len=64,
            max_num_seqs=2,
            kv_cache_memory_bytes=1 << 30,
            enable_prefix_caching=False,
            hf_overrides={
                "recurrent_kv_cache_mode": cache_mode,
                "fold_loop_conditioning": fold,
            },
        ) as runner:
            if not packed:
                runner.apply_model(_set_test_weights)
            errors = runner.apply_model(_folded_matrix_error)
            # A folded matrix is rounded to bfloat16 once, so it differs slightly
            # from the conditioned projection; an unfolded engine has none.
            assert all(0 <= e < 0.05 for e in errors) if fold else errors == [0.0]
            outputs = runner.llm.generate(prompts, params)
            for output in outputs:
                completion = output.outputs[0]
                assert len(completion.token_ids) == 8
                assert all(
                    torch.isfinite(torch.tensor(step[token].logprob))
                    for token, step in zip(completion.token_ids, completion.logprobs)
                )
            results.append(
                [
                    (
                        list(o.outputs[0].token_ids),
                        o.outputs[0].text,
                        o.outputs[0].logprobs,
                    )
                    for o in outputs
                ]
            )
            if fold:
                with pytest.raises(VLLMValidationError, match="num_loops"):
                    runner.llm.generate(
                        prompts[:1],
                        SamplingParams(max_tokens=1, extra_args={"num_loops": 1}),
                    )
    check_logprobs_close(
        outputs_0_lst=results[0],
        outputs_1_lst=results[1],
        name_0="conditioned",
        name_1="folded",
    )


@pytest.mark.parametrize(
    "precision,enforce_eager,cache_mode",
    [
        # Regular CI covers all pairs; slow cases complete the three-way matrix.
        ("BF16", False, "per_loop"),
        ("BF16", True, "last_loop"),
        ("NVFP4", False, "last_loop"),
        ("NVFP4", True, "per_loop"),
        pytest.param("BF16", False, "last_loop", marks=pytest.mark.slow_test),
        pytest.param("BF16", True, "per_loop", marks=pytest.mark.slow_test),
        pytest.param("NVFP4", False, "per_loop", marks=pytest.mark.slow_test),
        pytest.param("NVFP4", True, "last_loop", marks=pytest.mark.slow_test),
    ],
)
def test_mixed_request_loops_match_separate_requests(
    vllm_runner, cache_mode, enforce_eager, precision
):
    """A graph for batch budget 3 must not run the engine's maximum budget 4."""
    from tests.models.utils import check_logprobs_close
    from vllm import SamplingParams

    prompts = [
        "The capital of France is",
        "Compute 12 + 30. The answer is",
        "Write a Python function that adds two numbers.",
    ]
    params = [
        SamplingParams(
            temperature=0,
            max_tokens=16,
            ignore_eos=True,
            logprobs=5,
            extra_args={"num_loops": count},
        )
        for count in (1, 2, 3)
    ]
    with vllm_runner(
        f"nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-{precision}",
        dtype="bfloat16",
        max_model_len=512,
        max_num_seqs=4,
        max_num_batched_tokens=256,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        enforce_eager=enforce_eager,
        compilation_config={"cudagraph_capture_sizes": [1, 2, 4]},
        hf_overrides={"recurrent_kv_cache_mode": cache_mode},
    ) as runner:
        fixed = [
            runner.llm.generate([prompt], param)[0]
            for prompt, param in zip(prompts, params)
        ]
        mixed = runner.llm.generate(prompts, params)

        def results(outputs):
            return [
                (list(o.outputs[0].token_ids), o.outputs[0].text, o.outputs[0].logprobs)
                for o in outputs
            ]

        check_logprobs_close(
            outputs_0_lst=results(fixed),
            outputs_1_lst=results(mixed),
            name_0="separate",
            name_1="mixed",
        )

    with vllm_runner(
        f"nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-{precision}",
        dtype="bfloat16",
        max_model_len=512,
        max_num_seqs=4,
        max_num_batched_tokens=256,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        enforce_eager=enforce_eager,
        compilation_config={"cudagraph_capture_sizes": [1, 2, 4]},
        hf_overrides={"recurrent_kv_cache_mode": cache_mode, "n_recurrent_loops": 2},
    ) as runner:
        from copy import deepcopy

        fixed_params = deepcopy(params[1])
        fixed_params.extra_args = None
        fixed_engine = runner.llm.generate([prompts[1]], fixed_params)
        check_logprobs_close(
            outputs_0_lst=results(fixed_engine),
            outputs_1_lst=results([mixed[1]]),
            name_0="fixed engine",
            name_1="request budget",
        )


@pytest.mark.parametrize("cache_mode", ["per_loop", "last_loop"])
def test_request_loops_isolate_prefixes_at_engine_admission(
    vllm_runner, monkeypatch, cache_mode
):
    """Cache keys depend on the budget even when a frontend supplies its own hashes."""
    import time

    from vllm import SamplingParams
    from vllm.v1.engine import EngineCoreRequest

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    def params(count):
        return SamplingParams(
            temperature=0,
            max_tokens=4,
            ignore_eos=True,
            extra_args={"num_loops": count},
            logprobs=5,
        )

    with vllm_runner(
        "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16",
        dtype="bfloat16",
        max_model_len=1024,
        max_num_seqs=2,
        max_num_batched_tokens=256,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        enforce_eager=True,
        hf_overrides={"recurrent_kv_cache_mode": cache_mode},
    ) as runner:
        tokens = runner.llm.get_tokenizer().encode(
            "Explain the scientific observations. " * 100
        )[:401]
        prompt = {"prompt_token_ids": tokens, "cache_salt": "caller"}
        outputs = [runner.llm.generate([prompt], params(k))[0] for k in (1, 1, 2, 2)]
        hits = [o.num_cached_tokens for o in outputs]
        assert hits[0] == hits[2] == 0
        assert hits[1] > 0 and hits[3] > 0
        # In last_loop mode, earlier loops reuse the final loop's cached KV,
        # so cold and warm prefixes can yield different log probabilities.
        if cache_mode == "per_loop":
            from tests.models.utils import check_logprobs_close

            def result(o):
                c = o.outputs[0]
                return (list(c.token_ids), c.text, c.logprobs)

            check_logprobs_close(
                outputs_0_lst=[result(outputs[0]), result(outputs[2])],
                outputs_1_lst=[result(outputs[1]), result(outputs[3])],
                name_0="cold prefix",
                name_1="warm prefix",
            )
        core = runner.llm.llm_engine.engine_core.engine_core

        def request(count, hashes=None, salt=None):
            return EngineCoreRequest(
                request_id=f"budget-{count}",
                prompt_token_ids=tokens,
                sampling_params=params(count),
                pooling_params=None,
                mm_features=None,
                arrival_time=time.time(),
                lora_request=None,
                cache_salt=salt,
                data_parallel_rank=None,
                block_hashes=hashes,
            )

        baseline, _ = core.preprocess_add_request(request(4))
        supplied_hashes = list(baseline.block_hashes)
        default_request = request(4, supplied_hashes)
        default_admitted, _ = core.preprocess_add_request(default_request)
        assert default_request.block_hashes is supplied_hashes
        assert default_admitted.block_hashes == baseline.block_hashes
        incoming = request(1, supplied_hashes)
        admitted, _ = core.preprocess_add_request(incoming)
        assert incoming.block_hashes is None
        assert admitted.block_hashes and admitted.block_hashes != baseline.block_hashes

        # A caller-provided salt can match the generated salt for another budget.
        salted, _ = core.preprocess_add_request(request(4, salt=admitted.cache_salt))
        assert salted.block_hashes != admitted.block_hashes
        assert salted.block_hashes != baseline.block_hashes

        for invalid in (True, 0, 5, "2"):
            with pytest.raises(VLLMValidationError, match="num_loops"):
                core.preprocess_add_request(request(invalid))
            with pytest.raises(VLLMValidationError, match="num_loops"):
                runner.llm.generate(["test"], params(invalid))


@pytest.mark.parametrize(
    "case,match",
    [
        ("shape", "shape/dtype"),
        ("dtype", "shape/dtype"),
        ("missing", "Incomplete checkpoint"),
        ("duplicate", "Duplicate source tensor"),
        ("unknown", "Unexpected checkpoint tensor"),
    ],
)
def test_packed_loader_rejects_inconsistent_tensors(case, match):
    from vllm.model_executor.models.dory2 import _load_per_matrix_weights

    module = torch.nn.Linear(16, 8, dtype=torch.bfloat16)
    tensors = [(name, torch.ones_like(p)) for name, p in module.named_parameters()]
    if case == "shape":
        tensors[0] = ("weight", torch.ones(8, 8, dtype=torch.bfloat16))
    elif case == "dtype":
        tensors[0] = ("weight", tensors[0][1].float())
    elif case == "missing":
        tensors.pop()
    elif case == "duplicate":
        tensors.append(tensors[0])
    else:
        tensors.append(("missing.weight", tensors[0][1]))
    with pytest.raises(ValueError, match=match):
        _load_per_matrix_weights(module, tensors)


@pytest.mark.parametrize(
    "allocation,match",
    [
        (None, "allocation file was not found"),
        ({"formats": []}, "formats mapping"),
        ({"formats": {"model.layers.0.mixer.up_proj.weight": "FP3"}}, "Unsupported"),
        ({"formats": {"missing.weight": "NVFP4"}}, "only pack linear matrix weights"),
    ],
)
def test_packed_model_rejects_invalid_allocation(
    dist_init, tmp_path, allocation, match
):
    import json

    from vllm.config import ModelConfig
    from vllm.model_executor.models.dory2 import (
        Dory2ForCausalLM,
    )

    Dory2Config(
        architectures=["Dory2ForCausalLM"],
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        layer_types=["mlp"],
        n_input_layers=0,
        n_recurrent_layers=1,
        n_output_layers=0,
        n_recurrent_loops=1,
        loop_conditioning_hidden_size=8,
        loop_adapter_rank=0,
        per_tensor_quantization={"version": 1, "allocation": "allocation.json"},
    ).save_pretrained(tmp_path)
    if allocation is not None:
        (tmp_path / "allocation.json").write_text(json.dumps(allocation))
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path),
            skip_tokenizer_init=True,
            dtype="bfloat16",
            max_model_len=64,
            enforce_eager=True,
        )
    )
    with set_current_vllm_config(config), pytest.raises(ValueError, match=match):
        Dory2ForCausalLM(vllm_config=config)


def test_folded_model_rejects_tensor_parallelism(dist_init, tmp_path):
    from vllm.config import ModelConfig, ParallelConfig
    from vllm.model_executor.models.dory2 import (
        Dory2ForCausalLM,
    )

    Dory2Config(
        architectures=["Dory2ForCausalLM"],
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        layer_types=["mlp"],
        n_input_layers=0,
        n_recurrent_layers=1,
        n_output_layers=0,
        n_recurrent_loops=1,
        loop_conditioning_hidden_size=8,
        loop_adapter_rank=0,
        fold_loop_conditioning=True,
    ).save_pretrained(tmp_path)
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path),
            skip_tokenizer_init=True,
            dtype="bfloat16",
            max_model_len=64,
            enforce_eager=True,
        ),
        parallel_config=ParallelConfig(tensor_parallel_size=2),
    )
    with set_current_vllm_config(config), pytest.raises(ValueError, match="TP=1"):
        Dory2ForCausalLM(vllm_config=config)
