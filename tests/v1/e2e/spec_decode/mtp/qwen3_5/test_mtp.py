# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import json
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tests.models.utils import check_logprobs_close
from tests.utils import RemoteOpenAIServer, multi_gpu_marks, single_gpu_only
from vllm import SamplingParams, TokensPrompt
from vllm.model_executor.model_loader.weight_utils import download_weights_from_hf
from vllm.platforms import current_platform
from vllm.utils.flashinfer import supports_trtllm_attention
from vllm.v1.metrics.reader import Vector

from ...utils import (
    assert_request_outputs_match,
    compute_acceptance_len,
    compute_acceptance_rate,
    get_spec_decode_metric_value,
    get_test_prompts,
)
from .._correctness import check_mtp_correctness

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner


class MTPInputRecorder:
    """Worker extension that observes draft inputs without changing them."""

    model_runner: "GPUModelRunner"

    def start_mtp_input_recording(self) -> None:
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed
        from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.speculator import (
            MultiModuleMTPSpeculator,
        )

        speculator = self.model_runner.speculator
        assert isinstance(speculator, MultiModuleMTPSpeculator)
        last_token_indices = speculator.last_token_indices
        self.mtp_inputs: list[tuple[list[int], list[int]]] = []

        def record_inputs(_module, _args, kwargs):
            if kwargs["spec_step_idx"] == 0:
                with gpu_sync_allowed():
                    count = int(last_token_indices[0].item()) + 1
                    ids = kwargs["input_ids"][:count].tolist()
                    positions = kwargs["positions"][:count].tolist()
                assert all(p >= 0 for p in positions), (
                    f"Invalid MTP replay inputs: ids={ids}, positions={positions}"
                )
                self.mtp_inputs.append((ids, positions))

        self.mtp_input_hook = speculator.model.register_forward_pre_hook(
            record_inputs, with_kwargs=True
        )

    def read_mtp_inputs(self) -> list[tuple[list[int], list[int]]]:
        self.mtp_input_hook.remove()
        return self.mtp_inputs


def _add_random_mtp_module(model_name: str, path: Path) -> Path:
    """Copy of `model_name` with a second MTP module of random weights."""
    src = Path(download_weights_from_hf(model_name, None, allow_patterns=["*"]))
    for file in src.iterdir():
        if file.name not in ("config.json", "model.safetensors.index.json"):
            (path / file.name).symlink_to(file)
    config = json.loads((src / "config.json").read_text())
    config["text_config"]["mtp_num_hidden_layers"] = 2
    (path / "config.json").write_text(json.dumps(config))

    index = json.loads((src / "model.safetensors.index.json").read_text())
    generator = torch.Generator().manual_seed(0)
    module_1 = {}
    for name, shard in index["weight_map"].items():
        if name.startswith("mtp.layers.0."):
            with safe_open(src / shard, framework="pt") as f:
                weight = f.get_tensor(name)
            module_1[name.replace("layers.0.", "layers.1.")] = torch.randn(
                weight.shape, generator=generator
            ).to(weight.dtype)
    save_file(module_1, path / "mtp_module_1.safetensors")
    index["weight_map"].update(dict.fromkeys(module_1, "mtp_module_1.safetensors"))
    (path / "model.safetensors.index.json").write_text(json.dumps(index))
    return path


@single_gpu_only
def test_mtp_draft_steps_use_their_own_module(
    sampling_config: SamplingParams,
    tmp_path: Path,
    vllm_runner,
):
    """With two MTP modules, draft step 2 must run module 1, also with the
    default drafter CUDA graphs. Module 1 has random weights, so its drafts are
    rejected while module 0's are still accepted."""
    model = _add_random_mtp_module("Qwen/Qwen3.5-0.8B-Base", tmp_path)
    with vllm_runner(
        str(model),
        block_size=None,
        enable_chunked_prefill=None,
        max_model_len=2048,
        limit_mm_per_prompt={"image": 0, "video": 0},
        speculative_config={
            "method": "mtp",
            "num_speculative_tokens": 2,
            # Also covers get_top_tokens(..., spec_step_idx) on this path.
            "use_local_argmax_reduction": True,
        },
        disable_log_stats=False,
    ) as runner:
        runner.llm.chat(get_test_prompts(mm_enabled=False), sampling_config)
        metrics = runner.llm.get_metrics()

    num_drafts = get_spec_decode_metric_value(metrics, "vllm:spec_decode_num_drafts")
    accepted_per_pos = next(
        m.values
        for m in metrics
        if isinstance(m, Vector)
        and m.name == "vllm:spec_decode_num_accepted_tokens_per_pos"
    )
    step_1, step_2 = (accepted / num_drafts for accepted in accepted_per_pos)
    assert step_1 > 0.3, f"module 0 acceptance {step_1:.3f}"
    assert step_2 < 0.05, f"module 1 acceptance {step_2:.3f}: module 0 was reused"


def _drop_mtp_weights(model_name: str, path: Path) -> Path:
    """Copy of `model_name` without its `mtp.*` tensors."""
    src = Path(download_weights_from_hf(model_name, None, allow_patterns=["*"]))
    index = json.loads((src / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    for file in src.iterdir():
        if file.name not in shards | {"model.safetensors.index.json"}:
            (path / file.name).symlink_to(file)
    index["weight_map"] = {
        n: s for n, s in index["weight_map"].items() if not n.startswith("mtp.")
    }
    for shard in shards:
        with safe_open(src / shard, framework="pt") as f:
            kept = {
                n: f.get_tensor(n) for n, s in index["weight_map"].items() if s == shard
            }
        save_file(kept, path / shard, metadata={"format": "pt"})
    (path / "model.safetensors.index.json").write_text(json.dumps(index))
    return path


@single_gpu_only
def test_mtp_without_mtp_weights_fails_to_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, vllm_runner
):
    """Quantized models skip the strict unloaded-weights check, so a checkpoint
    whose `mtp.*` tensors were dropped must still fail instead of drafting with
    uninitialized MTP weights."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    model = _drop_mtp_weights("Qwen/Qwen3.5-0.8B-Base", tmp_path)
    with (
        pytest.raises(ValueError, match=r"needs the checkpoint's `mtp\.\*` weights"),
        vllm_runner(
            str(model),
            quantization="fp8",
            max_model_len=2048,
            limit_mm_per_prompt={"image": 0, "video": 0},
            speculative_config={"method": "mtp", "num_speculative_tokens": 1},
        ),
    ):
        pass


@single_gpu_only
def test_multi_module_mtp_reused_slot_has_only_current_request_inputs(
    tmp_path: Path,
    vllm_runner,
):
    """A short request must not re-prefill its slot's previous occupant."""
    model = _add_random_mtp_module("Qwen/Qwen3.5-0.8B-Base", tmp_path)
    with vllm_runner(
        str(model),
        block_size=None,
        max_model_len=256,
        max_num_seqs=1,
        enable_prefix_caching=False,
        enforce_eager=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
        worker_extension_cls=f"{__name__}.MTPInputRecorder",
        speculative_config={
            "method": "mtp",
            "num_speculative_tokens": 4,
            "rejection_sample_method": "synthetic",
            "synthetic_acceptance_rates": [0.0] * 4,
        },
    ) as runner:
        llm = runner.llm
        llm.generate(
            [TokensPrompt(prompt_token_ids=list(range(9001, 9007)))],
            SamplingParams(
                temperature=0,
                max_tokens=8,
                ignore_eos=True,
                allowed_token_ids=[9007],
            ),
        )
        llm.collective_rpc("start_mtp_input_recording")
        output = llm.generate(
            [TokensPrompt(prompt_token_ids=[5000, 5001])],
            SamplingParams(
                temperature=0,
                max_tokens=8,
                ignore_eos=True,
                allowed_token_ids=[42],
            ),
        )[0]
        (draft_inputs,) = llm.collective_rpc("read_mtp_inputs")
        assert [tuple(item) for item in draft_inputs[:2]] == [
            ([5001, 42], [0, 1]),
            ([5001, 42, 42], [0, 1, 2]),
        ]
        assert list(output.outputs[0].token_ids) == [42] * 8


@pytest.mark.parametrize(
    ["model_setup", "mm_enabled", "expected_accuracy_threshold"],
    [
        (
            ("mtp", "Qwen/Qwen3.5-0.8B-Base", 1, None),
            False,
            0.20,
        ),  # hybrid + MTP, ref: ~34%-35%
    ],
    ids=["qwen3_5-hybrid"],
)
@single_gpu_only
def test_mtp_correctness(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
    model_setup: tuple[str, str, int, str | None],
    mm_enabled: bool,
    expected_accuracy_threshold: float,
    vllm_runner,
):
    check_mtp_correctness(
        monkeypatch,
        sampling_config,
        model_setup,
        mm_enabled,
        expected_accuracy_threshold,
        vllm_runner,
    )


@single_gpu_only
def test_mtp_draft_temperature_scale_preserves_greedy_target(vllm_runner):
    """Scaling draft temperatures preserves greedy target tokens and logprobs."""
    model = "Qwen/Qwen3.5-0.8B-Base"
    prompts = [
        "The capital of France is",
        "Write a short story about a robot:",
        "Explain why the sky is blue:",
        "The first ten prime numbers are",
    ]
    params = SamplingParams(
        temperature=0, seed=42, max_tokens=32, ignore_eos=True, logprobs=5
    )
    results = {}
    for scale in (None, 0.0, 0.5):
        spec_config = {
            "method": "mtp",
            "model": model,
            "num_speculative_tokens": 3,
            "draft_sample_method": "greedy" if scale is None else "probabilistic",
        }
        if scale is not None:
            spec_config["draft_temperature_scale"] = scale
        with vllm_runner(
            model,
            block_size=None,
            enable_chunked_prefill=None,
            max_model_len=256,
            max_num_seqs=len(prompts),
            speculative_config=spec_config,
            disable_log_stats=False,
            limit_mm_per_prompt={"image": 0, "video": 0},
        ) as runner:
            outputs = runner.llm.generate(prompts, params)
            assert compute_acceptance_rate(runner.llm.get_metrics()) > 0
        results[scale] = [
            (list(o.outputs[0].token_ids), o.outputs[0].text, o.outputs[0].logprobs)
            for o in outputs
        ]
    for scale in (0.0, 0.5):
        check_logprobs_close(
            outputs_0_lst=results[None],
            outputs_1_lst=results[scale],
            name_0="greedy_draft",
            name_1=f"draft_temperature_scale={scale}",
        )


@pytest.mark.parametrize(
    "connector",
    [
        "OffloadingConnector",
        pytest.param(
            "SimpleCPUOffloadConnector",
            marks=pytest.mark.skipif(
                current_platform.is_xpu(),
                reason="SimpleCPUOffloadConnector isn't supported on XPU.",
            ),
        ),
    ],
)
@single_gpu_only
def test_qwen3_5_mtp_prefix_cache_reuses_last_safe_block(
    monkeypatch: pytest.MonkeyPatch,
    vllm_runner,
    connector,
):
    """Enabling a connector preserves MTP local-cache hits and model outputs."""
    sampling_params = SamplingParams(
        temperature=0,
        max_tokens=32,
        logprobs=5,
    )

    monkeypatch.setenv("VLLM_MLA_DISABLE", "1")
    with vllm_runner(
        model_name="Qwen/Qwen3.5-0.8B-Base",
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        max_model_len=2048,
        speculative_config={
            "method": "mtp",
            "num_speculative_tokens": 1,
            "max_model_len": 2048,
        },
        kv_transfer_config={
            "kv_connector": connector,
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "cpu_bytes_to_use": 512 << 20,
            },
        },
        limit_mm_per_prompt={"image": 0, "video": 0},
    ) as runner:
        llm = runner.get_llm()
        assert llm.llm_engine.vllm_config.cache_config.prefix_match_unit is None
        block_size = (
            llm.llm_engine.vllm_config.cache_config.effective_attention_block_size
        )
        assert block_size is not None
        prompt_len = 2 * block_size + 1

        tokenizer = llm.get_tokenizer()
        source = (
            "The following context is intentionally repeated to exercise prefix "
            "caching. " * 300
        ) + "Explain why deterministic inference should be reproducible."
        prompt_token_ids = tokenizer.encode(source)[-prompt_len:]
        assert len(prompt_token_ids) == prompt_len
        prompt = TokensPrompt(prompt_token_ids=prompt_token_ids)

        cold_output = llm.generate([prompt], sampling_params)[0]
        warm_output = llm.generate([prompt], sampling_params)[0]

        assert cold_output.num_cached_tokens == 0
        max_safe_hit = 2 * block_size
        # The hash lookahead holds back only the last prompt token.
        assert warm_output.num_cached_tokens == max_safe_hit

        cold_completion = cold_output.outputs[0]
        warm_completion = warm_output.outputs[0]
        assert cold_completion.token_ids == warm_completion.token_ids
        check_logprobs_close(
            outputs_0_lst=[
                (
                    list(cold_completion.token_ids),
                    cold_completion.text,
                    cold_completion.logprobs,
                )
            ],
            outputs_1_lst=[
                (
                    list(warm_completion.token_ids),
                    warm_completion.text,
                    warm_completion.logprobs,
                )
            ],
            name_0="cold_mtp",
            name_1="warm_mtp",
            always_check_logprobs=True,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "expert_parallel",
    [
        pytest.param(False, id="noep", marks=multi_gpu_marks(num_gpus=2)),
        pytest.param(True, id="ep", marks=multi_gpu_marks(num_gpus=2)),
    ],
)
async def test_moe_mtp_dp_survives_idle_transitions(expert_parallel: bool):
    """An idle DP replica must preserve the target's MTP query-length agreement."""
    model = "Qwen/Qwen3.6-35B-A3B-FP8"
    args = [
        "--served-model-name",
        "moe-mtp-dp",
        "--load-format",
        "dummy",
        "--hf-overrides",
        json.dumps(
            {
                "text_config": {
                    "num_hidden_layers": 4,
                    "layer_types": ["linear_attention"] * 3 + ["full_attention"],
                }
            }
        ),
        "--data-parallel-size",
        "2",
        "--data-parallel-size-local",
        "2",
        "--distributed-executor-backend",
        "mp",
        "--disable-custom-all-reduce",
        "--language-model-only",
        "--attention-backend",
        "TRITON_ATTN",
        "--gdn-prefill-backend",
        "triton",
        "--moe-backend",
        "triton",
        "--no-enable-prefix-caching",
        "--max-model-len",
        "4096",
        "--max-num-batched-tokens",
        "256",
        "--max-num-seqs",
        "32",
        "--gpu-memory-utilization",
        "0.80",
        "--compilation-config",
        '{"cudagraph_mode":"FULL_DECODE_ONLY"}',
        "--speculative-config",
        json.dumps(
            {
                "method": "mtp",
                "num_speculative_tokens": 3,
                "enable_adaptive_verification": True,
                "use_local_argmax_reduction": False,
            }
        ),
    ]
    if expert_parallel:
        args += [
            "--enable-expert-parallel",
            "--all2all-backend",
            "allgather_reducescatter",
        ]
    with RemoteOpenAIServer(
        model,
        args,
        env_dict={
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "VLLM_USE_DEEP_GEMM": "0",
            "VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN": "512",
        },
        max_wait_seconds=900,
    ) as server:
        async with (
            server.get_async_client(timeout=120) as client,
            httpx.AsyncClient(timeout=30) as health,
        ):

            async def generate(index: int):
                response = await client.completions.create(
                    model="moe-mtp-dp",
                    prompt=f"Request {index}: continue.",
                    temperature=0,
                    max_tokens=64,
                    extra_body={
                        "ignore_eos": True,
                        "allowed_token_ids": [42],
                        "return_token_ids": True,
                    },
                )
                assert response.choices[0].token_ids == [42] * 64

            # Shrinking the load leaves a replica idle; the next wave resumes it.
            for count in (32, 1, 8):
                await asyncio.gather(*(generate(i) for i in range(count)))
                response = await health.get(server.url_for("health"))
                assert response.status_code == 200, response.text


@single_gpu_only
def test_mtp_draft_lm_head_quantization(
    sampling_config: SamplingParams,
    vllm_runner,
):
    """A quantized draft copy of the shared lm_head only changes drafting:
    greedy outputs match stock MTP and acceptance stays within 10%."""
    prompts = get_test_prompts(mm_enabled=False)
    results = {}
    quants = [None, "fp8_per_channel"]
    if current_platform.is_cuda():  # NVFP4 needs a CUDA W4A16 kernel.
        quants.append("nvfp4_weight_only")
    for quant in quants:
        with vllm_runner(
            "Qwen/Qwen3.5-0.8B-Base",
            block_size=None,
            enable_chunked_prefill=None,
            max_model_len=2048,
            limit_mm_per_prompt={"image": 0, "video": 0},
            speculative_config={"method": "mtp", "num_speculative_tokens": 3},
            quantization_config={"draft_lm_head": quant} if quant else None,
            disable_log_stats=False,
        ) as runner:
            outputs = runner.llm.chat(prompts, sampling_config)
            results[quant] = (outputs, compute_acceptance_len(runner.llm.get_metrics()))

    ref_outputs, ref_al = results.pop(None)
    for quant, (outputs, al) in results.items():
        assert_request_outputs_match(
            ref_outputs,
            outputs,
            # Not bit-exact: a different acceptance length changes the target's
            # verify batch shapes, which can flip a near-tied greedy token.
            required_matches=int(0.8 * len(ref_outputs)) + 1,
            context=f"draft_lm_head={quant}",
        )
        assert al >= 0.9 * ref_al, (
            f"{quant}: acceptance length {al:.3f} vs {ref_al:.3f}"
        )


@single_gpu_only
@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="nvfp4 needs a CUDA W4A16 kernel"
)
def test_mtp_draft_lm_head_quantization_survives_sleep_and_reload(
    sampling_config: SamplingParams,
    vllm_runner,
):
    """The quantized draft head is derived from the target head: it must come
    back intact after a level 1 sleep and be re-derived after a target weight
    reload, so outputs and acceptance match the run before."""
    prompts = get_test_prompts(mm_enabled=False)
    with vllm_runner(
        "Qwen/Qwen3.5-0.8B-Base",
        block_size=None,
        enable_chunked_prefill=None,
        max_model_len=2048,
        limit_mm_per_prompt={"image": 0, "video": 0},
        speculative_config={
            "method": "mtp",
            "num_speculative_tokens": 3,
            "draft_lm_head_quantization": "nvfp4",
        },
        enable_sleep_mode=True,
        disable_log_stats=False,
    ) as runner:
        llm = runner.llm

        def run():
            before = llm.get_metrics()
            outputs = llm.chat(prompts, sampling_config)
            return outputs, compute_acceptance_len(llm.get_metrics(), before)

        ref_outputs, ref_al = run()

        llm.sleep(level=1)
        llm.wake_up()
        outputs, al = run()
        assert_request_outputs_match(
            ref_outputs,
            outputs,
            required_matches=int(0.8 * len(ref_outputs)) + 1,
            context="after level 1 sleep",
        )
        assert al == pytest.approx(ref_al, rel=0.03)

        llm.collective_rpc("reload_weights")
        outputs, al = run()
        assert_request_outputs_match(
            ref_outputs,
            outputs,
            required_matches=int(0.8 * len(ref_outputs)) + 1,
            context="after weight reload",
        )
        assert al == pytest.approx(ref_al, rel=0.03)


def _draft_prefill_pruning_enabled(worker) -> bool:
    return worker.model_runner.speculator.draft_prefill_attn_impl is not None


@single_gpu_only
@pytest.mark.skipif(
    not current_platform.is_cuda() or not supports_trtllm_attention(),
    reason="needs FlashInfer XQA or trtllm-gen decode",
)
def test_mtp_prune_draft_prefill_attention(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
    vllm_runner,
):
    """Attending only the sampled draft prefill rows only changes drafting:
    greedy outputs match full draft attention and acceptance stays within 10%."""
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    # For the collective_rpc engagement check.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    prompts = get_test_prompts(mm_enabled=False)
    results = {}
    for prune in (False, True):
        with vllm_runner(
            "Qwen/Qwen3.5-0.8B-Base",
            block_size=None,
            enable_chunked_prefill=None,
            max_model_len=2048,
            limit_mm_per_prompt={"image": 0, "video": 0},
            speculative_config={
                "method": "mtp",
                "num_speculative_tokens": 3,
                "attention_backend": "FLASHINFER",
                "prune_draft_prefill_attention": prune,
            },
            disable_log_stats=False,
        ) as runner:
            # Guard against a vacuous comparison.
            assert runner.llm.collective_rpc(_draft_prefill_pruning_enabled) == [prune]
            outputs = runner.llm.chat(prompts, sampling_config)
            results[prune] = (outputs, compute_acceptance_len(runner.llm.get_metrics()))

    (ref_outputs, ref_al), (outputs, al) = results[False], results[True]
    assert_request_outputs_match(
        ref_outputs,
        outputs,
        # Not bit-exact: the sampled rows change reduction order, and a different
        # acceptance length changes the target's verify batch shapes.
        required_matches=int(0.8 * len(ref_outputs)) + 1,
        context="prune_draft_prefill_attention",
    )
    assert al >= 0.9 * ref_al, f"acceptance length {al:.3f} vs {ref_al:.3f}"
