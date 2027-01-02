# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tests.utils import requires_fp8, single_gpu_only
from vllm import SamplingParams
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.layers.quantization.online.fp8 import (
    Fp8PtpcOnlineLinearMethod,
)
from vllm.model_executor.layers.quantization.online.lm_head import (
    restore_quantized_lm_heads,
    share_source_lm_heads,
)
from vllm.model_executor.layers.quantization.online.nvfp4 import (
    Nvfp4WeightOnlyOnlineLinearMethod,
)
from vllm.platforms import current_platform
from vllm.transformers_utils.repo_utils import hf_api
from vllm.utils.mem_constants import GiB_bytes

from ...utils import (
    assert_request_outputs_match,
    compute_acceptance_len,
    compute_acceptance_rate,
    get_test_prompts,
)
from .._correctness import check_mtp_correctness

TARGET = "google/gemma-4-E4B-it"
ASSISTANT = "google/gemma-4-E4B-it-assistant"
LM_HEAD_METHODS = {
    "fp8_per_channel": Fp8PtpcOnlineLinearMethod,
    "nvfp4_weight_only": Nvfp4WeightOnlyOnlineLinearMethod,
}


@pytest.mark.parametrize(
    ["model_setup", "mm_enabled", "expected_accuracy_threshold"],
    [
        (
            ("mtp", "google/gemma-4-E4B-it", 1, "google/gemma-4-E4B-it-assistant"),
            False,
            0.50,
        ),  # gemma4 MTP with assistant model, ref: ~62%
    ],
    ids=["gemma4-e4b"],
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


@pytest.mark.parametrize(
    ("draft_lm_head_quantization", "quantization_config"),
    [
        ("fp8", None),
        ({"weight": "fp8_per_channel_static", "activation": None}, None),
        (None, {"draft_lm_head": "nvfp4_weight_only"}),
    ],
)
def test_mtp_draft_lm_head_quantization_refuses_centroid_head(
    draft_lm_head_quantization, quantization_config
):
    """The shipped E4B assistant scores with centroids, which read the full
    lm_head weight, so every form of the option is refused when the config is
    built."""
    args = EngineArgs(
        model=TARGET,
        max_model_len=2048,
        speculative_config={
            "method": "mtp",
            "model": ASSISTANT,
            "num_speculative_tokens": 1,
            "draft_lm_head_quantization": draft_lm_head_quantization,
        },
        quantization_config=quantization_config,
    )
    with pytest.raises(ValueError, match="centroid"):
        args.create_engine_config()


@pytest.fixture(scope="module")
def dense_e4b_assistant(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The E4B assistant without its centroid head, so it scores with its dense
    tied lm_head like the larger assistants. No shipped checkpoint pairs these
    weights with use_ordered_embeddings=False."""
    src = Path(
        hf_api().snapshot_download(
            ASSISTANT,
            allow_patterns=[
                "config.json",
                "model*.safetensors",
                "generation_config.json",
            ],
        )
    )
    path = tmp_path_factory.mktemp("dense_e4b_assistant")
    for shard in src.glob("model*.safetensors"):
        with safe_open(shard, framework="pt") as tensors:
            names = tensors.keys()
            weights = {
                name: tensors.get_tensor(name)
                for name in names
                if not name.startswith("masked_embedding.")
            }
        save_file(weights, path / shard.name)
    config = json.loads((src / "config.json").read_text())
    config["use_ordered_embeddings"] = False
    (path / "config.json").write_text(json.dumps(config))
    (path / "generation_config.json").symlink_to(src / "generation_config.json")
    return path


def _read_draft_heads(worker) -> dict[str, object]:
    model = worker.model_runner.speculator.model
    head = model.lm_head
    # The tied weight the copy is re-derived from, without refreshing the copy.
    share_source_lm_heads(model)
    source = model.lm_head.weight
    restore_quantized_lm_heads(model, refresh=False)
    return {
        "quant_method": type(head.quant_method).__name__,
        "lm_head_dtype": head.weight.dtype,
        "source_dtype": source.dtype,
        # Catches quantization or refresh writing into the shared source.
        "source_sum": source.float().sum().item(),
    }


def _run_dense_e4b(
    vllm_runner,
    draft: Path,
    draft_lm_head: str | None = None,
    draft_lm_head_quantization: str | None = None,
    **kwargs,
):
    """Sets the draft head quantization through
    `quantization_config.draft_lm_head` or the speculative config field."""
    return vllm_runner(
        TARGET,
        dtype="bfloat16",
        block_size=None,
        enable_chunked_prefill=None,
        max_model_len=2048,
        limit_mm_per_prompt={"image": 0, "audio": 0, "video": 0},
        speculative_config={
            "method": "mtp",
            "model": str(draft),
            "num_speculative_tokens": 3,
            "draft_lm_head_quantization": draft_lm_head_quantization,
        },
        quantization_config=(
            {"draft_lm_head": draft_lm_head} if draft_lm_head else None
        ),
        disable_log_stats=False,
        **kwargs,
    )


@single_gpu_only
def test_mtp_draft_lm_head_quantization(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
    dense_e4b_assistant: Path,
    vllm_runner,
):
    """A quantized copy of the assistant's own tied lm_head only changes
    drafting: greedy outputs match the unquantized draft and acceptance stays
    within 10%, while the tied weight it is derived from stays unchanged in the
    model dtype."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    prompts = get_test_prompts(mm_enabled=False)
    results = {}
    quants: list[str | None] = [None]
    if current_platform.supports_fp8():
        quants.append("fp8_per_channel")
    # NVFP4 needs a CUDA W4A16 kernel.
    if current_platform.is_cuda():
        quants.append("nvfp4_weight_only")
    if len(quants) == 1:
        pytest.skip("no FP8 or NVFP4 lm_head kernel on this platform")
    source_sums = set()
    for quant in quants:
        with _run_dense_e4b(vllm_runner, dense_e4b_assistant, quant) as runner:
            outputs = runner.llm.chat(prompts, sampling_config)
            metrics = runner.llm.get_metrics()
            assert compute_acceptance_rate(metrics) > 0
            results[quant] = (outputs, compute_acceptance_len(metrics))
            [heads] = runner.llm.collective_rpc(_read_draft_heads)
        assert heads["source_dtype"] == torch.bfloat16
        source_sums.add(heads["source_sum"])
        if quant is not None:
            # Guards against passing on the unquantized head.
            assert heads["quant_method"] == LM_HEAD_METHODS[quant].__name__
            assert heads["lm_head_dtype"] != torch.bfloat16
        if quant == "fp8_per_channel":
            assert heads["lm_head_dtype"] == current_platform.fp8_dtype()
    assert len(source_sums) == 1, source_sums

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


@requires_fp8
@single_gpu_only
@pytest.mark.skipif(not current_platform.is_cuda(), reason="not validated on ROCm")
def test_mtp_draft_lm_head_quantization_survives_sleep_and_reload(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
    dense_e4b_assistant: Path,
    vllm_runner,
):
    """The quantized head is derived from the assistant's tied lm_head weight
    (its checkpoint embed_tokens): it must come back intact after a level 1
    sleep and after a target weight reload, which re-derives it from that
    unchanged weight, so outputs and acceptance match the run before. Draft
    weight updates are not covered here."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    prompts = get_test_prompts(mm_enabled=False)
    with _run_dense_e4b(
        vllm_runner,
        dense_e4b_assistant,
        draft_lm_head_quantization="fp8",
        enable_sleep_mode=True,
        # A fixed KV cache leaves room for reload_weights, which needs about
        # 5.25 GiB free for E4B's per-layer embedding on any GPU size.
        kv_cache_memory_bytes=4 * GiB_bytes,
    ) as runner:
        llm = runner.llm

        def run():
            before = llm.get_metrics()
            outputs = llm.chat(prompts, sampling_config)
            return outputs, compute_acceptance_len(llm.get_metrics(), before)

        def assert_head_quantized():
            [heads] = llm.collective_rpc(_read_draft_heads)
            assert heads["quant_method"] == Fp8PtpcOnlineLinearMethod.__name__
            assert heads["lm_head_dtype"] == current_platform.fp8_dtype()
            assert heads["source_dtype"] == torch.bfloat16
            return heads["source_sum"]

        ref_source_sum = assert_head_quantized()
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
        assert assert_head_quantized() == ref_source_sum

        # Reloads the target only; on_target_weights_replaced then refreshes
        # the draft's quantized copy from its (unchanged) tied lm_head weight.
        llm.collective_rpc("reload_weights")
        assert assert_head_quantized() == ref_source_sum
        outputs, al = run()
        assert_request_outputs_match(
            ref_outputs,
            outputs,
            required_matches=int(0.8 * len(ref_outputs)) + 1,
            context="after target weight reload",
        )
        assert al == pytest.approx(ref_al, rel=0.03)
