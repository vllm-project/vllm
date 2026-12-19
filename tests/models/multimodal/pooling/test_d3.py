# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decision 3.0 against the checkpoint's own runtime (`trust_remote_code`).

The runtime reads a question's options from the 255 code logits of its readout
at the last prompt token. vLLM's classify head must give the same code logits
for the same prompt tokens, and for an image prompt that vLLM processes itself.
d3-edge has an irregular layer layout; d3-nano ships its backbone as a single
weight file without an index, next to the readout file. d3-turbo's
`prefix_bidir` attention runs on d3-edge's weights, as d3-turbo is too large for
CI.
"""

import json
import shutil
from pathlib import Path

import pytest
import torch
from transformers import AutoModel

from vllm import PoolingParams
from vllm.assets.image import ImageAsset
from vllm.distributed import cleanup_dist_env_and_memory
from vllm.transformers_utils.repo_utils import hf_api

MODELS = ["vllm-sr/d3-edge", "vllm-sr/d3-nano"]
TURBO, TURBO_REVISION = "vllm-sr/d3-turbo", "689b3af198baaf6f11110be38a9daa7188dfd8ad"
TURBO_RUNTIME = [
    "modeling_d3.py",
    "d3_runtime.py",
    "d3_format.py",
    "d3_compose.py",
    "d3_fast.py",
    "d3_kernels.py",
]
STATE = (
    "The order arrived damaged yesterday. The customer has a receipt and asks "
    "for a replacement today."
)
QUESTIONS = {
    "route": {
        "type": "choice",
        "instructions": "Which team should handle this request?",
        "criteria": {
            "returns": "Refunds, replacements and damaged deliveries",
            "billing": "Payments, invoices and charges",
            "technical": "Product setup and faults",
        },
    },
    "receipt": {"type": "noul", "instructions": "Does the customer have a receipt?"},
    "urgency": {
        "type": "score",
        "instructions": "How urgent is this request?",
        "criteria": ["Routine", "Soon", "Today"],
    },
    "department": {
        "type": "choice",
        "criteria": {f"department {i}": None for i in range(40)},
    },
}
IMAGE_QUESTIONS = {"photo": {"type": "noul", "instructions": "Is this a photograph?"}}


def option_probs(logits: torch.Tensor, count: int) -> torch.Tensor:
    return torch.softmax(logits[:count].float(), dim=-1)


def prefix_bidir_checkpoint(model: str, path: Path) -> str:
    """`model`'s weights with d3-turbo's runtime and attention mode."""
    snapshot = Path(hf_api().snapshot_download(model))
    for file in snapshot.iterdir():
        if file.name not in [*TURBO_RUNTIME, "decision_config.json"]:
            (path / file.name).symlink_to(file)
    for name in TURBO_RUNTIME:
        runtime_file = hf_api().hf_hub_download(TURBO, name, revision=TURBO_REVISION)
        shutil.copy(runtime_file, path)
    decision = json.loads((snapshot / "decision_config.json").read_text())
    decision["attention_mode"] = "prefix_bidir"
    (path / "decision_config.json").write_text(json.dumps(decision))
    return str(path)


@pytest.mark.parametrize(
    "model,prefix_bidir",
    [*((model, False) for model in MODELS), ("vllm-sr/d3-edge", True)],
)
def test_d3_matches_the_checkpoint_runtime(
    vllm_runner, tmp_path: Path, model: str, prefix_bidir: bool
) -> None:
    if prefix_bidir:
        model = prefix_bidir_checkpoint(model, tmp_path)
    reference = AutoModel.from_pretrained(
        model, trust_remote_code=True, **({"verify": "none"} if prefix_bidir else {})
    )
    runtime = reference.runtime
    text = runtime.prepare(STATE, QUESTIONS)
    keys = text.runnable
    counts = [len(text.questions[key].keys) for key in keys]
    sequences = [text.sequences[key] for key in keys]
    prompts: list = [{"prompt_token_ids": ids} for ids in sequences]
    params = None
    if prefix_bidir:
        # Each prompt's state length, as /v1/systemone sends it. It takes no
        # media under this mode.
        states = [text.states[key] for key in keys]
        ref_logits = list(runtime.logits(sequences, counts, states).cpu())
        params = [PoolingParams(extra_kwargs={"prefix_lm_len": n}) for n in states]
    else:
        ref_logits = list(runtime.logits(sequences, counts).cpu())
        image = ImageAsset("stop_sign").pil_image
        visual = runtime.prepare(
            "Describe the attached image.", IMAGE_QUESTIONS, [image]
        )
        (image_key,) = visual.runnable
        image_prompt = visual.texts[image_key]
        ref_logits += list(
            runtime.image_logits(
                [image_prompt], visual.images, [2], visual.lengths[image_key]
            ).cpu()
        )
        counts.append(2)
        prompts.append({"prompt": image_prompt, "multi_modal_data": {"image": image}})
    del reference, runtime
    cleanup_dist_env_and_memory()

    with vllm_runner(model, runner="pooling", max_model_len=4096) as vllm_model:
        outputs = vllm_model.llm.classify(
            prompts, pooling_params=params, use_tqdm=False
        )
    # The head returns raw code logits by default.
    vllm_logits = [torch.tensor(output.outputs.probs) for output in outputs]
    assert all(len(logits) == 255 for logits in vllm_logits)

    for ref, ours, count in zip(ref_logits, vllm_logits, counts):
        ref_probs, our_probs = option_probs(ref, count), option_probs(ours, count)
        torch.testing.assert_close(our_probs, ref_probs, atol=0.02, rtol=0)
