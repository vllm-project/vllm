# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from typing import cast

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    PreTrainedConfig,
)

import tests.ci_envs as ci_envs
from tests.models.utils import (
    GenerateModelInfo,
    TokensTextLogprobsPromptLogprobs,
    get_vllm_extra_kwargs,
)
from vllm.logprobs import Logprob

PPL_TOL = 0.01


@torch.inference_mode()
def vqa_ppl_test(
    hf_runner,
    vllm_runner,
    model_info: GenerateModelInfo,
    mm_processor_kwargs=None,
    vllm_extra_kwargs=None,
    tol=PPL_TOL,
    answer_as_string=False,
    chat_template: str | None = None,
    chat_template_kwargs: dict | None = None,
    processor=None,
    vllm_image_prefix_len: int | None = None,
    skip_first_text_token: bool = False,
    hf_model_config: PreTrainedConfig | None = None,
):
    dataset = load_dataset("lmms-lab-encoder/llava-bench-in-the-wild", split="train")

    vllm_extra_kwargs = get_vllm_extra_kwargs(model_info, vllm_extra_kwargs)

    if mm_processor_kwargs is None:
        mm_processor_kwargs = {}

    if processor is None:
        processor = (
            AutoProcessor.from_pretrained(
                model_info.name,
                revision=model_info.revision,
                trust_remote_code=model_info.trust_remote_code,
            )
            if model_info.image_placeholder is None
            else AutoTokenizer.from_pretrained(
                model_info.name,
                revision=model_info.revision,
                trust_remote_code=model_info.trust_remote_code,
            )
        )
    image_token_id = model_info.image_token_id or processor.image_token_id
    ignore_token_ids = model_info.ignore_token_ids or []

    images = []
    prompts = []
    for row in dataset:
        image = _ensure_rgb(row["image"])
        images.append(image)

        question = row["question"]
        answer = row["gpt_answer"]

        conversation = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                    },
                    {"type": "text", "text": question},
                ]
                if model_info.image_placeholder is None
                else f"{model_info.image_placeholder}\n{question}",
            },
            {
                "role": "assistant",
                "content": answer
                if answer_as_string or model_info.image_placeholder is not None
                else [{"type": "text", "text": answer}],
            },
        ]

        prompt = processor.apply_chat_template(
            conversation,
            chat_template=chat_template,
            add_generation_prompt=False,
            tokenize=False,
            **(chat_template_kwargs or {}),
        )
        prompts.append(prompt)

    with vllm_runner(
        model_info.name,
        revision=model_info.revision,
        gpu_memory_utilization=0.7,
        max_num_seqs=1,
        max_model_len=model_info.max_model_len or 4096,
        mm_processor_kwargs=mm_processor_kwargs,
        **vllm_extra_kwargs,
    ) as vllm_model:
        # Use max_num_seqs=1 to avoid OOM,
        # and avoid batch different requests together.

        model_config = vllm_model.llm.llm_engine.model_config
        mm_device_do_normalize = model_config.multimodal_config.mm_device_do_normalize
        requested = vllm_extra_kwargs.get("mm_device_do_normalize")
        assert requested is None or mm_device_do_normalize == requested
        print("mm_device_do_normalize:", mm_device_do_normalize)

        # Confirm whether vllm is using the correct architecture
        if model_info.architecture:
            assert model_info.architecture in model_config.architectures

        nll_sum = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        n_tokens = 0

        outputs = vllm_model.generate_greedy_logprobs(
            prompts=prompts,
            images=images,
            max_tokens=1,
            num_logprobs=None,
            num_prompt_logprobs=0,
            use_tqdm=False,
        )

        for output in outputs:
            output = cast(TokensTextLogprobsPromptLogprobs, output)
            token_datas = cast(list[dict[int, Logprob] | None], output[3])

            assert token_datas[0] is None
            token_log_probs = []
            for pos, token_data in enumerate(token_datas[1:], start=1):
                assert token_data is not None
                assert len(token_data) == 1
                token_id, token_log_prob = next(iter(token_data.items()))

                if token_id == image_token_id and (
                    vllm_image_prefix_len is None or pos <= vllm_image_prefix_len
                ):
                    continue
                if token_id in ignore_token_ids:
                    continue
                token_log_probs.append(token_log_prob.logprob)
            if skip_first_text_token:
                token_log_probs = token_log_probs[1:]

            neg_log_likelihood = -torch.tensor(
                token_log_probs, dtype=torch.float32, device="cpu"
            ).sum()
            nll_sum += neg_log_likelihood
            n_tokens += len(token_log_probs)
        print("vLLM scored tokens:", n_tokens)
        vllm_ppl = float(torch.exp(nll_sum / n_tokens))
        vllm_dtype = model_config.dtype
        head_dtype = model_config.head_dtype
        print("VLLM:", f"dtype:{vllm_dtype}", f"head_dtype:{head_dtype}", vllm_ppl)

    # Accelerate the PPL test by setting the Transformers PPL score to a
    # constant, if provided in model_info.
    if model_info.hf_ppl is None:
        with hf_runner(
            model_info.name,
            revision=model_info.revision,
            dtype=ci_envs.VLLM_CI_HF_DTYPE or model_info.hf_dtype,
            trust_remote_code=model_info.trust_remote_code,
            auto_cls=AutoModelForImageTextToText,
            processor=processor,
            skip_tokenizer_init=True,
            model_kwargs=(
                {"config": hf_model_config} if hf_model_config is not None else None
            ),
        ) as hf_model:
            nll_sum = torch.tensor(0.0, dtype=torch.float32, device="cpu")
            n_tokens = 0

            for prompt, image in zip(prompts, images):
                inputs = processor(
                    text=[prompt],
                    images=[image],
                    padding=True,
                    return_tensors="pt",
                    **mm_processor_kwargs,
                    **(model_info.hf_processor_kwargs or {}),
                )
                inputs.pop("labels", None)
                inputs = inputs.to("cuda")
                input_ids = inputs["input_ids"]

                if n_tokens == 0:
                    config_image_token_id = hf_model.model.config.image_token_id
                    print(
                        "HF input contract:",
                        json.dumps(
                            {
                                "config_image_token_count": int(
                                    (input_ids == config_image_token_id).sum()
                                ),
                                "config_image_token_id": config_image_token_id,
                                "ppl_image_token_count": int(
                                    (input_ids == image_token_id).sum()
                                ),
                                "ppl_image_token_id": image_token_id,
                                "pixel_values_shape": list(
                                    inputs["pixel_values"].shape
                                ),
                                "pixel_values_dtype": str(inputs["pixel_values"].dtype),
                            },
                            sort_keys=True,
                        ),
                    )

                ignore_mask = torch.isin(
                    input_ids,
                    torch.tensor(
                        [image_token_id, *ignore_token_ids], device=input_ids.device
                    ),
                )
                labels = input_ids.masked_fill(ignore_mask, -100)
                outputs = hf_model.model(**inputs, labels=labels)
                neg_log_likelihood = outputs.loss
                neg_log_likelihood = neg_log_likelihood.to(torch.float32).cpu()

                num_loss_tokens = int((labels[:, 1:] != -100).sum())
                nll_sum += neg_log_likelihood * num_loss_tokens
                n_tokens += num_loss_tokens

            print("Transformers scored tokens:", n_tokens)
            hf_ppl = float(torch.exp(nll_sum / n_tokens))
            hf_dtype = next(hf_model.model.parameters()).dtype
    else:
        hf_ppl = model_info.hf_ppl
        hf_dtype = "Constant"

    differ = (vllm_ppl - hf_ppl) / hf_ppl
    print("Model:", model_info.name)
    print("Transformers:", hf_dtype, hf_ppl)
    print("Difference (%):", differ * 100)

    assert abs(differ) < tol
    return vllm_ppl


def _ensure_rgb(image):
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image
