# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import cast

import torch
from datasets import load_dataset
from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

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
    compare_normalization: bool = True,
):
    dataset = load_dataset("lmms-lab-encoder/llava-bench-in-the-wild", split="train")

    vllm_extra_kwargs = get_vllm_extra_kwargs(model_info, vllm_extra_kwargs)

    if mm_processor_kwargs is None:
        mm_processor_kwargs = {}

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
    ignore_token_ids = [image_token_id, *(model_info.ignore_token_ids or [])]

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
        )
        prompts.append(prompt)

    def run_vllm(on_device: bool):
        with vllm_runner(
            model_info.name,
            revision=model_info.revision,
            gpu_memory_utilization=0.7,
            max_num_seqs=1,
            max_model_len=model_info.max_model_len or 4096,
            mm_processor_kwargs=mm_processor_kwargs,
            mm_device_do_normalize=on_device,
            **vllm_extra_kwargs,
        ) as vllm_model:
            # Use max_num_seqs=1 to avoid OOM,
            # and avoid batch different requests together.

            model_config = vllm_model.llm.llm_engine.model_config
            assert model_config.multimodal_config.mm_device_do_normalize == on_device

            # Confirm whether vllm is using the correct architecture
            if model_info.architecture:
                assert model_info.architecture in model_config.architectures

            outputs = vllm_model.generate_greedy_logprobs(
                prompts=prompts,
                images=images,
                max_tokens=1,
                num_logprobs=None,
                num_prompt_logprobs=0,
                use_tqdm=False,
            )

            assert len(outputs) == len(prompts)
            ppl, sample_ppls, prompt_ids = _score_prompts(outputs, ignore_token_ids)
            print("mm_device_do_normalize:", on_device)
            print(
                "VLLM:",
                f"dtype:{model_config.dtype}",
                f"head_dtype:{model_config.head_dtype}",
                ppl,
            )
            return ppl, sample_ppls, prompt_ids

    print("Model:", model_info.name)
    host_ppl, host_samples, host_ids = run_vllm(False)
    vllm_ppls = {False: host_ppl}
    if compare_normalization:
        device_ppl, device_samples, device_ids = run_vllm(True)
        assert device_ids == host_ids
        mean_abs_relative_error = (device_samples / host_samples - 1).abs().mean()
        print("Mean absolute PPL change (%):", float(mean_abs_relative_error) * 100)
        assert mean_abs_relative_error < PPL_TOL, (
            model_info.name,
            mean_abs_relative_error,
        )
        vllm_ppls[True] = device_ppl

    # Accelerate the PPL test by setting the Transformers PPL score to a
    # constant, if provided in model_info.
    if model_info.hf_ppl is None:
        with hf_runner(
            model_info.name,
            dtype=ci_envs.VLLM_CI_HF_DTYPE or model_info.hf_dtype,
            trust_remote_code=model_info.trust_remote_code,
            auto_cls=AutoModelForImageTextToText,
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

                ignore_mask = torch.isin(
                    input_ids, torch.tensor(ignore_token_ids, device=input_ids.device)
                )
                labels = input_ids.masked_fill(ignore_mask, -100)
                outputs = hf_model.model(**inputs, labels=labels)
                neg_log_likelihood = outputs.loss
                neg_log_likelihood = neg_log_likelihood.to(torch.float32).cpu()

                num_loss_tokens = int((labels[:, 1:] != -100).sum())
                nll_sum += neg_log_likelihood * num_loss_tokens
                n_tokens += num_loss_tokens

            hf_ppl = float(torch.exp(nll_sum / n_tokens))
            hf_dtype = next(hf_model.model.parameters()).dtype
    else:
        hf_ppl = model_info.hf_ppl
        hf_dtype = "Constant"

    print("Transformers:", hf_dtype, hf_ppl)
    for on_device, vllm_ppl in vllm_ppls.items():
        differ = (vllm_ppl - hf_ppl) / hf_ppl
        print("mm_device_do_normalize:", on_device, "Difference (%):", differ * 100)
        assert abs(differ) < tol


def _score_prompts(outputs, ignore_token_ids: list[int]):
    nll_sum = torch.tensor(0.0, dtype=torch.float32, device="cpu")
    n_tokens = 0
    sample_ppls = []
    prompt_ids = []

    for output in outputs:
        output = cast(TokensTextLogprobsPromptLogprobs, output)
        token_datas = cast(list[dict[int, Logprob] | None], output[3])

        assert token_datas[0] is None
        token_ids = []
        token_log_probs = []
        for token_data in token_datas[1:]:
            assert token_data is not None
            assert len(token_data) == 1
            token_id, token_log_prob = next(iter(token_data.items()))

            token_ids.append(token_id)
            if token_id in ignore_token_ids:
                continue
            token_log_probs.append(token_log_prob.logprob)

        prompt_ids.append(token_ids)
        assert token_log_probs
        neg_log_likelihood = -torch.tensor(
            token_log_probs, dtype=torch.float32, device="cpu"
        ).sum()
        sample_ppls.append(torch.exp(neg_log_likelihood / len(token_log_probs)))
        nll_sum += neg_log_likelihood
        n_tokens += len(token_log_probs)
    vllm_ppl = float(torch.exp(nll_sum / n_tokens))
    return vllm_ppl, torch.stack(sample_ppls), prompt_ids


def _ensure_rgb(image):
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image
