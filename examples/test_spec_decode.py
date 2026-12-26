#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# Adapted from vllm-project/vllm/examples/offline_inference/basic.py
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

# isort: skip_file

import os

os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
os.environ["VLLM_USE_MODELSCOPE"] = "True"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
# os.environ["VLLM_DISABLE_COMPILE_CACHE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
from vllm import LLM, SamplingParams


def main():
    prompts = [
        "Hello, my name is",
        # "The president of the United States is",
        # "The capital of France is",
        # "The future of AI is",
    ]
    # prompts = [
    #     "hello " * 100
    #     for _ in range(100)
    # ]

    # Create a sampling params object.
    sampling_params = SamplingParams(max_tokens=100, temperature=0.0, seed=42)
    # Create an LLM.
    # NOTE: To access output.metrics (e.g., first_token_time, finished_time),
    # set disable_log_stats=False. By default, vLLM disables log stats and
    # output.metrics will be None. See issue #5027 for details.
    llm = LLM(
        # model="/shared/models/modelscope/models/LLM-Research/Meta-Llama-3___1-8B-Instruct",
        model="/shared/models/modelscope/models/Qwen/Qwen3-8B",
        # dtype="float32",
        # model=os.path.expanduser("~/.cache/modelscope/hub/models/UploadWeight/DeepSeek-V4-Flash-DSpark-w4a8-test"),
        # model=os.path.expanduser("~/.cache/modelscope/hub/models/Qwen/Qwen3.5-0.8B"),
        # load_format="dummy",
        # data_parallel_size=1,
        # enforce_eager=True,
        enable_chunked_prefill=False,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.7,
        # max_num_batched_tokens=1024,
        # enable_expert_parallel=True,
        # max_num_seqs=4,
        max_model_len=4096,
        # max_num_batched_tokens=8192,
        # max_num_seqs=100,
        # speculative_config={
        #     "method": "dspark",
        #     "num_speculative_tokens": 5,
        #     "enable_adaptive_verification": True,
        # },
        # compilation_config={
        #     "cudagraph_mode": "full",
        #     "cudagraph_capture_sizes": [6],
        # },
        # enforce_eager=True,
        # quantization="ascend",
        # speculative_config={
        #     "method": "dflash",
        #     "model": "/root/.cache/modelscope/hub/models/z-lab/Qwen3-8B-DFlash-b16",
        #     "num_speculative_tokens": 7,
        #     # "draft_sample_method": "probabilistic",
        # },
        # speculative_config={
        #     "method": "mtp",
        #     "num_speculative_tokens": 3,
        # },
        speculative_config={
            "method": "draft_model",
            "model": "/shared/models/modelscope/models/Qwen/Qwen3-1.7B",
            "num_speculative_tokens": 3,
            # "draft_sample_method": "probabilistic",
        },
        # speculative_config={
        #     "method": "eagle3",
        #     "model": "/shared/models/modelscope/models/vllm-ascend/EAGLE3-LLaMA3.1-Instruct-8B",
        #     "num_speculative_tokens": 3,
        # },
        # speculative_config={
        #     "method": "dspark",
        #     "model": "/shared/models/modelscope/models/deepseek-ai/dspark_qwen3_8b_block7",
        #     "num_speculative_tokens": 7,
        #     # "draft_sample_method": "probabilistic",
        # },
        compilation_config={
            "cudagraph_mode": "FULL_AND_PIECEWISE",
        }
    )

    # Generate texts from the prompts.
    outputs = llm.generate(prompts, sampling_params)
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        token_ids = output.outputs[0].token_ids
        print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
        print(f"token_ids: {token_ids}")
    # for output in outputs:
    #     result = output.outputs[0]

    #     print("token_ids:", result.token_ids)

    #     print("\n=== Token 9 Top-10 ===")
    #     last_logprobs = result.logprobs[8]

    #     for token_id, logprob in sorted(
    #         last_logprobs.items(),
    #         key=lambda item: item[1].logprob,
    #         reverse=True,
    #     ):
    #         print(
    #             f"token_id={token_id}, "
    #             f"logprob={logprob.logprob:.8f}"
    #         )


if __name__ == "__main__":
    main()
