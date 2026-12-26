# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm import ModelRegistry


def register():
    # Test directly passing the model
    from .my_opt import MyOPTForCausalLM, MyOPTRawInputTokensForCausalLM

    if "MyOPTForCausalLM" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model("MyOPTForCausalLM", MyOPTForCausalLM)

    if "MyOPTRawInputTokensForCausalLM" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(
            "MyOPTRawInputTokensForCausalLM", MyOPTRawInputTokensForCausalLM
        )

    # Test passing lazy model
    if "MyGemma2Embedding" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(
            "MyGemma2Embedding",
            "vllm_add_dummy_model.my_gemma_embedding:MyGemma2Embedding",
        )

    if "MyLlava" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model("MyLlava", "vllm_add_dummy_model.my_llava:MyLlava")

    if "StubPersistentStateForCausalLM" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(
            "StubPersistentStateForCausalLM",
            "vllm_add_dummy_model.my_persistent_state:StubPersistentStateForCausalLM",
        )

    input_driven_arch = "StubInputDrivenPersistentStateForCausalLM"
    if input_driven_arch not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(
            input_driven_arch,
            f"vllm_add_dummy_model.my_persistent_state:{input_driven_arch}",
        )
