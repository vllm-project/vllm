# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import OrderedDict
from typing import Any

import jinja2
import pytest
import torch

from vllm.config import ModelConfig, VllmConfig
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.exceptions import VLLMValidationError
from vllm.inputs.engine import MultiModalInput
from vllm.multimodal.inputs import MultiModalKwargsItems, PlaceholderRange
from vllm.renderers.chat_utils import ConversationMessage, load_chat_template
from vllm.renderers.hf import (
    _CONTENT_FORMATS_MAXSIZE,
    HfRenderer,
    _build_prompt_embeds_updates,
    _canonicalize_probe_kwargs,
    _consolidate_system_messages,
    _convert_developer_to_system,
    _detect_content_format,
    _detect_developer_role_support,
    _ensure_prompt_embeds_placeholder_token,
    _extract_probe_special_tokens,
    _get_hf_base_chat_template_params,
    _probe_content_capabilities,
    _template_error_reason,
    _try_extract_ast,
    resolve_chat_template,
    resolve_chat_template_content_format,
    resolve_chat_template_kwargs,
    safe_apply_chat_template,
)
from vllm.tokenizers import get_tokenizer

from ..models.registry import HF_EXAMPLE_MODELS
from ..utils import VLLM_PATH

EXAMPLES_DIR = VLLM_PATH / "examples"

chatml_jinja_path = VLLM_PATH / "examples/template_chatml.jinja"
assert chatml_jinja_path.exists()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("tokenize", False),
        ("padding", False),
        ("max_length", 8),
        ("tokenizer_kwargs", {}),
    ],
)
def test_reject_request_tokenizer_options(key, value):
    with pytest.raises(VLLMValidationError, match=key) as exc:
        HfRenderer.validate_request_chat_template_kwargs({key: value})
    assert exc.value.parameter == "chat_template_kwargs"


# Define models, templates, and their corresponding expected outputs
MODEL_TEMPLATE_GENERATION_OUTPUT = [
    (
        "facebook/opt-125m",
        chatml_jinja_path,
        True,
        False,
        """<|im_start|>user
Hello<|im_end|>
<|im_start|>assistant
Hi there!<|im_end|>
<|im_start|>user
What is the capital of<|im_end|>
<|im_start|>assistant
""",
    ),
    (
        "facebook/opt-125m",
        chatml_jinja_path,
        False,
        False,
        """<|im_start|>user
Hello<|im_end|>
<|im_start|>assistant
Hi there!<|im_end|>
<|im_start|>user
What is the capital of""",
    ),
    (
        "facebook/opt-125m",
        chatml_jinja_path,
        False,
        True,
        """<|im_start|>user
Hello<|im_end|>
<|im_start|>assistant
Hi there!<|im_end|>
<|im_start|>user
What is the capital of<|im_end|>
<|im_start|>assistant
The capital of""",
    ),
]

TEST_MESSAGES = [
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hi there!"},
    {"role": "user", "content": "What is the capital of"},
]
ASSISTANT_MESSAGE_TO_CONTINUE = {"role": "assistant", "content": "The capital of"}


def test_apply_prompt_embeds_keeps_engine_token_ids_in_vocabulary() -> None:
    """Consume OOV sentinels without changing text IDs or embedding offsets."""
    model = "HuggingFaceTB/SmolVLM-256M-Instruct"
    model_config = ModelConfig(model, enable_prompt_embeds=True)
    renderer = HfRenderer(VllmConfig(model_config=model_config), get_tokenizer(model))
    try:
        assert renderer.tokenizer is not None
        sentinel = _ensure_prompt_embeds_placeholder_token(renderer.tokenizer)
        vocab_size = model_config.get_vocab_size()
        assert sentinel >= vocab_size
        tensors = [
            torch.zeros(length, model_config.get_hidden_size()) for length in (2, 1)
        ]
        engine_input: MultiModalInput = {
            "type": "multimodal",
            "prompt_token_ids": [1, sentinel, sentinel, 2, sentinel, 3],
            "mm_kwargs": MultiModalKwargsItems(),
            "mm_hashes": {},
            "mm_placeholders": {},
        }

        renderer._apply_prompt_embeds_to_engine_input(
            engine_input, tensors, _build_prompt_embeds_updates(tensors, sentinel)
        )

        assert all(
            0 <= token_id < vocab_size for token_id in engine_input["prompt_token_ids"]
        )
        assert engine_input["prompt_token_ids"] == [1, 0, 0, 2, 0, 3]
        assert engine_input["mm_placeholders"]["prompt_embeds"] == [
            PlaceholderRange(offset=1, length=2),
            PlaceholderRange(offset=4, length=1),
        ]
    finally:
        renderer.shutdown()


def test_load_chat_template():
    # Testing chatml template
    template_content = load_chat_template(chat_template=chatml_jinja_path)

    # Test assertions
    assert template_content is not None
    # Hard coded value for template_chatml.jinja
    assert (
        template_content
        == """{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' + message['content']}}{% if (loop.last and add_generation_prompt) or not loop.last %}{{ '<|im_end|>' + '\\n'}}{% endif %}{% endfor %}
{% if add_generation_prompt and messages[-1]['role'] != 'assistant' %}{{ '<|im_start|>assistant\\n' }}{% endif %}"""  # noqa: E501
    )


def test_no_load_chat_template_filelike():
    # Testing chatml template
    template = "../../examples/does_not_exist"

    with pytest.raises(VLLMValidationError, match="looks like a file path"):
        load_chat_template(chat_template=template)


def test_no_load_chat_template_literallike():
    # Testing chatml template
    template = "{{ messages }}"

    template_content = load_chat_template(chat_template=template)

    assert template_content == template


@pytest.mark.parametrize(
    "model",
    [
        "Qwen/Qwen2-VL-2B-Instruct",  # chat_template is of type str
        "NousResearch/Hermes-3-Llama-3.1-8B",  # chat_template is of type dict
    ],
)
@pytest.mark.parametrize("use_tools", [True, False])
def test_resolve_chat_template(sample_json_schema, model, use_tools):
    """Checks that chat_template is a dict type for HF models."""
    model_info = HF_EXAMPLE_MODELS.find_hf_info(model)
    model_info.check_available_online(on_fail="skip")

    model_config = ModelConfig(
        model,
        tokenizer=model_info.tokenizer or model,
        tokenizer_mode=model_info.tokenizer_mode,
        revision=model_info.revision,
        trust_remote_code=model_info.trust_remote_code,
        hf_overrides=model_info.hf_overrides,
        skip_tokenizer_init=model_info.require_embed_inputs,
        enable_prompt_embeds=model_info.require_embed_inputs,
        enable_mm_embeds=model_info.require_embed_inputs,
        enforce_eager=model_info.enforce_eager,
        dtype=model_info.dtype,
    )

    # Build the tokenizer
    tokenizer = get_tokenizer(
        model,
        trust_remote_code=model_config.trust_remote_code,
    )

    tools = (
        [
            {
                "type": "function",
                "function": {
                    "name": "dummy_function_name",
                    "description": "This is a dummy function",
                    "parameters": sample_json_schema,
                },
            }
        ]
        if use_tools
        else None
    )

    # Test detecting the tokenizer's chat_template
    chat_template = resolve_chat_template(
        tokenizer,
        chat_template=None,
        tools=tools,
        model_config=model_config,
    )
    assert isinstance(chat_template, str)


def test_processor_multiple_chat_templates_uses_default():
    """Render with the "default" template of a processor that has several."""
    # Ships chat_template.jinja and additional_chat_templates/reranker.jinja
    model = "Qwen/Qwen3-VL-Reranker-2B"
    model_config = ModelConfig(model)
    tokenizer = get_tokenizer(model)

    prompt = safe_apply_chat_template(
        model_config,
        tokenizer,
        [{"role": "user", "content": "Hello"}],
        tokenize=False,
        add_generation_prompt=True,
    )

    assert prompt == "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"


@pytest.mark.parametrize(
    "model, expected_kwargs",
    [
        (
            "Qwen/Qwen2-VL-2B-Instruct",
            {
                "add_vision_id",
                "add_generation_prompt",
                "continue_final_message",
                "tools",
            },
        ),
        (
            "Qwen/Qwen3-8B",
            {
                "enable_thinking",
                "add_generation_prompt",
                "continue_final_message",
                "tools",
            },
        ),
    ],
)
def test_resolve_chat_template_kwargs(sample_json_schema, model, expected_kwargs):
    """Checks that chat_template is a dict type for HF models."""
    model_info = HF_EXAMPLE_MODELS.find_hf_info(model)
    model_info.check_available_online(on_fail="skip")

    tools = [
        {
            "type": "function",
            "function": {
                "name": "dummy_function_name",
                "description": "This is a dummy function",
                "parameters": sample_json_schema,
            },
        }
    ]

    chat_template_kwargs = {
        # both unused
        "unused_kwargs_1": 123,
        "unused_kwargs_2": "abc",
        # should not appear
        "chat_template": "{% Hello world! %}",
        "tokenize": True,
        # used by tokenizer
        "continue_final_message": True,
        "tools": tools,
        # both used by Qwen2-VL and Qwen3
        "add_generation_prompt": True,
        # only used by Qwen2-VL
        "add_vision_id": True,
        # only used by Qwen3
        "enable_thinking": True,
    }

    model_config = ModelConfig(
        model,
        tokenizer=model_info.tokenizer or model,
        tokenizer_mode=model_info.tokenizer_mode,
        revision=model_info.revision,
        trust_remote_code=model_info.trust_remote_code,
        hf_overrides=model_info.hf_overrides,
        skip_tokenizer_init=model_info.require_embed_inputs,
        enable_prompt_embeds=model_info.require_embed_inputs,
        enable_mm_embeds=model_info.require_embed_inputs,
        enforce_eager=model_info.enforce_eager,
        dtype=model_info.dtype,
    )

    # Build the tokenizer
    tokenizer = get_tokenizer(
        model,
        trust_remote_code=model_config.trust_remote_code,
    )

    # Test detecting the tokenizer's chat_template
    chat_template = resolve_chat_template(
        tokenizer,
        chat_template=None,
        tools=tools,
        model_config=model_config,
    )
    with pytest.raises(
        ValueError, match="Found unexpected chat template kwargs from request"
    ):
        # should raise error if `chat_template_kwargs` contains
        # `chat_template` or `tokenize`
        resolve_chat_template_kwargs(
            tokenizer,
            chat_template=chat_template,
            chat_template_kwargs=chat_template_kwargs,
        )
    resolved_chat_template_kwargs = resolve_chat_template_kwargs(
        tokenizer,
        chat_template=chat_template,
        chat_template_kwargs=chat_template_kwargs,
        raise_on_unexpected=False,
    )
    assert set(resolved_chat_template_kwargs.keys()) == expected_kwargs

    # Additional test: Verify HF base parameters work with **kwargs tokenizers
    # This validates the fix for tokenizers like Kimi K2 that use **kwargs
    # to receive standard HuggingFace parameters instead of declaring them explicitly
    hf_base_params = _get_hf_base_chat_template_params()
    # Verify common HF parameters are in the base class
    assert {"add_generation_prompt", "tools", "continue_final_message"}.issubset(
        hf_base_params
    ), f"Expected HF base params not found in {hf_base_params}"

    # Test with a mock tokenizer that uses **kwargs (like Kimi K2)
    class MockTokenizerWithKwargs:
        def apply_chat_template(self, conversation, **kwargs):
            return "mocked_output"

    mock_tokenizer = MockTokenizerWithKwargs()
    mock_kwargs = {
        "add_generation_prompt": True,
        "tools": tools,
        "continue_final_message": False,
        "unknown_param": "should_be_filtered",
    }
    resolved_mock = resolve_chat_template_kwargs(
        mock_tokenizer, chat_template, mock_kwargs, raise_on_unexpected=False
    )
    # HF base params should pass through even with **kwargs tokenizer
    assert "add_generation_prompt" in resolved_mock
    assert "tools" in resolved_mock
    assert "continue_final_message" in resolved_mock
    # Unknown params should be filtered out
    assert "unknown_param" not in resolved_mock


def test_resolve_chat_template_resolves_name():
    """When chat_template is a name, resolve_chat_template should return
    the actual Jinja content so that kwargs detection works correctly."""
    from unittest.mock import MagicMock

    jinja_content = "{{ messages }}{% if tools %}{{ tools }}{% endif %}"
    tokenizer = MagicMock()
    tokenizer.get_chat_template.return_value = jinja_content

    model_config = MagicMock()

    result = resolve_chat_template(
        tokenizer,
        chat_template="tool_use",
        tools=None,
        model_config=model_config,
    )

    assert result == jinja_content
    tokenizer.get_chat_template.assert_called_once_with("tool_use", tools=None)


def test_resolve_chat_template_kwargs_with_template_name():
    """Ensures template kwargs are not silently dropped when chat_template
    was originally a template name that has been resolved to Jinja content."""
    from unittest.mock import MagicMock

    jinja_content = (
        "{% for m in messages %}{{ m }}{% endfor %}"
        "{% if tools %}{{ tools }}{% endif %}"
        "{% if documents %}{{ documents }}{% endif %}"
    )

    tokenizer = MagicMock()
    tokenizer.apply_chat_template = MagicMock()

    kwargs = {
        "tools": [{"type": "function", "function": {"name": "f"}}],
        "documents": [{"title": "doc"}],
        "unknown_param": "should be dropped",
    }

    resolved = resolve_chat_template_kwargs(
        tokenizer,
        chat_template=jinja_content,
        chat_template_kwargs=kwargs,
        raise_on_unexpected=False,
    )

    # template vars "tools" and "documents" should be preserved
    assert "tools" in resolved
    assert "documents" in resolved
    # unknown param should be filtered
    assert "unknown_param" not in resolved


@pytest.mark.parametrize(
    ("chat_template", "expected_format"),
    [
        (
            """
            {% macro render_message(role, message_content) %}
              {% for item in message_content %}{{ item['type'] }}{% endfor %}
            {% endmacro %}
            {% for message in messages %}
              {{ render_message(message['role'], message['content']) }}
            {% endfor %}
            """,
            "openai",
        ),
        (
            """
            {% macro render_message(role, message_content) %}
              {% for item in message_content %}{{ item['type'] }}{% endfor %}
            {% endmacro %}
            {% for message in messages %}
              {{ render_message(
                  role=message['role'],
                  message_content=message['content'],
              ) }}
            {% endfor %}
            """,
            "openai",
        ),
        (
            """
            {% for message in messages %}
              {% for item in message['content'] %}{{ item['type'] }}{% endfor %}
            {% endfor %}
            """,
            "openai",
        ),
        (
            """
            {% macro render_message(content) %}
              {% for item in content %}{{ item['type'] }}{% endfor %}
            {% endmacro %}
            {% for message in messages %}
              {{ render_message(content=['text only']) }}
            {% endfor %}
            """,
            "string",
        ),
        (
            """
            {% for message in messages %}{{ message['content'] }}{% endfor %}
            """,
            "string",
        ),
        (
            """
            {% set ns = namespace(rest=messages) %}
            {% for message in ns.rest %}
              {% for item in message['content'] %}{{ item['type'] }}{% endfor %}
            {% endfor %}
            """,
            "openai",
        ),
        (
            """
            {% set ns = namespace(rest=[]) %}
            {% set ns.rest = messages %}
            {% for message in ns.rest %}
              {% for item in message['content'] %}{{ item['type'] }}{% endfor %}
            {% endfor %}
            """,
            "openai",
        ),
    ],
)
def test_detect_content_format(chat_template, expected_format):
    """Detect content format when content is passed through a macro."""
    assert _detect_content_format(chat_template, default="string") == expected_format


# NOTE: Qwen2-Audio default chat template is specially defined inside
# processor class instead of using `tokenizer_config.json`
@pytest.mark.parametrize(
    ("model", "expected_format"),
    [
        ("microsoft/Phi-3.5-vision-instruct", "string"),
        ("Qwen/Qwen2-VL-2B-Instruct", "openai"),
        ("Qwen/Qwen2.5-VL-3B-Instruct", "openai"),
        ("Qwen/Qwen3.5-4B", "openai"),
        ("fixie-ai/ultravox-v0_5-llama-3_2-1b", "string"),
        ("Qwen/Qwen2-Audio-7B-Instruct", "openai"),
        ("meta-llama/Llama-Guard-3-1B", "openai"),
        ("XiaomiMiMo/MiMo-V2.5-Pro", "openai"),
    ],
)
def test_resolve_content_format_hf_defined(model, expected_format):
    """Detect the chat template content format for built-in HF models."""
    model_info = HF_EXAMPLE_MODELS.find_hf_info(model)
    model_info.check_available_online(on_fail="skip")

    model_config = ModelConfig(
        model,
        tokenizer=model_info.tokenizer or model,
        tokenizer_mode=model_info.tokenizer_mode,
        revision=model_info.revision,
        trust_remote_code=model_info.trust_remote_code,
        hf_overrides=model_info.hf_overrides,
        skip_tokenizer_init=model_info.require_embed_inputs,
        enable_prompt_embeds=model_info.require_embed_inputs,
        enable_mm_embeds=model_info.require_embed_inputs,
        enforce_eager=model_info.enforce_eager,
        dtype=model_info.dtype,
    )

    tokenizer = get_tokenizer(
        model,
        trust_remote_code=model_config.trust_remote_code,
    )

    # Test detecting the tokenizer's chat_template
    chat_template = resolve_chat_template(
        tokenizer,
        chat_template=None,
        tools=None,
        model_config=model_config,
    )
    assert isinstance(chat_template, str)

    print("[TEXT]")
    print(chat_template)
    print("[AST]")
    print(_try_extract_ast(chat_template))

    resolved_format = resolve_chat_template_content_format(
        None,  # Test detecting the tokenizer's chat_template
        None,
        "auto",
        tokenizer,
        model_config=model_config,
    )

    assert resolved_format == expected_format


@pytest.mark.parametrize(
    ("model", "expected_format"),
    [
        ("Salesforce/blip2-opt-2.7b", "string"),
        ("deepseek-ai/deepseek-vl2-tiny", "string"),
        ("google/paligemma-3b-mix-224", "string"),
    ],
)
def test_resolve_content_format_fallbacks(model, expected_format):
    model_info = HF_EXAMPLE_MODELS.find_hf_info(model)
    model_info.check_available_online(on_fail="skip")

    model_config = ModelConfig(
        model,
        tokenizer=model_info.tokenizer or model,
        tokenizer_mode=model_info.tokenizer_mode,
        revision=model_info.revision,
        trust_remote_code=model_info.trust_remote_code,
        hf_overrides=model_info.hf_overrides,
        skip_tokenizer_init=model_info.require_embed_inputs,
        enable_prompt_embeds=model_info.require_embed_inputs,
        enable_mm_embeds=model_info.require_embed_inputs,
        enforce_eager=model_info.enforce_eager,
        dtype=model_info.dtype,
    )

    tokenizer = get_tokenizer(
        model_config.tokenizer,
        trust_remote_code=model_config.trust_remote_code,
    )

    # Test detecting the tokenizer's chat_template
    chat_template = resolve_chat_template(
        tokenizer,
        chat_template=None,
        tools=None,
        model_config=model_config,
    )
    assert isinstance(chat_template, str)

    print("[TEXT]")
    print(chat_template)
    print("[AST]")
    print(_try_extract_ast(chat_template))

    resolved_format = resolve_chat_template_content_format(
        None,  # Test detecting the tokenizer's chat_template
        None,
        "auto",
        tokenizer,
        model_config=model_config,
    )

    assert resolved_format == expected_format


@pytest.mark.parametrize(
    ("template_path", "expected_format"),
    [
        ("template_alpaca.jinja", "string"),
        ("template_chatglm.jinja", "string"),
        ("template_chatglm2.jinja", "string"),
        ("template_chatml.jinja", "string"),
        ("template_falcon_180b.jinja", "string"),
        ("template_falcon.jinja", "string"),
        ("template_inkbot.jinja", "string"),
        ("pooling/embed/template/dse_qwen2_vl.jinja", "openai"),
        ("pooling/embed/template/vlm2vec_phi3v.jinja", "openai"),
        ("pooling/embed/template/vlm2vec_qwen2vl.jinja", "openai"),
        ("tool_chat_template_granite_20b_fc.jinja", "string"),
        ("tool_chat_template_hermes.jinja", "string"),
        ("tool_chat_template_internlm2_tool.jinja", "string"),
        ("tool_chat_template_llama3.1_json.jinja", "openai"),
        ("tool_chat_template_llama3.2_json.jinja", "openai"),
        ("tool_chat_template_mistral_parallel.jinja", "string"),
        ("tool_chat_template_mistral.jinja", "string"),
    ],
)
def test_resolve_content_format_examples(template_path, expected_format):
    model = "Qwen/Qwen2-VL-2B-Instruct"  # Dummy
    model_config = ModelConfig(model, tokenizer=model)

    dummy_tokenizer = get_tokenizer(model)
    # Clear the HF tokenizer's own template so resolution falls back to the
    # one loaded below; ``chat_template`` is not part of ``TokenizerLike``.
    dummy_tokenizer.chat_template = None  # type: ignore[attr-defined]

    chat_template = load_chat_template(EXAMPLES_DIR / template_path)
    assert isinstance(chat_template, str)

    print("[TEXT]")
    print(chat_template)
    print("[AST]")
    print(_try_extract_ast(chat_template))

    resolved_format = resolve_chat_template_content_format(
        chat_template,
        None,
        "auto",
        dummy_tokenizer,
        model_config=model_config,
    )

    assert resolved_format == expected_format


@pytest.mark.parametrize(
    "model,template,add_generation_prompt,continue_final_message,expected_output",
    MODEL_TEMPLATE_GENERATION_OUTPUT,
)
def test_get_gen_prompt(
    model, template, add_generation_prompt, continue_final_message, expected_output
):
    model_info = HF_EXAMPLE_MODELS.find_hf_info(model)
    model_info.check_available_online(on_fail="skip")

    model_config = ModelConfig(
        model,
        tokenizer=model_info.tokenizer or model,
        tokenizer_mode=model_info.tokenizer_mode,
        trust_remote_code=model_info.trust_remote_code,
        revision=model_info.revision,
        hf_overrides=model_info.hf_overrides,
        skip_tokenizer_init=model_info.require_embed_inputs,
        enable_prompt_embeds=model_info.require_embed_inputs,
        enable_mm_embeds=model_info.require_embed_inputs,
        enforce_eager=model_info.enforce_eager,
        dtype=model_info.dtype,
    )

    # Initialize the tokenizer
    tokenizer = get_tokenizer(
        tokenizer_name=model_config.tokenizer,
        trust_remote_code=model_config.trust_remote_code,
    )
    template_content = load_chat_template(chat_template=template)

    # Create a mock request object using keyword arguments
    mock_request = ChatCompletionRequest(
        model=model,
        messages=TEST_MESSAGES + [ASSISTANT_MESSAGE_TO_CONTINUE]
        if continue_final_message
        else TEST_MESSAGES,
        add_generation_prompt=add_generation_prompt,
        continue_final_message=continue_final_message,
    )

    # Call the function and get the result. The plain role/content request
    # messages are already in conversation shape, which mypy cannot see
    # through ``ChatCompletionMessageParam``.
    result = safe_apply_chat_template(  # type: ignore[call-overload]
        model_config,
        tokenizer,
        mock_request.messages,
        tools=None,
        chat_template=mock_request.chat_template or template_content,
        add_generation_prompt=mock_request.add_generation_prompt,
        continue_final_message=mock_request.continue_final_message,
        tokenize=False,
    )

    # Test assertion
    assert result == expected_output, (
        f"The generated prompt does not match the expected output for "
        f"model {model} and template {template}"
    )


class TestConvertDeveloperToSystem:
    def test_converts_role(self):
        conversation = [
            {"role": "developer", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]
        result = _convert_developer_to_system(conversation)
        assert result[0]["role"] == "system"
        assert result[0]["content"] == "You are helpful."
        assert result[1]["role"] == "user"

    def test_removes_tools_key(self):
        conversation = [
            {
                "role": "developer",
                "content": "Instructions",
                "tools": [{"type": "function"}],
            },
        ]
        result = _convert_developer_to_system(conversation)
        assert "tools" not in result[0]

    def test_no_developer_messages_unchanged(self):
        conversation = [
            {"role": "system", "content": "System prompt"},
            {"role": "user", "content": "Hello"},
        ]
        result = _convert_developer_to_system(conversation)
        assert result[0]["role"] == "system"
        assert result[1]["role"] == "user"

    def test_does_not_mutate_original(self):
        original = {
            "role": "developer",
            "content": "Instructions",
            "tools": [{"type": "function"}],
        }
        conversation = [original]
        _convert_developer_to_system(conversation)
        assert original["role"] == "developer"
        assert "tools" in original


# --- Developer role detection and conversion tests ---

CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "{{'<|im_start|>' + message['role'] + '\\n' + message['content']}}"
    "{% if (loop.last and add_generation_prompt) or not loop.last %}"
    "{{ '<|im_end|>' + '\\n'}}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt and messages[-1]['role'] != 'assistant' %}"
    "{{ '<|im_start|>assistant\\n' }}"
    "{% endif %}"
)

TEMPLATE_WITH_DEVELOPER = (
    "{% for message in messages %}"
    "{% if message['role'] == 'developer' %}"
    "{{'<|im_start|>developer\\n' + message['content'] + '<|im_end|>\\n'}}"
    "{% elif message['role'] == 'system' %}"
    "{{'<|im_start|>system\\n' + message['content'] + '<|im_end|>\\n'}}"
    "{% elif message['role'] == 'user' %}"
    "{{'<|im_start|>user\\n' + message['content'] + '<|im_end|>\\n'}}"
    "{% elif message['role'] == 'assistant' %}"
    "{{'<|im_start|>assistant\\n' + message['content'] + '<|im_end|>\\n'}}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "{{ '<|im_start|>assistant\\n' }}"
    "{% endif %}"
)

STRICT_ROLE_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}"
    "{{'<|im_start|>system\\n' + message['content'] + '<|im_end|>\\n'}}"
    "{% elif message['role'] == 'user' %}"
    "{{'<|im_start|>user\\n' + message['content'] + '<|im_end|>\\n'}}"
    "{% elif message['role'] == 'assistant' %}"
    "{{'<|im_start|>assistant\\n' + message['content'] + '<|im_end|>\\n'}}"
    "{% else %}"
    "{{ raise_exception('Unexpected message role: ' + message['role']) }}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "{{ '<|im_start|>assistant\\n' }}"
    "{% endif %}"
)


class TestDetectDeveloperRoleSupport:
    def test_absent_in_chatml(self):
        assert _detect_developer_role_support(CHATML_TEMPLATE) is False

    def test_present_double_quotes(self):
        assert _detect_developer_role_support(TEMPLATE_WITH_DEVELOPER) is True

    def test_present_single_quotes(self):
        template = TEMPLATE_WITH_DEVELOPER.replace('"developer"', "'developer'")
        assert _detect_developer_role_support(template) is True

    def test_absent_in_strict_template(self):
        assert _detect_developer_role_support(STRICT_ROLE_TEMPLATE) is False


class TestSafeApplyChatTemplateDeveloperRole:
    @pytest.fixture
    def model_config(self):
        return ModelConfig(
            "facebook/opt-125m",
            tokenizer="facebook/opt-125m",
            tokenizer_mode="auto",
            trust_remote_code=False,
            dtype="float16",
        )

    @pytest.fixture
    def tokenizer(self):
        return get_tokenizer("facebook/opt-125m")

    def test_developer_converted_to_system_for_chatml(self, model_config, tokenizer):
        conversation: list[ConversationMessage] = [
            {"role": "developer", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"},
        ]
        result = safe_apply_chat_template(
            model_config,
            tokenizer,
            conversation,
            chat_template=CHATML_TEMPLATE,
            tokenize=False,
            add_generation_prompt=True,
        )
        assert "<|im_start|>system" in result
        assert "You are a helpful assistant." in result
        assert "<|im_start|>developer" not in result

    def test_developer_preserved_when_template_supports_it(
        self, model_config, tokenizer
    ):
        conversation: list[ConversationMessage] = [
            {"role": "developer", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"},
        ]
        result = safe_apply_chat_template(
            model_config,
            tokenizer,
            conversation,
            chat_template=TEMPLATE_WITH_DEVELOPER,
            tokenize=False,
            add_generation_prompt=True,
        )
        assert "<|im_start|>developer" in result
        assert "You are a helpful assistant." in result

    def test_developer_does_not_crash_strict_template(self, model_config, tokenizer):
        conversation: list[ConversationMessage] = [
            {"role": "developer", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"},
        ]
        result = safe_apply_chat_template(
            model_config,
            tokenizer,
            conversation,
            chat_template=STRICT_ROLE_TEMPLATE,
            tokenize=False,
            add_generation_prompt=True,
        )
        assert "<|im_start|>system" in result
        assert "You are a helpful assistant." in result

    def test_no_developer_messages_no_overhead(self, model_config, tokenizer):
        conversation: list[ConversationMessage] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]
        result = safe_apply_chat_template(
            model_config,
            tokenizer,
            conversation,
            chat_template=CHATML_TEMPLATE,
            tokenize=False,
            add_generation_prompt=True,
        )
        assert "<|im_start|>system" in result
        assert "You are helpful." in result

    def test_developer_at_non_first_position_consolidated(
        self, model_config, tokenizer
    ):
        conversation: list[ConversationMessage] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "developer", "content": "Be concise."},
            {"role": "user", "content": "What is 2+2?"},
        ]
        result = safe_apply_chat_template(
            model_config,
            tokenizer,
            conversation,
            chat_template=SYSTEM_FIRST_TEMPLATE,
            tokenize=False,
            add_generation_prompt=True,
        )
        assert "<|im_start|>system" in result
        assert "You are helpful." in result
        assert "Be concise." in result
        assert "What is 2+2?" in result

    def test_developer_only_no_prior_system(self, model_config, tokenizer):
        conversation: list[ConversationMessage] = [
            {"role": "user", "content": "Hello"},
            {"role": "developer", "content": "Be concise."},
            {"role": "user", "content": "What is 2+2?"},
        ]
        result = safe_apply_chat_template(
            model_config,
            tokenizer,
            conversation,
            chat_template=SYSTEM_FIRST_TEMPLATE,
            tokenize=False,
            add_generation_prompt=True,
        )
        assert "<|im_start|>system" in result
        assert "Be concise." in result


SYSTEM_FIRST_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}"
    "{% if not loop.first %}"
    "{{ raise_exception('System message must be at the beginning.') }}"
    "{% endif %}"
    "{{'<|im_start|>system\\n' + message['content'] + '<|im_end|>\\n'}}"
    "{% elif message['role'] == 'user' %}"
    "{{'<|im_start|>user\\n' + message['content'] + '<|im_end|>\\n'}}"
    "{% elif message['role'] == 'assistant' %}"
    "{{'<|im_start|>assistant\\n' + message['content'] + '<|im_end|>\\n'}}"
    "{% else %}"
    "{{ raise_exception('Unexpected message role: ' + message['role']) }}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "{{ '<|im_start|>assistant\\n' }}"
    "{% endif %}"
)


EFFORT_VALIDATING_TEMPLATE = (
    "{% if reasoning_effort is defined and "
    "reasoning_effort not in ['xhigh', 'medium', 'low'] %}"
    "{{ raise_exception('Unexpected reasoning effort ' + reasoning_effort + "
    "'. Supported types are xhigh (default), medium, and low.') }}"
    "{% endif %}"
    "{% for message in messages %}"
    "{{ message['role'] }}: {{ message['content'] }}\n"
    "{% endfor %}"
)

EFFORT_BREAKING_TEMPLATE = (
    "{% if reasoning_effort is defined %}"
    "{{ raise_exception('Template broke for an unrelated reason') }}"
    "{% endif %}"
    "{% for message in messages %}"
    "{{ message['role'] }}: {{ message['content'] }}\n"
    "{% endfor %}"
)


class TestApplyChatTemplateEffortTolerant:
    """Chat templates that reject unsupported reasoning_effort values should
    surface a 400-style client error instead of crashing the request."""

    @pytest.fixture
    def model_config(self):
        return ModelConfig(
            "facebook/opt-125m",
            tokenizer="facebook/opt-125m",
            tokenizer_mode="auto",
            trust_remote_code=False,
            dtype="float16",
        )

    @pytest.fixture
    def tokenizer(self):
        return get_tokenizer("facebook/opt-125m")

    def test_unsupported_effort_raises_bad_request(self, model_config, tokenizer):
        conversation: list[ConversationMessage] = [{"role": "user", "content": "Hello"}]
        with pytest.raises(
            VLLMValidationError,
            match="Unexpected reasoning effort high",
        ) as excinfo:
            safe_apply_chat_template(
                model_config,
                tokenizer,
                conversation,
                chat_template=EFFORT_VALIDATING_TEMPLATE,
                tokenize=False,
                reasoning_effort="high",
            )
        # The client sees exactly the template's own reason, with no wrapper
        # noise. It tells them which values are supported.
        assert str(excinfo.value) == (
            "Unexpected reasoning effort high. Supported types are xhigh "
            "(default), medium, and low."
        )

    def test_supported_effort_accepted(self, model_config, tokenizer):
        conversation: list[ConversationMessage] = [{"role": "user", "content": "Hello"}]
        result = safe_apply_chat_template(
            model_config,
            tokenizer,
            conversation,
            chat_template=EFFORT_VALIDATING_TEMPLATE,
            tokenize=False,
            reasoning_effort="medium",
        )
        assert result == "user: Hello\n"

    def test_non_effort_template_error_is_bad_request(self, model_config, tokenizer):
        conversation: list[ConversationMessage] = [{"role": "user", "content": "Hello"}]
        with pytest.raises(VLLMValidationError, match="unrelated reason"):
            safe_apply_chat_template(
                model_config,
                tokenizer,
                conversation,
                chat_template=EFFORT_BREAKING_TEMPLATE,
                tokenize=False,
                reasoning_effort="high",
            )


def test_template_error_reason_prefers_template_error():
    # Upstream wrappers must not hide the template's own reason from clients.
    reason = jinja2.TemplateError("Unexpected reasoning effort high")
    wrapper = ValueError(f"An error occurred while rendering the template: {reason}")
    wrapper.__cause__ = reason
    assert _template_error_reason(wrapper) == str(reason)
    assert _template_error_reason(reason) == str(reason)


def test_template_error_reason_falls_back_to_message():
    err = ValueError("plain failure")
    assert _template_error_reason(err) == "plain failure"


class TestConsolidateSystemMessages:
    def test_no_system_messages_unchanged(self):
        conversation = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]
        result = _consolidate_system_messages(conversation)
        assert result == conversation

    def test_single_system_at_start_unchanged(self):
        conversation = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]
        result = _consolidate_system_messages(conversation)
        assert result == conversation

    def test_system_at_non_first_position_moved(self):
        conversation = [
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": "You are helpful."},
        ]
        result = _consolidate_system_messages(conversation)
        assert result[0]["role"] == "system"
        assert result[0]["content"] == "You are helpful."
        assert result[1]["role"] == "user"
        assert result[1]["content"] == "Hello"

    def test_multiple_system_messages_merged(self):
        conversation = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": "Be concise."},
        ]
        result = _consolidate_system_messages(conversation)
        assert len(result) == 2
        assert result[0]["role"] == "system"
        assert result[0]["content"] == "You are helpful.\n\nBe concise."
        assert result[1]["role"] == "user"

    def test_list_content_handled(self):
        conversation = [
            {"role": "user", "content": "Hello"},
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "Rule 1."},
                    {"type": "text", "text": "Rule 2."},
                ],
            },
        ]
        result = _consolidate_system_messages(conversation)
        assert result[0]["role"] == "system"
        assert result[0]["content"] == "Rule 1.\nRule 2."
        assert result[1]["role"] == "user"

    def test_does_not_mutate_original(self):
        conversation = [
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": "You are helpful."},
        ]
        original_len = len(conversation)
        _consolidate_system_messages(conversation)
        assert len(conversation) == original_len
        assert conversation[0]["role"] == "user"
        assert conversation[1]["role"] == "system"


GRANITE_20B_FC_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


class TestGranite20bFcSystemMessage:
    """`examples/tool_chat_template_granite_20b_fc.jinja` regression tests.

    The template lifts the system message out of the conversation and renders
    it as a `SYSTEM:` preamble, so its message loop has no branch for the
    system role. Iterating the raw `messages` reached that missing branch and
    raised, which `safe_apply_chat_template` surfaces as a 400, rejecting the
    ordinary OpenAI request shape.
    """

    @pytest.fixture
    def chat_template(self):
        template = load_chat_template(
            EXAMPLES_DIR / "tool_chat_template_granite_20b_fc.jinja"
        )
        assert isinstance(template, str)
        return template

    @pytest.fixture
    def model_config(self):
        return ModelConfig(
            "facebook/opt-125m",
            tokenizer="facebook/opt-125m",
            tokenizer_mode="auto",
            trust_remote_code=False,
            dtype="float16",
        )

    @pytest.fixture
    def tokenizer(self):
        return get_tokenizer("facebook/opt-125m")

    def test_system_message_renders_once_as_the_preamble(
        self, model_config, tokenizer, chat_template
    ):
        conversation: list[ConversationMessage] = [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "What is the weather in Paris?"},
        ]
        result = safe_apply_chat_template(
            model_config,
            tokenizer,
            conversation,
            tools=GRANITE_20B_FC_TOOLS,
            chat_template=chat_template,
            tokenize=False,
            add_generation_prompt=True,
        )
        assert "SYSTEM: You are a terse assistant." in result
        # Once as the preamble, and never again from the message loop.
        assert result.count("You are a terse assistant.") == 1
        assert "USER: What is the weather in Paris?" in result
        assert result.rstrip().endswith("ASSISTANT:")

    def test_generation_prompt_survives_an_empty_message_loop(
        self, model_config, tokenizer, chat_template
    ):
        """The assistant cue is emitted outside the loop, so it still renders
        when the system message was the only one."""
        conversation: list[ConversationMessage] = [
            {"role": "system", "content": "You are a terse assistant."},
        ]
        result = safe_apply_chat_template(
            model_config,
            tokenizer,
            conversation,
            tools=GRANITE_20B_FC_TOOLS,
            chat_template=chat_template,
            tokenize=False,
            add_generation_prompt=True,
        )
        assert result.rstrip().endswith("ASSISTANT:")


class TestAutoContentFormatPerMessage:
    """Per-message `auto` content format selection in `HfRenderer`."""

    USER_PARTS_ONLY_TEMPLATE = (
        "{%- if messages[0]['role'] == 'system' -%}"
        "{{- '<|im_start|>system\n' ~ (messages[0]['content'] | string) "
        "~ '<|im_end|>\n' }}"
        "{%- set loop_messages = messages[1:] -%}"
        "{%- else -%}{%- set loop_messages = messages -%}{%- endif -%}"
        "{%- for message in loop_messages -%}"
        "{%- if message['role'] == 'user' -%}"
        "{{- '<|im_start|>user\n' }}"
        "{%- if message['content'] is string -%}{{- message['content'] }}"
        "{%- else -%}"
        "{%- for p in message['content'] -%}"
        "{%- if p['type'] == 'text' -%}{{- p['text'] }}{%- endif -%}"
        "{%- endfor -%}{%- endif -%}{{- '<|im_end|>\n' }}"
        "{%- elif message['role'] == 'assistant' -%}"
        "{{- '<|im_start|>assistant\n' }}"
        "{%- if message.get('tool_calls') -%}"
        "{%- if message['content'] is string and message['content'] -%}"
        "{{- message['content'] }}{%- endif -%}{{- '<tool_call>' }}"
        "{%- elif message['content'] is string -%}"
        "{{- '<think></think>' ~ message['content'] }}"
        "{%- else -%}{{- message['content'] | string }}{%- endif -%}"
        "{{- '<|im_end|>\n' }}"
        "{%- endif -%}{%- endfor -%}"
        "{%- if add_generation_prompt -%}"
        "{{- '<|im_start|>assistant\n<think>\n' }}{%- endif -%}"
    )
    STRICT_SYSTEM_STRING_TEMPLATE = (
        "{%- for m in messages -%}"
        "{%- if m['role'] == 'system' -%}"
        "{{- '<sys>' + m['content'] + '</sys>\n' }}"
        "{%- elif m['role'] == 'user' -%}"
        "{{- '<user>' }}"
        "{%- if m['content'] is string -%}{{- m['content'] }}"
        "{%- else -%}{%- for p in m['content'] -%}"
        "{%- if p['type'] == 'text' -%}{{- p['text'] }}{%- endif -%}"
        "{%- endfor -%}{%- endif -%}{{- '</user>\n' }}"
        "{%- endif -%}{%- endfor -%}"
    )
    PARTS_ONLY_TEMPLATE = (
        "{%- for m in messages -%}{{- m['role'] ~ ':' }}"
        "{%- for p in m['content'] -%}"
        "{%- if p['type'] == 'text' -%}{{- p['text'] }}{%- endif -%}"
        "{%- endfor -%}{{- '\n' }}{%- endfor -%}"
    )
    CUSTOM_KWARG_PARTS_TEMPLATE = (
        "{%- if required_flag -%}"
        "{%- for m in messages -%}{{- m['role'] ~ ':' }}"
        "{%- for p in m['content'] -%}"
        "{%- if p['type'] == 'text' -%}{{- p['text'] }}{%- endif -%}"
        "{%- endfor -%}{{- '\n' }}{%- endfor -%}"
        "{%- else -%}{{ raise_exception('required_flag required') }}{%- endif -%}"
    )

    @pytest.fixture
    def renderer(self, tmp_path):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import GPT2Config, TokenizersBackend

        GPT2Config(architectures=["GPT2LMHeadModel"]).save_pretrained(tmp_path)
        tok = Tokenizer(WordLevel({"<unk>": 0, "<s>": 1, "</s>": 2}, unk_token="<unk>"))
        tok.pre_tokenizer = Whitespace()
        hf_tokenizer = TokenizersBackend(
            tokenizer_object=tok, unk_token="<unk>", bos_token="<s>", eos_token="</s>"
        )
        hf_tokenizer.name_or_path = str(tmp_path)
        model_config = ModelConfig(model=str(tmp_path), skip_tokenizer_init=True)
        r = HfRenderer(VllmConfig(model_config=model_config), tokenizer=hf_tokenizer)
        try:
            yield r
        finally:
            r.shutdown()

    def _params(
        self,
        chat_template: str,
        *,
        content_format: str = "auto",
        extra_kwargs: dict | None = None,
    ):
        from vllm.renderers.params import ChatParams

        kwargs = {
            "tokenize": False,
            "add_generation_prompt": True,
            **(extra_kwargs or {}),
        }
        return ChatParams(
            chat_template=chat_template,
            chat_template_content_format=content_format,  # type: ignore[arg-type]
            chat_template_kwargs=kwargs,
        )

    @pytest.mark.asyncio
    async def test_auto_renders_system_and_assistant_as_strings_sync_and_async(
        self, renderer
    ):
        messages = [
            {"role": "system", "content": "You're helpful"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "I'm"},
                    {"type": "text", "text": "here"},
                ],
            },
            {"role": "assistant", "content": "It's fine"},
            {"role": "user", "content": "Thanks"},
        ]
        expected = (
            "<|im_start|>system\nYou're helpful<|im_end|>\n"
            "<|im_start|>user\nI'mhere<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>It's fine<|im_end|>\n"
            "<|im_start|>user\nThanks<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n"
        )
        params = self._params(self.USER_PARTS_ONLY_TEMPLATE)
        _, sync_prompt = renderer.render_messages(messages, params)
        _, async_prompt = await renderer.render_messages_async(messages, params)
        assert sync_prompt["prompt"] == expected
        assert async_prompt["prompt"] == expected

    def test_auto_preserves_assistant_text_with_tool_calls_and_system_parts(
        self, renderer
    ):
        messages = [
            {"role": "system", "content": [{"type": "text", "text": "Be terse"}]},
            {"role": "user", "content": "Check weather"},
            {
                "role": "assistant",
                "content": "Calling tool.",
                "tool_calls": [
                    {
                        "id": "call1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{}"},
                    }
                ],
            },
            {"role": "user", "content": "Thanks"},
        ]
        _, prompt = renderer.render_messages(
            messages, self._params(self.USER_PARTS_ONLY_TEMPLATE)
        )
        assert "<|im_start|>system\nBe terse<|im_end|>\n" in prompt["prompt"]
        assert (
            "<|im_start|>assistant\nCalling tool.<tool_call><|im_end|>\n"
            in prompt["prompt"]
        )

    @pytest.mark.parametrize("role", ["system", "developer"])
    def test_auto_avoids_type_error_for_strict_string_system_role(self, renderer, role):
        messages = [
            {"role": role, "content": "System policy"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "A"},
                    {"type": "text", "text": "B"},
                ],
            },
        ]
        _, prompt = renderer.render_messages(
            messages, self._params(self.STRICT_SYSTEM_STRING_TEMPLATE)
        )
        assert prompt["prompt"] == "<sys>System policy</sys>\n<user>AB</user>\n"

    def test_auto_keeps_parts_for_parts_only_and_custom_kwarg_templates(self, renderer):
        messages = [
            {"role": "system", "content": "Be brief"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]
        _, parts_only = renderer.render_messages(
            messages, self._params(self.PARTS_ONLY_TEMPLATE)
        )
        assert parts_only["prompt"] == "system:Be brief\nuser:Hello\nassistant:Hi\n"

        _, custom_kw = renderer.render_messages(
            [{"role": "user", "content": "Hello"}],
            self._params(
                self.CUSTOM_KWARG_PARTS_TEMPLATE, extra_kwargs={"required_flag": True}
            ),
        )
        assert custom_kw["prompt"] == "user:Hello\n"

    def test_explicit_content_format_overrides_auto_probe(self, renderer):
        messages = [
            {"role": "system", "content": "You're helpful"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "I'm"},
                    {"type": "text", "text": "here"},
                ],
            },
        ]
        _, prompt_openai = renderer.render_messages(
            messages,
            self._params(self.USER_PARTS_ONLY_TEMPLATE, content_format="openai"),
        )
        assert (
            "[{'type': 'text', 'text': \"You're helpful\"}]" in prompt_openai["prompt"]
        )
        _, prompt_string = renderer.render_messages(
            messages,
            self._params(self.USER_PARTS_ONLY_TEMPLATE, content_format="string"),
        )
        assert "<|im_start|>user\nI'm\nhere<|im_end|>\n" in prompt_string["prompt"]

    def test_probe_media_tool_only_developer_and_tool_reference_capabilities(self):
        image_only = (
            "{%- for m in messages -%}"
            "{%- if m['content'] is string -%}{{ m['content'] }}"
            "{%- else -%}{%- for p in m['content'] -%}"
            "{%- if p['type'] == 'text' -%}{{ p['text'] }}"
            "{%- elif p['type'] == 'image' -%}<image>{%- endif -%}"
            "{%- endfor -%}{%- endif -%}{%- endfor -%}"
        )
        caps = _probe_content_capabilities(image_only)
        assert caps.typed_media == frozenset({"image"})
        assert (
            caps.content_format_for(
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "http://x"}}
                    ],
                }
            )
            == "openai"
        )
        assert (
            caps.content_format_for(
                {
                    "role": "user",
                    "content": [
                        {"type": "audio_url", "audio_url": {"url": "http://x"}}
                    ],
                }
            )
            == "string"
        )

        audio_only = (
            "{%- for m in messages -%}"
            "{%- if m['content'] is iterable and m['content'] is not string -%}"
            "{%- for p in m['content'] -%}"
            "{%- if p['type'] == 'audio' -%}<audio>{%- endif -%}"
            "{%- endfor -%}{%- endif -%}{%- endfor -%}"
        )
        asr_caps = _probe_content_capabilities(audio_only)
        assert asr_caps.typed_media == frozenset({"audio"})
        assert "user" not in asr_caps.typed_roles
        assert (
            asr_caps.content_format_for(
                {
                    "role": "user",
                    "content": [
                        {"type": "audio_url", "audio_url": {"url": "http://x"}}
                    ],
                }
            )
            == "openai"
        )
        assert (
            asr_caps.content_format_for({"role": "user", "content": "hi"}) == "string"
        )

        tool_only = (
            "{%- if not tools -%}{{ raise_exception('tools required') }}{%- endif -%}"
            "{%- for m in messages -%}"
            "{%- if m['role'] == 'developer' -%}"
            "{%- for p in m['content'] -%}{{ p['text'] }}{%- endfor -%}"
            "{%- elif m['role'] == 'user' -%}"
            "{%- if m['content'] is string -%}{{ m['content'] }}"
            "{%- else -%}{%- for p in m['content'] -%}{{ p['text'] }}{%- endfor -%}"
            "{%- endif -%}"
            "{%- elif m['role'] == 'tool' -%}"
            "{%- if m['content'] is iterable and m['content'] is not string -%}"
            "{%- for p in m['content'] -%}"
            "{%- if p['type'] == 'tool_reference' -%}"
            "<ref>{{ p['name'] }}</ref>{%- endif -%}"
            "{%- endfor -%}{%- else -%}{{ m['content'] }}{%- endif -%}"
            "{%- else -%}{{ m['content'] | string }}{%- endif -%}{%- endfor -%}"
        )
        tool_caps = _probe_content_capabilities(tool_only)
        assert tool_caps.renders_any() is True
        assert tool_caps.supports_developer is True
        assert "developer" in tool_caps.typed_roles
        assert "system" not in tool_caps.typed_roles
        assert (
            tool_caps.content_format_for({"role": "developer", "content": "p"})
            == "openai"
        )
        assert (
            tool_caps.content_format_for({"role": "system", "content": "p"}) == "string"
        )
        assert (
            tool_caps.content_format_for(
                {
                    "role": "tool",
                    "tool_call_id": "call1",
                    "content": [{"type": "tool_reference", "name": "get_weather"}],
                }
            )
            == "openai"
        )
        assert (
            tool_caps.content_format_for(
                {"role": "tool", "tool_call_id": "call1", "content": "ok"}
            )
            == "string"
        )
        assert (
            tool_caps.content_format_for({"role": "custom_role", "content": "x"})
            == "string"
        )

    def test_probe_passes_none_for_tools_and_documents(self, renderer):
        template = (
            "{%- if tools is not none -%}{{ tools | tojson }}{%- endif -%}"
            "{%- if documents is not none -%}{{ documents | tojson }}{%- endif -%}"
            "{%- for m in messages -%}"
            "{%- if m['role'] == 'system' -%}"
            "{{- '<sys>' + m['content'] + '</sys>\n' }}"
            "{%- elif m['role'] == 'user' -%}"
            "{{- '<user>' }}"
            "{%- if m['content'] is string -%}{{- m['content'] }}"
            "{%- else -%}{%- for p in m['content'] -%}"
            "{%- if p['type'] == 'text' -%}{{- p['text'] }}{%- endif -%}"
            "{%- endfor -%}{%- endif -%}{{- '</user>\n' }}"
            "{%- endif -%}{%- endfor -%}"
        )
        caps = _probe_content_capabilities(template)
        assert caps.renders_any() is True
        assert caps.string is True
        assert "user" in caps.typed_roles
        assert "system" not in caps.typed_roles

        messages = [
            {"role": "system", "content": "Policy"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Hi"},
                    {"type": "text", "text": "!"},
                ],
            },
        ]
        _, prompt = renderer.render_messages(messages, self._params(template))
        assert prompt["prompt"] == "<sys>Policy</sys>\n<user>Hi!</user>\n"

    def test_probe_respects_default_chat_template_kwargs_without_collision(
        self, renderer
    ):
        from vllm.renderers.params import RawChatParams
        from vllm.renderers.types import ChatTemplateConfig

        template = (
            "{%- if bos_token != '<BOS>' -%}"
            "{{ raise_exception('bos_token override required') }}"
            "{%- endif -%}"
            "{%- for m in messages -%}"
            "{%- if use_parts -%}"
            "{%- if m['content'] is string -%}"
            "{{ bos_token ~ m['role'] ~ ':' ~ m['content'] ~ '\n' }}"
            "{%- else -%}{{ bos_token ~ m['role'] ~ ':' }}"
            "{%- for p in m['content'] -%}"
            "{%- if p['type'] == 'text' -%}{{ p['text'] }}{%- endif -%}"
            "{%- endfor -%}{{ '\n' }}{%- endif -%}"
            "{%- else -%}"
            "{{ bos_token ~ m['role'] ~ ':' + m['content'] + '\n' }}"
            "{%- endif -%}"
            "{%- endfor -%}"
        )
        assert (
            _canonicalize_probe_kwargs(
                {
                    "use_parts": True,
                    "messages": ["ignored"],
                    "tools": [],
                    "documents": [],
                    "add_generation_prompt": False,
                    "continue_final_message": True,
                    "tokenize": True,
                    "return_dict": True,
                    "chat_template": "ignored",
                    "unserializable": object(),
                }
            )
            == '{"use_parts":true}'
        )

        tokenizer = renderer.get_tokenizer()
        renderer_parts = HfRenderer(renderer.config, tokenizer=tokenizer)
        renderer_strings = HfRenderer(renderer.config, tokenizer=tokenizer)
        try:
            renderer_parts.set_chat_template_config(
                ChatTemplateConfig(
                    default_chat_template_kwargs={
                        "use_parts": True,
                        "bos_token": "<BOS>",
                    }
                )
            )
            renderer_strings.set_chat_template_config(
                ChatTemplateConfig(
                    default_chat_template_kwargs={
                        "use_parts": False,
                        "bos_token": "<BOS>",
                    }
                )
            )
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "A"},
                        {"type": "text", "text": "B"},
                    ],
                }
            ]
            raw = RawChatParams(
                chat_template=template,
                chat_template_kwargs={"tokenize": False, "add_generation_prompt": True},
            )
            params_parts = raw.resolve(renderer_parts.chat_template_config)
            params_strings = raw.resolve(renderer_strings.chat_template_config)

            # Untrusted per-request kwargs must not alter the probe cache key.
            params_extra = RawChatParams(
                chat_template=template,
                chat_template_kwargs={
                    "tokenize": False,
                    "add_generation_prompt": True,
                    "request_only_flag": "untrusted",
                },
            ).resolve(renderer_parts.chat_template_config)
            assert (
                renderer_parts._prepare_content_probe(params_parts)[1]
                == renderer_parts._prepare_content_probe(params_extra)[1]
            )

            _, prompt_parts = renderer_parts.render_messages(messages, params_parts)
            _, prompt_strings = renderer_strings.render_messages(
                messages, params_strings
            )
            _, prompt_parts_again = renderer_parts.render_messages(
                messages, params_parts
            )
            assert prompt_parts.get("prompt") == "<BOS>user:AB\n"
            assert prompt_strings.get("prompt") == "<BOS>user:A\nB\n"
            assert prompt_parts_again.get("prompt") == "<BOS>user:AB\n"
        finally:
            renderer_parts.shutdown()
            renderer_strings.shutdown()

    def test_content_capabilities_lru_eviction_and_special_tokens_cache(
        self, renderer, monkeypatch
    ):
        import vllm.renderers.hf as hf_mod

        cache: OrderedDict[Any, Any] = OrderedDict()
        monkeypatch.setattr(hf_mod, "_CONTENT_CAPABILITIES", cache)

        probe_calls = 0
        orig_probe = hf_mod._probe_content_capabilities

        def counting_probe(*args: Any, **kwargs: Any) -> Any:
            nonlocal probe_calls
            probe_calls += 1
            return orig_probe(*args, **kwargs)

        monkeypatch.setattr(hf_mod, "_probe_content_capabilities", counting_probe)

        def _make_template(tag: str) -> str:
            return (
                f"{{%- for m in messages -%}}{tag}:"
                "{%- if m['content'] is string -%}{{ m['content'] }}"
                "{%- else -%}{%- for p in m['content'] -%}"
                "{%- if p['type'] == 'text' -%}{{ p['text'] }}{%- endif -%}"
                "{%- endfor -%}{%- endif -%}{%- endfor -%}"
            )

        hot_template = _make_template("hot")
        hot_params = self._params(hot_template)
        _, hot_key = renderer._prepare_content_probe(hot_params)
        assert hot_key is not None

        renderer._resolve_message_content_format(hot_params)
        assert probe_calls == 1

        half = _CONTENT_FORMATS_MAXSIZE // 2
        cold_keys = []
        for idx in range(half):
            params = self._params(_make_template(f"cold_{idx}"))
            _, key = renderer._prepare_content_probe(params)
            cold_keys.append(key)
            renderer._resolve_message_content_format(params)

        # Touch hot entry to refresh its LRU position before overflow.
        calls_before_hit = probe_calls
        renderer._resolve_message_content_format(hot_params)
        assert probe_calls == calls_before_hit

        for idx in range(half, _CONTENT_FORMATS_MAXSIZE + 8):
            params = self._params(_make_template(f"cold_{idx}"))
            renderer._resolve_message_content_format(params)

        assert len(cache) == _CONTENT_FORMATS_MAXSIZE
        assert hot_key in cache
        assert cold_keys[0] not in cache

        calls_after_overflow = probe_calls
        renderer._resolve_message_content_format(hot_params)
        assert probe_calls == calls_after_overflow

        class _CountingTokenizer:
            def __init__(self) -> None:
                self.reads = 0

            @property
            def special_tokens_map(self) -> dict[str, str]:
                self.reads += 1
                return {"bos_token": "<s>", "eos_token": "</s>"}

        counting_tok: Any = _CountingTokenizer()
        first = _extract_probe_special_tokens(counting_tok)
        second = _extract_probe_special_tokens(counting_tok)
        assert counting_tok.reads == 1
        assert first is second
        assert first == (("bos_token", "<s>"), ("eos_token", "</s>"))
