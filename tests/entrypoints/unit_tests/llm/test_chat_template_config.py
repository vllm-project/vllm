# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.renderers import RawChatParams
from vllm.renderers.chat_utils import ChatTemplateConfig
from vllm.sampling_params import SamplingParams


def test_chat_uses_constructor_template_config(vllm_runner, tmp_path):
    template = tmp_path / "chat.jinja"
    template.write_text(
        "{{ messages[-1].content[0].text }} {{ suffix | join(' ') }}"
        "{% if add_generation_prompt %} assistant:{% endif %}"
        "{% if custom is defined %} unexpected{% endif %}",
        encoding="utf-8",
    )
    config = ChatTemplateConfig(
        chat_template=template,
        chat_template_content_format="openai",
        default_chat_template_kwargs={
            "suffix": ["default"],
            "add_generation_prompt": False,
        },
    )
    with vllm_runner(
        "Qwen/Qwen3-0.6B", enforce_eager=True, chat_template_config=config
    ) as runner:
        messages = [{"role": "user", "content": "Hi"}]
        params = SamplingParams(temperature=0, max_tokens=1)
        assert runner.llm.chat_template == template.read_text(encoding="utf-8")
        mm_kwargs = {"fps": None, "num_frames": 16, "detail": "auto"}
        resolved = runner.llm.renderer.resolve_chat_params(
            RawChatParams(mm_processor_kwargs=mm_kwargs.copy())
        )
        assert resolved.mm_processor_kwargs == mm_kwargs
        renderer = runner.llm.renderer
        chat_params = renderer.resolve_chat_params(
            RawChatParams(chat_template_kwargs={"tokenize": True})
        )
        _, (rendered,) = renderer.render_chat([messages], chat_params)
        assert rendered["prompt"] == "Hi default"
        assert chat_params.chat_template_kwargs["tokenize"] is True
        (default_output,) = runner.llm.chat(messages, params)
        for unset in (None, "auto"):
            (output,) = runner.llm.chat(
                messages,
                params,
                chat_template_kwargs={"suffix": unset, "custom": unset},
            )
            assert output.prompt_token_ids == default_output.prompt_token_ids
        runner.llm.chat_template = (
            "{{ suffix | join(' ') }} {{ messages[-1].content[0].text }}"
            "{% if add_generation_prompt %} assistant:{% endif %}"
        )
        runner.llm.enqueue_chat(
            messages,
            params,
            add_generation_prompt=True,
            chat_template_kwargs={"suffix": ["explicit", "override"]},
        )
        (override_output,) = runner.llm.wait_for_completion()
        tokenizer = runner.llm.get_tokenizer()
        assert default_output.prompt_token_ids == tokenizer.encode(
            "Hi default", add_special_tokens=False
        )
        assert override_output.prompt_token_ids == tokenizer.encode(
            "explicit override Hi assistant:", add_special_tokens=False
        )
