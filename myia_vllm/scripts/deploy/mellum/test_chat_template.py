"""Rendering tests for the Mellum chat-template override shipped next to the launcher.

Pure Jinja2, no GPU, no model download. Run from the repo root:
    python -I -m pytest myia_vllm/scripts/deploy/mellum/test_chat_template.py -q -p no:cacheprovider

The override differs from the model's stock template by one condition: when the last message is a
tool response, the generation prompt closes the think block even though thinking is enabled.
Mellum answers a tool result without opening a think block, so the stock prompt leaves `</think>`
missing and the qwen3 reasoning parser files the whole answer under `reasoning` (measured:
`content` empty, `finish=stop`, 24 tokens, 4/4 seeds).
"""
import json
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment

TEMPLATE = Path(__file__).resolve().parent / 'chat_template.jinja'
OPEN = '<|im_start|>assistant\n'
CLOSED = OPEN + '<think>\n\n</think>\n\n'
TOOLS = [{'type': 'function', 'function': {
    'name': 'get_weather',
    'description': "Donne la météo actuelle d'une ville.",
    'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}]
USER = [{'role': 'user', 'content': 'Quelle est la météo à Paris ?'}]
TOOL_CALL = {'role': 'assistant', 'content': '', 'tool_calls': [
    {'id': 'call_1', 'type': 'function', 'function': {'name': 'get_weather', 'arguments': '{"city": "Paris"}'}}]}
TOOL_TURN = [USER[0], TOOL_CALL, {'role': 'tool', 'tool_call_id': 'call_1', 'content': '"ensoleillé, 17 °C"'}]


def _tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False, **kwargs):
    """Same filter as transformers' compile_jinja_template (plain JSON, no HTML escaping)."""
    return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators,
                      sort_keys=sort_keys, **kwargs)


def render(messages, enable_thinking, tools=TOOLS, template=TEMPLATE):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters['tojson'] = _tojson
    source = Path(template).read_text(encoding='utf-8')
    return env.from_string(source).render(messages=messages, tools=tools, add_generation_prompt=True,
                                          enable_thinking=enable_thinking)


def test_template_is_lf_only():
    assert b'\r' not in TEMPLATE.read_bytes()


def test_tool_continuation_closes_the_think_block_when_thinking_is_on():
    text = render(TOOL_TURN, True)
    assert text.endswith('<tool_response>\n"ensoleillé, 17 °C"\n</tool_response><|im_end|>\n' + CLOSED)
    assert text.count(OPEN) == 2


def test_stock_behaviour_is_unchanged_everywhere_else():
    assert render(USER, True).endswith(OPEN)
    assert render(USER, False).endswith(CLOSED)
    assert render(TOOL_TURN, False).endswith(CLOSED)
    # Without tools the prompt layout is the plain one, and the tool rule cannot fire.
    assert render(TOOL_TURN, True, tools=None).endswith(CLOSED)


def test_override_equals_stock_on_a_tool_turn_with_thinking_disabled():
    """The override's tool-turn prompt is byte-identical to the stock template's thinking-off prompt:
    that equality is what makes the measured `enable_thinking=False` continuation the same request."""
    stock = TEMPLATE.read_text(encoding='utf-8').replace(
        "    {%- if (enable_thinking is defined and enable_thinking is false) or messages[-1].role == 'tool' %}\n",
        "    {%- if enable_thinking is defined and enable_thinking is false %}\n")
    assert stock != TEMPLATE.read_text(encoding='utf-8')
    tmp = TEMPLATE.parent / 'chat_template.stock.jinja'
    try:
        tmp.write_text(stock, encoding='utf-8')
        assert render(TOOL_TURN, False, template=tmp) == render(TOOL_TURN, True)
    finally:
        tmp.unlink()
