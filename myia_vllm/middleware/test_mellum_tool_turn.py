"""Tests for the tool-turn middleware shipped with the Mellum launcher.

Pure Python, no GPU, no engine. Run from the repo root:
    python -I -m pytest myia_vllm/middleware/test_mellum_tool_turn.py \
        -q -p no:cacheprovider

The middleware exists because vLLM v0.23.0's Qwen3 reasoning parser files the whole
answer under `reasoning` when the output carries no `</think>` and thinking is on.
`enable_thinking: false` is its documented "everything is content" signal, and on a
tool turn the template render is unchanged (the deployed template already closes the
think block there), so the rewrite only moves the answer into `content`.
"""
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mellum_tool_turn import ToolTurnThinkingOff, rewrite_body  # noqa: E402

TOOL_TURN = [
    {'role': 'user', 'content': 'Quelle est la météo à Paris ?'},
    {'role': 'assistant', 'content': '', 'tool_calls': [
        {'id': 'call_1', 'type': 'function',
         'function': {'name': 'get_weather', 'arguments': '{"city": "Paris"}'}}]},
    {'role': 'tool', 'tool_call_id': 'call_1', 'content': 'ensoleillé, 17 °C'},
]
USER_TURN = [{'role': 'user', 'content': 'Bonjour'}]


def make_body(messages, **extra):
    payload = dict(model='po2026-mellum-awq', messages=messages, **extra)
    return json.dumps(payload).encode('utf-8')


def test_tool_turn_without_kwargs_gets_the_flag():
    out = json.loads(rewrite_body(make_body(TOOL_TURN)))
    assert out['chat_template_kwargs'] == {'enable_thinking': False}


def test_tool_turn_overrules_an_explicit_true_and_keeps_other_kwargs():
    out = json.loads(rewrite_body(make_body(TOOL_TURN, chat_template_kwargs={
        'enable_thinking': True, 'preserve_thinking': True})))
    assert out['chat_template_kwargs'] == {
        'enable_thinking': False, 'preserve_thinking': True}


def test_tool_turn_already_off_is_untouched():
    body = make_body(TOOL_TURN, chat_template_kwargs={'enable_thinking': False})
    assert rewrite_body(body) is None


def test_user_turn_is_untouched():
    assert rewrite_body(make_body(USER_TURN, tools=[{'type': 'function'}])) is None


def test_non_json_and_empty_messages_are_untouched():
    assert rewrite_body(b'not json') is None
    assert rewrite_body(b'[1, 2]') is None
    assert rewrite_body(make_body([])) is None
    assert rewrite_body(json.dumps({'model': 'x'}).encode()) is None


def _drive(scope, body):
    """Run the middleware over a fake app; return the scope and body the app saw."""
    seen = {}

    async def app(inner_scope, receive, send):
        seen['scope'] = inner_scope
        message = await receive()
        seen['body'] = message['body']
        seen['more_body'] = message['more_body']

    messages = [{'type': 'http.request', 'body': body, 'more_body': False}]

    async def receive():
        return messages.pop(0) if messages else {'type': 'http.disconnect'}

    async def send(message):
        pass

    asyncio.run(ToolTurnThinkingOff(app)(scope, receive, send))
    return seen


def test_middleware_rewrites_and_fixes_content_length():
    body = make_body(TOOL_TURN)
    scope = {'type': 'http', 'path': '/v1/chat/completions',
             'headers': [(b'content-type', b'application/json'),
                         (b'content-length', str(len(body)).encode())]}
    seen = _drive(scope, body)
    rewritten = json.loads(seen['body'])
    assert rewritten['chat_template_kwargs'] == {'enable_thinking': False}
    assert seen['more_body'] is False
    lengths = [v for k, v in seen['scope']['headers'] if k.lower() == b'content-length']
    assert lengths == [str(len(seen['body'])).encode()]
    assert seen['scope']['headers'][0] == (b'content-type', b'application/json')


def test_middleware_leaves_other_paths_alone():
    body = b'{"messages": [{"role": "tool", "content": "x"}]}'
    scope = {'type': 'http', 'path': '/v1/embeddings', 'headers': []}
    seen = _drive(scope, body)
    assert seen['body'] == body
