"""Serve a tool turn's answer as `content`, whatever thinking flag the client sent.

Why this exists (measured 2026-12-06, Mellum 2.1 12B AWQ on vLLM v0.23.0):

- Mellum answers a tool result without think tags: no `<think>`, no `</think>`.
- vLLM's `Qwen3ReasoningParser.extract_reasoning` reads a missing `</think>` while
  thinking is enabled as a *truncated* output - "Everything generated so far is
  reasoning" - so a non-streaming client receives an EMPTY `content` and the whole
  answer under `reasoning`. Its streaming path is not affected: the serving layer
  detects through `prompt_is_reasoning_end` that reasoning already ended by reading
  the prompt's last tokens.
- `enable_thinking: false` is the parser's documented signal for "all output is
  content" (`if not self.thinking_enabled: return None, model_output`).

Setting that flag on a tool turn does change the chat template's render, but to
exactly what the deployed template already emits there: Mellum's template closes the
think block when the last message is a tool result, so both renders are
byte-identical. Measured with a seed-paired A/B against the running engine: same
227-token prompt, same 24-token answer, same text - only the field it lands in
changes. This rewrite therefore changes nothing in generation; it routes the answer
to `content`.

Deployment: `--middleware mellum_tool_turn.ToolTurnThinkingOff` with this directory
on `PYTHONPATH`. Scope is deliberately narrow: `/v1/chat/completions` only, and only
when the last message's role is `tool` (the same condition as the template).
"""
import json

_PATH_SUFFIX = '/chat/completions'


def rewrite_body(body):
    """Return the rewritten request body, or None when the request is left as it is."""
    try:
        payload = json.loads(body)
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    messages = payload.get('messages')
    if not isinstance(messages, list) or not messages:
        return None
    last = messages[-1]
    if not isinstance(last, dict) or last.get('role') != 'tool':
        return None
    kwargs = payload.get('chat_template_kwargs')
    if isinstance(kwargs, dict) and kwargs.get('enable_thinking') is False:
        return None
    kwargs = dict(kwargs) if isinstance(kwargs, dict) else {}
    kwargs['enable_thinking'] = False
    payload['chat_template_kwargs'] = kwargs
    return json.dumps(payload, ensure_ascii=False).encode('utf-8')


class ToolTurnThinkingOff:
    """Force `enable_thinking: false` when the last message is a tool result."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        path = scope.get('path', '')
        if scope.get('type') != 'http' or not path.endswith(_PATH_SUFFIX):
            await self.app(scope, receive, send)
            return

        chunks = []
        while True:
            message = await receive()
            if message['type'] == 'http.disconnect':
                return
            chunks.append(message.get('body', b''))
            if not message.get('more_body', False):
                break
        body = b''.join(chunks)
        new_body = rewrite_body(body)
        if new_body is None:
            new_body = body
        else:
            scope = dict(scope)
            headers = [
                (k, v) for k, v in scope.get('headers', [])
                if k.lower() != b'content-length'
            ]
            headers.append((b'content-length', str(len(new_body)).encode()))
            scope['headers'] = headers

        replayed = [False]

        async def replay():
            if not replayed[0]:
                replayed[0] = True
                return {'type': 'http.request', 'body': new_body, 'more_body': False}
            return await receive()

        await self.app(scope, replay, send)
