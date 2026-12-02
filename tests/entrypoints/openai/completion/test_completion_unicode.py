# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import cast

import pytest
import pytest_asyncio
from tokenizers import Tokenizer, decoders, normalizers, processors
from transformers import TokenizersBackend

from tests.utils import RemoteOpenAIServer
from vllm.tokenizers import get_tokenizer

UNICODE_SERVER_ARGS = [
    "--dtype",
    "float16",
    "--max-model-len",
    "128",
    "--max-num-seqs",
    "4",
    "--attention-backend",
    "TRITON_ATTN",
    "--gpu-memory-utilization",
    "0.15",
    "--kv-cache-memory-bytes",
    "67108864",
]


@pytest.fixture(scope="module")
def server(request):
    model_name, extra_args = request.param
    if isinstance(extra_args, str):
        extra_args = request.getfixturevalue(extra_args)
    with RemoteOpenAIServer(
        model_name,
        ["--enforce-eager", "--no-enable-prefix-caching", *extra_args],
        env_dict={"VLLM_USE_RUST_FRONTEND": "0", "VLLM_BATCH_INVARIANT": "1"},
    ) as remote_server:
        yield remote_server


@pytest_asyncio.fixture
async def client(server):
    async with server.get_async_client() as async_client:
        yield async_client


async def _get_echo_logprobs(client, model, prompt, stream, max_tokens, extra_body):
    request_prompt = [prompt] if prompt == "" else prompt
    reference = await client.completions.create(
        model=model,
        prompt=request_prompt,
        max_tokens=max(1, max_tokens),
        temperature=0,
        logprobs=0,
        extra_body={**extra_body, "return_token_ids": True},
    )
    response = await client.completions.create(
        model=model,
        prompt=request_prompt,
        echo=True,
        max_tokens=max_tokens,
        temperature=0,
        logprobs=0,
        stream=stream,
        extra_body=extra_body,
    )
    choices = (
        [chunk.choices[0] async for chunk in response] if stream else response.choices
    )
    text = "".join(c.text for c in choices)
    offsets = [o for c in choices for o in c.logprobs.text_offset]
    tokens = [t for c in choices for t in c.logprobs.tokens]
    return reference.choices[0], text, offsets, tokens


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server",
    [
        ("facebook/opt-125m", UNICODE_SERVER_ARGS),
        ("facebook/opt-125m", "unicode_unknown_trimmed_server_args"),
    ],
    indirect=True,
    scope="module",
)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("max_tokens", [0, 3])
@pytest.mark.parametrize("add_special_tokens", [False, True])
@pytest.mark.parametrize(
    "prompt,starts", [("Hi", [0]), ("  Hi", [0, 1]), ("</s>Hi", [0, 4])]
)
async def test_echo_ascii_offsets_with_added_bos(
    client, stream, max_tokens, add_special_tokens, prompt, starts
):
    model = (await client.models.list()).data[0].id
    reference, text, offsets, _ = await _get_echo_logprobs(
        client,
        model,
        prompt,
        stream,
        max_tokens,
        {"add_special_tokens": add_special_tokens},
    )
    expected = [0, *starts] if add_special_tokens else starts
    count = len(expected)
    assert len(reference.prompt_token_ids) == count
    assert text == prompt + (reference.text if max_tokens else "")
    assert offsets[:count] == expected
    assert offsets[count:] == (
        [len(prompt) + offset for offset in reference.logprobs.text_offset]
        if max_tokens
        else []
    )


def _unicode_trimmed_server_args(tmp_path_factory, *, replace=False):
    tokenizer = cast(TokenizersBackend, get_tokenizer("facebook/opt-125m"))
    backend = Tokenizer.from_str(tokenizer.backend_tokenizer.to_str())
    backend.post_processor = processors.Sequence(
        [processors.ByteLevel(trim_offsets=True), backend.post_processor]
    )
    steps = [backend.decoder, decoders.Fuse()]
    if replace:
        steps.append(decoders.Replace("\r\n", "\n"))
    backend.decoder = decoders.Sequence(steps)
    path = tmp_path_factory.mktemp("unicode-trimmed-tokenizer")
    TokenizersBackend(tokenizer_object=backend).save_pretrained(path)
    return [*UNICODE_SERVER_ARGS, "--tokenizer", str(path)]


@pytest.fixture(scope="module")
def unicode_trimmed_server_args(tmp_path_factory):
    return _unicode_trimmed_server_args(tmp_path_factory)


@pytest.fixture(scope="module")
def unicode_unknown_trimmed_server_args(tmp_path_factory):
    return _unicode_trimmed_server_args(tmp_path_factory, replace=True)


@pytest.fixture(scope="module")
def unicode_accent_server_args(tmp_path_factory):
    tokenizer = cast(TokenizersBackend, get_tokenizer("facebook/opt-125m"))
    backend = Tokenizer.from_str(tokenizer.backend_tokenizer.to_str())
    backend.normalizer = normalizers.StripAccents()
    backend.post_processor = processors.ByteLevel(trim_offsets=True)
    path = tmp_path_factory.mktemp("unicode-accent-tokenizer")
    TokenizersBackend(tokenizer_object=backend).save_pretrained(path)
    return [*UNICODE_SERVER_ARGS, "--tokenizer", str(path)]


def _fallback_server_args(tmp_path_factory, with_eos):
    tokenizer = cast(TokenizersBackend, get_tokenizer("facebook/opt-125m"))
    backend = Tokenizer.from_str(tokenizer.backend_tokenizer.to_str())
    backend.normalizer = normalizers.Lowercase()
    backend.post_processor = processors.Sequence(
        [
            processors.ByteLevel(trim_offsets=True),
            processors.TemplateProcessing(
                single="</s> $A </s>" if with_eos else "</s> $A",
                special_tokens=[("</s>", tokenizer.eos_token_id)],
            ),
        ]
    )
    path = tmp_path_factory.mktemp("unicode-fallback-tokenizer")
    TokenizersBackend(tokenizer_object=backend).save_pretrained(path)
    return [*UNICODE_SERVER_ARGS, "--tokenizer", str(path)]


@pytest.fixture(scope="module")
def fallback_bos_args(tmp_path_factory):
    return _fallback_server_args(tmp_path_factory, False)


@pytest.fixture(scope="module")
def fallback_bos_eos_args(tmp_path_factory):
    return _fallback_server_args(tmp_path_factory, True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server,starts",
    [
        (("facebook/opt-125m", "fallback_bos_args"), [0, 0, 1]),
        (("facebook/opt-125m", "fallback_bos_eos_args"), [0, 0, 1, 3]),
    ],
    indirect=["server"],
    scope="module",
)
@pytest.mark.parametrize("stream", [False, True])
async def test_echo_fallback_offsets_stay_in_text_order(client, stream, starts):
    model = (await client.models.list()).data[0].id
    prompt = "É x"
    ref, text, offsets, _ = await _get_echo_logprobs(
        client, model, prompt, stream, 3, {"add_special_tokens": True}
    )
    assert text == prompt + ref.text
    assert offsets == [*starts, *(len(prompt) + o for o in ref.logprobs.text_offset)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server",
    [("facebook/opt-125m", "unicode_accent_server_args")],
    indirect=True,
    scope="module",
)
@pytest.mark.parametrize("stream", [False, True])
async def test_echo_generation_boundary_without_prompt_alignment(client, stream):
    model = (await client.models.list()).data[0].id
    prompt = "e\u0301 x"
    reference, text, offsets, tokens = await _get_echo_logprobs(
        client, model, prompt, stream, 3, {"add_special_tokens": False}
    )
    count = len(reference.prompt_token_ids)
    assert "".join(tokens[:count]) != prompt
    assert text == prompt + reference.text
    assert offsets[count:] == [
        len(prompt) + offset for offset in reference.logprobs.text_offset
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server", [("facebook/opt-125m", "unicode_trimmed_server_args")], indirect=True
)
@pytest.mark.parametrize("stream", [False, True])
async def test_echo_literal_special_with_added_bos(client, server, stream):
    model = (await client.models.list()).data[0].id
    prompt = "</s>𐍈�a"
    reference, text, offsets, _ = await _get_echo_logprobs(
        client, model, prompt, stream, 1, {}
    )
    assert text == prompt + reference.text
    assert offsets == [0, 0, 4, 4, 4, 4, 5, 6, len(prompt)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server,contextual",
    [
        (("facebook/opt-125m", "unicode_trimmed_server_args"), True),
        (("facebook/opt-125m", "unicode_unknown_trimmed_server_args"), False),
    ],
    indirect=["server"],
    scope="module",
)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("max_tokens", [0, 3])
@pytest.mark.parametrize("return_token_offsets", [False, True])
@pytest.mark.parametrize(
    "prompt,expected",
    [("é x", [0, 1]), ("é  x", [0, 1, 2]), ("𐍈 x", [0, 0, 0, 0, 1])],
)
async def test_echo_unicode_offsets_preserve_trimmed_spaces(
    client,
    server,
    contextual,
    stream,
    max_tokens,
    return_token_offsets,
    prompt,
    expected,
):
    model = (await client.models.list()).data[0].id
    reference, text, offsets, tokens = await _get_echo_logprobs(
        client,
        model,
        prompt,
        stream,
        max_tokens,
        {"add_special_tokens": False, "return_token_offsets": return_token_offsets},
    )
    count = len(expected)
    assert len(reference.prompt_token_ids) == count
    assert text == prompt + (reference.text if max_tokens else "")
    prompt_offsets = offsets[:count]
    if not contextual and prompt == "𐍈 x":
        # Fallback may approximate split-byte starts, but must preserve the space.
        assert len(prompt_offsets) == count
        assert prompt_offsets == sorted(prompt_offsets)
        assert prompt_offsets[0] == 0 and prompt_offsets[-1] == 1
    else:
        assert prompt_offsets == expected
    assert tokens[count - 1] == " x"
    if len(set(expected)) == count:
        # Split UTF-8 tokens cannot reconstruct the prompt independently.
        assert "".join(tokens[:count]) == prompt
    assert offsets[count:] == (
        [len(prompt) + o for o in reference.logprobs.text_offset] if max_tokens else []
    )


@pytest.fixture(scope="module")
def unicode_eos_server_args(tmp_path_factory):
    tokenizer = cast(
        TokenizersBackend,
        get_tokenizer("mistralai/Mistral-7B-Instruct-v0.3", tokenizer_mode="hf"),
    )
    backend = Tokenizer.from_str(tokenizer.backend_tokenizer.to_str())
    backend.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>",
        special_tokens=[
            ("<s>", tokenizer.bos_token_id),
            ("</s>", tokenizer.eos_token_id),
        ],
    )
    path = tmp_path_factory.mktemp("unicode-eos-tokenizer")
    TokenizersBackend(
        tokenizer_object=backend, bos_token="<s>", eos_token="</s>"
    ).save_pretrained(path)
    return [*UNICODE_SERVER_ARGS, "--tokenizer", str(path)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server",
    [
        (
            "mistralai/Mistral-7B-Instruct-v0.3",
            "unicode_eos_server_args",
        )
    ],
    indirect=True,
)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("max_tokens", [0, 3])
@pytest.mark.parametrize("prompt", ["", " 𐍈x", " 𐍈x </s>", " 𐍈x  "])
async def test_echo_unicode_offsets_with_added_eos(
    client, server, stream, max_tokens, prompt
):
    model = (await client.models.list()).data[0].id
    reference, text, offsets, tokens = await _get_echo_logprobs(
        client, model, prompt, stream, max_tokens, {}
    )
    count = len(reference.prompt_token_ids)
    assert text == prompt + (reference.text if max_tokens else "")
    assert tokens[0] == "<s>" and offsets[0] == 0
    assert tokens[count - 1] == "</s>" and offsets[count - 1] == len(prompt)
    assert offsets[:count] == sorted(offsets[:count])
    if "</s>" in prompt:
        assert tokens[count - 2] == "</s>"
        assert offsets[count - 2] == prompt.index("</s>")
    if max_tokens:
        assert offsets[count:] == [
            len(prompt) + o for o in reference.logprobs.text_offset
        ]
    else:
        assert len(offsets) == count


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server",
    [
        (
            model,
            [
                *UNICODE_SERVER_ARGS,
                "--tokenizer-mode",
                mode,
            ],
        )
        for model, mode in [
            ("facebook/opt-125m", "auto"),
            ("mistralai/Mistral-7B-Instruct-v0.3", "auto"),
            ("mistralai/Mistral-7B-Instruct-v0.3", "mistral"),
        ]
    ],
    indirect=True,
    ids=["bytelevel", "hf-fallback", "native-fallback"],
)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("max_tokens", [0, 3])
@pytest.mark.parametrize("prompt", ["𐍈x", " 𐍈x", "a�x", "a�x suffix"])
@pytest.mark.parametrize("add_special_tokens", [False, True])
async def test_echo_unicode_offsets(
    client, server, stream, max_tokens, prompt, add_special_tokens
):
    """Prompt offsets refer to echoed characters, including split UTF-8."""
    model = (await client.models.list()).data[0].id
    extra_body = {"add_special_tokens": add_special_tokens}
    truncated = prompt.endswith(" suffix")
    if truncated:
        # Retain the complete Unicode prefix, including any added BOS in the
        # model inputs. The echo must exclude that added BOS after truncation.
        prefix = prompt.removesuffix(" suffix")
        prefix_response = await client.completions.create(
            model=model,
            prompt=prefix,
            max_tokens=1,
            temperature=0,
            extra_body={**extra_body, "return_token_ids": True},
        )
        extra_body.update(
            truncate_prompt_tokens=len(prefix_response.choices[0].prompt_token_ids),
            truncation_side="right",
        )
    reference, text, offsets, tokens = await _get_echo_logprobs(
        client, model, prompt, stream, max_tokens, extra_body
    )
    prompt_ids = reference.prompt_token_ids
    assert prompt_ids is not None
    if truncated:
        assert prompt_ids == prefix_response.choices[0].prompt_token_ids
        prompt = prefix
    count = len(prompt_ids) - int(truncated and add_special_tokens)
    assert text == prompt + (reference.text if max_tokens else "")
    assert offsets[count - 1] == len(prompt) - 1
    assert tokens[count - 1] == "x"
    if prompt == "𐍈x":
        assert offsets[: count - 1] == [0] * (count - 1)
    elif prompt == "a�x":
        assert offsets[:count] == [0] * (count - 2) + [1, 2]
    if max_tokens:
        assert offsets[count:] == [
            len(prompt) + o for o in reference.logprobs.text_offset
        ]
        assert tokens[count:] == reference.logprobs.tokens
    else:
        assert len(offsets) == count
