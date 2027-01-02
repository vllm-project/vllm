# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for ScoringIOProcessor helpers."""

import asyncio
import json
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from threading import Barrier, Event
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, Mock

import pytest
import torch
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import (
    Mistral3Config,
    Qwen3Config,
    Qwen3VLConfig,
    TokenizersBackend,
)

from vllm import PoolingParams, TokensPrompt
from vllm.config import ModelConfig, VllmConfig
from vllm.connections import HTTPConnection, MediaRequestDownloadSizeExceededError
from vllm.engine.protocol import EngineClient
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.pooling.base.io_processor import PoolingIOProcessor
from vllm.entrypoints.pooling.scoring.io_processor import (
    BiEncoderIOProcessor,
    CrossEncoderIOProcessor,
    JinaRankingIOProcessor,
    LateInteractionIOProcessor,
    _apply_post_tokenization_to_token_type_ids,
)
from vllm.entrypoints.pooling.scoring.protocol import (
    ScoreDataRequest,
    ScoreQueriesDocumentsRequest,
)
from vllm.entrypoints.pooling.scoring.serving import ServingScores
from vllm.entrypoints.pooling.scoring.types import (
    ScoreContentPartParam,
    ScoreData,
    ScoringData,
)
from vllm.entrypoints.pooling.scoring.utils import (
    compress_token_type_ids,
    score_data_to_prompts,
    score_data_to_prompts_async,
)
from vllm.entrypoints.pooling.types import (
    EncodeCMPLRenderParams,
    OfflineScoringInputsContext,
    PoolingEngineInput,
    PoolingServeContext,
    ScoringRenderParams,
)
from vllm.exceptions import VLLMUnprocessableEntityError, VLLMValidationError
from vllm.model_executor.models.jina_vl import JinaVLForSequenceClassification
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.media.connector import MediaConnector, merge_media_io_kwargs
from vllm.multimodal.utils import encode_image_url
from vllm.outputs import PoolingOutput, PoolingRequestOutput, RequestError
from vllm.renderers import TokenizeParams
from vllm.renderers.chat_utils import (
    AsyncMultiModalItemTracker,
    ChatTemplateConfig,
    MultiModalItemTracker,
)
from vllm.renderers.chat_utils.item_tracker import (
    MediaRequestBudgets,
    use_media_request_budgets,
)
from vllm.renderers.hf import HfRenderer
from vllm.tokenizers import TokenizerLike
from vllm.tokenizers.hf import get_cached_tokenizer
from vllm.v1.engine.input_processor import InputProcessor

pytestmark = pytest.mark.skip_global_cleanup


@dataclass
class _DummyTokenizer:
    truncation_side: str = "left"
    # Outside the range of the prompt ids below, so a test can tell a pad
    # token apart from a real one.
    pad_token_id: int = 99999
    pad_token_type_id: int = 0


@pytest.fixture
def scoring_tokenizer():
    vocab = {
        "[UNK]": 0,
        "[CLS]": 1,
        "[SEP]": 2,
        "a": 3,
        "bc": 4,
        "##b": 5,
        "##c": 6,
    }
    backend = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )

    return TokenizersBackend(
        tokenizer_object=backend,
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )


@pytest.fixture
def llm_reranker_processor(tmp_path, scoring_tokenizer):
    Qwen3Config(
        architectures=["Qwen3ForSequenceClassification"], use_sep_token=False
    ).save_pretrained(tmp_path)
    scoring_tokenizer.save_pretrained(tmp_path)
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path),
            runner="pooling",
            max_model_len=64,
            enforce_eager=True,
        )
    )
    tokenizer = get_cached_tokenizer(TokenizersBackend.from_pretrained(tmp_path))
    renderer = HfRenderer(config, tokenizer)
    try:
        yield CrossEncoderIOProcessor(config, renderer, ChatTemplateConfig())
    finally:
        renderer.shutdown()


def test_rerank_keeps_first_document_tied_at_cutoff(llm_reranker_processor):
    documents = ["first tie", "best", "later tie"]
    outputs = [
        PoolingRequestOutput(
            request_id=str(i),
            outputs=PoolingOutput(data=torch.tensor(score)),
            prompt_token_ids=[1],
            num_cached_tokens=0,
            finished=True,
        )
        for i, score in enumerate([0.5, 1.0, 0.5])
    ]
    processor = llm_reranker_processor
    engine = Mock(
        spec=EngineClient,
        model_config=processor.model_config,
        vllm_config=processor.vllm_config,
        renderer=processor.renderer,
        input_processor=InputProcessor(processor.vllm_config, processor.renderer),
    )
    serving = ServingScores(
        engine,
        OpenAIServingModels(engine, []),
        supported_tasks=("classify",),
        request_logger=None,
        chat_template_config=ChatTemplateConfig(),
    )
    response = serving._request_output_to_rerank_response(
        outputs, "req", "model", documents, 2, 3, return_documents=True
    )
    results = json.loads(response.body)["results"]
    assert [(r["index"], r["document"]["text"]) for r in results] == [
        (1, "best"),
        (0, "first tie"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("budget_attr", "limit_env", "limit_setting", "limit_bytes", "error_type"),
    [
        ("decoded_budget", "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", "8", 8, ValueError),
        (
            "download_budget",
            "VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB",
            "1",
            1 << 20,
            MediaRequestDownloadSizeExceededError,
        ),
    ],
)
async def test_pooling_workers_share_only_their_request_media_budget(
    llm_reranker_processor,
    monkeypatch,
    budget_attr,
    limit_env,
    limit_setting,
    limit_bytes,
    error_type,
):
    monkeypatch.setenv(limit_env, limit_setting)

    class AccountingProcessor(PoolingIOProcessor):
        def render(self, render_params):
            tracker = MultiModalItemTracker(self.model_config)
            getattr(tracker, budget_attr).charge(limit_bytes)
            return super().render(render_params)

    processor = AccountingProcessor(
        llm_reranker_processor.vllm_config,
        llm_reranker_processor.renderer,
        ChatTemplateConfig(),
    )
    params = EncodeCMPLRenderParams(
        prompts=TokensPrompt(prompt_token_ids=[3]),
        tok_params=TokenizeParams(max_total_tokens=64),
        prompt_extras=None,
        params=PoolingParams(),
        lora_requests=None,
        priorities=0,
    )

    budget = MediaRequestBudgets()
    with use_media_request_budgets(budget):
        tracker = AsyncMultiModalItemTracker(processor.model_config)
        getattr(tracker, budget_attr).charge(1)

    rejected: PoolingEngineInput | BaseException
    accepted: PoolingEngineInput | BaseException
    rejected, accepted = await asyncio.gather(
        processor.render_async(params, budget),
        processor.render_async(params, MediaRequestBudgets()),
        return_exceptions=True,
    )
    assert isinstance(rejected, error_type)
    assert limit_env in str(rejected)
    assert not isinstance(accepted, BaseException)
    prompt = accepted["prompts"]
    assert prompt["type"] == "token"
    assert prompt["prompt_token_ids"] == [3]
    with pytest.raises(error_type, match=limit_env):
        await asyncio.to_thread(
            processor.render_batch, [params, params], MediaRequestBudgets(), Event()
        )
    assert getattr(MultiModalItemTracker(processor.model_config), budget_attr).used == 0


def test_llm_reranker_tokenization_is_independent_of_nonbinding_doc_limit(
    llm_reranker_processor: CrossEncoderIOProcessor,
):
    encode_kwargs = {"add_special_tokens": True}

    _, uncapped = llm_reranker_processor.get_score_prompt("a", "bc", encode_kwargs)
    _, nonbinding = llm_reranker_processor.get_score_prompt(
        "a", "bc", encode_kwargs, max_tokens_per_doc=10
    )

    expected = [1, 3, 5, 6, 2]
    assert uncapped["prompt_token_ids"] == expected
    assert nonbinding["prompt_token_ids"] == expected


@pytest.mark.parametrize(
    "default_template,request_template,expected",
    [
        ("{{ messages[0].content }} {{ messages[1].content }}", None, "a bc"),
        (
            "{{ messages[0].content }} {{ messages[1].content }}",
            "{{ messages[1].content }} {{ messages[0].content }}",
            "bc a",
        ),
        (None, "{{ messages[1].content }} {{ messages[0].content }}", "bc a"),
        (None, None, "abc"),
    ],
)
def test_offline_scoring_uses_default_template_unless_overridden(
    llm_reranker_processor, default_template, request_template, expected
):
    processor = llm_reranker_processor
    processor.chat_template_config.chat_template = default_template
    ctx = OfflineScoringInputsContext(
        pooling_task="classify",
        tokenization_kwargs=None,
        lora_request=None,
        priorities=None,
        scoring_data=ScoringData(data_1=["a"], data_2=["bc"]),
        chat_template=request_template,
        pooling_params=PoolingParams(),
    )
    factory, _ = processor.get_request_factory_offline(ctx)
    (request,) = factory()
    text, prompt = processor.get_score_prompt(
        request["data_1"],
        request["data_2"],
        request["tok_params"].get_encode_kwargs(),
        chat_template=request["chat_template"],
    )

    assert text == expected
    assert prompt["prompt_token_ids"] == processor.tokenizer.encode(expected)


def _online_scoring_context(**kwargs):
    return PoolingServeContext(
        request=ScoreQueriesDocumentsRequest(
            queries="a", documents="bc", chat_template_kwargs=kwargs
        ),
        model_name="reranker",
        request_id="score",
        pooling_params=PoolingParams(),
        lora_request=None,
        priorities=None,
        prompt_extras=None,
    )


def test_online_scoring_rejects_untrusted_template(llm_reranker_processor):
    ctx = _online_scoring_context(chat_template="{{ messages }}")
    with pytest.raises(VLLMValidationError, match="trust-request-chat-template"):
        llm_reranker_processor.get_request_factory_online(ctx)


def test_online_scoring_rejects_server_owned_kwargs(llm_reranker_processor):
    processor = llm_reranker_processor
    processor.chat_template_config.trust_request_chat_template = True
    ctx = _online_scoring_context(chat_template="{{ messages }}", return_dict=True)
    with pytest.raises(VLLMValidationError, match="server-owned.*return_dict"):
        processor.get_request_factory_online(ctx)


def test_online_scoring_uses_trusted_template(llm_reranker_processor):
    processor = llm_reranker_processor
    processor.chat_template_config.trust_request_chat_template = True
    processor.chat_template_config.chat_template = "{{ messages[0].content }}"
    ctx = _online_scoring_context(
        chat_template="{{ messages[1].content }} {{ instruction }}", instruction="a"
    )
    (request,) = processor.get_request_factory_online(ctx)
    prompt = processor.render(request)["prompts"]
    assert prompt["prompt_token_ids"] == processor.tokenizer.encode("bc a")


@pytest.mark.parametrize(
    "request_kwargs,expected",
    [(None, "a a bc"), ({"instruction": "bc"}, "bc a bc")],
)
def test_scoring_uses_default_chat_template_kwargs_unless_overridden(
    llm_reranker_processor, request_kwargs, expected
):
    """`--default-chat-template-kwargs` reaches `/score` and `/rerank` templates,
    and request-level `chat_template_kwargs` still take precedence."""
    processor = llm_reranker_processor
    processor.chat_template_config.default_chat_template_kwargs = {"instruction": "a"}
    text, _ = processor.get_score_prompt(
        "a",
        "bc",
        {},
        chat_template="{{ instruction }} {{ messages[0].content }} "
        "{{ messages[1].content }}",
        chat_template_kwargs=request_kwargs,
    )

    assert text == expected


@pytest.mark.parametrize(
    "truncate_prompt_tokens,max_total_tokens,truncation_side",
    [(4, 32, None), (-1, 8, None), (4, 32, "right")],
)
def test_truncation_keeps_jinavl_score_token(
    llm_reranker_processor, truncate_prompt_tokens, max_total_tokens, truncation_side
):
    """JinaVL scores the token it appends to the prompt, so binding
    truncation must keep it within the requested length. An explicit
    truncation side skips tokenizer truncation and cuts in
    apply_post_tokenization instead."""
    processor = llm_reranker_processor
    processor.supports_score_template = True
    processor.model = JinaVLForSequenceClassification

    engine_input = processor.render(
        ScoringRenderParams(
            data_1="a",
            data_2="bc bc bc bc",
            chat_template=None,
            chat_template_content_format="string",
            max_tokens_per_query=0,
            max_tokens_per_doc=0,
            tok_params=TokenizeParams(
                max_total_tokens=max_total_tokens,
                truncate_prompt_tokens=truncate_prompt_tokens,
                truncation_side=truncation_side,
            ),
            prompt_extras=None,
            params=PoolingParams(task="classify"),
            lora_requests=None,
            priorities=0,
        )
    )

    prompt_token_ids = engine_input["prompts"]["prompt_token_ids"]
    expected_len = (
        truncate_prompt_tokens if truncate_prompt_tokens > 0 else max_total_tokens
    )
    assert len(prompt_token_ids) == expected_len
    assert prompt_token_ids[-1] == 100


def test_token_type_ids_stay_aligned_with_a_truncated_padded_prompt():
    """The cross-encoder segment boundary must survive truncate + pad.

    `token_type_ids` are parallel to `prompt_token_ids` and are reduced to the
    document segment's start and end by `compress_token_type_ids`. If the two
    arrays are truncated and padded in different orders they no longer
    describe the same positions, and the model is told the query segment is
    empty.
    """
    tokenizer = cast(TokenizerLike, _DummyTokenizer())
    num_query, num_doc = 20, 30
    prompt = TokensPrompt(prompt_token_ids=list(range(num_query + num_doc)))
    token_type_ids = [0] * num_query + [1] * num_doc

    tok_params = TokenizeParams(
        max_total_tokens=100,
        pad_prompt_tokens=-1,
        truncate_prompt_tokens=40,
        truncation_side="left",
    )

    processed_prompt = tok_params.apply_post_tokenization(
        tokenizer,
        prompt,
    )
    assert "prompt_token_ids" in processed_prompt
    token_type_ids = _apply_post_tokenization_to_token_type_ids(
        tokenizer, tok_params, token_type_ids
    )

    prompt_token_ids = processed_prompt["prompt_token_ids"]
    assert len(token_type_ids) == len(prompt_token_ids)

    # Keeping the last 40 tokens drops the first 10 query tokens, so 10 query
    # tokens survive and the document starts at index 10.
    doc_start, doc_end = compress_token_type_ids(token_type_ids)
    assert (doc_start, doc_end) == (10, 40)
    assert prompt_token_ids[:doc_start] == list(range(10, num_query))
    assert prompt_token_ids[doc_start:doc_end] == list(range(num_query, 50))
    assert token_type_ids[doc_end:] == [_DummyTokenizer.pad_token_type_id] * 60


def test_token_type_padding_uses_the_tokenizer_pad_type():
    tokenizer = _DummyTokenizer()
    tok_params = TokenizeParams(
        max_total_tokens=8,
        pad_prompt_tokens=8,
        truncate_prompt_tokens=None,
        truncation_side="right",
    )

    token_type_ids = _apply_post_tokenization_to_token_type_ids(
        tokenizer, tok_params, [0, 0, 0, 1, 1]
    )

    assert token_type_ids == [0, 0, 0, 1, 1, 0, 0, 0]
    assert compress_token_type_ids(token_type_ids) == (3, 5)


@pytest.mark.parametrize("token_type_ids", [[0, 1, 0, 1], [0, 2]])
def test_compress_token_type_ids_rejects_invalid_sequences(token_type_ids):
    with pytest.raises(ValueError, match="optional trailing zeros"):
        compress_token_type_ids(token_type_ids)


def _pooling_output(
    request_id: str,
    data: torch.Tensor,
    error: RequestError | None = None,
) -> PoolingRequestOutput:
    return PoolingRequestOutput(
        request_id=request_id,
        outputs=PoolingOutput(data),
        prompt_token_ids=[1],
        num_cached_tokens=0,
        finished=True,
        error=error,
    )


@pytest.mark.parametrize(
    "processor_type", [BiEncoderIOProcessor, LateInteractionIOProcessor]
)
@pytest.mark.parametrize("failed_index", [0, 1])
def test_paired_scoring_preserves_request_error(processor_type, failed_index):
    processor = processor_type.__new__(processor_type)
    processor.pad_token_id = None
    error = RequestError(
        code="multimodal_cache_miss",
        message="Multi-modal processor cache miss.",
        retryable=True,
    )
    outputs = [
        _pooling_output("query", torch.tensor([1.0, 2.0])),
        _pooling_output("document", torch.tensor([3.0, 4.0])),
    ]
    outputs[failed_index] = _pooling_output(
        outputs[failed_index].request_id,
        torch.empty(0),
        error,
    )

    (result,) = processor._post_process(outputs, n_queries=1)

    assert result.request_id == "query_document"
    assert result.error is error
    assert result.outputs is outputs[failed_index].outputs


def test_jina_scoring_preserves_request_error_before_indexing_output():
    processor = JinaRankingIOProcessor.__new__(JinaRankingIOProcessor)
    error = RequestError(
        code="multimodal_cache_miss",
        message="Multi-modal processor cache miss.",
        retryable=True,
    )
    failed = _pooling_output("request", torch.empty(0), error)

    assert processor._post_process([failed], n_queries=1) == [failed]


@pytest.mark.parametrize(
    "processor_type", [BiEncoderIOProcessor, LateInteractionIOProcessor]
)
def test_embedding_scoring_limits_text_in_multimodal_content(
    processor_type, scoring_tokenizer
):
    """Token limits apply to the text blocks of multimodal content, not only
    to plain strings, and keep the media blocks."""
    processor = processor_type.__new__(processor_type)
    processor.tokenizer = scoring_tokenizer
    image = {
        "type": "image_url",
        "image_url": {"url": encode_image_url(Image.new("RGB", (2, 2)))},
    }
    # Offline inputs may also hold untyped media parts.
    untyped_image = {"image_url": image["image_url"]}
    data = ScoringData(
        data_1=[[{"type": "text", "text": "a bc a"}]],
        data_2=[
            [image, {"type": "text", "text": "a bc a"}, untyped_image],
            "a bc a",
        ],
    )

    limited = processor._truncate_scoring_data(
        data, max_tokens_per_query=1, max_tokens_per_doc=2
    )

    assert limited.data_1 == [[{"type": "text", "text": "a"}]]
    assert limited.data_2 == [
        [image, {"type": "text", "text": "a bc"}, untyped_image],
        "a bc",
    ]


_BLOCK_TEMPLATE = """
{%- for message in messages -%}
  {{- message.role + ':' -}}
  {%- for part in message.content -%}
    {%- if part.type == 'text' -%}
      {{- part.text | replace('[IMG]', '[literal IMG]') -}}
    {%- elif part.type == 'image' -%}
      {{- '[IMG]' -}}
    {%- endif -%}
  {%- endfor -%}
{%- endfor -%}
"""


@pytest.fixture
def multimodal_reranker_processor(tmp_path, request, scoring_tokenizer):
    model_type = getattr(request, "param", "mistral3")
    config_cls = Mistral3Config if model_type == "mistral3" else Qwen3VLConfig
    architecture = (
        f"{config_cls.__name__.removesuffix('Config')}ForConditionalGeneration"
    )
    config_cls(architectures=[architecture], use_sep_token=False).save_pretrained(
        tmp_path
    )
    scoring_tokenizer.chat_template = _BLOCK_TEMPLATE
    scoring_tokenizer.save_pretrained(tmp_path)
    for filename, data in {
        "config_sentence_transformers.json": {"model_type": "CrossEncoder"},
        "modules.json": [
            {"type": "sentence_transformers.models.Transformer", "path": ""}
        ],
        "sentence_bert_config.json": {
            "transformer_task": "sequence-classification",
            "modality_config": {"message": {"format": "flat"}},
        },
    }.items():
        (tmp_path / filename).write_text(json.dumps(data))
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path),
            runner="pooling",
            convert="classify",
            max_model_len=64,
            enforce_eager=True,
        )
    )
    tokenizer = get_cached_tokenizer(TokenizersBackend.from_pretrained(tmp_path))
    renderer = HfRenderer(config, tokenizer)
    try:
        yield CrossEncoderIOProcessor(
            config,
            renderer,
            ChatTemplateConfig(chat_template_content_format="openai"),
        )
    finally:
        renderer.shutdown()


@pytest.mark.parametrize(
    "multimodal_reranker_processor", ["mistral3", "qwen3_vl"], indirect=True
)
def test_scoring_template_keeps_images_distinct_from_literal_placeholder_text(
    multimodal_reranker_processor,
):
    """Image identity must survive models with and without text placeholders."""
    processor = multimodal_reranker_processor
    document = [
        {"type": "text", "text": "literal [IMG]"},
        {
            "type": "image_url",
            "image_url": {"url": encode_image_url(Image.new("RGB", (2, 2), "red"))},
            "uuid": "document-image",
        },
    ]
    prompt, inputs = processor.get_score_prompt(
        "a", document, {}, chat_template=_BLOCK_TEMPLATE
    )
    expected = "query:adocument:literal [literal IMG][IMG]"
    assert prompt == expected
    assert inputs["prompt_token_ids"] == processor.tokenizer.encode(expected)
    assert inputs["multi_modal_data"]["image"][0].getpixel((0, 0)) == (255, 0, 0)
    assert inputs["multi_modal_uuids"] == {"image": ["document-image"]}


@pytest.mark.parametrize(
    ("doc_limit", "expected_document"),
    [(1, "a[IMG]"), (3, "a bc[IMG]bc")],
)
def test_scoring_text_limits_share_budget_across_blocks_and_keep_images(
    multimodal_reranker_processor,
    doc_limit,
    expected_document,
):
    processor = multimodal_reranker_processor
    last_text = {"type": "text", "text": "bc a"}
    document = [
        {"type": "text", "text": "a bc"},
        {
            "type": "image_url",
            "image_url": {"url": encode_image_url(Image.new("RGB", (2, 2)))},
        },
        last_text,
    ]
    prompt, inputs = processor.get_score_prompt(
        "a bc",
        document,
        {},
        chat_template=_BLOCK_TEMPLATE,
        max_tokens_per_query=1,
        max_tokens_per_doc=doc_limit,
    )
    assert prompt == "query:adocument:" + expected_document
    assert len(inputs["multi_modal_data"]["image"]) == 1
    assert last_text["text"] == "bc a"


def test_scoring_text_limit_is_independent_of_adjacent_block_boundaries(
    multimodal_reranker_processor,
):
    processor = multimodal_reranker_processor
    # This tokenizer splits "abc" into three tokens, but "a" and "bc" into one each.
    for document in (
        "abc",
        [{"type": "text", "text": "a"}, {"type": "text", "text": "bc"}],
    ):
        prompt, _ = processor.get_score_prompt(
            "a", document, {}, chat_template=_BLOCK_TEMPLATE, max_tokens_per_doc=2
        )
        assert prompt == "query:adocument:ab"

    max_chars = 2 * processor.model_config.max_model_len
    max_chars *= processor.tokenizer.max_chars_per_token
    split_document: list[ScoreContentPartParam] = [
        {"type": "text", "text": "a" * (max_chars // 2)},
        {"type": "text", "text": "b" * (max_chars - max_chars // 2)},
    ]
    assert processor.valid_inputs("a", {"content": split_document}).data_2 == [
        split_document
    ]

    split_document.append({"type": "text", "text": "b"})
    with pytest.raises(VLLMValidationError, match="Scoring document contains"):
        processor.valid_inputs("a", {"content": split_document})


@pytest.mark.parametrize("multimodal_reranker_processor", ["qwen3_vl"], indirect=True)
def test_string_scoring_templates_keep_model_placeholders(
    multimodal_reranker_processor,
):
    processor = multimodal_reranker_processor
    prompt, _ = processor.get_score_prompt(
        "a",
        [
            {
                "type": "image_url",
                "image_url": {"url": encode_image_url(Image.new("RGB", (2, 2)))},
            }
        ],
        {},
        chat_template="{{ messages[0].content + messages[1].content }}",
        chat_template_content_format="string",
    )
    assert prompt == "a<|vision_start|><|image_pad|><|vision_end|>"


@pytest.mark.parametrize("multimodal_reranker_processor", ["qwen3_vl"], indirect=True)
@pytest.mark.asyncio
async def test_scoring_reuses_renderer_mm_processor(
    multimodal_reranker_processor, monkeypatch
):
    """Only the renderer builds a processor; scoring requests must not build more."""
    from vllm.entrypoints.pooling.scoring import io_processor as score_io_mod

    cross_encoder = multimodal_reranker_processor
    bi_encoder = BiEncoderIOProcessor(
        cross_encoder.vllm_config, cross_encoder.renderer, ChatTemplateConfig()
    )
    create_processor = MagicMock(side_effect=AssertionError("built a new processor"))
    monkeypatch.setattr(MULTIMODAL_REGISTRY, "create_processor", create_processor)
    image: ScoreContentPartParam = {
        "type": "image_url",
        "image_url": {"url": encode_image_url(Image.new("RGB", (2, 2)))},
    }
    data = ScoringData(data_1=[[image]], data_2=[[image]])

    bi_encoder.get_request_factory_offline(
        OfflineScoringInputsContext(
            pooling_task="embed",
            tokenization_kwargs=None,
            lora_request=None,
            priorities=None,
            scoring_data=data,
            chat_template=None,
            pooling_params=PoolingParams(task="embed"),
        )
    )
    request = ScoreDataRequest(data_1={"content": [image]}, data_2={"content": [image]})
    resolve = bi_encoder.prepare_requests(
        PoolingServeContext(
            request=request,
            model_name="model",
            request_id="request-0",
            pooling_params=request.to_pooling_params("embed"),
            lora_request=None,
            priorities=None,
            prompt_extras=None,
        )
    )
    assert not isinstance(resolve, Sequence)
    assert len(await resolve()) == 2
    cross_encoder.get_score_prompt("a", [image], {}, chat_template=_BLOCK_TEMPLATE)

    # Without a usable chat template, the pair is parsed a second time
    monkeypatch.setattr(
        score_io_mod,
        "safe_apply_chat_template",
        MagicMock(side_effect=score_io_mod.ChatTemplateResolutionError("no template")),
    )
    cross_encoder.get_score_prompt("a", [image], {}, chat_template=_BLOCK_TEMPLATE)
    create_processor.assert_not_called()


def test_scoring_auto_uses_configured_content_format(llm_reranker_processor):
    processor = llm_reranker_processor
    processor.chat_template_config.chat_template_content_format = "openai"
    prompt, _ = processor.get_score_prompt(
        "a",
        "bc",
        {},
        chat_template="{{ 'string' if messages[0].content is string else 'openai' }}",
        chat_template_content_format="auto",
    )
    assert prompt == "openai"


def test_scoring_detects_structured_content_with_saved_template(
    multimodal_reranker_processor,
):
    processor = multimodal_reranker_processor
    processor.chat_template_config.chat_template_content_format = "auto"
    prompt, _ = processor.get_score_prompt(
        "a", "bc", {}, chat_template_content_format="auto"
    )
    assert prompt == "query:adocument:bc"

    document = "bc"
    max_chars = 2 * processor.model_config.max_model_len
    max_chars *= processor.tokenizer.max_chars_per_token
    # The inputs fit before the saved template adds the role labels.
    query = "a" * (max_chars - len(document))
    assert processor.valid_inputs(query, document).data_1 == [query]
    with pytest.raises(VLLMValidationError, match="Scoring prompt contains"):
        processor.get_score_prompt(
            query, document, {}, chat_template_content_format="auto"
        )


# =============================================================================
# Multimodal & caching parameters tests for CrossEncoderIOProcessor
# =============================================================================


def _make_render_params_with_extras(
    *,
    prompt_extras: dict[str, object] | None = None,
) -> ScoringRenderParams:
    return ScoringRenderParams(
        data_1="a",
        data_2="bc",
        chat_template=None,
        chat_template_content_format="string",
        max_tokens_per_query=0,
        max_tokens_per_doc=0,
        tok_params=TokenizeParams(max_total_tokens=32),
        prompt_extras=prompt_extras,  # type: ignore[arg-type]
        params=PoolingParams(task="classify"),
        lora_requests=None,
        priorities=0,
    )


def _call_get_score_prompt_with_media_io(
    processor: CrossEncoderIOProcessor,
    media_io_kwargs: dict[str, dict[str, object]] | None,
    *,
    chat_template: str | None = None,
):
    return processor.get_score_prompt(
        "a",
        "bc",
        {},
        chat_template=chat_template,
        media_io_kwargs=media_io_kwargs,  # type: ignore[arg-type]
    )


class TestCrossEncoderMediaIoKwargsFallback:
    """`media_io_kwargs` reaches `parse_score_messages` on normal and fallback paths."""

    def test_get_score_prompt_forwards_media_io_kwargs_on_template_fallback(
        self, llm_reranker_processor: CrossEncoderIOProcessor, monkeypatch
    ):
        from vllm.entrypoints.pooling.scoring import io_processor as score_io_mod

        seen_kwargs: list[object] = []
        orig_parse = score_io_mod.parse_score_messages

        def _spy_parse(
            data_1,
            data_2,
            model_config,
            content_format="string",
            media_io_kwargs=None,
            mm_processor=None,
        ):
            seen_kwargs.append(media_io_kwargs)
            return orig_parse(
                data_1,
                data_2,
                model_config,
                content_format=content_format,
                media_io_kwargs=media_io_kwargs,
                mm_processor=mm_processor,
            )

        def _raise_template_error(*args, **kwargs):
            raise score_io_mod.ChatTemplateResolutionError("fallback to default")

        monkeypatch.setattr(score_io_mod, "parse_score_messages", _spy_parse)
        monkeypatch.setattr(
            score_io_mod, "safe_apply_chat_template", _raise_template_error
        )

        media_kwargs = {"image": {"resize": [32, 32]}}
        _call_get_score_prompt_with_media_io(
            llm_reranker_processor,
            media_kwargs,
            chat_template="{{ messages }}",
        )

        assert len(seen_kwargs) == 2
        assert seen_kwargs[0] == media_kwargs
        assert seen_kwargs[1] == media_kwargs


class TestCrossEncoderRenderExtrasAndCacheFlags:
    """`CrossEncoderIOProcessor.render` preserves prompt extras."""

    def test_render_attaches_mm_processor_kwargs_and_cache_salt(
        self, llm_reranker_processor: CrossEncoderIOProcessor, monkeypatch
    ):
        monkeypatch.setattr(
            llm_reranker_processor.renderer,
            "process_for_engine",
            lambda prompt, arrival_time: prompt,
        )

        render_params = _make_render_params_with_extras(
            prompt_extras={
                "mm_processor_kwargs": {"do_rescale": False},
                "cache_salt": "tenant-salt-01",
            }
        )
        target_prompt = llm_reranker_processor.render(render_params)["prompts"]

        assert target_prompt["mm_processor_kwargs"] == {  # type: ignore[typeddict-item]
            "do_rescale": False,
        }
        assert target_prompt["cache_salt"] == "tenant-salt-01"  # type: ignore[typeddict-item]


class TestOfflineScoreContextForwarding:
    """`PoolingOfflineMixin.score` forwards new multimodal and cache options."""

    def test_score_forwards_mm_and_cache_kwargs_to_context(
        self, llm_reranker_processor, monkeypatch
    ):
        from vllm.entrypoints.pooling.offline import PoolingOfflineMixin

        captured: list[OfflineScoringInputsContext] = []

        class _StubScoringProcessor(CrossEncoderIOProcessor):
            def __init__(self):
                pass

            def valid_inputs(self, data_1, data_2):
                d1 = data_1 if isinstance(data_1, list) else [data_1]
                d2 = data_2 if isinstance(data_2, list) else [data_2]
                return ScoringData(data_1=d1, data_2=d2)

            def get_request_factory_offline(self, ctx):
                captured.append(ctx)
                return (lambda: iter(()), 0)

            def post_process_offline(self, ctx):
                return []

        llm = PoolingOfflineMixin.__new__(PoolingOfflineMixin)
        llm.renderer = llm_reranker_processor.renderer
        llm.runner_type = "pooling"
        llm.pooling_task = "classify"
        llm.model_config = SimpleNamespace(hf_config=SimpleNamespace(num_labels=1))
        llm.pooling_io_processors = {"cross-encoder": _StubScoringProcessor()}
        monkeypatch.setattr(llm, "_run_tiling_engine", lambda *args, **kwargs: [])

        media_kwargs = {"image": {"fps": 1}}
        mm_kwargs = {"do_crop": True}
        llm.score(
            "a",
            "bc",
            cache_salt="score-salt",
            media_io_kwargs=media_kwargs,
            mm_processor_kwargs=mm_kwargs,
            use_tqdm=False,
        )

        assert len(captured) == 1
        ctx = captured[0]
        assert ctx.cache_salt == "score-salt"
        assert ctx.media_io_kwargs == media_kwargs
        assert ctx.mm_processor_kwargs == mm_kwargs


# =============================================================================
# score data media IO kwargs
# =============================================================================


def _make_rgba_score_data():
    image = Image.new("RGBA", (2, 2), (255, 0, 0, 128))
    return [
        {
            "type": "image_url",
            "image_url": {"url": encode_image_url(image, image_mode=None)},
        }
    ]


def _png_bytes(size: int = 2) -> bytes:
    encoded = BytesIO()
    Image.new("RGB", (size, size)).save(encoded, "PNG", compress_level=0)
    return encoded.getvalue()


def _call_score_data_to_prompts(
    processor: CrossEncoderIOProcessor,
    data: ScoreData,
    role: str,
    media_io_kwargs: dict[str, dict[str, object]] | None = None,
    default_media_io_kwargs: dict[str, dict[str, object]] | None = None,
):
    merged_media_io_kwargs = merge_media_io_kwargs(
        default_media_io_kwargs, media_io_kwargs
    )
    return score_data_to_prompts(
        [data],
        role,
        processor.model_config,
        media_io_kwargs=merged_media_io_kwargs,
    )


@pytest.mark.asyncio
async def test_media_cancellation_is_local_to_one_connection(monkeypatch):
    monkeypatch.setenv("VLLM_MEDIA_CACHE", "")

    async def serve_image(request):
        return web.Response(body=_png_bytes(), content_type="image/png")

    app = web.Application()
    app.router.add_get("/image", serve_image)
    async with TestServer(app) as media:
        url = str(media.make_url("/image"))

        def load_images():
            scoring = HTTPConnection()
            other = HTTPConnection()
            cancelled = Event()
            cancelled.set()
            scoring.media_fetch_cancel_event.set(cancelled)
            with pytest.raises(asyncio.CancelledError):
                MediaConnector(connection=scoring).fetch_image(url)
            with other.get_sync_client():
                return MediaConnector(connection=other).fetch_image(url)

        image = await asyncio.wait_for(asyncio.to_thread(load_images), timeout=3)
        assert image.size == (2, 2)


@pytest.mark.parametrize("multimodal_reranker_processor", ["qwen3_vl"], indirect=True)
class TestScoreDataMediaIoKwargs:
    """Request media options override model defaults before image loading."""

    @pytest.mark.asyncio
    async def test_online_mixed_prompts_match_offline(
        self, multimodal_reranker_processor
    ):
        query = _make_rgba_score_data()
        query[0]["uuid"] = "query-image"
        doc = _make_rgba_score_data()
        doc[0]["uuid"] = "document-image"
        media_kwargs = {"image": {"image_mode": None}}
        config = multimodal_reranker_processor.model_config
        data = ScoringData(data_1=[query], data_2=["a", doc])
        expected = score_data_to_prompts(data.data_1, "query", config, media_kwargs)
        expected += score_data_to_prompts(data.data_2, "document", config, media_kwargs)
        budgets = MediaRequestBudgets()
        with use_media_request_budgets(budgets):
            prompts = await score_data_to_prompts_async(data, config, media_kwargs)

        assert prompts == expected
        assert budgets.decoded.used == 2 * (2 * 2 * 4)

    @pytest.mark.asyncio
    async def test_online_prompts_cannot_exceed_shared_decode_budget(
        self, multimodal_reranker_processor, monkeypatch
    ):
        monkeypatch.setenv("VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", "16")
        image = _make_rgba_score_data()
        budgets = MediaRequestBudgets()
        with (
            use_media_request_budgets(budgets),
            pytest.raises(ValueError, match="VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES"),
        ):
            await score_data_to_prompts_async(
                ScoringData([image], [image]),
                multimodal_reranker_processor.model_config,
            )
        assert budgets.decoded.used == 16

    @pytest.mark.asyncio
    @pytest.mark.parametrize("cache_case", ["across_prompts", "in_query", "warm"])
    async def test_cached_image_downloaded_once_but_decoded_per_prompt(
        self, multimodal_reranker_processor, tmp_path, monkeypatch, cache_case
    ):
        warm = cache_case == "warm"
        has_small = cache_case != "across_prompts"
        monkeypatch.setenv("VLLM_MEDIA_CACHE", str(tmp_path / "media"))
        monkeypatch.setenv("VLLM_MEDIA_CACHE_MAX_SIZE_MB", "1")
        monkeypatch.setenv(
            "VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB", "1" if warm else "2"
        )
        monkeypatch.setenv("VLLM_MEDIA_LOADING_THREAD_COUNT", "2")
        # Only one large image fits in the cache.
        image = _png_bytes(512)
        small = _png_bytes()
        between_reads = asyncio.Event()
        paths = []

        async def serve_image(request):
            paths.append(request.raw_path)
            async with asyncio.timeout(3):
                if request.path == "/other" and has_small:
                    await between_reads.wait()
                elif request.path in {"/other", "/small"}:
                    # Let a concurrent document finish before the query proceeds.
                    between_reads.set()
                    await asyncio.get_running_loop().run_in_executor(pool, lambda: None)
            body = small if request.path == "/small" else image
            return web.Response(body=body, content_type="image/png")

        app = web.Application()
        app.router.add_get("/{role}", serve_image)
        budgets = MediaRequestBudgets()
        async with TestServer(app) as media:

            def part(url: str) -> ScoreContentPartParam:
                return {"type": "image_url", "image_url": {"url": url}}

            other = part(str(media.make_url("/other")))
            url = f"{media.make_url('/image')}?ref=one%2Ftwo%3Athree"
            item = part(url)
            config = multimodal_reranker_processor.model_config
            if has_small:
                middle = part(str(media.make_url("/small")))
                if warm:
                    await score_data_to_prompts_async(
                        ScoringData(["warmup"], [[item]]), config
                    )
                    data = ScoringData([[middle, item]], [[other]])
                else:
                    data = ScoringData([[item, middle, item]], [[other]])
            else:
                data = ScoringData([[other]], [[item], [item]])
            with (
                ThreadPoolExecutor(max_workers=2) as pool,
                use_media_request_budgets(budgets),
            ):
                monkeypatch.setattr(
                    "vllm.entrypoints.pooling.scoring.utils.global_thread_pool", pool
                )
                await score_data_to_prompts_async(data, config)
        expected = ["/image?ref=one%2Ftwo%3Athree", "/other"]
        if has_small:
            expected.append("/small")
        assert sorted(paths) == expected
        downloads = 1 if warm else 2
        assert budgets.download.used == downloads * len(image) + (
            len(small) if has_small else 0
        )
        assert budgets.decoded.used == (downloads + 1) * (512 * 512 * 4) + (
            16 if has_small else 0
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("first_error", "slow_status"),
        [("query", 200), ("query", 302), ("query", 503), ("document", 200)],
    )
    async def test_query_error_takes_precedence_and_stops_later_fetches(
        self,
        multimodal_reranker_processor,
        monkeypatch,
        first_error,
        slow_status,
    ):
        monkeypatch.setenv("VLLM_MEDIA_CACHE", "")
        budgets = MediaRequestBudgets()
        workers = 3 if first_error == "document" else 2
        pool = ThreadPoolExecutor(max_workers=workers)
        monkeypatch.setattr(
            "vllm.entrypoints.pooling.scoring.utils.global_thread_pool", pool
        )
        monkeypatch.setenv("VLLM_MEDIA_LOADING_THREAD_COUNT", str(workers))
        monkeypatch.setenv("VLLM_MEDIA_FETCH_MAX_RETRIES", "2")
        monkeypatch.setenv("VLLM_MEDIA_URL_ALLOW_REDIRECTS", "1")
        image_bytes = _png_bytes()
        started = asyncio.Event()
        release = asyncio.Event()
        paths = []

        async def serve_image(request):
            paths.append(request.path)
            async with asyncio.timeout(5):
                if request.path == "/slow":
                    started.set()
                    await release.wait()
                    if slow_status == 302:
                        raise web.HTTPFound(location="/redirect")
                    return web.Response(
                        status=slow_status, body=image_bytes, content_type="image/png"
                    )
                await started.wait()
                if request.path == "/query" and first_error == "document":
                    loop = asyncio.get_running_loop()
                    # The first document must have failed to free this worker.
                    await loop.run_in_executor(pool, lambda: None)
                    release.set()
                    # Keep the query pending until both document workers finish.
                    barrier = Barrier(2, timeout=3)
                    await asyncio.gather(
                        *(loop.run_in_executor(pool, barrier.wait) for _ in range(2))
                    )
            return web.Response(status=404)

        app = web.Application()
        app.router.add_get("/{role}", serve_image)
        async with TestServer(app) as media:

            def image(role: str) -> ScoreContentPartParam:
                url = str(media.make_url(f"/{role}"))
                return {"type": "image_url", "image_url": {"url": url}}

            documents: list[ScoreData] = [[image("slow"), image("later")]]
            if first_error == "document":
                documents.insert(0, [image("document")])
            data = ScoringData([[image("query")]], documents)
            try:
                with (
                    use_media_request_budgets(budgets),
                    pytest.raises(VLLMUnprocessableEntityError) as error,
                ):
                    async with asyncio.timeout(3):
                        await score_data_to_prompts_async(
                            data, multimodal_reranker_processor.model_config
                        )
                assert error.value.value == str(media.make_url("/query"))
            finally:
                release.set()
                await asyncio.wait_for(asyncio.to_thread(pool.shutdown), timeout=5)
        expected = ["/query", "/slow"]
        if first_error == "document":
            expected.append("/document")
        assert sorted(paths) == sorted(expected)
        assert budgets.decoded.used == 0

    @pytest.mark.asyncio
    async def test_cancelled_score_does_not_cache_pending_response(
        self, multimodal_reranker_processor, monkeypatch, tmp_path
    ):
        cache = tmp_path / "media"
        monkeypatch.setenv("VLLM_MEDIA_CACHE", str(cache))
        pool = ThreadPoolExecutor(max_workers=1)
        monkeypatch.setattr(
            "vllm.entrypoints.pooling.scoring.utils.global_thread_pool", pool
        )
        started = asyncio.Event()
        release = asyncio.Event()

        async def serve_image(request):
            started.set()
            await asyncio.wait_for(release.wait(), timeout=5)
            return web.Response(body=_png_bytes(), content_type="image/png")

        app = web.Application()
        app.router.add_get("/image", serve_image)
        async with TestServer(app) as media:
            url = str(media.make_url("/image"))
            item: ScoreData = [{"type": "image_url", "image_url": {"url": url}}]
            task = asyncio.create_task(
                score_data_to_prompts_async(
                    ScoringData(["query"], [item]),
                    multimodal_reranker_processor.model_config,
                )
            )
            try:
                await asyncio.wait_for(started.wait(), timeout=3)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=3)
            finally:
                release.set()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                await asyncio.wait_for(asyncio.to_thread(pool.shutdown), timeout=5)
        assert not list(cache.iterdir())

    def test_default_image_mode_converts_rgba_to_rgb(
        self, multimodal_reranker_processor
    ):
        (prompt,) = _call_score_data_to_prompts(
            multimodal_reranker_processor,
            _make_rgba_score_data(),
            "document",
        )

        (loaded_image,) = prompt["multi_modal_data"]["image"]
        assert loaded_image.mode == "RGB"

    @pytest.mark.parametrize("role", ["query", "document"])
    def test_request_none_overrides_default_rgb_for_both_roles(
        self, multimodal_reranker_processor, role
    ):
        (prompt,) = _call_score_data_to_prompts(
            multimodal_reranker_processor,
            _make_rgba_score_data(),
            role,
            media_io_kwargs={"image": {"image_mode": None}},
            default_media_io_kwargs={"image": {"image_mode": "RGB"}},
        )

        (loaded_image,) = prompt["multi_modal_data"]["image"]
        assert loaded_image.mode == "RGBA"
