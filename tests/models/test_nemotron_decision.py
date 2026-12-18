# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NemotronForDecision: the model, its config hook and the packed layout."""

import json

import pytest
import regex as re
import torch
from transformers import Ministral3Config

from vllm.config import (
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.model_executor.models.nemotron_packed_layout import (
    ALL_QUESTIONS,
    ATTENTION_LAYOUT,
    NO_QUESTIONS,
    OWN_QUESTION,
    STATE_END_TOKEN_ID,
    NemotronPackedReadValidator,
    NemotronPlainReadValidator,
    attention_layout,
    cannot_pack,
    packed_read,
    state_end_token_id,
)
from vllm.model_executor.models.nemotron_sparse_read import (
    SPARSE_READ,
    SparsePlan,
    SparseReadSpec,
    attention_mass,
    sparse_plan,
)
from vllm.model_executor.models.registry import ModelRegistry
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backend import AttentionType


def save_checkpoint(path, **config):
    """Write the checkpoint's `config.json`, with the keys of `config` added."""
    config = {"num_hidden_layers": 2, **config}
    Ministral3Config(
        architectures=["NemotronForDecision"],
        is_causal=False,
        use_cache=False,
        mask_token_id=31,
        vocab_size=32,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        max_position_embeddings=128,
        rope_parameters={
            "rope_type": "yarn",
            "rope_theta": 1000000.0,
            "factor": 16.0,
            "original_max_position_embeddings": 8,
            "llama_4_scaling_beta": 0.1,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
        },
        **config,
    ).save_pretrained(path)


STATE_END = {STATE_END_TOKEN_ID: 30}
"""A checkpoint whose prompt closes the state with a token. No test here has a
tokenizer, so any id of the vocabulary does but the mask's, 31."""

PACKED = {ATTENTION_LAYOUT: NO_QUESTIONS, **STATE_END}
"""A checkpoint whose requests are read packed unless they name another
layout: the layout, and the state-end token a packed read needs."""

all_servers = pytest.mark.parametrize(
    "config",
    [{}, STATE_END, PACKED],
    indirect=True,
    ids=["no-packed-reads", "packed-reads", "packed-by-default"],
)
"""The test runs on a server that cannot run packed reads, because its prompt
has no state-end token, and on servers that run them."""

FLASH_ATTENTION_AVAILABLE = (
    "vllm.v1.attention.backends.fa_utils.is_flash_attn_varlen_func_available"
)
FLASH_ATTENTION_VERSION = "vllm.v1.attention.backends.fa_utils.get_flash_attn_version"
VALIDATORS = {
    packs: f"{cls.__module__}:{cls.__name__}"
    for packs, cls in (
        (True, NemotronPackedReadValidator),
        (False, NemotronPlainReadValidator),
    )
}
"""The request validator the config hook registers, by whether the server
runs packed reads."""


@pytest.fixture
def config(tmp_path, request, monkeypatch):
    # Without a parameter the checkpoint has no state-end token.
    declared = getattr(request, "param", {})
    save_checkpoint(tmp_path, **declared)
    # Packed reads run only where FlashAttention does. No test here runs a
    # forward, so a host without it builds their model as well, once it has
    # imported the backend as such a host does.
    import vllm.model_executor.models.nemotron_decision  # noqa: F401

    monkeypatch.setattr(FLASH_ATTENTION_AVAILABLE, lambda: True)
    monkeypatch.setattr(FLASH_ATTENTION_VERSION, lambda: 2)
    return VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path), skip_tokenizer_init=True, enforce_eager=True
        ),
        # The hook turns chunked prefill off, and then a step has to hold the
        # longest prompt.
        scheduler_config=SchedulerConfig(
            max_model_len=128,
            max_num_seqs=2,
            max_num_batched_tokens=128,
            is_encoder_decoder=False,
            enable_chunked_prefill=True,
        ),
        cache_config={"enable_prefix_caching": True},
    )


@pytest.fixture
def backbone(config, dist_init):
    cls, _ = ModelRegistry.resolve_model_cls(
        config.model_config.architectures, config.model_config
    )
    with set_current_vllm_config(config), set_default_torch_dtype(torch.bfloat16):
        return cls(vllm_config=config)


@all_servers
def test_model_uses_encoder_only_attention(config, backbone):
    from vllm.model_executor.models.nemotron_decision import (
        NemotronForDecision,
        NemotronPackedReadImpl,
        NemotronPackedReadModelState,
    )
    from vllm.v1.worker.gpu.model_states import resolve_model_state_cls
    from vllm.v1.worker.gpu.model_states.encoder_only import EncoderOnlyModelState

    model_config = config.model_config
    assert isinstance(model_config.hf_config, Ministral3Config)
    assert model_config.runner_type == "generate"
    assert not model_config.hf_config.is_causal
    assert not config.cache_config.enable_prefix_caching
    assert not config.scheduler_config.enable_chunked_prefill
    assert type(backbone) is NemotronForDecision
    # Where packed reads run, the encoder-only state and FlashAttention that
    # also run them, whichever layout a request has by default. Elsewhere,
    # those of any encoder-only model.
    packed = cannot_pack(config) is None
    assert packed == (state_end_token_id(model_config.hf_config) is not None)
    assert model_config.logits_processors == [VALIDATORS[packed]]
    model_state_cls = resolve_model_state_cls(config, backbone)
    assert model_state_cls is (
        NemotronPackedReadModelState if packed else EncoderOnlyModelState
    )
    assert issubclass(model_state_cls, EncoderOnlyModelState)
    for layer in backbone.model.layers:
        assert layer.self_attn.attn.attn_type == AttentionType.ENCODER_ONLY
        assert (type(layer.self_attn.attn.impl) is NemotronPackedReadImpl) == packed
    # Transformers' Ministral3 rounds the gain before multiplying BF16 queries. Test
    # positions on both sides of the original context-length boundary.
    attention = backbone.model.layers[0].self_attn
    positions = torch.tensor([0, 7, 8, 16, 96])
    expected = (1 + 0.1 * torch.log1p(positions.div(8, rounding_mode="floor"))).to(
        torch.bfloat16
    )
    torch.testing.assert_close(
        attention._get_llama_4_attn_scale(positions).flatten(), expected, rtol=0, atol=0
    )


@pytest.mark.parametrize("checkpoint_names", [True, False])
@all_servers
def test_checkpoint_weights_keep_their_tensor_layout(backbone, checkpoint_names):
    prefix = "encoder" if checkpoint_names else "model"
    head = "diffusion_head" if checkpoint_names else "lm_head"
    layer = backbone.model.layers[0]
    hidden = backbone.config.hidden_size
    qkv = layer.self_attn.qkv_proj
    generator = torch.Generator().manual_seed(123)

    # Distinct rows detect Q/K rotary-head permutations as well as wrong shards.
    def weight(rows):
        return torch.randn(rows, hidden, generator=generator).to(torch.bfloat16)

    query = weight(layer.self_attn.q_size)
    key = weight(layer.self_attn.kv_size)
    value = weight(layer.self_attn.kv_size)
    head_weight = weight(backbone.config.vocab_size)
    weights = {
        f"{prefix}.layers.0.self_attn.q_proj.weight": query,
        f"{prefix}.layers.0.self_attn.k_proj.weight": key,
        f"{prefix}.layers.0.self_attn.v_proj.weight": value,
        f"{head}.weight": head_weight,
    }
    assert backbone.load_weights(weights.items()) == {
        "model.layers.0.self_attn.qkv_proj.weight",
        "lm_head.weight",
    }
    torch.testing.assert_close(qkv.weight, torch.cat([query, key, value]))
    torch.testing.assert_close(backbone.lm_head.weight[: len(head_weight)], head_weight)


@pytest.mark.parametrize(
    ("declared", "overrides", "expected"),
    [
        ({}, {}, OWN_QUESTION),
        (STATE_END, {}, OWN_QUESTION),
        (PACKED, {}, NO_QUESTIONS),
        ({ATTENTION_LAYOUT: OWN_QUESTION, **STATE_END}, {}, OWN_QUESTION),
        (STATE_END, {ATTENTION_LAYOUT: NO_QUESTIONS}, NO_QUESTIONS),
        ({}, PACKED, NO_QUESTIONS),
        (
            {ATTENTION_LAYOUT: OWN_QUESTION, **STATE_END},
            {ATTENTION_LAYOUT: NO_QUESTIONS},
            NO_QUESTIONS,
        ),
        (PACKED, {ATTENTION_LAYOUT: OWN_QUESTION}, OWN_QUESTION),
    ],
    ids=[
        "absent",
        "absent-with-state-end-token",
        "declared-packed",
        "declared-own-question",
        "overridden-packed",
        "both-keys-overridden",
        "packed-over-own-question",
        "own-question-over-packed",
    ],
)
def test_attention_layout_is_own_question_unless_declared_or_overridden(
    tmp_path, declared, overrides, expected
):
    """The checkpoint's `config.json` names the layout, `--hf-overrides` wins
    over it, and without the key each question is read on its own."""
    save_checkpoint(tmp_path, **declared)
    hf_config = ModelConfig(
        model=str(tmp_path), skip_tokenizer_init=True, hf_overrides=overrides
    ).hf_config
    assert attention_layout(hf_config) == expected
    assert packed_read(hf_config) is (expected == NO_QUESTIONS)


@pytest.mark.parametrize(
    ("declared", "overrides"),
    [
        ({}, {ATTENTION_LAYOUT: "packed"}),
        # What `--hf-overrides.decision_attention_layout true` parses to.
        (STATE_END, {ATTENTION_LAYOUT: True}),
        (PACKED, {ATTENTION_LAYOUT: NO_QUESTIONS.replace("_", "-")}),
        ({ATTENTION_LAYOUT: NO_QUESTIONS.upper(), **STATE_END}, {}),
        ({ATTENTION_LAYOUT: 1}, {}),
    ],
    ids=[
        "override-not-a-layout",
        "override-true",
        "override-hyphens",
        "declared-uppercase",
        "declared-1",
    ],
)
def test_attention_layout_takes_only_a_layout_it_reads(tmp_path, declared, overrides):
    """A value that is not a layout stops the server, also one that names a
    layout but for its case or a hyphen."""
    save_checkpoint(tmp_path, **declared)
    value = (declared | overrides)[ATTENTION_LAYOUT]
    message = (
        f"NemotronForDecision takes {ATTENTION_LAYOUT} {OWN_QUESTION} or "
        f"{NO_QUESTIONS}, not {value!r}."
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        ModelConfig(
            model=str(tmp_path), skip_tokenizer_init=True, hf_overrides=overrides
        )


@pytest.mark.parametrize(
    ("declared", "overrides"),
    [
        ({ATTENTION_LAYOUT: ALL_QUESTIONS, **STATE_END}, {}),
        (PACKED, {ATTENTION_LAYOUT: ALL_QUESTIONS}),
    ],
    ids=["declared", "overridden"],
)
def test_state_sees_all_questions_is_not_served_yet(tmp_path, declared, overrides):
    """The checkpoint format names a third layout. The server does not start
    with it, and says which layouts it reads."""
    save_checkpoint(tmp_path, **declared)
    message = (
        f"NemotronForDecision does not serve {ATTENTION_LAYOUT} {ALL_QUESTIONS} "
        f"yet. Use {OWN_QUESTION} or {NO_QUESTIONS}."
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        ModelConfig(
            model=str(tmp_path), skip_tokenizer_init=True, hf_overrides=overrides
        )


@pytest.mark.parametrize(
    ("declared", "overrides"),
    [
        ({ATTENTION_LAYOUT: NO_QUESTIONS}, {}),
        ({}, {ATTENTION_LAYOUT: NO_QUESTIONS}),
        # JSON null in `--hf-overrides` serves the prompt without the token.
        (PACKED, {STATE_END_TOKEN_ID: None}),
    ],
    ids=["declared", "overridden", "token-overridden-to-null"],
)
def test_packed_reads_need_a_state_end_token(tmp_path, declared, overrides):
    """A packed read shares the tokens through the state-end token, so the
    server does not start with packed reads of a prompt that has none."""
    save_checkpoint(tmp_path, **declared)
    message = (
        f"NemotronForDecision reads {ATTENTION_LAYOUT} {NO_QUESTIONS} only from "
        f"a checkpoint whose prompt closes the state with a token: its "
        f"config.json has no {STATE_END_TOKEN_ID}."
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        ModelConfig(
            model=str(tmp_path), skip_tokenizer_init=True, hf_overrides=overrides
        )


@pytest.mark.parametrize(
    ("declared", "overrides"),
    [
        ({STATE_END_TOKEN_ID: "30"}, {}),
        # The token's text, which is not its id.
        ({}, {STATE_END_TOKEN_ID: "<state-end>"}),
        ({STATE_END_TOKEN_ID: True}, {}),
        (PACKED, {STATE_END_TOKEN_ID: 30.0}),
        ({STATE_END_TOKEN_ID: -1}, {}),
    ],
    ids=[
        "declared-quoted",
        "override-token-text",
        "declared-true",
        "override-float",
        "declared-negative",
    ],
)
def test_state_end_token_id_is_a_token_id(tmp_path, declared, overrides):
    """An id that is not a non-negative integer stops the server, with either
    layout."""
    save_checkpoint(tmp_path, **declared)
    value = (declared | overrides)[STATE_END_TOKEN_ID]
    message = (
        f"NemotronForDecision takes {STATE_END_TOKEN_ID} as a token id, not "
        f"{value!r} ({type(value).__name__})."
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        ModelConfig(
            model=str(tmp_path), skip_tokenizer_init=True, hf_overrides=overrides
        )


def test_checkpoint_names_its_state_end_token_id(tmp_path):
    save_checkpoint(tmp_path, **PACKED)

    def served(**overrides):
        return ModelConfig(
            model=str(tmp_path), skip_tokenizer_init=True, hf_overrides=overrides
        ).hf_config

    assert state_end_token_id(served()) == 30
    assert packed_read(served())
    # Read one question at a time, the prompt keeps its token.
    own_question = served(**{ATTENTION_LAYOUT: OWN_QUESTION})
    assert state_end_token_id(own_question) == 30
    assert not packed_read(own_question)
    # The prompt without the token, for the same checkpoint. It is not read
    # packed.
    plain = served(**{ATTENTION_LAYOUT: OWN_QUESTION, STATE_END_TOKEN_ID: None})
    assert state_end_token_id(plain) is None
    assert not packed_read(plain)


@pytest.mark.parametrize(
    ("key", "name", "value"),
    [
        (ATTENTION_LAYOUT, ATTENTION_LAYOUT.replace("_", "-"), OWN_QUESTION),
        (ATTENTION_LAYOUT, ATTENTION_LAYOUT.title(), OWN_QUESTION),
        (STATE_END_TOKEN_ID, STATE_END_TOKEN_ID.replace("_", "-"), 29),
        (STATE_END_TOKEN_ID, STATE_END_TOKEN_ID.title(), 29),
        (SPARSE_READ, SPARSE_READ.replace("_", "-"), {"enabled": True}),
    ],
)
@pytest.mark.parametrize("source", ["declared", "overridden"])
def test_misspelled_read_key_is_refused(tmp_path, key, name, value, source):
    """A key that is a read key but for a hyphen or its case would be
    ignored: `state_sees_own_question` under it would leave a checkpoint's
    packed reads on, and a token id under it would not change the token that
    closes the state."""
    declared = PACKED | ({name: value} if source == "declared" else {})
    save_checkpoint(tmp_path, **declared)
    message = (
        f"NemotronForDecision reads {key}, so {name!r} would be ignored. "
        f"Spell the key {key} in --hf-overrides and in the "
        "checkpoint's config.json."
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        ModelConfig(
            model=str(tmp_path),
            skip_tokenizer_init=True,
            hf_overrides={name: value} if source == "overridden" else {},
        )


@pytest.mark.parametrize(
    ("declared", "argv", "expected"),
    [
        (
            STATE_END,
            ["--hf-overrides", json.dumps({ATTENTION_LAYOUT: NO_QUESTIONS})],
            NO_QUESTIONS,
        ),
        (STATE_END, [f"--hf-overrides.{ATTENTION_LAYOUT}", NO_QUESTIONS], NO_QUESTIONS),
        (PACKED, [f"--hf-overrides.{ATTENTION_LAYOUT}", OWN_QUESTION], OWN_QUESTION),
        ({}, ["--hf-overrides", json.dumps(PACKED)], NO_QUESTIONS),
        (
            {},
            [
                f"--hf-overrides.{ATTENTION_LAYOUT}",
                NO_QUESTIONS,
                f"--hf-overrides.{STATE_END_TOKEN_ID}",
                "30",
            ],
            NO_QUESTIONS,
        ),
        (
            {},
            [f"--hf-overrides.{ATTENTION_LAYOUT}", NO_QUESTIONS],
            f"its config.json has no {STATE_END_TOKEN_ID}.",
        ),
        (
            PACKED,
            [f"--hf-overrides.{ATTENTION_LAYOUT}", ALL_QUESTIONS],
            f"does not serve {ATTENTION_LAYOUT} {ALL_QUESTIONS} yet.",
        ),
        (
            PACKED,
            [f"--hf-overrides.{ATTENTION_LAYOUT}", "true"],
            f"{OWN_QUESTION} or {NO_QUESTIONS}, not True.",
        ),
        (
            PACKED,
            [f"--hf-overrides.{ATTENTION_LAYOUT.replace('_', '-')}", OWN_QUESTION],
            "would be ignored",
        ),
        (
            PACKED,
            [f"--hf-overrides.{STATE_END_TOKEN_ID}", "<state-end>"],
            "as a token id, not '<state-end>' (str).",
        ),
    ],
    ids=[
        "json-packed",
        "dotted-packed",
        "dotted-own-question",
        "json-both-keys",
        "dotted-both-keys",
        "dotted-packed-without-token",
        "dotted-all-questions",
        "dotted-true",
        "dotted-hyphen",
        "dotted-token-text",
    ],
)
def test_attention_layout_from_the_command_line(tmp_path, declared, argv, expected):
    """Both spellings of `--hf-overrides` reach the hook as `vllm serve`
    parses them: a layout as a string, a token id as a number, `true` as a
    bool."""
    save_checkpoint(tmp_path, **declared)
    args = make_arg_parser(FlexibleArgumentParser()).parse_args(
        [str(tmp_path), "--skip-tokenizer-init", *argv]
    )
    args.model = args.model_tag
    engine_args = AsyncEngineArgs.from_cli_args(args)
    if expected in (OWN_QUESTION, NO_QUESTIONS):
        hf_config = engine_args.create_model_config().hf_config
        assert attention_layout(hf_config) == expected
        assert state_end_token_id(hf_config) == 30
    else:
        with pytest.raises(ValueError, match=re.escape(expected)):
            engine_args.create_model_config()


def test_server_without_packed_reads_is_the_stock_encoder_only_model(config, backbone):
    """Where packed reads cannot run, the layers have the backend the selector
    chooses and the model runner resolves the model state."""
    from vllm.model_executor.layers.attention.encoder_only_attention import (
        create_encoder_only_attention_backend,
    )
    from vllm.model_executor.models.nemotron_decision import (
        NemotronPackedReadImpl,
    )
    from vllm.v1.attention.selector import get_attn_backend
    from vllm.v1.worker.gpu.model_states import resolve_model_state_cls
    from vllm.v1.worker.gpu.model_states.encoder_only import EncoderOnlyModelState

    assert attention_layout(config.model_config.hf_config) == OWN_QUESTION
    assert f"has no {STATE_END_TOKEN_ID}" in (cannot_pack(config) or "")
    assert not hasattr(backbone, "get_model_state_cls")
    assert resolve_model_state_cls(config, backbone) is EncoderOnlyModelState
    with set_current_vllm_config(config):
        selected = get_attn_backend(
            backbone.config.head_dim,
            torch.bfloat16,
            config.cache_config.cache_dtype,
            attn_type=AttentionType.ENCODER_ONLY,
        )
    for layer in backbone.model.layers:
        attn = layer.self_attn.attn
        assert attn.attn_type == AttentionType.ENCODER_ONLY
        assert attn.attn_backend is create_encoder_only_attention_backend(selected)
        assert type(attn.impl) is selected.get_impl_cls()
        assert not isinstance(attn.impl, NemotronPackedReadImpl)


@pytest.mark.parametrize(
    ("server", "reason"),
    [
        ({}, None),
        ({"dtype": "float16"}, None),
        ({"backend": "FLASH_ATTN"}, None),
        (
            {
                "backend": "TRITON_ATTN",
                "backend_per_kind": {"encoder_only_attention": "FLASH_ATTN"},
            },
            None,
        ),
        ({"backend_per_kind": {"full_attention": "TRITON_ATTN"}}, None),
        ({"dtype": "float32"}, "which takes float16 and bfloat16, not torch.float32"),
        ({"backend": "TRITON_ATTN"}, "encoder-only layers is set to TRITON_ATTN"),
        (
            {"backend_per_kind": {"encoder_only_attention": "TRITON_ATTN"}},
            "encoder-only layers is set to TRITON_ATTN",
        ),
        (
            {
                "backend": "FLASH_ATTN",
                "backend_per_kind": {"encoder_only_attention": "TRITON_ATTN"},
            },
            "encoder-only layers is set to TRITON_ATTN",
        ),
        (
            {
                "backend": "TRITON_ATTN",
                "backend_per_kind": {"full_attention": "FLASH_ATTN"},
            },
            "encoder-only layers is set to TRITON_ATTN",
        ),
        ({"available": False}, "need FlashAttention, which is not available"),
        ({"version": None}, "need a FlashAttention version"),
        ({"sliding_window": 2}, "the checkpoint sets sliding_window"),
    ],
    ids=[
        "default",
        "float16",
        "flash",
        "kind-flash-over-triton",
        "another-kind-triton",
        "float32",
        "triton",
        "kind-triton",
        "kind-triton-over-flash",
        "another-kind-flash",
        "no-flash-attention",
        "no-flash-attention-version",
        "sliding-window",
    ],
)
def test_packed_reads_run_where_the_model_backend_runs_every_read(
    tmp_path, monkeypatch, caplog_vllm, server, reason
):
    """Packed reads put the model's FlashAttention backend in place of what
    the selector resolves for the encoder-only layers, for every read. A
    server where that backend cannot run every read starts without packed
    reads and says why, and does not start when it reads packed by default."""
    from vllm.config.attention import AttentionConfig

    def start(
        checkpoint,
        dtype="bfloat16",
        available=True,
        version=2,
        sliding_window=None,
        **attention,
    ):
        monkeypatch.setattr(FLASH_ATTENTION_AVAILABLE, lambda: available)
        monkeypatch.setattr(FLASH_ATTENTION_VERSION, lambda: version)
        save_checkpoint(tmp_path, sliding_window=sliding_window, **checkpoint)
        return VllmConfig(
            model_config=ModelConfig(
                model=str(tmp_path), skip_tokenizer_init=True, dtype=dtype
            ),
            attention_config=AttentionConfig(**attention),
        )

    config = start(STATE_END, **server)
    assert not config.cache_config.enable_prefix_caching
    assert not config.scheduler_config.enable_chunked_prefill
    if reason is None:
        assert cannot_pack(config) is None
        assert config.model_config.logits_processors == [VALIDATORS[True]]
        start(PACKED, **server)
        for layout in (OWN_QUESTION, NO_QUESTIONS):
            assert (
                "runs packed reads and reads a request without a layout as "
                f"{ATTENTION_LAYOUT} {layout}." in caplog_vllm.text
            )
    else:
        assert reason in (cannot_pack(config) or "")
        assert f"does not run packed reads: {cannot_pack(config)}." in caplog_vllm.text
        assert config.model_config.logits_processors == [VALIDATORS[False]]
        with pytest.raises(ValueError, match=re.escape(reason)) as error:
            start(PACKED, **server)
        # The refusal names the way to serve without packed reads.
        assert (
            f"--hf-overrides.{ATTENTION_LAYOUT} {OWN_QUESTION} serves without them."
            in str(error.value)
        )


def test_packed_read_sequences_follow_the_segment_mask():
    """A packed read's attention sequences give the segment layout: the shared
    tokens see themselves; each question sees them and itself, at the
    positions it has in its own prompt; requests stay apart."""
    from vllm.model_executor.models.nemotron_packed_layout import (
        packed_sequences,
        segment_positions,
        sequence_groups,
    )

    # A plain request of 3 tokens, a packed read of 4 shared tokens and
    # questions of 2, 1 and 3, and a plain request of 2.
    lengths = [4, 2, 1, 3]
    query_start_loc = [0, 3, 13, 15]
    q_lens, k_lens, kv_rows = packed_sequences(query_start_loc, [None, lengths, None])
    assert q_lens == [3, 4, 2, 1, 3, 2]
    assert k_lens == [3, 4, 6, 5, 7, 2]
    num_tokens = query_start_loc[-1]
    attends = torch.zeros(num_tokens, num_tokens, dtype=torch.bool)
    query, key = 0, 0
    for q_len, k_len in zip(q_lens, k_lens):
        attends[query : query + q_len, kv_rows[key : key + k_len]] = True
        query, key = query + q_len, key + k_len
    assert (query, key) == (num_tokens, len(kv_rows))

    request = torch.tensor([0] * 3 + [1] * 10 + [2] * 2)
    segment = torch.tensor([0] * 3 + [0] * 4 + [1] * 2 + [2] + [3] * 3 + [0] * 2)
    same_request = request[:, None] == request[None, :]
    expected = same_request & (
        (segment[None, :] == 0) | (segment[:, None] == segment[None, :])
    )
    assert torch.equal(attends, expected)
    # Sanity of the expectation: the shared tokens do not see a question, and
    # a question does not see another one.
    assert not expected[3, 7] and not expected[7, 9] and expected[9, 3]

    assert segment_positions(lengths).tolist() == [0, 1, 2, 3, 4, 5, 4, 4, 5, 6]

    # One attention call gathers a bounded number of key rows: sequences in
    # order, as many as fit, and always at least one.
    assert sequence_groups(k_lens, 100) == [(0, 6)]
    assert sequence_groups(k_lens, 13) == [(0, 3), (3, 5), (5, 6)]
    assert sequence_groups(k_lens, 1) == [(i, i + 1) for i in range(6)]


@pytest.mark.parametrize(
    "lengths,valid",
    [
        ([4, 2, 1, 3], True),
        ([9, 1], True),
        ([10], False),
        ([4, 2, 1, 2], False),
        ([4, 0, 3, 3], False),
        ([4, 2.0, 1, 3], False),
        ((4, 2, 1, 3), False),
        (None, False),
    ],
)
def test_engine_reads_packed_only_with_lengths_that_cover_the_prompt(lengths, valid):
    """The engine cannot refuse a request, so one with other lengths is a
    plain read there."""
    from vllm import SamplingParams
    from vllm.model_executor.models.nemotron_packed_layout import (
        SEGMENT_LENGTHS,
        segment_lengths,
    )

    params = SamplingParams(max_tokens=1, extra_args={SEGMENT_LENGTHS: lengths})
    assert (segment_lengths(params, list(range(10))) is not None) == valid
    assert segment_lengths(SamplingParams(max_tokens=1), list(range(10))) is None


@pytest.mark.parametrize(
    ("lengths", "refusal"),
    [
        ([4, 2, 1, 3], None),
        ([10], "two or more positive integers"),
        ([4, 0, 6], "two or more positive integers"),
        ([4, 2.0, 4], "two or more positive integers"),
        ([True, 9], "two or more positive integers"),
        ((4, 6), "two or more positive integers"),
        (None, "two or more positive integers"),
        ([1 << 19, 1, 1], "key rows"),
    ],
)
def test_request_validator_refuses_lengths_that_are_not_a_packed_read(lengths, refusal):
    """A server that runs packed reads refuses segment lengths that are not
    those of one. A request without the key is a plain read."""
    from vllm import SamplingParams
    from vllm.exceptions import VLLMValidationError
    from vllm.model_executor.models.nemotron_packed_layout import SEGMENT_LENGTHS
    from vllm.v1.worker.gpu.sample.logits_processor import (
        build_custom_logits_processors_params_validator,
    )

    # As the frontend builds it from the processors the config hook registers.
    validate = build_custom_logits_processors_params_validator([VALIDATORS[True]])
    validate(SamplingParams(max_tokens=1))
    validate(SamplingParams(max_tokens=1, extra_args={"other": [1]}))
    params = SamplingParams(max_tokens=1, extra_args={SEGMENT_LENGTHS: lengths})
    if refusal is None:
        validate(params)
    else:
        with pytest.raises(VLLMValidationError, match=refusal):
            validate(params)


@pytest.mark.parametrize(
    ("config", "lengths", "refusal"),
    [
        (STATE_END, None, None),
        (STATE_END, [6, 2, 2], None),
        (STATE_END, [6, 0, 4], "two or more positive integers"),
        # Not the prompt's ten tokens: the engine reads the prompt plain.
        (STATE_END, [6, 2, 1], None),
        ({}, None, None),
        ({}, [6, 2, 2], "this server does not run packed reads"),
    ],
    indirect=["config"],
)
def test_segment_lengths_are_checked_when_a_request_is_admitted(
    config, lengths, refusal
):
    """A raw request is refused before it reaches the engine with lengths that
    are not those of a packed read, and with any on a server that does not run
    packed reads."""
    from vllm import SamplingParams
    from vllm.exceptions import VLLMValidationError
    from vllm.inputs import TokensPrompt
    from vllm.model_executor.models.nemotron_packed_layout import SEGMENT_LENGTHS
    from vllm.v1.engine.input_processor import InputProcessor

    processor = InputProcessor(config)
    prompt = TokensPrompt(prompt_token_ids=[1] * 9 + [31])
    extra_args = None if lengths is None else {SEGMENT_LENGTHS: lengths}
    params = SamplingParams(max_tokens=1, extra_args=extra_args)
    if refusal is None:
        request = processor.process_inputs("read", prompt, params, ("generate",))
        assert request.prompt_token_ids == prompt["prompt_token_ids"]
        assert request.sampling_params is not None
        assert request.sampling_params.extra_args == extra_args
    else:
        with pytest.raises(VLLMValidationError, match=refusal):
            processor.process_inputs("read", prompt, params, ("generate",))


STATE_MARKER, QUESTION_MARKER = [21, 22], [23, 24]
MARKERS = {"state_marker": STATE_MARKER, "question_marker": QUESTION_MARKER}
SPARSE = {
    "num_hidden_layers": 3,
    SPARSE_READ: {
        "enabled": True,
        "layer": 1,
        "keep": 8,
        "window": 2,
        **MARKERS,
    },
}
"""A checkpoint that reads a prompt whose state has more than 8 tokens
sparsely. No test here has a tokenizer, so it names its markers."""


def sparse_spec(**spec):
    return SparseReadSpec.from_config(
        type("Config", (), {"num_hidden_layers": 34, SPARSE_READ: spec})()
    )


def test_sparse_read_is_off_unless_enabled():
    assert SparseReadSpec.from_config(Ministral3Config()) is None
    assert sparse_spec(enabled=False, keep=1) is None
    spec = sparse_spec(enabled=True)
    assert (spec.layer, spec.keep, spec.window) == (15, 2048, 256)
    spec = sparse_spec(enabled=True, layer=12, keep=4096, window=128)
    assert (spec.layer, spec.keep, spec.window) == (12, 4096, 128)
    assert (
        SparseReadSpec.from_config(
            type(
                "Config", (), {"num_hidden_layers": 34, SPARSE_READ: spec.to_config()}
            )()
        )
        == spec
    )


@pytest.mark.parametrize(
    ("spec", "refusal"),
    [
        ({"enabled": "yes"}, "enabled is true or false"),
        ({"enabled": True, "bogus": 1}, "unknown keys ['bogus']"),
        ({"enabled": True, "keep": 2.5}, "takes integers"),
        ({"enabled": True, "state_marker": "x"}, "takes integers"),
        ({"enabled": True, "layer": 0}, "from 1 to 32, not 0"),
        ({"enabled": True, "layer": 33}, "from 1 to 32, not 33"),
        ({"enabled": True, "keep": 511}, "needs 0 < 2 * window <= keep"),
        ({"enabled": True, "window": 0}, "needs 0 < 2 * window <= keep"),
    ],
)
def test_sparse_read_spec_is_checked(spec, refusal):
    with pytest.raises(ValueError, match=re.escape(refusal)):
        sparse_spec(**spec)


def sparse_prompt(state_len, question_len=5):
    """A prompt with a head, a state of `state_len` tokens and a question
    tail, which ends with the mask."""
    head = [1, 2, *STATE_MARKER, 3]
    return [*head, *[9] * state_len, 4, *QUESTION_MARKER, *[10] * question_len, 31]


def test_sparse_plan_keeps_the_ends_and_ranks_the_middle_of_the_state():
    """The prefix keeps the state key and the token after it; the tail starts
    at the token before the last question marker. A state of at most `keep`
    tokens is read dense, with the same answer as a server without the key."""
    spec = sparse_spec(enabled=True, keep=8, window=2, **MARKERS)
    ids = sparse_prompt(state_len=20)
    state, question = 5, 26
    assert ids[state - 1] == 3 and ids[question : question + 2] == QUESTION_MARKER
    plan = sparse_plan(spec, ids)
    assert plan == SparsePlan(
        len(ids), state + 2, question - 1 - 2, 4, 25, len(ids), None
    )
    assert plan.num_rows == len(ids) - (20 - 8)
    assert sparse_plan(spec, sparse_prompt(state_len=8)) is None
    assert sparse_plan(spec, sparse_prompt(state_len=9)) is not None
    assert sparse_plan(spec, [x for x in ids if x != 23]) is None
    assert sparse_plan(spec, ids[:2] + ids[4:]) is None


@pytest.mark.parametrize(
    ("start", "sparse"), [(None, False), (0, False), (22, False), (23, True)]
)
def test_sparse_plan_keeps_every_row_a_prompt_logprob_reads(start, sparse):
    from vllm import SamplingParams

    spec = sparse_spec(enabled=True, keep=8, window=2, **MARKERS)
    params = SamplingParams(prompt_logprobs=1, prompt_logprob_start=start)
    assert (sparse_plan(spec, sparse_prompt(20), params=params) is not None) == sparse


def test_sparse_plan_of_a_packed_read_ranks_the_shared_tokens():
    spec = sparse_spec(enabled=True, keep=8, window=2, **MARKERS)
    shared = [1, 2, *STATE_MARKER, 3, *[9] * 20, 30]
    ids = shared + [10] * 6 + [31] + [11] * 4 + [31]
    lengths = [len(shared), 7, 5]
    plan = sparse_plan(spec, ids, lengths)
    assert plan == SparsePlan(len(ids), 7, len(shared) - 2, 4, 26, 26, lengths)
    assert plan.kept_lengths() == [len(shared) - (21 - 8), 7, 5]
    assert sparse_plan(spec, ids[:12] + [30, 31], [13, 1]) is None


def test_attention_mass_sums_the_softmax_over_heads_and_queries():
    generator = torch.Generator().manual_seed(0)
    query = torch.randn(5, 4, 8, generator=generator)
    key = torch.randn(11, 2, 8, generator=generator)
    scores = torch.einsum("rhd,nhd->hrn", query, key.repeat_interleave(2, dim=1))
    expected = (scores * 0.3).softmax(-1).sum((0, 1))[3:9]
    torch.testing.assert_close(
        attention_mass(query, key.flatten(1), 3, 9, 2, 0.3), expected
    )


@pytest.mark.parametrize(
    "config", [SPARSE, {**SPARSE, **STATE_END}], indirect=True, ids=["plain", "packed"]
)
def test_sparse_read_server_runs_flash_attention(config, backbone):
    from vllm.model_executor.models.nemotron_decision import (
        NemotronPackedSparseReadModelState,
        NemotronSparseReadModelState,
    )
    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
    from vllm.v1.worker.gpu.model_states import resolve_model_state_cls

    packs = cannot_pack(config) is None
    assert resolve_model_state_cls(config, backbone) is (
        NemotronPackedSparseReadModelState if packs else NemotronSparseReadModelState
    )
    assert backbone.sparse_read == SparseReadSpec.from_config(
        config.model_config.hf_config
    )
    for layer in backbone.model.layers:
        assert layer.self_attn.attn.attn_type == AttentionType.ENCODER_ONLY
        assert isinstance(layer.self_attn.attn.impl, FlashAttentionImpl)


@pytest.mark.parametrize(
    ("server", "refusal"),
    [
        (
            {"checkpoint": {"decision_block_causal": {}}},
            "not support decision_block_causal",
        ),
        ({"lora": True}, "does not support LoRA"),
        ({"backend": "TRITON_ATTN"}, "encoder-only layers is set to TRITON_ATTN"),
        ({"dtype": "float32"}, "not torch.float32"),
        ({"available": False}, "need FlashAttention, which is not available"),
    ],
    ids=["block-causal", "lora", "triton", "float32", "no-flash-attention"],
)
def test_sparse_read_server_refuses_what_it_cannot_run(
    tmp_path, monkeypatch, server, refusal
):
    from vllm.config import LoRAConfig
    from vllm.config.attention import AttentionConfig

    monkeypatch.setattr(
        FLASH_ATTENTION_AVAILABLE, lambda: server.get("available", True)
    )
    monkeypatch.setattr(FLASH_ATTENTION_VERSION, lambda: 2)
    save_checkpoint(tmp_path, **SPARSE, **server.get("checkpoint", {}))
    with pytest.raises(ValueError, match=re.escape(refusal)):
        VllmConfig(
            model_config=ModelConfig(
                model=str(tmp_path),
                skip_tokenizer_init=True,
                dtype=server.get("dtype", "bfloat16"),
            ),
            attention_config=AttentionConfig(backend=server.get("backend")),
            lora_config=LoRAConfig() if server.get("lora") else None,
        )
