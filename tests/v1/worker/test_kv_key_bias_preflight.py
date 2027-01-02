# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The startup check for a large layer-0 key bias under a quantized KV cache.

Synthetic attention-like modules and a tiny random Hugging Face Qwen2; no
download, no GPU.
"""

import pytest
import torch

from vllm.model_executor.layers.attention import MMEncoderAttention
from vllm.model_executor.layers.rotary_embedding.phi3_long_rope_scaled_rope import (
    Phi3LongRoPEScaledRotaryEmbedding,
)
from vllm.v1.attention.backend import AttentionType
from vllm.v1.worker.kv_key_bias_preflight import (
    KEY_BIAS_WARN_THRESHOLD,
    check_key_bias_under_quantized_kv,
    slowest_band_key_bias,
)

HEAD_DIM = 128
NUM_HEADS = 4
NUM_KV_HEADS = 2


@pytest.fixture(autouse=True)
def _print_every_warning(disable_log_dedup):
    """`logger.warning_once` dedupes across tests; the repository fixture stops it."""


class _Rotary:
    def __init__(self, rotary_dim: int, is_neox_style: bool = True):
        self.rotary_dim = rotary_dim
        self.is_neox_style = is_neox_style


class _Linear(torch.nn.Module):
    def __init__(self, bias: torch.Tensor | None):
        super().__init__()
        self.bias = None if bias is None else torch.nn.Parameter(bias)


class _FusedAttention(torch.nn.Module):
    """Qwen2-style: one fused qkv_proj with q_size / kv_size and a rotary_emb."""

    def __init__(self, k_bias: torch.Tensor | None, is_neox_style: bool = True):
        super().__init__()
        self.head_dim = HEAD_DIM
        self.q_size = NUM_HEADS * HEAD_DIM
        self.kv_size = NUM_KV_HEADS * HEAD_DIM
        self.rotary_emb = _Rotary(HEAD_DIM, is_neox_style)
        if k_bias is None:
            self.qkv_proj = _Linear(None)
        else:
            full = torch.zeros(self.q_size + 2 * self.kv_size)
            full[self.q_size : self.q_size + self.kv_size] = k_bias
            self.qkv_proj = _Linear(full)


class _SplitAttention(torch.nn.Module):
    """Separate k_proj with its own bias."""

    def __init__(self, k_bias: torch.Tensor):
        super().__init__()
        self.head_dim = HEAD_DIM
        self.rotary_emb = _Rotary(HEAD_DIM)
        self.k_proj = _Linear(k_bias)


# A NeoX stand-in for a modeling file's rotate_half. The HF-style modules defined
# here read it; the rotary layout tests read the real Transformers files.
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class _EncoderAttention(torch.nn.Module):
    """Like vLLM's SiglipAttention: head counts on qkv_proj, no q_size, no is_causal,
    no rotary, in a module without rotate_half (siglip.py has none)."""

    __module__ = "json"

    def __init__(self):
        super().__init__()
        self.head_dim = HEAD_DIM
        self.qkv_proj = _Linear(torch.ones((NUM_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM))
        self.qkv_proj.num_heads, self.qkv_proj.num_kv_heads = NUM_HEADS, NUM_KV_HEADS
        self.qkv_proj.head_size = HEAD_DIM


class _Model(torch.nn.Module):
    def __init__(self, *layers: torch.nn.Module):
        super().__init__()
        self.layers = torch.nn.ModuleList(layers)


def _bias_with(
    slowest_band_value: float, elsewhere: float = 1.0, neox: bool = True
) -> torch.Tensor:
    """A key bias of `elsewhere` on every dim except one dim of head 1 on the
    slowest band, which is set to `slowest_band_value`.

    With HEAD_DIM 128 the slowest eighth is pairs 56..63. Under NeoX those are
    dims 56..63 and 120..127; under GPT-J (interleaved) they are dims 112..127.
    The dim chosen for GPT-J, 112, lies outside the NeoX band, so a test can
    tell the two layouts apart.
    """
    bias = torch.full((NUM_KV_HEADS * HEAD_DIM,), elsewhere)
    half = HEAD_DIM // 2
    dim = (half - 1) if neox else 2 * (half - 8)
    bias[HEAD_DIM + dim] = slowest_band_value
    return bias


def test_slowest_band_reads_the_last_eighth_of_pairs_neox():
    bias = _bias_with(250.0)
    assert slowest_band_key_bias(bias, HEAD_DIM) == 250.0
    # a large value on a fast pair (pair 0) is not on the slowest band
    fast = torch.full((NUM_KV_HEADS * HEAD_DIM,), 1.0)
    fast[0] = 500.0
    assert slowest_band_key_bias(fast, HEAD_DIM) == 1.0


def test_slowest_band_gptj_style_interleaved_pairs():
    bias = _bias_with(250.0, neox=False)
    assert slowest_band_key_bias(bias, HEAD_DIM, is_neox_style=False) == 250.0
    # the same dim is a fast pair under NeoX indexing: no longer on the band
    assert slowest_band_key_bias(bias, HEAD_DIM, is_neox_style=True) == 1.0


def test_partial_rotary_dim_restricts_the_band():
    bias = torch.full((NUM_KV_HEADS * HEAD_DIM,), 1.0)
    bias[HEAD_DIM - 1] = 300.0  # the last dim: outside a 64-dim rotary window
    assert slowest_band_key_bias(bias, HEAD_DIM, rotary_dim=64) == 1.0
    bias[31] = 200.0  # pair 31 of 32: the slowest band of the 64-dim window
    assert slowest_band_key_bias(bias, HEAD_DIM, rotary_dim=64) == 200.0


def test_warns_on_a_large_bias_under_a_quantized_cache(caplog):
    model = _Model(_FusedAttention(_bias_with(250.0)))
    with caplog.at_level("WARNING"):
        stat = check_key_bias_under_quantized_kv(model, "int4_per_token_head")
    assert stat == 250.0
    messages = [r.getMessage() for r in caplog.records]
    assert any(
        "kv-cache-dtype-skip-layers" in m and "leave the KV cache unquantized" in m
        for m in messages
    )


def test_no_warning_below_the_threshold(caplog):
    model = _Model(_FusedAttention(_bias_with(KEY_BIAS_WARN_THRESHOLD - 1)))
    with caplog.at_level("WARNING"):
        stat = check_key_bias_under_quantized_kv(model, "fp8")
    assert stat == KEY_BIAS_WARN_THRESHOLD - 1
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


@pytest.mark.parametrize(
    "value, warns",
    [
        (91.5, True),  # Qwen2.5-3B base model: collapses under the quantized cache
        (36.0, True),  # StableLM-2-1.6B: kept 40 of 263 answers
        (27.375, False),  # PowerLM-3b: the largest of the four that held
    ],
    ids=["qwen2.5-3b", "stablelm-2-1.6b", "largest_held"],
)
def test_threshold_against_the_measured_checkpoints(caplog, value, warns):
    model = _Model(_FusedAttention(_bias_with(value)))
    caplog.clear()
    with caplog.at_level("WARNING"):
        stat = check_key_bias_under_quantized_kv(model, "int4_per_token_head")
    assert stat == value
    warned = any(
        r.levelname == "WARNING" and r.name == "vllm.v1.worker.kv_key_bias_preflight"
        for r in caplog.records
    )
    assert warned is warns


@pytest.mark.parametrize(
    "kv_cache_dtype, value, warns",
    [
        # Qwen2.5-1.5B-Instruct (316): fp8 caches collapsed, int8 held
        ("fp8", 316.0, True),
        ("fp8_per_token_head", 316.0, True),
        ("int8_per_token_head", 316.0, False),
        # CPU simulation: int8 kept 52/60 at 474 (bias scaled), and 21/60 and
        # 28/60 on Qwen2-Math-1.5B and its Instruct model (512)
        ("int8_per_token_head", 474.0, True),
        # CPU simulation, Qwen2-1.5B-Instruct: int8 kept 60/60 as released (432) and
        # 44/60 with the bias scaled to 470
        ("int8_per_token_head", 432.0, False),
        ("int8_per_token_head", 470.0, True),
        ("int8_per_token_head", 512.0, True),
    ],
)
def test_threshold_per_cache_dtype(caplog, kv_cache_dtype, value, warns):
    model = _Model(_FusedAttention(_bias_with(value)))
    caplog.clear()
    with caplog.at_level("WARNING"):
        stat = check_key_bias_under_quantized_kv(model, kv_cache_dtype)
    assert stat == value
    warned = any(
        r.levelname == "WARNING" and r.name == "vllm.v1.worker.kv_key_bias_preflight"
        for r in caplog.records
    )
    assert warned is warns


def test_skipped_when_the_cache_is_not_quantized_or_layer_zero_is_skipped():
    model = _Model(_FusedAttention(_bias_with(250.0)))
    assert check_key_bias_under_quantized_kv(model, "auto") is None
    assert (
        check_key_bias_under_quantized_kv(
            model, "int4_per_token_head", kv_cache_dtype_skip_layers=["0"]
        )
        is None
    )
    # another layer in the skip list does not disable the check
    assert (
        check_key_bias_under_quantized_kv(
            model, "nvfp4", kv_cache_dtype_skip_layers=["2"]
        )
        == 250.0
    )


def test_skipped_when_the_first_attention_has_no_key_bias():
    model = _Model(_FusedAttention(None))
    assert check_key_bias_under_quantized_kv(model, "fp8") is None


def test_reads_the_first_attention_layer_only():
    first = _FusedAttention(_bias_with(5.0))
    second = _FusedAttention(_bias_with(900.0))
    assert check_key_bias_under_quantized_kv(_Model(first, second), "fp8") == 5.0


def test_vision_encoders_registered_first_are_passed_over(default_vllm_config):
    split = _SplitAttention(torch.ones(NUM_KV_HEADS * HEAD_DIM))
    split.attn = MMEncoderAttention(NUM_HEADS, HEAD_DIM)  # InternS1's vision attention
    hf = _SplitAttention(torch.ones(NUM_KV_HEADS * HEAD_DIM))
    hf.is_causal = False  # Hugging Face SigLIP under the Transformers backend
    for encoder in (_EncoderAttention(), split, hf):
        model = _Model(encoder, _FusedAttention(_bias_with(250.0)))
        assert check_key_bias_under_quantized_kv(model, "fp8") == 250.0


def test_hugging_face_partial_rotary_attention():
    bias = torch.full((NUM_KV_HEADS * HEAD_DIM,), 1.0)
    bias[HEAD_DIM - 1] = 300.0  # not rotated: outside the 64 rotary dims
    bias[31] = 200.0  # pair 31 of 32: the slowest band of the 64 rotary dims
    first = _SplitAttention(bias)
    del first.rotary_emb  # Hugging Face attention: rotary size only in its config
    first.config = type("C", (), {"rope_parameters": {"partial_rotary_factor": 0.5}})
    first.rotary_ndims = 64  # StableLM and Phi: NeoX over the first 64 dims
    model = _Model(first, _FusedAttention(_bias_with(250.0)))
    assert check_key_bias_under_quantized_kv(model, "fp8") == 200.0
    del first.rotary_ndims  # GLM: interleaved partial rotary, not read
    assert check_key_bias_under_quantized_kv(model, "fp8") is None
    # A non-numeric factor is not partial rotary: read over all dims
    first.config = type("C", (), {"rope_parameters": {"partial_rotary_factor": None}})
    assert check_key_bias_under_quantized_kv(model, "fp8") == 300.0


def test_attention_without_rotary_is_passed_over():
    # a Hugging Face vision attention with a biased k_proj, no rotary_emb, no
    # is_causal, in a modeling file without rotate_half (SigLIP)
    vision = type("V", (_SplitAttention,), {"__module__": "json"})(_bias_with(400.0))
    del vision.rotary_emb
    model = _Model(vision, _FusedAttention(_bias_with(250.0)))
    assert check_key_bias_under_quantized_kv(model, "fp8") == 250.0


def test_causal_attention_with_unknown_layout_ends_the_walk():
    # a biased Hugging Face decoder attention (is_causal) whose modeling file
    # has no rotate_half: its layout is unknown, so a later layer is not read
    first = type("D", (_SplitAttention,), {"__module__": "json"})(_bias_with(400.0))
    del first.rotary_emb
    first.is_causal = True
    model = _Model(first, _FusedAttention(_bias_with(250.0)))
    assert check_key_bias_under_quantized_kv(model, "fp8") is None


def test_fused_bias_with_a_narrower_value_head_is_read():
    # v_head_size < head_size: the fused bias is shorter than q + 2 * kv
    first = _FusedAttention(_bias_with(250.0))
    full = first.qkv_proj.bias
    assert full is not None
    short = full[: first.q_size + first.kv_size + 8].detach()
    first.qkv_proj.bias = torch.nn.Parameter(short)
    assert check_key_bias_under_quantized_kv(_Model(first), "fp8") == 250.0
    # the same bias sized from the head counts the Transformers backend leaves
    del first.q_size, first.kv_size
    first.is_causal = True
    first.qkv_proj.num_heads, first.qkv_proj.num_kv_heads = NUM_HEADS, NUM_KV_HEADS
    first.qkv_proj.head_size = HEAD_DIM
    assert check_key_bias_under_quantized_kv(_Model(first), "fp8") == 250.0


def test_fused_key_bias_without_split_sizes_ends_the_walk():
    # a decoder's fused qkv_proj bias without q_size / kv_size or head
    # counts: its K slice is unknown. A later layer is not read instead.
    first = _FusedAttention(_bias_with(1.0))
    del first.q_size, first.kv_size
    model = _Model(first, _FusedAttention(_bias_with(250.0)))
    assert check_key_bias_under_quantized_kv(model, "int4_per_token_head") is None
    # the same as Hugging Face decoder attention (is_causal, rotate_half read)
    del first.rotary_emb
    first.is_causal = True
    assert check_key_bias_under_quantized_kv(model, "int4_per_token_head") is None


def test_key_bias_that_is_not_whole_heads_ends_the_walk():
    # the first key bias decides; one the check cannot size is not replaced
    # by a later layer's
    first = _FusedAttention(_bias_with(250.0))
    full = first.qkv_proj.bias
    assert full is not None
    short = full[: first.q_size + first.kv_size - 8].detach()  # no whole K slice
    first.qkv_proj.bias = torch.nn.Parameter(short)
    model = _Model(first, _FusedAttention(_bias_with(400.0)))
    assert check_key_bias_under_quantized_kv(model, "fp8") is None
    split = _SplitAttention(torch.ones(NUM_KV_HEADS * HEAD_DIM - 8))
    model = _Model(split, _FusedAttention(_bias_with(400.0)))
    assert check_key_bias_under_quantized_kv(model, "fp8") is None


def test_partial_rotary_without_a_key_bias_does_not_end_the_walk():
    first = _FusedAttention(None)  # no key bias, partial rotary of unknown width
    del first.rotary_emb
    first.config = type("C", (), {"rope_parameters": {"partial_rotary_factor": 0.5}})
    model = _Model(first, _FusedAttention(_bias_with(250.0)))
    assert check_key_bias_under_quantized_kv(model, "fp8") == 250.0


@pytest.mark.parametrize("arch, expected", [("qwen2", 250.0), ("helium", None)])
def test_hugging_face_rotary_layout(arch, expected):
    modeling = pytest.importorskip(f"transformers.models.{arch}.modeling_{arch}")
    neox = modeling.rotate_half(torch.arange(4.0)).tolist() == [-2.0, -3.0, 0.0, 1.0]
    assert neox == (expected is not None)  # Qwen2 NeoX, Helium interleaved
    cls = type("A", (_SplitAttention,), {"__module__": modeling.__name__})
    first = cls(_bias_with(250.0))
    del first.rotary_emb  # Hugging Face attention; Helium rotates interleaved pairs
    assert check_key_bias_under_quantized_kv(_Model(first), "fp8") == expected


def test_phi3_long_rope_is_read_as_neox():
    first = _SplitAttention(_bias_with(250.0))
    # the real class without its __init__ (which needs a model config); like
    # an initialized one, it has no is_neox_style
    rotary = Phi3LongRoPEScaledRotaryEmbedding.__new__(
        Phi3LongRoPEScaledRotaryEmbedding
    )
    torch.nn.Module.__init__(rotary)
    rotary.rotary_dim = HEAD_DIM
    first.rotary_emb = rotary
    assert not hasattr(first.rotary_emb, "is_neox_style")
    assert check_key_bias_under_quantized_kv(_Model(first), "fp8") == 250.0


def test_native_interleaved_rotary_is_read():
    # a vLLM rotary_emb with is_neox_style False (GPT-J pairs) is read as such
    first = _FusedAttention(_bias_with(250.0, neox=False), is_neox_style=False)
    assert check_key_bias_under_quantized_kv(_Model(first), "fp8") == 250.0


def test_unknown_rotary_layout_ends_the_walk():
    # a decoder whose rotary_emb is not vLLM's and whose modeling file has no
    # rotate_half has an unknown layout. The first layer with a key bias
    # decides, so a later layer is not read.
    first = type("D", (_SplitAttention,), {"__module__": "json"})(_bias_with(250.0))
    del first.rotary_emb.is_neox_style
    first.is_causal = True
    model = _Model(first, _SplitAttention(_bias_with(40.0)))
    assert check_key_bias_under_quantized_kv(model, "fp8") is None


@pytest.mark.parametrize("arch, expected", [("qwen2", 250.0), ("helium", None)])
def test_hugging_face_rotary_emb_is_read_from_rotate_half(arch, expected):
    # a Hugging Face attention that holds its own rotary_emb (not vLLM's, no
    # is_neox_style) is read from its Transformers modeling file's rotate_half
    modeling = pytest.importorskip(f"transformers.models.{arch}.modeling_{arch}")
    neox = modeling.rotate_half(torch.arange(4.0)).tolist() == [-2.0, -3.0, 0.0, 1.0]
    assert neox == (expected is not None)  # Qwen2 NeoX, Helium interleaved
    cls = type("A", (_SplitAttention,), {"__module__": modeling.__name__})
    first = cls(_bias_with(250.0))
    del first.rotary_emb.is_neox_style
    assert check_key_bias_under_quantized_kv(_Model(first), "fp8") == expected


def test_multimodal_encoder_attention_is_passed_over(default_vllm_config):
    # Llama 4 vision attention: q_size, kv_size, rotary_emb, biased qkv_proj.
    encoder = _FusedAttention(_bias_with(400.0))
    encoder.attn = MMEncoderAttention(NUM_HEADS, HEAD_DIM)
    model = _Model(encoder, _FusedAttention(_bias_with(250.0)))
    assert check_key_bias_under_quantized_kv(model, "fp8") == 250.0


@pytest.mark.parametrize(
    "attn_type, read",
    [
        (AttentionType.ENCODER_ONLY, None),
        (AttentionType.ENCODER, None),
        (AttentionType.DECODER, 400.0),
    ],
)
def test_attention_without_a_kv_cache_is_passed_over(attn_type, read):
    # EncoderOnlyAttention (e.g. Llama with is_causal=False) keeps the global
    # cache dtype but no KV cache
    first = _FusedAttention(_bias_with(400.0))
    first.attn = torch.nn.Module()
    first.attn.layer_name = "model.layers.0.self_attn.attn"
    first.attn.kv_cache_dtype = "fp8"
    first.attn.attn_type = attn_type
    assert check_key_bias_under_quantized_kv(_Model(first), "fp8") == read


def test_multimodal_model_reads_its_language_model():
    # a vision attention that is neither an MMEncoderAttention parent nor
    # is_causal=False, registered before the language model
    language_model = _Model(_SplitAttention(_bias_with(250.0)))

    class _Multimodal(_Model):
        def get_language_model(self) -> torch.nn.Module:
            return language_model

    model = _Multimodal(_SplitAttention(_bias_with(400.0)), language_model)
    assert check_key_bias_under_quantized_kv(model, "fp8") == 250.0


def test_language_model_wrapper_sharing_submodules_reads_its_text_model():
    # like the Transformers backend's get_language_model(): the wrapper shares
    # the multimodal model's submodules and names the text model `model`
    text = _Model(_SplitAttention(_bias_with(250.0)))

    class _Multimodal(_Model):
        def get_language_model(self) -> torch.nn.Module:
            class _Wrapper(torch.nn.Module):
                model = text

                def __init__(self, multimodal_model):
                    self.__dict__.update(multimodal_model.__dict__)

            return _Wrapper(self)

    model = _Multimodal(_SplitAttention(_bias_with(400.0)), text)
    assert check_key_bias_under_quantized_kv(model, "fp8") == 250.0


def test_first_attention_not_at_layer_zero_is_not_read():
    # a hybrid model whose layer 0 is not attention: the first attention's op
    # is layer 1, which --kv-cache-dtype-skip-layers 0 would not skip
    first = _FusedAttention(_bias_with(250.0))
    first.attn = torch.nn.Module()
    first.attn.layer_name = "model.layers.1.self_attn.attn"
    assert check_key_bias_under_quantized_kv(_Model(first), "fp8") is None
    first.attn.layer_name = "model.layers.0.self_attn.attn"
    assert check_key_bias_under_quantized_kv(_Model(first), "fp8") == 250.0
    # a name with no single index is not shown to be layer 0
    first.attn.layer_name = "model.layers.0.mtp.1.self_attn.attn"
    assert check_key_bias_under_quantized_kv(_Model(first), "fp8") is None


def test_layer_whose_op_cache_is_unquantized_is_not_warned():
    # --kv-cache-dtype-skip-layers sliding_window: layer 0's op resolves "auto"
    # although the global cache dtype stays quantized
    first = _FusedAttention(_bias_with(250.0))
    first.attn = torch.nn.Module()
    first.attn.layer_name = "model.layers.0.self_attn.attn"
    first.attn.kv_cache_dtype = "auto"
    assert check_key_bias_under_quantized_kv(_Model(first), "fp8") is None
    first.attn.kv_cache_dtype = "fp8"
    assert check_key_bias_under_quantized_kv(_Model(first), "fp8") == 250.0


def test_native_language_model_is_walked_whole():
    # a vLLM language model is walked as returned, even when it has a `model`
    # attribute that is not its decoder
    language_model = _Model(_SplitAttention(_bias_with(250.0)))
    language_model.model = torch.nn.Linear(1, 1)

    class _Multimodal(_Model):
        def get_language_model(self) -> torch.nn.Module:
            return language_model

    model = _Multimodal(_SplitAttention(_bias_with(400.0)), language_model)
    assert check_key_bias_under_quantized_kv(model, "fp8") == 250.0


def test_model_without_a_language_model_is_walked_whole():
    class _NoLanguageModel(_Model):
        def get_language_model(self) -> torch.nn.Module:
            raise NotImplementedError

    model = _NoLanguageModel(_SplitAttention(_bias_with(250.0)))
    assert check_key_bias_under_quantized_kv(model, "fp8") == 250.0


def test_separate_k_proj_is_read_too():
    model = _Model(_SplitAttention(_bias_with(180.0)))
    assert check_key_bias_under_quantized_kv(model, "fp8") == 180.0


# The Transformers modeling backend serves Qwen2ForCausalLM with Hugging Face's
# Qwen2Attention, which has no q_size, kv_size or rotary_emb. Its QKV fuser
# replaces q_proj, k_proj and v_proj with one QKVParallelLinear named qkv_proj.
# A tiny random Qwen2 is built here; nothing is downloaded.

HF_HEAD_DIM = 64
HF_NUM_HEADS = 4
HF_NUM_KV_HEADS = 2


def _tiny_hf_qwen2(k_bias_value: float) -> torch.nn.Module:
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen2Config(
        vocab_size=128,
        hidden_size=HF_NUM_HEADS * HF_HEAD_DIM,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=HF_NUM_HEADS,
        num_key_value_heads=HF_NUM_KV_HEADS,
        max_position_embeddings=64,
    )
    model = transformers.Qwen2ForCausalLM(config)
    attn = model.model.layers[0].self_attn
    with torch.no_grad():
        # Large q and v biases: a wrong slice of the fused bias would read them.
        attn.q_proj.bias.fill_(900.0)
        attn.v_proj.bias.fill_(900.0)
        attn.k_proj.bias.zero_()
        # Head 1, last NeoX pair of the first half: on the slowest band.
        attn.k_proj.bias[HF_HEAD_DIM + HF_HEAD_DIM // 2 - 1] = k_bias_value
    return model


def _fuse_qkv_like_the_backend(model: torch.nn.Module, vllm_config) -> None:
    """Apply the backend's QKVFuser to every layer and load the q, k and v
    biases into the merged qkv_proj through its weight loader."""
    from vllm.model_executor.models.transformers.fuser import get_fuser
    from vllm.model_executor.models.transformers.fusers import QKVFuser

    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        biases = {s: getattr(attn, f"{s}_proj").bias.detach().clone() for s in "qkv"}
        fuser = get_fuser(attn, QKVFuser)
        assert fuser is not None and fuser.validate(attn, vllm_config)
        fuser.update_attrs(attn, f"model.layers.{i}.self_attn", vllm_config)
        qkv_bias = attn.qkv_proj.bias
        for shard_id, bias in biases.items():
            qkv_bias.weight_loader(qkv_bias, bias, shard_id)


@pytest.mark.usefixtures("dist_init")
@pytest.mark.parametrize("fused", [True, False], ids=["qkv_fused", "unfused"])
def test_transformers_backend_qwen2_key_bias_is_read(
    caplog, default_vllm_config, fused
):
    value = 321.0 if fused else 322.0
    model = _tiny_hf_qwen2(value)
    if fused:
        _fuse_qkv_like_the_backend(model, default_vllm_config)
        # The case under test: a fused qkv_proj and no q_size on the module.
        attn = model.model.layers[0].self_attn
        assert not hasattr(attn, "k_proj") and not hasattr(attn, "q_size")
    caplog.clear()
    with caplog.at_level("WARNING"):
        stat = check_key_bias_under_quantized_kv(model, "int4_per_token_head")
    assert stat == value
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any(f"{value:.1f}" in message for message in warnings)
