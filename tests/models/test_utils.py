# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import regex as re
import torch

from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.quantization.quark.quark import QuarkConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    _merge_multimodal_embeddings,
    check_draft_vocab_map,
)
from vllm.platforms import current_platform

DEVICE_TYPE = current_platform.device_type


class ModuleWithBatchNorm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = torch.nn.BatchNorm1d(2)

    def forward(self, x):
        return self.bn(x)


class ModuleWithNestedBatchNorm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.nested_mod = ModuleWithBatchNorm()

    def forward(self, x):
        return self.nested_mod(x)


@pytest.mark.cpu_test
def test_module_with_batchnorm_can_load():
    """Ensure the auto weight loader can load batchnorm stats."""
    mod = ModuleWithBatchNorm()
    # Run some data through the module with batchnorm
    mod(torch.Tensor([[1, 2], [3, 4]]))

    # Try to load the weights to a new instance
    def weight_generator():
        yield from mod.state_dict().items()

    new_mod = ModuleWithBatchNorm()

    assert not torch.all(new_mod.bn.running_mean == mod.bn.running_mean)
    assert not torch.all(new_mod.bn.running_var == mod.bn.running_var)
    assert new_mod.bn.num_batches_tracked.item() == 0

    loader = AutoWeightsLoader(new_mod)
    loader.load_weights(weight_generator())

    # Ensure the stats are updated
    assert torch.all(new_mod.bn.running_mean == mod.bn.running_mean)
    assert torch.all(new_mod.bn.running_var == mod.bn.running_var)
    assert new_mod.bn.num_batches_tracked.item() == 1


@pytest.mark.cpu_test
def test_module_with_child_containing_batchnorm_can_autoload():
    """Ensure the auto weight loader can load nested modules batchnorm stats."""
    mod = ModuleWithNestedBatchNorm()
    # Run some data through the module with batchnorm
    mod(torch.Tensor([[1, 2], [3, 4]]))

    # Try to load the weights to a new instance
    def weight_generator():
        yield from mod.state_dict().items()

    new_mod = ModuleWithNestedBatchNorm()

    assert not torch.all(
        new_mod.nested_mod.bn.running_mean == mod.nested_mod.bn.running_mean
    )
    assert not torch.all(
        new_mod.nested_mod.bn.running_var == mod.nested_mod.bn.running_var
    )
    assert new_mod.nested_mod.bn.num_batches_tracked.item() == 0

    loader = AutoWeightsLoader(new_mod)
    loader.load_weights(weight_generator())

    # Ensure the stats are updated
    assert torch.all(
        new_mod.nested_mod.bn.running_mean == mod.nested_mod.bn.running_mean
    )
    assert torch.all(new_mod.nested_mod.bn.running_var == mod.nested_mod.bn.running_var)
    assert new_mod.nested_mod.bn.num_batches_tracked.item() == 1


VOCAB_SIZE = 16
HIDDEN_SIZE = 2


class ModuleWithTiedWeights(torch.nn.Module):
    """Mimics how models tie `lm_head` to the input embeddings."""

    def __init__(self, tie: bool):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.embed_tokens = VocabParallelEmbedding(VOCAB_SIZE, HIDDEN_SIZE)
        self.lm_head = ParallelLMHead(VOCAB_SIZE, HIDDEN_SIZE)
        if tie:
            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)


def make_embedding_weights(value: float) -> torch.Tensor:
    return torch.full((VOCAB_SIZE, HIDDEN_SIZE), value)


@pytest.mark.cpu_test
@pytest.mark.usefixtures("dist_init")
@pytest.mark.parametrize("tie", [True, False])
def test_module_skip_tied_weights(tie: bool):
    """Tied weights must be loaded once, under the first of their names."""
    mod = ModuleWithTiedWeights(tie)

    weights = [
        ("model.embed_tokens.weight", make_embedding_weights(1.0)),
        ("lm_head.weight", make_embedding_weights(2.0)),
    ]
    loaded = AutoWeightsLoader(mod).load_weights(iter(weights))

    if tie:
        assert loaded == {"model.embed_tokens.weight"}
        assert torch.all(mod.lm_head.weight[:VOCAB_SIZE] == 1.0)
    else:
        assert loaded == {"model.embed_tokens.weight", "lm_head.weight"}
        assert torch.all(mod.lm_head.weight[:VOCAB_SIZE] == 2.0)


class ModuleWithSharedParam(torch.nn.Module):
    """Mimics an MoE router shared between the MLP and its fused experts."""

    def __init__(self):
        super().__init__()
        self.experts = torch.nn.Module()
        self.experts.gate = torch.nn.Linear(2, 2, bias=False)
        self.gate = self.experts.gate


@pytest.mark.cpu_test
def test_module_load_shared_params_that_are_not_tied_embeddings():
    """Only tied embeddings are skipped; other shared params must still load."""
    mod = ModuleWithSharedParam()

    weights = [("gate.weight", torch.Tensor([[1, 2], [3, 4]]))]
    loaded = AutoWeightsLoader(mod).load_weights(iter(weights))

    assert loaded == {"gate.weight"}
    assert torch.all(mod.gate.weight == torch.Tensor([[1, 2], [3, 4]]))


class raise_if_cuda_sync:
    def __enter__(self):
        self.previous_debug_mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")

    def __exit__(self, exception_type, exception_value, traceback):
        torch.cuda.set_sync_debug_mode(self.previous_debug_mode)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Skip if not cuda or rocm"
)
def test_merge_multimodal_embeddings_no_sync():
    inputs_embeds = torch.zeros(
        [5, 10], dtype=torch.bfloat16, device=f"{DEVICE_TYPE}:0"
    )
    multimodal_embeddings = [
        torch.ones([3, 10], dtype=torch.bfloat16, device=f"{DEVICE_TYPE}:0")
    ]
    is_multimodal = torch.tensor([True, False, True, True, False], device="cpu")
    with raise_if_cuda_sync():
        _merge_multimodal_embeddings(
            inputs_embeds, multimodal_embeddings, is_multimodal
        )


@pytest.mark.cpu_test
def test_get_rename_mapper_keeps_only_renames():
    """`None` means "do not load", which is meaningless to the consumers of
    this mapper (LoRA name parsing, quantization config layer lists), and
    applying it would silently shrink their lists."""
    mapper = WeightsMapper(
        orig_to_new_regex={re.compile(r"^drop_regex\."): None},
        orig_to_new_substr={"drop_substr": None, "keep_substr": "kept"},
        orig_to_new_stacked={".q_proj": (".qkv_proj", "q")},
        orig_to_new_prefix={"drop_prefix.": None, "keep_prefix.": "kept."},
        orig_to_new_suffix={".drop_suffix": None},
    )
    renames = mapper.get_rename_mapper()

    assert renames.orig_to_new_regex == {}
    assert renames.orig_to_new_substr == {"keep_substr": "kept"}
    assert renames.orig_to_new_stacked == {}
    assert renames.orig_to_new_prefix == {"keep_prefix.": "kept."}
    assert renames.orig_to_new_suffix == {}

    # Names the full mapper drops now survive unchanged.
    for name in ("drop_regex.w", "drop_substr.w", "drop_prefix.w", "w.drop_suffix"):
        assert mapper._map_name(name) is None
        assert renames._map_name(name) == name


def test_weights_mapper_stacks_one_weight_into_several_shards():
    """One checkpoint tensor can feed more than one shard of a stacked
    parameter, and a dropped name stays dropped rather than reappearing as a
    shard of the stacked one."""
    mapper = WeightsMapper(
        orig_to_new_substr={"layers.1.k_proj.": None},
        orig_to_new_stacked={".k_proj.": (".qkv_proj.", ["k", "v"])},
    )
    weight = torch.ones(2)
    weights = [(f"layers.{i}.k_proj.weight", weight) for i in (0, 1)]

    mapped = list(mapper.apply(weights))

    assert [(name, w.shard_id) for name, w in mapped] == [
        ("layers.0.qkv_proj.weight", "k"),
        ("layers.0.qkv_proj.weight", "v"),
    ]
    # Each shard needs its own tensor object, but they alias one allocation.
    assert mapped[0][1] is not mapped[1][1]
    assert mapped[0][1].data_ptr() == mapped[1][1].data_ptr() == weight.data_ptr()


def _double(weights):
    """Stateless recode: double every tensor."""
    for name, tensor in weights:
        yield name, tensor * 2


def _pair_halves(weights):
    """Stateful merge: cat a name's `.first`/`.second` halves on arrival."""
    pending: dict[str, dict[str, torch.Tensor]] = {}
    for name, tensor in weights:
        for half in (".first", ".second"):
            if name.endswith(half):
                base = name[: -len(half)]
                parts = pending.setdefault(base, {})
                parts[half] = tensor
                if len(parts) == 2:
                    del pending[base]
                    yield base, torch.cat([parts[".first"], parts[".second"]])
                break
        else:
            yield name, tensor
    if pending:
        raise ValueError(f"unpaired: {sorted(pending)}")


def test_weights_mapper_transform_runs_before_name_mapping():
    """Transform-emitted names flow through the name mappings, and an N->1
    merge completes however its inputs are ordered."""
    mapper = WeightsMapper(
        orig_to_new_suffix={".w": ".w_renamed"},
        weights_transforms=[_pair_halves],
    )
    first, second = torch.ones(2), torch.zeros(2)
    keep = torch.ones(1)
    weights = [("keep.w", keep), ("e.w.second", second), ("e.w.first", first)]

    mapped = list(mapper.apply(weights))

    assert [name for name, _ in mapped] == ["keep.w_renamed", "e.w_renamed"]
    assert mapped[0][1] is keep
    assert torch.equal(mapped[1][1], torch.cat([first, second]))


def test_weights_mapper_transform_can_recode_values():
    mapper = WeightsMapper(weights_transforms=[_double])

    mapped = list(mapper.apply([("w", torch.ones(2))]))

    assert torch.equal(mapped[0][1], torch.full((2,), 2.0))


def test_weights_mapper_transform_raises_at_iteration_not_at_apply():
    """Incomplete input raises when the stream is exhausted; merely calling
    apply() (or the transform) does nothing yet."""
    mapper = WeightsMapper(weights_transforms=[_pair_halves])
    stream = mapper.apply([("e.w.first", torch.ones(2))])

    with pytest.raises(ValueError, match="unpaired"):
        list(stream)


def test_weights_mapper_transform_state_is_fresh_per_apply():
    """The mapper is shared and long-lived; each apply() must start clean."""
    mapper = WeightsMapper(weights_transforms=[_pair_halves])
    with pytest.raises(ValueError, match="unpaired"):
        list(mapper.apply([("e.w.first", torch.ones(2))]))
    # A leaked pending entry would pair with this stream instead of raising.
    with pytest.raises(ValueError, match="unpaired"):
        list(mapper.apply([("e.w.second", torch.zeros(2))]))

    first, second = torch.ones(2), torch.zeros(2)
    mapped = list(mapper.apply([("e.w.second", second), ("e.w.first", first)]))
    assert torch.equal(mapped[0][1], torch.cat([first, second]))


def test_weights_mapper_or_concatenates_transforms_in_order():
    """Self's transforms run before other's; a mapper without any adds none."""
    seen = []

    def tag(label):
        def rename(weights):
            for name, tensor in weights:
                seen.append((label, name))
                yield f"{name}.{label}", tensor

        return rename

    mapper = WeightsMapper(weights_transforms=[tag("x"), tag("y")]) | WeightsMapper(
        weights_transforms=[tag("z")]
    )
    (mapped,) = list(mapper.apply([("w", torch.ones(1))]))

    assert mapped[0] == "w.x.y.z"
    assert seen == [("x", "w"), ("y", "w.x"), ("z", "w.x.y")]
    assert (WeightsMapper() | WeightsMapper()).weights_transforms == []
    one_side = WeightsMapper() | WeightsMapper(weights_transforms=[_pair_halves])
    assert one_side.weights_transforms == [_pair_halves]


def _double_w(weights):
    """Stateless dispatch by name, the idiomatic inline `endswith` form."""
    for name, tensor in weights:
        if name.endswith(".w"):
            tensor = tensor * 2
        yield name, tensor


def test_weights_mapper_transforms_see_earlier_emitted_names():
    mapper = WeightsMapper(weights_transforms=[_pair_halves, _double_w])

    (mapped,) = list(
        mapper.apply([("e.w.second", torch.zeros(1)), ("e.w.first", torch.ones(1))])
    )

    # The halves merge into "e.w", which the suffix mapping then doubles.
    assert torch.equal(mapped[1], torch.tensor([2.0, 0.0]))


@pytest.mark.parametrize("quant_config", [Fp8Config, QuarkConfig])
@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("h.0.self_attn.k_proj.output_scale", "h.0.self_attn.attn.k_scale"),
        ("h.0.self_attn.to_k.output_scale", "h.0.self_attn.attn.k_scale"),
        ("h.0.self_attn.prob_output_scale", "h.0.self_attn.attn.prob_scale"),
        ("h.0.self_attn.k_proj.k_scale", "h.0.self_attn.attn.k_scale"),
    ],
)
def test_cache_scale_rules_run_before_stacked_rules(quant_config, name, expected):
    """A stacked rule would otherwise rewrite the `.k_proj.` the scale rule needs."""
    model_mapper = WeightsMapper(
        orig_to_new_substr={".to_k.": ".k_proj."},
        orig_to_new_stacked={".k_proj.": (".qkv_proj.", "k")},
    )
    mapper = model_mapper | quant_config.get_cache_scale_mapper()
    scale = torch.tensor(0.5)

    ((mapped_name, mapped_scale),) = mapper.apply([(name, scale)])

    assert mapped_name == expected
    assert mapped_scale is scale
    assert getattr(mapped_scale, "shard_id", None) is None
    assert mapper.map_name("h.0.self_attn.k_proj.weight") == (
        "h.0.self_attn.qkv_proj.weight"
    )


TARGET_VOCAB, DRAFT_VOCAB = 4096, 512


def make_vocab_maps(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """An EAGLE-3 `d2t` (ascending, offsets up to ~3.5k) and its `t2d`."""
    generator = torch.Generator().manual_seed(seed)
    draft_vocab = torch.randperm(TARGET_VOCAB, generator=generator)[:DRAFT_VOCAB]
    draft_vocab = draft_vocab.sort().values
    t2d = torch.zeros(TARGET_VOCAB, dtype=torch.bool)
    t2d[draft_vocab] = True
    return draft_vocab - torch.arange(DRAFT_VOCAB), t2d


def bf16_rounded(d2t: torch.Tensor) -> torch.Tensor:
    """`d2t` as shipped by checkpoints that stored it through bfloat16."""
    return d2t.to(torch.bfloat16).to(torch.int64)


@pytest.fixture
def d2t_caplog(
    caplog_vllm: pytest.LogCaptureFixture, disable_log_dedup
) -> pytest.LogCaptureFixture:
    return caplog_vllm


def load_d2t(
    weights: list[tuple[str, torch.Tensor]], caplog: pytest.LogCaptureFixture
) -> tuple[list[str], torch.Tensor, list[str]]:
    with caplog.at_level("WARNING", logger="vllm"):
        out = list(check_draft_vocab_map(iter(weights)))
    warnings = [r.getMessage() for r in caplog.records if "d2t" in r.message]
    return [name for name, _ in out], dict(out)["d2t"], warnings


def permuted(d2t: torch.Tensor) -> torch.Tensor:
    targets = d2t + torch.arange(DRAFT_VOCAB)
    perm = torch.randperm(DRAFT_VOCAB, generator=torch.Generator().manual_seed(1))
    return targets[perm] - torch.arange(DRAFT_VOCAB)


@pytest.mark.cpu_test
@pytest.mark.parametrize("permute", [False, True])
def test_valid_d2t_is_kept(d2t_caplog, permute):
    """Any valid map, ascending or not, is passed through as is."""
    d2t, t2d = make_vocab_maps()
    if permute:
        d2t = permuted(d2t)

    _, loaded, warnings = load_d2t([("d2t", d2t), ("t2d", t2d)], d2t_caplog)

    assert loaded is d2t
    assert warnings == []


@pytest.mark.cpu_test
@pytest.mark.parametrize("t2d_first", [False, True])
def test_bf16_rounded_d2t_is_rebuilt_from_t2d(d2t_caplog, t2d_first):
    d2t, t2d = make_vocab_maps()
    other = ("fc.weight", torch.ones(2, 2))
    weights = [("t2d", t2d), other, ("d2t", bf16_rounded(d2t))]
    if not t2d_first:
        weights.reverse()

    names, loaded, warnings = load_d2t(weights, d2t_caplog)

    assert names == [name for name, _ in weights if name != "d2t"] + ["d2t"]
    torch.testing.assert_close(loaded, d2t, rtol=0, atol=0)
    assert len(warnings) == 1 and "rebuilt d2t from t2d" in warnings[0]


@pytest.mark.cpu_test
def test_bf16_d2t_and_t2d_are_rebuilt_as_long(d2t_caplog):
    d2t, t2d = make_vocab_maps()
    weights = [("d2t", d2t.to(torch.bfloat16)), ("t2d", t2d.to(torch.bfloat16))]

    _, loaded, _ = load_d2t(weights, d2t_caplog)

    torch.testing.assert_close(loaded, d2t, rtol=0, atol=0)


@pytest.mark.cpu_test
def test_d2t_past_the_target_vocab_is_invalid(d2t_caplog):
    """An entry past the end is invalid even when `t2d` marks the last id."""
    d2t, t2d = make_vocab_maps()
    # Move the last draft id to the last target id, then push it one past it.
    t2d[d2t[-1] + DRAFT_VOCAB - 1] = False
    t2d[-1] = True
    d2t[-1] = TARGET_VOCAB - DRAFT_VOCAB
    past_end = d2t.clone()
    past_end[-1] += 1

    _, loaded, warnings = load_d2t([("d2t", past_end), ("t2d", t2d)], d2t_caplog)

    assert loaded is past_end
    assert len(warnings) == 1 and warnings[0].startswith("1 of 512")


@pytest.mark.cpu_test
@pytest.mark.parametrize("corruption", ["t2d_count", "non_ascending", "shifted_t2d"])
def test_invalid_d2t_is_kept_when_not_rebuildable(d2t_caplog, corruption):
    """Only a `d2t` that is `t2d`'s map rounded to bfloat16 is replaced."""
    d2t, t2d = make_vocab_maps()
    if corruption == "t2d_count":
        d2t = bf16_rounded(d2t)
        t2d[(~t2d).nonzero()[0]] = True
    elif corruption == "non_ascending":
        d2t = permuted(d2t)
        d2t[1] = d2t[0] - 1
    else:  # an exact `d2t` whose `t2d` moved one marked id up by one
        marked = t2d[:-1].nonzero().squeeze(1)
        moved = marked[(~t2d[marked + 1]).nonzero()[-1]]
        t2d[moved], t2d[moved + 1] = False, True

    _, loaded, warnings = load_d2t([("d2t", d2t), ("t2d", t2d)], d2t_caplog)

    assert loaded is d2t
    assert len(warnings) == 1 and "cannot be rebuilt" in warnings[0]


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "kind", [None, "index_array", "two_dim", "empty", "two_dim_d2t"]
)
def test_d2t_without_1d_maps_is_kept(d2t_caplog, kind):
    d2t, t2d = make_vocab_maps()
    rounded = bf16_rounded(d2t)
    if kind == "two_dim_d2t":
        rounded = rounded.unsqueeze(1)
    weights = [("d2t", rounded)]
    if kind is not None:
        t2d = {
            "index_array": t2d.nonzero().squeeze(1),
            "two_dim": t2d.unsqueeze(0),
            "empty": t2d[:0],
        }.get(kind, t2d)
        weights.append(("t2d", t2d))

    _, loaded, warnings = load_d2t(weights, d2t_caplog)

    assert loaded is rounded
    assert warnings == []


@pytest.mark.cpu_test
@pytest.mark.usefixtures("dist_init")
def test_eagle3_load_weights_rebuilds_bf16_rounded_d2t(tmp_path):
    """The Eagle-3 Llama drafter loads the true map from a bf16-rounded `d2t`."""
    from transformers import LlamaConfig

    from vllm.config import (
        ModelConfig,
        ParallelConfig,
        SpeculativeConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.model_executor.models.llama_eagle3 import Eagle3LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=TARGET_VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        architectures=["LlamaForCausalLM"],
    )
    config.save_pretrained(tmp_path / "target")
    config.draft_vocab_size = DRAFT_VOCAB
    config.architectures = ["Eagle3LlamaForCausalLM"]
    config.save_pretrained(tmp_path / "draft")
    model_config = ModelConfig(
        model=str(tmp_path / "target"), skip_tokenizer_init=True, dtype="float32"
    )
    vllm_config = VllmConfig(
        model_config=model_config,
        speculative_config=SpeculativeConfig(
            model=str(tmp_path / "draft"),
            method="eagle3",
            num_speculative_tokens=1,
            target_model_config=model_config,
            target_parallel_config=ParallelConfig(),
        ),
    )
    with set_current_vllm_config(vllm_config):
        model = Eagle3LlamaForCausalLM(vllm_config=vllm_config)
    d2t, t2d = make_vocab_maps()

    model.load_weights([("d2t", bf16_rounded(d2t)), ("t2d", t2d)])

    torch.testing.assert_close(model.draft_id_to_target_id.data, d2t, rtol=0, atol=0)
