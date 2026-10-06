# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import pytest
import torch

from vllm.model_executor.model_loader import checkpoint_weight_patch
from vllm.model_executor.model_loader.checkpoint_weight_patch import (
    CheckpointWeightPatch,
    _validate_sparse_patches,
    load_checkpoint_weight_patches,
)

pytestmark = pytest.mark.cpu_test


class _PackedTPModel(torch.nn.Module):
    """Model that packs the TP rank 1 shards of Q and K into one parameter."""

    def __init__(self):
        super().__init__()
        self.packed_weight = torch.nn.Parameter(torch.full((4,), -1.0))
        self.load_calls: list[list[str]] = []

    def load_weights(self, weights):
        weights = list(weights)
        self.load_calls.append([name for name, _ in weights])
        loaded_names = set()
        for name, loaded_weight in weights:
            if name == "q_proj.weight":
                destination = self.packed_weight.data[:2]
            elif name == "k_proj.weight":
                destination = self.packed_weight.data[2:]
            else:
                raise AssertionError(name)
            # Slice each full checkpoint tensor and load its second half for TP rank 1.
            destination.copy_(loaded_weight.narrow(0, 2, 2))
            loaded_names.add(name)
        return loaded_names


def _make_patch(
    name: str,
    *,
    values: list[float],
    indices: list[int] | None = None,
    shape: tuple[int, ...] = (4,),
    dtype: torch.dtype = torch.float32,
) -> CheckpointWeightPatch:
    return CheckpointWeightPatch(
        name=name,
        shape=shape,
        dtype=dtype,
        values=torch.tensor(values, dtype=dtype),
        indices=None if indices is None else torch.tensor(indices, dtype=torch.int32),
    )


def _q(indices: list[int], values: list[float]) -> CheckpointWeightPatch:
    return _make_patch("q_proj.weight", indices=indices, values=values)


def _k(
    indices: list[int], values: list[float], shape: tuple[int, ...] = (4,)
) -> CheckpointWeightPatch:
    return _make_patch("k_proj.weight", indices=indices, values=values, shape=shape)


@pytest.mark.parametrize("validate_chunk", [1, 1 << 22])  # unsorted, per patch
@pytest.mark.parametrize("max_chunk_bytes", [1, 1 << 20])
@pytest.mark.parametrize(
    ("patches", "validate_unique", "expected"),
    [
        # Valid: indices may restart or repeat across patches, or come out of order.
        (
            [_k([5], [2.0], shape=(8,)), _q([3], [1.0])],
            True,
            [-1.0, 1.0, -1.0, -1.0],
        ),
        ([_q([2], [1.0]), _q([3, 2], [2.0, 3.0])], True, [3.0, 2.0, -1.0, -1.0]),
        ([_q([], []), _k([3], [4.0]), _k([], [])], True, [-1.0, -1.0, -1.0, 4.0]),
        ([_q([2, 2], [7.0, 7.0])], False, [7.0, -1.0, -1.0, -1.0]),
        # Invalid values and indices, in the first or a later patch.
        ([_q([2], [1.0]), _k([2], [float("nan")])], True, None),
        ([_q([-1, 2], [1.0, 2.0]), _k([1], [3.0])], True, None),
        ([_q([2, 4], [1.0, 2.0])], True, None),
        # Out of order, so the ends of a patch say nothing about its range.
        ([_q([3, -1], [1.0, 2.0])], False, None),
        ([_q([4, 3], [1.0, 2.0])], False, None),
        # Each patch has its own limit.
        ([_q([1, 0], [1.0, 2.0]), _k([3], [1.0], shape=(2,))], True, None),
        # Dtypes that cannot be concatenated are still checked.
        (
            [
                _make_patch(
                    "q_proj.weight",
                    indices=[4],
                    values=[1.0],
                    dtype=torch.float8_e4m3fn,
                ),
                _k([2], [1.0]),
            ],
            True,
            None,
        ),
        # Duplicates: unsorted, at the end of a patch, at the start of a later one.
        ([_q([3, 2, 3], [1.0, 2.0, 3.0])], True, None),
        ([_q([1, 2, 2], [1.0, 2.0, 3.0]), _k([3], [1.0])], True, None),
        ([_q([1], [1.0]), _k([2, 2], [1.0, 2.0])], True, None),
    ],
)
def test_sparse_patches_are_validated_before_loading(
    monkeypatch, patches, validate_unique, expected, max_chunk_bytes, validate_chunk
):
    monkeypatch.setattr(checkpoint_weight_patch, "_VALIDATE_CHUNK", validate_chunk)
    model = _PackedTPModel()
    kwargs = {
        "max_chunk_bytes": max_chunk_bytes,
        "validate_unique_indices": validate_unique,
    }

    if expected is None:
        with pytest.raises(ValueError, match="Sparse checkpoint patches contain"):
            load_checkpoint_weight_patches(model, patches, **kwargs)
        assert model.load_calls == []
    else:
        load_checkpoint_weight_patches(model, patches, **kwargs)
        assert model.packed_weight.tolist() == expected


@pytest.mark.parametrize("indices", [[0, 2**31 - 1], [2**31 - 1, 0]])
def test_int32_indices_are_valid_in_tensors_past_the_int32_range(indices):
    # Through the helper, since loading would allocate the whole tensor.
    patch = _make_patch(
        "q_proj.weight", indices=indices, values=[1.0, 2.0], shape=(1 << 31,)
    )
    _validate_sparse_patches([patch], 1 << 20, validate_unique_indices=True)


def test_dense_and_sparse_patches_follow_packed_tp_loader():
    model = _PackedTPModel()

    # Seed the TP-local packed weights through the dense path.
    dense_loaded = load_checkpoint_weight_patches(
        model,
        [
            _make_patch("q_proj.weight", values=[0.0, 1.0, 2.0, 3.0]),
            _make_patch("k_proj.weight", values=[10.0, 11.0, 12.0, 13.0]),
        ],
    )
    assert dense_loaded == {"q_proj.weight", "k_proj.weight"}
    assert torch.equal(model.packed_weight, torch.tensor([2.0, 3.0, 12.0, 13.0]))

    # Sparse indices address the full checkpoint tensor; index 0 is outside this shard.
    model.load_calls.clear()
    original_copy = torch.Tensor.copy_
    sparse_loaded = load_checkpoint_weight_patches(
        model,
        [
            _make_patch(
                "q_proj.weight",
                indices=[0, 3],
                values=[100.0, 30.0],
            ),
            _make_patch("k_proj.weight", indices=[2], values=[20.0]),
            _make_patch("q_proj.weight", indices=[2], values=[22.0]),
        ],
    )

    assert sparse_loaded == {"q_proj.weight", "k_proj.weight"}
    assert model.load_calls == [
        ["q_proj.weight", "k_proj.weight"],
        ["q_proj.weight"],
    ]
    assert torch.equal(model.packed_weight, torch.tensor([22.0, 30.0, 20.0, 13.0]))
    assert torch.Tensor.copy_ is original_copy

    # The empty result tells the helper that the loader intentionally made no write.
    class NoLocalWeightModel(torch.nn.Module):
        """Model that deliberately owns none of the supplied weights."""

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([1.0]))

        def load_weights(self, _weights):
            return set()

    no_local_weight_model = NoLocalWeightModel()
    no_local_weight_loaded = load_checkpoint_weight_patches(
        no_local_weight_model,
        [_make_patch("q_proj.weight", indices=[3], values=[30.0])],
    )
    assert no_local_weight_loaded == set()
    assert torch.equal(no_local_weight_model.weight, torch.tensor([1.0]))


class _MambaConvModel(torch.nn.Module):
    """One TP rank of a GatedDeltaNet-style conv1d weight (Qwen3.5, Qwen3-Next)."""

    KEY_DIM, VALUE_DIM, KERNEL = 4, 8, 3

    def __init__(self, tp_size: int, tp_rank: int):
        from vllm.model_executor.layers.mamba.mamba_mixer2 import (
            mamba_v2_sharded_weight_loader,
        )

        super().__init__()
        conv_dim = 2 * self.KEY_DIM + self.VALUE_DIM
        self.conv_weight = torch.nn.Parameter(
            torch.zeros(conv_dim // tp_size, 1, self.KERNEL), requires_grad=False
        )
        qk = (self.KEY_DIM, 0, False)
        v = (self.VALUE_DIM, 0, False)
        self.conv_weight.weight_loader = mamba_v2_sharded_weight_loader(
            [qk, qk, v], tp_size, tp_rank
        )

    @classmethod
    def checkpoint_shape(cls) -> tuple[int, ...]:
        return (2 * cls.KEY_DIM + cls.VALUE_DIM, 1, cls.KERNEL)

    def load_weights(self, weights):
        for name, loaded_weight in weights:
            assert name == "conv1d.weight"
            self.conv_weight.weight_loader(self.conv_weight, loaded_weight)
        return {"conv_weight"}


@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_sparse_patch_through_mamba_v2_sharded_loader(tp_size):
    shape = _MambaConvModel.checkpoint_shape()
    numel = math.prod(shape)
    v1 = torch.arange(numel, dtype=torch.float32)
    v2 = v1.clone()
    changed = torch.tensor([0, 5, numel - 1])
    v2[changed] = -v2[changed] - 1

    for tp_rank in range(tp_size):
        sparse_model = _MambaConvModel(tp_size, tp_rank)
        dense_model = _MambaConvModel(tp_size, tp_rank)
        dense = lambda values: CheckpointWeightPatch(  # noqa: E731
            "conv1d.weight", shape, torch.float32, values
        )
        load_checkpoint_weight_patches(sparse_model, [dense(v1)])
        load_checkpoint_weight_patches(dense_model, [dense(v2)])

        load_checkpoint_weight_patches(
            sparse_model,
            [
                CheckpointWeightPatch(
                    "conv1d.weight",
                    shape,
                    torch.float32,
                    v2[changed],
                    changed.to(torch.int32),
                )
            ],
        )
        assert not torch.isnan(sparse_model.conv_weight).any()
        assert torch.equal(sparse_model.conv_weight, dense_model.conv_weight)


class _TransformedLoaderModel(torch.nn.Module):
    """One TP rank of a row-sharded f32 parameter whose loader transforms the weight."""

    ROWS = 8

    def __init__(self, fn, tp_rank: int):
        from vllm.model_executor.model_loader.weight_utils import (
            transformed_weight_loader,
        )

        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(self.ROWS, 2), requires_grad=False)

        def shard_loader(param, loaded_weight):
            param.data.copy_(loaded_weight.narrow(0, tp_rank * self.ROWS, self.ROWS))

        self.w.weight_loader = transformed_weight_loader(shard_loader, fn)

    def load_weights(self, weights):
        for name, loaded_weight in weights:
            assert name == "w"
            self.w.weight_loader(self.w, loaded_weight)
        return {"w"}


def _mamba2_a(x):
    return -torch.exp(x.float())


@pytest.mark.parametrize("tp_size", [1, 2])
def test_sparse_patch_through_transformed_loader(tp_size):
    rows = _TransformedLoaderModel.ROWS
    shape = (rows * tp_size, 2)
    numel = math.prod(shape)
    v1 = torch.arange(numel, dtype=torch.float32).view(shape) / numel
    v2 = v1.clone()
    changed = torch.tensor([1, 6, numel - 1])
    v2.view(-1)[changed] = -v2.view(-1)[changed] - 1

    def dense(values):
        return CheckpointWeightPatch("w", shape, torch.float32, values.flatten())

    for tp_rank in range(tp_size):
        sparse_model = _TransformedLoaderModel(_mamba2_a, tp_rank)
        dense_model = _TransformedLoaderModel(_mamba2_a, tp_rank)
        load_checkpoint_weight_patches(sparse_model, [dense(v1)])
        load_checkpoint_weight_patches(dense_model, [dense(v2)])

        load_checkpoint_weight_patches(
            sparse_model,
            [
                CheckpointWeightPatch(
                    "w",
                    shape,
                    torch.float32,
                    v2.view(-1)[changed],
                    changed.to(torch.int32),
                )
            ],
        )
        assert torch.equal(sparse_model.w, dense_model.w)


def test_transformed_loader_runs_in_param_dtype():
    """A bf16 checkpoint into an f32 param matches load-then-transform bytes."""
    values = torch.linspace(-3, 3, 16, dtype=torch.bfloat16).view(8, 2) / 7
    model = _TransformedLoaderModel(lambda x: x + 1.0, tp_rank=0)
    load_checkpoint_weight_patches(
        model, [CheckpointWeightPatch("w", (8, 2), torch.bfloat16, values.flatten())]
    )
    assert torch.equal(model.w, values.float() + 1.0)


def test_transformed_loader_rejects_fn_that_drops_nan():
    from vllm.model_executor.model_loader.weight_utils import (
        default_weight_loader,
        transformed_weight_loader,
    )

    with pytest.raises(ValueError, match="keep NaN"):
        transformed_weight_loader(default_weight_loader, torch.nan_to_num)


def _tied_embedding_model(vocab: int, hidden: int, *, dtype: torch.dtype):
    from types import SimpleNamespace

    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )
    from vllm.model_executor.models.utils import AutoWeightsLoader

    class Inner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = VocabParallelEmbedding(
                vocab, hidden, params_dtype=dtype
            )

    class TiedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Inner()
            self.lm_head = ParallelLMHead(vocab, hidden, params_dtype=dtype)
            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)

        def load_weights(self, weights):
            return AutoWeightsLoader(self).load_weights(weights)

    return TiedModel, SimpleNamespace(rank_in_group=0, world_size=1), parallel_state


def test_tied_embedding_patches_survive_default_chunking(monkeypatch):
    """Regression for #60151: tied alias + canonical must not fail when
    chunking splits them across load_weights calls."""
    vocab, hidden = 2048, 1024
    TiedModel, tp, parallel_state = _tied_embedding_model(
        vocab, hidden, dtype=torch.bfloat16
    )
    monkeypatch.setattr(parallel_state, "_TP", tp)

    def make_patches():
        numel = vocab * hidden
        indices = torch.arange(0, numel, 17)
        values = torch.ones(indices.numel(), dtype=torch.bfloat16)
        return [
            CheckpointWeightPatch(
                name,
                (vocab, hidden),
                torch.bfloat16,
                values.clone(),
                indices.clone(),
            )
            for name in ("lm_head.weight", "model.embed_tokens.weight")
        ]

    model = TiedModel().requires_grad_(False)
    load_checkpoint_weight_patches(model, make_patches(), max_chunk_bytes=4 << 30)

    model = TiedModel().requires_grad_(False)
    loaded = load_checkpoint_weight_patches(
        model, make_patches(), max_chunk_bytes=1 << 20
    )
    assert "model.embed_tokens.weight" in loaded
    assert torch.count_nonzero(model.model.embed_tokens.weight) > 0


def test_tied_alias_only_patch_loads_under_canonical_name(monkeypatch):
    vocab, hidden = 128, 32
    TiedModel, tp, parallel_state = _tied_embedding_model(
        vocab, hidden, dtype=torch.float32
    )
    monkeypatch.setattr(parallel_state, "_TP", tp)

    indices = torch.tensor([0, 1, 2], dtype=torch.int64)
    values = torch.tensor([3.0, 4.0, 5.0])
    model = TiedModel().requires_grad_(False)
    loaded = load_checkpoint_weight_patches(
        model,
        [
            CheckpointWeightPatch(
                "lm_head.weight",
                (vocab, hidden),
                torch.float32,
                values,
                indices,
            )
        ],
    )
    assert loaded == {"model.embed_tokens.weight"}
    flat = model.model.embed_tokens.weight.detach().flatten()
    assert flat[0].item() == 3.0
    assert flat[1].item() == 4.0
    assert flat[2].item() == 5.0
