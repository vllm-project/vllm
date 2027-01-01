# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import fnmatch
import multiprocessing as mp
import os
import shutil
import sys
import types
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
from safetensors.torch import save_file

from vllm import LLM, SamplingParams
from vllm.config import LoadConfig
from vllm.model_executor.model_loader import (
    FastSafetensorsShardedStateLoader,
    ShardedStateLoader,
    get_model_loader,
)
from vllm.platforms import current_platform
from vllm.transformers_utils.repo_utils import hf_api

prompts = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]

# Create a sampling params object.
sampling_params = SamplingParams(
    temperature=0,
    max_tokens=256,
    ignore_eos=True,
)


def test_filter_subtensors():
    state_dict = {
        "a": torch.empty(2),
        "b": torch.empty((2, 4)),
        "c": torch.empty((2, 4, 8)),
    }
    state_dict.update(
        {
            "x": state_dict["b"],
            "y": state_dict["c"][1, 2, :],
            "z": state_dict["c"][1, :, 4],
        }
    )
    filtered_state_dict = ShardedStateLoader._filter_subtensors(state_dict)
    assert tuple(filtered_state_dict.keys()) == ("a", "b", "c")
    for key, tensor in filtered_state_dict.items():
        # NOTE: don't use `equal` here, as the tensor might contain NaNs
        assert tensor is state_dict[key]


def _row_stride_padded(rows: int, cols: int, pad: int) -> torch.Tensor:
    """A view whose row stride exceeds its width, as ROCm weight padding makes."""
    return torch.nn.functional.pad(torch.randn(rows, cols), (0, pad))[..., :-pad]


def test_filter_subtensors_row_stride_padded():
    padded = _row_stride_padded(4, 8, 2)
    assert not padded.is_contiguous()
    filtered_state_dict = ShardedStateLoader._filter_subtensors({"w": padded})
    assert filtered_state_dict["w"] is padded


def test_save_model_row_stride_padded(monkeypatch, tmp_path):
    from safetensors.torch import load_file

    _mock_pp_group(monkeypatch, 1)
    model = torch.nn.Linear(8, 4, bias=False)
    model.weight.data = _row_stride_padded(4, 8, 2)

    ShardedStateLoader.save_model(model, str(tmp_path))

    saved = load_file(tmp_path / "model-rank-0-part-0.safetensors")
    torch.testing.assert_close(saved["weight"], model.weight.data, rtol=0, atol=0)


def _mock_pp_group(
    monkeypatch: pytest.MonkeyPatch,
    world_size: int,
    *,
    pp_rank: int = 0,
    tp_rank: int = 0,
    tp_world_size: int = 1,
) -> None:
    """Stub the parallel-state accessors used by the sharded state loader."""
    monkeypatch.setattr(
        "vllm.distributed.get_pp_group",
        lambda: SimpleNamespace(world_size=world_size, rank_in_group=pp_rank),
    )
    monkeypatch.setattr(
        "vllm.distributed.get_tp_group",
        lambda: SimpleNamespace(world_size=tp_world_size, rank_in_group=tp_rank),
    )
    monkeypatch.setattr(
        "vllm.distributed.get_tensor_model_parallel_rank",
        lambda: tp_rank,
    )
    monkeypatch.setattr(
        "vllm.distributed.get_pipeline_model_parallel_rank",
        lambda: pp_rank,
    )


@pytest.mark.parametrize(
    "model,model_weights,repo_id",
    [("org/model", None, "org/model"), ("local/dir", "org/weights", "org/weights")],
)
def test_load_weights_resolves_hf_repo_id(
    monkeypatch, tmp_path, model, model_weights, repo_id
):
    """HF repo IDs are downloaded with the requested revision before loading."""
    _mock_pp_group(monkeypatch, 1)
    weights = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    save_file({"weight": weights}, tmp_path / "model-rank-0-part-0.safetensors")
    download = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.sharded_state_loader.download_weights_from_hf",
        download,
    )
    load_config = LoadConfig(
        load_format="sharded_state",
        download_dir=str(tmp_path / "cache"),
        ignore_patterns=["unused/*"],
    )
    model_config = SimpleNamespace(
        model=model, model_weights=model_weights, revision="checkpoint-revision"
    )
    linear = torch.nn.Linear(2, 2, bias=False)

    ShardedStateLoader(load_config).load_weights(linear, model_config)

    torch.testing.assert_close(linear.weight, weights)
    download.assert_called_once_with(
        repo_id,
        load_config.download_dir,
        ["*.safetensors"],
        "checkpoint-revision",
        ignore_patterns=load_config.ignore_patterns,
    )


@pytest.mark.parametrize(
    "world_size,expected",
    [
        (1, ShardedStateLoader.TP_ONLY_PATTERN),
        (2, ShardedStateLoader.PP_AND_TP_PATTERN),
    ],
)
def test_get_default_pattern(monkeypatch, world_size, expected):
    """The default pattern is chosen from the pipeline parallel group size."""
    _mock_pp_group(monkeypatch, world_size)
    assert ShardedStateLoader._get_default_pattern() == expected


def test_render_default_pattern_default_tp(monkeypatch):
    """Without a custom pattern and PP=1, legacy TP-only names are rendered."""
    _mock_pp_group(monkeypatch, 1)
    assert (
        ShardedStateLoader._render_default_pattern(part=0)
        == "model-rank-0-part-0.safetensors"
    )


def test_render_default_pattern_default_pp(monkeypatch):
    """Without a custom pattern and PP>1, pp/tp-aware names are rendered."""
    _mock_pp_group(monkeypatch, 2)
    assert (
        ShardedStateLoader._render_default_pattern(part=0)
        == "model-pp-0-tp-0-part-0.safetensors"
    )


def test_render_default_pattern_custom_tp_only(monkeypatch):
    """A custom TP-only pattern is honored when pipeline parallelism is off."""
    _mock_pp_group(monkeypatch, 1)
    assert (
        ShardedStateLoader._render_default_pattern(
            ShardedStateLoader.TP_ONLY_PATTERN, part=0
        )
        == "model-rank-0-part-0.safetensors"
    )


def test_render_default_pattern_tp_only_with_pp_fails(monkeypatch):
    """TP-only filenames would collide across pipeline stages; fail fast."""
    _mock_pp_group(monkeypatch, 2)
    with pytest.raises(ValueError, match="does not embed the pipeline parallel"):
        ShardedStateLoader._render_default_pattern(
            ShardedStateLoader.TP_ONLY_PATTERN, part=0
        )


def test_render_default_pattern_pp_pattern_without_pp_fails(monkeypatch):
    """A pp/tp-aware pattern cannot be rendered when pipeline parallelism is off."""
    _mock_pp_group(monkeypatch, 1)
    with pytest.raises(ValueError, match="requires pipeline parallelism"):
        ShardedStateLoader._render_default_pattern(
            ShardedStateLoader.PP_AND_TP_PATTERN, part=0
        )


def test_render_default_pattern_custom_pp(monkeypatch):
    """A custom pp/tp-aware pattern is honored when pipeline parallelism is on."""
    _mock_pp_group(monkeypatch, 2)
    assert (
        ShardedStateLoader._render_default_pattern(
            ShardedStateLoader.PP_AND_TP_PATTERN, part=0
        )
        == "model-pp-0-tp-0-part-0.safetensors"
    )


@pytest.mark.parametrize(
    "pattern,match",
    [
        # tp field present but pp field missing: pipeline stages with the
        # same tp rank would write the same file.
        (
            "model-tp-{tp_rank}-part-{part}.safetensors",
            "does not embed the pipeline parallel",
        ),
        # pp field present but tp field missing: TP workers would overwrite
        # each other's shards.
        (
            "model-pp-{pp_rank}-part-{part}.safetensors",
            "does not embed the tensor parallel",
        ),
    ],
)
def test_render_default_pattern_incomplete_custom_patterns_fail(
    monkeypatch, pattern, match
):
    """A custom pattern must distinguish every active rank (pp and tp)."""
    _mock_pp_group(monkeypatch, 2, pp_rank=1, tp_rank=0, tp_world_size=2)
    with pytest.raises(ValueError, match=match):
        ShardedStateLoader._render_default_pattern(pattern, part=0)


def test_render_default_pattern_no_rank_field_with_tp_fails(monkeypatch):
    """Without any rank field, TP workers would collide even when PP is off."""
    _mock_pp_group(monkeypatch, 1, tp_world_size=2)
    with pytest.raises(ValueError, match="does not embed the tensor parallel"):
        ShardedStateLoader._render_default_pattern(
            "model-part-{part}.safetensors", part=0
        )


def test_render_default_pattern_custom_pp_tp1_allows_pp_only(monkeypatch):
    """With TP=1 a pp-only custom pattern is safe and must be accepted."""
    _mock_pp_group(monkeypatch, 2, pp_rank=1, tp_world_size=1)
    assert (
        ShardedStateLoader._render_default_pattern(
            "model-pp-{pp_rank}-part-{part}.safetensors", part=0
        )
        == "model-pp-1-part-0.safetensors"
    )


@pytest.mark.parametrize(
    "pattern,match",
    [
        # {{pp_rank}} renders as literal text: both stages would write the
        # same file, so it must not count as a pp field.
        (
            "model-{{pp_rank}}-tp-{tp_rank}-part-{part}.safetensors",
            "does not embed the pipeline parallel",
        ),
        # Same for an escaped tp field: TP workers would overwrite each
        # other's shards.
        (
            "model-pp-{pp_rank}-tp-{{tp_rank}}-part-{part}.safetensors",
            "does not embed the tensor parallel",
        ),
    ],
)
def test_render_default_pattern_escaped_field_not_rank_field(
    monkeypatch, pattern, match
):
    """Escaped braces are literal text and cannot pose as rank fields."""
    _mock_pp_group(monkeypatch, 2, pp_rank=1, tp_rank=0, tp_world_size=2)
    with pytest.raises(ValueError, match=match):
        ShardedStateLoader._render_default_pattern(pattern, part=0)


@pytest.mark.parametrize(
    "pattern,world_size,tp_world_size,pp_rank,tp_rank,expected",
    [
        # Mixed tp alias works when pipeline parallelism is on.
        (
            "model-pp-{pp_rank}-rank-{rank}-part-{part}.safetensors",
            2,
            2,
            1,
            0,
            "model-pp-1-rank-0-part-0.safetensors",
        ),
        # tp_rank alias works for TP-only checkpoints too.
        (
            "model-tp-{tp_rank}-part-{part}.safetensors",
            1,
            2,
            0,
            3,
            "model-tp-3-part-0.safetensors",
        ),
    ],
)
def test_render_default_pattern_tp_aliases_accepted(
    monkeypatch, pattern, world_size, tp_world_size, pp_rank, tp_rank, expected
):
    """Both tp aliases are supplied at render time, so either works."""
    _mock_pp_group(
        monkeypatch,
        world_size,
        pp_rank=pp_rank,
        tp_rank=tp_rank,
        tp_world_size=tp_world_size,
    )
    assert ShardedStateLoader._render_default_pattern(pattern, part=0) == expected


def test_render_default_pattern_unsupported_field_fails(monkeypatch):
    """Unknown placeholders are rejected instead of KeyError-ing later."""
    _mock_pp_group(monkeypatch, 2, pp_rank=1, tp_world_size=2)
    with pytest.raises(ValueError, match="unsupported placeholder"):
        ShardedStateLoader._render_default_pattern(
            "model-{pp_rank}-{tp_rank}-{epoch}-part-{part}.safetensors", part=0
        )


@pytest.mark.parametrize(
    "pp_rank,tp_rank,expected",
    [
        (0, 0, "model-pp-0-tp-0-part-0.safetensors"),
        (1, 2, "model-pp-1-tp-2-part-0.safetensors"),
        (3, 5, "model-pp-3-tp-5-part-0.safetensors"),
    ],
)
def test_render_default_pattern_non_zero_ranks(monkeypatch, pp_rank, tp_rank, expected):
    """The rendered filename must embed the actual pp/tp ranks, not zeros."""
    _mock_pp_group(monkeypatch, 2, pp_rank=pp_rank, tp_rank=tp_rank)
    assert (
        ShardedStateLoader._render_default_pattern(
            ShardedStateLoader.PP_AND_TP_PATTERN, part=0
        )
        == expected
    )


def test_render_default_pattern_part_wildcard(monkeypatch):
    """The glob wildcard '*' passes through as the part token for file lookup."""
    _mock_pp_group(monkeypatch, 1, tp_rank=4)
    assert (
        ShardedStateLoader._render_default_pattern(part="*")
        == "model-rank-4-part-*.safetensors"
    )


def test_save_model_pp_aware_filenames(monkeypatch, tmp_path):
    """save_model writes pp/tp-aware filenames for pipeline-parallel models."""
    _mock_pp_group(monkeypatch, 2, pp_rank=1, tp_rank=2)

    saved: list[str] = []

    def _capture(tensors, path, **kwargs):
        saved.append(os.path.basename(path))

    monkeypatch.setattr("safetensors.torch.save_file", _capture)

    model = SimpleNamespace(
        state_dict=lambda: {"w": torch.zeros(4, dtype=torch.float32)}
    )
    ShardedStateLoader.save_model(model, str(tmp_path))
    assert saved == ["model-pp-1-tp-2-part-0.safetensors"]


def test_save_model_part_split(monkeypatch, tmp_path):
    """save_model rolls over to a new part when max_size is exceeded."""
    _mock_pp_group(monkeypatch, 1, tp_rank=0)

    saved: list[str] = []

    def _capture(tensors, path, **kwargs):
        saved.append(os.path.basename(path))

    monkeypatch.setattr("safetensors.torch.save_file", _capture)

    # Two float32[4] tensors (16 B each); max_size=20 fits one but not two.
    model = SimpleNamespace(
        state_dict=lambda: {
            "a": torch.zeros(4, dtype=torch.float32),
            "b": torch.zeros(4, dtype=torch.float32),
        }
    )
    ShardedStateLoader.save_model(model, str(tmp_path), max_size=20)
    assert saved == [
        "model-rank-0-part-0.safetensors",
        "model-rank-0-part-1.safetensors",
    ]


def test_save_model_rejects_bad_pattern_before_overwrite(monkeypatch, tmp_path):
    """An unsafe pattern is rejected before any shard file is written."""
    _mock_pp_group(monkeypatch, 2, pp_rank=1, tp_rank=0, tp_world_size=2)

    # With the escaped pp field this pattern renders both stages to the
    # same literal name; the validation must fire before any write.
    colliding = tmp_path / "model-{pp_rank}-tp-0-part-0.safetensors"
    colliding.write_bytes(b"existing shard")
    before = sorted(p.name for p in tmp_path.iterdir())

    model = SimpleNamespace(
        state_dict=lambda: {"w": torch.zeros(4, dtype=torch.float32)}
    )
    with pytest.raises(ValueError, match="does not embed the pipeline parallel"):
        ShardedStateLoader.save_model(
            model,
            str(tmp_path),
            pattern="model-{{pp_rank}}-tp-{tp_rank}-part-{part}.safetensors",
        )

    # The pre-existing shard is untouched and nothing new was written.
    assert colliding.read_bytes() == b"existing shard"
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def _fastsafetensors_module(loader_factory):
    module: Any = types.ModuleType("fastsafetensors")
    module.SafeTensorsFileLoader = loader_factory
    module.SingleGroup = MagicMock(return_value=object())
    return module


def test_fastsafetensors_sharded_loader_routes_and_validates_config():
    loader = get_model_loader(
        LoadConfig(
            load_format="fastsafetensors_sharded",
            model_loader_extra_config={
                "pattern": "rank-{rank}-{part}.safetensors",
                "nogds": True,
                "bbuf_size_kb": 4096,
                "max_threads": 4,
                "max_copy_block_size": 1024,
                "debug_log": True,
            },
        )
    )
    assert isinstance(loader, FastSafetensorsShardedStateLoader)
    assert loader.pattern == "rank-{rank}-{part}.safetensors"
    assert loader.nogds is True
    assert loader.bbuf_size_kb == 4096
    assert loader.max_threads == 4
    assert loader.max_copy_block_size == 1024
    assert loader.debug_log is True

    with pytest.raises(ValueError, match="nogds must be a boolean or null"):
        FastSafetensorsShardedStateLoader(
            LoadConfig(
                load_format="fastsafetensors_sharded",
                model_loader_extra_config={"nogds": "true"},
            )
        )


def test_fastsafetensors_sharded_loads_all_rank_files_together():
    loader = FastSafetensorsShardedStateLoader(
        LoadConfig(
            load_format="fastsafetensors_sharded",
            model_loader_extra_config={"nogds": True},
        )
    )
    file_buffer = MagicMock()
    file_buffer.key_to_rank_lidx = {"weight": None}
    file_buffer.get_tensor.return_value = torch.ones(1)
    fast_loader = MagicMock()
    fast_loader.copy_files_to_device.return_value = file_buffer
    module = _fastsafetensors_module(MagicMock(return_value=fast_loader))
    stream = MagicMock()

    with (
        patch.dict(sys.modules, {"fastsafetensors": module}),
        patch.object(current_platform, "is_cuda_alike", return_value=True),
        patch.object(current_platform, "current_device", return_value=0),
        patch("torch.accelerator.synchronize") as synchronize,
        patch("torch.accelerator.current_stream", return_value=stream),
    ):
        tensors = list(loader.iterate_over_files(["part-1", "part-0"]))

    assert tensors[0][0] == "weight"
    fast_loader.add_filenames.assert_called_once_with({0: ["part-0", "part-1"]})
    fast_loader.copy_files_to_device.assert_called_once_with(
        max_copy_block_size=loader.max_copy_block_size
    )
    synchronize.assert_called_once_with(torch.device("cuda:0"))
    stream.synchronize.assert_called_once()
    file_buffer.close.assert_called_once()
    fast_loader.close.assert_called_once()


def test_fastsafetensors_sharded_retries_gds_failure_before_copy():
    loader = FastSafetensorsShardedStateLoader(
        LoadConfig(load_format="fastsafetensors_sharded")
    )
    file_buffer = MagicMock()
    file_buffer.key_to_rank_lidx = {"weight": None}
    file_buffer.get_tensor.return_value = torch.ones(1)
    loaders = [MagicMock(), MagicMock()]
    loaders[0].copy_files_to_device.side_effect = RuntimeError(
        "cuFile GDS initialization failed"
    )
    loaders[1].copy_files_to_device.return_value = file_buffer
    loader_factory = MagicMock(side_effect=loaders)
    module = _fastsafetensors_module(loader_factory)

    with (
        patch.dict(sys.modules, {"fastsafetensors": module}),
        patch.object(current_platform, "is_cuda_alike", return_value=True),
        patch.object(current_platform, "current_device", return_value=0),
        patch("torch.accelerator.synchronize"),
        patch("torch.accelerator.current_stream", return_value=MagicMock()),
    ):
        tensors = list(loader.iterate_over_files(["part-0"]))

    assert tensors[0][0] == "weight"
    assert loader.nogds is True
    assert [call.kwargs["nogds"] for call in loader_factory.call_args_list] == [
        False,
        True,
    ]
    for fast_loader in loaders:
        fast_loader.close.assert_called_once()


@pytest.fixture(scope="module")
def llama_3p2_1b_files():
    input_dir = hf_api().snapshot_download(
        "meta-llama/Llama-3.2-1B-Instruct", ignore_patterns=["*.bin*", "original/*"]
    )

    yield input_dir


def _run_writer(input_dir, output_dir, weights_patterns, **kwargs):
    llm_sharded_writer = LLM(model=input_dir, **kwargs)

    # Dump worker states to output directory
    llm_sharded_writer.llm_engine.engine_core.save_sharded_state(path=output_dir)

    # Copy metadata files to output directory
    for file in os.listdir(input_dir):
        if os.path.isdir(os.path.join(input_dir, file)):
            shutil.copytree(
                os.path.join(input_dir, file), os.path.join(output_dir, file)
            )
        elif not any(fnmatch.fnmatch(file, ext) for ext in weights_patterns):
            shutil.copy(os.path.join(input_dir, file), output_dir)


def _run_generate(input_dir, queue: mp.Queue, **kwargs):
    llm = LLM(model=input_dir, **kwargs)
    gen = llm.generate(prompts, sampling_params)
    queue.put([g.outputs[0].__dict__ for g in gen])
    queue.close()
    queue.join_thread()


@pytest.mark.parametrize("enable_lora", [False, True])
@pytest.mark.parametrize("tp_size", [1, 2])
def test_sharded_state_loader(
    enable_lora, tp_size, num_gpus_available, llama_3p2_1b_files
):
    if num_gpus_available < tp_size:
        pytest.skip(f"Not enough GPUs for tensor parallelism {tp_size}")

    weights_patterns = ("*.safetensors",)
    gpu_memory_utilization = 0.8
    input_dir = llama_3p2_1b_files
    ctx = mp.get_context("spawn")

    # Keep batching deterministic: this test compares exact greedy outputs
    # across separate engine processes, whose schedulers may otherwise form
    # different batches depending on prompt-processing timing.
    platform_args = {"max_num_seqs": 1}

    # Run in separate processes for memory & CUDA isolation
    with TemporaryDirectory() as output_dir:
        p = ctx.Process(
            target=_run_writer,
            args=(input_dir, output_dir, weights_patterns),
            kwargs=dict(
                tensor_parallel_size=tp_size,
                gpu_memory_utilization=gpu_memory_utilization,
                enforce_eager=True,
                **platform_args,
            ),
        )
        p.start()
        p.join()

        queue = ctx.Queue()

        p = ctx.Process(
            target=_run_generate,
            args=(input_dir, queue),
            kwargs=dict(
                enable_lora=enable_lora,
                gpu_memory_utilization=gpu_memory_utilization,
                tensor_parallel_size=tp_size,
                **platform_args,
            ),
        )
        p.start()
        # Call queue.get() before p.join() to prevent deadlock:
        # If p.join() is called before queue.get() and the queue is full,
        # the child process may block while writing to the queue and never
        # terminate, causing the parent to wait indefinitely on p.join().
        # See: https://github.com/vllm-project/vllm/pull/22371#discussion_r2257773814
        out_before = queue.get()
        p.join()
        queue.close()
        queue.join_thread()

        queue = ctx.Queue()

        p = ctx.Process(
            target=_run_generate,
            args=(output_dir, queue),
            kwargs=dict(
                enable_lora=enable_lora,
                gpu_memory_utilization=gpu_memory_utilization,
                tensor_parallel_size=tp_size,
                load_format="sharded_state",
                **platform_args,
            ),
        )
        p.start()
        # Call queue.get() before p.join() to prevent deadlock:
        # If p.join() is called before queue.get() and the queue is full,
        # the child process may block while writing to the queue and never
        # terminate, causing the parent to wait indefinitely on p.join().
        # See: https://github.com/vllm-project/vllm/pull/22371#discussion_r2257773814
        out_after = queue.get()
        p.join()
        queue.close()
        queue.join_thread()

        assert out_before == out_after


def _run_sharded_state_round_trip(
    input_dir: str,
    *,
    tp_size: int,
    pp_size: int,
    num_gpus_available: int,
) -> None:
    """Save a TP/PP sharded checkpoint, reload it, and compare outputs.

    Args:
        input_dir: directory containing the original (un-sharded) model.
        tp_size: tensor parallel size used for both save and load.
        pp_size: pipeline parallel size used for both save and load.
        num_gpus_available: number of GPUs on the current machine.

    """
    if num_gpus_available < tp_size * pp_size:
        pytest.skip(f"Not enough GPUs for TP={tp_size}, PP={pp_size}")

    weights_patterns = ("*.safetensors",)
    gpu_memory_utilization = 0.8
    ctx = mp.get_context("spawn")

    # Keep batching deterministic: this test compares exact greedy outputs
    # across separate engine processes, whose schedulers may otherwise form
    # different batches depending on prompt-processing timing.
    platform_args = {"max_num_seqs": 1}
    parallel_args = dict(
        tensor_parallel_size=tp_size,
        pipeline_parallel_size=pp_size,
    )

    with TemporaryDirectory() as output_dir:
        p = ctx.Process(
            target=_run_writer,
            args=(input_dir, output_dir, weights_patterns),
            kwargs=dict(
                **parallel_args,
                gpu_memory_utilization=gpu_memory_utilization,
                enforce_eager=True,
                **platform_args,
            ),
        )
        p.start()
        p.join()
        assert p.exitcode == 0, f"writer process failed with exit code {p.exitcode}"

        if pp_size > 1:
            # PP checkpoints must use the pp/tp-aware naming scheme so that
            # different pipeline stages write distinct files.
            sharded_files = [
                f for f in os.listdir(output_dir) if f.endswith(".safetensors")
            ]
            assert sharded_files, "no sharded checkpoint files were written"
            assert any(
                fnmatch.fnmatch(f, "model-pp-*-tp-*-part-*.safetensors")
                for f in sharded_files
            ), f"expected PP-aware filenames, got {sharded_files}"

        queue = ctx.Queue()
        p = ctx.Process(
            target=_run_generate,
            args=(input_dir, queue),
            kwargs=dict(
                enable_lora=False,
                gpu_memory_utilization=gpu_memory_utilization,
                **parallel_args,
                **platform_args,
            ),
        )
        p.start()
        # Call queue.get() before p.join() to prevent deadlock:
        # If p.join() is called before queue.get() and the queue is full,
        # the child process may block while writing to the queue and never
        # terminate, causing the parent to wait indefinitely on p.join().
        # See: https://github.com/vllm-project/vllm/pull/22371#discussion_r2257773814
        out_before = queue.get()
        p.join()
        assert p.exitcode == 0, f"generate process failed with exit code {p.exitcode}"
        queue.close()
        queue.join_thread()

        queue = ctx.Queue()
        p = ctx.Process(
            target=_run_generate,
            args=(output_dir, queue),
            kwargs=dict(
                enable_lora=False,
                gpu_memory_utilization=gpu_memory_utilization,
                load_format="sharded_state",
                **parallel_args,
                **platform_args,
            ),
        )
        p.start()
        out_after = queue.get()
        p.join()
        assert p.exitcode == 0, f"generate process failed with exit code {p.exitcode}"
        queue.close()
        queue.join_thread()

        assert out_before == out_after


def test_sharded_state_loader_pp(num_gpus_available, llama_3p2_1b_files):
    """Round-trip sharded state save/load with pipeline parallelism (PP=2)."""
    _run_sharded_state_round_trip(
        llama_3p2_1b_files,
        tp_size=1,
        pp_size=2,
        num_gpus_available=num_gpus_available,
    )


def test_sharded_state_loader_pp_tp(num_gpus_available, llama_3p2_1b_files):
    """Round-trip sharded state save/load with pipeline + tensor parallelism
    (PP=2, TP=2)."""
    _run_sharded_state_round_trip(
        llama_3p2_1b_files,
        tp_size=2,
        pp_size=2,
        num_gpus_available=num_gpus_available,
    )
