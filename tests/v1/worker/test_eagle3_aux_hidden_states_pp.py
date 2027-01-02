# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import time
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3_5TextConfig

from vllm.config import (
    CompilationConfig,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import parallel_state
from vllm.model_executor.models import interfaces
from vllm.model_executor.models.interfaces import EagleModelMixin
from vllm.model_executor.models.mimo import MiMoModel
from vllm.models.minimax_m3.nvidia import model as minimax_m3
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.gpu.pp_utils import PPHandler
from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.eagle.config import Eagle3SpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    verify_supports_aux_hidden_states_over_pp,
)
from vllm.v1.worker.gpu.spec_decode.extract_hidden_states_config import (
    ExtractHiddenStatesSpeculatorConfig,
)
from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig


def _check_qwen3_5_aux_layout(rank, model_path, taps, implementation):
    from vllm.model_executor.models import qwen3_5
    from vllm.models.qwen3_5.nvidia import model as nvidia_qwen3_5

    model_cls = (
        nvidia_qwen3_5.Qwen3_5ForCausalLM
        if implementation == "nvidia"
        else qwen3_5.Qwen3_5ForCausalLM
    )
    config = VllmConfig(
        model_config=ModelConfig(
            model=model_path,
            skip_tokenizer_init=True,
            dtype="float32",
            max_model_len=32,
            enforce_eager=True,
        ),
        device_config=DeviceConfig(device="cpu"),
        parallel_config=ParallelConfig(
            pipeline_parallel_size=2, distributed_executor_backend="mp"
        ),
        compilation_config=CompilationConfig(mode=0),
    )
    try:
        with set_current_vllm_config(config):
            parallel_state.init_distributed_environment(
                world_size=2,
                rank=rank,
                local_rank=rank,
                backend="gloo",
                distributed_init_method=f"file://{model_path}/store",
                timeout=timedelta(seconds=60),
            )
            parallel_state.initialize_model_parallel(1, 2, backend="gloo")
            target = model_cls(vllm_config=config)
            verify_supports_aux_hidden_states_over_pp(target, "dflash")
            target.set_aux_hidden_state_layers(())
            assert target.model.aux_hidden_state_slot_keys() == ((), ())
            assert target.model.pack_local_aux_hidden_states([]) == {}
            target.set_aux_hidden_state_layers(taps)
            model = target.model
            expected = tuple(sorted(set(taps)))
            assert model.aux_hidden_state_layers == expected
            assert (model.start_layer, model.end_layer) == (rank * 2, rank * 2 + 2)
            upstream = tuple(
                f"aux_hidden_states_{i}"
                for i, tap in enumerate(expected)
                if rank == 1 and tap <= 2
            )
            local = tuple(
                f"aux_hidden_states_{i}"
                for i, tap in enumerate(expected)
                if rank == 0 and tap <= 2
            )
            assert model.aux_hidden_state_slot_keys() == (upstream, local)
            buffers = _pp_handler(target).allocate_intermediate_tensors(
                target, torch.float32, 2, 0
            )
            assert set(buffers.tensors) == {"hidden_states", "residual", *upstream}
            for key in upstream:
                assert buffers[key].shape == (2, 128)
    finally:
        parallel_state.cleanup_dist_env_and_memory()


@pytest.mark.cpu_test
@pytest.mark.parametrize("implementation", ["legacy", "nvidia"])
@pytest.mark.parametrize("taps", [(0, 2, 4), (4, 0, 2, 4), (0, 1, 2)])
def test_qwen3_5_declares_and_configures_aux_hidden_state_pp(
    tmp_path, taps, implementation
):
    """Real PP2 constructors must configure boundary and upstream-only tap slots."""
    Qwen3_5TextConfig(
        architectures=["Qwen3_5ForCausalLM"],
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        layer_types=["linear_attention", "full_attention"] * 2,
        max_position_embeddings=128,
    ).save_pretrained(tmp_path)
    _run_qwen_workers(_check_qwen3_5_aux_layout, str(tmp_path), taps, implementation)


def _run_qwen_workers(worker, *args):
    context = torch.multiprocessing.spawn(
        worker,
        args=args,
        nprocs=2,
        join=False,
    )
    try:
        deadline = time.monotonic() + 120
        while not context.join(timeout=1):
            if time.monotonic() >= deadline:
                raise TimeoutError("Qwen3.5 auxiliary-layout workers timed out")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
            if process.is_alive():
                raise RuntimeError(
                    f"Failed to stop auxiliary-layout worker {process.pid}"
                )


def _check_qwen_pp_aux_shards(rank, root):
    from vllm.model_executor.models.qwen3_next import (
        prepare_qwen_pp_intermediate_tensors,
    )
    from vllm.model_executor.models.utils import sequence_parallel_chunk

    config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        parallel_config=ParallelConfig(
            tensor_parallel_size=2, distributed_executor_backend="mp"
        ),
    )
    try:
        with set_current_vllm_config(config):
            parallel_state.init_distributed_environment(
                world_size=2,
                rank=rank,
                local_rank=rank,
                backend="gloo",
                distributed_init_method=f"file://{root}/store",
                timeout=timedelta(seconds=60),
            )
            parallel_state.initialize_model_parallel(2, 1, backend="gloo")
            for n in (8, 7):
                rows = torch.arange(n * 4, dtype=torch.float32).view(n, 4)
                hidden = sequence_parallel_chunk(rows)
                residual = hidden + 100
                taps = {
                    "aux_hidden_states_1": rows + 200,
                    "aux_hidden_states_2": rows + 300,
                }
                for sp, expected in ((False, taps), (True, {}), (True, taps)):
                    aux = (
                        {k: sequence_parallel_chunk(v) for k, v in expected.items()}
                        if sp
                        else expected
                    )
                    sent = prepare_qwen_pp_intermediate_tensors(
                        hidden if sp else rows,
                        residual if sp else rows + 100,
                        aux,
                        use_sequence_parallel=sp,
                        full_num_tokens=n,
                    )
                    assert set(sent.tensors) == {"hidden_states", "residual", *expected}
                    assert torch.equal(sent["hidden_states"], hidden if sp else rows)
                    assert torch.equal(sent["residual"], residual if sp else rows + 100)
                    for key, full in expected.items():
                        torch.testing.assert_close(sent[key], full, rtol=0, atol=0)
    finally:
        parallel_state.cleanup_dist_env_and_memory()


@pytest.mark.cpu_test
def test_qwen3_5_pp_gathers_only_sequence_parallel_aux(tmp_path):
    """PP sends complete auxiliary taps but keeps hidden and residual rows sharded."""
    _run_qwen_workers(_check_qwen_pp_aux_shards, str(tmp_path))


@pytest.mark.parametrize(
    ("config_cls", "hf_config", "expected"),
    [
        (
            Eagle3SpeculatorConfig,
            {"eagle_config": {"use_aux_hidden_state": False}},
            False,
        ),
        (
            Eagle3SpeculatorConfig,
            {"eagle_config": {"use_aux_hidden_state": True}},
            True,
        ),
        (Eagle3SpeculatorConfig, {"eagle_config": {}}, True),
        (Eagle3SpeculatorConfig, {"eagle_config": None}, True),
        (Eagle3SpeculatorConfig, {}, True),
        (
            DFlashSpeculatorConfig,
            {"eagle_config": {"use_aux_hidden_state": False}},
            True,
        ),
        (
            DSparkSpeculatorConfig,
            {"eagle_config": {"use_aux_hidden_state": False}},
            True,
        ),
        (ExtractHiddenStatesSpeculatorConfig, {}, True),
        (MTPSpeculatorConfig, {}, False),
    ],
)
def test_aux_hidden_state_requirement_respects_eagle3_config(
    config_cls, hf_config, expected
):
    spec_config = SimpleNamespace(
        draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(**hf_config)),
    )
    assert config_cls(spec_config).uses_aux_hidden_states is expected


def test_aux_layers_are_sorted_and_deduplicated():
    model = EagleModelMixin()
    model._set_aux_hidden_state_layers((48, 3, 90, 24, 48))
    assert model.aux_hidden_state_layers == (3, 24, 48, 90)


def test_pp_stage_does_not_retake_previous_stage_last_tap(monkeypatch):
    """Layer 3's tap belongs to the stage that ends there, even when the next
    stage offers its input as an entry tap (as gpt-oss does on every rank)."""
    group = SimpleNamespace(world_size=2, is_first_rank=False, is_last_rank=True)
    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: group)
    monkeypatch.setattr(parallel_state, "model_parallel_is_initialized", lambda: True)
    model = EagleModelMixin()
    model.start_layer, model.end_layer = 3, 6
    model._set_aux_hidden_state_layers((0, 3, 6))
    taps: list[torch.Tensor] = []
    for layer_idx in (3, 6):
        model._maybe_add_hidden_state(taps, layer_idx, torch.tensor([layer_idx]), None)
    assert [t.item() for t in taps] == [6]


class _ToyDecoder(EagleModelMixin):
    """Layer i adds 1, so the aux hidden state of tap t holds t. Like gpt-oss,
    it offers its entry hidden state on every stage."""

    def __init__(self, start_layer: int, end_layer: int):
        self.start_layer, self.end_layer = start_layer, end_layer

    def forward(self, hidden: torch.Tensor):
        aux = self._maybe_add_hidden_state([], self.start_layer, hidden, None)
        for layer_idx in range(self.start_layer, self.end_layer):
            hidden = hidden + 1
            self._maybe_add_hidden_state(aux, layer_idx + 1, hidden, None)
        return hidden, aux


@pytest.mark.parametrize(
    "taps",
    [
        (0, 2, 4, 5),  # boundary taps 2 and 4, taps on every stage
        (0, 2, 4),  # the last stage takes none itself
        (5, 6),  # only the last stage takes any
        (1, 3),  # the last stage only receives
    ],
)
def test_pp3_relay_delivers_every_tap_once_in_layer_order(monkeypatch, taps):
    group = SimpleNamespace(world_size=3, is_first_rank=True, is_last_rank=False)
    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: group)
    monkeypatch.setattr(parallel_state, "model_parallel_is_initialized", lambda: True)
    received = None
    hidden = torch.zeros(1)
    for rank, (start, end) in enumerate([(0, 2), (2, 4), (4, 6)]):
        group.is_first_rank, group.is_last_rank = rank == 0, rank == 2
        decoder = _ToyDecoder(start, end)
        decoder._set_aux_hidden_state_layers(taps)
        handler = PPHandler.__new__(PPHandler)
        handler.configure_aux_hidden_state_relay(SimpleNamespace(model=decoder))
        if received is not None:
            # The receive buffers are reserved for exactly these keys.
            assert set(received.tensors) - {"hidden_states"} == set(
                handler.upstream_aux_keys
            )
            hidden = received["hidden_states"]
        hidden, aux = decoder.forward(hidden)
        if group.is_last_rank:
            break
        sent = IntermediateTensors(
            {"hidden_states": hidden, **decoder.pack_local_aux_hidden_states(aux)}
        )
        received = handler.relay_aux_hidden_states(received, sent)

    _, full = handler.add_upstream_aux_hidden_states(
        received, (hidden, aux) if aux else hidden
    )
    assert [t.item() for t in full] == list(taps)


def test_last_stage_missing_its_own_taps_fails(monkeypatch):
    """A forward that numbers layers from 0 on every stage takes none of its
    taps past the first stage; the drafter must not get a short list."""
    group = SimpleNamespace(world_size=2, is_first_rank=False, is_last_rank=True)
    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: group)
    monkeypatch.setattr(parallel_state, "model_parallel_is_initialized", lambda: True)
    decoder = _ToyDecoder(3, 6)
    decoder._set_aux_hidden_state_layers((0, 3, 6))
    handler = PPHandler.__new__(PPHandler)
    handler.configure_aux_hidden_state_relay(SimpleNamespace(model=decoder))
    received = IntermediateTensors(
        {key: torch.zeros(1) for key in handler.upstream_aux_keys}
    )

    with pytest.raises(RuntimeError, match="2 aux hidden states for 3"):
        handler.add_upstream_aux_hidden_states(received, torch.zeros(1))


@pytest.mark.parametrize(
    ("aux_dtype", "expected"),
    [
        (torch.float32, torch.float32),  # taps from a wider residual stream
        (None, torch.bfloat16),  # undeclared: model dtype
    ],
)
def test_aux_buffers_use_declared_dtype(monkeypatch, aux_dtype, expected):
    """The receive buffers take the decoder's declared aux dtype, whatever the
    dtype of the model's own intermediate tensors."""
    keys = ("aux_hidden_states_0", "aux_hidden_states_1")
    decoder = SimpleNamespace(
        aux_hidden_state_dtype=aux_dtype, config=SimpleNamespace(hidden_size=16)
    )
    monkeypatch.setattr(interfaces, "get_eagle_decoder", lambda model: decoder)

    def make_empty(batch_size, dtype, device):
        return IntermediateTensors(
            {"hidden_states": torch.zeros(batch_size, 16, dtype=dtype)}
        )

    handler = PPHandler.__new__(PPHandler)
    handler.device = torch.device("cpu")
    handler.relay_positions = False
    handler.upstream_aux_keys = keys
    target = SimpleNamespace(make_empty_intermediate_tensors=make_empty)
    tensors = handler.allocate_intermediate_tensors(target, torch.bfloat16, 4, 0)
    assert tensors["hidden_states"].dtype == torch.bfloat16
    for key in keys:
        assert tensors[key].dtype == expected
        assert tensors[key].shape == (4, 16)


def test_mimo_does_not_inherit_aux_hidden_state_pp_support():
    inner = MiMoModel.__new__(MiMoModel)
    target = SimpleNamespace(model=inner)

    assert not inner.supports_aux_hidden_states_over_pp
    with pytest.raises(ValueError, match="does not support eagle3"):
        verify_supports_aux_hidden_states_over_pp(target, "eagle3")


class _PPAuxLayer(torch.nn.Module):
    """Aliases and mutates residual in place like MiniMaxM3DecoderLayer.

    With `deferred`, the FFN output is this rank's half of a 2-way TP sum, and
    the next input norm completes the all-reduce.
    """

    def __init__(self, index, deferred):
        super().__init__()
        self.index = index
        self.ffn_all_reduce_deferred = deferred
        self.fuse_input_allreduce = False

    def forward_input_norm(self, hidden_states, residual):
        if residual is None:
            return hidden_states, hidden_states
        if self.fuse_input_allreduce:
            hidden_states = hidden_states * 2
        residual.add_(hidden_states)
        return hidden_states, residual

    def forward_after_input_norm(self, positions, hidden_states, residual):
        residual.add_(self.index + 1)
        output = torch.full_like(hidden_states, 10 * (self.index + 1))
        return output / 2 if self.ffn_all_reduce_deferred else output, residual


class _PPAuxNorm(torch.nn.Module):
    """Fused add + norm (identity scaling) that overwrites its inputs in place."""

    def forward(self, hidden_states, residual):
        residual.add_(hidden_states)
        hidden_states.copy_(residual)
        return hidden_states, residual


@pytest.fixture
def minimax_pp_stage(monkeypatch):
    """Use the real MiniMax constructor/forward and aux helpers on CPU tensors."""
    group = SimpleNamespace(world_size=2, is_first_rank=True, is_last_rank=False)
    bounds = [0, 3]
    monkeypatch.setattr(minimax_m3, "get_pp_group", lambda: group)
    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: group)
    monkeypatch.setattr(parallel_state, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(
        minimax_m3.MiniMaxM3Model, "_init_fused_moe_finalize", lambda *_: None
    )
    monkeypatch.setattr(
        minimax_m3,
        "VocabParallelEmbedding",
        lambda *args, **kwargs: torch.nn.Identity(),
    )
    monkeypatch.setattr(
        minimax_m3, "MiniMAXGemmaRMSNorm", lambda *args, **kwargs: _PPAuxNorm()
    )
    deferred = [False]
    monkeypatch.setattr(
        minimax_m3,
        "MiniMaxM3DecoderLayer",
        lambda **kwargs: _PPAuxLayer(
            int(kwargs["prefix"].rsplit(".", 1)[1]), deferred[0]
        ),
    )
    monkeypatch.setattr(
        minimax_m3,
        "fused_allreduce_gemma_rms_norm",
        lambda hidden_states, residual, norm: norm(hidden_states * 2, residual),
    )

    def make_layers(num_layers, build, prefix):
        return (
            *bounds,
            torch.nn.ModuleList(
                build(f"{prefix}.{index}")
                if bounds[0] <= index < bounds[1]
                else torch.nn.Identity()
                for index in range(num_layers)
            ),
        )

    monkeypatch.setattr(minimax_m3, "make_layers", make_layers)

    def make_stage(start, end, taps, world_size=2, deferred_all_reduce=False):
        bounds[:] = [start, end]
        deferred[0] = deferred_all_reduce
        group.world_size = world_size
        group.is_first_rank = start == 0
        group.is_last_rank = end == 6
        config = SimpleNamespace(
            vocab_size=16,
            hidden_size=6144,
            num_hidden_layers=6,
            rms_norm_eps=1e-6,
            layer_types=["full_attention"] * 6,
        )
        model = minimax_m3.MiniMaxM3Model(
            vllm_config=SimpleNamespace(
                model_config=SimpleNamespace(hf_text_config=config),
                quant_config=None,
                speculative_config=None,
                kernel_config=SimpleNamespace(moe_backend="auto"),
            )
        )
        model._set_aux_hidden_state_layers(taps)
        target = SimpleNamespace(
            model=model,
            make_empty_intermediate_tensors=model.make_empty_intermediate_tensors,
        )
        return model, target

    return make_stage


# Input 7; _PPAuxLayer i adds 11 * (i + 1) to hidden + residual.
def _expected_aux_value(tap):
    return 7 + 11 * tap * (tap + 1) // 2


def _pp_aux_state(value):
    return torch.full((2, 6144), float(value), device="cpu")


_PP_POSITIONS = torch.arange(2)


def _pp_handler(target):
    """The runner's aux relay for the stage that was built last."""
    handler = PPHandler.__new__(PPHandler)
    handler.device = torch.device("cpu")
    handler.relay_positions = False
    handler.configure_aux_hidden_state_relay(target)
    return handler


@pytest.mark.parametrize("taps", [(0, 3, 6), (0, 1, 3), (4, 5, 6)])
def test_minimax_pp2_preserves_ordered_global_aux_taps(minimax_pp_stage, taps):
    first, first_target = minimax_pp_stage(0, 3, taps)
    sent = _pp_handler(first_target).relay_aux_hidden_states(
        None, first(None, _PP_POSITIONS, None, _pp_aux_state(7))
    )
    last, target = minimax_pp_stage(3, 6, taps)
    reserved = _pp_handler(target).allocate_intermediate_tensors(
        target, torch.float32, 2, 0
    )
    assert set(sent.tensors) == set(reserved.tensors)
    output, aux = _pp_handler(target).add_upstream_aux_hidden_states(
        sent, last(None, _PP_POSITIONS, sent)
    )
    torch.testing.assert_close(output, _pp_aux_state(_expected_aux_value(6)))
    for hidden, tap in zip(aux, taps, strict=True):
        torch.testing.assert_close(hidden, _pp_aux_state(_expected_aux_value(tap)))


def test_minimax_stage_not_sending_its_aux_slot_fails_relay(minimax_pp_stage):
    first, target = minimax_pp_stage(0, 3, (0, 3, 6))
    handler = _pp_handler(target)
    sent = first(None, _PP_POSITIONS, None, _pp_aux_state(7))
    del sent.tensors["aux_hidden_states_1"]
    with pytest.raises(RuntimeError, match="aux_hidden_states_1"):
        handler.relay_aux_hidden_states(None, sent)


@pytest.mark.parametrize("taps", [(), (0, 3, 6)])
def test_minimax_pp1_output_and_aux_taps(minimax_pp_stage, taps):
    model, _ = minimax_pp_stage(0, 6, taps, world_size=1)
    output = model(None, _PP_POSITIONS, None, _pp_aux_state(7))
    if taps:
        output, aux = output
        for hidden, tap in zip(aux, taps, strict=True):
            torch.testing.assert_close(hidden, _pp_aux_state(_expected_aux_value(tap)))
    torch.testing.assert_close(output, _pp_aux_state(_expected_aux_value(6)))


def test_minimax_pp2_without_aux_keeps_hidden_and_residual_transport(minimax_pp_stage):
    first, _ = minimax_pp_stage(0, 3, ())
    sent = first(None, _PP_POSITIONS, None, _pp_aux_state(7))
    assert set(sent.tensors) == {"hidden_states", "residual"}
    torch.testing.assert_close(sent["hidden_states"], _pp_aux_state(30))
    torch.testing.assert_close(sent["residual"], _pp_aux_state(43))
    last, target = minimax_pp_stage(3, 6, ())
    assert set(
        target.make_empty_intermediate_tensors(12, torch.bfloat16, "cpu").tensors
    ) == {"hidden_states", "residual"}
    output = last(None, _PP_POSITIONS, sent)
    torch.testing.assert_close(output, _pp_aux_state(_expected_aux_value(6)))


@pytest.mark.parametrize("taps", [(0, 3, 6), (1, 2, 5)])
def test_minimax_aux_taps_follow_deferred_tp_all_reduce(minimax_pp_stage, taps):
    """Under TP each FFN output stays a partial sum until the next input norm or
    the final norm all-reduces it, so aux taps must read the reduced stream."""
    model, _ = minimax_pp_stage(0, 6, taps, world_size=1, deferred_all_reduce=True)
    assert model.fuse_final_norm_allreduce
    output, aux = model(None, _PP_POSITIONS, None, _pp_aux_state(7))
    for hidden, tap in zip(aux, taps, strict=True):
        torch.testing.assert_close(hidden, _pp_aux_state(_expected_aux_value(tap)))
    torch.testing.assert_close(output, _pp_aux_state(_expected_aux_value(6)))


class _KimiAuxLayer(torch.nn.Module):
    """Moves its input into the residual and adds `index + 1`, so for input 7
    the tap after layer L reads 7 + L * (L + 1) / 2."""

    def __init__(self, index):
        super().__init__()
        self.index = index

    def forward(self, positions, hidden_states, residual):
        residual = hidden_states if residual is None else residual + hidden_states
        return torch.zeros_like(hidden_states), residual + self.index + 1


def _kimi_aux_value(tap):
    return torch.full((2, 4), 7.0 + tap * (tap + 1) // 2)


@pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="AMD Kimi K3 requires ROCm-specific dependencies",
)
@pytest.mark.parametrize("taps", [(0, 3, 6), (0, 1, 3), (4, 5, 6), (2, 3)])
def test_amd_kimi_k3_pp2_delivers_every_tap_once(monkeypatch, taps):
    """The AMD Kimi-K3 decoder takes its entry tap only on the first stage and
    sends its taps on, so a DSpark drafter on the last stage gets each once."""
    from vllm.models.kimi_k3.amd import linear as kimi_k3_amd

    group = SimpleNamespace(world_size=2, is_first_rank=True, is_last_rank=False)
    monkeypatch.setattr(kimi_k3_amd, "get_pp_group", lambda: group)
    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: group)
    monkeypatch.setattr(parallel_state, "model_parallel_is_initialized", lambda: True)

    def stage(start, end):
        group.is_first_rank, group.is_last_rank = start == 0, end == 6
        model = kimi_k3_amd.KimiLinearModel.__new__(kimi_k3_amd.KimiLinearModel)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(attn_res_block_size=None, hidden_size=4)
        model.start_layer, model.end_layer = start, end
        model.layers = torch.nn.ModuleList(_KimiAuxLayer(i) for i in range(6))
        model._set_aux_hidden_state_layers(taps)
        target = SimpleNamespace(
            model=model,
            make_empty_intermediate_tensors=model.make_empty_intermediate_tensors,
        )
        verify_supports_aux_hidden_states_over_pp(target, "dspark")
        return model, target

    first, first_target = stage(0, 3)
    sent = _pp_handler(first_target).relay_aux_hidden_states(
        None, first(None, _PP_POSITIONS, None, torch.full((2, 4), 7.0))
    )
    last, target = stage(3, 6)
    handler = _pp_handler(target)
    reserved = handler.allocate_intermediate_tensors(target, torch.float32, 2, 0)
    assert set(sent.tensors) == set(reserved.tensors)
    output, aux = handler.add_upstream_aux_hidden_states(
        sent, last(None, _PP_POSITIONS, sent)
    )
    torch.testing.assert_close(output, _kimi_aux_value(6))
    assert len(aux) == len(taps)
    for hidden, tap in zip(aux, taps, strict=True):
        torch.testing.assert_close(hidden, _kimi_aux_value(tap))


class _KimiAttnResLayer(torch.nn.Module):
    """An attention-residual layer: returns its output as `prefix_delta`, so the
    tap after layer L reads `hidden + prefix_delta`."""

    def __init__(self, index):
        super().__init__()
        self.index = index

    def forward(self, positions, hidden_states, residual, prefix_delta):
        return hidden_states, residual, torch.full_like(hidden_states, self.index + 1)


@pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="AMD Kimi K3 requires ROCm-specific dependencies",
)
def test_amd_kimi_k3_attn_res_stage_sends_its_taps(monkeypatch):
    """With attention residuals (Kimi-K3.1), a non-last stage sends its taps."""
    from vllm.models.kimi_k3.amd import linear as kimi_k3_amd

    group = SimpleNamespace(world_size=2, is_first_rank=True, is_last_rank=False)
    monkeypatch.setattr(kimi_k3_amd, "get_pp_group", lambda: group)
    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: group)
    monkeypatch.setattr(parallel_state, "model_parallel_is_initialized", lambda: True)
    model = kimi_k3_amd.KimiLinearModel.__new__(kimi_k3_amd.KimiLinearModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(attn_res_block_size=2, hidden_size=4)
    model.start_layer, model.end_layer = 0, 3
    model.layers = torch.nn.ModuleList(_KimiAttnResLayer(i) for i in range(6))
    model._set_aux_hidden_state_layers((0, 2, 3, 5))

    sent = model(None, _PP_POSITIONS, None, torch.full((2, 4), 7.0))
    assert {k for k in sent.tensors if k.startswith("aux")} == {
        "aux_hidden_states_0",
        "aux_hidden_states_1",
        "aux_hidden_states_2",
    }
    torch.testing.assert_close(sent["aux_hidden_states_0"], torch.full((2, 4), 7.0))
    torch.testing.assert_close(sent["aux_hidden_states_1"], torch.full((2, 4), 9.0))
    torch.testing.assert_close(sent["aux_hidden_states_2"], torch.full((2, 4), 10.0))
