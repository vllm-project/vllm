# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A native backend instance outlives its steps. `__init__` sets what is fixed
for its lifetime; `prepare` must assign every other attribute on every path,
or a step reads what an earlier step left behind, and must not reassign what
`__init__` set."""

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.v1.attention.test_gdn_metadata_builder import (
    _common_attn_metadata,
    _create_gdn_backend,
)
from tests.v1.attention.test_triton_attn_metadata_builder import (
    TRITON_BACKENDS,
    _draft_backend,
)
from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_standard_kv_cache_spec,
    create_vllm_config,
)
from vllm.config import set_current_vllm_config
from vllm.model_executor.layers.attention.mla_attention import get_mla_dims
from vllm.platforms import current_platform
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend
from vllm.v1.attention.backends.linear_attn import (
    BailingLinearAttentionBackend,
    LinearAttentionBackend,
)
from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionBackend
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerBackend
from vllm.v1.attention.backends.mla.prefill.selector import get_mla_prefill_backend
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.backends.rocm_attn import RocmAttentionBackend
from vllm.v1.attention.backends.rocm_octave_attn import RocmOctaveAttentionBackend
from vllm.v1.attention.backends.short_conv_attn import ShortConvAttentionBackend
from vllm.v1.attention.backends.xpu_attn import XpuAttentionBackend
from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec, MLAAttentionSpec


def _recording(backend: AttentionBackend) -> set[str]:
    """Make `backend` record every attribute assigned from now on into the
    returned set."""
    assigned: set[str] = set()
    cls = type(backend)

    def setattr_(self: Any, name: str, value: Any) -> None:
        assigned.add(name)
        object.__setattr__(self, name, value)

    backend.__class__ = type(cls.__name__, (cls,), {"__setattr__": setattr_})
    return assigned


def _check_prepare_paths(
    backend: AttentionBackend, paths: dict[str, Callable[[], None]]
) -> None:
    init_names = set(vars(backend))
    assigned: dict[str, set[str]] = {}
    for path, prepare in paths.items():
        names = _recording(backend)
        prepare()
        backend.__class__ = type(backend).__mro__[1]
        assigned[path] = names

    for path, names in assigned.items():
        assert not names & init_names, (
            f"prepare ({path}) reassigns construction state: "
            f"{sorted(names & init_names)}"
        )
    step_names = set().union(*assigned.values())
    for path, names in assigned.items():
        assert names == step_names, (
            f"prepare ({path}) leaves stale state: {sorted(step_names - names)}"
        )


def _batch(seq_lens: list[int], query_lens: list[int]) -> BatchSpec:
    return BatchSpec(seq_lens=seq_lens, query_lens=query_lens)


BATCHES = {
    "decode": _batch([5, 9], [1, 1]),
    "mixed": _batch([5, 40], [1, 16]),
    "prefill": _batch([32, 64], [32, 64]),
}


@pytest.mark.parametrize("rswa_window", [None, 64])
def test_flash_attn_prepare_assigns_the_same_state_on_every_path(
    monkeypatch, rswa_window
):
    vllm_config = create_vllm_config()
    monkeypatch.setattr(type(vllm_config.model_config), "rswa_window", rswa_window)
    spec = create_standard_kv_cache_spec(vllm_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend = FlashAttentionBackend(spec, ["layer.0"], vllm_config, device)

    def prepare(batch: BatchSpec, capture: bool = False) -> Callable[[], None]:
        common = create_common_attn_metadata(batch, spec.block_size, device)
        if rswa_window is not None:
            common.rswa_prefix_lens = torch.zeros(
                batch.batch_size, dtype=torch.int32, device=device
            )
        return lambda: backend.prepare(common, for_cudagraph_capture=capture)

    paths = {name: prepare(batch) for name, batch in BATCHES.items()}
    paths["capture"] = prepare(BATCHES["decode"], capture=True)
    _check_prepare_paths(backend, paths)


@pytest.mark.parametrize(
    "backend_cls", [RocmAttentionBackend, RocmOctaveAttentionBackend]
)
def test_rocm_prepare_assigns_the_same_state_on_every_path(backend_cls):
    vllm_config = create_vllm_config()
    spec = create_standard_kv_cache_spec(vllm_config)
    backend = backend_cls(spec, ["layer.0"], vllm_config, torch.device("cpu"))

    def prepare(batch: BatchSpec, capture: bool = False) -> Callable[[], None]:
        common = create_common_attn_metadata(batch, spec.block_size, "cpu")
        return lambda: backend.prepare(common, for_cudagraph_capture=capture)

    paths = {name: prepare(batch) for name, batch in BATCHES.items()}
    paths["capture"] = prepare(BATCHES["decode"], capture=True)
    _check_prepare_paths(backend, paths)


@pytest.mark.parametrize("backend_cls", TRITON_BACKENDS)
@pytest.mark.parametrize("rswa_window", [None, 64])
def test_triton_prepare_assigns_the_same_state_on_every_path(backend_cls, rswa_window):
    backend = _draft_backend(backend_cls, rswa_window)

    def prepare(batch: BatchSpec, capture: bool = False) -> Callable[[], None]:
        common = create_common_attn_metadata(batch, 16, "cpu")
        if rswa_window is not None:
            common.rswa_prefix_lens = torch.zeros(batch.batch_size, dtype=torch.int32)
        return lambda: backend.prepare(common, for_cudagraph_capture=capture)

    paths = {name: prepare(batch) for name, batch in BATCHES.items()}
    paths["capture"] = prepare(BATCHES["decode"], capture=True)
    _check_prepare_paths(backend, paths)


def test_xpu_prepare_assigns_the_same_state_on_every_path():
    vllm_config = SimpleNamespace(
        speculative_config=None,
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1, cp_kv_cache_interleave_size=1
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=16),
    )
    spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    backend = XpuAttentionBackend(spec, ["layer.0"], vllm_config, torch.device("cpu"))

    def prepare(batch: BatchSpec) -> Callable[[], None]:
        common = create_common_attn_metadata(batch, 16, "cpu")
        return lambda: backend.prepare(common)

    _check_prepare_paths(
        backend, {name: prepare(batch) for name, batch in BATCHES.items()}
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlashInfer needs CUDA")
@pytest.mark.parametrize("use_trtllm_attention", [None, False])
def test_flashinfer_prepare_assigns_the_same_state_on_every_path(
    monkeypatch, use_trtllm_attention
):
    pytest.importorskip("flashinfer")
    from vllm.config import set_current_vllm_config
    from vllm.v1.attention.backends import flashinfer
    from vllm.v1.attention.backends.utils import PerLayerParameters

    monkeypatch.setattr(
        flashinfer,
        "get_per_layer_parameters",
        lambda *args: {
            "layer.0": PerLayerParameters(
                window_left=-1, logits_soft_cap=0.0, sm_scale=0.125
            )
        },
    )
    vllm_config = create_vllm_config()
    vllm_config.attention_config.use_trtllm_attention = use_trtllm_attention
    spec = create_standard_kv_cache_spec(vllm_config)
    device = torch.device("cuda")
    with set_current_vllm_config(vllm_config):
        backend = flashinfer.FlashInferBackend(spec, ["layer.0"], vllm_config, device)

    def prepare(batch: BatchSpec, capture: bool = False) -> Callable[[], None]:
        common = create_common_attn_metadata(batch, spec.block_size, device)

        def run() -> None:
            with set_current_vllm_config(vllm_config):
                backend.prepare(common, for_cudagraph_capture=capture)

        return run

    paths = {name: prepare(batch) for name, batch in BATCHES.items()}
    paths["capture"] = prepare(BATCHES["decode"], capture=True)
    _check_prepare_paths(backend, paths)


MLA_BACKENDS = {
    AttentionBackendEnum.FLASHMLA: 64,
    AttentionBackendEnum.FLASH_ATTN_MLA: 64,
    AttentionBackendEnum.TRITON_MLA: 64,
    AttentionBackendEnum.CUTLASS_MLA: 128,
    AttentionBackendEnum.FLASHINFER_MLA: 64,
}

SPARSE_MLA_BACKENDS = {
    AttentionBackendEnum.FLASHMLA_SPARSE: 64,
    AttentionBackendEnum.FLASHINFER_MLA_SPARSE: 64,
    AttentionBackendEnum.FLASHINFER_MLA_SPARSE_SM90: 64,
    AttentionBackendEnum.FLASH_ATTN_MLA_SPARSE: 64,
}

SPARSE_CONFIG = {
    "index_topk": 64,
    "index_n_heads": 64,
    "index_head_dim": 128,
}


def _impl_stub(backend_cls, num_heads, dims, vllm_config) -> Any:
    impl = object.__new__(backend_cls.get_impl_cls())
    vars(impl).update(
        masked_mha_available=False,
        use_shardq=False,
        num_heads=num_heads,
        kv_lora_rank=dims.kv_lora_rank,
        qk_rope_head_dim=dims.qk_rope_head_dim,
        scale=(dims.qk_nope_head_dim + dims.qk_rope_head_dim) ** -0.5,
    )
    impl.topk_indices_buffer = torch.empty(
        vllm_config.scheduler_config.max_num_batched_tokens,
        SPARSE_CONFIG["index_topk"],
        dtype=torch.int32,
        device="cuda",
    )
    return impl


def _mla_instance(backend: AttentionBackendEnum, block_size: int) -> AttentionBackend:
    backend_cls = backend.get_class()
    if not backend_cls.supports_compute_capability(
        current_platform.get_device_capability()
    ):
        pytest.skip(f"{backend.name} does not support this GPU")
    sparse = backend_cls.is_sparse()
    vllm_config = create_vllm_config(
        model_name="deepseek-ai/DeepSeek-V2-Lite",
        block_size=block_size,
        hf_config_override=SPARSE_CONFIG if sparse else None,
    )
    model_config = vllm_config.model_config
    dims = get_mla_dims(model_config)
    spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=model_config.get_head_size(),
        dtype=model_config.dtype,
    )
    with set_current_vllm_config(vllm_config):
        num_heads = model_config.get_num_attention_heads(vllm_config.parallel_config)
        prefill_backend = get_mla_prefill_backend(vllm_config)(
            num_heads=num_heads,
            scale=(dims.qk_nope_head_dim + dims.qk_rope_head_dim) ** -0.5,
            kv_lora_rank=dims.kv_lora_rank,
            qk_nope_head_dim=dims.qk_nope_head_dim,
            qk_rope_head_dim=dims.qk_rope_head_dim,
            v_head_dim=dims.v_head_dim,
            vllm_config=vllm_config,
        )
        vllm_config.compilation_config.static_forward_context["layer.0"] = (
            SimpleNamespace(
                prefill_backend=prefill_backend,
                q_lora_rank=dims.q_lora_rank,
                kv_lora_rank=dims.kv_lora_rank,
                qk_nope_head_dim=dims.qk_nope_head_dim,
                qk_rope_head_dim=dims.qk_rope_head_dim,
                v_head_dim=dims.v_head_dim,
                get_attn_backend=lambda: backend_cls,
                impl=_impl_stub(backend_cls, num_heads, dims, vllm_config),
            )
        )
        return backend_cls(spec, ["layer.0"], vllm_config, torch.device("cuda"))


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA MLA backends")
@pytest.mark.parametrize(
    "backend",
    list(MLA_BACKENDS) + list(SPARSE_MLA_BACKENDS),
    ids=lambda b: b.name,
)
def test_mla_prepare_assigns_the_same_state_on_every_path(backend):
    block_size = (MLA_BACKENDS | SPARSE_MLA_BACKENDS)[backend]
    instance = _mla_instance(backend, block_size)
    device = torch.device("cuda")

    def prepare(batch: BatchSpec, capture: bool = False) -> Callable[[], None]:
        common = create_common_attn_metadata(batch, block_size, device)
        return lambda: instance.prepare(common, for_cudagraph_capture=capture)

    paths = {name: prepare(batch) for name, batch in BATCHES.items()}
    paths["capture"] = prepare(BATCHES["decode"], capture=True)
    _check_prepare_paths(instance, paths)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA indexer backend")
def test_indexer_prepare_assigns_the_same_state_on_every_path():
    block_size = 64
    vllm_config = create_vllm_config(
        model_name="deepseek-ai/DeepSeek-V2-Lite",
        block_size=block_size,
        hf_config_override=SPARSE_CONFIG,
    )
    spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=SPARSE_CONFIG["index_head_dim"] + 4,
        dtype=torch.uint8,
    )
    device = torch.device("cuda")
    with set_current_vllm_config(vllm_config):
        instance = DeepseekV32IndexerBackend(
            spec, ["layer.0"], vllm_config, device, block_table_width=16
        )

    def prepare(batch: BatchSpec, capture: bool = False) -> Callable[[], None]:
        common = create_common_attn_metadata(batch, block_size, device)
        return lambda: instance.prepare(common, for_cudagraph_capture=capture)

    paths = {name: prepare(batch) for name, batch in BATCHES.items()}
    paths["capture"] = prepare(BATCHES["decode"], capture=True)
    _check_prepare_paths(instance, paths)


def test_gdn_prepare_assigns_the_same_state_on_every_path():
    backend = _create_gdn_backend(num_speculative_tokens=2, full_cuda_graph=True)

    def prepare(
        batch: BatchSpec,
        draft_tokens: list[int] | None = None,
        capture: bool = False,
    ) -> Callable[[], None]:
        common = _common_attn_metadata(backend, batch)
        kwargs: dict[str, Any] = {}
        if draft_tokens is not None:
            kwargs["num_decode_draft_tokens_cpu"] = torch.tensor(
                draft_tokens, dtype=torch.int32
            )
            kwargs["num_accepted_tokens"] = torch.ones(
                batch.batch_size, dtype=torch.int32
            )
        return lambda: backend.prepare(common, for_cudagraph_capture=capture, **kwargs)

    paths = {name: prepare(batch) for name, batch in BATCHES.items()}
    paths["spec_decode"] = prepare(_batch([5, 9], [3, 3]), [2, 2])
    paths["spec_mixed"] = prepare(_batch([5, 40], [3, 16]), [2, -1])
    paths["capture"] = prepare(_batch([5, 9], [3, 3]), capture=True)
    _check_prepare_paths(backend, paths)


@pytest.mark.parametrize(
    "backend_cls",
    [
        Mamba2AttentionBackend,
        ShortConvAttentionBackend,
        LinearAttentionBackend,
        BailingLinearAttentionBackend,
    ],
)
def test_mamba_prepare_assigns_the_same_state_on_every_path(backend_cls):
    block_size = 16
    vllm_config = create_vllm_config(
        model_name="Qwen/Qwen3.5-0.8B", block_size=block_size
    )
    vllm_config.model_config.hf_text_config.mamba_chunk_size = block_size
    spec = MambaSpec(block_size=block_size, shapes=((16, 64),), dtypes=(torch.float16,))
    backend = backend_cls(spec, ["layer.0"], vllm_config, torch.device("cpu"))

    def prepare(batch: BatchSpec, capture: bool = False) -> Callable[[], None]:
        common = create_common_attn_metadata(batch, block_size, torch.device("cpu"))
        query_lens = torch.tensor(batch.query_lens)
        common = common.replace(
            is_prefilling=query_lens > 1,
            seq_lens_cpu_upper_bound=torch.tensor(batch.seq_lens, dtype=torch.int32),
        )
        return lambda: backend.prepare(common, for_cudagraph_capture=capture)

    paths = {name: prepare(batch) for name, batch in BATCHES.items()}
    paths["capture"] = prepare(BATCHES["decode"], capture=True)
    _check_prepare_paths(backend, paths)
