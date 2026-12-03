# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.models.deepseek_v4.amd.rocm import (
    DeepseekV4ROCMAiterMLASparseBackend,
    DeepseekV4ROCMAiterSparseSWABackend,
)
from vllm.models.deepseek_v41.amd.rocm import (
    DeepseekV41ROCMAiterMLASparseBackend,
    DeepseekV41ROCMAiterSparseSWABackend,
)
from vllm.v1.attention.backend import AttentionBackend, AttentionCGSupport
from vllm.v1.attention.backends.mla import indexer
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV4IndexerBackend,
    DeepseekV32IndexerBackend,
    DeepseekV41IndexerBackend,
)


def _make_indexer_config(*, architecture: str, adaptive: bool):
    return SimpleNamespace(
        model_config=SimpleNamespace(architectures=[architecture]),
        num_speculative_tokens=1,
        speculative_config=SimpleNamespace(enable_adaptive_verification=adaptive),
    )


def _mock_rocm_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    # Platform predicates are mutually exclusive in production. Override both
    # so these ROCm policy tests do not inherit CUDA capabilities from the CI
    # host running them.
    monkeypatch.setattr(indexer.current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(indexer.current_platform, "is_rocm", lambda: True)


def _make_indexer_backend(*, adaptive: bool, capacity: int = 12):
    backend = object.__new__(DeepseekV32IndexerBackend)
    vars(backend).update(
        use_adaptive_verification=adaptive,
        supports_varlen=False,
        decode_seq_lens_buffer=torch.zeros(capacity, dtype=torch.int32),
        expanded_block_table_buffer=torch.zeros((capacity, 2), dtype=torch.int32),
        decode_lens_buffer=torch.zeros(capacity, dtype=torch.int32),
        arange_buffer=torch.arange(capacity, dtype=torch.int32),
    )
    return backend


def _indexer_cudagraph_support(vllm_config) -> AttentionCGSupport:
    backend = object.__new__(DeepseekV32IndexerBackend)
    vars(backend)["vllm_config"] = vllm_config
    vars(backend).update(
        supports_varlen=indexer._supports_varlen_paged_mqa_logits(),
        use_flattening=backend._uses_flattening(),
    )
    return backend.get_cudagraph_support()


def _cudagraph_support(cls: type[AttentionBackend], vllm_config) -> AttentionCGSupport:
    """The CUDA graph support of a `cls` instance under `vllm_config`."""
    backend = object.__new__(cls)
    vars(backend)["vllm_config"] = vllm_config
    return backend.get_cudagraph_support()


@pytest.mark.cpu_test
def test_deepseek_rocm_adaptive_backends_support_varlen_full_graphs():
    adaptive_config = SimpleNamespace(
        speculative_config=SimpleNamespace(enable_adaptive_verification=True)
    )
    fixed_config = SimpleNamespace(
        speculative_config=SimpleNamespace(enable_adaptive_verification=False)
    )

    for backend_cls in (
        DeepseekV4ROCMAiterMLASparseBackend,
        DeepseekV4ROCMAiterSparseSWABackend,
        DeepseekV41ROCMAiterMLASparseBackend,
        DeepseekV41ROCMAiterSparseSWABackend,
    ):
        assert (
            _cudagraph_support(backend_cls, adaptive_config)
            == AttentionCGSupport.ALWAYS
        )
        assert (
            _cudagraph_support(backend_cls, fixed_config)
            == AttentionCGSupport.UNIFORM_BATCH
        )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("architecture", "backend_cls"),
    [
        ("DeepseekV4ForCausalLM", DeepseekV4IndexerBackend),
        ("DeepseekV41ForCausalLM", DeepseekV41IndexerBackend),
    ],
)
def test_deepseek_rocm_adaptive_indexer_support(
    monkeypatch: pytest.MonkeyPatch,
    architecture: str,
    backend_cls: type[DeepseekV4IndexerBackend],
):
    _mock_rocm_platform(monkeypatch)
    adaptive_config = _make_indexer_config(architecture=architecture, adaptive=True)
    fixed_config = _make_indexer_config(architecture=architecture, adaptive=False)

    assert backend_cls.supports_device_cpu_query_lens_mismatch()
    assert indexer._supports_deepseek_v4_flattened_device_query_lens(adaptive_config)
    assert backend_cls.prepare is DeepseekV32IndexerBackend.prepare
    assert indexer._use_flattening(adaptive_config)
    assert _indexer_cudagraph_support(adaptive_config) == AttentionCGSupport.ALWAYS
    assert not indexer._use_flattening(fixed_config)
    assert _indexer_cudagraph_support(fixed_config) == AttentionCGSupport.UNIFORM_BATCH


@pytest.mark.cpu_test
def test_deepseek_v41_rocm_fixed_k_path_is_unchanged(
    monkeypatch: pytest.MonkeyPatch,
):
    _mock_rocm_platform(monkeypatch)
    fixed_config = _make_indexer_config(
        architecture="DeepseekV41ForCausalLM", adaptive=False
    )

    for backend_cls in (
        DeepseekV41ROCMAiterMLASparseBackend,
        DeepseekV41ROCMAiterSparseSWABackend,
    ):
        assert (
            _cudagraph_support(backend_cls, fixed_config)
            == AttentionCGSupport.UNIFORM_BATCH
        )

    assert not indexer._use_flattening(fixed_config)
    assert _indexer_cudagraph_support(fixed_config) == AttentionCGSupport.UNIFORM_BATCH


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "architecture",
    ["DeepseekV32ForCausalLM", "GlmMoeDsaForCausalLM"],
)
def test_rocm_adaptive_indexer_flattening_rejects_other_architectures(
    monkeypatch: pytest.MonkeyPatch,
    architecture: str,
):
    _mock_rocm_platform(monkeypatch)
    adaptive_config = _make_indexer_config(architecture=architecture, adaptive=True)

    assert not indexer._supports_deepseek_v4_flattened_device_query_lens(
        adaptive_config
    )
    assert not indexer._use_flattening(adaptive_config)
    assert (
        _indexer_cudagraph_support(adaptive_config) == AttentionCGSupport.UNIFORM_BATCH
    )


@pytest.mark.cpu_test
def test_rocm_adaptive_indexer_preserves_single_request_uniform_path(
    monkeypatch: pytest.MonkeyPatch,
):
    backend = _make_indexer_backend(adaptive=True, capacity=8)

    class FakeUniformKernel:
        called = False

        def __call__(
            self,
            seq_lens,
            decode_seq_lens,
            block_table,
            expanded_block_table,
            decode_lens,
            num_decode_tokens,
            max_decode_len,
        ):
            self.called = True
            assert num_decode_tokens == 4
            assert block_table.stride(0) == expanded_block_table.stride(0) == 2
            decode_seq_lens[:max_decode_len] = torch.arange(
                seq_lens[0] - max_decode_len + 1,
                seq_lens[0] + 1,
                dtype=torch.int32,
            )
            expanded_block_table[:max_decode_len] = block_table[0]
            decode_lens[:max_decode_len] = 1

    fake_kernel = FakeUniformKernel()
    monkeypatch.setattr(indexer, "_PREPARE_UNIFORM_DECODE_KERNEL", fake_kernel)

    seq_lens, block_table, decode_lens, batch_size, requires_padding = (
        backend._prepare_decode_tensors(
            seq_lens=torch.tensor([10], dtype=torch.int32),
            block_table=torch.tensor([[1, 2]], dtype=torch.int32),
            decode_lens=torch.tensor([4], dtype=torch.int32),
            decode_lens_cpu=torch.tensor([4], dtype=torch.int32),
            query_start_loc=torch.tensor([0], dtype=torch.int32),
            num_decodes=1,
            num_decode_tokens=4,
            use_native=False,
            next_n=8,
            max_decode_len=4,
        )
    )

    assert fake_kernel.called
    torch.testing.assert_close(seq_lens, torch.tensor([7, 8, 9, 10], dtype=torch.int32))
    torch.testing.assert_close(
        block_table,
        torch.tensor([[1, 2], [1, 2], [1, 2], [1, 2]], dtype=torch.int32),
    )
    torch.testing.assert_close(decode_lens, torch.ones(4, dtype=torch.int32))
    assert batch_size == 4
    assert not requires_padding


@pytest.mark.cpu_test
def test_rocm_adaptive_indexer_replays_changed_allocations_with_stable_buffers():
    backend = _make_indexer_backend(adaptive=True)
    buffer_ptrs = (
        backend.decode_seq_lens_buffer.data_ptr(),
        backend.expanded_block_table_buffer.data_ptr(),
        backend.decode_lens_buffer.data_ptr(),
    )
    block_table = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int32)
    decode_lens_cpu = torch.tensor([4, 4, 0], dtype=torch.int32)

    first = backend._prepare_decode_tensors(
        seq_lens=torch.tensor([20, 20, 0], dtype=torch.int32),
        block_table=block_table,
        decode_lens=torch.tensor([7, 1, 0], dtype=torch.int32),
        decode_lens_cpu=decode_lens_cpu,
        query_start_loc=torch.tensor([0, 7, 8], dtype=torch.int32),
        num_decodes=3,
        num_decode_tokens=10,
        use_native=False,
        next_n=8,
        max_decode_len=4,
    )
    torch.testing.assert_close(
        first[0],
        torch.tensor([14, 15, 16, 17, 18, 19, 20, 20, 0, 0], dtype=torch.int32),
    )
    torch.testing.assert_close(
        first[1][:, 0],
        torch.tensor([1, 1, 1, 1, 1, 1, 1, 3, 0, 0], dtype=torch.int32),
    )

    second = backend._prepare_decode_tensors(
        seq_lens=torch.tensor([20, 20, 0], dtype=torch.int32),
        block_table=block_table,
        decode_lens=torch.tensor([1, 7, 0], dtype=torch.int32),
        decode_lens_cpu=decode_lens_cpu,
        query_start_loc=torch.tensor([0, 1, 8], dtype=torch.int32),
        num_decodes=3,
        num_decode_tokens=10,
        use_native=False,
        next_n=8,
        max_decode_len=4,
    )
    torch.testing.assert_close(
        second[0],
        torch.tensor([20, 14, 15, 16, 17, 18, 19, 20, 0, 0], dtype=torch.int32),
    )
    torch.testing.assert_close(
        second[1][:, 0],
        torch.tensor([1, 3, 3, 3, 3, 3, 3, 3, 0, 0], dtype=torch.int32),
    )
    torch.testing.assert_close(second[2], torch.ones(10, dtype=torch.int32))
    assert second[3:] == (10, False)
    assert buffer_ptrs == (
        backend.decode_seq_lens_buffer.data_ptr(),
        backend.expanded_block_table_buffer.data_ptr(),
        backend.decode_lens_buffer.data_ptr(),
    )
