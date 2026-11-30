# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_xpu(),
    reason="XPU sparse MLA backend",
)


def test_xpu_sparse_backend_uses_common_sparse_mla():
    """The XPU backend builds on the shared sparse-MLA classes, so it inherits
    `record_logical_topk_ready` (called unconditionally by `MLAAttention.forward`
    for sparse layers), index-group conversion and the HiSparse path."""
    from vllm.model_executor.layers.attention.sparse_mla_attention import (
        SparseMLACommonImpl,
        SparseMLACommonMetadata,
        SparseMLACommonMetadataBuilder,
    )
    from vllm.v1.attention.backends.mla.xpu_mla_sparse import (
        XPUMLASparseBackend,
        XPUMLASparseImpl,
    )

    assert issubclass(XPUMLASparseBackend.get_impl_cls(), SparseMLACommonImpl)
    assert issubclass(
        XPUMLASparseBackend.get_builder_cls(), SparseMLACommonMetadataBuilder
    )
    assert issubclass(XPUMLASparseBackend.get_metadata_cls(), SparseMLACommonMetadata)
    assert callable(XPUMLASparseImpl.record_logical_topk_ready)
    # No dense-MHA prefill on XPU: all tokens take the sparse MQA path.
    assert XPUMLASparseImpl.supports_dense_mha_prefill is False
