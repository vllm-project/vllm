# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Rust frontend decodes KV connector stats into fixed structs and ignores
keys it does not know, so a counter added only on the Python side is silently
missing from its `/metrics`. Keep the two in sync."""

from pathlib import Path

import pytest
import regex as re

from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.stats import (
    HiSparseKVConnectorStats,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.stats import (
    MooncakeKVConnectorStats,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.stats import (
    NixlKVConnectorStats,
)

pytestmark = pytest.mark.cpu_test

RUST_KV_CONNECTOR_METRICS = (
    Path(__file__).resolve().parents[4]
    / "rust"
    / "src"
    / "metrics"
    / "src"
    / "scheduler"
    / "kv_connector"
)


def _rust_struct_fields(file_name: str, struct_name: str) -> set[str]:
    source = (RUST_KV_CONNECTOR_METRICS / file_name).read_text()
    body = re.search(
        rf"pub struct {struct_name} \{{(.*?)\n\}}", source, flags=re.DOTALL
    )
    assert body is not None, f"{struct_name} not found in {file_name}"
    return set(re.findall(r"^\s*pub (\w+):", body.group(1), flags=re.MULTILINE))


@pytest.mark.parametrize(
    ("stats_cls", "rust_file", "rust_struct"),
    [
        (NixlKVConnectorStats, "nixl.rs", "NixlStats"),
        (MooncakeKVConnectorStats, "mooncake.rs", "MooncakeTransferStats"),
        (HiSparseKVConnectorStats, "hisparse.rs", "HiSparseStats"),
    ],
)
def test_stats_keys_match_rust_frontend(
    stats_cls: type[KVConnectorStats], rust_file: str, rust_struct: str
):
    python_keys = set(stats_cls().data)
    rust_fields = _rust_struct_fields(rust_file, rust_struct)
    assert python_keys == rust_fields, (
        f"{stats_cls.__name__} and the Rust frontend's {rust_struct} differ. "
        f"Only in Python: {sorted(python_keys - rust_fields)}. "
        f"Only in Rust: {sorted(rust_fields - python_keys)}. "
        f"Add the field and its metric in rust/src/metrics/src/scheduler/"
        f"kv_connector/{rust_file} (with #[serde(default)] for a new key)."
    )
