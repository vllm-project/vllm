# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ast
from pathlib import Path

import msgspec
import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
    metadata as mooncake_metadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
    mooncake_connector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
    protocol as mooncake_protocol,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.protocol import (
    MooncakeLeaseHeartbeat,
    MooncakeXferMetadata,
    MooncakeXferResponse,
    MooncakeXferResponseStatus,
)

# Wire contract for the Mooncake P2P push protocol. Field order, wire name,
# type, and default define what peers decode against: intentional wire changes
# show up as edits to these tables, and accidental drift fails here.
EXPECTED_METADATA_SCHEMA = [
    ("remote_hostname", "str", "required"),
    ("remote_port", "int", "required"),
    ("remote_tp_size", "int", "required"),
    ("remote_tp_rank", "int", "required"),
    ("req_blocks", "dict[str, tuple[str, list[list[int]]]]", "required"),
    ("kv_caches_base_addr", "list[int]", "required"),
    ("block_lens", "list[int]", "required"),
    ("kv_block_lens", "list[int]", "required"),
    ("registered_layer_names", "list[str]", "factory=list"),
    ("registered_layer_indices", "list[int]", "factory=list"),
    ("registered_group_indices", "list[int]", "factory=list"),
    ("registered_shared_group_ids", "list[list[int]]", "factory=list"),
    ("registered_row_offsets", "list[int]", "factory=list"),
    ("remote_pp_size", "int", "default=1"),
    ("physical_blocks_per_logical", "int", "default=1"),
    ("producer_cache_replicated", "bool", "default=False"),
    ("layout_id", "int", "default=0"),
    ("requires_draft_context_kv", "bool", "default=False"),
    ("read_lease_timeout_s", "float | None", "default=None"),
    ("remote_engine_id", "str", "default=''"),
    ("remote_pp_rank", "int", "default=0"),
    ("remote_pcp_rank", "int", "default=0"),
    ("remote_pcp_size", "int", "default=1"),
    ("cache_specs", "dict[str, str]", "factory=dict"),
    ("logical_block_size", "int", "default=0"),
    ("kernel_block_size", "int", "default=0"),
    ("protocol_version", "int", "default=0"),
    ("req_num_external_tokens", "dict[str, int]", "factory=dict"),
]

EXPECTED_RESPONSE_SCHEMA = [
    ("status", "MooncakeXferResponseStatus", "required"),
    ("ok_reqs", "list[str] | None", "default=None"),
    ("err_reqs", "list[str] | None", "default=None"),
    ("err_msg", "str | None", "default=None"),
    ("metadata", str(MooncakeXferMetadata | None), "default=None"),
    ("layout_id", "int", "default=0"),
    ("covered_layers", "list[str]", "factory=list"),
    ("kv_checksums", "dict[str, bytes] | None", "default=None"),
]

EXPECTED_LEASE_HEARTBEAT_SCHEMA = [
    ("lease_transfer_ids", "list[str]", "factory=list"),
]

_MOONCAKE_PKG = "vllm.distributed.kv_transfer.kv_connector.v1.mooncake"


def _default_of(field: msgspec.structs.FieldInfo) -> str:
    if field.required:
        return "required"
    if field.default_factory is not msgspec.NODEFAULT:
        return f"factory={field.default_factory.__name__}"
    return f"default={field.default!r}"


def _type_name(tp: object) -> str:
    # Plain classes render as "<class 'str'>"; subscripts and unions read best
    # as their own repr.
    return tp.__name__ if isinstance(tp, type) else str(tp)


def _schema(struct: type[msgspec.Struct]) -> list[tuple[str, str, str]]:
    return [
        (field.name, _type_name(field.type), _default_of(field))
        for field in msgspec.structs.fields(struct)
    ]


def _in_package_imports(module_path: Path) -> set[str]:
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == _MOONCAKE_PKG or alias.name.startswith(
                    f"{_MOONCAKE_PKG}."
                ):
                    imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                imports.add(f".{node.module or ''}")
            elif node.module and (
                node.module == _MOONCAKE_PKG
                or node.module.startswith(f"{_MOONCAKE_PKG}.")
            ):
                imports.add(node.module)
    return imports


def test_xfer_metadata_schema_is_unchanged():
    assert _schema(MooncakeXferMetadata) == EXPECTED_METADATA_SCHEMA


def test_xfer_response_schema_is_unchanged():
    assert _schema(MooncakeXferResponse) == EXPECTED_RESPONSE_SCHEMA


def test_lease_heartbeat_schema_is_unchanged():
    assert _schema(MooncakeLeaseHeartbeat) == EXPECTED_LEASE_HEARTBEAT_SCHEMA


@pytest.mark.parametrize(
    "struct",
    [MooncakeXferMetadata, MooncakeXferResponse, MooncakeLeaseHeartbeat],
    ids=lambda c: c.__name__,
)
def test_wire_configuration_is_unchanged(struct: type[msgspec.Struct]):
    config = struct.__struct_config__
    # All wire messages omit defaults and are map-encoded (untagged), so
    # decoding relies on the exact field names listed in the tables above.
    assert config.omit_defaults is True
    assert config.tag is None
    assert config.tag_field is None
    assert config.array_like is False
    # A peer on a newer vLLM may send fields this side does not know yet;
    # rejecting them would break a mixed-version P/D pair during rolling
    # upgrades (and heartbeats rely on skipping pull metadata fields).
    assert config.forbid_unknown_fields is False
    assert all(
        field.name == field.encode_name for field in msgspec.structs.fields(struct)
    )


def test_xfer_response_status_values_are_unchanged():
    assert [(status.name, int(status)) for status in MooncakeXferResponseStatus] == [
        ("FINISH", 0),
        ("CONTINUE", 1),
        ("ERROR", 2),
        ("LAYOUT_MISS", 3),
    ]


def test_lease_heartbeat_shared_channel_wire_compat():
    """Pull payloads share P's side channel and must decode as empty heartbeats."""
    encoder = msgspec.msgpack.Encoder()
    heartbeat_decoder = msgspec.msgpack.Decoder(MooncakeLeaseHeartbeat)

    pull_payload = encoder.encode(
        MooncakeXferMetadata(
            remote_hostname="127.0.0.1",
            remote_port=5555,
            remote_tp_size=1,
            remote_tp_rank=0,
            req_blocks={"req-1": ("xfer-1", [[0, 1]])},
            kv_caches_base_addr=[1024],
            block_lens=[4096],
            kv_block_lens=[4096],
        )
    )
    assert heartbeat_decoder.decode(pull_payload).lease_transfer_ids == []

    hb = MooncakeLeaseHeartbeat(lease_transfer_ids=["xfer-1", "xfer-2"])
    assert heartbeat_decoder.decode(encoder.encode(hb)) == hb


def test_mooncake_connector_reexports_moved_symbols():
    """Keep all moved definitions importable from mooncake_connector."""
    metadata_names = (
        "ReqId",
        "TransferId",
        "WorkerKey",
        "PushReqMeta",
        "PullReqMeta",
        "SendBlockMeta",
        "LeaseHeartbeat",
        "MooncakeConnectorMetadata",
        "_get_kv_lease_duration",
        "_use_layerwise",
        "_get_layerwise_transfer_interval",
    )
    protocol_names = (
        "MooncakeXferMetadata",
        "MooncakeXferResponseStatus",
        "MooncakeXferResponse",
        "MooncakeLeaseHeartbeat",
    )
    for name in metadata_names:
        assert getattr(mooncake_connector, name) is getattr(mooncake_metadata, name)
    for name in protocol_names:
        assert getattr(mooncake_connector, name) is getattr(mooncake_protocol, name)


def test_metadata_and_protocol_import_dag():
    """Enforce RFC #62243 leaf/one-way import boundaries for PR 1 modules."""
    assert mooncake_metadata.__file__ is not None
    assert mooncake_protocol.__file__ is not None

    assert _in_package_imports(Path(mooncake_metadata.__file__)) == set()
    assert _in_package_imports(Path(mooncake_protocol.__file__)) == {
        f"{_MOONCAKE_PKG}.metadata"
    }
