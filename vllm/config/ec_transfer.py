# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import uuid
from dataclasses import field
from typing import Any, Literal, get_args

from vllm.config.utils import CompileFactors, config

ECProducer = Literal["ec_producer", "ec_both"]
ECConsumer = Literal["ec_consumer", "ec_both"]
ECRole = Literal[ECProducer, ECConsumer]


@config
class ECTransferConfig:
    """Configuration for distributed EC cache transfer."""

    ec_connector: str | None = None
    """The EC connector for vLLM to transmit EC caches between vLLM instances.

    Built-in options include `ECExampleConnector` (shared filesystem via
    safetensors) and `ECMooncakeConnector` (Mooncake TransferEngine RDMA;
    requires `mooncake-transfer-engine` and matching producer/consumer
    `ec_connector_extra_config`; see `mooncake_ec_connector` module docstring).
    Set `cross_encoder_cache` in Mooncake extra config to reuse shared
    Encoder outputs from Store before encoding, retaining P2P delivery.
    """

    engine_id: str | None = None
    """The engine id for EC transfers."""

    ec_buffer_device: str | None = "cuda"
    """The device used by ec connector to buffer the EC cache.
    Currently only support 'cuda'."""

    ec_buffer_size: float = 1e9
    """The buffer size for TorchDistributedConnector. Measured in number of
    bytes. Recommended value: 1e9 (about 1GB)."""

    ec_role: ECRole | None = None
    """Whether this vLLM instance produces, consumes EC cache, or both. Choices
    are 'ec_producer', 'ec_consumer', 'ec_both'."""

    ec_ip: str = "127.0.0.1"
    """The EC connector ip, used to build distributed connection."""

    ec_port: int = 14579
    """The EC connector port, used to build distributed connection."""

    ec_connector_extra_config: dict[str, Any] = field(default_factory=dict)
    """any extra config that the connector may need."""

    initial_weight_version: str | None = None
    """Opt into filesystem EC sharing by weight version. Set to the globally
    unique checkpoint ID loaded at startup. Pass the same kind of ID to
    finish_weight_update while paused. Never reuse an ID for different weights,
    even across runs sharing a directory. An unversioned update or manual
    reset isolates the engine until the next versioned update.
    """

    ec_connector_module_path: str | None = None
    """The Python module path to dynamically load the EC connector from.
    Only supported in V1."""

    mm_encoder_output_widths: dict[str, int] = field(default_factory=dict, init=False)
    """Per-token width of the encoder output for each modality, measured by EC
    producers at startup. It can exceed the LM embedding width (e.g. DeepStack).
    """

    def compile_factors(self) -> CompileFactors:
        """This config does not affect the compiled graph.

        If a field starts affecting it, return
        `get_compile_factors(self, ignored_factors)` with every other field in
        `ignored_factors`.
        """
        return {}

    def __post_init__(self) -> None:
        if self.initial_weight_version is not None:
            if self.ec_connector != "ECTieringConnector":
                raise ValueError("initial_weight_version requires ECTieringConnector")
            if not self.initial_weight_version.strip():
                raise ValueError("initial_weight_version must be non-empty")

        if self.engine_id is None:
            self.engine_id = str(uuid.uuid4())

        if self.ec_role is not None and self.ec_role not in get_args(ECRole):
            raise ValueError(
                f"Unsupported ec_role: {self.ec_role}. "
                f"Supported roles are {get_args(ECRole)}"
            )

        if self.ec_connector is not None and self.ec_role is None:
            raise ValueError(
                "Please specify ec_role when ec_connector "
                f"is set, supported roles are {get_args(ECRole)}"
            )

    @property
    def is_ec_transfer_instance(self) -> bool:
        return self.ec_connector is not None and self.ec_role in get_args(ECRole)

    @property
    def is_ec_producer(self) -> bool:
        return self.ec_connector is not None and self.ec_role in get_args(ECProducer)

    @property
    def is_ec_consumer(self) -> bool:
        return self.ec_connector is not None and self.ec_role in get_args(ECConsumer)

    @property
    def is_encode_only(self) -> bool:
        """Whether this instance encodes but does not run the language model.

        It allocates no KV cache either -- `GPUModelRunner.get_kv_cache_layer_configs`
        returns {} for it -- so it is the one role that can spend accelerator
        time and memory on frontend work.
        """
        return self.is_ec_producer and not self.is_ec_consumer

    def get_from_extra_config(self, key, default) -> Any:
        return self.ec_connector_extra_config.get(key, default)
