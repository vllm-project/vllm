# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import uuid
from dataclasses import field
from typing import TYPE_CHECKING, Any, Literal, get_args

import torch

from vllm.config.utils import CompileFactors, config

if TYPE_CHECKING:
    from vllm.config.model import ModelConfig

ECProducer = Literal["ec_producer", "ec_both"]
ECConsumer = Literal["ec_consumer", "ec_both"]
ECRole = Literal[ECProducer, ECConsumer]

# Connectors that use the CPU shared region and therefore read ec_cpu_bytes.
_EC_CPU_CONNECTORS = ("ECCPUConnector", "ECTieringConnector")


@config
class ECTransferConfig:
    """Configuration for distributed EC cache transfer."""

    ec_connector: str | None = None
    """The EC connector for vLLM to transmit EC caches between vLLM instances.

    Built-in options include `ECExampleConnector` (shared filesystem via
    safetensors) and `ECMooncakeConnector` (Mooncake TransferEngine RDMA;
    requires `mooncake-transfer-engine` and matching producer/consumer
    `ec_connector_extra_config`; see the `ec_connector.mooncake.connector`
    module docstring).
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

    def verify_with_model_config(self, model_config: "ModelConfig") -> None:
        """Validate `ec_cpu_bytes` before the scheduler or workers start.

        Both CPU-backed connectors require this value: `ECTieringConnector`
        delegates to `ECCPUScheduler`, which creates the CPU shared region even
        when no secondary tier is configured. Validate it here so a missing or
        malformed size fails during config initialization instead of at
        `/dev/shm` setup.
        """
        if self.ec_connector not in _EC_CPU_CONNECTORS:
            return

        missing = object()
        cpu_bytes = self.ec_connector_extra_config.get("ec_cpu_bytes", missing)
        if cpu_bytes is missing:
            raise ValueError(
                "ec_cpu_bytes must be specified in ec_connector_extra_config"
            )

        if isinstance(cpu_bytes, float) and not cpu_bytes.is_integer():
            raise ValueError(
                "ec_cpu_bytes must be specified as an integer byte count in "
                "ec_connector_extra_config"
            )

        try:
            cpu_bytes = int(cpu_bytes)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "ec_cpu_bytes must be specified as an integer byte count in "
                "ec_connector_extra_config"
            ) from error
        if cpu_bytes <= 0:
            raise ValueError(f"ec_cpu_bytes must be positive, got {cpu_bytes}")

        block_size_bytes = (
            model_config.get_inputs_embeds_size()
            * torch.empty(0, dtype=model_config.dtype).element_size()
        )
        if cpu_bytes < block_size_bytes:
            raise ValueError(
                f"ec_cpu_bytes ({cpu_bytes}) is smaller than one encoder block "
                f"({block_size_bytes} bytes)"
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
