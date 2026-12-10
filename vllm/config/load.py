# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

from pydantic import Field, field_validator, model_validator

from vllm.config.utils import CompileFactors, config
from vllm.logger import init_logger

DEFAULT_SAFETENSORS_PREFETCH_NUM_THREADS = 8
DEFAULT_SAFETENSORS_PREFETCH_BLOCK_SIZE = 16 * 1024 * 1024
SafetensorsLoadStrategy: TypeAlias = Literal["lazy", "eager", "prefetch", "torchao"]

if TYPE_CHECKING:
    from vllm.model_executor.model_loader import LoadFormats
    from vllm.model_executor.model_loader.tensorizer import TensorizerConfig
else:
    LoadFormats = str
    TensorizerConfig = Any

logger = init_logger(__name__)


def parse_peer_addresses(peers: list[str] | str) -> list[tuple[str, int]]:
    """Parse `host:port` (or `[ipv6]:port`) peer addresses."""
    items = peers.split(",") if isinstance(peers, str) else peers
    addrs: list[tuple[str, int]] = []
    for item in (r.strip() for r in items if r.strip()):
        raw_host, sep, port_str = item.rpartition(":")
        bracketed = raw_host.startswith("[") and raw_host.endswith("]")
        host = raw_host[1:-1] if bracketed else raw_host
        bad = not host or "[" in host or "]" in host or (not bracketed and ":" in host)
        if not sep or bad:
            raise ValueError(f"Expected host:port peer address, got {item!r}")
        if not 1 <= (port := int(port_str)) <= 65535:
            raise ValueError(f"Peer port out of range (1-65535): {port}")
        addrs.append((host, port))
    return addrs


@config
class WeightSharingConfig:
    """Configuration for copying weights from live peer vLLM engines."""

    peers: list[str] = Field(default_factory=list)
    """Peer `host:base_port` addresses (list or comma-separated)."""
    ranks_per_node: int | None = Field(default=None, ge=1)
    """Global ranks per source node (defaults to visible device count)."""
    export: bool = True
    """Export post-processed weights after warmup for peers to copy."""
    port: int = Field(default=29700, ge=1, le=65535)
    """Base TCP port for this engine's in-process seed transport."""
    token_file: str | None = None
    """Path to shared-secret file (recommended mode `0600`)."""
    token: str | None = Field(default=None, repr=False)
    """Inline shared secret (mutually exclusive with `token_file`)."""
    fallback: bool = True
    """Fall back to disk when no peer can serve the weights."""
    timeout_s: float = Field(default=60.0, gt=0.0)
    """Control-plane socket timeout in seconds."""

    @field_validator("peers", mode="before")
    @classmethod
    def _parse_peers(cls, value: Any) -> Any:
        if isinstance(value, str):
            return [s.strip() for s in value.split(",") if s.strip()]
        return [] if value is None else value

    @model_validator(mode="after")
    def _validate(self) -> "WeightSharingConfig":
        parse_peer_addresses(self.peers)
        if self.token is not None and self.token_file is not None:
            raise ValueError("Specify at most one of `token` or `token_file`.")
        return self

    def compile_factors(self) -> CompileFactors:
        return {}

    def resolve_token(self) -> str:
        if self.token_file is not None:
            return Path(self.token_file).expanduser().read_text("utf-8").strip()
        return self.token.strip() if self.token is not None else ""


@config
class LoadConfig:
    """Configuration for loading the model weights."""

    load_format: str | LoadFormats = "auto"
    """
    The format of the model weights to load.

    - "auto" will try to load the weights in the safetensors format and fall
      back to the pytorch bin format if safetensors format is not available.
    - "pt" will load the weights in the pytorch bin format.
    - "safetensors" will load the weights in the safetensors format.
    - "instanttensor" will load the Safetensors weights on CUDA devices using
      InstantTensor, which enables distributed loading with pipelined prefetching
      and fast direct I/O.
    - "ipc_cache" will map post-quantized weights from a local weight cache
      daemon via CUDA IPC for fast engine restarts. Launch the daemon with
      `vllm preload` first.
    - "weight_sharing" copies weights from a peer engine over Mooncake RDMA.
    - "npcache" will load the weights in pytorch format and store a numpy cache
      to speed up the loading.
    - "dummy" will initialize the weights with random values, which is mainly
      for profiling.
    - "tensorizer" will use CoreWeave's tensorizer library for fast weight
      loading. See the Tensorize vLLM Model script in the Examples section for
      more information.
    - "runai_streamer" will load the Safetensors weights using Run:ai Model
      Streamer.
    - "runai_streamer_sharded" will load weights from pre-sharded checkpoint
      files using Run:ai Model Streamer.
    - "sharded_state" will load weights from pre-sharded checkpoint files,
      supporting efficient loading of tensor-parallel models.
    - "mistral" will load weights from consolidated safetensors files used by
      Mistral models.
    - "modelexpress" will load weights using ModelExpress.
    - Other custom values can be supported via plugins.
    """
    download_dir: str | None = None
    """Directory to download and load the weights, default to the default
    cache directory of Hugging Face."""
    safetensors_load_strategy: SafetensorsLoadStrategy | None = None
    """
    Specifies the loading strategy for safetensors weights.

    - None (default): Uses memory-mapped (lazy) loading. When an NFS
      filesystem is detected and the total checkpoint size fits within 90%
      of available RAM, prefetching is enabled automatically.
    - "lazy": Weights are memory-mapped from the file. This enables
      on-demand loading and is highly efficient for models on local storage.
      Unlike the default (None), auto-prefetch on NFS is not performed.
    - "eager": The entire file is read into CPU memory upfront before loading.
      This is recommended for models on network filesystems (e.g., Lustre, NFS)
      as it avoids inefficient random reads, significantly speeding up model
      initialization. However, it uses more CPU RAM.
    - "prefetch": Checkpoint files are read into the OS page cache before
      workers load them, speeding up the model loading phase. Useful on
      network or high-latency storage.
    - "torchao": Weights are loaded in upfront and then reconstructed
      into torchao tensor subclasses. This is used when the checkpoint
      was quantized using torchao and saved using safetensors.
      Needs `torchao >= 0.14.0`.
    """
    safetensors_prefetch_num_threads: int = Field(
        default=DEFAULT_SAFETENSORS_PREFETCH_NUM_THREADS, ge=1
    )
    """Number of worker threads used to prefetch safetensors checkpoint files
    into the OS page cache when safetensors prefetching is enabled."""
    safetensors_prefetch_block_size: int = Field(
        default=DEFAULT_SAFETENSORS_PREFETCH_BLOCK_SIZE, ge=1
    )
    """Read size in bytes for each safetensors checkpoint file prefetch."""
    model_loader_extra_config: dict | TensorizerConfig = Field(default_factory=dict)
    """Extra config for model loader. This will be passed to the model loader
    corresponding to the chosen load_format."""
    device: str | None = None
    """Device to which model weights will be loaded, default to
    device_config.device"""
    ignore_patterns: list[str] | str = Field(default_factory=lambda: ["original/**/*"])
    """The list of patterns to ignore when loading the model. Default to
    "original/**/*" to avoid repeated loading of llama's checkpoints."""
    use_tqdm_on_load: bool = True
    """Whether to enable tqdm for showing progress bar when loading model
    weights."""
    pt_load_map_location: str | dict[str, str] = "cpu"
    """
    The map location for loading pytorch checkpoint, to support loading
    checkpoints can only be loaded on certain devices like "cuda", this
    is equivalent to `{"": "cuda"}`. Another supported format is mapping
    from different devices like from GPU 1 to GPU 0: `{"cuda:1": "cuda:0"}`.
    Note that when passed from command line, the strings in dictionary
    need to be double quoted for json parsing. For more details, see
    the original doc for `map_location` parameter in [`torch.load`][] parameter.
    """
    shuffle_safetensors_files: bool = False
    """
    Whether to shuffle the safetensors checkpoint files during loading.
    When enabled, files are randomly shuffled based on the distributed rank,
    which can help with load balancing and improve weight loading speed in
    startup scenarios. This reduces I/O contention by ensuring different ranks
    load different files in a randomized order.
    Set to True to enable shuffling. Default is False.
    """
    weight_sharing_config: WeightSharingConfig | None = None
    """Configuration for copying weights from live peer vLLM engines."""

    def __post_init__(self) -> None:
        ws = self.weight_sharing_config
        if ws is not None and ws.peers and self.load_format == "auto":
            logger.info("Weight sharing peers set; using load_format='weight_sharing'.")
            self.load_format = "weight_sharing"

    def compile_factors(self) -> CompileFactors:
        """This config does not affect the compiled graph.

        If a field starts affecting it, return
        `get_compile_factors(self, ignored_factors)` with every other field in
        `ignored_factors`.
        """
        return {}

    @field_validator("load_format", mode="after")
    def _lowercase_load_format(cls, load_format: str) -> str:
        return load_format.lower()

    @field_validator("ignore_patterns", mode="after")
    def _validate_ignore_patterns(
        cls, ignore_patterns: list[str] | str
    ) -> list[str] | str:
        if ignore_patterns != ["original/**/*"] and len(ignore_patterns) > 0:
            logger.info(
                "Ignoring the following patterns when downloading weights: %s",
                ignore_patterns,
            )

        return ignore_patterns
