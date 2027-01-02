# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import os
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import safetensors
import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.mla_attention import MLACommonMetadata
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.hashing import safe_hash
from vllm.utils.torch_utils import token_ids_to_tensor
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import get_reusable_prefix_length

if TYPE_CHECKING:
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)


def num_cached_tokens(
    num_prompt_tokens: int,
    block_size: int,
    num_hash_lookahead_tokens: int,
    is_store: bool,
) -> int:
    """Prompt prefix whose KV is stored or loaded.

    Its key adds the next `num_hash_lookahead_tokens`, which the draft KV of the
    prefix depends on. A load prompt is the cached prompt plus one generated
    token, so that token is left out.
    """
    return get_reusable_prefix_length(
        num_prompt_tokens if is_store else num_prompt_tokens - 1,
        num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        alignment_tokens=block_size,
    )


@dataclass(slots=True)
class ReqMeta:
    # Key tokens: the cached prefix and the lookahead tokens after it
    token_ids: torch.Tensor
    # Slot mappings of the cached prefix
    slot_mapping: torch.Tensor
    # Is store or load
    is_store: bool
    mm_hashes: list[str]

    @staticmethod
    def make_meta(
        token_ids: list[int],
        block_ids: list[int],
        block_size: int,
        is_store: bool,
        mm_hashes: list[str],
        num_hash_lookahead_tokens: int,
    ) -> "ReqMeta":
        valid_num_tokens = num_cached_tokens(
            len(token_ids), block_size, num_hash_lookahead_tokens, is_store
        )
        token_ids_tensor = torch.tensor(token_ids)[
            : valid_num_tokens + num_hash_lookahead_tokens
        ]
        block_ids_tensor = torch.tensor(block_ids)
        num_blocks = block_ids_tensor.shape[0]
        block_offsets = torch.arange(0, block_size)
        slot_mapping = (
            block_offsets.reshape((1, block_size))
            + block_ids_tensor.reshape((num_blocks, 1)) * block_size
        )
        slot_mapping = slot_mapping.flatten()[:valid_num_tokens]
        return ReqMeta(
            token_ids=token_ids_tensor,
            slot_mapping=slot_mapping,
            is_store=is_store,
            mm_hashes=mm_hashes,
        )


@dataclass
class ExampleConnectorMetadata(KVConnectorMetadata):
    requests: list[ReqMeta] = field(default_factory=list)

    def add_request(
        self,
        token_ids: list[int],
        block_ids: list[int],
        block_size: int,
        is_store: bool,
        mm_hashes: list[str],
        num_hash_lookahead_tokens: int,
    ) -> None:
        self.requests.append(
            ReqMeta.make_meta(
                token_ids,
                block_ids,
                block_size,
                is_store,
                mm_hashes,
                num_hash_lookahead_tokens,
            )
        )


class ExampleConnector(KVConnectorBase_V1):
    # NOTE: This is Simple debug implementation of the KV connector.
    # It save / load the KV cache to / from the disk.
    # It does extra work which will overwrite the existing prefix-cache in GPU
    # - to remove the overhead, need to add some "mask" in the ReqMeta class

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(
            vllm_config=vllm_config,
            role=role,
            kv_cache_config=kv_cache_config,
        )
        self._block_size = vllm_config.cache_config.block_size
        self._num_hash_lookahead_tokens = vllm_config.num_hash_lookahead_tokens
        self._requests_need_load: dict[str, Request] = {}
        self._storage_path = self._kv_transfer_config.get_from_extra_config(
            "shared_storage_path", "/tmp"
        )
        self._num_layers = (
            sum(len(group.layer_names) for group in kv_cache_config.kv_cache_groups)
            if kv_cache_config is not None
            else None
        )
        logger.info(self._kv_transfer_config)
        logger.info("Shared storage path is %s", self._storage_path)

    @staticmethod
    def _atomic_save_file(tensors: dict[str, torch.Tensor], filename: str) -> None:
        """Write a snapshot file via a unique temp file and atomic replace."""
        tmp = f"{filename}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        try:
            safetensors.torch.save_file(tensors, tmp)
            try:
                os.replace(tmp, filename)
            except OSError:
                # Only a lost race is tolerable: another writer already
                # published an identical snapshot, or a reader holds the
                # destination open (Windows). Any other I/O failure must
                # surface instead of silently dropping the write.
                if not os.path.exists(filename):
                    raise
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    def _mark_snapshot_complete(self, folder: str) -> None:
        """Record the expected layer count for a prompt's snapshot folder."""
        if self._num_layers is None:
            return
        manifest = os.path.join(folder, "manifest.json")
        if os.path.exists(manifest):
            return
        tmp = f"{manifest}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"num_layers": self._num_layers}, f)
            try:
                os.replace(tmp, manifest)
            except OSError:
                # Same rule as the layer files: tolerate a lost race only.
                if not os.path.exists(manifest):
                    raise
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        """Start loading the KV cache from the connector buffer to vLLM's
        paged KV buffer.

        Args:
            forward_context (ForwardContext): the forward context.
            **kwargs: additional arguments for the load operation

        Note:
            The number of elements in kv_caches and layer_names should be
            the same.

        """

        def inject_kv_into_layer(
            dst_kv_cache_layer: torch.Tensor,
            src_kv_cache: torch.Tensor,
            slot_mapping: torch.Tensor,
            attn_metadata: AttentionMetadata,
        ) -> None:
            """Inject the KV cache into the layer.

            Args:
                dst_kv_cache_layer (torch.Tensor): the destination KV cache layer,
                    a standardized [B, H, N, C] per-layer view (H == 1 for MLA).
                src_kv_cache (torch.Tensor): the source KV cache.
                slot_mapping (torch.Tensor): the slot mapping. In shape
                    [num_tokens].
                attn_metadata (AttentionMetadata): attention metadata for the
                    current forward pass.

            """
            # Deliberate bulk transfers in this reference connector.
            with gpu_sync_allowed():
                slot_mapping = slot_mapping.to(
                    dst_kv_cache_layer.device, non_blocking=True
                )
            if isinstance(attn_metadata, MLACommonMetadata):
                # [B, 1, N, C] -> [B * N, C]; slot_mapping indexes B * N slots.
                dst_kv_cache_layer = dst_kv_cache_layer.reshape(
                    -1, dst_kv_cache_layer.shape[-1]
                )
                dst_kv_cache_layer[slot_mapping, ...] = src_kv_cache
            else:
                block_idxs = slot_mapping // self._block_size
                offsets = slot_mapping % self._block_size
                dst_kv_cache_layer[block_idxs, :, offsets] = src_kv_cache

        # Get the metadata
        metadata: KVConnectorMetadata = self._get_connector_metadata()
        assert isinstance(metadata, ExampleConnectorMetadata)

        attn_metadata = forward_context.attn_metadata
        if attn_metadata is None:
            logger.warning("In connector.start_load_kv, but the attn_metadata is None")
            return

        # Load the KV for each request each layer
        for request in metadata.requests:
            if request.is_store:
                continue
            logger.info(
                "Inject KV cache of %d tokens to the paged memory",
                len(request.slot_mapping),
            )
            for layer_name in forward_context.no_compile_layers:
                layer = forward_context.no_compile_layers[layer_name]

                # Only process layers that have kv_cache
                # attribute (attention layers) Skip non-attention
                # layers like FusedMoEFactory/MLP etc.
                kv_cache_layer = getattr(layer, "kv_cache", None)
                if kv_cache_layer is None:
                    continue

                filename = self._generate_filename_debug(
                    layer_name, request.token_ids, request.mm_hashes
                )
                # Deliberate bulk load in this reference connector.
                with gpu_sync_allowed():
                    kv_cache_cpu = safetensors.torch.load_file(filename)["kv_cache"]
                    kv_cache = kv_cache_cpu.to(kv_cache_layer.device, non_blocking=True)
                if isinstance(attn_metadata, dict):
                    inject_kv_into_layer(
                        kv_cache_layer,
                        kv_cache,
                        request.slot_mapping,
                        attn_metadata[layer_name],
                    )

    def wait_for_layer_load(self, layer_name: str) -> None:
        """Blocking until the KV for a specific layer is loaded into vLLM's
        paged buffer.

        This interface will be useful for layer-by-layer pipelining.

        Args:
            layer_name: the name of that layer

        """
        return

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs: Any,
    ) -> None:
        """Start saving the KV cache of the layer from vLLM's paged buffer
        to the connector.

        Args:
            layer_name (str): the name of the layer.
            kv_layer (torch.Tensor): the paged KV buffer of the current
                layer in vLLM.
            attn_metadata (AttentionMetadata): the attention metadata.
            **kwargs: additional arguments for the save operation.

        """

        def extract_kv_from_layer(
            layer: torch.Tensor,
            slot_mapping: torch.Tensor,
        ) -> torch.Tensor:
            """Extract the KV cache from the layer.

            The layer is a standardized [B, H, N, C] per-layer view (H == 1 for MLA).
            """
            # Deliberate bulk transfer in this reference connector.
            with gpu_sync_allowed():
                slot_mapping = slot_mapping.to(layer.device, non_blocking=True)
            if isinstance(attn_metadata, MLACommonMetadata):
                # [B, 1, N, C] -> [B * N, C]; slot_mapping indexes B * N slots.
                return layer.reshape(-1, layer.shape[-1])[slot_mapping, ...]
            block_idxs = slot_mapping // self._block_size
            offsets = slot_mapping % self._block_size
            return layer[block_idxs, :, offsets]

        connector_metadata = self._get_connector_metadata()
        assert isinstance(connector_metadata, ExampleConnectorMetadata)
        folders: set[str] = set()
        for request in connector_metadata.requests:
            if request.is_store:
                filename = self._generate_filename_debug(
                    layer_name, request.token_ids, request.mm_hashes
                )
                folders.add(os.path.dirname(filename))
                kv_cache = extract_kv_from_layer(kv_layer, request.slot_mapping)
                with gpu_sync_allowed():
                    tensors = {"kv_cache": kv_cache.detach().cpu()}
                self._atomic_save_file(tensors, filename)
        for folder in folders:
            self._mark_snapshot_complete(folder)

    def wait_for_save(self):
        return

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        """Get number of new tokens that can be loaded from the
        external KV cache beyond the num_computed_tokens.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request

        Returns:
            the number of tokens that can be loaded from the
            external KV cache beyond what is already computed.

        """
        # NOTE: in this debug implementation, we assume that the prompt is
        # cached_prompt + newly_generated_single_token
        # Therefore, we use prompt_token_ids[:-1] to determine the folder name

        # NOTE: in current v1 scheduler, the num_computed_tokens is aligned
        # with the block granularity. And it expects the returned blocks and
        # num_computed_tokens to also be aligned with the block granularity.
        if not self._found_match_for_request(request):
            return 0, False

        logger.info("External Cache Hit!")

        # Now, first num_tokens_to_check tokens are hit, we need to prepare
        # the metadata for the worker connector to correctly load the KV
        num_tokens_to_check = num_cached_tokens(
            len(request.prompt_token_ids or []),
            self._block_size,
            self._num_hash_lookahead_tokens,
            is_store=False,
        )
        return num_tokens_to_check - num_computed_tokens, False

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        """Update KVConnector state after block allocation.

        If blocks were allocated, add to _requests_need_load,
        such that we load the KVs in the next forward pass.
        """
        if num_external_tokens > 0:
            self._requests_need_load[request.request_id] = request

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        """Build the connector metadata for this step.

        This function should NOT modify any fields in the scheduler_output.
        Also, calling this function will reset the state of the connector.

        Args:
            scheduler_output (SchedulerOutput): the scheduler output object.

        """
        meta = ExampleConnectorMetadata()

        total_need_load = 0
        for new_req in scheduler_output.scheduled_new_reqs:
            token_ids = new_req.prompt_token_ids or []
            mm_hashes = [f.identifier for f in new_req.mm_features]
            if new_req.req_id in self._requests_need_load:
                meta.add_request(
                    token_ids=token_ids,
                    block_ids=new_req.block_ids[0],
                    block_size=self._block_size,
                    is_store=False,
                    mm_hashes=mm_hashes,
                    num_hash_lookahead_tokens=self._num_hash_lookahead_tokens,
                )
                total_need_load += 1
            else:
                # NOTE: here, we set the store and load being exclusive,
                # but a single request can have both store and load.
                # NOTE(rob): for this debug implementation, we only cache
                # the original prompt tokens.
                if not self._found_match_for_prompt(token_ids, mm_hashes):
                    meta.add_request(
                        token_ids=token_ids,
                        block_ids=new_req.block_ids[0],
                        block_size=self._block_size,
                        is_store=True,
                        mm_hashes=mm_hashes,
                        num_hash_lookahead_tokens=self._num_hash_lookahead_tokens,
                    )

        assert total_need_load == len(self._requests_need_load)
        self._requests_need_load.clear()
        return meta

    # ==============================
    # Helper functions
    # ==============================

    def _found_match_for_request(
        self,
        request: "Request",
    ) -> bool:
        """Check if the cache is hit for the request."""
        return self._found_match_for_prompt(
            request.prompt_token_ids or [],
            [f.identifier for f in request.mm_features],
        )

    def _found_match_for_prompt(
        self,
        prompt_token_ids: Sequence[int],
        mm_hashes: list[str],
    ) -> bool:
        num_tokens_to_check = num_cached_tokens(
            len(prompt_token_ids),
            self._block_size,
            self._num_hash_lookahead_tokens,
            is_store=False,
        )
        num_key_tokens = num_tokens_to_check + self._num_hash_lookahead_tokens
        foldername = self._generate_foldername_debug(
            token_ids_to_tensor(prompt_token_ids)[:num_key_tokens],
            mm_hashes,
            create_folder=False,
        )
        if not os.path.isdir(foldername):
            return False
        manifest = os.path.join(foldername, "manifest.json")
        if not os.path.isfile(manifest):
            return False
        try:
            with open(manifest, encoding="utf-8") as f:
                expected_layers = int(json.load(f)["num_layers"])
        except (OSError, ValueError, KeyError, TypeError):
            return False
        if expected_layers <= 0:
            return False
        layer_files = [e for e in os.listdir(foldername) if e.endswith(".safetensors")]
        return len(layer_files) >= expected_layers

    def _generate_foldername_debug(
        self,
        token_ids: torch.Tensor,
        mm_hashes: list[str],
        create_folder=False,
    ) -> str:
        """Generate a folder name based on the hash of the bytes of the input
        ids.
        """
        token_bytes = token_ids.numpy().tobytes()
        # Add mm_hashes to the bytes being hashed to avoid path traversal and
        # to create a canonical key.
        if mm_hashes:
            mm_str = "-".join(mm_hashes)
            token_bytes += mm_str.encode("utf-8")
        input_ids_hash = safe_hash(token_bytes, usedforsecurity=False).hexdigest()

        foldername = os.path.join(self._storage_path, input_ids_hash)
        if create_folder:
            os.makedirs(foldername, exist_ok=True)
        return foldername

    def _generate_filename_debug(
        self,
        layer_name: str,
        token_ids: torch.Tensor,
        mm_hashes: list[str],
    ) -> str:
        """Generate a file name based on the layer name and the hash
        of the bytes of the input ids.
        """
        foldername = self._generate_foldername_debug(
            token_ids, mm_hashes=mm_hashes, create_folder=True
        )
        return os.path.join(foldername, f"{layer_name}.safetensors")
