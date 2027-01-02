# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Mapping
from dataclasses import dataclass, field

from vllm.config.multimodal import MMHasherAlgorithm
from vllm.exceptions import VLLMValidationError
from vllm.inputs import MultiModalHashes

from ..cache import BaseMultiModalProcessorCache
from ..hasher import MultiModalHasher
from ..parse import MultiModalDataItems, MultiModalUUIDItems

_HF_MODALITY_PROCESSOR_KWARGS = {
    "image": "images_kwargs",
    "video": "videos_kwargs",
    "audio": "audio_kwargs",
}

# `media_io_kwargs` keys that affect how each modality is decoded. Video
# frames sent as a `video/jpeg` frame list are decoded with the image
# options, so those also apply to video items.
_MODALITY_MEDIA_IO_KWARGS = {
    "image": ("image",),
    "video": ("video", "image"),
    "audio": ("audio",),
}

# Domain tags for multimodal cache keys. Content-addressed digests and
# caller-chosen UUIDs share one string keyspace downstream
# (MultiModalProcessorCache, EncoderCacheManager, prefix-cache block keys),
# so every hash is prefixed with its source domain. Without the tags, a
# caller could set `uuid` to the content digest of a target media item and
# poison the cache for later callers that omit `uuid` (see #66422).
_MM_HASH_TAG_CONTENT = "content:"
_MM_HASH_TAG_UUID = "uuid:"

EPD_VIDEO_PARTITION_KEY = "_epd_video_partition"


@dataclass(slots=True)
class ProcessorInputs:
    """Represents the keyword arguments to
    [`vllm.multimodal.processing.BaseMultiModalProcessor.apply`][].
    """

    prompt: list[int]
    mm_data_items: MultiModalDataItems
    mm_uuid_items: MultiModalUUIDItems | None = None
    hf_processor_mm_kwargs: Mapping[str, object] = field(default_factory=dict)
    media_io_kwargs: Mapping[str, Mapping[str, object]] = field(default_factory=dict)

    cache: BaseMultiModalProcessorCache | None = None
    mm_hashes_override: MultiModalHashes | None = None

    def get_mm_hashes(
        self,
        model_id: str,
        hash_algorithm: MMHasherAlgorithm,
        *,
        bind_uuids_to_content: bool = False,
    ) -> MultiModalHashes:
        mm_data_items = self.mm_data_items
        mm_uuid_items = self.mm_uuid_items or {}

        mm_hashes = dict[str, list[str]]()
        hasher = MultiModalHasher

        for modality, data_items in mm_data_items.items():
            # Each cache entry represents one item from one modality. Keep
            # modality-scoped options out of unrelated entries, while
            # retaining flat processor kwargs because they are shared by HF.
            if modality in _HF_MODALITY_PROCESSOR_KWARGS:
                media_io_kwargs = {
                    key: self.media_io_kwargs[key]
                    for key in _MODALITY_MEDIA_IO_KWARGS[modality]
                    if self.media_io_kwargs.get(key)
                }
                scoped_key = _HF_MODALITY_PROCESSOR_KWARGS[modality]
                mm_processor_kwargs = {
                    key: value
                    for key, value in self.hf_processor_mm_kwargs.items()
                    if key not in _HF_MODALITY_PROCESSOR_KWARGS.values()
                    or key == scoped_key
                }
            else:
                # Unified modalities such as ``vision_chunk`` can contain
                # items originating from multiple media modalities. There is
                # no per-item origin metadata here, so preserve all factors.
                media_io_kwargs = dict(self.media_io_kwargs)
                mm_processor_kwargs = dict(self.hf_processor_mm_kwargs)

            hash_factors = {
                "media_io_kwargs": media_io_kwargs,
                "mm_processor_kwargs": mm_processor_kwargs,
            }
            hash_factors = {key: value for key, value in hash_factors.items() if value}
            has_hash_factors = bool(hash_factors)

            uuid_items = (
                mm_uuid_items[modality]
                if modality in mm_uuid_items
                else ([None] * len(data_items))
            )

            # For None entries, compute a hash; otherwise, use provided ID.
            hashes: list[str] = []
            for i, item in enumerate(data_items.get_all_items_for_hash()):
                uuid_item = uuid_items[i]

                if bind_uuids_to_content and uuid_item is not None:
                    if item is None:
                        raise VLLMValidationError(
                            f"multi_modal_uuids[{modality!r}][{i}] cannot be "
                            "used without media data when "
                            "mm_uuid_content_binding is enabled",
                            parameter="multi_modal_uuids",
                        )
                    hashes.append(
                        _MM_HASH_TAG_UUID
                        + hasher.hash_kwargs(
                            hash_algorithm,
                            model_id=model_id,
                            uuid=uuid_item,
                            **{modality: item},
                            **hash_factors,
                        )
                    )
                # NOTE: Even if a uuid_item is provided, model output depends
                # on the current modality's hash factors, so they are taken
                # into account.
                elif uuid_item is None or has_hash_factors:
                    # NOTE: use provided hash string to hash with kwargs
                    # if available for better performance.
                    item = uuid_item if uuid_item is not None else item
                    hashes.append(
                        _MM_HASH_TAG_CONTENT
                        + hasher.hash_kwargs(
                            hash_algorithm,
                            model_id=model_id,
                            **{modality: item},
                            **hash_factors,
                        )
                    )
                else:
                    # If there are no extra kwargs, use the client-provided UUID.
                    hashes.append(_MM_HASH_TAG_UUID + uuid_item)

            mm_hashes[modality] = hashes

        return mm_hashes
