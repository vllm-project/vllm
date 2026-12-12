# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Roundtrip tests for multimodal serde used by the
token_in_token_out generate endpoint.
"""

import pytest
import torch
from pydantic import ValidationError

from vllm.entrypoints.anthropic.protocol import AnthropicMessagesRequest
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.entrypoints.scale_out.token_in_token_out.mm_features import (
    extract_mm_features,
    merge_mm_kwargs_items,
    mm_kwargs_from_features,
    rebuild_mm_placeholders,
)
from vllm.entrypoints.scale_out.token_in_token_out.mm_serde import (
    decode_mm_kwargs_item,
    encode_mm_kwargs_item,
)
from vllm.entrypoints.scale_out.token_in_token_out.protocol import (
    GenerateRequest,
    MultiModalFeatures,
    PlaceholderRangeInfo,
    RenderedGenerateRequest,
)
from vllm.inputs import MultiModalInput, mm_input
from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFieldElem,
    MultiModalFlatField,
    MultiModalKwargsItem,
    MultiModalKwargsItems,
    MultiModalSharedField,
    PlaceholderRange,
)


def test_mm_kwargs_item_roundtrip():
    """Full roundtrip test with all three field types and multiple dtypes."""
    e1 = MultiModalFieldElem(
        data=torch.zeros(1000, dtype=torch.bfloat16),
        field=MultiModalBatchedField(),
    )
    e2 = MultiModalFieldElem(
        data=torch.ones(100, dtype=torch.int32),
        field=MultiModalSharedField(batch_size=4),
    )
    e3 = MultiModalFieldElem(
        data=torch.randn(20, dtype=torch.float32),
        field=MultiModalFlatField(slices=[slice(0, 10), slice(10, 20)], dim=0),
    )

    item = MultiModalKwargsItem({"pixel_values": e1, "grid_thw": e2, "embeds": e3})
    encoded = encode_mm_kwargs_item(item)

    # Encoded result is a base64 string
    assert isinstance(encoded, str)

    decoded = decode_mm_kwargs_item(encoded)

    assert set(decoded.keys()) == {"pixel_values", "grid_thw", "embeds"}
    assert torch.equal(item["pixel_values"].data, decoded["pixel_values"].data)
    assert torch.equal(item["grid_thw"].data, decoded["grid_thw"].data)
    assert torch.equal(item["embeds"].data, decoded["embeds"].data)
    assert isinstance(decoded["pixel_values"].field, MultiModalBatchedField)
    assert isinstance(decoded["grid_thw"].field, MultiModalSharedField)
    assert isinstance(decoded["embeds"].field, MultiModalFlatField)


def test_mm_kwargs_item_none_data():
    """Roundtrip with None data field."""
    elem = MultiModalFieldElem(
        data=None,
        field=MultiModalSharedField(batch_size=2),
    )
    item = MultiModalKwargsItem({"empty": elem})
    encoded = encode_mm_kwargs_item(item)
    decoded = decode_mm_kwargs_item(encoded)

    assert decoded["empty"].data is None
    assert isinstance(decoded["empty"].field, MultiModalSharedField)


def test_mm_kwargs_item_nested_tensors():
    """Roundtrip with nested tensor data."""
    nested = [torch.randn(3, 4), torch.randn(5, 4)]
    elem = MultiModalFieldElem(
        data=nested,
        field=MultiModalBatchedField(),
    )
    item = MultiModalKwargsItem({"nested": elem})
    encoded = encode_mm_kwargs_item(item)
    decoded = decode_mm_kwargs_item(encoded)

    decoded_data = decoded["nested"].data
    assert len(decoded_data) == 2
    assert torch.equal(nested[0], decoded_data[0])
    assert torch.equal(nested[1], decoded_data[1])


def test_mm_features_with_kwargs_data():
    """Test that MultiModalFeatures can carry serialized tensor data."""
    elem = MultiModalFieldElem(
        data=torch.randn(5, 3, dtype=torch.float32),
        field=MultiModalBatchedField(),
    )
    item = MultiModalKwargsItem({"pixel_values": elem})
    encoded = encode_mm_kwargs_item(item)

    features = MultiModalFeatures(
        mm_hashes={"image": ["abc123"]},
        mm_placeholders={"image": [PlaceholderRangeInfo(offset=0, length=10)]},
        kwargs_data={"image": [encoded]},
    )

    # JSON roundtrip
    json_str = features.model_dump_json()
    features2 = MultiModalFeatures.model_validate_json(json_str)

    assert features2.mm_hashes == {"image": ["abc123"]}
    assert features2.kwargs_data is not None
    assert len(features2.kwargs_data["image"]) == 1

    decoded = decode_mm_kwargs_item(features2.kwargs_data["image"][0])
    assert torch.equal(elem.data, decoded["pixel_values"].data)


def _image_engine_input(
    *,
    pixel_keep_on_cpu: bool = False,
    grid_keep_on_cpu: bool = True,
) -> tuple[MultiModalInput, MultiModalFieldElem, MultiModalFieldElem]:
    pixel_values = MultiModalFieldElem(
        data=torch.randn(5, 3, dtype=torch.float32),
        field=MultiModalBatchedField(keep_on_cpu=pixel_keep_on_cpu),
    )
    image_grid_thw = MultiModalFieldElem(
        data=torch.tensor([[1, 24, 24]], dtype=torch.int32),
        field=MultiModalBatchedField(keep_on_cpu=grid_keep_on_cpu),
    )
    item = MultiModalKwargsItem(
        {"pixel_values": pixel_values, "image_grid_thw": image_grid_thw}
    )
    engine_input = mm_input(
        prompt_token_ids=[1, 2, 3],
        mm_kwargs={"image": [item]},
        mm_hashes={"image": ["abc123"]},
        mm_placeholders={"image": [PlaceholderRange(offset=0, length=1)]},
    )
    return engine_input, pixel_values, image_grid_thw


def test_render_extracts_metadata_fields_separately():
    """Render metadata contains CPU fields but excludes encoder inputs."""
    engine_input, pixel_values, image_grid_thw = _image_engine_input()

    features = extract_mm_features(engine_input)

    assert features is not None
    assert features.mm_metadata is not None
    features = MultiModalFeatures.model_validate_json(features.model_dump_json())
    assert features.mm_metadata is not None
    metadata = decode_mm_kwargs_item(features.mm_metadata["image"][0])
    assert set(metadata) == {"image_grid_thw"}
    assert torch.equal(metadata["image_grid_thw"].data, image_grid_thw.data)

    assert features.kwargs_data is not None
    full_data = decode_mm_kwargs_item(features.kwargs_data["image"][0])
    assert set(full_data) == {"pixel_values", "image_grid_thw"}
    assert torch.equal(full_data["pixel_values"].data, pixel_values.data)


def test_extract_without_kwargs_keeps_layout():
    """Layout-only callers get hashes and placeholders, no serialized tensors."""
    engine_input, _pixel_values, _image_grid_thw = _image_engine_input()

    full = extract_mm_features(engine_input)
    layout = extract_mm_features(engine_input, mm_payload="none")

    assert full is not None and layout is not None
    assert layout.kwargs_data is None
    assert layout.mm_metadata is None
    assert layout.mm_hashes == full.mm_hashes
    assert layout.mm_placeholders == full.mm_placeholders


def _mixed_engine_input(*, audio_keep_on_cpu: bool = False):
    engine_input, _pixel_values, _image_grid_thw = _image_engine_input()
    audio_item = MultiModalKwargsItem(
        {
            "input_features": MultiModalFieldElem(
                data=torch.randn(5, 3, dtype=torch.float32),
                field=MultiModalBatchedField(keep_on_cpu=audio_keep_on_cpu),
            )
        }
    )
    return mm_input(
        prompt_token_ids=[1, 2, 3],
        mm_kwargs={"image": engine_input["mm_kwargs"]["image"], "audio": [audio_item]},
        mm_hashes={"image": ["abc123"], "audio": ["def456"]},
        mm_placeholders={
            "image": [PlaceholderRange(offset=0, length=1)],
            "audio": [PlaceholderRange(offset=1, length=1)],
        },
    )


@pytest.mark.parametrize("audio_keep_on_cpu", [False, True])
def test_metadata_payload_matches_tensors_without_kwargs(audio_keep_on_cpu):
    """Only `kwargs_data` differs from a `tensors` render of the same input."""
    if audio_keep_on_cpu:
        engine_input = _mixed_engine_input(audio_keep_on_cpu=True)
    else:
        engine_input, _pixel_values, _image_grid_thw = _image_engine_input()

    full = extract_mm_features(engine_input, mm_payload="tensors")
    metadata_only = extract_mm_features(engine_input, mm_payload="metadata")

    assert full is not None and metadata_only is not None
    assert metadata_only.kwargs_data is None
    assert metadata_only.mm_metadata is not None
    assert metadata_only.mm_metadata == full.mm_metadata
    assert metadata_only.mm_hashes == full.mm_hashes
    assert metadata_only.mm_placeholders == full.mm_placeholders


def test_metadata_payload_requires_ec_or_remote_prefill_on_generate_not_render():
    """Render may produce metadata before the transfer parameters are known."""
    engine_input, _pixel_values, _image_grid_thw = _image_engine_input()
    features = extract_mm_features(engine_input, mm_payload="metadata")
    body: dict[str, object] = {
        "token_ids": [1, 2, 3],
        "features": features,
        "sampling_params": {},
    }

    rendered = RenderedGenerateRequest.model_validate(body)
    forwarded = rendered.model_dump(mode="json")

    with pytest.raises(ValidationError, match="require ec_transfer_params"):
        GenerateRequest.model_validate(forwarded)

    GenerateRequest.model_validate(
        {**forwarded, "ec_transfer_params": {"do_remote": True}}
    )
    request = GenerateRequest.model_validate(
        {**forwarded, "kv_transfer_params": {"do_remote_prefill": True}}
    )
    assert request.ec_transfer_params is None
    for invalid in (False, "true"):
        with pytest.raises(ValidationError, match="require ec_transfer_params"):
            GenerateRequest.model_validate(
                {**forwarded, "kv_transfer_params": {"do_remote_prefill": invalid}}
            )


def test_metadata_payload_rejects_modality_without_metadata():
    with pytest.raises(ValueError, match="requires metadata for every modality"):
        extract_mm_features(_mixed_engine_input(), mm_payload="metadata")


def test_prompt_features_preserve_items_with_no_cpu_metadata():
    """An empty item still refers to remote encoder output, not a local cache hit."""
    features = extract_mm_features(
        _mixed_engine_input(), mm_payload="metadata", include_empty_metadata=True
    )
    assert features is not None and features.kwargs_data is None
    kwargs = mm_kwargs_from_features(features)
    assert kwargs["audio"][0] is not None
    assert not kwargs["audio"][0]
    image = kwargs["image"][0]
    assert image is not None and "image_grid_thw" in image


@pytest.mark.parametrize(
    ("mm_payload", "has_kwargs"),
    [("tensors", True), ("none", False)],
)
def test_modality_without_metadata_nulls_mm_metadata(mm_payload, has_kwargs):
    """Metadata is complete or absent, so partial modalities still render."""
    features = extract_mm_features(_mixed_engine_input(), mm_payload=mm_payload)

    assert features is not None
    assert features.mm_metadata is None
    assert set(features.mm_hashes) == {"image", "audio"}
    if has_kwargs:
        assert features.kwargs_data is not None
        assert set(features.kwargs_data) == {"image", "audio"}
    else:
        assert features.kwargs_data is None


_MESSAGES = [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize(
    ("request_cls", "body"),
    [
        (ChatCompletionRequest, {"model": "m", "messages": _MESSAGES}),
        (CompletionRequest, {"model": "m", "prompt": "hi"}),
        (ResponsesRequest, {"model": "m", "input": "hi"}),
        (
            AnthropicMessagesRequest,
            {"model": "m", "max_tokens": 8, "messages": _MESSAGES},
        ),
    ],
)
def test_return_mm_kwargs_is_alias_for_mm_payload(request_cls, body):
    """Clients of the deprecated bool keep getting layout-only responses."""
    assert request_cls.model_validate(body).mm_payload == "tensors"

    for return_mm_kwargs, expected in [(False, "none"), (True, "tensors")]:
        request = request_cls.model_validate(
            {**body, "return_mm_kwargs": return_mm_kwargs}
        )
        assert request.mm_payload == expected

    explicit = request_cls.model_validate(
        {**body, "return_mm_kwargs": False, "mm_payload": "tensors"}
    )
    assert explicit.mm_payload == "tensors"

    assert (
        request_cls.model_validate({**body, "mm_payload": "metadata"}).mm_payload
        == "metadata"
    )

    with pytest.raises(ValidationError):
        request_cls.model_validate({**body, "mm_payload": "source"})


def test_extract_includes_declared_placeholder_metadata_fields():
    """EC placeholder metadata is kept even when keep_on_cpu is unset."""
    engine_input, _pixel_values, image_grid_thw = _image_engine_input(
        grid_keep_on_cpu=False
    )

    features = extract_mm_features(
        engine_input,
        metadata_fields_for=lambda modality: (
            {"image_grid_thw"} if modality == "image" else set()
        ),
    )

    assert features is not None
    assert features.mm_metadata is not None
    metadata = decode_mm_kwargs_item(features.mm_metadata["image"][0])
    assert set(metadata) == {"image_grid_thw"}
    assert torch.equal(metadata["image_grid_thw"].data, image_grid_thw.data)


def test_legacy_kwargs_only_generate_keeps_full_payload():
    """Old clients that omit mm_metadata still reconstruct full kwargs."""
    engine_input, pixel_values, image_grid_thw = _image_engine_input()
    rendered = extract_mm_features(engine_input)
    assert rendered is not None
    assert rendered.kwargs_data is not None

    features = MultiModalFeatures(
        mm_hashes=rendered.mm_hashes,
        mm_placeholders=rendered.mm_placeholders,
        kwargs_data=rendered.kwargs_data,
    )
    merged = mm_kwargs_from_features(features)
    item = merged["image"][0]
    assert item is not None
    assert set(item) == {"pixel_values", "image_grid_thw"}
    assert torch.equal(item["pixel_values"].data, pixel_values.data)
    assert torch.equal(item["image_grid_thw"].data, image_grid_thw.data)


def test_metadata_only_generate_requires_ec_transfer_params():
    engine_input, _, _ = _image_engine_input()
    rendered = extract_mm_features(engine_input)
    assert rendered is not None
    payload = {
        "token_ids": [1, 2, 3],
        "sampling_params": {"max_tokens": 1},
        "features": {
            "mm_hashes": rendered.mm_hashes,
            "mm_placeholders": {
                modality: [p.model_dump() for p in ranges]
                for modality, ranges in rendered.mm_placeholders.items()
            },
            "mm_metadata": rendered.mm_metadata,
        },
    }

    try:
        GenerateRequest.model_validate(payload)
        raise AssertionError("expected metadata-only request without EC to fail")
    except ValidationError as exc:
        assert "ec_transfer_params" in str(exc)

    payload["ec_transfer_params"] = {"image-hash": {"peer_host": "10.0.0.1"}}
    request = GenerateRequest.model_validate(payload)
    assert request.features is not None
    assert request.features.kwargs_data is None
    merged = mm_kwargs_from_features(request.features)
    item = merged["image"][0]
    assert item is not None
    assert set(item) == {"image_grid_thw"}


@pytest.mark.parametrize("modality", ["image", "video"])
@pytest.mark.parametrize(
    ("has_metadata", "has_ec"),
    [(True, False), (True, True), (False, False)],
    ids=["metadata-without-ec", "metadata-with-ec", "cache-hit-without-ec"],
)
def test_mixed_items_require_ec_only_for_metadata_only(
    modality: str, has_metadata: bool, has_ec: bool
):
    """A full item must not bypass the EC requirement for another item."""
    engine_input, _, image_grid_thw = _image_engine_input()
    rendered = extract_mm_features(engine_input)
    assert rendered is not None
    features = rendered.model_dump()
    metadata = (
        encode_mm_kwargs_item(
            MultiModalKwargsItem({f"{modality}_grid_thw": image_grid_thw})
        )
        if has_metadata
        else None
    )
    second_item = {
        "mm_hashes": "second-item",
        "mm_placeholders": {"offset": 2, "length": 1},
        "kwargs_data": None,
        "mm_metadata": metadata,
    }
    for key, value in second_item.items():
        features[key].setdefault(modality, []).append(value)
    payload = {
        "token_ids": [1, 2, 3],
        "sampling_params": {"max_tokens": 1},
        "features": features,
    }
    if has_ec:
        payload["ec_transfer_params"] = {"second-item": {"peer_host": "10.0.0.1"}}

    if has_metadata and not has_ec:
        with pytest.raises(ValidationError, match="ec_transfer_params"):
            GenerateRequest.model_validate(payload)
    else:
        GenerateRequest.model_validate(payload)


def test_kwargs_and_metadata_generate_does_not_require_ec():
    engine_input, pixel_values, image_grid_thw = _image_engine_input()
    rendered = extract_mm_features(engine_input)
    assert rendered is not None
    request = GenerateRequest.model_validate(
        {
            "token_ids": [1, 2, 3],
            "sampling_params": {"max_tokens": 1},
            "features": rendered.model_dump(),
        }
    )
    assert request.features is not None
    merged = mm_kwargs_from_features(request.features)
    item = merged["image"][0]
    assert item is not None
    assert set(item) == {"pixel_values", "image_grid_thw"}
    assert torch.equal(item["pixel_values"].data, pixel_values.data)
    assert torch.equal(item["image_grid_thw"].data, image_grid_thw.data)


def _referenced_item_features(metadata: dict | None) -> MultiModalFeatures:
    return MultiModalFeatures.model_validate(
        {
            "mm_hashes": {"image": ["ref", "cached"]},
            "mm_placeholders": {
                "image": [{"offset": 0, "length": 1}, {"offset": 2, "length": 1}]
            },
            "kwargs_refs": {
                "image": [
                    {
                        "uri": "s3://tensor-bucket/tenant/request/image-0",
                        "format": "safetensors-v1",
                        "nbytes": 1024,
                        "digest": "a" * 64,
                    },
                    None,
                ]
            },
            "mm_metadata": None
            if metadata is None
            else {
                "image": [encode_mm_kwargs_item(MultiModalKwargsItem(metadata)), None]
            },
        }
    )


def test_tensor_reference_loads_item_and_accepts_matching_metadata():
    _, pixel_values, image_grid_thw = _image_engine_input()
    loaded: list[tuple[str, str]] = []

    def load(modality, ref):
        loaded.append((modality, ref.uri))
        return MultiModalKwargsItem(
            {"pixel_values": pixel_values, "image_grid_thw": image_grid_thw}
        )

    features = _referenced_item_features({"image_grid_thw": image_grid_thw})
    with pytest.raises(ValueError, match="reference loader"):
        mm_kwargs_from_features(features)
    item, cached = mm_kwargs_from_features(features, reference_loader=load)["image"]

    assert loaded == [("image", "s3://tensor-bucket/tenant/request/image-0")]
    assert cached is None
    assert item is not None
    assert set(item) == {"pixel_values", "image_grid_thw"}
    assert item["pixel_values"] is pixel_values
    assert torch.equal(item["image_grid_thw"].data, image_grid_thw.data)


@pytest.mark.parametrize("change", ["value", "extra_field"])
def test_metadata_cannot_change_a_referenced_item(change):
    """Validated fields of a referenced item can't be overridden by metadata."""
    _, pixel_values, image_grid_thw = _image_engine_input()
    if change == "value":
        metadata = {
            "image_grid_thw": MultiModalFieldElem(
                data=image_grid_thw.data * 2, field=image_grid_thw.field
            )
        }
    else:
        metadata = {"image_grid_thw": image_grid_thw}

    def load(modality, ref):
        item = {"pixel_values": pixel_values}
        if change == "value":
            item["image_grid_thw"] = image_grid_thw
        return MultiModalKwargsItem(item)

    with pytest.raises(ValueError, match="doesn't match its kwargs_refs object"):
        mm_kwargs_from_features(
            _referenced_item_features(metadata), reference_loader=load
        )


def test_cache_hit_null_kwargs_keeps_metadata_slot():
    pixel_values = MultiModalFieldElem(
        data=torch.randn(5, 3, dtype=torch.float32),
        field=MultiModalBatchedField(),
    )
    image_grid_thw = MultiModalFieldElem(
        data=torch.tensor([[1, 24, 24]], dtype=torch.int32),
        field=MultiModalBatchedField(keep_on_cpu=True),
    )
    item = MultiModalKwargsItem(
        {"pixel_values": pixel_values, "image_grid_thw": image_grid_thw}
    )
    engine_input = mm_input(
        prompt_token_ids=[1, 2, 3, 4],
        mm_kwargs={"image": [item, None]},
        mm_hashes={"image": ["hit", "cached"]},
        mm_placeholders={
            "image": [
                PlaceholderRange(offset=0, length=1),
                PlaceholderRange(offset=2, length=1),
            ]
        },
    )

    features = extract_mm_features(engine_input)
    assert features is not None
    assert features.kwargs_data is not None
    assert features.mm_metadata is not None
    assert features.kwargs_data["image"][1] is None
    assert features.mm_metadata["image"][1] is None
    assert len(features.mm_metadata["image"]) == 2
    metadata = decode_mm_kwargs_item(features.mm_metadata["image"][0])
    assert torch.equal(metadata["image_grid_thw"].data, image_grid_thw.data)


def test_features_alignment_rejects_length_mismatch():
    try:
        MultiModalFeatures(
            mm_hashes={"image": ["a", "b"]},
            mm_placeholders={"image": [PlaceholderRangeInfo(offset=0, length=1)]},
        )
    except ValidationError:
        return
    raise AssertionError("expected placeholder length mismatch to fail")


def test_metadata_can_replace_or_extend_full_mm_data():
    """Metadata-only requests retain the fields required by the model."""
    metadata_elem = MultiModalFieldElem(
        data=torch.tensor([[1, 24, 24]], dtype=torch.int32),
        field=MultiModalBatchedField(keep_on_cpu=True),
    )
    metadata_item = MultiModalKwargsItem({"image_grid_thw": metadata_elem})
    pixel_elem = MultiModalFieldElem(
        data=torch.randn(5, 3),
        field=MultiModalBatchedField(),
    )
    full_item = MultiModalKwargsItem(
        {"pixel_values": pixel_elem, "image_grid_thw": metadata_elem}
    )

    assert merge_mm_kwargs_items(None, metadata_item) == metadata_item
    merged = merge_mm_kwargs_items(full_item, metadata_item)
    assert merged is not None
    assert set(merged) == {"pixel_values", "image_grid_thw"}


@pytest.mark.parametrize(
    "is_embed", [None, torch.tensor([True, False, True, True])], ids=["dense", "sparse"]
)
def test_placeholder_roundtrip(is_embed):
    """Placeholders must survive render -> JSON -> generate unchanged."""
    placeholders = {"image": [PlaceholderRange(1, 4, is_embed=is_embed)]}
    engine_input = mm_input(
        prompt_token_ids=[1, 2, 3, 4, 5],
        mm_kwargs=MultiModalKwargsItems({}),
        mm_hashes={"image": ["hash-0"]},
        mm_placeholders=placeholders,
    )
    features = extract_mm_features(engine_input)
    assert features is not None
    wire = MultiModalFeatures.model_validate_json(features.model_dump_json())
    assert rebuild_mm_placeholders(wire.mm_placeholders) == placeholders


def test_placeholder_rejects_mismatched_is_embed():
    with pytest.raises(ValidationError, match="is_embed"):
        PlaceholderRangeInfo(offset=0, length=4, is_embed=[True])


def test_metadata_cannot_change_field_settings_of_a_referenced_item():
    """Equal data with another field config keeps the loaded item's config."""
    _, pixel_values, image_grid_thw = _image_engine_input()
    assert image_grid_thw.field.keep_on_cpu
    gpu_grid = MultiModalFieldElem(
        data=image_grid_thw.data, field=MultiModalBatchedField(keep_on_cpu=False)
    )

    def load(modality, ref):
        return MultiModalKwargsItem(
            {"pixel_values": pixel_values, "image_grid_thw": image_grid_thw}
        )

    item, _ = mm_kwargs_from_features(
        _referenced_item_features({"image_grid_thw": gpu_grid}),
        reference_loader=load,
    )["image"]

    assert item is not None
    assert item["image_grid_thw"].field.keep_on_cpu
