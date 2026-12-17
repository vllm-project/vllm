# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.model_executor.layers.resampler import (
    AxisCached2DPosEmbed,
    get_2d_sincos_pos_embed,
)
from vllm.model_executor.models.minicpmv import MiniCPMV2_6, Resampler2_5
from vllm.model_executor.models.minicpmv4_6 import (
    MiniCPMV4_6ForConditionalGeneration,
    _expand_flags,
    _select_vision_items,
    _vision_downsample_mode,
)

pytestmark = pytest.mark.skip_global_cleanup


def make_model() -> MiniCPMV2_6:
    return object.__new__(MiniCPMV2_6)  # type: ignore[type-abstract]  # protocol attrs unset


def new_model_4_6() -> MiniCPMV4_6ForConditionalGeneration:
    return object.__new__(
        MiniCPMV4_6ForConditionalGeneration  # type: ignore[type-abstract]  # protocol attrs unset
    )


def make_model_4_6(
    monkeypatch: pytest.MonkeyPatch,
) -> MiniCPMV4_6ForConditionalGeneration:
    monkeypatch.setattr(
        MiniCPMV4_6ForConditionalGeneration,
        "_process_vision_input",
        lambda self, vision_input, use_vit_merger=None: [vision_input["image_embeds"]],
    )
    return new_model_4_6()


def test_video_embeds_reach_the_vision_parser():
    embeds = torch.arange(32, dtype=torch.float32).reshape(1, 4, 8)

    modalities = make_model()._parse_and_validate_multimodal_inputs(video_embeds=embeds)

    video_input = modalities["videos"]
    assert video_input is not None
    assert video_input["type"] == "image_embeds"
    assert torch.equal(video_input["image_embeds"], embeds)


def test_video_embeds_are_embedded_by_4_6(monkeypatch):
    embeds = torch.arange(32, dtype=torch.float32).reshape(1, 4, 8)

    embeddings = make_model_4_6(monkeypatch).embed_multimodal(video_embeds=embeds)

    assert len(embeddings) == 1
    assert torch.equal(embeddings[0], embeds)


def test_image_and_video_embeds_stay_in_their_own_modality():
    image_embeds = torch.zeros(1, 4, 8)
    video_embeds = torch.ones(1, 4, 8)

    modalities = make_model()._parse_and_validate_multimodal_inputs(
        image_embeds=image_embeds,
        video_embeds=video_embeds,
    )

    image_input = modalities["images"]
    video_input = modalities["videos"]
    assert image_input is not None
    assert video_input is not None
    assert torch.equal(image_input["image_embeds"], image_embeds)
    assert torch.equal(video_input["image_embeds"], video_embeds)


class TestPerItemMergerFlags:
    """The merger flag is per request but items from several requests can be
    batched together, so it has to be applied per item."""

    def test_expand_flags_broadcasts_a_single_value(self):
        assert _expand_flags(None, 3) == [None, None, None]
        assert _expand_flags(torch.tensor([True]), 3) == [True, True, True]
        assert _expand_flags(True, 2) == [True, True]

    def test_expand_flags_keeps_per_item_values(self):
        flags = [torch.tensor([True]), torch.tensor([False])]

        assert _expand_flags(flags, 2) == [True, False]

    def test_expand_flags_falls_back_on_a_shape_mismatch(self):
        # Too many values to map onto the items: keep one decision for the
        # batch rather than failing the request.
        assert _expand_flags([True, False, True], 2) == [True, True]

    def test_vision_downsample_mode(self):
        assert _vision_downsample_mode(None) is None
        assert _vision_downsample_mode(True) == "16x"
        assert _vision_downsample_mode(False) == "4x"

    def test_select_vision_items_slices_by_item(self):
        # 3 items holding 2, 1 and 2 slices; one channel, one patch, width 4.
        pixel_values = [torch.full((1, 1, 4), float(i)) for i in range(5)]
        tgt_sizes = torch.arange(10, dtype=torch.long).reshape(5, 2)
        image_input = {
            "pixel_values": pixel_values,
            "tgt_sizes": tgt_sizes,
            "num_slices": torch.tensor([2, 1, 2]),
        }

        selected = _select_vision_items(image_input, [2], [2, 1, 2])

        assert len(selected["pixel_values"]) == 2
        assert bool(selected["pixel_values"][0][0, 0, 0] == 3.0)
        assert bool(selected["pixel_values"][1][0, 0, 0] == 4.0)
        assert selected["num_slices"].tolist() == [2]
        assert torch.equal(selected["tgt_sizes"], tgt_sizes[3:5])

    def test_select_vision_items_preserves_order(self):
        pixel_values = [torch.full((1, 1, 4), float(i)) for i in range(3)]
        image_input = {
            "pixel_values": pixel_values,
            "tgt_sizes": torch.zeros(3, 2, dtype=torch.long),
            "num_slices": torch.tensor([1, 1, 1]),
        }

        selected = _select_vision_items(image_input, [2, 0], [1, 1, 1])

        assert selected["num_slices"].tolist() == [1, 1]
        assert bool(selected["pixel_values"][0][0, 0, 0] == 2.0)
        assert bool(selected["pixel_values"][1][0, 0, 0] == 0.0)

    def test_process_vision_input_applies_flags_per_item(self, monkeypatch):
        calls: list[str | None] = []

        def fake_get_vision_hidden_states(self, data, downsample_mode=None):
            calls.append(downsample_mode)
            tag = 1.0 if downsample_mode == "16x" else 0.0
            return [torch.full((1,), tag) for _ in data["pixel_values"]]

        monkeypatch.setattr(
            MiniCPMV4_6ForConditionalGeneration,
            "get_vision_hidden_states",
            fake_get_vision_hidden_states,
        )
        model = new_model_4_6()

        image_input = {
            "type": "pixel_values",
            "pixel_values": [torch.zeros(1, 1, 4) for _ in range(3)],
            "tgt_sizes": torch.zeros(3, 2, dtype=torch.long),
            "num_slices": torch.tensor([1, 1, 1]),
        }

        result = model._process_vision_input(
            image_input,
            use_vit_merger=[
                torch.tensor([True]),
                torch.tensor([False]),
                torch.tensor([True]),
            ],
        )

        # Each item keeps its own mode even though they share one call.
        assert [float(r[0]) for r in result] == [1.0, 0.0, 1.0]
        # Mixed flags are encoded as separate groups, not one collapsed batch.
        assert calls == ["16x", "4x"]

    def test_process_vision_input_uses_one_group_for_uniform_flags(self, monkeypatch):
        calls: list[str | None] = []

        def fake_get_vision_hidden_states(self, data, downsample_mode=None):
            calls.append(downsample_mode)
            return [torch.zeros(1) for _ in data["pixel_values"]]

        monkeypatch.setattr(
            MiniCPMV4_6ForConditionalGeneration,
            "get_vision_hidden_states",
            fake_get_vision_hidden_states,
        )
        model = new_model_4_6()

        image_input = {
            "type": "pixel_values",
            "pixel_values": [torch.zeros(1, 1, 4) for _ in range(2)],
            "tgt_sizes": torch.zeros(2, 2, dtype=torch.long),
            "num_slices": torch.tensor([1, 1]),
        }

        model._process_vision_input(image_input, use_vit_merger=torch.tensor([True]))

        # The common case still makes a single encoder call.
        assert calls == ["16x"]


def _dense_pos_embed(embed_dim: int, tgt_h: int, tgt_w: int) -> torch.Tensor:
    dense = get_2d_sincos_pos_embed(embed_dim, (tgt_h, tgt_w), version=(2, 5))
    return torch.from_numpy(dense).float()


def _flat_pos_index(tgt_h: int, tgt_w: int, max_size: tuple[int, int]):
    """The row/column index tensors Resampler2_5.forward builds for one grid."""
    patch_len = tgt_h * tgt_w
    seq_idx = torch.arange(patch_len).unsqueeze(0)
    h_idx = torch.clamp(seq_idx // tgt_w, max=max_size[0] - 1)
    w_idx = torch.clamp(seq_idx % tgt_w, max=max_size[1] - 1)
    return h_idx, w_idx


@pytest.mark.parametrize("tgt_h,tgt_w", [(1, 1), (3, 5), (2, 672), (1448, 1)])
def test_pos_embed_cache_matches_the_dense_table(tgt_h, tgt_w):
    embed_dim = 64
    cache = AxisCached2DPosEmbed(embed_dim, max_size=(70, 70))
    cache.adjust(torch.tensor([[tgt_h, tgt_w]]))

    dense = _dense_pos_embed(embed_dim, tgt_h, tgt_w)

    # The block an image needs, as Resampler4_5.forward reads it.
    block = cache.block(tgt_h, tgt_w)
    assert block.shape == (tgt_h, tgt_w, embed_dim)
    assert torch.equal(block, dense)

    # The flattened positions, as Resampler2_5.forward reads them.
    h_idx, w_idx = _flat_pos_index(tgt_h, tgt_w, cache.max_size)
    gathered = cache.gather(h_idx, w_idx)
    assert gathered.shape == (1, tgt_h * tgt_w, embed_dim)
    assert torch.equal(gathered, dense[h_idx, w_idx])


def test_pos_embed_cache_stays_bounded_across_wide_and_tall_images():
    embed_dim = 64
    cache = AxisCached2DPosEmbed(embed_dim, max_size=(70, 70))

    # One wide image, then one tall one: the grids that used to leave a
    # max_h x max_w x embed_dim table behind.
    cache.adjust(torch.tensor([[2, 672]]))
    wide_only = cache.pos_embed_row.numel() + cache.pos_embed_col.numel()
    cache.adjust(torch.tensor([[1448, 1]]))
    both = cache.pos_embed_row.numel() + cache.pos_embed_col.numel()

    assert cache.max_size == (1448, 672)
    assert both == (1448 + 672) * (embed_dim // 2)
    # Storage follows the axes, not their product.
    assert both < 1448 * 672 * (embed_dim // 2)
    assert both < 2 * max(wide_only, 1448 * (embed_dim // 2))
    assert torch.equal(cache.block(1448, 1), _dense_pos_embed(embed_dim, 1448, 1))


def test_resampler_forward_wide_then_tall(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    embed_dim, num_queries = 64, 2
    resampler = Resampler2_5(num_queries, embed_dim, 4, kv_dim=embed_dim)
    resampler.query.data.normal_()
    resampler.proj.data.normal_(std=0.02)

    for tgt_h, tgt_w in [(2, 672), (1448, 1), (2, 672)]:
        x = torch.randn(1, tgt_h * tgt_w, embed_dim)
        out = resampler(x, torch.tensor([[tgt_h, tgt_w]]))
        assert out.shape == (1, num_queries, embed_dim)
        assert torch.isfinite(out).all()

    assert resampler.max_size == (1448, 672)
    assert resampler.pos_embed_cache.pos_embed_row.shape[0] == 1448
    assert resampler.pos_embed_cache.pos_embed_col.shape[0] == 672
