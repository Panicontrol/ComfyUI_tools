import os
import re

import pytest
import torch

import comfyui_tools
from comfyui_tools.h3_noise_mask_nodes import (MiniMaxH3NoiseMask, DIM, GREEN, GREEN_ALPHA, frame_sources,
                                         token_spans)
from comfyui_tools.latent_nodes import frames_for_tokens

TOKENS, LH, LW = 12, 6, 8                # 12 latent frames = 2 clips of 17 + 5 = 39 frames, 96 x 128 px
FRAMES, H, W = 39, LH * 16, LW * 16


class FakeNested:
    """Stand-in for comfy.nested_tensor.NestedTensor."""

    def __init__(self, tensors):
        self.tensors = list(tensors)
        self.is_nested = True


def video_latent():
    return {"samples": torch.zeros(1, 24, TOKENS, LH, LW)}


def av_latent(noise_mask=None):
    latent = {"samples": FakeNested([torch.zeros(1, 24, TOKENS, LH, LW), torch.zeros(1, 32, 2, 65)])}
    if noise_mask is not None:
        latent["noise_mask"] = noise_mask
    return latent


def empty(frames=FRAMES):
    return torch.zeros(frames, H, W)


def run(mask, latent=None, **kwargs):
    """Through the registry, as ComfyUI calls it: the registered class, its FUNCTION."""
    node = comfyui_tools.NODE_CLASS_MAPPINGS["ToolsMiniMaxH3NoiseMask"]
    return getattr(node(), node.FUNCTION)(latent or video_latent(), mask, **kwargs)


def test_registered():
    assert comfyui_tools.NODE_CLASS_MAPPINGS["ToolsMiniMaxH3NoiseMask"] is MiniMaxH3NoiseMask
    assert comfyui_tools.NODE_DISPLAY_NAME_MAPPINGS["ToolsMiniMaxH3NoiseMask"] == "MiniMax H3 Noise Mask"
    inputs = MiniMaxH3NoiseMask.INPUT_TYPES()
    assert list(inputs["required"]) == ["latent", "mask", "threshold", "binarize", "spatial_mode", "coverage",
                                        "temporal_mode", "grow_cells", "grow_frames", "feather_cells",
                                        "length_mismatch", "audio_mask", "invert"]
    assert list(inputs["optional"]) == ["image", "preview_grid"]
    assert MiniMaxH3NoiseMask.RETURN_NAMES == ("latent", "mask_preview", "info", "preview")


def sampler_resize(mask, shape):
    """What the sampler does to a video noise mask (comfy.utils.reshape_mask in ComfyUI 0.41.3, 3 dims)."""
    if mask.ndim < 5:
        mask = mask.reshape((1, 1, -1, mask.shape[-2], mask.shape[-1]))
    mask = torch.nn.functional.interpolate(mask, size=shape[2:], mode="trilinear")
    return mask.repeat((1, shape[1], 1, 1, 1))[:, :shape[1]]


def test_frame_groups_follow_the_vae():
    spans = token_spans(TOKENS)
    assert spans[:6] == [(0, 1), (1, 5), (5, 9), (9, 13), (13, 17), (17, 18)]
    assert spans[-1] == (35, 39) and frames_for_tokens(TOKENS) == FRAMES
    assert frames_for_tokens(37) == 124 and frames_for_tokens(42) == 141       # 17k + 5


def test_sizes_and_the_input_is_left_alone():
    latent = video_latent()
    mask = empty()
    mask[:, 20:40, 30:70] = 1
    out, mask_preview, info, preview = run(mask, latent)
    assert tuple(out["noise_mask"].shape) == (1, 1, TOKENS, LH, LW)
    assert out["noise_mask"].dtype == torch.float32
    assert tuple(mask_preview.shape) == (FRAMES, H, W)
    assert tuple(preview.shape) == (FRAMES, H, W, 3)
    assert "noise_mask" not in latent and out["samples"] is latent["samples"]
    assert info.startswith(f"mask {FRAMES}x{H}x{W} -> latent {TOKENS}x{LH}x{LW} ({FRAMES} frames, t 1+4+4+4+4 per 17, "
                           f"s x16), masked ")
    assert "length ok" in info


def test_the_sampler_takes_the_mask_as_it_is():
    mask = (torch.rand((FRAMES, H, W), generator=torch.Generator().manual_seed(0)) > 0.97).float()
    out = run(mask, spatial_mode="mean", binarize=False)[0]
    resized = sampler_resize(out["noise_mask"], (1, 24, TOKENS, LH, LW))
    assert torch.equal(resized[:, :1], out["noise_mask"])


def test_thin_line_stays_with_max_and_goes_with_coverage():
    mask = empty()
    mask[:, :, 37] = 1                                            # 1 px wide, in cell column 2
    out, mask_preview, _, _ = run(mask, spatial_mode="max")
    grid = out["noise_mask"][0, 0]
    assert bool((grid[:, :, 2] == 1).all()) and float(grid.sum()) == TOKENS * LH
    assert bool((mask_preview[:, :, 32:48] == 1).all()) and float(mask_preview[:, :, :32].sum()) == 0
    assert float(mask_preview[:, :, 48:].sum()) == 0
    gone = run(mask, spatial_mode="coverage", coverage=0.25)[0]["noise_mask"]
    assert float(gone.sum()) == 0


@pytest.mark.parametrize("frame,group", [(20, (18, 22)), (0, (0, 1)), (38, (35, 39)), (17, (17, 18))])
def test_one_frame_lights_its_whole_group_and_only_it(frame, group):
    mask = empty()
    mask[frame] = 1
    mask_preview = run(mask, temporal_mode="max")[1]
    lit = [f for f in range(FRAMES) if float(mask_preview[f].min()) == 1.0]
    dark = [f for f in range(FRAMES) if float(mask_preview[f].max()) == 0.0]
    assert lit == list(range(*group))
    assert len(lit) + len(dark) == FRAMES


def test_length_mismatch():
    short = empty(30)
    short[29] = 1                                                 # only its last frame is white
    with pytest.raises(ValueError) as error:
        run(short)
    assert "30 frames" in str(error.value) and "39" in str(error.value)

    out, mask_preview, info, _ = run(short, length_mismatch="hold_last")
    assert mask_preview.shape[0] == FRAMES and "last held to 39" in info
    assert float(mask_preview[30:].min()) == 1.0                  # frames past the mask's end: its last frame

    long = empty(60)
    long[39:] = 1                                                 # white only past the video's end
    out, mask_preview, info, _ = run(long, length_mismatch="trim")
    assert mask_preview.shape[0] == FRAMES and float(mask_preview.sum()) == 0 and "cut to 39" in info
    with pytest.raises(ValueError, match="60 frames"):
        run(long)
    with pytest.raises(ValueError, match="trim only cuts"):
        run(short, length_mismatch="trim")


def test_one_mask_frame_covers_the_video_whatever_the_setting():
    one = torch.zeros(1, H, W)
    one[0, :16, :16] = 1
    for mode in ("error", "hold_last", "trim"):
        out, mask_preview, info, _ = run(one, length_mismatch=mode)
        assert bool((out["noise_mask"][0, 0, :, 0, 0] == 1).all()) and float(out["noise_mask"].sum()) == TOKENS
        assert mask_preview.shape[0] == FRAMES
    assert tuple(run(one[0])[0]["noise_mask"].shape) == (1, 1, TOKENS, LH, LW)     # [H, W] too


def test_threshold_is_applied_to_pixels_before_they_are_averaged():
    mask = torch.full((1, H, W), 0.03)
    assert float(run(mask, threshold=0.02, spatial_mode="mean")[0]["noise_mask"].min()) == 1.0
    assert float(run(mask, threshold=0.05, spatial_mode="mean")[0]["noise_mask"].max()) == 0.0
    gray = run(mask, binarize=False, spatial_mode="mean")[0]["noise_mask"]
    assert torch.allclose(gray, torch.full_like(gray, 0.03))


def test_spatial_modes():
    mask = torch.zeros(1, H, W)
    mask[0, 0:16, 0:4] = 1          # cell (0, 0): a quarter of it
    mask[0, 0:16, 16:26] = 1        # cell (0, 1): 10 of 16 columns
    cell = lambda **kw: run(mask, **kw)[0]["noise_mask"][0, 0, 0, 0, :2].tolist()
    assert cell(spatial_mode="max") == [1.0, 1.0]
    assert cell(spatial_mode="mean") == [0.0, 1.0]                 # 0.25 and 0.625 against 0.5
    assert cell(spatial_mode="mean", binarize=False) == pytest.approx([0.25, 0.625])
    assert cell(spatial_mode="coverage", coverage=0.25) == [1.0, 1.0]
    assert cell(spatial_mode="coverage", coverage=0.5) == [0.0, 1.0]
    assert cell(spatial_mode="coverage", coverage=0.7) == [0.0, 0.0]


def test_temporal_modes():
    mask = empty()
    mask[2:4] = 1                   # 2 of the 4 frames of latent frame 1 (frames 1-4)
    mask[5] = 1                     # the first frame of latent frame 2 (frames 5-8)
    values = lambda **kw: [float(v) for v in run(mask, **kw)[0]["noise_mask"][0, 0, :4, 0, 0]]
    assert values(temporal_mode="max") == [0, 1, 1, 0]
    assert values(temporal_mode="mean") == [0, 1, 0, 0]            # 0.5 counts, 0.25 does not
    assert values(temporal_mode="mean", binarize=False) == [0, 0.5, 0.25, 0]
    assert values(temporal_mode="first") == [0, 0, 1, 0]


def test_grow_cells_and_frames():
    mask = empty()
    mask[9:13, 32:64, 48:80] = 1    # latent frame 3, cells rows 2-3, cols 3-4
    base = run(mask)[0]["noise_mask"][0, 0]
    assert float(base.sum()) == 4 and float(base[3].sum()) == 4
    grown = run(mask, grow_cells=1)[0]["noise_mask"][0, 0]
    assert float(grown[3].sum()) == 16 and float(grown.sum()) == 16
    assert float(run(mask, grow_cells=-1)[0]["noise_mask"].sum()) == 0
    in_time = run(mask, grow_frames=2)[0]["noise_mask"][0, 0]
    assert [float(in_time[k].sum()) for k in range(7)] == [0, 4, 4, 4, 4, 4, 0]

    full = torch.ones(1, H, W)      # a mask up to the frame's edge does not shrink away from it
    full[0, :, 64:] = 0
    shrunk = run(full, grow_cells=-1)[0]["noise_mask"][0, 0, 0]
    assert shrunk[:, :3].min() == 1 and shrunk[:, 3:].max() == 0


def test_feather_only_without_binarize():
    mask = empty()
    mask[:, :, :64] = 1
    hard, _, info, _ = run(mask, feather_cells=2.0)
    assert set(hard["noise_mask"].unique().tolist()) == {0.0, 1.0} and "feather off (binarize)" in info
    soft = run(mask, feather_cells=2.0, binarize=False)[0]["noise_mask"][0, 0, 0, 0]
    assert soft[0] > 0.9 and soft[-1] < 0.1 and 0.3 < soft[3] < 0.7 and 0.3 < soft[4] < 0.7
    assert bool((soft[:-1] >= soft[1:]).all())


def test_invert():
    mask = empty()
    mask[:, :, :64] = 1
    grid = run(mask, invert=True)[0]["noise_mask"][0, 0]
    assert float(grid[:, :, :4].max()) == 0 and float(grid[:, :, 4:].min()) == 1


def test_av_latent_gets_a_mask_per_part():
    mask = empty()
    mask[:, 20:40, 30:70] = 1
    video_mask = run(mask)[0]["noise_mask"]

    out, _, info, _ = run(mask, av_latent())                       # regenerate
    nm = out["noise_mask"]
    assert isinstance(nm, FakeNested) and len(nm.tensors) == 2
    assert torch.equal(nm.tensors[0], video_mask)                  # the same as on the video latent alone
    assert tuple(nm.tensors[1].shape) == (1, 32, 2, 65) and float(nm.tensors[1].min()) == 1.0
    assert isinstance(out["samples"], FakeNested) and "audio regenerate" in info

    keep = run(mask, av_latent(), audio_mask="keep")[0]["noise_mask"].tensors[1]
    assert tuple(keep.shape) == (1, 32, 2, 65) and float(keep.max()) == 0.0

    assert float(run(mask, av_latent(), audio_mask="none")[0]["noise_mask"].tensors[1].min()) == 1.0
    old_audio = torch.full((1, 32, 2, 65), 0.25)
    old = FakeNested([torch.ones(1, 1, TOKENS, LH, LW), old_audio])
    passed = run(mask, av_latent(old), audio_mask="none")[0]["noise_mask"]
    assert passed.tensors[1] is old_audio and torch.equal(passed.tensors[0], video_mask)


def test_not_a_video_latent():
    with pytest.raises(ValueError, match="video latent"):
        MiniMaxH3NoiseMask().apply({"samples": torch.zeros(1, 4, 8, 8)}, empty())


def test_preview_colours():
    mask = empty()
    mask[:, 20:44, 20:44] = 1                                      # touches cells rows 1-2, cols 1-2
    image = torch.full((FRAMES, H, W, 3), 0.5)
    _, mask_preview, info, preview = run(mask, image=image)
    green = torch.tensor(GREEN)
    assert torch.allclose(preview[5, 60, 100], torch.tensor([0.5 * DIM] * 3))                  # outside: dimmed
    inside_cell = 0.5 * DIM * (1 - GREEN_ALPHA) + green * GREEN_ALPHA
    # (rows 0-23 are under the caption box)
    assert torch.allclose(preview[5, 45, 17], inside_cell, atol=1e-6)                          # cell, not mask
    assert torch.allclose(preview[5, 30, 30], inside_cell, atol=1e-6)                          # inside the mask
    assert torch.equal(preview[5, 43, 30], torch.ones(3)) and torch.equal(preview[5, 30, 20], torch.ones(3))
    assert torch.equal(preview[5, 43, 43], torch.ones(3))                                      # 1 px outline
    assert not torch.equal(preview[5, 42, 30], torch.ones(3))
    assert not bool(((mask > 0.5) & (mask_preview < 0.5)).any())                               # max loses nothing

    black = run(mask)[3]
    assert float(black[5, 60, 100].abs().max()) == 0.0
    assert torch.allclose(black[5, 45, 17], green * GREEN_ALPHA, atol=1e-6)
    assert float(black[5, :20, :60].max()) > 0.5                                               # the caption

    lost = run(mask, image=image, spatial_mode="coverage", coverage=0.9)[3]                   # no cell is 90% full
    r, g, b = lost[5, 30, 30].tolist()
    assert r > 0.8 and g < 0.3 and b < 0.3                                                     # red: in the mask, lost

    lines = run(mask, image=image, preview_grid=True)[3]
    assert float(lines[5, 60, 96, 0]) > float(preview[5, 60, 96, 0])                           # x = 96: a cell edge
    assert torch.allclose(lines[5, 60, 100], preview[5, 60, 100])


def test_preview_share_matches_caption_numbers_and_info():
    mask = empty()
    mask[:20, 20:44, 20:44] = 1                                    # 4 cells of 48, on latent frames 0-5 only
    out, mask_preview, info, _ = run(mask)
    grid = out["noise_mask"][0, 0]
    share = [float(mask_preview[f0].mean()) for f0, _ in token_spans(TOKENS)]
    assert share == pytest.approx([float(grid[k].mean()) for k in range(TOKENS)])
    avg, top = map(float, re.search(r"masked ([\d.]+)% avg / ([\d.]+)% max", info).groups())
    assert top == pytest.approx(100 * 4 / 48, abs=0.05)
    assert avg == pytest.approx(100 * sum(share) / TOKENS, abs=0.05)


def test_image_of_another_size_or_length_still_previews():
    mask = empty()
    mask[:, 20:44, 20:44] = 1
    image = torch.full((3, H // 2, W // 2, 3), 0.5)
    preview = run(mask, image=image)[3]
    assert tuple(preview.shape) == (FRAMES, H, W, 3)
    assert torch.allclose(preview[38, 60, 100], torch.tensor([0.5 * DIM] * 3), atol=1e-5)


def test_frame_sources_notes():
    assert frame_sources(1, 5, "error", 2) == ([0] * 5, "1 mask frame for all 5")
    assert frame_sources(5, 5, "error", 2)[1] == "length ok"
    assert frame_sources(3, 5, "hold_last", 2)[0] == [0, 1, 2, 2, 2]
    assert frame_sources(9, 5, "hold_last", 2)[0] == [0, 1, 2, 3, 4]


@pytest.mark.skipif(not os.environ.get("H3_MASK_FULL"), reason="set H3_MASK_FULL=1: 124 frames of 1344x768, 2 GB")
def test_acceptance_size():
    latent = {"samples": torch.zeros(1, 24, 37, 48, 84)}
    mask = torch.zeros(124, 768, 1344)
    mask[:, 300:307, :] = 1
    out, mask_preview, info, preview = MiniMaxH3NoiseMask().apply(latent, mask)
    assert tuple(out["noise_mask"].shape) == (1, 1, 37, 48, 84)
    assert tuple(mask_preview.shape) == (124, 768, 1344) and tuple(preview.shape) == (124, 768, 1344, 3)
    assert info.startswith("mask 124x768x1344 -> latent 37x48x84 (124 frames")
