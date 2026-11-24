import pytest
import torch

from comfyui_tools.image_nodes import ImageFlip


def positions(frames=3, height=2, width=4):
    """A batch whose red holds the column, green the row and blue the frame index."""
    images = torch.zeros((frames, height, width, 3))
    images[..., 0] = torch.arange(width, dtype=torch.float32).view(1, 1, width)
    images[..., 1] = torch.arange(height, dtype=torch.float32).view(1, height, 1)
    images[..., 2] = torch.arange(frames, dtype=torch.float32).view(frames, 1, 1)
    return images


def test_horizontal_swaps_left_and_right():
    out, _ = ImageFlip().flip(positions(), "horizontal")
    assert out[0, 0, :, 0].tolist() == [3, 2, 1, 0]      # columns reversed
    assert out[0, :, 0, 1].tolist() == [0, 1]            # rows as they were


def test_vertical_swaps_top_and_bottom():
    out, _ = ImageFlip().flip(positions(), "vertical")
    assert out[0, :, 0, 1].tolist() == [1, 0]
    assert out[0, 0, :, 0].tolist() == [0, 1, 2, 3]


def test_both_is_a_half_turn():
    images = positions()
    out, _ = ImageFlip().flip(images, "both")
    assert torch.equal(out, torch.rot90(images, 2, dims=(1, 2)))


@pytest.mark.parametrize("direction", ["horizontal", "vertical", "both"])
def test_the_frame_order_and_the_size_stay(direction):
    images = positions(frames=5)
    out, masks = ImageFlip().flip(images, direction)
    assert out.shape == images.shape
    assert out[:, 0, 0, 2].tolist() == [0, 1, 2, 3, 4]
    assert masks.shape == images.shape[:3]


@pytest.mark.parametrize("direction", ["horizontal", "vertical", "both"])
def test_flipping_twice_gives_the_input_back(image, direction):
    once, _ = ImageFlip().flip(image, direction)
    twice, _ = ImageFlip().flip(once, direction)
    assert not torch.equal(once, image)
    assert torch.equal(twice, image)


def test_alpha_is_flipped_with_the_colour():
    images = torch.rand((2, 4, 6, 4), generator=torch.Generator().manual_seed(1))
    out, _ = ImageFlip().flip(images, "horizontal")
    assert torch.equal(out, images.flip(2))


def test_masks_are_flipped_the_same_way(mask):
    images = torch.zeros((1, 16, 16, 3))
    _, out = ImageFlip().flip(images, "horizontal", masks=mask)
    assert out[0, 4:8, 8:12].min() == 1.0                # the square at x 4..7 is now at x 8..11
    assert out.sum() == mask.sum()


def test_a_single_2d_mask_becomes_a_batch_of_one():
    images = torch.zeros((1, 16, 16, 3))
    flat = torch.zeros((16, 16))
    flat[0, 0] = 1.0
    _, out = ImageFlip().flip(images, "both", masks=flat)
    assert out.shape == (1, 16, 16)
    assert out[0, 15, 15] == 1.0


def test_without_masks_an_empty_one_comes_out():
    _, out = ImageFlip().flip(torch.zeros((3, 8, 10, 3)), "vertical")
    assert out.shape == (3, 8, 10)
    assert out.sum() == 0


def test_an_unknown_direction_is_an_error():
    with pytest.raises(ValueError, match="diagonal"):
        ImageFlip().flip(positions(), "diagonal")
