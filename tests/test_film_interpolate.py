import os

import pytest
import torch

import comfyui_tools.interpolate_nodes as fi
from comfyui_tools.interpolate_nodes import FILMInterpolate, _Runner, axis_tiles


class Average:
    """Stands in for FILM: the middle frame of two is their mean (local, so tiles must give the whole result)."""

    def __init__(self, fail_above=None, nan_in_half=False, check_align=False):
        self.fail_above, self.nan_in_half, self.check_align = fail_above, nan_in_half, check_align
        self.calls = 0

    def __call__(self, x0, x1, dt):
        self.calls += 1
        if self.check_align:
            assert x0.shape[-2] % 64 == 0 and x0.shape[-1] % 64 == 0, x0.shape
        if self.fail_above and max(x0.shape[-2:]) > self.fail_above:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        if self.nan_in_half and x0.dtype == torch.float16:
            return torch.full_like(x0, float("nan"))
        return (x0 + x1) / 2


@pytest.fixture
def fake(monkeypatch):
    model = Average()
    monkeypatch.setattr(fi, "_load_model", lambda name, device, dtype: model)
    return model


def constant(value, h=40, w=60, c=3):
    return torch.full((h, w, c), float(value))


@pytest.mark.parametrize("size,tile,overlap", [(2304, 2048, 256), (7204, 2048, 256), (2880, 2048, 256),
                                               (1000, 300, 64), (1000, 256, 0), (513, 512, 32)])
def test_axis_tiles_cover_with_overlap(size, tile, overlap):
    tiles = axis_tiles(size, tile, overlap)
    assert tiles[0][0] == 0 and tiles[-1][0] + tiles[-1][1] == size
    assert all(length <= tile for _, length in tiles)
    for (a, la), (b, _) in zip(tiles, tiles[1:]):
        assert a + la - b >= min(overlap, tile // 2) - 1


def test_axis_tiles_one_tile_when_it_fits():
    assert axis_tiles(1632, 2048, 256) == [(0, 1632)]
    assert axis_tiles(5000, 0, 256) == [(0, 5000)]


@pytest.mark.parametrize("multiplier", ["2", "4", "8"])
def test_frames_come_out_in_time_order(fake, multiplier):
    m = int(multiplier)
    images = torch.stack([constant(0), constant(1), constant(0)])
    out, fps, info = FILMInterpolate().interpolate(images, multiplier=multiplier, tile=0, fps=24.0)
    assert out.shape[0] == 2 * m + 1
    assert fps == 24.0 * m
    expected = [k / m for k in range(m)] + [1 - k / m for k in range(m)] + [0]
    assert [round(float(f.mean()), 6) for f in out] == pytest.approx(expected)
    assert fake.calls == 2 * (m - 1)
    assert f"FILM x{m}: 3 -> {2 * m + 1} frames" in info


def test_input_frames_pass_through_unchanged(fake):
    images = torch.rand((3, 40, 60, 3), generator=torch.Generator().manual_seed(1))
    out, _, _ = FILMInterpolate().interpolate(images, multiplier="4", tile=0)
    assert torch.equal(out[0], images[0]) and torch.equal(out[4], images[1]) and torch.equal(out[8], images[2])


def test_tiles_give_the_whole_frame_result(fake):
    images = torch.rand((2, 200, 300, 3), generator=torch.Generator().manual_seed(2))
    whole, _, _ = FILMInterpolate().interpolate(images, tile=0)
    tiled, _, info = FILMInterpolate().interpolate(images, tile=128, overlap=32)
    assert "tiles a frame" in info
    assert torch.allclose(tiled, whole, atol=1e-6)


def test_frames_are_padded_to_64_and_cropped_back(monkeypatch):
    model = Average(check_align=True)
    monkeypatch.setattr(fi, "_load_model", lambda name, device, dtype: model)
    images = torch.stack([constant(0.2, 100, 150), constant(0.6, 100, 150)])
    out, _, _ = FILMInterpolate().interpolate(images, tile=0)
    assert out.shape == (3, 100, 150, 3)
    assert torch.allclose(out[1], torch.full((100, 150, 3), 0.4))


def test_out_of_memory_halves_the_tile(monkeypatch):
    model = Average(fail_above=256)
    monkeypatch.setattr(fi, "_load_model", lambda name, device, dtype: model)
    images = torch.rand((3, 600, 600, 3), generator=torch.Generator().manual_seed(3))
    out, _, info = FILMInterpolate().interpolate(images, tile=0, overlap=32)
    assert "tile 256 overlap 32" in info
    assert torch.allclose(out[1], (images[0] + images[1]) / 2, atol=1e-6)
    assert torch.allclose(out[3], (images[1] + images[2]) / 2, atol=1e-6)


def test_nan_in_half_runs_again_in_fp32(monkeypatch):
    model = Average(nan_in_half=True)
    monkeypatch.setattr(fi, "_load_model", lambda name, device, dtype: model)
    runner = _Runner("film_net_fp32.pt", torch.device("cpu"), False, 0, 0)
    runner.half = True                                    # what a GPU run in fp16 does
    a, b = torch.zeros((3, 64, 64)), torch.ones((3, 64, 64))
    out = runner(a, b)
    assert runner.fp32_tiles == 1
    assert torch.allclose(out, torch.full((3, 64, 64), 0.5))


def test_alpha_is_blended(fake):
    images = torch.stack([constant(0.0, c=4), constant(1.0, c=4)])
    out, _, _ = FILMInterpolate().interpolate(images, multiplier="4", tile=0)
    assert [round(float(f[..., 3].mean()), 6) for f in out] == pytest.approx([0, 0.25, 0.5, 0.75, 1])


def test_one_frame_is_returned_as_is(fake):
    images = constant(0.3)[None]
    out, fps, info = FILMInterpolate().interpolate(images, multiplier="2", fps=25.0)
    assert out is images and fps == 50.0 and "fewer than 2" in info


def test_model_list_and_unknown_weights(monkeypatch, tmp_path):
    monkeypatch.setattr(fi, "model_dir", lambda: str(tmp_path))
    (tmp_path / "my_film.pt").write_bytes(b"")
    names = fi.model_names()
    assert names[0] == "film_net_fp32.pt" and "film_net_fp16.pt" in names and "my_film.pt" in names
    assert fi.model_path("my_film.pt") == str(tmp_path / "my_film.pt")
    with pytest.raises(FileNotFoundError):
        fi.model_path("missing.pt")


@pytest.mark.skipif(not os.environ.get("FILM_WEIGHTS"), reason="set FILM_WEIGHTS to film_net_fp32.pt to run")
def test_real_film_weights(monkeypatch):
    monkeypatch.setattr(fi, "model_dir", lambda: os.path.dirname(os.environ["FILM_WEIGHTS"]))
    h, w = 96, 160
    frames = torch.full((2, h, w, 3), 0.2)
    frames[0, 30:60, 20:50] = 0.9
    frames[1, 30:60, 52:82] = 0.9                        # the square moves 32 px
    out, _, _ = FILMInterpolate().interpolate(frames, model=os.path.basename(os.environ["FILM_WEIGHTS"]), tile=0)
    column = (out[1, 30:60, :, 0] > 0.55).float().sum(0)
    centre = float((column * torch.arange(w)).sum() / column.sum())
    assert abs(centre - 50.5) < 4                        # halfway: left edge 36, centre 50.5
