"""MiniMax H3 Noise Mask: a pixel mask put on H3's latent grid explicitly, with a preview of what the model gets.

What ComfyUI 0.41.3 does, from its source:

* The H3 video VAE (comfy/ldm/minimax/vae.py) is 16x in space and cuts the
  frames into 17-frame clips; each clip makes 5 latent frames covering 1, 4,
  4, 4, 4 frames (FRAME_PER_TOKEN), and the last 3 latent frames of the whole
  video are dropped. So a video is 17k + 5 frames and T_lat = 5k + 2.
* SetLatentNoiseMask stores the pixel mask as [F, 1, H, W]; the sampler
  (comfy/utils.reshape_mask) resizes it to the latent with trilinear
  interpolation: time spread evenly over the frames (not by those groups) and
  each 16x16 block read from the 2x2 pixels at its centre. A mask already the
  latent's size [1, 1, T, h, w] passes unchanged. Concat AV Latent (nodes_lt)
  keeps the video mask as it is and gives the audio ones (regenerate); the
  pair is a NestedTensor (video mask, audio mask).
* Gray values keep the source: every step the sampler mixes the latent back
  in by (1 - mask), and H3 runs a masked 2x2-cell patch (its DiT patch, 32 px)
  at mask x sigma -- 0.5 behaves like denoise 0.5 there. The patch takes the
  largest mask value of its 4 cells for that; the final value of each cell is
  still set by its own mask.
"""

import logging

import torch
import torch.nn.functional as F

from .latent_nodes import FRAME_PER_TOKEN, frames_for_tokens, is_nested
from .utils import CATEGORY

SPATIAL_MODES = ["max", "mean", "coverage"]
TEMPORAL_MODES = ["max", "mean", "first"]
LENGTH_MODES = ["error", "hold_last", "trim"]
AUDIO_MODES = ["keep", "regenerate", "none"]
CHUNK = 8                                  # mask frames handled at a time
DIM, GREEN, RED, GREEN_ALPHA, RED_ALPHA = 0.6, (0.15, 0.95, 0.25), (1.0, 0.1, 0.1), 0.45, 0.8


def token_spans(tokens):
    """[(f0, f1)]: the video frames each latent frame covers (1, 4, 4, 4, 4 per 17-frame clip)."""
    spans, f = [], 0
    for k in range(tokens):
        n = FRAME_PER_TOKEN[k % len(FRAME_PER_TOKEN)]
        spans.append((f, f + n))
        f += n
    return spans


def frame_sources(mask_frames, frames, mode, tokens):
    """Mask frame index for every video frame, and a note on what was done with the length."""
    if mask_frames == 1:
        return [0] * frames, f"1 mask frame for all {frames}"
    if mask_frames == frames:
        return list(range(frames)), "length ok"
    if mode == "error":
        raise ValueError(f"the mask has {mask_frames} frames, the video {frames} (the latent's {tokens} "
                         f"latent frames); set length_mismatch to hold_last or trim, or give a mask of "
                         f"{frames} frames")
    if mask_frames > frames:
        return list(range(frames)), f"mask {mask_frames} frames cut to {frames}"
    if mode == "trim":
        raise ValueError(f"the mask has {mask_frames} frames, the video {frames}: trim only cuts a longer "
                         f"mask; use hold_last to repeat its last frame")
    return [min(f, mask_frames - 1) for f in range(frames)], \
        f"mask {mask_frames} frames, last held to {frames}"


def prepare_pixels(mask, sources, invert, binarize, threshold):
    """The pixel mask of video frames ``sources`` (indices into mask), inverted and thresholded."""
    p = mask[sources].float()
    if invert:
        p = 1.0 - p
    if binarize:
        return (p > threshold).float()
    return p.clamp(0.0, 1.0)


def source_bool(mask, sources, invert, binarize, threshold):
    """Which pixels of those frames count as the source mask (for the preview's outline and losses)."""
    p = mask[sources]
    if invert:
        p = 1.0 - p
    return p > threshold if binarize else p >= 0.5


def reduce_space(p, h, w, mode, binarize, coverage):
    """[n, H, W] pixel mask -> [n, h, w] cells; each cell its block of pixels (16x16 when the mask is 16x)."""
    x = p[:, None]
    if mode == "max":
        cells = F.adaptive_max_pool2d(x, (h, w))
    elif mode == "mean":
        cells = F.adaptive_avg_pool2d(x, (h, w))
        if binarize:
            cells = (cells >= 0.5).float()
    else:  # coverage: share of the block under the mask
        cells = (F.adaptive_avg_pool2d((x >= 0.5).float(), (h, w)) >= coverage - 1e-6).float()
    return cells[:, 0]


def reduce_time(cells, spans, mode, binarize):
    """[F_video, h, w] -> [T, h, w], each latent frame from the frames the VAE puts in it."""
    out = torch.empty((len(spans),) + tuple(cells.shape[1:]), dtype=torch.float32)
    for k, (f0, f1) in enumerate(spans):
        group = cells[f0:f1]
        if mode == "max":
            out[k] = group.amax(0)
        elif mode == "mean":
            out[k] = group.mean(0)
            if binarize:
                out[k] = (out[k] >= 0.5).float()
        else:
            out[k] = group[0]
    return out


def grow_space(m, n):
    if n == 0:
        return m
    k = 2 * abs(n) + 1
    x = m[:, None]
    x = F.max_pool2d(x, k, 1, abs(n)) if n > 0 else -F.max_pool2d(-x, k, 1, abs(n))
    return x[:, 0]


def grow_time(m, n):
    if n <= 0 or m.shape[0] < 2:
        return m
    t, h, w = m.shape
    x = m.permute(1, 2, 0).reshape(h * w, 1, t)
    x = F.max_pool1d(x, 2 * n + 1, 1, n)
    return x.reshape(h, w, t).permute(2, 0, 1).contiguous()


def feather_space(m, radius):
    """Gaussian blur over ``radius`` cells (sigma = radius / 2)."""
    if radius <= 0:
        return m
    sigma = radius / 2.0
    r = max(1, int(torch.ceil(torch.tensor(3 * sigma)).item()))
    t = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    x = m[:, None]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    return x[:, 0].clamp(0.0, 1.0)


def cell_index(size, cells):
    """For each pixel along an axis of ``size``, the cell it belongs to (matching adaptive pooling's bins)."""
    return torch.clamp((torch.arange(size) * cells) // size, max=cells - 1)


def expand_cells(cells, rows, cols):
    """[n, h, w] cells -> [n, H, W] flat blocks."""
    return cells.index_select(1, rows).index_select(2, cols)


def _caption(text, height):
    """A white-on-black caption as an [h, w] float tensor, or None without Pillow."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:  # pragma: no cover
        return None
    size = max(12, min(28, height // 40))
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:  # older Pillow
        font = ImageFont.load_default()
    box = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), text, font=font)
    img = Image.new("L", (box[2] + 12, box[3] + 10), 0)
    ImageDraw.Draw(img).text((6, 4), text, fill=255, font=font)
    import numpy as np

    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)


class MiniMaxH3NoiseMask:
    """Put a pixel mask on MiniMax H3's latent grid and set it as the latent's noise mask -- in place of
    SetLatentNoiseMask, with every step explicit.

    The grid is read from the latent: 16 px cells, and latent frames covering 1, 4, 4, 4, 4 of every 17
    video frames (the video VAE's own groups), so the video is 17k + 5 frames. The mask is inverted if asked,
    thresholded per pixel (binarize) before anything is averaged, fitted to the video length, reduced to
    cells (max: any pixel; mean; coverage: share of the block) and to latent frames (max: any frame; mean;
    first), then grown / shrunk in cells, grown in latent frames and feathered (gray masks only). The mask
    goes into noise_mask at the latent's size, so the sampler uses it as it is. Works on a video latent
    (before Concat AV Latent) or the joint AV latent, where audio_mask sets the audio part.

    mask_preview is that mask back on the pixels and frames; preview draws it over the guide: green =
    regenerated cells, white = the source mask's outline, red = source pixels the cells lost.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT", {"tooltip": "H3 video latent (VAE Encode) or the joint AV latent."}),
                "mask": ("MASK", {"tooltip": "Pixel mask [F, H, W], 1 = regenerate. One frame holds for "
                                             "the whole video."}),
                "threshold": ("FLOAT", {"default": 0.02, "min": 0.0, "max": 1.0, "step": 0.001,
                                        "tooltip": "binarize: pixels above this count as mask, before "
                                                   "anything is averaged (so thin lines survive)."}),
                "binarize": ("BOOLEAN", {"default": True,
                                         "tooltip": "true: the mask is only 0 or 1. false keeps gray values "
                                                    "-- and gray keeps the source: every step the sampler "
                                                    "mixes the latent back in by (1 - mask), and H3 runs "
                                                    "a 0.5 patch like denoise 0.5."}),
                "spatial_mode": (SPATIAL_MODES, {"default": "max",
                                                 "tooltip": "A 16x16 block -> one cell. max: any pixel (loses "
                                                            "nothing, grows to the cell edges); mean: the "
                                                            "average (then 0.5 with binarize); coverage: 1 "
                                                            "when this share of the block is masked."}),
                "coverage": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01,
                                       "tooltip": "spatial_mode coverage: share of a cell's pixels under the "
                                                  "mask from which the cell is 1."}),
                "temporal_mode": (TEMPORAL_MODES, {"default": "max",
                                                   "tooltip": "The frames of one latent frame (1 or 4) -> one. "
                                                              "max: masked in any; mean: the average (then 0.5 "
                                                              "with binarize); first: its first frame."}),
                "grow_cells": ("INT", {"default": 0, "min": -8, "max": 8, "step": 1,
                                       "tooltip": "Grow (+) or shrink (-) the mask by this many cells "
                                                  "(16 px), after it is on the grid."}),
                "grow_frames": ("INT", {"default": 0, "min": 0, "max": 4, "step": 1,
                                        "tooltip": "Grow the mask by this many latent frames each way."}),
                "feather_cells": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 4.0, "step": 0.1,
                                            "tooltip": "Blur the edge over this many cells (Gaussian). "
                                                       "Only with binarize false."}),
                "length_mismatch": (LENGTH_MODES, {"default": "error",
                                                   "tooltip": "The mask's frame count differs from the "
                                                              "video's. error: stop; hold_last: repeat its "
                                                              "last frame (a longer one is cut); trim: cut "
                                                              "a longer one."}),
                "audio_mask": (AUDIO_MODES, {"default": "regenerate",
                                             "tooltip": "AV latent: the audio part's mask. keep: 0 (audio "
                                                        "untouched); regenerate: 1; none: as it came (no "
                                                        "mask = regenerated, as the sampler does)."}),
                "invert": ("BOOLEAN", {"default": False, "tooltip": "Invert the mask before anything else."}),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "Guide or plate frames for the preview; black without."}),
                "preview_grid": ("BOOLEAN", {"default": False,
                                             "tooltip": "Draw the latent cell lines on the preview."}),
            },
        }

    RETURN_TYPES = ("LATENT", "MASK", "STRING", "IMAGE")
    RETURN_NAMES = ("latent", "mask_preview", "info", "preview")
    FUNCTION = "apply"
    CATEGORY = f"{CATEGORY}/latent"
    DESCRIPTION = "Pixel mask -> MiniMax H3 noise mask on the latent grid, with a preview of what the model gets."

    def apply(self, latent, mask, threshold=0.02, binarize=True, spatial_mode="max", coverage=0.25,
              temporal_mode="max", grow_cells=0, grow_frames=0, feather_cells=0.0, length_mismatch="error",
              audio_mask="regenerate", invert=False, image=None, preview_grid=False):
        samples = latent["samples"]
        nested = is_nested(samples)
        video = samples.tensors[0] if nested else samples
        if video.ndim != 5:
            raise ValueError(f"expected a MiniMax H3 video latent [B, 24, T, H/16, W/16], got {tuple(video.shape)}")
        tokens, h, w = int(video.shape[2]), int(video.shape[3]), int(video.shape[4])
        spans = token_spans(tokens)
        frames = frames_for_tokens(tokens)

        m = (mask if mask.ndim == 3 else mask[None]).cpu()
        if image is not None:
            image = image.cpu()
        mask_frames, H, W = int(m.shape[0]), int(m.shape[1]), int(m.shape[2])
        sources, length_note = frame_sources(mask_frames, frames, length_mismatch, tokens)

        # pixels -> cells, a few frames at a time (only the frames used, each once)
        unique = sorted(set(sources))
        cells_of = {}
        for i in range(0, len(unique), CHUNK):
            part = unique[i:i + CHUNK]
            p = prepare_pixels(m, part, invert, binarize, threshold)
            for j, c in zip(part, reduce_space(p, h, w, spatial_mode, binarize, coverage)):
                cells_of[j] = c
        cells = torch.stack([cells_of[s] for s in sources])            # [F_video, h, w]

        grid = reduce_time(cells, spans, temporal_mode, binarize)
        grid = grow_space(grid, int(grow_cells))
        grid = grow_time(grid, int(grow_frames))
        feathered = feather_cells > 0 and not binarize
        if feathered:
            grid = feather_space(grid, float(feather_cells))
        grid = grid.clamp(0.0, 1.0)
        noise_mask = grid[None, None].contiguous()                     # [1, 1, T, h, w]

        out = dict(latent)
        if nested:
            audio = samples.tensors[1:]
            old = latent.get("noise_mask")
            old_rest = old.tensors[1:] if is_nested(old) else []
            rest = []
            for i, part in enumerate(audio):
                if audio_mask == "keep":
                    rest.append(torch.zeros(part.shape, dtype=torch.float32))
                elif audio_mask == "none" and i < len(old_rest):
                    rest.append(old_rest[i])
                else:                                                  # regenerate, or none with no mask
                    rest.append(torch.ones(part.shape, dtype=torch.float32))
            out["noise_mask"] = type(samples)([noise_mask, *rest])
        else:
            out["noise_mask"] = noise_mask

        per_token = grid.mean((1, 2))
        token_of = torch.tensor([k for k, (f0, f1) in enumerate(spans) for _ in range(f0, f1)])
        rows, cols = cell_index(H, h), cell_index(W, w)
        expanded = expand_cells(grid, rows, cols)                       # [T, H, W], flat blocks
        mask_preview = expanded[token_of]                               # [F_video, H, W]

        preview = self._preview(m, sources, invert, binarize, threshold, expanded, spans, per_token, rows, cols,
                                image, preview_grid)

        scale = f"s x{H / h:g}" if abs(H / h - W / w) < 1e-6 else f"s x{H / h:g}/{W / w:g}"
        groups = "+".join(str(n) for n in FRAME_PER_TOKEN)
        info = (f"mask {mask_frames}x{H}x{W} -> latent {tokens}x{h}x{w} ({frames} frames, t {groups} per "
                f"{sum(FRAME_PER_TOKEN)}, {scale}), masked {per_token.mean().item() * 100:.1f}% avg / {per_token.max().item() * 100:.1f}% "
                f"max, {length_note}; {spatial_mode}/{temporal_mode}, "
                + ("binary" if binarize else "gray" + (f", feather {feather_cells:g}" if feathered else ""))
                + (f", grow {grow_cells:+d} cells" if grow_cells else "")
                + (f", grow {grow_frames} frames" if grow_frames else "")
                + (f", audio {audio_mask}" if nested else ", video latent (Concat AV Latent gives the audio 1)"))
        if feather_cells > 0 and binarize:
            info += ", feather off (binarize)"
        if abs(H / h - W / w) > 0.02 * max(H / h, W / w):
            info += (f"; WARNING the mask is {W}x{H} px on a {w}x{h} grid: its cells are not square "
                     f"({W / w:g} x {H / h:g} px), is this the mask for this latent?")
        logging.info("[MiniMax H3 Noise Mask] %s", info)
        return (out, mask_preview, info, preview)

    @staticmethod
    def _preview(m, sources, invert, binarize, threshold, expanded, spans, per_token, rows, cols, image,
                 draw_grid):
        """The frames with the latent-grid mask in green, the source mask's outline in white, what the grid
        lost in red. Drawn a latent frame at a time: its 1 or 4 video frames share one green layer."""
        frames, H, W = len(sources), int(m.shape[1]), int(m.shape[2])
        out = torch.empty((frames, H, W, 3), dtype=torch.float32)
        line_y = torch.zeros(H, dtype=torch.bool)
        line_x = torch.zeros(W, dtype=torch.bool)
        line_y[1:] = rows[1:] != rows[:-1]
        line_x[1:] = cols[1:] != cols[:-1]
        resize = image is not None and tuple(image.shape[1:3]) != (H, W)
        for k, (f0, f1) in enumerate(spans):
            val = expanded[k]                                           # [H, W], this latent frame's cells
            alpha = val * GREEN_ALPHA
            keep = (1.0 - alpha) * DIM                                  # what is left of the background
            view = out[f0:f1]
            if image is not None:
                idx = [min(f, image.shape[0] - 1) for f in range(f0, f1)]
                bg = image[idx, ..., :3].float()
                if resize:
                    bg = F.interpolate(bg.movedim(-1, 1), size=(H, W), mode="bilinear",
                                       align_corners=False).movedim(1, -1)
                for c in range(3):
                    torch.mul(bg[..., c], keep, out=view[..., c])
                    view[..., c].add_(alpha, alpha=GREEN[c])
            else:
                for c in range(3):
                    view[..., c] = alpha * GREEN[c]

            src = source_bool(m, sources[f0:f1], invert, binarize, threshold)      # [n, H, W]
            inner = src.clone()                                         # eroded by the 4 neighbours
            inner[:, 1:] &= src[:, :-1]
            inner[:, :-1] &= src[:, 1:]
            inner[:, :, 1:] &= src[:, :, :-1]
            inner[:, :, :-1] &= src[:, :, 1:]
            view.masked_fill_((src & ~inner)[..., None], 1.0)           # 1 px outline, white
            lost = src & (val < 0.5)
            if bool(lost.any()):                                        # in the mask, not on the grid: red
                for c in range(3):
                    channel = view[..., c]
                    channel[lost] = channel[lost] * (1 - RED_ALPHA) + RED[c] * RED_ALPHA
            if draw_grid:
                view[:, line_y] = view[:, line_y] * 0.5 + 0.5
                view[:, :, line_x] = view[:, :, line_x] * 0.5 + 0.5
            share = per_token[k].item() * 100
            for i, f in enumerate(range(f0, f1)):
                cap = _caption(f"frame {f}  latent {k}  masked {share:.1f}%", H)
                if cap is not None:
                    ch, cw = min(cap.shape[0], H), min(cap.shape[1], W)
                    region = view[i, :ch, :cw]
                    region.mul_(0.35)                                   # dark box
                    region.add_(cap[:ch, :cw, None] * (1 - region))
        return out


NODE_CLASS_MAPPINGS = {
    "ToolsMiniMaxH3NoiseMask": MiniMaxH3NoiseMask,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ToolsMiniMaxH3NoiseMask": "MiniMax H3 Noise Mask",
}
