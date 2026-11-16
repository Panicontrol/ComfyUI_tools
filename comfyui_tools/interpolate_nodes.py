"""FILM frame interpolation on your own GPU: x2 / x4 / x8 / x16, in tiles for large frames.

FILM (Frame Interpolation for Large Motion, Google) as the PyTorch port of
github.com/dajes/frame-interpolation-pytorch. The model always makes the frame
halfway between the two it is given -- its time input is ignored (0.5 is fixed
inside) -- so more frames come from halving again: x4 makes the middle frame,
then the middles of each half. That is why only powers of two are offered: any
other count would put frames at the wrong times.

A frame needs about 3 GB of GPU memory per megapixel in fp32 and half that in
fp16, so large frames are run in tiles with an overlap, blended with a linear
ramp; out of memory halves the tile.
"""

import logging
import os
import time
import warnings

import torch
import torch.nn.functional as F

from .utils import CATEGORY

MODEL_URLS = {
    "film_net_fp32.pt": "https://github.com/dajes/frame-interpolation-pytorch/releases/download/v1.0.0/film_net_fp32.pt",
    "film_net_fp16.pt": "https://github.com/dajes/frame-interpolation-pytorch/releases/download/v1.0.0/film_net_fp16.pt",
}
MULTIPLIERS = ["2", "4", "8", "16"]
ALIGN = 64            # FILM's pyramid halves the frame 6 times
GB_PER_MP = {torch.float32: 3.3, torch.float16: 1.8}   # measured peak per megapixel of a tile

_CACHE = {}           # (path, device, dtype) -> model


def model_dir():
    try:
        import folder_paths

        return os.path.join(folder_paths.models_dir, "film")
    except Exception:  # outside ComfyUI
        return os.path.join(os.path.expanduser("~"), ".cache", "comfyui_tools", "film")


def _register_folder():
    try:
        import folder_paths

        if "film" not in folder_paths.folder_names_and_paths:
            folder_paths.add_model_folder_path("film", model_dir())
    except Exception:  # outside ComfyUI
        pass


def _search_dirs():
    dirs = []
    try:
        import folder_paths

        dirs += list(folder_paths.folder_names_and_paths.get("film", ([],))[0])
        base = os.path.dirname(os.path.abspath(folder_paths.__file__))
        # weights ComfyUI-Frame-Interpolation already downloaded
        dirs.append(os.path.join(base, "custom_nodes", "ComfyUI-Frame-Interpolation", "ckpts", "film"))
    except Exception:
        pass
    dirs.append(model_dir())
    return list(dict.fromkeys(dirs))


def model_names():
    names = set(MODEL_URLS)
    for d in _search_dirs():
        if os.path.isdir(d):
            names.update(n for n in os.listdir(d) if n.endswith((".pt", ".pth")))
    return sorted(names, key=lambda n: (n != "film_net_fp32.pt", n))


def model_path(name):
    """The weights file, downloaded to models/film on first use when it is one of the known ones."""
    for d in _search_dirs():
        path = os.path.join(d, name)
        if os.path.isfile(path):
            return path
    if name not in MODEL_URLS:
        raise FileNotFoundError(f"FILM weights {name} not found in {', '.join(_search_dirs())}")
    os.makedirs(model_dir(), exist_ok=True)
    path = os.path.join(model_dir(), name)
    logging.info("[FILM] downloading %s to %s", MODEL_URLS[name], path)
    torch.hub.download_url_to_file(MODEL_URLS[name], path, progress=True)  # writes a temp file, then renames
    return path


def _load_model(name, device, dtype):
    path = model_path(name)
    key = (path, str(device), dtype)
    if key not in _CACHE:
        for old in [k for k in _CACHE if k[0] != path or k[1] != str(device)]:
            del _CACHE[old]                                   # one set of weights on the GPU at a time
        with warnings.catch_warnings():                      # torch.jit.load is deprecated, still works
            warnings.simplefilter("ignore", FutureWarning)
            model = torch.jit.load(path, map_location="cpu").eval()
        _CACHE[key] = model.to(device=device, dtype=dtype)
    return _CACHE[key]


def axis_tiles(size, tile, overlap):
    """[(start, length)] covering ``size``: the fewest tiles of at most ``tile`` px with neighbours overlapping
    by at least ``overlap``, all the same length (rounded up to 64 px when that still fits), evenly spaced.
    ``tile`` 0 or >= size: one tile."""
    if tile <= 0 or size <= tile:
        return [(0, size)]
    overlap = min(overlap, tile // 2)
    count = -(-(size - overlap) // (tile - overlap))
    length = -(-(size + (count - 1) * overlap) // count)          # <= tile
    aligned = -(-length // ALIGN) * ALIGN
    if aligned <= tile:
        length = aligned
    return [(round(i * (size - length) / (count - 1)), length) for i in range(count)]


def ramp(length, before, after, overlap):
    """Blend weight along one axis of a tile: a quarter of the overlap at an inner edge is dropped (it saw no
    content beyond the tile), then a linear ramp up over the rest of the overlap."""
    w = torch.ones(length)
    if overlap <= 0:
        return w
    margin = overlap // 4
    rise = max(overlap - 2 * margin, 1)
    up = ((torch.arange(length) - margin + 0.5) / rise).clamp(0, 1)
    if before:
        w = torch.minimum(w, up)
    if after:
        w = torch.minimum(w, up.flip(0))
    return w


class _Runner:
    """One FILM call on two frames [3, H, W] (CPU, float32), tile by tile, the result on the CPU."""

    def __init__(self, name, device, half, tile, overlap, bar=None):
        self.name, self.device, self.half = name, device, half and device.type == "cuda"
        self.tile, self.overlap, self.bar = tile, overlap, bar
        self.fp32_tiles = 0
        self.tiles = 0

    def model(self, dtype):
        return _load_model(self.name, self.device, dtype)

    def _infer(self, a, b, dtype):
        h, w = a.shape[-2:]
        pad = (0, (-w) % ALIGN, 0, (-h) % ALIGN)
        x0 = F.pad(a[None].to(self.device, dtype), pad, mode="replicate")
        x1 = F.pad(b[None].to(self.device, dtype), pad, mode="replicate")
        dt = x0.new_full((1, 1), 0.5)
        with torch.no_grad():
            return self.model(dtype)(x0, x1, dt)[0, :, :h, :w].float()

    def tile_pair(self, a, b):
        dtype = torch.float16 if self.half else torch.float32
        out = self._infer(a, b, dtype)
        if dtype != torch.float32 and not bool(torch.isfinite(out).all()):  # NaN / inf in fp16: again in fp32
            self.fp32_tiles += 1
            out = self._infer(a, b, torch.float32)
        return out.clamp(0, 1)

    def __call__(self, a, b):
        _, H, W = a.shape
        ys, xs = axis_tiles(H, self.tile, self.overlap), axis_tiles(W, self.tile, self.overlap)
        self.tiles = len(ys) * len(xs)
        if self.tiles == 1:
            result = self.tile_pair(a, b).cpu()
            if self.bar is not None:
                self.bar.update(1)
            return result
        acc = torch.zeros((3, H, W))
        wsum = torch.zeros((H, W))
        for j, (y, th) in enumerate(ys):
            wy = ramp(th, j > 0, j + 1 < len(ys), self.overlap)
            for i, (x, tw) in enumerate(xs):
                wx = ramp(tw, i > 0, i + 1 < len(xs), self.overlap)
                piece = self.tile_pair(a[:, y:y + th, x:x + tw], b[:, y:y + th, x:x + tw]).cpu()
                weight = wy[:, None] * wx[None, :]
                acc[:, y:y + th, x:x + tw] += piece * weight
                wsum[y:y + th, x:x + tw] += weight
                if self.bar is not None:
                    self.bar.update(1)
        return acc / wsum.clamp(min=1e-8)


def _is_oom(error):
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return True
    try:
        import comfy.model_management

        return isinstance(error, comfy.model_management.OOM_EXCEPTION)
    except Exception:
        return "out of memory" in str(error).lower()


def _device():
    try:
        import comfy.model_management as mm

        return mm.get_torch_device()
    except Exception:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _free_memory(device, tile_pixels, dtype):
    """Ask ComfyUI to move other models off the GPU to make room for one tile."""
    try:
        import comfy.model_management as mm

        mm.free_memory(int(tile_pixels / 1e6 * GB_PER_MP[dtype] * 1024 ** 3) + 512 * 1024 ** 2, device)
    except Exception:
        pass


def interpolate_pair(run, a, b, multiplier):
    """The ``multiplier - 1`` frames between a and b [3, H, W] by halving: middle first, then the middles of
    each half. Returns them in time order."""
    frames = {0: a, multiplier: b}
    step = multiplier
    while step > 1:
        half = step // 2
        for k in range(half, multiplier, step):
            frames[k] = run(frames[k - half], frames[k + half])
        step = half
    return [frames[k] for k in range(1, multiplier)]


class FILMInterpolate:
    """FILM frame interpolation: N frames in, (N - 1) x multiplier + 1 out; the input frames stay as they are.

    multiplier 2 puts one frame between each pair (24 -> 48 fps, or 2x slow motion at the same fps), 4 / 8 / 16
    by halving again: FILM only makes the middle frame, so other counts would land at the wrong times. tile 0
    runs the whole frame; large frames need tiles (about 3 GB per megapixel in fp32, half in fp16), blended over
    overlap px -- keep the overlap above the largest motion between two frames. Out of memory halves the tile.
    Weights: models/film (film_net_fp32.pt is downloaded on first use; film_net_fp16.pt works the same). fp16
    runs on the GPU only; a tile that comes out NaN is run again in fp32.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "model": (model_names(), {"default": "film_net_fp32.pt",
                                          "tooltip": "Weights in models/film; film_net_fp32.pt and "
                                                     "film_net_fp16.pt are downloaded on first use."}),
                "multiplier": (MULTIPLIERS, {"default": "2",
                                             "tooltip": "Frames per input frame: 2 = one new frame between each "
                                                        "pair. Only powers of two: FILM makes middle frames."}),
                "precision": (["fp16", "fp32"], {"default": "fp16",
                                                 "tooltip": "fp16 halves the memory; GPU only, NaN tiles go "
                                                            "again in fp32."}),
                "tile": ("INT", {"default": 2048, "min": 0, "max": 16384, "step": 64,
                                 "tooltip": "Tile side in px, 0 = whole frame. Out of memory halves it."}),
                "overlap": ("INT", {"default": 256, "min": 0, "max": 2048, "step": 8,
                                    "tooltip": "Overlap between tiles in px; keep it above the largest motion "
                                               "between two frames."}),
            },
            "optional": {
                "fps": ("FLOAT", {"default": 24.0, "min": 0.0, "max": 1000.0, "step": 0.001,
                                  "tooltip": "Input frame rate; the fps output is this x multiplier."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "FLOAT", "STRING")
    RETURN_NAMES = ("images", "fps", "info")
    FUNCTION = "interpolate"
    CATEGORY = f"{CATEGORY}/video"
    DESCRIPTION = "FILM frame interpolation x2 / x4 / x8 / x16 on the local GPU, in tiles for large frames."

    def interpolate(self, images, model="film_net_fp32.pt", multiplier="2", precision="fp16", tile=2048,
                    overlap=256, fps=24.0):
        start = time.time()
        m = int(multiplier)
        count, height, width, channels = images.shape
        out_fps = fps * m
        if count < 2:
            return (images, out_fps, "FILM: fewer than 2 frames, nothing to interpolate")
        device = _device()
        half = precision == "fp16" and device.type == "cuda"
        dtype = torch.float16 if half else torch.float32
        out = torch.empty(((count - 1) * m + 1, height, width, channels), dtype=images.dtype)
        try:
            import comfy.utils

            bar_total = (count - 1) * (m - 1) * len(axis_tiles(height, tile, overlap)) * len(
                axis_tiles(width, tile, overlap))
            bar = comfy.utils.ProgressBar(bar_total)
        except Exception:
            bar = None

        size = int(tile)
        rgb = images[..., :3]
        pairs_done = 0
        runner = None
        while True:
            runner = _Runner(model, device, half, size, int(overlap), bar)
            tile_px = min(size or max(height, width), height) * min(size or max(height, width), width)
            if device.type == "cuda":
                _free_memory(device, tile_px, dtype)
            try:
                for p in range(pairs_done, count - 1):
                    a = rgb[p].movedim(-1, 0).float()
                    b = rgb[p + 1].movedim(-1, 0).float()
                    new = interpolate_pair(runner, a, b, m)
                    out[p * m, ..., :3] = rgb[p]
                    for k, frame in enumerate(new, 1):
                        out[p * m + k, ..., :3] = frame.movedim(0, -1).to(out.dtype)
                    if channels == 4:                              # alpha: a straight blend
                        for k in range(m):
                            t = k / m
                            out[p * m + k, ..., 3] = images[p, ..., 3] * (1 - t) + images[p + 1, ..., 3] * t
                    pairs_done = p + 1
                break
            except Exception as error:
                current = size or max(height, width)
                if not _is_oom(error) or current // 2 < 256:
                    raise
                size = max(256, (current // 2) // ALIGN * ALIGN)
                logging.warning("[FILM] out of memory: tile %d px and again", size)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        out[-1] = images[-1]
        if device.type == "cuda":
            try:
                import comfy.model_management as mm

                mm.soft_empty_cache()
            except Exception:
                torch.cuda.empty_cache()

        new_frames = (count - 1) * (m - 1)
        seconds = time.time() - start
        info = (f"FILM x{m}: {count} -> {out.shape[0]} frames, {fps:g} -> {out_fps:g} fps, "
                + (f"tile {size} overlap {overlap} ({runner.tiles} tiles a frame), " if runner.tiles > 1
                   else "whole frame, ")
                + ("fp16" if half else "fp32" + (" (fp16 on GPU only)" if precision == "fp16" else ""))
                + (f", {runner.fp32_tiles} tile(s) again in fp32: NaN" if runner.fp32_tiles else "")
                + f", {seconds / max(new_frames, 1):.2f} s a new frame")
        logging.info("[FILM] %s", info)
        return (out, out_fps, info)


_register_folder()

NODE_CLASS_MAPPINGS = {
    "ToolsFILMInterpolate": FILMInterpolate,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ToolsFILMInterpolate": "FILM Frame Interpolation (tools)",
}
