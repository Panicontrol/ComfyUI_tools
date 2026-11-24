# ComfyUI_tools

A small pack of quality-of-life custom nodes for [ComfyUI](https://github.com/comfyanonymous/ComfyUI):
image sizing, mask editing, prompt building, AV inpainting helpers and workflow logic — the glue nodes you end up
rebuilding in every workflow.

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Panicontrol/ComfyUI_tools.git
```

Restart ComfyUI. The nodes appear under the **tools** category in the node menu.
There are no extra dependencies — the pack only uses `torch`, which ComfyUI already ships.

## Nodes

### tools/image

| Node | What it does |
| --- | --- |
| **Image Resize** | Resize by longest side, shortest side, megapixels, explicit width/height (up to 65536, step 1) or `scale_factor`. Keeps aspect ratio, snaps to a multiple of N (8 by default; 1 for exact sizes) and also outputs the resulting width/height as `INT`. Frames over 64 megapixels (in or out) are resized in float with Pillow's own filters (lanczos, bicubic, bilinear, box for area) a strip of rows at a time, on the GPU when there is one — no 8-bit detour and never two full frames in memory; 28816x9216 → 19584x6264 lanczos is within Pillow's own 8-bit rounding of it (mean 0.3, max 1.2 of a step). |
| **Upscale With Model (tiled)** | Runs an upscale model (Load Upscale Model) tile by tile: `tile` (1024) and `overlap` (32) in input px, `tiles_per_batch` tiles through the model at once, `precision` fp16 / bf16 under autocast (a tile that comes out NaN is run again in fp32), the model kept loaded between frames and runs. A quarter of the overlap at each inner tile edge is dropped (the model's edge effects) and the rest blended with a linear ramp, so the tiles put together give the whole-image result. The frame is put together in float32 on `output_device` (cpu); `downscale_to` (width_height or factor, lanczos / bicubic / area) resizes every tile's result straight to the final size with the same weights as resizing the whole result, so a 4x result never exists at full size. Out of memory halves the tile and runs the frame again. `info`: model, tile, precision, tiles and seconds a frame — for Save Image Sequence's `notes`. |
| **Image Pad To Ratio** | Pad an image out to a target aspect ratio with a chosen color and position. Returns the padded image plus a mask of the added area — ready to feed an outpainting pass. |
| **H3 DeGrid** | Removes the MiniMax H3 decoder's block grid from decoded frames, at H3's own resolution (1344 / 1920 / 2880 ...), before any resize: the jump in tone at every 8 px block boundary (every other one, the 16 px latent cell's, stronger), the 2 px parity of its last upsampling (larger even steps, by an amount that changes along the block) and, with `plateau` on, the flat tone of blocks on flat ground. The blocks shift on their own from frame to frame, so this is deblocking, not a fixed-pattern or notch filter: per boundary, the step across it minus the steps beside it, faded out at real edges (`edge_threshold`; `edge_weight` `above grain`, the default, counts only the steps above the frame's usual grain step, so flat ground is corrected in full; `linear` fades by the whole step), smoothed along the line (`smooth_along`), limited (`max_correction`, 0-255 units) and spread back as a ramp over `period` / 2 px each side; then `parity` does the same at every even step, two pixels wide, so the parity is removed position by position. Both fade out on texture (local sigma above the frame's median), so fine detail and its flicker stay as they were while flat ground, where the grid shows, is corrected in full. On shot_001 (2880x1632, grid.py blockiness2, R) this takes the grid from 1.45/1.31 to 1.06-1.08 and the parity from 1.32/1.27 to at most 1.02, keeping at least 97% of the detail and within +3% flicker. `plateau` uses flat pixels and mostly flat blocks only, so an edge through a block (a windowsill) is never shifted; on shot_001 it helps x but leaves y worse, so it is off by default. `period` 8 and phase 0 fit H3's own frames; 0 / -1 find them, once for the whole sequence (a resize by s moves the grid to 8 s px). Frames whose sides are not multiples of 32 px are not H3's own (fal 4K 3840x2160, 1080p) and pass through untouched (`h3_sizes_only`); so do frames without a grid at `period`, or with one of another period (`skip_when_clean`). Output stays float; `removed` shows the change x10 around grey; `info` gives the grid and parity measure before / after (R channel, 1.0 = none). Alpha untouched; `mask` limits where it works. Save with `bit_depth` 16 to keep the result: 8-bit rounding alone puts some of the grid back. |
| **Image Info** | Width, height, batch size, aspect ratio and a printable summary of an image batch. |
| **Load Image Sequence** | Load a folder of images — a rendered PNG sequence — as one `IMAGE` batch, with the alpha channel as `MASK`s. 16-bit PNGs load at full precision when OpenCV is installed (otherwise at 8 bits). `index` (control after generate: increment) moves a window of `count` frames per run, for sequences too long to load at once; `first_index`, `frame_number` (the first file's number, e.g. 1001 — link it to Save Image Sequence's `start_frame_index`) and `total` come out. |
| **Extend Sequence** | Stretch a batch to a minimum length by mirroring, looping or holding the last frame — e.g. a 98-frame render to the 124 frames a model requires. |
| **Image Flip** | Flip every frame of a batch — a whole video — `horizontal` (left ↔ right, a mirror image), `vertical` (top ↔ bottom) or `both` (turned by 180°). Optional `masks` are flipped the same way. The frame order stays as it is (playing backwards is Extend Sequence's `mirror`), and no pixel is resampled: flipping twice gives the input back exactly. |
| **Restore Sequence Length** | The reverse of Extend Sequence: cut the generated batch back to the original frame count before saving. Connect the pre-extension batch as `original`, or set `length`. |
| **Save Image Sequence** | Save a render into the project folder `save_folder`: the frames as `<new_folder>_v004/<new_folder>_v004.01001.png` (`need_save`; `format` png, jpg (8-bit 4:4:4, `jpg_quality`), tiff (deflate) or exr (half float, linear light from the sRGB frames; `exr_compression` piz or dwaa with the OpenEXR package, zip without it)), then `<new_folder>_v004.mp4` (`need_video`, H.264, `frame_rate`) and a zip of the frames (`need_zip`). Frames are written first, each under a temporary name until complete, so a failing mp4 never costs frames. Frames larger than `video_max_side` (8192; libx264 stops at 16384) follow `video_oversize`: downscale (an mp4 preview with that longer side), skip, or error after the frames. `async_write` encodes and writes the frames on background threads and returns at once (waited for before the mp4 or zip; a failure shows on the next run). `number_version` steps up every run (*control after generate* → `increment`); frames start at `start_frame_index` (1001) with `padding_frame_name` digits (5); masks go into the alpha (not with jpg); existing files are kept unless `overwrite` is on. The mp4 carries the workflow — drop it onto ComfyUI to load the graph back (`embed_workflow`); `save_workflow_json` also writes it as `<new_folder>_v004.json`. Connect a `latent` to save it next to the video too, as `<new_folder>_v004.latent` (MiniMax H3 video+audio included), for Load Latent From. Connect `notes` (e.g. the `info` of the graph's Shot Paths nodes joined by Text Concat with a `\n` delimiter) to record what the version is made of: the version name on the first line, then the notes, in the mp4's `notes` tag and in `<new_folder>_v004.notes.txt`. `bit_depth` 16 writes png / tiff frames with 16 bits per channel, straight from float; the mp4 stays 8-bit. `dither` adds triangular dither (~0.4 of an 8-bit step, one pattern for all frames) before rounding to 8 bits, so the rounding does not put H3 DeGrid's removed steps back on the block edges; it adds a little flicker, so keep frames at 16 bits where you can. |

**Load Image Sequence** takes a folder path (absolute, `~/…`, or relative to
ComfyUI's input folder) and a `pattern` of comma separated globs (`*.png` by
default, `frame_*.png, render_*.png` also works). Frames are ordered the way a
sequence reads — `frame_2` before `frame_10` — or by modification time or size,
optionally reversed. `start_index`, `step` and `count` slice a long render into
pieces (every 2nd frame, the next 16, …). Since a batch needs one size, a frame
that does not match the first one is an error unless `on_size_mismatch` is set
to `resize` or `skip`. Outputs the batch, the masks, the frame `count` and the
`filenames` that went in, and it re-runs when the folder's contents change, not
just when its path does.

**Extend Sequence** takes any `IMAGE` batch (and optionally its `MASK`s) and a
target `length`. `mirror` plays the frames forward and then back without
repeating the frame it turns on (`0 1 2 3 2 1 0 1 …`), so 98 frames extended to
124 are frames 0–97 followed by 96 down to 71. `loop` starts over from frame 0
and `hold_last` freezes on the final frame. A batch that is already long enough
passes through whole unless `trim_longer` cuts it to exactly `length`. Besides
the batch and masks it outputs the `count` and `frame_order`, the source index
of every output frame.

### tools/mask

| Node | What it does |
| --- | --- |
| **Mask Grow / Feather** | Grow or shrink a mask by N pixels, soften the edge with a Gaussian feather, optionally invert. |
| **Mask Combine** | Union, intersection, difference, add, multiply or xor of two masks, with a strength factor for the second one. Mismatched sizes are resampled automatically. |
| **Mask Bounding Box** | Bounding box (x, y, width, height) of the non-empty area of a mask, with optional padding, plus the mask's coverage ratio. |

### tools/av

| Node | What it does |
| --- | --- |
| **Audio Mask** | Builds the `audio_mask` that [LanPaint](https://github.com/scraed/LanPaint) **AV Encode** requires: a `MASK` of shape `[F]` at the video frame rate, `1` = regenerate the audio at that moment, `0` = keep it. Defaults to an all-zero stub for video-only inpainting; can also regenerate everything or only the time ranges you list. |
| **Video Add Silent Audio** | Gives a soundless video a silent audio track exactly as long as the picture, so AV Encode stops raising *"the video has no audio track to encode"*. A video that already has audio is passed through untouched unless you ask for a replacement. |
| **Silent Audio** | A standalone silent `AUDIO` track, sized from a video, a frame count or plain seconds. |

Frame count and fps for the mask are taken from the connected `video`, or from
a per-frame `video_mask` (whose frame count wins), or from the widgets when
nothing is connected — so the mask always matches the clip you feed AV Encode.

Video-only inpainting on a clip with no sound at all:

```
Video -> Video Add Silent Audio -> LanPaint AV Encode (video)
mask -> LanPaint AV Encode (mask)
Audio Mask, mode keep_all -> LanPaint AV Encode (audio_mask)
```

`Audio Mask` modes: `keep_all` (zeros — the stub), `regenerate_all` (ones),
`intervals` (seconds, one range per line: `0.5-2.0`; the editor's
`[{"start": 0.5, "end": 2.0}]` JSON is accepted too, with the same frame
rounding LanPaint uses).

Both silence nodes default to a 32 kHz sample rate, which is what the MiniMax
H3 audio VAE runs at, so LanPaint never has to resample (that path needs
`torchaudio`).

### tools/video

| Node | What it does |
| --- | --- |
| **FILM Frame Interpolation (tools)** | FILM (Frame Interpolation for Large Motion) on your own GPU: N frames in, (N − 1) × `multiplier` + 1 out, the input frames unchanged, `fps` out = `fps` in × `multiplier`. `multiplier` is 2, 4, 8 or 16 only: FILM always makes the frame halfway between two (its time input is ignored), so x4 is the middle frame and then the middles of each half — any other count would put frames at the wrong times. `precision` fp16 on the GPU (a tile that comes out NaN is run again in fp32). FILM takes about 3 GB of GPU memory per megapixel in fp32 and half that in fp16, so large frames go in tiles: `tile` (2048, 0 = whole frame) and `overlap` (256, keep it above the largest motion between two frames), blended with a linear ramp; out of memory halves the tile. Weights go in `models/film`: `film_net_fp32.pt` and `film_net_fp16.pt` ([dajes/frame-interpolation-pytorch](https://github.com/dajes/frame-interpolation-pytorch/releases)) download on first use, and the copies ComfyUI-Frame-Interpolation already has are found too. Alpha is blended straight. |
| **Tools Video Reel: concat + stamp** | Concatenate mp4 clips into one reel at `output_path` (H.264, `crf`), with each clip's own text stamp in the top-left corner on a translucent box. `items` holds one block per clip, separated by a blank line: the clip's absolute path, then its stamp lines. Clips of another size are fitted into `width` × `height` on black; `frame_step` 2 with `frame_rate` 12 keeps every second frame. Frames are streamed, so long reels never sit in memory; an existing reel is kept unless `overwrite` is on. |

### tools/shot

Folders of a staged pipeline: `<root>/<shot>/_tmp/<stage>/<name>_vNNN.*` per stage, picked results in `<root>/<shot>/final/<shot>_final_vNNN/`. `base` is the shot's one versioned chain, `_tmp/base/<shot>_vNNN`: generation writes v001, and every detail pass (`02_track` → `03_detail` for one object, then the merge) reads the latest base and writes the next version; `05_upscale` and final take the latest. Per object: `02_track` and `03_detail` (`<shot>_<object>_vNNN`). The older `01_generate`, `04_merge` and `04_upscale` still work. A version's main file is its `.latent`; the mp4 is a preview that can always be decoded from it, so a version exists when either is there -- a base from elsewhere is just `_tmp/base/<shot>_v001.latent`, checked by H3 Latent Check in the graphs that take it.

| Node | What it does |
| --- | --- |
| **Shot Paths** | Every path one stage of one shot needs, set in one place: `save_folder` and `new_folder` (`<shot>` or `<shot>_<object>`) for Save Image Sequence, and the `source_video` / `source_latent` / `source_frames` of `source_stage` -- `source_version` 0 picks the latest one on disk (the node reruns when that folder changes) and returns the version it chose. Versions are found by their `.latent` and their `.mp4` alike; a missing source (neither file) gives an error listing the versions that exist, and the three paths come out as usual even when one of the files is missing. `stage` base with `source_stage` base is a detail pass: the source is the latest base, Save writes the next one in the same folder. base has no objects, so `object` / `source_object` are ignored there (and `info` says so). `info` is one line naming the file actually picked -- `base <- base shot_01_v002`, `03_detail <- 02_track shot_01_fly_v001`, `base <- none` -- with `(no mp4)` / `(no latent)` at the end when that file is missing, for Save Image Sequence's `notes`. Creates no folders. |
| **Shot Finalize** | Copies picked results (`items`, one per line: `base v003 -> final`, `base v001 -> generation`, `02_track v004 fly -> mask_fly`) into a new `<shot>_final_vNNN`, renamed: video, PNG folder (`copy_frames`), `.latent` (`copy_latents`), workflow `.json`, `.notes.txt`, plus a `manifest.md` with sizes, the models, seeds, steps, denoise and prompt texts read from each mp4's embedded prompt, and each result's notes (mp4 tag, else `.notes.txt`). A result with only its `.latent` brings that `.latent` (whatever `copy_latents` says) and the manifest notes `mp4 нет`. A `base vNNN` item also gets «История базы»: the notes of every base version from v001 up to it, in order (`нет файла` for a missing one). Everything is checked before anything is copied; existing final folders are never touched; `dry_run` (on by default) only shows the plan. `delete_tmp` removes `<shot>/_tmp` only after every copy worked and only when `confirm_delete` holds the shot name -- to the recycle bin when `send2trash` is installed. The report shows on the node. |

#### Long sequences, one frame per run

A sequence too long for memory (5400 frames of 7204x2304 is ~1 TB as float32) runs one piece at a time: unpack the video once (`ffmpeg -i seq01.mp4 -start_number 1001 frames/seq01.%05d.png`), load it with Load Image Sequence (`count` 1, `index` stepping), save with Save Image Sequence (`need_video` off, `async_write` on, `frame_number` → `start_frame_index`), export the graph with *Workflow → Export (API)* and run `python scripts/queue_sequence.py graph_api.json --load-node <id> --done "<output folder>/<name>_v001.{frame:05d}.png" --server http://127.0.0.1:8190`. It queues the graph once per index (one run ahead), skips frames whose output exists — the same command carries on after a crash — logs seconds per run to a CSV and clears ComfyUI's history as it goes. Models stay loaded between runs.

### tools/latent

| Node | What it does |
| --- | --- |
| **Save Latent To** | Save a `LATENT` to any folder (created if missing) as `<prefix>_00001.latent`, `_00002`, … Keeps everything in the latent: MiniMax H3 video+audio `NestedTensor`s, `noise_mask`, dtype. Also outputs the saved `path`. |
| **Load Latent From** | Load a `.latent` file from any path — absolute, or relative to ComfyUI's output or input folder — and rebuild the latent exactly. Also reads files saved by ComfyUI's own Save Latent. |
| **H3 Latent Warmup** | Prepend warmup frames to a MiniMax H3 latent so the network has something sacrificial to settle on before the real clip, then trim them off. `frames` (snapped to a multiple of 17) are prepended by freezing the first frame; a multiple of 17 frames is exactly 5 latent tokens, so the original clip stays bit-identical at the end with its VAE decode alignment unchanged, and the length stays on H3's 17k+5 grid. The audio part and a `noise_mask` are extended to match. Outputs the latent, `warmup_frames` (how many frames were prepended, for trimming), an `info` line and `frame_count` (the total frame count after warmup — feed it to the next node's length instead of the original). |
| **H3 Encode Still** | For trying latent img2img on MiniMax H3 stills: takes the still latent you would sample (e.g. Fizgig H3 Still Latent), encodes the image with the H3 video VAE at that latent's size and swaps it in as the video part, keeping the audio part H3 needs. Batch 1, as H3 requires; sample with denoise below 1. |
| **H3 Latent Mask Merge** | Merge two MiniMax H3 latents by a mask: black keeps `latent_a` (e.g. the plate encoded with the H3 VAE), white takes `latent_b` (the generation). The mask can be one frame or one per frame; it is area-downscaled to the latent grid and mapped onto H3's tokens (1, 4, 4, 4, 4 frames), `temporal` = `min` keeps `latent_a` for a whole token if any of its frames is black. Same video size required; audio from either latent. `set_noise_mask` attaches the mask so the next sampler redraws only the white area. `grow` (px, + widens the white area) and `feather` (px, Gaussian, 32 by default) shape the mask edge before it goes to the 16 px latent grid. |
| **MiniMax H3 Noise Mask** | Puts a pixel mask on MiniMax H3's latent grid and sets it as the latent's `noise_mask` — in place of SetLatentNoiseMask, where that step happens unseen inside the sampler. Works on the video latent (VAE Encode → this node → Concat AV Latent) or on the joint AV latent, where `audio_mask` sets the audio part (keep = 0, regenerate = 1, none = as it came). In order: `invert`; `binarize` thresholds every pixel at `threshold` (0.02) before anything is averaged, so thin lines survive; the mask's length is fitted to the video's (`length_mismatch`: error names both counts, hold_last repeats the last frame, trim cuts a longer mask; one frame always holds for the whole video); each 16×16 px block becomes one cell (`spatial_mode` max: any pixel; mean; coverage: the share of the block from `coverage` up); the frames of each latent frame become one (`temporal_mode` max / mean / first — grouped as the VAE groups them, 1, 4, 4, 4, 4 of every 17); then `grow_cells` (±, 16 px each), `grow_frames` (latent frames each way) and `feather_cells` (only with `binarize` off). The grid's size is read from the latent. Outputs: the `latent`; `mask_preview`, that mask back on the pixels and frames as flat blocks; `info`, one line (sizes, share of cells masked on average and at most, what was done with the length), also logged; and `preview`, the frames (`image`, dimmed; black without) with the cells in green, the source mask's outline in white, source pixels the grid lost in red, the frame / latent frame / masked share in the corner and, with `preview_grid`, the cell lines. See [how the mask reaches the model](#minimax-h3-noise-mask-how-the-mask-reaches-the-model). |
| **H3 Latent Crop** | Crop a MiniMax H3 latent in space and time and keep it valid for H3: the box widens outward to the 32 px grid H3 patches on, `start_frame` snaps to a multiple of 17 and `length` to 17k + 5 frames, and the audio part is cut to the same frames. With a `mask` the box is the union of its white area over the cropped frames: `threshold`, `despeckle` (ignore stray specks), `padding` in pixels plus `padding_percent` of the object, then optionally grown to an `aspect_ratio` (as exact as the 32 px grid allows) and a `min_size` short side around the object's centre. `time_from_mask` takes the frames from the mask too -- only where it is white, plus `time_padding`. The box stays fixed for the whole piece: a latent is one rectangle. Outputs the piece, the `crop` for pasting back, the mask cut to the box, an `info` (crop and object size, how much of the crop the object fills, a warning below 512 px) and a `preview` with the object box (green) and crop box (yellow) drawn on a frame of `image`, or on the mask. |
| **H3 Latent Paste** | Put a piece from H3 Latent Crop back into the full latent at the same size. Pastes the whole box, or only a mask's white area (full-frame or crop-sized); `feather` fades the edge inside the pasted area (capped at a quarter of the box), so nothing outside the box changes. Audio from the full latent or the piece. |
| **H3 Latent Diff Mask** | Find what a prompt edit changed: compare the source and edited MiniMax H3 latents (same size and frame count) per 16 px cell, after removing the overall colour drift regeneration adds and scaling each channel by the source's spread. Threshold automatic (Otsu) or manual, specks and holes cleaned, smoothed over time, then `grow` / `feather`. Outputs a per-frame `mask` (white = changed) for H3 Latent Mask Merge, a `heatmap` of the change score at 1/4 size, and an `info` line with the changed share. |
| **H3 Decode Frames** | Decode only the frames you want to look at from a MiniMax H3 latent (`0, 24, 48-60`, `0-123:24` every 24th, `-1` the last). Only the 17-frame groups holding them are decoded; with `exact` the group before is decoded too as context, so the frames match a full VAE Decode exactly. |
| **Latent Info** | Everything that can be read from a latent, shown on the node after a run: type (MiniMax H3 video+audio, video, image), size in pixels and latent cells, frames, tokens and seconds, whether the length is on H3's 17k+5 grid and the sides on its 32 px grid, the audio part's length, dtype and device, value statistics with NaN/Inf and all-zero latents flagged, `noise_mask` coverage and any other keys. The latent passes through; `info`, `frames`, `width`, `height` are outputs too. |
| **H3 Latent Check** | Stops the graph before decoding or sampling when a MiniMax H3 latent is not what it expects: size in px (`width` / `height`, default 1344x768, 0 = any), video `frames` (0 = any), frames on the 17k+5 grid (`frame_grid`) and an audio part (`require_audio`), read the way Latent Info reads them. Any mismatch is an error listing all of them, e.g. `latent check: 1280x720 (expected 1344x768); 120 frames not on 17k+5 grid; no audio part`. The latent passes through unchanged, with a one-line `info` (`1344x768, 124 frames (5.17 s @24), audio yes`), shown on the node too. |
| **H3 Latent Resize** | Resize a MiniMax H3 latent in space, down as well as up (the H3 Latent Upscaler models only go up). Only the video part is resized, frame by frame; audio and frame count stay, a `noise_mask` follows the video, and the size snaps to the 32 px grid. By `scale`, or `width` / `height` in px (one of them keeps the aspect). `area` averages cells and suits downscaling. Resizing latents is an approximation: decode / resize / encode, or a low-denoise pass, gives the cleanest result. |
| **H3 Tile Prompts** | A prompt per tile of H3 Masked Split Upscale's grid -- the same grid, built from the same `latent` and `spatial_split_param`. Tiles are `r<row>c<col>` from the top left, shown on `tile_map` (drawn on `image`, a frame of the shot at any size, else on grey; green = own prompt). `prompts` takes one line per tile: `r0c1: a fly on the glass`, a comma list `r1c0, r1c2: ...`, `r0c*` for a row, `r*c0` for a column, `*` for every tile; lines without a tile continue the prompt above, and the more specific key wins. Each prompt is `template` with `{tile}` replaced -- keep the shared style, light and lens there so neighbouring tiles match at the seams -- and is encoded once with `clip`. Only the text changes per tile: keyframes and references stay those of the upscale's `conditioning`. A latent or grid that differs from the upscale's is an error. Loads only inside ComfyUI. |
| **H3 Masked Split Upscale** | Tiled MiniMax H3 latent refine (split in time and space, anchors, colour match, seam polish) that redraws only a `mask`: white = redraw, black = keep the input latent, re-injected at every sampling step and restored exactly at the end. `mask_grow` (32 px) and `mask_feather` (32 px Gaussian radius, a ~64 px hand-over), in pixels of the latent's frame whatever the mask's size, widen and soften the mask's edge first; with grow >= feather the object's own edge stays fully redrawn and the hand-over to the plate falls on the background around it. `skip_frozen_tiles` does not sample tiles and seams the mask leaves all black -- same result, faster when the masked object is small. `tiles` = `around mask` drops the frame grid: per temporal chunk every white blob of the mask (plus `context` px) gets one `tile_size` square centred on it, anywhere on the 32 px grid; blobs whose squares would overlap are merged, and a blob too big for one square gets its own small grid with the spatial params' overlap and fade. Connect `tile_prompts` from H3 Tile Prompts to give every tile its own prompt (tiles without one, and seam polish, keep `conditioning`; an around-mask window takes the prompt of the grid tile nearest its centre). Use with **H3 Temporal / Spatial Split Params (tools)**; the split param nodes of the original pack plug in too. Based on MMH3 Split Upscale from [Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler) by LBH-123-AI (MIT), kept here under its own node ids so it does not depend on that pack's updates. Loads only inside ComfyUI. |

#### MiniMax H3 Noise Mask: how the mask reaches the model

Read from ComfyUI 0.41.3's source, and checked against its own functions:

- **Grid.** The H3 video VAE is 16× in space. In time it cuts the video into 17-frame clips; each clip becomes 5
  latent frames covering 1, 4, 4, 4, 4 frames — the first frame of *every* clip is on its own — and the last 3
  latent frames of the video are dropped. So a video is F = 17k + 5 frames and T = 5k + 2 latent frames
  (124 ↔ 37, 141 ↔ 42).
- **SetLatentNoiseMask** stores the pixel mask as `[F, 1, H, W]`, and the sampler (`comfy.utils.reshape_mask`)
  resizes it to the latent with trilinear interpolation: time is spread evenly over the frames, not by the VAE's
  groups, and each cell is read from the 2×2 pixels at its centre. A 7 px contour band moving 3 px a frame came
  out as 0 in 64% of the cells it touches, and gray in half of the rest.
- **This node's mask** is `[1, 1, T, h, w]`, the latent's own size, and that resize leaves it exactly as it is.
- **AV latent.** Concat AV Latent keeps the video mask as it is and gives the audio a mask of ones (regenerate)
  unless the audio latent has its own; the pair is a `NestedTensor` (video mask, audio mask `[1, 32, 2, T_audio]`).
  The node on the joint latent with `audio_mask` regenerate gives the same two masks.
- **Gray keeps the source.** At every step the sampler takes mask × the model's result + (1 − mask) × the source
  latent, and H3 also runs a masked patch at sigma × mask — a 0.5 mask at denoise 1.0 behaves like denoise 0.5.
  Hence `binarize` on by default.
- **32 px patches.** H3's transformer works on 2×2-cell patches. A patch with any masked cell is generated as a
  whole, at the largest mask value of its cells, but only its masked cells take the result — the others are set
  back to the source at every step. The mask's own resolution stays one cell (16 px).

### tools/text

| Node | What it does |
| --- | --- |
| **Text Concat** | Join up to four text inputs with a delimiter, skipping empty ones (`\n` and `\t` work in the delimiter). |
| **Text Template** | Fill `{a}`, `{b}`, `{c}` placeholders in a multiline template. |
| **Clean Prompt** | Collapse whitespace, drop empty and duplicate tags, optionally lowercase; also returns the tag count. |
| **Prompt Paragraphs** | Write a prompt as separate paragraphs, one editable cell each, and get a single `STRING` out — one node in place of a chain of text nodes feeding String Concatenate. |

**Prompt Paragraphs** has 12 cells; the `paragraphs` widget sets how many are in
use, and a small frontend script hides the rest. Hiding is cosmetic — the text
stays in the widget, so lowering the count and raising it again brings the
paragraph back. Cells also accept `STRING` links, so a shared paragraph can come
from another node.

Cells size themselves to their own text: a one-line paragraph gets a one-line
cell, a long one grows up to 20 lines and then scrolls. To make every cell the
same height instead, right click the node → **Cell height** and give it a line
count (0 goes back to fitting the text). That setting is stored as a node
property, not a widget, so it travels with the workflow without disturbing the
cells.

Other widgets: `separator` (blank line, new line, space, comma, none, custom —
`\n` and `\t` work in `custom_separator`), `skip_empty`, `strip`, and
`comment_prefix` (default `//`) which mutes any cell that starts with it — handy
for parking a paragraph while you iterate. Outputs the joined `text` and `used`,
the number of paragraphs that actually made it in.

### tools/logic

| Node | What it does |
| --- | --- |
| **Switch Any** | Route one of two inputs of any type through a boolean. Lazy — only the selected branch is evaluated. |
| **Resolution Preset** | Common SD1.5 / SDXL / HD resolutions with orientation, scaling and multiple-of rounding. |
| **Seed Range** | Derive three extra deterministic seeds from one seed and an offset. |
| **Version Counter** | A version number that goes up by one on every run — ComfyUI's own *control after generate* switch, set to `increment` by default. Outputs the `INT` and a `label` such as `v004` (`prefix` + zero `padding`). |

## Adding a node

1. Create `comfyui_tools/<something>_nodes.py`.
2. Write a class with `INPUT_TYPES`, `RETURN_TYPES`, `FUNCTION` and `CATEGORY`.
3. Export `NODE_CLASS_MAPPINGS` and `NODE_DISPLAY_NAME_MAPPINGS` from the module.

Any module whose name ends with `_nodes` is discovered and merged automatically by
`comfyui_tools/__init__.py`; duplicate node ids raise on load.

Browser-side scripts live in `web/`, which `WEB_DIRECTORY` serves at
`/extensions/ComfyUI_tools/`. Keep them in that folder's root — a script one
level deeper resolves `../../scripts/app.js` to `/extensions/scripts/app.js`
and never loads — and keep them cosmetic: every node must still work with the
script missing.

Widget order is part of a node's contract: ComfyUI restores widget values by
position, so a widget added among the existing ones shifts every value after it
in workflows people have already saved. Append new widgets after the old ones,
and keep editor-only settings in node properties instead.

## Tests

```bash
pip install pytest
python -m pytest
```

The suite runs standalone — it does not need a ComfyUI checkout, only `torch`.

## License

MIT — see [LICENSE](LICENSE).
