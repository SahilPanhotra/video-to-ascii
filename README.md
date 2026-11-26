# video-to-ascii

A fast Python tool that converts any video into a razor-sharp **4K pure 7-bit ASCII MP4** with the original audio preserved.

Every pixel in the output comes strictly from printable 7-bit ASCII glyphs (`chr(32)`–`chr(126)`) rendered onto a pure black (`#000000`) background—no Unicode block characters, no Braille patterns, and no underlying video overlay or alpha blending.

## Highlights

- **Strict 7-bit ASCII only** — Uses all 95 printable ASCII characters (`32–126`), pre-rendered into a `6×12` monospace NumPy font atlas sorted ascending by actual measured pixel ink density.
- **Fast vectorized rendering** — Replaces slow per-character `PIL.ImageDraw.text()` loops with cache-friendly `uint16` fixed-point NumPy array indexing across multi-threaded row strips, double-buffered directly into FFmpeg over `stdin`.
- **4K aspect-ratio-aware grid** — Defaults to `3840px` width (`640` columns at `6×12px`), automatically matching the input video's aspect ratio (e.g., `3840×2160` for `16:9`, `3840×1608` for `2.39:1` cinemascope).
- **Truecolor 24-bit color grading** — Colors each glyph using the exact area-averaged RGB of its corresponding video cell, with a slight gamma lift (`0.85`) and Rec.709 luminance-preserving saturation boost (`1.2×`) so dark or neon scenes stay vibrant on `#000000`.
- **Anti-flicker temporal hysteresis** — Schmitt-trigger hysteresis (`0.03` on normalized luminance) prevents compression noise from causing characters to flicker between frames.
- **Crisp H.264 output + original audio** — Pipes raw `rgb24` frames directly to FFmpeg (`libx264`, `-crf 15`, `-preset slow`, `-pix_fmt yuv420p`, Rec.709 color tags) and stream-copies the original audio track when rendering from the start.

## Requirements

- **Python 3.9+**
- **FFmpeg & FFprobe** available on `PATH`
- **A monospace TrueType/OpenType font** (auto-detected on Linux, macOS, and Windows, or pass any `.ttf`/`.otf`/`.ttc` via `--font`)
- **Python packages**: `numpy`, `opencv-python`, `Pillow`

### 1. Install FFmpeg

```bash
# Ubuntu / Debian
sudo apt update && sudo apt install -y ffmpeg

# macOS (Homebrew)
brew install ffmpeg

# Windows (winget)
winget install Gyan.FFmpeg
```

### 2. Install Python Dependencies

```bash
git clone https://github.com/SahilPanhotra/video-to-ascii.git
cd video-to-ascii

python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

### Convert a Full Video (4K Default)

```bash
python3 ascii_video.py input.mp4 -o output_ascii.mp4
```

You can also pass `-i/--input`:

```bash
python3 ascii_video.py -i input.mp4 -o output_ascii.mp4
```

### Quick 3-Second Preview + Full-Res PNG Inspection

Before encoding a long clip at 4K `-crf 15 -preset slow`, render a 3-second slice and save a lossless full-resolution PNG of a frame to inspect sharpness, font weight, and color:

```bash
python3 ascii_video.py input.mp4 \
  -o test_3s.mp4 \
  --start 0 \
  --duration 3 \
  --save-frame 30 \
  --save-png frame_30.png
```

Tip: If your clip starts with a dark fade-in or black intro, jump straight into an action timestamp with `--start` (e.g., `--start 14 --duration 3 --save-frame 30 --save-png preview.png`).

### Faster / Smaller Encodes (Optional)

High-frequency 4K ASCII text encoded at `-crf 15 -preset slow` produces very crisp text but can yield high bitrates (~150–300 Mbps) and take longer on CPUs with fewer cores. For faster renders or smaller files:

```bash
# 1080p width (320 columns @ 6x12px -> 1920x1080 for 16:9)
python3 ascii_video.py input.mp4 -o output_1080p.mp4 --width 1920

# Faster 4K encode with smaller file size
python3 ascii_video.py input.mp4 -o output_4k_fast.mp4 --crf 18 --preset medium
```

### Custom Font & Color Tuning

```bash
python3 ascii_video.py input.mp4 \
  -o output_custom.mp4 \
  --font /path/to/JetBrainsMono-SemiBold.ttf \
  --gamma 0.80 \
  --saturation 1.3 \
  --hysteresis 0.04
```

## CLI Reference

| Option | Default | Description |
| --- | --- | --- |
| `input` / `-i, --input` | *(required)* | Input video file path |
| `-o, --output` | `output_ascii.mp4` | Output MP4 file path |
| `--width` | `3840` | Output width in pixels (must be a multiple of `6`; height auto-matches aspect ratio in `12px` steps) |
| `--font` | *(auto)* | Path to a monospace `.ttf`, `.otf`, or `.ttc` font |
| `--font-size` | *(auto)* | Font size in pixels (auto-fitted to the `6×12` cell if omitted) |
| `--gamma` | `0.85` | Gamma lift applied before glyph mapping (`< 1.0` lifts dark tones) |
| `--saturation` | `1.2` | Rec.709 luminance-preserving saturation multiplier |
| `--hysteresis` | `0.03` | Temporal luminance threshold before a cell switches glyphs |
| `--black-floor` | `0.03` | Normalized luminance below this maps cleanly to space (`#000000`) |
| `--crf` | `15` | `libx264` Constant Rate Factor (lower = sharper / larger file) |
| `--preset` | `slow` | `libx264` speed/compression preset (`ultrafast`..`veryslow`) |
| `--start` | `0.0` | Start offset in seconds |
| `--duration` | *(full)* | Clip duration to render in seconds |
| `--save-frame` | `None` | 0-based rendered frame index to dump as a lossless PNG |
| `--save-png` | `None` | Output path for `--save-frame` PNG |
| `--workers` | `min(4, cpu_count)` | Number of NumPy rendering threads |

## How It Works

1. **Font Atlas Generation**: Renders all 95 printable 7-bit ASCII glyphs (`32–126`) into `6×12` grayscale bitmaps sharing a common baseline, sorts them by exact pixel ink coverage (`0.0` for space up to the densest glyph), and converts them to `[0..256]` `uint16` fixed-point masks.
2. **Cell Analysis**: Each decoded video frame is downsampled with `cv2.INTER_AREA` to `(rows, cols)` to compute true area-averaged cell RGB, gamma-lifted via a 256-entry lookup table, saturation-boosted in Rec.709 space, and latched through Schmitt-trigger hysteresis to pick the glyph index per cell.
3. **Vectorized Compositing**: Worker threads slice the grid into cache-sized row strips, index into the font atlas via `np.take`, multiply by 24-bit cell RGB using exact fixed-point `((mask * rgb + 128) >> 8)` arithmetic, and write directly into pre-allocated RGB24 buffers.
4. **Zero-Disk Piping**: A background writer thread streams raw RGB24 frames straight into `ffmpeg` over `stdin` (`pipe:0`), which converts RGB to BT.709 `yuv420p`, encodes with `libx264`, and muxes the original audio track.

## License

[MIT](LICENSE)
