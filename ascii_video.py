#!/usr/bin/env python3
"""Fast pure 7-bit ASCII 4K video renderer using vectorized NumPy indexing and FFmpeg piping."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEFAULT_OUTPUT = "output_ascii.mp4"
CELL_W = 6
CELL_H = 12
ASCII_CHARS = [chr(code) for code in range(32, 127)]  # Strict 7-bit printable ASCII (32..126)

FONT_CANDIDATES = [
    # Linux
    "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-SemiBold.ttf",
    "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Bold.ttf",
    "/usr/share/fonts/truetype/jetbrains-mono-zorin-os/JetBrainsMono-SemiBold.ttf",
    "/usr/share/fonts/truetype/jetbrains-mono-zorin-os/JetBrainsMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    "/usr/share/fonts/truetype/roboto-mono/RobotoMono-Bold.ttf",
    "/usr/share/fonts/truetype/ubuntu/UbuntuMono-B.ttf",
    # macOS
    "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/Library/Fonts/JetBrainsMono-Bold.ttf",
    # Windows
    "C:/Windows/Fonts/consolab.ttf",
    "C:/Windows/Fonts/courbd.ttf",
    "C:/Windows/Fonts/lucon.ttf",
]


def probe_video(input_path: Path) -> dict:
    """Read video and audio stream metadata via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(input_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    video_stream = next((s for s in data["streams"] if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise RuntimeError(f"No video stream found in {input_path}")
    has_audio = any(s.get("codec_type") == "audio" for s in data["streams"])

    fps_str = video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "30/1"
    fps_frac = Fraction(fps_str)
    if fps_frac <= 0:
        fps_frac = Fraction(video_stream.get("r_frame_rate", "30/1"))

    duration = float(video_stream.get("duration") or data["format"].get("duration") or 0.0)
    nb_frames = video_stream.get("nb_frames")
    total_frames = int(nb_frames) if nb_frames and nb_frames.isdigit() else int(round(duration * float(fps_frac)))

    return {
        "width": int(video_stream["width"]),
        "height": int(video_stream["height"]),
        "fps_str": f"{fps_frac.numerator}/{fps_frac.denominator}",
        "fps": float(fps_frac),
        "duration": duration,
        "total_frames": total_frames,
        "has_audio": has_audio,
    }


def resolve_font_path(user_font: Optional[str]) -> str:
    """Find a crisp monospace TrueType font."""
    if user_font:
        if not Path(user_font).is_file():
            raise FileNotFoundError(f"Font not found: {user_font}")
        return user_font
    for candidate in FONT_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    # Fallback via fontconfig (Linux / macOS with fontconfig)
    if shutil.which("fc-match"):
        fc = subprocess.run(
            ["fc-match", "-f", "%{file}", "monospace:weight=bold"],
            capture_output=True,
            text=True,
        )
        if fc.returncode == 0 and fc.stdout.strip() and Path(fc.stdout.strip()).is_file():
            return fc.stdout.strip()
    raise RuntimeError("Could not locate a monospace TrueType font; specify one with --font /path/to/font.ttf.")


def build_font_atlas(
    font_path: str,
    cell_w: int = CELL_W,
    cell_h: int = CELL_H,
    font_size: Optional[int] = None,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Pre-render all 95 7-bit printable ASCII glyphs into a density-sorted NumPy atlas.

    Returns:
        atlas_u16: shape (95, cell_h, cell_w), uint16 in [0, 256] (fixed-point exact alpha)
        sorted_chars: list of 95 ASCII characters sorted ascending by pixel ink density
        densities: shape (95,), float32 actual ink density in [0, 1]
    """
    if font_size is None:
        # Pick the largest font size whose vertical span across all 95 ASCII glyphs fits cell_h
        chosen_size = 9
        for sz in range(cell_h + 2, 5, -1):
            test_font = ImageFont.truetype(font_path, sz)
            bboxes = [test_font.getbbox(ch) for ch in ASCII_CHARS]
            min_y = min(b[1] for b in bboxes if b)
            max_y = max(b[3] for b in bboxes if b)
            wide_count = sum(1 for b in bboxes if b and (b[2] - b[0]) > cell_w)
            if (max_y - min_y) <= cell_h and wide_count <= 2:
                chosen_size = sz
                break
        font_size = chosen_size

    font = ImageFont.truetype(font_path, font_size)
    bboxes = [font.getbbox(ch) for ch in ASCII_CHARS]
    min_y = min(b[1] for b in bboxes if b)
    max_y = max(b[3] for b in bboxes if b)
    h_span = max_y - min_y
    # Single shared vertical offset preserves true typographic baseline (., -, ^, _, descenders)
    y_off = (cell_h - h_span) // 2 - min_y

    entries: list[tuple[float, str, np.ndarray]] = []
    for ch in ASCII_CHARS:
        img = Image.new("L", (cell_w, cell_h), 0)
        draw = ImageDraw.Draw(img)
        bb = font.getbbox(ch)
        x_off = (cell_w - (bb[2] - bb[0])) // 2 - bb[0] if bb else 0
        draw.text((x_off, y_off), ch, fill=255, font=font)
        arr = np.asarray(img, dtype=np.uint8)
        density = float(arr.mean() / 255.0)
        entries.append((density, ch, arr))

    # Stable sort ascending by actual pixel ink density; space (0.0) is guaranteed at index 0
    entries.sort(key=lambda item: item[0])
    assert entries[0][1] == " " and entries[0][0] == 0.0, "Space must be index 0 with zero ink"
    assert len(entries) == 95 and all(32 <= ord(e[1]) <= 126 for e in entries)

    densities = np.array([e[0] for e in entries], dtype=np.float32)
    sorted_chars = [e[1] for e in entries]
    atlas_u8 = np.stack([e[2] for e in entries], axis=0)  # (95, cell_h, cell_w)
    # Map [0..255] -> [0..256] so ((color * alpha + 128) >> 8) == round(color * alpha_u8 / 255)
    atlas_u16 = (atlas_u8.astype(np.uint16) * 256 + 127) // 255
    return atlas_u16, sorted_chars, densities


class FastAsciiRenderer:
    """Vectorized, cache-friendly, multi-threaded 7-bit ASCII frame renderer."""

    def __init__(
        self,
        atlas_u16: np.ndarray,
        rows: int,
        cols: int,
        gamma: float = 0.85,
        saturation: float = 1.2,
        hysteresis: float = 0.03,
        black_floor: float = 0.03,
        workers: Optional[int] = None,
    ) -> None:
        self.atlas_u16 = np.ascontiguousarray(atlas_u16)
        self.num_chars, self.cell_h, self.cell_w = self.atlas_u16.shape
        self.rows = rows
        self.cols = cols
        self.out_h = rows * self.cell_h
        self.out_w = cols * self.cell_w
        self.saturation = np.float32(saturation)
        self.hysteresis = np.float32(hysteresis)
        self.black_floor = np.float32(black_floor)

        # Precompute gamma lookup table for uint8 -> float32 [0, 1]
        self.gamma_lut = (np.arange(256, dtype=np.float32) / 255.0) ** np.float32(gamma)

        # Temporal hysteresis state
        self.latched_lum: Optional[np.ndarray] = None
        self.char_idx = np.zeros((rows, cols), dtype=np.int32)
        self.rgb_u16 = np.zeros((rows, cols, 3), dtype=np.uint16)

        # Multi-threaded row-strip compositing (NumPy releases GIL in ufuncs/take/copyto)
        self.workers = workers or min(4, max(1, os.cpu_count() or 1))
        self.strip = 5
        self.bands = [
            (i * rows // self.workers, (i + 1) * rows // self.workers)
            for i in range(self.workers)
        ]
        self._bufs = [
            np.empty((self.strip, self.cell_h, cols, self.cell_w, 3), dtype=np.uint16)
            for _ in range(self.workers)
        ]
        self._gbufs = [
            np.empty((self.strip, cols, self.cell_h, self.cell_w), dtype=np.uint16)
            for _ in range(self.workers)
        ]
        self._pool = ThreadPoolExecutor(max_workers=self.workers)

    def close(self) -> None:
        self._pool.shutdown(wait=True)

    def _compute_cells(self, frame_bgr: np.ndarray) -> None:
        # Exact area-averaged cell RGB
        cells_bgr = cv2.resize(frame_bgr, (self.cols, self.rows), interpolation=cv2.INTER_AREA)
        cells_rgb = cells_bgr[:, :, ::-1]

        # Slight gamma lift (0.85) via L1-cached LUT
        rgb_g = self.gamma_lut[cells_rgb]  # (rows, cols, 3) float32 in [0, 1]

        # Rec.709 normalized luminance
        lum = (
            np.float32(0.2126) * rgb_g[..., 0]
            + np.float32(0.7152) * rgb_g[..., 1]
            + np.float32(0.0722) * rgb_g[..., 2]
        )

        # Luminance-preserving saturation boost (1.2x)
        lum_3 = lum[..., None]
        rgb_sat = np.clip(lum_3 + self.saturation * (rgb_g - lum_3), 0.0, 1.0)
        np.rint(rgb_sat * np.float32(255.0), out=rgb_sat)
        self.rgb_u16[:] = rgb_sat.astype(np.uint16)

        # Schmitt-trigger temporal hysteresis on normalized luminance
        if self.latched_lum is None:
            self.latched_lum = lum.copy()
            update_mask = None
        else:
            diff = np.abs(lum - self.latched_lum)
            update_mask = diff >= self.hysteresis
            # Always clear cleanly to space on pure black and latch to peak on pure white
            if self.black_floor > 0.0:
                update_mask |= (lum < self.black_floor) & (self.latched_lum >= self.black_floor)
            update_mask |= (lum >= 0.999) & (self.latched_lum < 0.999)
            self.latched_lum[update_mask] = lum[update_mask]

        # Map normalized luminance -> density-sorted ASCII glyph index [0..94]
        eff_lum = self.latched_lum
        if self.black_floor > 0.0:
            scaled = np.clip((eff_lum - self.black_floor) / (1.0 - self.black_floor), 0.0, 1.0)
            idx = np.rint(scaled * np.float32(self.num_chars - 2)).astype(np.int32) + 1
            idx[eff_lum < self.black_floor] = 0
        else:
            idx = np.rint(eff_lum * np.float32(self.num_chars - 1)).astype(np.int32)

        if update_mask is None:
            self.char_idx[:] = idx
        else:
            self.char_idx[update_mask] = idx[update_mask]

    def _render_band(self, tid: int, out_5d: np.ndarray) -> None:
        r_start, r_end = self.bands[tid]
        buf = self._bufs[tid]
        gbuf = self._gbufs[tid]
        atlas = self.atlas_u16
        cidx = self.char_idx
        rgb = self.rgb_u16
        strip = self.strip

        for r0 in range(r_start, r_end, strip):
            r1 = min(r0 + strip, r_end)
            s = r1 - r0
            g = gbuf[:s]
            np.take(atlas, cidx[r0:r1], axis=0, out=g)
            b = buf[:s]
            np.multiply(
                g.transpose(0, 2, 1, 3)[..., None],
                rgb[r0:r1, None, :, None, :],
                out=b,
            )
            b += 128
            b >>= 8
            np.copyto(out_5d[r0:r1], b, casting="unsafe")

    def render_into(self, frame_bgr: np.ndarray, out_5d: np.ndarray) -> np.ndarray:
        """Render one BGR video frame into pre-allocated (rows, cell_h, cols, cell_w, 3) RGB uint8 buffer."""
        self._compute_cells(frame_bgr)
        if self.workers == 1:
            self._render_band(0, out_5d)
        else:
            futures = [self._pool.submit(self._render_band, tid, out_5d) for tid in range(self.workers)]
            for fut in futures:
                fut.result()
        return out_5d.reshape(self.out_h, self.out_w, 3)


def compute_output_grid(in_w: int, in_h: int, target_width: int) -> tuple[int, int, int, int]:
    """Compute exact (cols, rows, out_w, out_h) matching aspect ratio and 6x12 cells."""
    if target_width % CELL_W != 0:
        raise ValueError(f"target_width ({target_width}) must be a multiple of cell width ({CELL_W})")
    cols = target_width // CELL_W
    out_w = cols * CELL_W
    ideal_h = out_w * (in_h / in_w)
    rows = max(1, int(round(ideal_h / CELL_H)))
    out_h = rows * CELL_H
    # CELL_H == 12 guarantees out_h is always even (required for yuv420p)
    return cols, rows, out_w, out_h


def build_ffmpeg_cmd(
    input_path: Path,
    output_path: Path,
    out_w: int,
    out_h: int,
    fps_str: str,
    has_audio: bool,
    start_sec: float,
    duration_sec: Optional[float],
    crf: int,
    preset: str,
) -> list[str]:
    """Build FFmpeg command piping raw RGB24 frames and preserving original audio."""
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "warning",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        fps_str,
        "-i",
        "pipe:0",
    ]
    if has_audio:
        if start_sec > 0.0:
            cmd += ["-ss", f"{start_sec:.6f}"]
        if duration_sec is not None:
            cmd += ["-t", f"{duration_sec:.6f}"]
        cmd += ["-i", str(input_path)]

    cmd += [
        "-map",
        "0:v:0",
    ]
    if has_audio:
        cmd += ["-map", "1:a:0?"]

    cmd += [
        "-vf",
        "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
        "-c:v",
        "libx264",
        "-crf",
        str(crf),
        "-preset",
        preset,
        "-pix_fmt",
        "yuv420p",
        "-color_range",
        "tv",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
    ]

    if has_audio:
        if start_sec > 0.0:
            # Sample-accurate audio slicing when starting mid-clip
            cmd += ["-c:a", "aac", "-b:a", "192k"]
        else:
            # Bit-exact lossless audio copy from start
            cmd += ["-c:a", "copy"]
        cmd += ["-shortest"]

    cmd += ["-movflags", "+faststart", str(output_path)]
    return cmd


def convert_video(args: argparse.Namespace) -> None:
    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input video not found: {input_path}")
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise RuntimeError("ffmpeg and ffprobe must be installed and on PATH.")

    meta = probe_video(input_path)
    cols, rows, out_w, out_h = compute_output_grid(meta["width"], meta["height"], args.width)
    font_path = resolve_font_path(args.font)
    atlas_u16, sorted_chars, densities = build_font_atlas(font_path, CELL_W, CELL_H, args.font_size)

    fps = meta["fps"]
    start_frame = int(round(args.start * fps)) if args.start > 0.0 else 0
    if args.duration is not None:
        max_frames = int(round(args.duration * fps))
    else:
        max_frames = None

    print(
        f"Input:  {input_path.name} ({meta['width']}x{meta['height']} @ {meta['fps_str']} fps, "
        f"{meta['duration']:.2f}s, audio={'yes' if meta['has_audio'] else 'no'})"
    )
    print(f"Output: {output_path.name} ({out_w}x{out_h}, grid {cols}x{rows} @ {CELL_W}x{CELL_H}px)")
    print(
        f"Font:   {Path(font_path).name} | 95 ASCII glyphs sorted by ink density "
        f"(0.000..{densities[-1]:.3f}): {''.join(sorted_chars[:12])}...{''.join(sorted_chars[-10:])}"
    )
    print(
        f"Tuning: gamma={args.gamma}, saturation={args.saturation}x, "
        f"hysteresis={args.hysteresis}, black_floor={args.black_floor}, "
        f"crf={args.crf}, preset={args.preset}"
    )
    if args.start > 0.0 or args.duration is not None:
        print(f"Slice:  start={args.start:.2f}s (frame {start_frame}), duration={args.duration}s (max_frames={max_frames})")

    renderer = FastAsciiRenderer(
        atlas_u16=atlas_u16,
        rows=rows,
        cols=cols,
        gamma=args.gamma,
        saturation=args.saturation,
        hysteresis=args.hysteresis,
        black_floor=args.black_floor,
        workers=args.workers,
    )

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        renderer.close()
        raise RuntimeError(f"OpenCV failed to open {input_path}")
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    ffmpeg_cmd = build_ffmpeg_cmd(
        input_path=input_path,
        output_path=output_path,
        out_w=out_w,
        out_h=out_h,
        fps_str=meta["fps_str"],
        has_audio=meta["has_audio"],
        start_sec=args.start,
        duration_sec=args.duration,
        crf=args.crf,
        preset=args.preset,
    )

    proc = subprocess.Popen(
        ffmpeg_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stderr is not None

    # Double-buffered writer thread so FFmpeg encoding overlaps with NumPy rendering
    buf_pool = [
        np.empty((rows, CELL_H, cols, CELL_W, 3), dtype=np.uint8),
        np.empty((rows, CELL_H, cols, CELL_W, 3), dtype=np.uint8),
    ]
    free_q: queue.Queue[int] = queue.Queue()
    write_q: queue.Queue[Optional[int]] = queue.Queue()
    free_q.put(0)
    free_q.put(1)
    writer_error: list[BaseException] = []

    def writer_loop() -> None:
        try:
            while True:
                slot = write_q.get()
                if slot is None:
                    break
                proc.stdin.write(memoryview(buf_pool[slot].ravel()))
                free_q.put(slot)
        except BaseException as exc:
            writer_error.append(exc)
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    writer_thread = threading.Thread(target=writer_loop, daemon=True)
    writer_thread.start()

    save_frame_idx = args.save_frame
    save_png_path = Path(args.save_png).resolve() if args.save_png else None
    saved_png = False

    t0 = time.perf_counter()
    rendered = 0
    expected = max_frames if max_frames is not None else max(1, meta["total_frames"] - start_frame)

    try:
        while True:
            if max_frames is not None and rendered >= max_frames:
                break
            if writer_error:
                raise writer_error[0]

            ok, frame_bgr = cap.read()
            if not ok:
                break

            slot = free_q.get()
            img_rgb = renderer.render_into(frame_bgr, buf_pool[slot])

            if save_png_path is not None and save_frame_idx is not None and rendered == save_frame_idx:
                Image.fromarray(img_rgb, mode="RGB").save(save_png_path, compress_level=3)
                saved_png = True
                print(
                    f"Saved full-res PNG ({out_w}x{out_h}) at local frame {rendered} "
                    f"(source frame {start_frame + rendered}) -> {save_png_path.name}"
                )

            write_q.put(slot)
            rendered += 1

            if rendered % 30 == 0 or rendered == expected:
                elapsed = time.perf_counter() - t0
                fps_now = rendered / max(elapsed, 1e-6)
                eta = (expected - rendered) / max(fps_now, 1e-6) if expected >= rendered else 0.0
                print(
                    f"Progress: {rendered}/{expected} frames "
                    f"({100.0 * rendered / max(expected, 1):5.1f}%) | "
                    f"{fps_now:4.2f} fps | elapsed {elapsed:5.1f}s | ETA {eta:5.1f}s",
                    flush=True,
                )
    finally:
        cap.release()
        write_q.put(None)
        writer_thread.join()
        renderer.close()

    stderr_bytes = proc.stderr.read()
    ret = proc.wait()
    if writer_error:
        raise RuntimeError(f"FFmpeg pipe write error: {writer_error[0]}\n{stderr_bytes.decode(errors='replace')}")
    if ret != 0:
        raise RuntimeError(f"FFmpeg exited with code {ret}:\n{stderr_bytes.decode(errors='replace')}")

    total_time = time.perf_counter() - t0
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(
        f"Done! Encoded {rendered} frames in {total_time:.1f}s ({rendered / max(total_time, 1e-6):.2f} fps) "
        f"-> {output_path} ({size_mb:.2f} MB)"
    )
    if save_png_path is not None and not saved_png:
        print(f"WARNING: --save-frame {save_frame_idx} was not reached (only {rendered} frames rendered).", file=sys.stderr)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Convert any video to a sharp 4K pure 7-bit ASCII MP4 with original audio preserved."
    )
    p.add_argument("input_pos", nargs="?", default=None, help="Input video path")
    p.add_argument("-i", "--input", dest="input_opt", default=None, help="Input video path (alternative to positional)")
    p.add_argument("-o", "--output", default=DEFAULT_OUTPUT, help=f"Output MP4 path (default: {DEFAULT_OUTPUT})")
    p.add_argument("--width", type=int, default=3840, help="Output width in pixels, multiple of 6 (default: 3840 = 640 cols)")
    p.add_argument("--font", default=None, help="Path to monospace TTF/OTF/TTC font (auto-detected if omitted)")
    p.add_argument("--font-size", type=int, default=None, help="Font pixel size (auto-selected for 6x12 cell if omitted)")
    p.add_argument("--gamma", type=float, default=0.85, help="Gamma lift (<1 brightens darks; default: 0.85)")
    p.add_argument("--saturation", type=float, default=1.2, help="Saturation boost multiplier (default: 1.2)")
    p.add_argument("--hysteresis", type=float, default=0.03, help="Temporal hysteresis threshold on luminance (default: 0.03)")
    p.add_argument("--black-floor", type=float, default=0.03, help="Luminance below this maps cleanly to space (default: 0.03)")
    p.add_argument("--crf", type=int, default=15, help="x264 CRF quality (default: 15)")
    p.add_argument("--preset", default="slow", help="x264 encoding preset (default: slow)")
    p.add_argument("--start", type=float, default=0.0, help="Start time in seconds (default: 0.0)")
    p.add_argument("--duration", type=float, default=None, help="Duration in seconds (default: full video)")
    p.add_argument("--save-frame", type=int, default=None, help="Save full-res PNG at this 0-based rendered frame index")
    p.add_argument("--save-png", default=None, help="Output path for --save-frame PNG")
    p.add_argument("--workers", type=int, default=None, help="Render worker threads (default: min(4, cpu_count))")
    args = p.parse_args()
    args.input = args.input_opt or args.input_pos
    if not args.input:
        p.error("an input video path is required (pass a positional path or -i/--input)")
    return args


if __name__ == "__main__":
    convert_video(parse_args())
