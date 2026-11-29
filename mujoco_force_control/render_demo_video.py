"""Render a recorded Stage C demonstration's policy camera views to an MP4."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from export_oracle_to_lerobot import _read_trial


def render(source: Path, name: str, output: Path, scale: int) -> int:
    manifest = json.loads((source / "manifest.json").read_text())
    matches = [t for t in manifest["trials"] if Path(t["file"]).stem == name]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one trial named {name}")
    trial = matches[0]
    arrays = _read_trial(source / Path(trial["file"]).name, trial)
    times, exterior, wrist = arrays["time_s"], arrays["exterior_rgb"], arrays["wrist_rgb"]
    size = exterior.shape[1] * scale
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    fps = max(1.0, (len(times) - 1) / (times[-1] - times[0]))
    process = subprocess.Popen(
        [ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{size * 2}x{size + 22}", "-r", f"{fps:.3f}", "-i", "-",
         "-an", "-pix_fmt", "yuv420p", str(output)],
        stdin=subprocess.PIPE,
    )
    for index in range(len(times)):
        canvas = Image.new("RGB", (size * 2, size + 22), "white")
        for col, images in enumerate((exterior, wrist)):
            view = Image.fromarray(images[index]).resize((size, size))
            canvas.paste(view, (col * size, 22))
        label = f"{name} | frame {index} | t={times[index]:.2f}s | left: exterior, right: wrist"
        ImageDraw.Draw(canvas).text((3, 5), label, fill="black")
        process.stdin.write(np.asarray(canvas).tobytes())
    process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    return len(times)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/stage_c_oracle_v2"))
    parser.add_argument("--trial", required=True, help="trial name such as train-0")
    parser.add_argument("--output", type=Path, required=True, help="new .mp4 file")
    parser.add_argument("--scale", type=int, default=2, help="integer upscaling of the 224 px views")
    args = parser.parse_args()
    if args.output.suffix != ".mp4" or args.output.exists():
        raise SystemExit("--output must be a new .mp4 path")
    frames = render(args.source, args.trial, args.output, args.scale)
    print(f"Saved {frames} frames to {args.output}")


if __name__ == "__main__":
    main()
