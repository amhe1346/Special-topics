"""Render a recorded Stage C policy trial to an MP4 without running the policy."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from envs.peg_in_hole import PegInHoleEnv
from integrations.replay_provenance import replay_provenance


FPS = 15
VIEW_SIZE = 448


def load_trial(report_path: Path, seed: int, repeat: int, env: PegInHoleEnv):
    report = json.loads(report_path.read_text())
    if report.get("schema") != "stage-c-policy-evaluation-v1" or report.get("status") != "complete":
        raise ValueError("expected a complete stage-c-policy-evaluation-v1 report")
    if report.get("trajectory_state_spec") != "mjSTATE_INTEGRATION":
        raise ValueError("report does not contain mjSTATE_INTEGRATION trajectories")
    if report.get("replay_provenance") != replay_provenance():
        raise ValueError("replay provenance mismatch: MuJoCo version or scene/assets differ")
    trials = report.get("trials")
    if not isinstance(trials, list):
        raise ValueError("report trials must be a list")
    matches = [
        trial for trial in trials
        if isinstance(trial, dict) and trial.get("seed") == seed and trial.get("repeat") == repeat
    ]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one trial for seed {seed}, repeat {repeat}")
    trial = matches[0]
    filename = trial.get("trajectory_file")
    if not isinstance(filename, str) or not filename or Path(filename).name != filename:
        raise ValueError("trial must reference a trajectory file in the report directory")
    result = trial.get("result")
    if not isinstance(result, dict) or not isinstance(result.get("reason"), str) or not result["reason"]:
        raise ValueError("trial must contain an outcome reason")
    with np.load(report_path.parent / filename, allow_pickle=False) as trace:
        times = np.asarray(trace["time_s"], dtype=np.float64)
        states = np.asarray(trace["integration_state"], dtype=np.float64)
    state_size = mujoco.mj_stateSize(env.model, mujoco.mjtState.mjSTATE_INTEGRATION)
    if (
        times.ndim != 1 or len(times) == 0
        or states.shape != (len(times), state_size)
        or type(trial.get("trajectory_samples")) is not int
        or trial["trajectory_samples"] != len(times)
        or not np.all(np.isfinite(times)) or not np.all(np.isfinite(states))
        or np.any(np.diff(times) <= 0)
        or not np.allclose(states[:, 0], times, rtol=0, atol=1e-9)
    ):
        raise ValueError("trajectory has invalid state dimensions, samples, or timestamps")
    return times, states, result["reason"]


def frame_indices(times: np.ndarray) -> np.ndarray:
    """Sample at video rate and always include the last saved state."""
    duration = float(times[-1] - times[0])
    ticks = times[0] + np.arange(int(np.floor(duration * FPS)) + 1) / FPS
    indices = np.searchsorted(times, ticks, side="left")
    indices = np.minimum(indices, len(times) - 1)
    if indices[-1] != len(times) - 1:
        indices = np.append(indices, len(times) - 1)
    return indices


def replay(report_path: Path, output: Path, *, seed: int, repeat: int) -> None:
    if output.suffix.lower() != ".mp4":
        raise ValueError("output must be an .mp4 file")
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    env = PegInHoleEnv()
    times, states, reason = load_trial(report_path, seed, repeat, env)
    indices = frame_indices(times)
    width, height = VIEW_SIZE * 2, VIEW_SIZE + 72

    # Encode to a temporary file in the destination directory; publish without
    # overwriting only after the encoder has succeeded.
    fd, temp_name = tempfile.mkstemp(prefix=".replay-", suffix=".mp4", dir=output.parent)
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        with tempfile.TemporaryFile() as errors:
            process = subprocess.Popen(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                    "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{width}x{height}", "-r", str(FPS), "-i", "pipe:0",
                    "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(temp_path),
                ],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors,
            )
            try:
                if process.stdin is None:
                    raise RuntimeError("could not open encoder input")
                broken_pipe = False
                try:
                    with mujoco.Renderer(env.model, height=VIEW_SIZE, width=VIEW_SIZE) as renderer:
                        for index in indices:
                            mujoco.mj_setState(
                                env.model, env.data, states[index], mujoco.mjtState.mjSTATE_INTEGRATION,
                            )
                            mujoco.mj_forward(env.model, env.data)
                            frame = Image.new("RGB", (width, height), "black")
                            for column, camera in enumerate(("task_left_camera", "task_wrist_camera")):
                                renderer.update_scene(env.data, camera=camera)
                                frame.paste(Image.fromarray(renderer.render()), (column * VIEW_SIZE, 72))
                            draw = ImageDraw.Draw(frame)
                            draw.text((8, 4), f"SIMULATION | seed {seed} | repeat {repeat} | sim time {times[index]:.3f} s", fill="white")
                            draw.text((8, 24), f"Recorded outcome: {reason} | ends at last valid state", fill="white")
                            draw.text((8, 48), "Exterior", fill="white")
                            draw.text((VIEW_SIZE + 8, 48), "Wrist", fill="white")
                            process.stdin.write(frame.tobytes())
                except BrokenPipeError:
                    broken_pipe = True
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    broken_pipe = True
                returncode = process.wait()
                errors.seek(0)
                message = errors.read().decode("utf-8", errors="replace").strip()
                if returncode != 0 or broken_pipe:
                    raise RuntimeError(f"video encoder failed (exit {returncode}): {message}")
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
                if process.stdin is not None and not process.stdin.closed:
                    try:
                        process.stdin.close()
                    except BrokenPipeError:
                        pass
        os.link(temp_path, output)
    finally:
        temp_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True, help="complete evaluation report.json")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--repeat", type=int, default=0, help="zero-based repeat index")
    parser.add_argument("--output", type=Path, required=True, help="new .mp4 file")
    args = parser.parse_args()
    replay(args.report, args.output, seed=args.seed, repeat=args.repeat)
    print(f"Saved simulation replay: {args.output}")


if __name__ == "__main__":
    main()
