import json

import imageio_ffmpeg
import mujoco
import numpy as np
import pytest

from envs.peg_in_hole import PegInHoleEnv
from integrations.replay_provenance import replay_provenance
import replay_pi05_video as replay


@pytest.fixture
def recording(tmp_path):
    env = PegInHoleEnv()
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    states = []
    for time in (0.5, 0.55, 0.6):
        env.data.time = time
        state = np.empty(mujoco.mj_stateSize(env.model, spec))
        mujoco.mj_getState(env.model, env.data, state, spec)
        states.append(state)
    np.savez(tmp_path / "trace.npz", time_s=[0.5, 0.55, 0.6], integration_state=states)
    report = {
        "schema": "stage-c-policy-evaluation-v1",
        "status": "complete",
        "trajectory_state_spec": "mjSTATE_INTEGRATION",
        "replay_provenance": replay_provenance(),
        "trials": [{
            "seed": 100, "repeat": 0, "trajectory_file": "trace.npz",
            "trajectory_samples": 3, "result": {"reason": "timeout"},
        }],
    }
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    return path, report, np.asarray(states)


def test_replay_encodes_selected_states_including_last(recording, tmp_path, monkeypatch):
    path, _, _ = recording
    seen = []

    class Renderer:
        def __init__(self, model, height, width):
            self.height, self.width = height, width

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def update_scene(self, data, camera):
            seen.append((data.time, camera))

        def render(self):
            return np.zeros((self.height, self.width, 3), dtype=np.uint8)

    monkeypatch.setattr(replay.mujoco, "Renderer", Renderer)
    output = tmp_path / "video.mp4"
    replay.replay(path, output, seed=100, repeat=0)
    assert seen == [
        (0.5, "task_left_camera"), (0.5, "task_wrist_camera"),
        (0.6, "task_left_camera"), (0.6, "task_wrist_camera"),
    ]
    reader = imageio_ffmpeg.read_frames(str(output), pix_fmt="rgb24")
    metadata = next(reader)
    frames = list(reader)
    assert metadata["size"] == (896, 520)
    assert len(frames) == 2
    with pytest.raises(FileExistsError):
        replay.replay(path, output, seed=100, repeat=0)


def test_single_state_is_kept(recording, tmp_path, monkeypatch):
    path, report, states = recording
    report["trials"][0]["trajectory_samples"] = 1
    report["trials"][0]["result"]["reason"] = "release_requested"
    path.write_text(json.dumps(report))
    np.savez(tmp_path / "trace.npz", time_s=[0.5], integration_state=states[:1])
    times, _, reason = replay.load_trial(path, 100, 0, PegInHoleEnv())
    assert reason == "release_requested"
    assert replay.frame_indices(times).tolist() == [0]

    class Renderer:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def update_scene(self, data, camera):
            pass

        def render(self):
            return np.zeros((replay.VIEW_SIZE, replay.VIEW_SIZE, 3), dtype=np.uint8)

    monkeypatch.setattr(replay.mujoco, "Renderer", Renderer)
    output = tmp_path / "release.mp4"
    replay.replay(path, output, seed=100, repeat=0)
    reader = imageio_ffmpeg.read_frames(str(output))
    next(reader)
    assert len(list(reader)) == 1


@pytest.mark.parametrize("change", ["provenance", "status", "spec", "duplicate", "missing", "path"])
def test_invalid_report_is_rejected(recording, change):
    path, report, _ = recording
    if change == "provenance":
        report["replay_provenance"]["mujoco_version"] = "different"
    elif change == "status":
        report["status"] = "error"
    elif change == "spec":
        report["trajectory_state_spec"] = "unknown"
    elif change == "duplicate":
        report["trials"].append(report["trials"][0])
    elif change == "missing":
        report["trials"][0]["trajectory_file"] = "missing.npz"
    elif change == "path":
        report["trials"][0]["trajectory_file"] = "../trace.npz"
    path.write_text(json.dumps(report))
    with pytest.raises((ValueError, FileNotFoundError)):
        replay.load_trial(path, 100, 0, PegInHoleEnv())


@pytest.mark.parametrize("change", ["time_order", "time_mismatch", "shape", "nan", "samples"])
def test_invalid_trajectory_is_rejected(recording, tmp_path, change):
    path, report, states = recording
    times = np.array([0.5, 0.55, 0.6])
    if change == "time_order":
        times[1] = times[0]
    elif change == "time_mismatch":
        times[1] += 0.001
    elif change == "shape":
        states = states[:, :-1]
    elif change == "nan":
        states[0, 1] = np.nan
    elif change == "samples":
        report["trials"][0]["trajectory_samples"] = 2
        path.write_text(json.dumps(report))
    np.savez(tmp_path / "trace.npz", time_s=times, integration_state=states)
    with pytest.raises(ValueError, match="invalid state"):
        replay.load_trial(path, 100, 0, PegInHoleEnv())


def test_encoder_failure_is_reported_without_output(recording, tmp_path, monkeypatch):
    path, _, _ = recording

    class Renderer:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def update_scene(self, data, camera):
            pass

        def render(self):
            return np.zeros((replay.VIEW_SIZE, replay.VIEW_SIZE, 3), dtype=np.uint8)

    monkeypatch.setattr(replay.mujoco, "Renderer", Renderer)
    monkeypatch.setattr(replay.imageio_ffmpeg, "get_ffmpeg_exe", lambda: "/bin/false")
    with pytest.raises(RuntimeError, match="video encoder failed"):
        replay.replay(path, tmp_path / "video.mp4", seed=100, repeat=0)
    assert not (tmp_path / "video.mp4").exists()
    assert not list(tmp_path.glob(".replay-*"))
