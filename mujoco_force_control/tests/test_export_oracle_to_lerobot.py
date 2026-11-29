import json
from pathlib import Path

import numpy as np
import pytest

from export_oracle_to_lerobot import _read_trial, _sha256, _validate_timing


def test_source_timestamp_jitter_is_allowed_when_mean_rate_is_15_hz():
    times = np.array([0.0, 0.066, 0.134, 0.2])
    _validate_timing(times, "trial.npz")


@pytest.mark.parametrize("times", [
    np.array([0.0, 0.06, 0.12]),
    np.array([0.0, 0.068, 0.136]),
    np.array([0.0, 0.066, 0.066]),
])
def test_invalid_source_timestamp_cadence_is_rejected(times):
    with pytest.raises(ValueError):
        _validate_timing(times, "trial.npz")


@pytest.mark.parametrize("error", [None, "radians_per_second", "flipped_sign", "swapped_joints"])
def test_trial_action_scaling_and_joint_order(tmp_path, error):
    count = 15
    position = np.tile(np.array([0.1, -0.2, 0.3, -0.4, 0.5, 0.6, -0.7]), (count, 1))
    # Distinct signed values expose unit, sign, and joint-order errors.
    delta = np.array([0.001, -0.002, 0.003, -0.004, 0.005, -0.006, 0.0015])
    actions = np.tile(np.r_[delta / 0.2, 1.0], (count, 1))
    if error == "radians_per_second":
        actions[:, :7] = delta * 15
    elif error == "flipped_sign":
        actions[:, 0] *= -1
    elif error == "swapped_joints":
        actions[:, [0, 1]] = actions[:, [1, 0]]
    times = np.arange(count) / 15
    path = tmp_path / "trial.npz"
    np.savez_compressed(
        path,
        time_s=times,
        exterior_rgb=np.zeros((count, 224, 224, 3), dtype=np.uint8),
        wrist_rgb=np.zeros((count, 224, 224, 3), dtype=np.uint8),
        joint_position_rad=position,
        gripper_closed_fraction=np.ones(count),
        prompt=np.repeat("Insert", count),
        action=actions,
        teacher_action=actions,
        action_chunk=actions[None, :, :],
        action_chunk_start_time_s=times[:1],
        action_chunk_start_index=np.array([0]),
        joint_target_rad=position + delta,
    )
    trial = {"sample_count": count, "action_chunk_count": 1, "outcome": "success"}
    if error is None:
        np.testing.assert_array_equal(_read_trial(path, trial)["action"], actions)
    else:
        with pytest.raises(ValueError, match="does not reconstruct"):
            _read_trial(path, trial)


def test_exported_oracle_actions_and_states_match_source():
    parquet = pytest.importorskip("pyarrow.parquet")
    root = Path(__file__).resolve().parents[1] / "results"
    source = root / "stage_c_oracle_v2"
    exported = root / "stage_c_oracle_lerobot"
    if not (source / "manifest.json").is_file() or not (exported / "conversion_manifest.json").is_file():
        pytest.skip("oracle dataset and converted dataset are not available")
    source_manifest = json.loads((source / "manifest.json").read_text())
    converted_manifest = json.loads((exported / "conversion_manifest.json").read_text())
    assert converted_manifest["status"] == "complete"
    assert _sha256(source / "manifest.json") == converted_manifest["source_manifest_sha256"]
    source_trials = {(trial["split"], trial["file"]): trial for trial in source_manifest["trials"]}

    for split, info in converted_manifest["split_datasets"].items():
        assert len(info["trials"]) == info["trial_count"]
        sample_count = 0
        for index, trial in enumerate(info["trials"]):
            source_path = source / trial["file"]
            assert _sha256(source_path) == trial["sha256"]
            arrays = _read_trial(source_path, source_trials[split, trial["file"]])
            table = parquet.read_table(
                exported / split / "data/chunk-000" / f"episode_{index:06d}.parquet",
                columns=["actions", "joint_position", "gripper_position"],
            ).to_pydict()
            for column, key in (
                ("actions", "action"),
                ("joint_position", "joint_position_rad"),
                ("gripper_position", "gripper_closed_fraction"),
            ):
                np.testing.assert_array_equal(np.asarray(table[column], dtype=np.float32), arrays[key])
            sample_count += len(arrays["action"])
        assert sample_count == info["sample_count"]
