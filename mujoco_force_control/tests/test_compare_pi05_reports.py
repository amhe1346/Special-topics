import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from compare_pi05_reports import compare


ROOT = Path(__file__).resolve().parents[1]


def report():
    return {
        "schema": "stage-c-policy-evaluation-v1",
        "status": "complete",
        "source_manifest_sha256": "abc",
        "split": "validation",
        "seeds": [100, 101, 102, 103, 104],
        "repeats": 3,
        "randomization": {"range": [0, 1]},
        "rollout_config": {"open_loop_horizon": 8},
        "prompt": "Insert",
        "replay_provenance": {"mujoco_version": "3.14.0"},
        "policy_metadata": {"checkpoint": "original", "config": "pi05_droid", "openpi_revision": "rev"},
        "trials": [
            {
                "seed": seed,
                "repeat": repeat,
                "fixture_position": [seed, 0, 0],
                "fixture_quaternion": [1, 0, 0, 0],
                "result": {
                    "reason": "dropped_peg",
                    "peak_force_n": 1.25,
                    "inference_timing": {"calls": 2, "p50_s": 0.08, "p95_s": 0.09},
                },
            }
            for repeat in range(3) for seed in range(100, 105)
        ],
    }


def test_comparison_includes_every_fixture_repeat_model_and_metrics():
    original = report()
    tuned = copy.deepcopy(original)
    tuned["policy_metadata"]["checkpoint"] = "checkpoint-99"
    tuned["trials"][0]["result"]["reason"] = "success"
    tuned["trials"][0]["result"]["peak_force_n"] = 0.5
    tuned["trials"][1]["result"]["reason"] = "release_requested"
    output = compare(original, tuned)
    assert output.count("| Original |") == 15
    assert output.count("| Fine-tuned |") == 15
    assert "| 100 | 0 | Original | Failed | dropped_peg | 1.250 | 2 | 80.00 | 90.00 |" in output
    assert "| 100 | 0 | Fine-tuned | Success | success | 0.500 | 2 | 80.00 | 90.00 |" in output
    assert "| 101 | 0 | Fine-tuned | Failed | release_requested |" in output
    assert "Fine-tuned: 1/15 successful trials." in output
    assert "not paired" in output


@pytest.mark.parametrize("change", ["status", "config", "revision", "position", "missing", "duplicate", "timing"])
def test_rejects_incomplete_mismatched_and_invalid_reports(change):
    original = report()
    tuned = copy.deepcopy(original)
    if change == "status":
        tuned["status"] = "in_progress"
    elif change == "config":
        tuned["rollout_config"]["open_loop_horizon"] = 1
    elif change == "revision":
        tuned["policy_metadata"]["openpi_revision"] = "different"
    elif change == "position":
        tuned["trials"][0]["fixture_position"][0] += 1
    elif change == "missing":
        tuned["trials"].pop()
    elif change == "duplicate":
        tuned["trials"][-1] = copy.deepcopy(tuned["trials"][0])
    else:
        tuned["trials"][0]["result"]["inference_timing"]["p95_s"] = float("nan")
    with pytest.raises(ValueError):
        compare(original, tuned)


def test_zero_inference_calls_are_reported_as_unavailable():
    original = report()
    tuned = copy.deepcopy(original)
    tuned["trials"][0]["result"]["inference_timing"] = {"calls": 0, "p50_s": None, "p95_s": None}
    assert "| 0 | N/A | N/A |" in compare(original, tuned)


def test_existing_baseline_and_cli(tmp_path):
    baseline = ROOT / "results/stage_c_pi05_validation_baseline/report.json"
    tuned = json.loads(baseline.read_text())
    tuned["policy_metadata"]["checkpoint"] = "mock-checkpoint"
    tuned["trials"][0]["result"]["reason"] = "success"
    tuned_path = tmp_path / "mock-report.json"
    tuned_path.write_text(json.dumps(tuned))
    result = subprocess.run(
        [sys.executable, str(ROOT / "compare_pi05_reports.py"), str(baseline), str(tuned_path)],
        capture_output=True, text=True, check=True,
    )
    assert result.stdout.count("| Original |") == 5
    assert result.stdout.count("| Fine-tuned |") == 5
    assert "| 102 | 0 | Original | Failed | release_requested | 0.000 |" in result.stdout
    assert "Fine-tuned: 1/5 successful trials." in result.stdout


def test_cli_explains_mismatched_reports(tmp_path):
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_text(json.dumps(report()))
    tuned = report()
    tuned["prompt"] = "Different task"
    second.write_text(json.dumps(tuned))
    result = subprocess.run(
        [sys.executable, str(ROOT / "compare_pi05_reports.py"), str(first), str(second)],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "reports differ in prompt" in result.stderr
    assert not result.stdout
