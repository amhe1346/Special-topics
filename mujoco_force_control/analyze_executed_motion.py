"""Executed joint motion of recorded evaluation trials, against the scripted teacher.

Decodes joint angles from the saved mjSTATE_INTEGRATION states (the state vector starts with
time, then qpos) and reports net joint displacement per joint, the share of motion on joints the
teacher never moves, and the teacher's own displacement from the demonstration manifest. These are
executed displacements after the evaluator's speed clip and open loop, not the model's raw output.

    .venv/bin/python analyze_executed_motion.py results/matched-validation-36656667/fine-tuned \
        --horizon-s 5.9
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

IDLE_JOINTS = [0, 2, 4, 6]  # joints 1, 3, 5, 7 (the teacher moves only 2, 4 and 6)


def load_trials(report_dir: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    report = json.loads((report_dir / "report.json").read_text())
    trials = []
    for trial in report["trials"]:
        with np.load(report_dir / trial["trajectory_file"], allow_pickle=False) as trace:
            times, states = trace["time_s"], trace["integration_state"]
        if not np.allclose(states[:, 0], times):
            raise ValueError("state layout check failed: first state entry is not the time")
        trials.append((times, states[:, 1:8]))
    return trials


def displacement(trials: list[tuple[np.ndarray, np.ndarray]], at_s: float | None) -> np.ndarray:
    rows = []
    for times, joints in trials:
        index = len(times) - 1 if at_s is None else min(int(np.searchsorted(times, at_s)), len(times) - 1)
        rows.append(joints[index] - joints[0])
    return np.array(rows)


def teacher_displacement(source: Path) -> np.ndarray:
    manifest = json.loads((source / "manifest.json").read_text())
    rows = []
    for trial in manifest["trials"]:
        with np.load(source / Path(trial["file"]).name, allow_pickle=False) as archive:
            joints = archive["joint_position_rad"]
        rows.append(joints[-1] - joints[0])
    return np.array(rows)


def report(name: str, delta: np.ndarray) -> None:
    magnitude = np.abs(delta)
    idle_share = magnitude[:, IDLE_JOINTS].sum(1) / np.maximum(magnitude.sum(1), 1e-12)
    print(f"\n{name}: net joint displacement (rad)")
    print("  joint        " + " ".join(f"{j + 1:>8d}" for j in range(7)))
    print("  median |d|   " + " ".join(f"{np.median(magnitude[:, j]):8.4f}" for j in range(7)))
    print("  max |d|      " + " ".join(f"{magnitude[:, j].max():8.4f}" for j in range(7)))
    print("  mean d       " + " ".join(f"{delta[:, j].mean():8.4f}" for j in range(7)))
    print(f"  share of motion on joints 1,3,5,7: median {np.median(idle_share):.2f} "
          f"[{idle_share.min():.2f} to {idle_share.max():.2f}]")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_dir", type=Path, help="evaluation directory with report.json and trajectories")
    parser.add_argument("--source", type=Path, default=Path("results/stage_c_oracle_v2"))
    parser.add_argument("--horizon-s", type=float, default=5.9, help="also report at this time (teacher episode length)")
    args = parser.parse_args()
    trials = load_trials(args.report_dir)
    report("teacher demonstrations (full episode)", teacher_displacement(args.source))
    report(f"{args.report_dir.name} at {args.horizon_s} s", displacement(trials, args.horizon_s))
    report(f"{args.report_dir.name} at trial end", displacement(trials, None))


if __name__ == "__main__":
    main()
