"""Does peg-fixture contact force say where the hole is? Replays saved evaluation states.

For every trial in an evaluation report directory (with trajectory .npz files), replays the saved
mjSTATE_INTEGRATION states from the moment the peg reaches the hole entrance plane, reads the
peg-fixture contact force, and compares its lateral direction with (a) the direction toward the
hole and (b) the direction opposing the peg's own sliding velocity (friction). Simulation only.

    .venv/bin/python probe_force_direction.py results/matched-validation-36656667/fine-tuned
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from envs.peg_contact import PegContactForce
from envs.peg_in_hole import PegInHoleEnv


def collect_samples(report_dir: Path, stride: int) -> np.ndarray:
    report = json.loads((report_dir / "report.json").read_text())
    env = PegInHoleEnv()
    contact = PegContactForce(env)
    rows = []
    for trial in report["trials"]:
        with np.load(report_dir / trial["trajectory_file"], allow_pickle=False) as trace:
            times, states = trace["time_s"], trace["integration_state"]
            recorded, depth = trace["peg_environment_force_n"], trace["depth_m"]
        arrival = int(np.argmax(depth > -0.0005))
        for index in range(arrival, len(times), stride):
            mujoco.mj_setState(env.model, env.data, states[index], mujoco.mjtState.mjSTATE_INTEGRATION)
            mujoco.mj_forward(env.model, env.data)
            force = contact.measure()
            rotation = env.data.site_xmat[env.hole_site_id].reshape(3, 3)
            tip = rotation.T @ (env.data.site_xpos[env.peg_tip_id] - env.data.site_xpos[env.hole_site_id])
            local_force = rotation.T @ np.array(force.world_vector)
            rows.append((trial["seed"], trial["repeat"], times[index], tip[0], tip[1],
                         local_force[0], local_force[1], local_force[2],
                         force.magnitude_sum, force.contact_count, recorded[index]))
    return np.array(rows)


def summarize(samples: np.ndarray) -> None:
    offset = samples[:, 3:5] * 1e3  # tip offset from the hole axis, hole frame, mm
    lateral = samples[:, 5:7]
    axial = samples[:, 7]
    magnitude_offset = np.linalg.norm(offset, axis=1)
    magnitude_lateral = np.linalg.norm(lateral, axis=1)
    reconstructed, recorded = samples[:, 8], samples[:, 10]
    valid = recorded > 0.05
    print(f"samples {len(samples)}; reconstructed/recorded force, median ratio "
          f"{np.median(reconstructed[valid] / recorded[valid]):.2f} (n={valid.sum()})")
    print(f"in contact: {np.mean(samples[:, 9] > 0):.2f}; median |lateral| {np.median(magnitude_lateral):.3f} N, "
          f"median |axial| {np.median(np.abs(axial)):.3f} N, median offset {np.median(magnitude_offset):.2f} mm")
    has = (magnitude_lateral > 0.02) & (magnitude_offset > 0.5)
    toward = (lateral[has] * -offset[has]).sum(1) / (magnitude_lateral[has] * magnitude_offset[has])
    print(f"cosine(lateral force, toward hole): median {np.median(toward):.2f}, fraction > 0 {np.mean(toward > 0):.2f}")
    print(f"corr(|lateral force|, |offset|): {np.corrcoef(magnitude_lateral, magnitude_offset)[0, 1]:.2f}")

    velocity = np.full_like(offset, np.nan)
    for seed in set(samples[:, 0]):
        for repeat in set(samples[:, 1]):
            index = np.where((samples[:, 0] == seed) & (samples[:, 1] == repeat))[0]
            if len(index) > 1:
                velocity[index[1:]] = (offset[index[1:]] - offset[index[:-1]]) / np.diff(samples[index, 2])[:, None]
    ok = ~np.isnan(velocity[:, 0]) & (np.linalg.norm(velocity, axis=1) > 0.2) & (magnitude_lateral > 0.02)
    friction = (lateral[ok] * -velocity[ok]).sum(1) / (magnitude_lateral[ok] * np.linalg.norm(velocity[ok], axis=1))
    print(f"cosine(lateral force, opposite of sliding velocity): median {np.median(friction):.2f}, "
          f"fraction > 0 {np.mean(friction > 0):.2f} (n={ok.sum()})")
    radial = (offset[ok] * velocity[ok]).sum(1) / (np.linalg.norm(offset[ok], axis=1) * np.linalg.norm(velocity[ok], axis=1))
    print(f"cosine(offset, sliding velocity) (> 0: drifting away from the hole): median {np.median(radial):.2f}")
    keep = radial <= 0.2
    if keep.sum() > 20:
        sub = (lateral[ok][keep] * -offset[ok][keep]).sum(1) / (
            np.linalg.norm(lateral[ok][keep], axis=1) * np.linalg.norm(offset[ok][keep], axis=1))
        print(f"force toward hole when the peg is not moving away (n={keep.sum()}): "
              f"median cosine {np.median(sub):.2f}, fraction > 0 {np.mean(sub > 0):.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_dir", type=Path, help="directory with report.json and trajectory files")
    parser.add_argument("--stride", type=int, default=15, help="saved states between samples (default 0.075 s)")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")
    summarize(collect_samples(args.report_dir, args.stride))


if __name__ == "__main__":
    main()
