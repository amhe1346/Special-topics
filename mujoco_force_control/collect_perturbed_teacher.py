"""Collect recovery demonstrations: execute a disturbed teacher, label with the clean teacher.

DART-style data for E10. During a window early in each episode the executed action is the
teacher's action plus a random joint-space disturbance, so the hand leaves the nominal path.
The label stored for every observation is the teacher's own clean action at the state it
actually reached, which includes the correction back toward the hole. Because the exporter
trains on ``action`` and requires it to equal ``teacher_action``, both hold the clean label;
the disturbed command that was executed is kept as ``executed_action``.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np

from collect_scripted_teacher import _action_chunks, _set_fixture_tilt, _write_manifest
from envs.peg_in_hole import MAX_DEPTH, MAX_LATERAL_ERROR, MIN_DEPTH, PegInHoleEnv
from integrations.pi05_droid import CHUNK_SHAPE
from integrations.replay_provenance import replay_provenance
from integrations.rollout import RolloutConfig, run_rollout
from integrations.scripted_teacher import ScriptedInsertionTeacher

TEACHER_CONFIG = {
    "frequency_hz": 15.0,
    "max_joint_speed_rad_s": 0.1,
    "cartesian_speed_m_s": 0.005,
    "target_depth_m": 0.014,
}


class TipTrackingTeacher(ScriptedInsertionTeacher):
    """Teacher that re-aims the hand each tick from the peg tip's current offset to the fixture.

    The base teacher fixes its lateral target at the start, so it cannot correct a peg that has
    slipped in the grasp or a hand that was pushed off the line. This variant uses the same
    privileged poses but servos on the tip, which is what a recovery expert has to do.
    """

    def __init__(self, *args, hold_threshold_m: float = 0.00005, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if not np.isfinite(hold_threshold_m) or hold_threshold_m <= 0:
            raise ValueError("hold_threshold_m must be finite and positive")
        self.hold_threshold_m = hold_threshold_m

    def _lateral_error_world(self) -> np.ndarray:
        """XY vector from the success metric's lateral point to the hole axis, in the world frame.

        Matches ``PegInHoleEnv.measure_geometry``: where the peg axis crosses the entrance plane,
        or the tip position when it does not cross.
        """
        env = self.env
        data = env.data
        rotation = data.site_xmat[env.hole_site_id].reshape(3, 3)
        entrance = data.site_xpos[env.hole_site_id]
        tip_local = rotation.T @ (data.site_xpos[env.peg_tip_id] - entrance)
        base_local = rotation.T @ (data.site_xpos[env.peg_base_id] - entrance)
        axis = tip_local - base_local
        if base_local[2] >= 0 and tip_local[2] <= 0 and axis[2] < -1e-12:
            point = base_local + (-base_local[2] / axis[2]) * axis
        else:
            point = tip_local
        return (rotation @ np.array([-point[0], -point[1], 0.0]))[:2]

    def _action(self) -> np.ndarray:
        if self.target_joint is None:
            self._initialize_target()
        assert self.target_position is not None
        hand = self.env.data.site_xpos[self.site_id]
        error = self._lateral_error_world()
        self.target_position[:2] = hand[:2] + error
        # Above the entrance, wait for alignment instead of descending off-axis. The base class
        # lowers the target by one step inside its own call, so add that step back to hold.
        if self.env.measure_geometry().depth <= 0.0 and np.linalg.norm(error) > self.hold_threshold_m:
            self.target_position[2] += self.cartesian_speed_m_s * self.period_s
        return super()._action()


class PerturbedTeacher:
    """Policy wrapper: returns a disturbed chunk and records the clean label per call.

    The disturbance is a lateral hand displacement (no vertical or rotational part), mapped
    to joint space with the teacher's damped Jacobian, so the peg leaves the hole axis without
    being driven into the fixture.
    """

    def __init__(
        self, teacher: ScriptedInsertionTeacher, seed: int, *, step_m: float,
        start_tick: int, end_tick: int, hold_ticks: int,
    ) -> None:
        if not np.isfinite(step_m) or step_m < 0:
            raise ValueError("step_m must be finite and non-negative")
        if start_tick < 0 or end_tick < start_tick or hold_ticks < 1:
            raise ValueError("invalid disturbance window")
        self.teacher = teacher
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
        self.step_m = step_m
        self.start_tick, self.end_tick, self.hold_ticks = start_tick, end_tick, hold_ticks
        self._direction = np.zeros(2)
        self.labels: list[np.ndarray] = []
        self.executed: list[np.ndarray] = []
        self.lateral_error_m: list[float] = []
        self.depth_m: list[float] = []

    def _disturbance(self, tick: int) -> np.ndarray:
        """Normalized joint action that moves the hand laterally by about ``step_m``."""
        if not self.start_tick <= tick < self.end_tick or self.step_m == 0:
            return np.zeros(7)
        if (tick - self.start_tick) % self.hold_ticks == 0:
            angle = self.rng.uniform(0.0, 2.0 * np.pi)
            self._direction = np.array([np.cos(angle), np.sin(angle)])
        teacher = self.teacher
        env = teacher.env
        mujoco.mj_jacSite(
            env.model, env.data, teacher.jac_position, teacher.jac_rotation, teacher.site_id,
        )
        jacobian = np.vstack((
            teacher.jac_position[:, teacher.dof_indices], teacher.jac_rotation[:, teacher.dof_indices],
        ))
        wanted = np.r_[self._direction * self.step_m, 0.0, np.zeros(3)]
        delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 0.0025 * np.eye(6), wanted)
        return delta / teacher.action_delta_scale_rad

    def infer(self, observation: dict) -> dict:
        tick = len(self.labels)
        geometry = self.teacher.env.measure_geometry()
        clean = np.asarray(self.teacher.infer(observation)["actions"][0], dtype=np.float64)
        executed = clean.copy()
        executed[:7] = np.clip(clean[:7] + self._disturbance(tick), -1.0, 1.0)
        self.labels.append(clean)
        self.executed.append(executed)
        self.lateral_error_m.append(float(geometry.lateral_error))
        self.depth_m.append(float(geometry.depth))
        return {"actions": np.repeat(executed[np.newaxis, :], CHUNK_SHAPE[0], axis=0)}


def collect(
    output: Path,
    seeds: dict[str, list[int]],
    *,
    lateral_range_m: float = 0.00005,
    tilt_range_deg: float = 0.03,
    step_range_m: tuple[float, float] = (0.0005, 0.003),
    start_tick: int = 3,
    end_tick: int = 25,
    hold_ticks: int = 3,
    tip_tracking: bool = True,
) -> dict:
    if set(seeds) != {"train", "validation", "test"}:
        raise ValueError("train, validation and test splits are required")
    all_seeds = [seed for group in seeds.values() for seed in group]
    if (any(type(seed) is not int or seed < 0 for seed in all_seeds)
            or any(not group for group in seeds.values())
            or len(set(all_seeds)) != len(all_seeds)):
        raise ValueError("splits must have nonempty, disjoint, non-negative integer seeds")
    output.mkdir(parents=True, exist_ok=False)
    rollout_config = RolloutConfig(
        timeout_s=12.0, max_joint_speed_rad_s=TEACHER_CONFIG["max_joint_speed_rad_s"],
        frequency_hz=TEACHER_CONFIG["frequency_hz"], open_loop_horizon=1, no_contact=False,
    )
    manifest = {
        "schema": "stage-c-oracle-v2",
        "status": "in_progress",
        "label_source": "ScriptedInsertionTeacher",
        "label_kind": "15_step_executed_droid_normalized_joint_velocity_chunk",
        "label_note": (
            "Recovery data: labels are the clean teacher's actions at states reached under a "
            "disturbed execution. A chunk stacks the next 15 clean labels, which are taken at "
            "later disturbed states, so its later steps are not what the teacher would output "
            "from the first state."
        ),
        "action_horizon": CHUNK_SHAPE[0],
        "action_shape": list(CHUNK_SHAPE),
        "privileged_inputs": ["peg_tip_world_pose", "hole_entrance_pose", "fixture_pose"],
        "splits": seeds,
        "randomization": {
            "lateral_offset_range_m": [-lateral_range_m, lateral_range_m],
            "fixture_tilt_xy_range_deg": [-tilt_range_deg, tilt_range_deg],
        },
        "perturbation": {
            "kind": "lateral hand displacement added to the executed action (damped Jacobian), "
                    "random direction resampled every hold_ticks inside the window",
            "step_m_per_tick_range": list(step_range_m),
            "step_note": "drawn uniformly per episode from the range",
            "start_tick": start_tick,
            "end_tick": end_tick, "hold_ticks": hold_ticks,
        },
        "teacher_config": {**TEACHER_CONFIG, "tip_tracking": tip_tracking},
        "rollout_config": asdict(rollout_config),
        "sample_count": 0,
        "trials": [],
        "rejected": [],
        "replay_provenance": replay_provenance(),
        "limitations": [
            "Synthetic simulator-oracle labels, not human demonstrations.",
            "Oracle inputs are unavailable to pi0.5 at inference.",
            "Executed commands include a disturbance; labels are the clean teacher actions.",
            "Trials whose teacher run failed validation were dropped and are listed under rejected.",
        ],
    }
    manifest_path = output / "manifest.json"
    _write_manifest(manifest_path, manifest)
    try:
        for split, split_seeds in seeds.items():
            for seed in split_seeds:
                env = PegInHoleEnv()
                env.reset(seed=seed, lateral_range=lateral_range_m)
                _set_fixture_tilt(env, seed, tilt_range_deg)
                observations = []
                teacher_class = TipTrackingTeacher if tip_tracking else ScriptedInsertionTeacher
                teacher = teacher_class(env, **TEACHER_CONFIG)
                step_m = float(np.random.default_rng(np.random.SeedSequence([seed, 3])).uniform(*step_range_m))
                policy = PerturbedTeacher(
                    teacher, seed, step_m=step_m, start_tick=start_tick,
                    end_tick=end_tick, hold_ticks=hold_ticks,
                )
                with mujoco.Renderer(env.model, height=224, width=224) as renderer:
                    result = run_rollout(
                        env, renderer, policy, rollout_config, on_observation=observations.append,
                    )
                geometry = env.measure_geometry()
                problem = None
                if result["reason"] != "success":
                    problem = f"reason={result['reason']}"
                elif not MIN_DEPTH <= geometry.depth <= MAX_DEPTH:
                    problem = f"depth={geometry.depth:.6g}"
                elif geometry.lateral_error > MAX_LATERAL_ERROR:
                    problem = f"lateral={geometry.lateral_error:.6g}"
                elif geometry.angular_error > np.deg2rad(0.2):
                    problem = f"angle={geometry.angular_error:.6g}"
                elif result["peak_force_n"] > 5.0:
                    problem = f"peak_force={result['peak_force_n']:.6g}"
                elif len(observations) != len(policy.labels) or len(observations) < CHUNK_SHAPE[0]:
                    problem = "observation and label counts do not match"
                if problem is not None:
                    manifest["rejected"].append({"split": split, "seed": seed, "problem": problem})
                    _write_manifest(manifest_path, manifest)
                    continue

                labels = np.asarray(policy.labels, dtype=np.float32)
                executed_policy = np.asarray(policy.executed, dtype=np.float32)
                decisions = result["decisions"]
                executed = np.asarray([
                    d["executed_actions"][0]["normalized_velocity"]
                    + [float(d["executed_actions"][0]["gripper_closed"])] for d in decisions
                ], dtype=np.float32)
                joint_targets = np.asarray(
                    [d["executed_actions"][0]["joint_target_rad"] for d in decisions], dtype=np.float32,
                )
                sample_times = np.asarray([o.time_s for o in observations], dtype=np.float64)
                if (not np.all(np.isfinite(labels)) or np.any(np.abs(labels[:, :7]) > 1.0)
                        or np.any(np.diff(sample_times) <= 0)
                        or any(len(d["executed_actions"]) != 1 for d in decisions)):
                    raise RuntimeError("recovery labels or sample timestamps are invalid")
                chunks = _action_chunks(labels)
                filename = f"{split}-{seed}.npz"
                np.savez_compressed(
                    output / filename,
                    time_s=sample_times,
                    exterior_rgb=np.asarray([o.exterior_rgb for o in observations], dtype=np.uint8),
                    wrist_rgb=np.asarray([o.wrist_rgb for o in observations], dtype=np.uint8),
                    joint_position_rad=np.asarray([o.joint_position_rad for o in observations], dtype=np.float32),
                    gripper_closed_fraction=np.asarray([o.gripper_closed_fraction for o in observations], dtype=np.float32),
                    prompt=np.asarray([o.prompt for o in observations]),
                    teacher_action=labels,
                    action=labels,
                    executed_action=executed,
                    commanded_action=executed_policy,
                    action_chunk=chunks,
                    action_chunk_start_time_s=sample_times[: len(chunks)],
                    action_chunk_start_index=np.arange(len(chunks), dtype=np.int32),
                    joint_target_rad=joint_targets,
                    lateral_error_m=np.asarray(policy.lateral_error_m, dtype=np.float32),
                    depth_m=np.asarray(policy.depth_m, dtype=np.float32),
                )
                manifest["trials"].append({
                    "split": split, "seed": seed, "file": filename,
                    "sample_count": len(observations), "action_chunk_count": len(chunks),
                    "outcome": result["reason"],
                    "final_depth_m": geometry.depth, "final_lateral_m": geometry.lateral_error,
                    "final_angle_rad": geometry.angular_error, "peak_force_n": result["peak_force_n"],
                    "max_teacher_vs_executed_action_error": float(np.max(np.abs(executed[:, :7] - labels[:, :7]))),
                    "max_visited_lateral_error_m": float(max(policy.lateral_error_m)),
                    "disturbance_step_m": step_m,
                })
                manifest["sample_count"] += len(observations)
                _write_manifest(manifest_path, manifest)
        if any(not any(t["split"] == s for t in manifest["trials"]) for s in seeds):
            raise RuntimeError("a split has no accepted trials")
        manifest["status"] = "complete"
        _write_manifest(manifest_path, manifest)
    except Exception as error:
        manifest["status"] = "error"
        manifest["error"] = {"type": type(error).__name__, "message": str(error)}
        _write_manifest(manifest_path, manifest)
        raise
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new directory; never overwritten")
    parser.add_argument("--train-seeds", type=int, nargs="+", default=list(range(2000, 2020)))
    parser.add_argument("--validation-seeds", type=int, nargs="+", default=list(range(2100, 2105)))
    parser.add_argument("--test-seeds", type=int, nargs="+", default=list(range(2200, 2205)))
    parser.add_argument("--lateral-range-mm", type=float, default=0.05)
    parser.add_argument("--tilt-range-deg", type=float, default=0.03)
    parser.add_argument("--step-min-mm", type=float, default=0.5, help="weakest lateral disturbance per 15 Hz tick")
    parser.add_argument("--step-max-mm", type=float, default=3.0, help="strongest lateral disturbance per 15 Hz tick")
    parser.add_argument("--noise-start-tick", type=int, default=3)
    parser.add_argument("--noise-end-tick", type=int, default=25)
    parser.add_argument("--hold-ticks", type=int, default=3)
    parser.add_argument("--no-tip-tracking", action="store_true", help="use the base teacher, which cannot recover from slip")
    args = parser.parse_args()
    if args.lateral_range_mm < 0:
        parser.error("--lateral-range-mm must be non-negative")
    if not 0 <= args.step_min_mm <= args.step_max_mm:
        parser.error("--step-min-mm must be between 0 and --step-max-mm")
    manifest = collect(
        args.output,
        {"train": args.train_seeds, "validation": args.validation_seeds, "test": args.test_seeds},
        lateral_range_m=args.lateral_range_mm / 1000, tilt_range_deg=args.tilt_range_deg,
        step_range_m=(args.step_min_mm / 1000, args.step_max_mm / 1000), start_tick=args.noise_start_tick,
        end_tick=args.noise_end_tick, hold_ticks=args.hold_ticks,
        tip_tracking=not args.no_tip_tracking,
    )
    print(f"accepted {len(manifest['trials'])} trials, rejected {len(manifest['rejected'])}")
    for trial in manifest["trials"]:
        print(f"  {trial['split']} seed {trial['seed']}: max visited lateral "
              f"{trial['max_visited_lateral_error_m'] * 1e3:.2f} mm")


if __name__ == "__main__":
    main()
