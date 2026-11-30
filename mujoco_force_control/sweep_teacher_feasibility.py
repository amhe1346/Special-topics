"""Does the scripted teacher still succeed when the fixture variation is widened?

Runs the teacher on a few seeds per (lateral range, tilt range) setting with the same success
criteria as the collector and prints a pass count. Four seeds per setting shows feasibility, not
a success rate. About 30 s per episode on a small CPU.

    MUJOCO_GL=egl .venv/bin/python sweep_teacher_feasibility.py --setting 1.0,0.03 --setting 0.05,0.3
"""

from __future__ import annotations

import argparse
import time

import mujoco
import numpy as np

from collect_scripted_teacher import _set_fixture_tilt
from envs.peg_in_hole import MAX_DEPTH, MAX_LATERAL_ERROR, MIN_DEPTH, PegInHoleEnv
from integrations.rollout import RolloutConfig, run_rollout
from integrations.scripted_teacher import ScriptedInsertionTeacher

TEACHER = dict(frequency_hz=15.0, max_joint_speed_rad_s=0.1, cartesian_speed_m_s=0.005, target_depth_m=0.014)
ROLLOUT = RolloutConfig(timeout_s=12.0, max_joint_speed_rad_s=0.1, frequency_hz=15.0, open_loop_horizon=1, no_contact=False)


def run_episode(seed: int, lateral_mm: float, tilt_deg: float) -> tuple[bool, dict]:
    env = PegInHoleEnv()
    env.reset(seed=seed, lateral_range=lateral_mm / 1000)
    _set_fixture_tilt(env, seed, tilt_deg)
    teacher = ScriptedInsertionTeacher(env, **TEACHER)
    with mujoco.Renderer(env.model, height=224, width=224) as renderer:
        result = run_rollout(env, renderer, teacher, ROLLOUT)
    geometry = env.measure_geometry()
    passed = (
        result["reason"] == "success" and MIN_DEPTH <= geometry.depth <= MAX_DEPTH
        and geometry.lateral_error <= MAX_LATERAL_ERROR and geometry.angular_error <= np.deg2rad(0.2)
        and result["peak_force_n"] <= 5.0
    )
    return passed, {
        "reason": result["reason"], "depth_mm": geometry.depth * 1e3, "lateral_mm": geometry.lateral_error * 1e3,
        "tilt_deg": float(np.degrees(geometry.angular_error)), "peak_n": result["peak_force_n"],
        "sim_s": result["sim_time_s"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", action="append", required=True, metavar="LATERAL_MM,TILT_DEG",
                        help="repeat for several settings, e.g. 1.0,0.03")
    parser.add_argument("--seeds", type=int, nargs="+", default=[300, 301, 302, 303])
    args = parser.parse_args()
    for setting in args.setting:
        lateral_mm, tilt_deg = (float(value) for value in setting.split(","))
        start = time.time()
        rows = [run_episode(seed, lateral_mm, tilt_deg) for seed in args.seeds]
        passed = sum(ok for ok, _ in rows)
        print(f"lateral +-{lateral_mm} mm, tilt +-{tilt_deg} deg: {passed}/{len(rows)} pass "
              f"({(time.time() - start) / len(rows):.1f} s/episode)", flush=True)
        for ok, info in rows:
            print(f"   {'ok ' if ok else 'BAD'} {info['reason']:18s} depth {info['depth_mm']:5.1f} mm  "
                  f"lateral {info['lateral_mm']:7.3f} mm  tilt {info['tilt_deg']:5.2f} deg  "
                  f"peak {info['peak_n']:4.2f} N  sim {info['sim_s']:.1f} s", flush=True)


if __name__ == "__main__":
    main()
