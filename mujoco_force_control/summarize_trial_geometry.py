"""Summarize how far each recorded policy trial ended from the hole, by outcome."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def trial_rows(report_dir: Path) -> list[dict]:
    report = json.loads((report_dir / "report.json").read_text())
    rows = []
    for trial in report["trials"]:
        with np.load(report_dir / trial["trajectory_file"], allow_pickle=False) as trace:
            rows.append({
                "seed": trial["seed"], "repeat": trial["repeat"],
                "reason": trial["result"]["reason"],
                "end_s": float(trial["result"]["sim_time_s"]),
                "start_lateral_mm": float(trace["lateral_error_m"][0] * 1e3),
                "depth_mm": float(trace["depth_m"][-1] * 1e3),
                "lateral_mm": float(trace["lateral_error_m"][-1] * 1e3),
                "angle_deg": float(np.degrees(trace["angular_error_rad"][-1])),
                "hand_slip_mm": float(trace["peg_hand_displacement_m"][-1] * 1e3),
                "peak_force_n": float(trial["result"]["peak_force_n"]),
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_dirs", nargs="+", type=Path, help="directories containing report.json")
    parser.add_argument("--trials", action="store_true", help="also print one line per trial")
    args = parser.parse_args()
    for report_dir in args.report_dirs:
        rows = trial_rows(report_dir)
        print(f"\n== {report_dir} ({len(rows)} trials)")
        if args.trials:
            for row in rows:
                print(f"  seed {row['seed']} rep {row['repeat']} {row['reason']:<17} end {row['end_s']:5.2f}s "
                      f"depth {row['depth_mm']:6.1f} lateral {row['lateral_mm']:5.1f} mm "
                      f"angle {row['angle_deg']:5.1f} deg slip {row['hand_slip_mm']:5.1f} mm "
                      f"peak {row['peak_force_n']:5.1f} N")
        print(f"  {'outcome':<17}{'n':>3}{'end s':>8}{'depth mm':>10}{'lateral mm':>12}{'angle deg':>11}{'slip mm':>9}")
        for reason in sorted({row["reason"] for row in rows}):
            group = [row for row in rows if row["reason"] == reason]
            med = lambda key: float(np.median([row[key] for row in group]))
            print(f"  {reason:<17}{len(group):>3}{med('end_s'):>8.2f}{med('depth_mm'):>10.1f}"
                  f"{med('lateral_mm'):>12.1f}{med('angle_deg'):>11.1f}{med('hand_slip_mm'):>9.1f}")


if __name__ == "__main__":
    main()
