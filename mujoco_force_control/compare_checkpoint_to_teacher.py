"""Compare a policy's predicted action chunks with the scripted teacher on recorded frames.

Run with the OpenPI environment's Python. Feeds each recorded frame to the policy and
compares the returned 15-step chunk with the teacher's chunk for that frame. It never
steps a simulation or executes any action.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from openpi.policies import policy_config
from openpi.training import config

CHUNK = 15
JOINT_CAP = 0.1 / 15 / 0.2  # evaluator's per-step joint limit in normalized units


def request(arrays: dict, index: int) -> dict:
    return {
        "observation/exterior_image_1_left": arrays["exterior_rgb"][index],
        "observation/wrist_image_left": arrays["wrist_rgb"][index],
        "observation/joint_position": arrays["joint_position_rad"][index].astype(np.float64),
        "observation/gripper_position": np.array([arrays["gripper_closed_fraction"][index]], dtype=np.float64),
        "prompt": str(arrays["prompt"][index]),
    }


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / norm) if norm > 0 else float("nan")


def summarize(pred: np.ndarray, teacher: np.ndarray) -> dict:
    pj, tj = pred[:, :, :7], teacher[:, :, :7]
    pred_speed = np.abs(pj).max(axis=2)
    teacher_speed = np.abs(tj).max(axis=2)
    cos = [cosine(p.ravel(), t.ravel()) for p, t in zip(pj, tj)]
    first_cos = [cosine(p[0], t[0]) for p, t in zip(pj, tj)]
    return {
        "frames": int(len(pred)),
        "joint_mae": float(np.abs(pj - tj).mean()),
        "zero_prediction_joint_mae": float(np.abs(tj).mean()),
        "teacher_max_joint_speed_median": float(np.median(teacher_speed)),
        "predicted_max_joint_speed_median": float(np.median(pred_speed)),
        "speed_ratio_median": float(np.median(pred_speed.max(axis=1) / np.maximum(teacher_speed.max(axis=1), 1e-9))),
        "fraction_steps_above_evaluator_cap": float((pred_speed > JOINT_CAP).mean()),
        "chunk_direction_cosine_median": float(np.nanmedian(cos)),
        "first_step_direction_cosine_median": float(np.nanmedian(first_cos)),
        "gripper_prediction_mean": float(pred[:, :, 7].mean()),
        "gripper_teacher_mean": float(teacher[:, :, 7].mean()),
        "fraction_gripper_predicted_open": float((pred[:, :, 7] < 0.5).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, choices=("pi05_droid", "pi05_droid_finetune"))
    parser.add_argument("--checkpoint", required=True, help="checkpoint directory or gs:// path")
    parser.add_argument("--source", type=Path, default=Path("results/stage_c_oracle_v2"))
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    args = parser.parse_args()
    manifest = json.loads((args.source / "manifest.json").read_text())
    args.output.mkdir(parents=True, exist_ok=False)

    policy = policy_config.create_trained_policy(config.get_config(args.config), args.checkpoint)
    preds: dict[str, list] = {}
    teachers: dict[str, list] = {}
    for trial in manifest["trials"]:
        split = trial["split"]
        with np.load(args.source / Path(trial["file"]).name, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        for index in range(int(trial["action_chunk_count"])):
            actions = np.asarray(policy.infer(request(arrays, index))["actions"])[:CHUNK]
            if actions.shape != (CHUNK, 8) or not np.all(np.isfinite(actions)):
                raise ValueError(f"unexpected policy output shape {actions.shape}")
            preds.setdefault(split, []).append(actions)
            teachers.setdefault(split, []).append(arrays["action_chunk"][index])
        print(f"{split} seed {trial['seed']} done", flush=True)

    summary = {"config": args.config, "checkpoint": args.checkpoint, "splits": {}}
    for split in preds:
        pred, teacher = np.stack(preds[split]), np.stack(teachers[split])
        np.savez_compressed(args.output / f"{split}.npz", predicted=pred, teacher=teacher)
        summary["splits"][split] = summarize(pred, teacher)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
