"""Measure how much of a policy's action error is sampling noise, on recorded demonstration frames.

Run with the OpenPI environment's Python. For every frame the policy is sampled K times. The
script reports the sample-to-sample scatter, the error of a single sample against the teacher,
and the error of the average of k samples (k = 1, 2, 4, ...). It also repeats the comparison for
the displacement over the first ``--horizon`` steps of a chunk, which is what the evaluator
executes between queries. It never steps a simulation or executes any action.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CHUNK = 15
JOINTS = 7


def request(arrays: dict, index: int) -> dict:
    return {
        "observation/exterior_image_1_left": arrays["exterior_rgb"][index],
        "observation/wrist_image_left": arrays["wrist_rgb"][index],
        "observation/joint_position": arrays["joint_position_rad"][index].astype(np.float64),
        "observation/gripper_position": np.array([arrays["gripper_closed_fraction"][index]], dtype=np.float64),
        "prompt": str(arrays["prompt"][index]),
    }


def _cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity; NaN where either vector is zero."""
    norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(norm > 0, (a * b).sum(axis=1) / norm, np.nan)


def summarize(samples: np.ndarray, teacher: np.ndarray, horizon: int) -> dict:
    """samples: (frames, K, 15, 8) policy chunks; teacher: (frames, 15, 8)."""
    if samples.ndim != 4 or samples.shape[2:] != (CHUNK, 8) or samples.shape[1] < 1:
        raise ValueError("samples must have shape (frames, K, 15, 8)")
    if teacher.shape != (samples.shape[0], CHUNK, 8):
        raise ValueError("teacher must have shape (frames, 15, 8)")
    if not 1 <= horizon <= CHUNK:
        raise ValueError("horizon must be between 1 and 15")
    frames, count = samples.shape[:2]
    pj = samples[..., :JOINTS].astype(np.float64)
    tj = teacher[..., :JOINTS].astype(np.float64)
    result = {
        "frames": int(frames),
        "samples_per_frame": int(count),
        "horizon": int(horizon),
        "zero_prediction_joint_mae": float(np.abs(tj).mean()),
        "zero_prediction_window_mae": float(np.abs(tj[:, :horizon].mean(axis=1)).mean()),
    }
    if count > 1:
        scatter = pj.std(axis=1, ddof=1)  # (frames, 15, 7)
        result["sample_scatter_std_per_joint"] = scatter.mean(axis=(0, 1)).tolist()
        result["sample_scatter_std_mean"] = float(scatter.mean())
        result["samples_identical"] = bool(np.all(scatter < 1e-9))
    by_k = {}
    k = 1
    while k <= count:
        mean_k = pj[:, :k].mean(axis=1)  # (frames, 15, 7)
        window_p = mean_k[:, :horizon].mean(axis=1)  # (frames, 7)
        window_t = tj[:, :horizon].mean(axis=1)
        by_k[str(k)] = {
            "chunk_joint_mae": float(np.abs(mean_k - tj).mean()),
            "window_joint_mae": float(np.abs(window_p - window_t).mean()),
            "window_direction_cosine_median": float(np.nanmedian(_cosine(window_p, window_t))),
            "chunk_direction_cosine_median": float(np.nanmedian(
                _cosine(mean_k.reshape(frames, -1), tj.reshape(frames, -1))
            )),
        }
        k *= 2
    result["error_of_k_sample_average"] = by_k
    # Single-sample error averaged over all K draws, so it does not depend on which draw is first.
    singles = np.abs(pj - tj[:, None]).mean(axis=(0, 2, 3))
    result["single_sample_chunk_joint_mae_mean"] = float(singles.mean())
    window_single = np.abs(pj[:, :, :horizon].mean(axis=2) - tj[:, None, :horizon].mean(axis=2)).mean()
    result["single_sample_window_joint_mae_mean"] = float(window_single)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, choices=("pi05_droid", "pi05_droid_finetune"))
    parser.add_argument("--checkpoint", required=True, help="checkpoint directory or gs:// path")
    parser.add_argument("--source", type=Path, default=Path("results/stage_c_oracle_v2"))
    parser.add_argument("--splits", nargs="+", default=["validation"], choices=("train", "validation", "test"))
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=8, help="executed actions per query in the evaluator")
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    from openpi.policies import policy_config
    from openpi.training import config

    manifest = json.loads((args.source / "manifest.json").read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    policy = policy_config.create_trained_policy(config.get_config(args.config), args.checkpoint)
    collected: dict[str, list] = {}
    teachers: dict[str, list] = {}
    for trial in manifest["trials"]:
        split = trial["split"]
        if split not in args.splits:
            continue
        with np.load(args.source / Path(trial["file"]).name, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        for index in range(int(trial["action_chunk_count"])):
            draws = []
            for _ in range(args.samples):
                actions = np.asarray(policy.infer(request(arrays, index))["actions"])[:CHUNK]
                if actions.shape != (CHUNK, 8) or not np.all(np.isfinite(actions)):
                    raise ValueError(f"unexpected policy output shape {actions.shape}")
                draws.append(actions)
            collected.setdefault(split, []).append(np.stack(draws))
            teachers.setdefault(split, []).append(arrays["action_chunk"][index])
        print(f"{split} seed {trial['seed']} done", flush=True)

    summary = {"config": args.config, "checkpoint": args.checkpoint, "splits": {}}
    for split, draws in collected.items():
        samples, teacher = np.stack(draws), np.stack(teachers[split])
        np.savez_compressed(args.output / f"{split}.npz", samples=samples, teacher=teacher)
        summary["splits"][split] = summarize(samples, teacher, args.horizon)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
