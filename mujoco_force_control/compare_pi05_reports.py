"""Compare two complete, matched pi0.5 simulation evaluation reports."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


MATCHED_FIELDS = (
    "source_manifest_sha256", "split", "seeds", "randomization",
    "rollout_config", "prompt", "replay_provenance",
)


def _number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a non-negative finite number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be a non-negative finite number")
    return float(value)


def _trials(report: dict, name: str) -> dict[tuple[int, int], dict]:
    if report.get("schema") != "stage-c-policy-evaluation-v1" or report.get("status") != "complete":
        raise ValueError(f"{name}: expected a complete stage-c-policy-evaluation-v1 report")
    seeds = report.get("seeds")
    repeats = report.get("repeats", 1)
    if (
        not isinstance(seeds, list) or not seeds
        or any(type(seed) is not int or seed < 0 for seed in seeds)
        or len(seeds) != len(set(seeds))
        or type(repeats) is not int or repeats < 1
    ):
        raise ValueError(f"{name}: invalid seeds or repeat count")
    trials = report.get("trials")
    if not isinstance(trials, list):
        raise ValueError(f"{name}: trials must be a list")
    expected = {(seed, repeat) for seed in seeds for repeat in range(repeats)}
    by_key = {}
    for trial in trials:
        if not isinstance(trial, dict):
            raise ValueError(f"{name}: invalid trial")
        seed, repeat = trial.get("seed"), trial.get("repeat", 0 if repeats == 1 else None)
        if type(seed) is not int or type(repeat) is not int:
            raise ValueError(f"{name}: invalid trial seed or repeat")
        key = (seed, repeat)
        if key not in expected or key in by_key:
            raise ValueError(f"{name}: unexpected or duplicate trial {key}")
        for field, length in (("fixture_position", 3), ("fixture_quaternion", 4)):
            value = trial.get(field)
            if (
                not isinstance(value, list) or len(value) != length
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value)
            ):
                raise ValueError(f"{name}: trial {key} has invalid {field}")
        result = trial.get("result")
        if not isinstance(result, dict) or not isinstance(result.get("reason"), str) or not result["reason"].strip():
            raise ValueError(f"{name}: trial {key} has no outcome reason")
        _number(result.get("peak_force_n"), f"{name}: trial {key} peak_force_n")
        timing = result.get("inference_timing")
        if not isinstance(timing, dict) or type(timing.get("calls")) is not int or timing["calls"] < 0:
            raise ValueError(f"{name}: trial {key} has invalid inference timing")
        for field in ("p50_s", "p95_s"):
            value = timing.get(field)
            if timing["calls"] == 0:
                if value is not None:
                    raise ValueError(f"{name}: trial {key} has timing values without inference calls")
            else:
                _number(value, f"{name}: trial {key} {field}")
        by_key[key] = trial
    if set(by_key) != expected:
        raise ValueError(f"{name}: missing trials {sorted(expected - set(by_key))}")
    return by_key


def compare(original: dict, fine_tuned: dict) -> str:
    """Return a per-fixture table, rejecting incomplete or mismatched reports."""
    first = _trials(original, "original")
    second = _trials(fine_tuned, "fine-tuned")
    for field in MATCHED_FIELDS:
        if field not in original or field not in fine_tuned or original[field] != fine_tuned[field]:
            raise ValueError(f"reports differ in {field}")
    if original.get("repeats", 1) != fine_tuned.get("repeats", 1):
        raise ValueError("reports differ in repeats")
    for name, report in (("original", original), ("fine-tuned", fine_tuned)):
        metadata = report.get("policy_metadata")
        if not isinstance(metadata, dict) or not all(
            isinstance(metadata.get(field), str) and metadata[field]
            for field in ("checkpoint", "config", "openpi_revision")
        ):
            raise ValueError(f"{name}: missing policy checkpoint, config, or OpenPI revision")
    if original["policy_metadata"]["openpi_revision"] != fine_tuned["policy_metadata"]["openpi_revision"]:
        raise ValueError("reports differ in OpenPI revision")
    for key in first:
        for field in ("fixture_position", "fixture_quaternion"):
            if first[key][field] != second[key][field]:
                raise ValueError(f"fixture {key} differs in {field}")

    lines = [
        "Matched simulation evaluation (repeats are not paired random draws)",
        f"Split: {original['split']}; fixtures: {len(original['seeds'])}; repeats: {original.get('repeats', 1)}",
        f"Original checkpoint: {original['policy_metadata']['checkpoint']}",
        f"Fine-tuned checkpoint: {fine_tuned['policy_metadata']['checkpoint']}",
        "",
        "| Seed | Repeat | Model | Outcome | Stop reason | Peak force (N) | Calls | p50 (ms) | p95 (ms) |",
        "|---:|---:|---|---|---|---:|---:|---:|---:|",
    ]
    for seed in original["seeds"]:
        for repeat in range(original.get("repeats", 1)):
            for name, trials in (("Original", first), ("Fine-tuned", second)):
                result = trials[seed, repeat]["result"]
                timing = result["inference_timing"]
                p50 = "N/A" if timing["p50_s"] is None else f"{timing['p50_s'] * 1000:.2f}"
                p95 = "N/A" if timing["p95_s"] is None else f"{timing['p95_s'] * 1000:.2f}"
                reason = result["reason"].replace("|", "\\|").replace("\n", " ")
                outcome = "Success" if result["reason"] == "success" else "Failed"
                lines.append(
                    f"| {seed} | {repeat} | {name} | {outcome} | {reason} | "
                    f"{result['peak_force_n']:.3f} | {timing['calls']} | {p50} | {p95} |"
                )
    for name, trials in (("Original", first), ("Fine-tuned", second)):
        successes = sum(trial["result"]["reason"] == "success" for trial in trials.values())
        lines.append(f"\n{name}: {successes}/{len(trials)} successful trials.")
    lines.append(
        "\nForce is simulated peg/environment contact force; timings are per-query wall-clock "
        "latencies excluding warmup. Simulation pauses during inference, so this is not a real-time test."
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path, help="original model report.json")
    parser.add_argument("fine_tuned", type=Path, help="fine-tuned model report.json")
    args = parser.parse_args()
    try:
        original = json.loads(args.original.read_text())
        fine_tuned = json.loads(args.fine_tuned.read_text())
        if not isinstance(original, dict) or not isinstance(fine_tuned, dict):
            raise ValueError("reports must be JSON objects")
        print(compare(original, fine_tuned))
    except (OSError, ValueError) as error:
        parser.exit(1, f"Comparison failed: {error}\n")


if __name__ == "__main__":
    main()
