#!/bin/bash
#SBATCH --job-name=pi05-speedscale-validation
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --gres=gpu:a100_80gb:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=150G
#SBATCH --time=01:00:00

# Repeats the matched validation limiting speed by scaling the whole action vector
# (keeps its direction) instead of clipping each joint. Same seeds, repeats and horizon
# as matched-validation and speedcap-validation, so the three runs are comparable.
set -euo pipefail
umask 077

: "${PRIVATE_WORK_DIR:?Set PRIVATE_WORK_DIR to the private Alpine work directory}"
: "${CONTAINER_IMAGE:?Set CONTAINER_IMAGE to the Apptainer image}"
: "${CHECKPOINT_SMOKE_PASSED:?Confirm the non-actuating checkpoint smoke test passed}"
: "${CUDA_VISIBLE_DEVICES:?Slurm must provide CUDA_VISIBLE_DEVICES}"
: "${SLURM_JOB_ID:?Run this script through Slurm}"
speed_cap="${SPEED_CAP_RAD_S:-0.035}"
if [[ "$CHECKPOINT_SMOKE_PASSED" != yes ]]; then
    echo "Set CHECKPOINT_SMOKE_PASSED=yes only after checking the smoke test log and exit code" >&2
    exit 1
fi
if [[ "$PRIVATE_WORK_DIR" != /* || ! -d "$PRIVATE_WORK_DIR" || -L "$PRIVATE_WORK_DIR" || ! -O "$PRIVATE_WORK_DIR" ]]; then
    echo "PRIVATE_WORK_DIR must be an existing, owned, non-symlink absolute directory" >&2
    exit 1
fi
permissions=$(stat -c '%a' "$PRIVATE_WORK_DIR")
if (( (8#$permissions & 077) != 0 )); then
    echo "PRIVATE_WORK_DIR must not grant group or other access" >&2
    exit 1
fi

project="$PRIVATE_WORK_DIR/project"
checkpoint="${CHECKPOINT_DIR:-$PRIVATE_WORK_DIR/checkpoints/peg_oracle_pi05_droid/oracle-smoke-2gpu-20261119-135446/99}"
if [[ "$checkpoint" != "$PRIVATE_WORK_DIR"/* || "$checkpoint" == *..* ]]; then
    echo "CHECKPOINT_DIR must be a path inside PRIVATE_WORK_DIR" >&2
    exit 1
fi
echo "Fine-tuned checkpoint: $checkpoint"
server_python="$project/.openpi/.venv/bin/python"
client_python="$PRIVATE_WORK_DIR/evaluation-venv/bin/python"
server_script="run_openpi_local_server.matched.py"
evaluator="evaluate_pi05.speedscale-20261129.py"
manifest="results/stage_c_oracle_v2/manifest.json"
output="$project/results/speedscale-validation-$SLURM_JOB_ID"
if [[ ! -f "$CONTAINER_IMAGE" || ! -f "$project/.openpi/.venv/pyvenv.cfg" ||
      ! -f "$PRIVATE_WORK_DIR/evaluation-venv/pyvenv.cfg" ||
      ! -f "$checkpoint/params/_METADATA" || ! -f "$checkpoint/params/manifest.ocdbt" ||
      ! -f "$checkpoint/assets/droid/norm_stats.json" ||
      ! -f "$PRIVATE_WORK_DIR/model-cache/openpi-assets/checkpoints/pi05_droid/params/_METADATA" ||
      ! -f "$PRIVATE_WORK_DIR/model-cache/openpi-assets/checkpoints/pi05_droid/params/manifest.ocdbt" ]]; then
    echo "Container, environments, or checkpoint metadata are missing" >&2
    exit 1
fi
cd "$project"
sha256sum --check <<'HASHES'
b060c5edc5c82bd7d50fe7d14c8e6babb823133acd61c7e10d21d7e5067e4c6d  evaluate_pi05.speedscale-20261129.py
df599e2f0b44f491cfcd99600e0cd89e2a12721354e269aefc4d159b0b8bca0a  integrations/rollout.py
160fd74976c1133eaa744d1e16125123e6f36c0208de029b03c0b7d2e5c17461  run_openpi_local_server.matched.py
af2565c09b8b1e194cbe722d6428f1bd66266b82ee9eb33d04b9295930d839ef  results/stage_c_oracle_v2/manifest.json
HASHES

export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
export APPTAINERENV_OPENPI_DATA_HOME="$PRIVATE_WORK_DIR/model-cache"
export APPTAINERENV_HF_HOME="$PRIVATE_WORK_DIR/huggingface"
export APPTAINERENV_XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
export APPTAINERENV_MUJOCO_GL=egl
container=(apptainer exec --cleanenv --nv --bind "$PRIVATE_WORK_DIR:$PRIVATE_WORK_DIR" "$CONTAINER_IMAGE")

# Check compatibility with the collection scene before running either model.
"${container[@]}" "$client_python" - "$manifest" <<'PY'
import json
import sys
from integrations.replay_provenance import replay_provenance

with open(sys.argv[1]) as file:
    source = json.load(file)
if source.get("replay_provenance") != replay_provenance():
    raise SystemExit("MuJoCo version or scene/assets differ from the oracle manifest")
print("Oracle scene and MuJoCo provenance match.", flush=True)
PY

mkdir "$output"
echo "Output: $output"
echo "Speed limit: scale the whole action to at most $speed_cap rad/s"
echo "Node: $(hostname); CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
git -C "$project/.openpi" rev-parse HEAD

server_pid=""
stop_server() {
    if [[ -n "$server_pid" ]]; then
        if kill -0 "$server_pid" 2>/dev/null; then
            kill "$server_pid"
        fi
        wait "$server_pid" || true
        server_pid=""
    fi
}
trap stop_server EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

run_model() {
    local name="$1" config="$2" expected_checkpoint="$3"
    shift 3
    local port ready=0
    port=$("${container[@]}" "$client_python" -c \
        'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')
    echo "Starting $name server on localhost:$port"
    "${container[@]}" "$server_python" -u "$server_script" --port "$port" "$@" \
        >"$output/$name-server.log" 2>&1 &
    server_pid=$!
    for ((attempt=0; attempt<300; attempt++)); do
        if ! kill -0 "$server_pid" 2>/dev/null; then
            echo "$name server exited during startup; see $output/$name-server.log" >&2
            return 1
        fi
        if { : >"/dev/tcp/127.0.0.1/$port"; } 2>/dev/null; then
            ready=1
            break
        fi
        sleep 2
    done
    if (( ! ready )); then
        echo "$name server did not start within 10 minutes; see $output/$name-server.log" >&2
        return 1
    fi
    "${container[@]}" "$client_python" - "$port" "$config" "$expected_checkpoint" <<'PY'
import sys
from pathlib import Path
from run_pi05_preview import LocalOpenPiPolicy

policy = LocalOpenPiPolicy(int(sys.argv[1]))
try:
    metadata = policy.metadata
    expected_checkpoint = sys.argv[3]
    if expected_checkpoint.startswith("/"):
        expected_checkpoint = str(Path(expected_checkpoint).resolve())
    if (metadata.get("evaluation_server") != "stage-c-policy-server-v1"
            or metadata.get("config") != sys.argv[2]
            or metadata.get("checkpoint") != expected_checkpoint):
        raise ValueError(f"unexpected policy server metadata: {metadata}")
    print(f"Connected to expected server: {metadata}", flush=True)
finally:
    policy.close()
PY
    if ! kill -0 "$server_pid" 2>/dev/null; then
        echo "$name server exited before evaluation" >&2
        return 1
    fi
    "${container[@]}" "$client_python" "$evaluator" \
        --port "$port" --source-manifest "$manifest" --split validation \
        --repeats 3 --open-loop-horizon 8 --max-joint-speed-rad-s "$speed_cap" \
        --speed-limit-mode scale --record-trajectories --output "$output/$name"
    if ! kill -0 "$server_pid" 2>/dev/null; then
        echo "$name server exited unexpectedly during evaluation" >&2
        return 1
    fi
    stop_server
    if { : >"/dev/tcp/127.0.0.1/$port"; } 2>/dev/null; then
        echo "$name server port remains open after shutdown; refusing to start another model" >&2
        return 1
    fi
}

run_model original pi05_droid gs://openpi-assets/checkpoints/pi05_droid
run_model fine-tuned pi05_droid_finetune "$checkpoint" --checkpoint "$checkpoint"

"${container[@]}" "$client_python" - "$output" "$speed_cap" <<'PY'
import json
from pathlib import Path
import sys

output = Path(sys.argv[1])
cap = float(sys.argv[2])
reports = [json.loads((output / name / "report.json").read_text()) for name in ("original", "fine-tuned")]
original, tuned = reports
keys = ("schema", "status", "source_manifest_sha256", "split", "seeds", "repeats",
        "randomization", "rollout_config", "prompt", "replay_provenance",
        "record_trajectories", "trajectory_state_spec")
if original.get("status") != "complete" or tuned.get("status") != "complete":
    raise SystemExit("An evaluation report is not complete")
if any(original.get(key) != tuned.get(key) for key in keys):
    raise SystemExit("Evaluation reports have mismatched settings or provenance")
if any(report["rollout_config"]["max_joint_speed_rad_s"] != cap
       or report["rollout_config"]["speed_limit_mode"] != "scale" for report in reports):
    raise SystemExit("Evaluation reports do not use the requested speed limit")
def fixtures(report):
    return [(t["seed"], t["repeat"], t["fixture_position"], t["fixture_quaternion"])
            for t in report["trials"]]
if fixtures(original) != fixtures(tuned):
    raise SystemExit("Evaluation reports have mismatched fixture conditions")
for name, report in zip(("original", "fine-tuned"), reports):
    if (report.get("record_trajectories") is not True
            or len(report["trials"]) != len(report["seeds"]) * report["repeats"]
            or any(not (output / name / t["trajectory_file"]).is_file() for t in report["trials"])):
        raise SystemExit(f"{name} report has missing trials or trajectories")
if original["policy_metadata"]["openpi_revision"] != tuned["policy_metadata"]["openpi_revision"]:
    raise SystemExit("Evaluation reports have different OpenPI revisions")
for name, report in zip(("original", "fine-tuned"), reports):
    print(f"{name} (scale to {cap} rad/s): {report['summary']['successes']}/{report['summary']['trials']} successes; "
          f"outcomes: {report['summary']['outcomes']}", flush=True)
print("Speed-scale validation reports complete; compare with matched-validation-36597801 and "
      "speedcap-validation-36598585.", flush=True)
PY
