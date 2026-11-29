#!/bin/bash
#SBATCH --job-name=pi05-checkpoint-test
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --gres=gpu:a100_80gb:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=150G
#SBATCH --time=01:00:00

set -euo pipefail
umask 077

: "${PRIVATE_WORK_DIR:?Set PRIVATE_WORK_DIR to an existing private absolute directory}"
: "${CONTAINER_IMAGE:?Set CONTAINER_IMAGE to the Apptainer image}"
: "${CUDA_VISIBLE_DEVICES:?Slurm must provide CUDA_VISIBLE_DEVICES}"
: "${SLURM_JOB_ID:?Run this script through Slurm}"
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
server_python="$project/.openpi/.venv/bin/python"
client_python="$PRIVATE_WORK_DIR/evaluation-venv/bin/python"
output="$project/results/checkpoint-inference-$SLURM_JOB_ID"
if [[ ! -f "$CONTAINER_IMAGE" || ! -f "$project/.openpi/.venv/pyvenv.cfg" ||
      ! -f "$PRIVATE_WORK_DIR/evaluation-venv/pyvenv.cfg" ||
      ! -f "$checkpoint/params/_METADATA" || ! -f "$checkpoint/params/manifest.ocdbt" ||
      ! -f "$checkpoint/assets/droid/norm_stats.json" ]]; then
    echo "Container, environments, or checkpoint files are missing" >&2
    exit 1
fi
cd "$project"
mkdir "$output"
echo "Checkpoint: $checkpoint"
echo "Output: $output"
git -C "$project/.openpi" rev-parse HEAD

export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
export APPTAINERENV_OPENPI_DATA_HOME="$PRIVATE_WORK_DIR/model-cache"
export APPTAINERENV_HF_HOME="$PRIVATE_WORK_DIR/huggingface"
export APPTAINERENV_XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
export APPTAINERENV_MUJOCO_GL=egl

apptainer exec --cleanenv --nv --bind "$PRIVATE_WORK_DIR:$PRIVATE_WORK_DIR" \
    "$CONTAINER_IMAGE" "$client_python" - "$output/observation.npz" <<'PY'
import sys

import mujoco
import numpy as np

from envs.peg_in_hole import PegInHoleEnv
from integrations.sim_observation import capture_observation

env = PegInHoleEnv()
env.reset(seed=0)
with mujoco.Renderer(env.model, height=224, width=224) as renderer:
    observation = capture_observation(env, renderer, prompt="Insert the peg into the hole.")
np.savez_compressed(sys.argv[1], **observation.request())
print("Captured simulation observation; no robot actions executed.", flush=True)
PY

apptainer exec --cleanenv --nv --bind "$PRIVATE_WORK_DIR:$PRIVATE_WORK_DIR" \
    "$CONTAINER_IMAGE" "$server_python" - "$checkpoint" "$output/observation.npz" <<'PY'
import json
import sys

import jax
import numpy as np
from openpi.policies import policy_config
from openpi.training import config

devices = jax.devices("gpu")
if not devices:
    raise RuntimeError("No JAX GPU devices available")
print("JAX GPU devices:", devices, flush=True)
with np.load(sys.argv[2], allow_pickle=False) as data:
    observation = {key: data[key] for key in data.files}
observation["prompt"] = str(observation["prompt"].item())
policy = policy_config.create_trained_policy(config.get_config("pi05_droid_finetune"), sys.argv[1])
response = policy.infer(observation)
actions = np.asarray(response["actions"])
if actions.shape != (16, 8) or not np.all(np.isfinite(actions)):
    raise ValueError(f"Expected finite (16, 8) actions, got {actions.shape}")
print(json.dumps({
    "status": "inference_passed",
    "checkpoint": sys.argv[1],
    "action_shape": list(actions.shape),
    "actuated": False,
}), flush=True)
PY
