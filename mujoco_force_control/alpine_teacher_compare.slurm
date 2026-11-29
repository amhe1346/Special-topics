#!/bin/bash
#SBATCH --job-name=pi05-teacher-compare
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --gres=gpu:a100_80gb:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=150G
#SBATCH --time=01:00:00

# Runs the original and fine-tuned checkpoints on the recorded demonstration frames and
# compares their predicted action chunks with the scripted teacher's. No simulation is
# stepped and no action is executed.
set -euo pipefail
umask 077

: "${PRIVATE_WORK_DIR:?Set PRIVATE_WORK_DIR to the private Alpine work directory}"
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
echo "Fine-tuned checkpoint: $checkpoint"
server_python="$project/.openpi/.venv/bin/python"
script="compare_checkpoint_to_teacher.py"
manifest="results/stage_c_oracle_v2/manifest.json"
output="$project/results/teacher-comparison-$SLURM_JOB_ID"
if [[ ! -f "$CONTAINER_IMAGE" || ! -f "$project/.openpi/.venv/pyvenv.cfg" ||
      ! -f "$checkpoint/params/_METADATA" || ! -f "$checkpoint/params/manifest.ocdbt" ||
      ! -f "$checkpoint/assets/droid/norm_stats.json" ||
      ! -f "$PRIVATE_WORK_DIR/model-cache/openpi-assets/checkpoints/pi05_droid/params/_METADATA" ||
      ! -f "$PRIVATE_WORK_DIR/model-cache/openpi-assets/checkpoints/pi05_droid/params/manifest.ocdbt" ]]; then
    echo "Container, environment, or checkpoint metadata are missing" >&2
    exit 1
fi
cd "$project"
sha256sum --check <<'HASHES'
86c3e58ac7e17e3b86a78d561f91d83147209fc97fcb983eb4b5b80653b3be8e  compare_checkpoint_to_teacher.py
af2565c09b8b1e194cbe722d6428f1bd66266b82ee9eb33d04b9295930d839ef  results/stage_c_oracle_v2/manifest.json
HASHES

export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
export APPTAINERENV_OPENPI_DATA_HOME="$PRIVATE_WORK_DIR/model-cache"
export APPTAINERENV_HF_HOME="$PRIVATE_WORK_DIR/huggingface"
export APPTAINERENV_XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
container=(apptainer exec --cleanenv --nv --bind "$PRIVATE_WORK_DIR:$PRIVATE_WORK_DIR" "$CONTAINER_IMAGE")

mkdir "$output"
echo "Output: $output"
echo "Node: $(hostname); CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
git -C "$project/.openpi" rev-parse HEAD

# One process per model so each gets the full GPU memory budget.
echo "=== original pi05_droid ==="
"${container[@]}" "$server_python" -u "$script" --config pi05_droid \
    --checkpoint gs://openpi-assets/checkpoints/pi05_droid --output "$output/original"
echo "=== fine-tuned checkpoint 99 ==="
"${container[@]}" "$server_python" -u "$script" --config pi05_droid_finetune \
    --checkpoint "$checkpoint" --output "$output/fine-tuned"
echo "Teacher comparison complete: $output"
