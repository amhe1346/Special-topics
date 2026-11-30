#!/bin/bash
#SBATCH --job-name=pi05-sampling-noise
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --gres=gpu:a100_80gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=75G
#SBATCH --time=01:00:00

# Samples the fine-tuned checkpoint several times per recorded demonstration frame and reports
# how much of its error against the teacher is sampling scatter that averaging removes. No
# simulation is stepped and no action is executed. CHECKPOINT_DIR is required (no default).
# Override the draws per frame with SAMPLES=<n>.
set -euo pipefail
umask 077

: "${PRIVATE_WORK_DIR:?Set PRIVATE_WORK_DIR to the private Alpine work directory}"
: "${CONTAINER_IMAGE:?Set CONTAINER_IMAGE to the Apptainer image}"
: "${CHECKPOINT_DIR:?Set CHECKPOINT_DIR to the fine-tuned checkpoint step directory}"
: "${CUDA_VISIBLE_DEVICES:?Slurm must provide CUDA_VISIBLE_DEVICES}"
: "${SLURM_JOB_ID:?Run this script through Slurm}"
samples="${SAMPLES:-8}"
if [[ ! "$samples" =~ ^[1-9][0-9]*$ ]]; then
    echo "SAMPLES must be a positive integer" >&2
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
checkpoint="$CHECKPOINT_DIR"
if [[ "$checkpoint" != "$PRIVATE_WORK_DIR"/* || "$checkpoint" == *..* ]]; then
    echo "CHECKPOINT_DIR must be a path inside PRIVATE_WORK_DIR" >&2
    exit 1
fi
echo "Checkpoint: $checkpoint; samples per frame: $samples"
server_python="$project/.openpi/.venv/bin/python"
script="measure_sampling_noise.py"
output="$project/results/sampling-noise-$SLURM_JOB_ID"
if [[ ! -f "$CONTAINER_IMAGE" || ! -f "$project/.openpi/.venv/pyvenv.cfg" ||
      ! -f "$checkpoint/params/_METADATA" || ! -f "$checkpoint/params/manifest.ocdbt" ||
      ! -f "$checkpoint/assets/droid/norm_stats.json" ]]; then
    echo "Container, environment, or checkpoint metadata are missing" >&2
    exit 1
fi
cd "$project"
sha256sum --check <<'HASHES'
2f94e7795f6a75098fc46ecc3d39eb072a9be43fc48b87cb3c11d7d4bc24ab57  measure_sampling_noise.py
af2565c09b8b1e194cbe722d6428f1bd66266b82ee9eb33d04b9295930d839ef  results/stage_c_oracle_v2/manifest.json
HASHES

export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
export APPTAINERENV_OPENPI_DATA_HOME="$PRIVATE_WORK_DIR/model-cache"
export APPTAINERENV_HF_HOME="$PRIVATE_WORK_DIR/huggingface"
export APPTAINERENV_XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
container=(apptainer exec --cleanenv --nv --bind "$PRIVATE_WORK_DIR:$PRIVATE_WORK_DIR" "$CONTAINER_IMAGE")

mkdir -p "$project/results"
echo "Output: $output"
echo "Node: $(hostname); CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
git -C "$project/.openpi" rev-parse HEAD

"${container[@]}" "$server_python" -u "$script" --config pi05_droid_finetune \
    --checkpoint "$checkpoint" --splits validation test --samples "$samples" --horizon 8 \
    --output "$output"
echo "Sampling-noise measurement complete: $output"
