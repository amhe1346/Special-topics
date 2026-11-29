#!/bin/bash
#SBATCH --job-name=pi05-oracle-train
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --gres=gpu:a100_80gb:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=150G
#SBATCH --time=08:00:00

# Longer fine-tuning of pi05_droid on the converted oracle demonstrations. Same recipe as
# alpine_pi05_smoke.slurm (pinned OpenPI revision, pretrained DROID normalization, OpenPI's
# default 1,000-step learning-rate warmup); only the step count, batch size and checkpoint
# interval change. Override the time limit at submission with: sbatch --time=HH:MM:SS
set -euo pipefail
umask 077

: "${PRIVATE_WORK_DIR:?Set PRIVATE_WORK_DIR to an existing private absolute directory}"
: "${EXPERIMENT_NAME:?Set EXPERIMENT_NAME to a new experiment name}"
: "${TERMS_REVIEWED:?Set TERMS_REVIEWED=yes only after reviewing the checkpoint terms}"
: "${CONTAINER_IMAGE:?Set CONTAINER_IMAGE to the Apptainer SIF image}"
: "${CUDA_VISIBLE_DEVICES:?Slurm must provide CUDA_VISIBLE_DEVICES}"
: "${SLURM_JOB_ID:?Run this script through Slurm}"
steps="${STEPS:-3000}"
batch_size="${BATCH_SIZE:-4}"
save_interval="${SAVE_INTERVAL:-500}"
if [[ "$TERMS_REVIEWED" != "yes" ]]; then
    echo "TERMS_REVIEWED must be yes after operator review" >&2
    exit 1
fi
if [[ ! "$EXPERIMENT_NAME" =~ ^[A-Za-z0-9._-]+$ || "$EXPERIMENT_NAME" == "." || "$EXPERIMENT_NAME" == ".." ]]; then
    echo "EXPERIMENT_NAME must be a single plain directory name" >&2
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
cd "${SLURM_SUBMIT_DIR:?Submit from the project directory}"
case "$(pwd -P)/" in
    "$(realpath "$PRIVATE_WORK_DIR")/"*) ;;
    *) echo "Submit the job from a project inside PRIVATE_WORK_DIR" >&2; exit 1 ;;
esac
gpu_count=$(awk -F, '{print NF}' <<<"$CUDA_VISIBLE_DEVICES")
if (( batch_size % gpu_count != 0 )); then
    echo "BATCH_SIZE $batch_size must be divisible by the $gpu_count allocated GPUs" >&2
    exit 1
fi
checkpoint_dir="$PRIVATE_WORK_DIR/checkpoints/peg_oracle_pi05_droid/$EXPERIMENT_NAME"
if [[ -e "$checkpoint_dir" ]]; then
    echo "Checkpoint directory already exists: $checkpoint_dir" >&2
    exit 1
fi
if [[ ! -f "$CONTAINER_IMAGE" ||
      ! -f "$PWD/.openpi/.venv/pyvenv.cfg" ||
      ! -f "$PWD/results/stage_c_oracle_lerobot/conversion_manifest.json" ||
      ! -f "$PWD/results/stage_c_oracle_lerobot/train/meta/info.json" ||
      ! -f "$PRIVATE_WORK_DIR/model-cache/openpi-assets/checkpoints/pi05_droid/params/_METADATA" ||
      ! -f "$PRIVATE_WORK_DIR/model-cache/openpi-assets/checkpoints/pi05_droid/params/manifest.ocdbt" ]]; then
    echo "Container, OpenPI environment, converted dataset or pretrained cache is missing" >&2
    exit 1
fi
sha256sum --check <<'HASHES'
b3301ca3491f5654134e34690c06c4f7f2ea7f4c4480d7f291f5daf98730872a  run_oracle_finetune.py
HASHES

export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
export APPTAINERENV_OPENPI_DATA_HOME="$PRIVATE_WORK_DIR/model-cache"
export APPTAINERENV_XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
export APPTAINERENV_HF_HOME="$PRIVATE_WORK_DIR/huggingface"
python_path="$PWD/.openpi/.venv/bin/python"
echo "Experiment: $EXPERIMENT_NAME; steps: $steps; batch size: $batch_size across $gpu_count GPUs; save interval: $save_interval"
echo "Node: $(hostname); CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
git -C "$PWD/.openpi" rev-parse HEAD

apptainer exec --cleanenv --nv --bind "$PRIVATE_WORK_DIR:$PRIVATE_WORK_DIR" \
    "$CONTAINER_IMAGE" "$python_path" -c \
    'import jax; devices = jax.devices("gpu"); print("JAX GPU devices:", devices, flush=True); assert devices'

apptainer exec --cleanenv --nv --bind "$PRIVATE_WORK_DIR:$PRIVATE_WORK_DIR" \
    "$CONTAINER_IMAGE" "$python_path" -u run_oracle_finetune.py \
    --dataset results/stage_c_oracle_lerobot \
    --train --terms-reviewed \
    --checkpoint-base-dir "$PRIVATE_WORK_DIR/checkpoints" \
    --exp-name "$EXPERIMENT_NAME" --steps "$steps" --batch-size "$batch_size" \
    --save-interval "$save_interval"
echo "Training finished; final checkpoint: $checkpoint_dir/$((steps - 1))"
