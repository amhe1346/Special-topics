# Alpine: training and evaluation environments

The two environments are separate. They run inside the same Apptainer image;
do not activate either virtual environment directly on the Alpine host.

On a compute node, set these paths:

```sh
export WORK="/scratch/alpine/$USER/pi05-private"
export IMAGE="$WORK/containers/python311-bookworm.sif"
cd "$WORK/project"
```

## Training environment

The existing OpenPI training environment is
`$WORK/project/.openpi/.venv`. Use it for OpenPI training and model serving,
through `apptainer exec`. Do not install the evaluation dependencies into it.
Training job 35998562 saved checkpoint
`$WORK/checkpoints/peg_oracle_pi05_droid/oracle-smoke-2gpu-20261119-135446/99`.
That checkpoint has not yet been verified by restoring and running inference.

### Evaluating a different checkpoint

The checkpoint inference, matched validation, speed-cap, speed-scale and
teacher-comparison jobs default to the checkpoint above. To evaluate another
one, such as the final step of a longer training run, export `CHECKPOINT_DIR`
before `sbatch --export=ALL`. It must be an absolute path inside
`PRIVATE_WORK_DIR` containing `params` and `assets/droid/norm_stats.json`, and
it must not contain `..`:

```sh
export CHECKPOINT_DIR="$PRIVATE_WORK_DIR/checkpoints/peg_oracle_pi05_droid/oracle-3000step-b4-20261129/2999"
```

The job log prints the checkpoint it uses (`Fine-tuned checkpoint: ...`).
Copy the updated job scripts to Alpine first with plain `rsync` (no
`--ignore-existing`), since older copies still use the fixed path.

## Evaluation environment

The separate simulator/client environment is `$WORK/evaluation-venv`. It has
MuJoCo 3.14.0, NumPy 1.26.4 and the OpenPI client. To use it, run its Python
inside the container explicitly:

```sh
apptainer exec --bind "$WORK:$WORK" "$IMAGE" \
  "$WORK/evaluation-venv/bin/python" --version

apptainer exec --bind "$WORK:$WORK" "$IMAGE" \
  "$WORK/evaluation-venv/bin/python" evaluate_pi05.workspace-20261124.py --help
```

The evaluator is staged under this name; the existing Alpine evaluator was
not overwritten. The oracle fixture manifest is at
`results/stage_c_oracle_v2/manifest.json`.

The environment's imports, evaluator help, scene loading and MuJoCo state
restore were checked on a CPU compute node. Rendering, communication with a
model server, and actual checkpoint evaluation have **not** yet been verified
on Alpine. Evaluation needs a correctly configured pi0.5 server and working
MuJoCo rendering; the server and client must be able to communicate on the
same node. Use an allocated GPU node for model loading, not a login node.

For matched evaluation, the staged evaluator supports
`--open-loop-horizon 1` or `8` (default 8), and `--record-trajectories`.
The latter saves full simulator integration states along with diagnostic
measurements, but does not produce video by itself. Use validation fixtures
for development; reserve test fixtures for final evaluation.

## Replay recorded evaluations

After transferring `replay_pi05_video.py` and `requirements-video.txt` into
`$WORK/project`, install the encoder once **inside the evaluation
environment**, then run the replay on a compute node with working rendering:

```sh
apptainer exec --bind "$WORK:$WORK" "$IMAGE" \
  "$WORK/evaluation-venv/bin/python" -m pip install -r requirements-video.txt

MUJOCO_GL=egl apptainer exec --bind "$WORK:$WORK" "$IMAGE" \
  "$WORK/evaluation-venv/bin/python" replay_pi05_video.py \
  --report results/MY_RECORDED_RUN/report.json --seed 100 --repeat 0 \
  --output results/seed-100.mp4
```

Replace the example report and seed with an actual recorded trial. The output
must not already exist. EGL needs a working graphics backend; rendering and
video generation have not yet been verified on Alpine. The replay checks the
MuJoCo version and scene/assets hash against the report; use the matching
evaluation environment and scene, not the training environment.

## Non-actuating checkpoint batch test

`alpine_checkpoint_inference.slurm` is a batch test prepared in this
workspace. It captures one simulator observation, restores checkpoint 99 and
checks that inference returns finite 16-by-8 actions. It runs no insertion
episode and does not change the checkpoint. Its result is a smoke test, not a
performance or real-time evaluation. The batch script has not yet been run on
Alpine and must be transferred there before submission.

On Alpine, from the project directory, after transferring the script:

```sh
export PRIVATE_WORK_DIR="/scratch/alpine/$USER/pi05-private"
export CONTAINER_IMAGE="$PRIVATE_WORK_DIR/containers/python311-bookworm.sif"
cd "$PRIVATE_WORK_DIR/project"
sbatch --export=ALL --account=ucb-general alpine_checkpoint_inference.slurm
```

Slurm writes `slurm-JOBID.out` in the submission directory. A successful
test prints `"status": "inference_passed"` and exits with code 0; check both
the log and `sacct`. The output directory `results/checkpoint-inference-JOBID`
contains the captured observation. The job requests one node with two 80 GB
A100 GPUs, 150 GiB host RAM and one hour; inference may use only one GPU.
If switching from an existing interactive request, cancel that request
separately after confirming the batch submission; submitting both queues two
allocations.

## Matched validation batch job

`alpine_matched_validation.slurm` prepares the original and fine-tuned
checkpoint comparisons in one allocation. It uses validation seeds, three
repeats, horizon 8 and recorded trajectories for each model, and checks that
the completed reports agree on settings and fixture poses. It requests one
node, two A100 80 GB GPUs, 150 GiB RAM and two hours. Actual runtime, memory,
rendering and server communication have not yet been verified for this job;
the time request is provisional. This is simulation, not a safety test.

**Do not submit until job 36286439 has completed with exit code 0 and its log
contains `"status": "inference_passed"`.** That test checks direct inference;
this job additionally tests the server/client connection and runs episodes.
The original model needs its pretrained checkpoint cached in
`$WORK/model-cache`, and both checkpoints must be complete.

From the **local repository root**, transfer only the new job and a staged
copy of the server, without overwriting files already on Alpine:

```sh
rsync -av --ignore-existing mujoco_force_control/alpine_matched_validation.slurm \
  amhe1346@login.rc.colorado.edu:/scratch/alpine/amhe1346/pi05-private/project/
rsync -av --ignore-existing mujoco_force_control/run_openpi_local_server.py \
  amhe1346@login.rc.colorado.edu:/scratch/alpine/amhe1346/pi05-private/project/run_openpi_local_server.matched.py
```

The evaluator `evaluate_pi05.workspace-20261124.py` and oracle manifest were
previously staged. The job checks hashes of the evaluator, staged server and
manifest and checks the scene/MuJoCo provenance before running. If a staged
file already exists but differs, do not overwrite it blindly: inspect the
differences first.

After confirming the smoke test passed, on **Alpine** submit from the project
directory:

```sh
export PRIVATE_WORK_DIR="/scratch/alpine/$USER/pi05-private"
export CONTAINER_IMAGE="$PRIVATE_WORK_DIR/containers/python311-bookworm.sif"
export CHECKPOINT_SMOKE_PASSED=yes
cd "$PRIVATE_WORK_DIR/project"
sbatch --export=ALL --account=ucb-general alpine_matched_validation.slurm
```

`--export=ALL` is required: without it the job did not receive the exported
variables on Alpine and stopped at its first check (job 36597773).

Record the returned job ID. Use `squeue -j JOBID` and
`sacct -j JOBID --format=JobID,State,Start,End,ExitCode` to check it, and
read `slurm-JOBID.out` in the submission directory. Reports, trajectories and
separate server logs go in `results/matched-validation-JOBID/`. Both reports
must be complete and the job must exit successfully; inspect the reports for
per-seed outcomes, force and timing. A failed or time-limited job may leave
partial results; do not treat them as a completed comparison or overwrite
them. The two sets of policy random draws are not paired.

## Compare matched reports

After both reports complete, transfer `compare_pi05_reports.py` from the local
workspace to Alpine without overwriting an existing file:

```sh
rsync -av --ignore-existing mujoco_force_control/compare_pi05_reports.py \
  amhe1346@login.rc.colorado.edu:/scratch/alpine/amhe1346/pi05-private/project/
```

Run the comparison on Alpine, replacing `JOBID` with the matched-validation
job ID:

```sh
cd "/scratch/alpine/$USER/pi05-private/project"
python3 compare_pi05_reports.py \
  results/matched-validation-JOBID/original/report.json \
  results/matched-validation-JOBID/fine-tuned/report.json
```

The table lists every fixture and repeat, each model's outcome and stop reason,
peak simulated contact force, and per-query p50/p95 inference times. It rejects
incomplete reports, mismatched settings or fixture poses, and different OpenPI
revisions. Repeat numbers align fixture conditions, not policy random draws;
the timings exclude warmup and do not establish real-time operation. The
comparison reads the reports only and does not change them.
