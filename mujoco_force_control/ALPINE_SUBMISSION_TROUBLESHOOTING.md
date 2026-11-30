# Alpine job submission: failures and what to do on success

Applies to `alpine_pi05_train.slurm` (and the other `alpine_*.slurm` scripts, which use the same
pre-flight checks). The scripts run with `set -euo pipefail`, so any misconfiguration exits with
code 1 within seconds, before any GPU work starts.

## 1. Standard submission

Run everything in one shell, from the project directory:

```bash
cd /scratch/alpine/amhe1346/pi05-private/project
export PRIVATE_WORK_DIR=/scratch/alpine/amhe1346/pi05-private
export EXPERIMENT_NAME=oracle_run1          # new name for every run
export TERMS_REVIEWED=yes                   # only after reviewing the checkpoint terms
export CONTAINER_IMAGE="$PRIVATE_WORK_DIR/containers/python311-bookworm.sif"

test -f "$CONTAINER_IMAGE" && echo "image ok"
ls "$PRIVATE_WORK_DIR/checkpoints/peg_oracle_pi05_droid/$EXPERIMENT_NAME" 2>&1 | head -1   # expect "No such file"

sbatch --export=ALL --account=ucb-general --time=12:00:00 alpine_pi05_train.slurm
```

Environment variables do not persist across login sessions. Re-export them (or `source` a saved
env file) after every new login.

## 2. Diagnosing a failed job

A job that fails in a few seconds is a pre-flight failure. Find the reason:

```bash
sacct -j <jobid> --format=JobID,JobName%25,State,ExitCode,Elapsed,End,NodeList
sacct -j <jobid> --format=JobID,WorkDir%100,SubmitLine%200   # where the log is, and how it was submitted
cat <WorkDir>/slurm-<jobid>.out
```

The log (`slurm-<jobid>.out`) is written to the directory `sbatch` was run from, not `~`.
`scontrol show job <jobid>` only works while the scheduler still remembers the job. Use `sacct` for
finished jobs. The command is `sacct`, not `acct`.

### Failure table

| Log message | Cause | Fix |
|---|---|---|
| `EXPERIMENT_NAME: Set EXPERIMENT_NAME to a new experiment name` (or the same for `PRIVATE_WORK_DIR`, `TERMS_REVIEWED`, `CONTAINER_IMAGE`) | Variable not exported in the submitting shell | Export all four, then resubmit with `--export=ALL` |
| `TERMS_REVIEWED must be yes after operator review` | Value is not exactly `yes` | `export TERMS_REVIEWED=yes` after reviewing the terms |
| `EXPERIMENT_NAME must be a single plain directory name` | Name has `/`, spaces, or is `.`/`..` | Use only letters, digits, `.`, `_`, `-` |
| `PRIVATE_WORK_DIR must be an existing, owned, non-symlink absolute directory` | Path is wrong, relative, a symlink, or not owned by you | Use `/scratch/alpine/amhe1346/pi05-private` |
| `PRIVATE_WORK_DIR must not grant group or other access` | Directory permissions too open | `chmod 700 "$PRIVATE_WORK_DIR"` |
| `Submit the job from a project inside PRIVATE_WORK_DIR` | `sbatch` was run from `~` or another directory | `cd "$PRIVATE_WORK_DIR/project"` first |
| `BATCH_SIZE … must be divisible by the N allocated GPUs` | Batch size not divisible by GPU count (2 GPUs) | Use an even `BATCH_SIZE` |
| `Checkpoint directory already exists: …` | `EXPERIMENT_NAME` was used before | Choose a new name, or move or delete the old directory |
| `Container, OpenPI environment, converted dataset or pretrained cache is missing` | A required file is absent. Often `CONTAINER_IMAGE` is still the placeholder `/path/to/your.sif` | Check `CONTAINER_IMAGE` first. Then check `.openpi/.venv/pyvenv.cfg`, `results/stage_c_oracle_lerobot/conversion_manifest.json`, `results/stage_c_oracle_lerobot/train/meta/info.json` and `$PRIVATE_WORK_DIR/model-cache/openpi-assets/checkpoints/pi05_droid/params/{_METADATA,manifest.ocdbt}` |
| `sha256sum: WARNING … did NOT match` | `run_oracle_finetune.py` differs from the pinned hash | Re-transfer the intended file, or update the hash in the script on purpose |
| `JAX GPU devices` assertion error | No GPU visible in the container | Check `--nv`, the node's GPU allocation and the SIF image |
| Job `PENDING` with no `--start` estimate | Not failed, only queued | `squeue -u $USER`; `squeue -j <jobid> --start` |
| Pending with reason `QOSGrpGRES` and start time `N/A` | The group's GPU quota is in use. Normal, not an error | Wait. The job starts when GPUs free up |
| `CHECKPOINT_DIR` set but the log shows the old `oracle-smoke-…/99` checkpoint | The Alpine copy of the script predates the `CHECKPOINT_DIR` override (hardcoded checkpoint line) | Make line `checkpoint="${CHECKPOINT_DIR:-…/99}"` in `alpine_checkpoint_inference.slurm` and `alpine_matched_validation.slurm` (copy from the workspace or use `sed`), then resubmit |
| `ModuleNotFoundError: No module named 'integrations.residual_adapter'` (or `residual_experiments`, `residual_reward`, `sensors.residual_wrench`) | The Alpine project is missing source files the evaluator imports | Copy the missing files from the workspace to the same paths on Alpine and check `sha256sum` against the workspace |
| `websockets.exceptions.ConnectionClosedError: sent 1011 (internal error) keepalive ping timeout` in the client traceback, at the first inference | The server blocks its event loop while JAX compiles on the first request, so it can't answer client keepalive pings and the client closes the connection | Use the fixed `run_pi05_preview.py` (the `connect(...)` call sets `ping_interval=None, ping_timeout=None`), copy it to Alpine and verify its hash. The `recv` wait is bounded by `response_timeout` instead |
| `<name> server did not start within 10 minutes; see …/<name>-server.log` and the server log is 0 bytes | The server printed nothing for 10 minutes (300 × 2 s readiness loop). Seen once on node `c3gpu-a9-u31-1`, with a slow `squashfuse_ll mount` message in the log | Check `sacct -j <jobid> --format=JobID,NodeList,AllocTRES%70`, then resubmit with `--exclude=<node>`. If a different node also stalls, the model load is stuck (slow cache or storage). Raise the wait in the script |
| `INFO: Terminating squashfuse_ll after timeout` / `squashfuse_ll mount took an unexpectedly long time` in the log, followed by `<name> server did not start within 10 minutes` | Slow container (SIF) mount on the node. It is intermittent: seen on `c3gpu-a9-u31-1` and once on `c3gpu-a9-u35-1`, which worked on other runs | Resubmit, optionally with `--exclude=<node>`. Compare `AllocTRES` and `NodeList` of failed and good runs |
| `Error 12: You are requesting N MiB of RAM, which exceeds the maximum allowed of 80640 MiB of RAM for 1 GPU(s)` | `sbatch --mem` is above Alpine's per-GPU memory cap. The cap scales with GPU count | Use `--mem=75G` or less for 1 GPU. No job is created |
| Job ran with fewer resources than the script asks for (for example 1 GPU, 75G, 1 h instead of 2 GPUs, 150G, 2 h) | `sbatch` command-line flags such as `--gres`, `--mem`, `--time` override the `#SBATCH` lines | `sacct -j <jobid> --format=JobID,SubmitLine%250` shows the exact submit line. Pass overrides only on purpose. A 1-hour limit is too short for two server starts and 30 trials |
| `CANCELLED by <uid>` with `0:0` and 0 seconds elapsed | The job was cancelled before it started. A matching uid is your own `scancel` | Check with `id -u`. Resubmit if it was unintended |
| `SyntaxError: future feature annotations is not defined` when running `compare_pi05_reports.py` on the login node | The login node's default `python3` is older than 3.7 | `module avail python` then `module load python/<version>`. Or copy the `report.json` files and run the tool elsewhere |
| `original-server.log` or `fine-tuned-server.log` has only `connection open` lines and `InvalidMessage: did not receive a valid HTTP request` | Harmless. The raw TCP readiness probe in `alpine_matched_validation.slurm` produces the handshake error | Ignore it. Read the client traceback in `slurm-<jobid>.out` for the real error |

Two checks that save time on Alpine:

- **Source files are in sync:** the evaluator needs the files listed by its imports (`integrations/`, `sensors/`, `controllers/`, `envs/`, `collect_scripted_teacher.py`, `run_pi05_preview.py`). A missing one fails the job minutes in, after the server starts. Compare `sha256sum` with the workspace copies.
- **Check the allocation right after a job starts:** `sacct -j <jobid> --format=JobID,NodeList,AllocTRES%70` shows the GPUs, CPUs, memory and node actually granted. The server log should get content within about 5 minutes. An empty log at 10 minutes means a stalled start.
- **Watch for the keepalive failure separately:** the first inference compiles the model for a few minutes. A job that gets past it without a `1011 keepalive ping timeout` is confirming the client fix.
- **A failed validation leaves partial results:** do not compare or cite reports from a `FAILED` or `TIMEOUT` job.
- **`apptainer` is only on compute nodes:** `apptainer: command not found` on the login node is normal. The evaluation venv's `python` is a symlink into the container, so running it directly on the login node also says "No such file".

If no `.out` file exists anywhere, run the checks by hand from the project directory:

```bash
sha256sum run_oracle_finetune.py
ls .openpi/.venv/pyvenv.cfg results/stage_c_oracle_lerobot/conversion_manifest.json results/stage_c_oracle_lerobot/train/meta/info.json
stat -c '%a' "$PRIVATE_WORK_DIR"
```

## 3. What a successful submission looks like

`sbatch` prints `Submitted batch job <jobid>`. That only means it was queued. Confirm it got past
the pre-flight checks:

```bash
squeue -u $USER                       # PD = waiting for GPUs, R = running
squeue -j <jobid> --start             # estimated start time while pending
tail -f /scratch/alpine/amhe1346/pi05-private/project/slurm-<jobid>.out
```

Expected log lines once the job starts:

1. `sha256sum` check prints `run_oracle_finetune.py: OK`
2. `Experiment: oracle_run1; steps: 3000; batch size: 4 across 2 GPUs; save interval: 500`
3. `Node: <host>; CUDA_VISIBLE_DEVICES: …`
4. The OpenPI git revision hash
5. `JAX GPU devices: [...]`
6. Training step and loss output
7. At the end: `Training finished; final checkpoint: …/oracle_run1/2999`

Do not treat the job as healthy until the `JAX GPU devices` line appears.

### After it finishes

```bash
sacct -j <jobid> --format=JobID,State,ExitCode,Elapsed   # want COMPLETED, 0:0
ls "$PRIVATE_WORK_DIR/checkpoints/peg_oracle_pi05_droid/$EXPERIMENT_NAME"   # checkpoints at 500, 1000, ... 2999
```

Next steps:

- Run the checkpoint smoke test (`alpine_checkpoint_inference.slurm`). Look for `inference_passed` and exit code `0:0`.
- Only then queue the matched validation (`alpine_matched_validation.slurm`) to compare the original and fine-tuned models.
- Do not queue more GPU jobs that depend on a checkpoint until the smoke test passes.

### Cancelling or resubmitting

```bash
scancel <jobid>                  # cancel a job with a wrong configuration
export EXPERIMENT_NAME=oracle_run2   # new name before resubmitting a run that wrote a checkpoint dir
```

## 4. Habits that prevent most failures

- Keep the exports in one file (for example `~/pi05_env.sh`) and `source` it before each `sbatch`.
- Always `cd` to the project directory before `sbatch`.
- Use a new `EXPERIMENT_NAME` for every run.
- Never copy the `/path/to/your.sif` placeholder. Verify with `test -f "$CONTAINER_IMAGE"`.
- Check the `.out` file within a minute of the job starting.
- Use `--start` with two dashes (`squeue -j <jobid> --start`). A single dash makes `squeue` read it as `-s tart`.
- Set `scontrol update JobId=<jobid> MailType=BEGIN,END,FAIL MailUser=<email>` on pending jobs so you don't have to poll.
- Don't override `--gres`, `--mem` or `--time` to get a job started sooner without checking the effect. Keep `--mem` within the per-GPU cap, and keep the time long enough for the whole run.
- Slurm logs go to the submit directory, so use full paths after opening a new login shell. Your exports and `cd` are gone in a new shell.
- **Check checkpoint-dependent scripts for the stale default.** Several `alpine_*.slurm` files on Alpine had the checkpoint 99 path hardcoded, so `CHECKPOINT_DIR` was ignored. `alpine_sampling_noise.slurm` has no default and fails if `CHECKPOINT_DIR` is unset. For the others, run `grep -n 'checkpoint=' <script>` and confirm the `${CHECKPOINT_DIR:-…}` form before submitting.
- **Copy a changed script before submitting it.** Several jobs failed on files that existed in the workspace but not on Alpine. Compare `sha256sum` of each script and its imports with the workspace copies.

## 5. Local Codespace runs

The Codespace used for editing is small (2 CPUs, about 7.9 GB of memory, no GPU), and VS Code and its language servers take roughly 4 GB of that, which leaves about 1 GB free.

| Symptom | Cause | Fix |
|---|---|---|
| A data-collection run ends with exit code 143 (`Terminated`) after a few episodes | SIGTERM, most likely from memory pressure. Each collector uses about 680 MB, so two at once, or one plus other work, leave almost nothing free. Not confirmed | Run one collector at a time and avoid heavy commands while it runs. The collectors refuse to reuse an output directory, so delete the unfinished one or pick a new name. The partial manifest is marked `in_progress` or `error`; do not train on it |
| `ModuleNotFoundError: No module named 'numpy'` (or `torch`, `imageio`) from `python3` | The system Python has no packages; the project's are in `.venv` | Use `.venv/bin/python`. `torch` is not installed locally, and `imageio-ffmpeg` was added by hand for video replay |
| A command reports a file missing that was created in the same step | Independent tool calls can run in parallel | Create the file first, then run the command |
| `rsync` prints no files | They were already copied earlier | `find <dir> -type f` shows what is present |
