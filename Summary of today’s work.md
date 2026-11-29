Summary of today’s work
Today’s main focus was preparing Stage D’s residual-policy training pipeline and checking the Alpine fine-tuning job.

What we worked on
Connected the simulated wrist-wrench input, residual adapter and provisional reward to a mock simulation rollout.
Checked force signals in a controlled insertion and kept the wrist wrench separate from the evaluator’s peg/environment contact-force metric.
Defined the four experiment variants: force observation on/off × force-aware reward on/off.
Added reward accounting for action intervals, terminal outcomes and force above the 1 N analysis threshold.
Measured local mock-rollout throughput: approximately 33–34 action steps per wall-clock second across variants. This does not include real pi0.5 inference or PPO training.
Built a small PPO smoke test and connected it first to mock nominal actions, then to the original pi0.5 checkpoint. Both force-off and force-on integration runs completed an update, but all short episodes timed out.
Documented a proposed checkpoint-and-resume contract for a future trainer. Saving and resuming are not implemented yet.


Problems and fixes
Problem	What we did
Sensor initialization changed the live simulation state	Used a copied MuJoCo data object during sensor setup; zero-residual regression tests then matched the nominal-only rollout.
Nominal gripper release can occur without a residual action	Agreed to attach a later release penalty to the preceding action. An initial release is reported as a zero-action failure and supplies no PPO sample.
Invalid sensor or inference states could otherwise enter training data	The smoke collector now aborts on invalid rollouts rather than updating from them; tests cover sensor faults and invalid episodes.
Force-on and force-off inputs needed to remain distinct	Added separate observation encoding and tests confirming force-off policies receive no wrench values.
The force penalty’s behavior needed checking	Tested its accounting through the collector with injected force samples. A separate force-stop diagnostic showed that the integral penalty can be small for a brief high-force spike; the reward weights are not yet validated.
Mock timings do not represent real model cost	Measured the original pi0.5 separately and ran a small combined integration test. These measurements still exclude a full PPO training workload.
The latest focused regression run passed 113 tests.


he latest focused regression run passed 113 tests.

Still unresolved
Alpine job 35998562 completed and finalized checkpoint 99; restore, inference and trained-policy evaluation remain unverified.
The PPO code is a smoke test, not a resumable multi-update trainer, and no residual policy has demonstrated insertion learning.
Training budgets, checkpoint cadence, evaluation procedure and reward adequacy still need validation.
The detailed methods and limitations are recorded in methods.md.


---------------
nov 24 


The 100-step fine-tuning smoke test passed: pi0.5 trained on the simulated demonstrations, and the job successfully saved checkpoint 99.

It verified the training and saving pipeline—not whether the checkpoint loads, performs insertion, or has learned a useful policy.


------------

I’d work on Stage D’s reward design while waiting. The existing diagnostic found a brief 52 N simulated force spike produced only a small force penalty, so the current reward may not distinguish undesirable contact strongly enough.

Review pilot reward diagnostics and decide what behavior the reward should encourage. We can analyze it without the fine-tuned checkpoint or another GPU job.

----
’ll update the Stage C record with the confirmed Alpine result and prepare the next checkpoint-validation steps, without treating the smoke test as evidence of policy performance.

----------------------

. **Analyze the 0/5 baseline failures** to see where the peg dropped or release was requested.

The four drops occurred with the last executed gripper command still closed. The drop check can trigger from peg movement relative to the hand or sustained loss of finger contact; the report doesn’t identify which happened. Final lateral errors are far above the 0.08 mm criterion, but do not reveal the full trajectory.

For seed 102, the policy requested release while the peg tip was still about 10 mm above the entrance; the rollout stopped before executing the release.

Next: record full trajectories or video during matched evaluation to distinguish grasp loss from motion away from the hole. These five trials alone cannot establish the causes.


We’re trying to get pi0.5 to control the simulated robot and insert the peg. This is Stage C.

The original pi0.5 model failed all five trials: four times the peg was dropped, and once the model asked to release it early.
You trained a new version for 100 steps. Training finished and saved a checkpoint, but we haven’t tested that checkpoint yet.
We’re waiting for GPUs so we can load the new checkpoint and see what it does.
The failure analysis was just to understand the original model before comparing it with the new one. We haven’t started Stage D training.

t was fine-tuned on 20 simulated peg-insertion demonstrations: 1,641 frames showing camera images, robot joint positions, gripper state, and the actions taken.

A scripted teacher generated those demonstrations using simulator information about the peg and hole. They were not human demonstrations or real-robot data.

Yes. The recorded results show 20/20 training demonstrations succeeded in simulation. Another 5 validation and 5 test demonstrations also succeeded.

The simulator checked that the peg:

Reached 20–25 mm depth, aligned within 0.08 mm and 0.2°.
Remained properly seated for 0.1 seconds.
Did not exceed the 5 N force-stop threshold.
For the 20 training trials, the highest recorded contact force was 0.90 N. The saved action labels were also checked against the commands executed.

These results validate the scripted teacher, which had access to exact simulator geometry. They do not show that pi0.5 learned to perform the task from camera images.

why do i need to do failure analysis

3:05 PM
You don’t need to do it before testing the new checkpoint. I suggested it as optional work while waiting for GPUs.

Its purpose is to explain why a model fails, so we know what to improve. The priority is still to load the new checkpoint and evaluate whether it succeeds.

------
worki ng on validating stage c 
I inspected four demonstrations at the start, middle and end: camera comparison.

Views: The peg and green fixture are visible, but the hole is small and partly obscured. We can’t tell whether the images reveal the required 0.08 mm alignment.
Motion: Across all 20 training trials, recorded joint movements between frames were small. All gripper labels stayed closed; there are no recovery demonstrations.
Limitation: The teacher used exact simulator geometry and replanned every action; pi0.5 does not receive that geometry and currently executes eight actions per query.
Conclusion: The demonstrations succeeded in simulation, but this inspection cannot establish that they’re sufficient for pi0.5 to learn insertion. Testing checkpoint 99 remains the next step.


There are two separate issues:

Teacher sees more than pi0.5. Improve camera views and collect varied demonstrations, including corrections from misaligned positions. The teacher can still use simulator geometry to generate actions, but pi0.5 learns only from its available images and state.

pi0.5 replans less often. Compare evaluation with one action per query versus eight, using the same checkpoint and validation fixtures. One-action replanning could improve responsiveness, but requires more inference and may be too slow for real time. The current evaluation CLI would need an option added to make this comparison.

First, test checkpoint 99 as it stands; then these experiments can reveal which change helps.

Yes. While waiting, we can inspect the camera views and prepare the one-versus-eight-action comparison. But we can’t measure its effect on checkpoint 99 until the GPU job starts and the checkpoint loads.

I’ll add a way to select the action horizon for validation, keeping eight as the default, and document a fair comparison. I’ll also use the camera inspection already completed to identify what it can validate.


The evaluator now accepts a horizon while preserving its existing default. I’m checking the CLI wiring and the existing action-chunk behavior with simulation tests.

Prepared the comparison in evaluate_pi05.py: it now accepts --open-loop-horizon 1 or 8. Instructions are in the README.

The camera inspection remains inconclusive about fine alignment. Tests: 27 passed, 1 skipped. The comparison itself still needs the checkpoint and GPU; these workspace changes are not yet on Alpine.


A useful next task is to prepare a video of the successful scripted teacher insertion. That would let you see what the training demonstrations actually show, without waiting for GPUs.

It would demonstrate the teacher—not the fine-tuned pi0.5 policy.

------------------what changes have been made

3:29 PM
We made three Stage C changes:

Added an option to compare one versus eight actions per pi0.5 query.
Added optional trajectory recording for diagnosing drops and movement.
Added full simulator states to those recordings for later replay.
We also updated the documentation and created a teacher demonstration video.

These changes are in this workspace, not yet on Alpine. No new pi0.5 evaluation has run.



We’re preparing Alpine to test the saved pi0.5 checkpoint.

So far:

The updated evaluation script and fixture manifest were copied to Alpine.
Alpine’s simulator version is too old for this project, so we need a separate evaluation environment.
The GPU job was cancelled before it started; no checkpoint test is running.
The proposed CPU session is just to set up that environment. Afterward, we’d request GPUs to load and evaluate the checkpoint.
It means creating a separate folder of Python packages for running the simulation and evaluation.

Your existing training environment stays unchanged. The new folder will have the newer MuJoCo version the project needs, plus the packages to connect to pi0.5. Both environments can use the same saved checkpoint.


It’s for running and measuring the simulated robot, not just visualization. MuJoCo calculates the robot’s movement, peg contact and insertion outcome; it can also render camera images or video.

Training used previously saved demonstrations, so it didn’t need to run that simulation.


The new client can import its packages, load the scene and restore a saved state. I’ll write a short access guide distinguishing it from the training environment, then stage that guide on Alpine.


------------------

It’s a request for an interactive compute session: one node with two 80 GB GPUs and 150 GB of system memory, for up to one hour.

Once allocated, we’ll use it to load checkpoint 99 and test one pi0.5 inference. It isn’t training or evaluating anything while queued.


squeue -j 36286439,36286109 --start

------

Prepared the replay-to-video tool and Alpine instructions. The new files have not yet been transferred to Alpine.

Tests passed: 27 passed, 1 skipped. Video encoding was tested with mock camera images; actual rendering remains unverified because EGL is unavailable here. You’ll need a recorded evaluation before making a policy video.



-------------------
11/24/26 6:13



Completed the GPU-independent action-scaling audit.

All 2,466 actions across 30 episodes matched their exported values exactly. The largest commanded-target reconstruction error was 1.18e-7 rad.
OpenPI applies checkpoint quantile normalization separately from the 0.2 rad-per-command DROID mapping. Every gripper label is 1.0, slightly above the checkpoint’s 0.9998 upper quantile; the transform does not clip it.
Added regression checks for incorrect units, signs and joint order in test_export_oracle_to_lerobot.py. 9 tests passed.
Recorded the findings in README.md.
The pinned OpenPI loader and checkpoint 99’s actual normalization asset were not available here. The remaining check is to compare checkpoint 99’s asset hash on Alpine; this audit does not establish policy performance.


We checked whether the examples used to train the model tell it to move the robot correctly.

Why
The scripted teacher produces movements in the simulator, but those movements have to be written in the action format pi0.5 expects. If the conversion used the wrong scale, flipped a direction, or mixed up joints, the model could learn the wrong movements—even though the demonstrations looked successful.

What I checked
Movement scale: A DROID action of 0.01 corresponds to a commanded joint movement of 0.002 radians. I checked that the recorded actions match the joint targets actually commanded in the simulator.
Saved training data: I compared the actions and robot-state values in the original demonstrations with the converted files used for training. They matched across all 30 demonstrations.
Model normalization: OpenPI applies another numerical conversion before the model sees the data. I checked the demonstration values against the published pi0.5-DROID normalization statistics.

How it was tested
I ran checks over all 2,466 recorded examples, and added tests that deliberately use the wrong scale, reverse a direction, or swap two joints. The checks rejected those incorrect examples. The test run passed 9 tests.

What this means
The audit found no action-conversion mismatch in the saved demonstrations. It does not show whether checkpoint 99 learned insertion—that still requires the GPU evaluation. I also couldn’t verify the normalization file inside checkpoint 99 itself from this workspace.

---------------

to do 
Check checkpoint 99’s files, including its normalization file, without loading the model. This can catch missing or mismatched files before GPU time is allocated.
Transfer the prepared evaluation and video tools to Alpine. The work summary says the newest video files haven’t been transferred yet.
Prepare the test commands so that, once GPUs are available, you can load the checkpoint, try one inference, and then evaluate it against the same five fixtures as the original model.

---
Preparation is complete:

Checkpoint 99’s normalization file matches the original model’s statistics. Its parameter directory is 12 GB; restoring it is still unverified.
All four transferred files match their workspace copies.
Job 36286439 is already the checkpoint inference test, so there’s no need to submit another one.
When job 36286439 finishes
On Alpine, check its result:

Proceed only if the job completed with exit code 0:0 and the log contains inference_passed.

Then submit matched vThis tests the original and fine-tuned models on the same five validation fixtures, with three repeats each. It uses a new GPU allocation:



squeue -j 36286439 --start





export PRIVATE_WORK_DIR="/scratch/alpine/$USER/pi05-private"
export CONTAINER_IMAGE="$PRIVATE_WORK_DIR/containers/python311-bookworm.sif"
export CHECKPOINT_SMOKE_PASSED=yes

cd "$PRIVATE_WORK_DIR/project"
sbatch --account=ucb-general alpine_matched_validation.slurm




oth required metadata files are present, and the original checkpoint has 12 GB of parameter data. That satisfies the matched job’s basic file checks, though the model still needs to be restored to confirm it works.

The next major step remains waiting for job 36286439 to run its checkpoint inference test.

6:26 PM
4s
•

---------------

# Update 11/29/26: checkpoint 99 inference test passed

## What failed
Job 36286439 (the checkpoint inference test above) did not pass. It ran on 11/25, failed (exit code 1:0) after 10 seconds, and had left the queue, so `squeue` reported "Invalid job id". `sacct` showed the FAILED state.

The log was in the submission directory (`/scratch/alpine/amhe1346/pi05-private/project/slurm-36286439.out`), not the home directory. It said: `PRIVATE_WORK_DIR: Set PRIVATE_WORK_DIR to an existing private absolute directory`.

Root cause: the script requires `PRIVATE_WORK_DIR` and `CONTAINER_IMAGE` to be exported when `sbatch` is run. They were not set, so the script exited at its first check before any model code ran.

## What was done to fix it
1. Exported `PRIVATE_WORK_DIR=/scratch/alpine/amhe1346/pi05-private`.
2. Confirmed the checkpoint 99 metadata, the openpi venv and the evaluation venv exist.
3. Found the script is in the project root (`alpine_checkpoint_inference.slurm`), not under `mujoco_force_control/`.
4. A submission (job 36597583) was made with `CONTAINER_IMAGE` still set to a placeholder path. It was cancelled before running.
5. Found the real image from the bash history: `$PRIVATE_WORK_DIR/containers/python311-bookworm.sif`.
6. Exported `CONTAINER_IMAGE` with that path and resubmitted as **job 36597586**.

## Result
Job 36597586 log:
- `Captured simulation observation; no robot actions executed.`
- `JAX GPU devices: [CudaDevice(id=0), CudaDevice(id=1)]`
- `{"status": "inference_passed", ... "action_shape": [16, 8], "actuated": false}`

Checkpoint 99 restores and produces finite (16, 8) actions from a simulated observation on two A100s. This was inference only; nothing was actuated. It does not show that the checkpoint learned insertion. That needs the matched validation.

Confirmed: `sacct -j 36597586` shows COMPLETED, exit code 0:0, elapsed 00:04:02.

Lesson: export `PRIVATE_WORK_DIR` and `CONTAINER_IMAGE` in the same shell before every `sbatch`, and `echo` both first. A new login session loses them.

## Next steps
1. Done: job 36597586 finished COMPLETED with exit code 0:0. The smoke-test condition for the matched job is met.
2. Make sure the matched-validation files are on Alpine. From the local repo root, run the two `rsync --ignore-existing` commands in `mujoco_force_control/ALPINE_EVALUATION_ENV.md` (`alpine_matched_validation.slurm` and the staged `run_openpi_local_server.matched.py`). The listing of the project directory already shows both files, so this may be done. If a staged file exists but differs, inspect the differences before overwriting.
3. Check the original pi0.5-DROID checkpoint is cached in `$PRIVATE_WORK_DIR/model-cache`. The matched job needs it, along with both complete checkpoints.
4. Submit the matched validation from Alpine, with the real variables set:
   ```
   export PRIVATE_WORK_DIR="/scratch/alpine/$USER/pi05-private"
   export CONTAINER_IMAGE="$PRIVATE_WORK_DIR/containers/python311-bookworm.sif"
   export CHECKPOINT_SMOKE_PASSED=yes
   cd "$PRIVATE_WORK_DIR/project"
   sbatch --export=ALL --account=ucb-general alpine_matched_validation.slurm
   ```
   The first matched-validation submission (job 36597773) failed after 5 seconds with `PRIVATE_WORK_DIR: Set PRIVATE_WORK_DIR...` because `--export=ALL` was left off. On Alpine the exported variables only reach the job with that flag. Always include it.
   It compares the original and fine-tuned models on the same five validation fixtures, three repeats each, on two A100s with a 2 hour provisional time limit. Its runtime, memory, rendering and server communication have not yet been verified.
5. Record the job ID and monitor with `squeue -j JOBID`, `sacct -j JOBID --format=JobID,State,Start,End,ExitCode` and `slurm-JOBID.out`. Results go in `results/matched-validation-JOBID/`. Both reports must be complete; do not treat partial results from a failed or timed-out job as a comparison.
6. Transfer `compare_pi05_reports.py` to Alpine (`rsync --ignore-existing`), then run it on the two completed reports and inspect per-seed outcomes, force and timing.
7. Decide from the comparison whether checkpoint 99 improves on the original model. If not, review the oracle demonstrations and fine-tuning setup before further training. This is simulation, not a safety test.



Where things stand
The goal: find out whether your fine-tuned pi0.5 model (checkpoint 99, trained on peg-in-hole insertion demos) does better than the original pi0.5-DROID model, in simulation.

Done so far today:

Checkpoint test, passed. Job 36597586 loaded checkpoint 99 and got a valid action from it. It confirmed that the fine-tuned model loads and runs. It did not test whether it's any good.
Matched validation, submitted and running. Job 36597801 is what's running on Alpine now.
What job 36597801 is doing right now:

It started a server for the original model, which is loading its 12 GB of weights onto the GPUs. The log's last line, Starting original server, is this step.
Next, a simulated peg-in-hole environment will connect to that server. The robot is simulated and nothing physical moves. It will run 5 validation scenarios × 3 repeats, recording success, force and timing.
Then it repeats the whole thing for the fine-tuned model on the same 5 scenarios.
It saves two reports to results/matched-validation-36597801/.
Why it matters: because both models face the same scenarios, the two reports can be compared directly. That is the first evidence of whether the fine-tuning helped.

What you do now: wait. It can take up to 2 hours. Check occasionally with:


After it finishes: copy compare_pi05_reports.py to Alpine, run it on the two reports, and read the comparison. Summary of today's work.md has the full steps.

The original model's server loaded and the evaluator connected to it. That was the untested server/client step, and it worked. The log confirms the server is the expected one:

Config and checkpoint: pi05_droid and gs://openpi-assets/checkpoints/pi05_droid
openpi revision: 215abfb2…, matching your earlier runs
Action horizon: 15
The job is now running episodes for the original model. Each episode prints its result, so lines like per-seed outcomes should start appearing.

(The tail -f and ls lines in your paste came from typing those commands into the running tail -f session. They're harmless, but Ctrl+C first next time.)

Keep watching:





----
The core path
Finish Stage C (running now). When job 36597801 completes, run compare_pi05_reports.py on the original and fine-tuned reports. That gives you your first real result: whether fine-tuning on 20 scripted demos beats the original model, which failed all 5 trials earlier.
Understand failures. The summary says the 5 earlier trials can't tell you why the peg dropped, so replay with videos or trajectories (replay_pi05_video.py and the saved trajectories are there for this).
Decide based on the result:
Fine-tuned model is better: run it on the test split (5 test demos exist) to confirm. Then you have a clean Stage C result.
No better: change the data or training before spending more GPU time. Options are more demos, more than 100 training steps, or a different recipe. The summary shows 100 steps was only a smoke run.
Stage D (residual policy, not started). This is the force-based correction layer on top of pi0.5. The pipeline pieces exist (adapter, wrench input, probes, PPO smoke test), but there's no trained policy. The summary notes the reward may not penalize a brief 52 N force spike enough, so fix that first.
Write up. PAPER_TASK_ORIENTED.md and PAPER.md are older drafts. The task-oriented one is still about ball-in-cup, so it needs rewriting around peg-in-hole and your actual results.


The matched validation finished, and neither model succeeded:

Success	Dropped peg	Force limit	Release requested	Timeout
Original	0/15	9	1	2	3
Fine-tuned (checkpoint 99)	0/15	9	3	3	0
What this shows:

No improvement from fine-tuning. Both models score 0/15, so the fine-tuning didn't produce a policy that inserts the peg. The result is clearly negative, though with 15 trials each, small differences are noise.
The main failure is unchanged. 9 of 15 trials dropped the peg for both models. The fine-tuned model also hit the force limit more often (3 vs 1) and never timed out, which suggests it acts more decisively but not more accurately.
This is a valid finding. The summary calls the 100-step run a smoke test. Stopping at 100 steps on 20 scripted demos was never likely to be enough, so don't treat this as "VLA fine-tuning doesn't work."
Check the job finished cleanly:

---

# Matched validation result (job 36597801)

Job 36597773 failed after 5 seconds because `--export=ALL` was missing (see above). Job 36597801 was submitted with it and finished COMPLETED, exit code 0:0, elapsed 00:06:18. Both reports are complete. Reports are in `results/matched-validation-36597801/`.

Setup: original pi0.5-DROID vs fine-tuned checkpoint 99, same 5 validation fixtures, 3 repeats each (15 trials per model), simulation only.

| | Success | dropped_peg | force_limit | release_requested | timeout |
|---|---|---|---|---|---|
| Original | 0/15 | 9 | 1 | 2 | 3 |
| Fine-tuned (checkpoint 99) | 0/15 | 9 | 3 | 3 | 0 |

Interpretation: fine-tuning for 100 steps on 20 scripted demos did not improve insertion; neither model succeeded. The dominant failure (dropped peg, 9/15) is unchanged. Differences in the other outcomes are small counts and may be noise. This was a smoke-scale training run, so it is not evidence that VLA fine-tuning cannot work.

## Next steps
1. Find out why the peg is dropped: replay saved trajectories/videos (`replay_pi05_video.py`) to separate grasp loss from motion away from the hole or an early gripper release.
2. Check whether the fine-tuned model reproduces its own training demonstrations. If not, the problem is training length or setup; if so, it is generalization from 20 demos.
3. Retrain with more steps and more demos (for example 1,000+ steps, 100+ demos), then rerun matched validation with this 0/15 vs 0/15 result as the baseline.
4. Compare forces and inference timing in the two reports (`compare_pi05_reports.py`).
5. Stage D (residual policy) is not started; fix the reward's weak penalty for brief force spikes first.
6. Rewrite the paper draft around peg-in-hole and these results.

---

# Failure diagnosis (11/29/26)

## Why the peg drops: findings so far

**Replay videos** (`replay_pi05_video.py`, MuJoCo 3.14.0 in `mujoco_force_control/.venv`; demo videos from the new `render_demo_video.py`). The fine-tuned seed 102 trial ends at about 1.4 s with the peg tilting and slipping in the gripper while the hand is still above the hole. The teacher demo moves slowly and steadily over about 5.5 s. These come from a few frames per video, not full review.

**Action size** (teacher actions vs. the models' predicted actions in the matched run). The teacher's largest normalized joint velocity is about 0.011. The models predicted a median of 0.25 (original) and 0.11 (fine-tuned). The evaluator clipped executed actions to 0.033 per joint on 92% and 96% of steps, about 3 times the teacher's fastest step.

**Speed-cap run, job 36598585** (cap 0.035 rad/s, about the teacher's pace; same seeds, repeats and horizon; `alpine_speedcap_validation.slurm`, `evaluate_pi05.py --max-joint-speed-rad-s`). Results in `results/speedcap-validation-36598585/`.

| | Success | dropped_peg | force_limit | release_requested | timeout |
|---|---|---|---|---|---|
| Original, cap 0.1 | 0/15 | 9 | 1 | 2 | 3 |
| Original, cap 0.035 | 0/15 | 3 | 9 | 3 | 0 |
| Fine-tuned, cap 0.1 | 0/15 | 9 | 3 | 3 | 0 |
| Fine-tuned, cap 0.035 | 0/15 | 8 | 5 | 1 | 1 |

Slowing the arm reduced drops for the original but converted them into force-limit failures. The fine-tuned model still dropped the peg (9 to 8), so speed alone does not explain its failures.

**Per-frame comparison with the teacher, job 36598696** (`alpine_teacher_compare.slurm`, `compare_checkpoint_to_teacher.py`; no simulation, no actions executed; results in `results/teacher-comparison-36598696/`). Medians; train / validation / test.

| | Original | Fine-tuned (checkpoint 99) |
|---|---|---|
| Direction similarity, chunk | -0.30 / -0.31 / -0.13 | 0.76 / 0.78 / 0.77 |
| Joint error (zero-prediction baseline 0.003) | 0.105 / 0.103 / 0.101 | 0.038 / 0.037 / 0.039 |
| Speed ratio, predicted / teacher | 31 / 32 / 33 | 13 / 13 / 14 |
| Steps above evaluator cap | 93% | 99% |
| Gripper mean (teacher 1.0) | 0.94 | 0.915 |

## Conclusions
- Fine-tuning moved the model's direction of motion toward the teacher's (negative similarity for the original, about 0.77 after fine-tuning), and the held-out numbers match the training ones, so this is not memorization of the 20 demos.
- Scale is still wrong: the fine-tuned model moves about 13 times faster than the teacher and its error is about 12 times the zero-prediction baseline. This looks like underfitting from the 100-step smoke run, not a generalization gap.
- Per-joint clipping at 0.035 saturates almost every joint (99% of steps are above the cap), which likely distorts the motion direction. This explains why the lower cap did not help the fine-tuned model. It is an inference, not tested.
- The gripper command is about 0.915 instead of 1.0 and is almost never predicted open. This does not affect the grip: see "Gripper review" below.

## Next steps
1. Train longer (1,000+ steps) on the same 20 demos, then rerun `alpine_teacher_compare.slurm`. Target: joint error near 0.003 and speed ratio near 1.
2. Optional cheap test: limit speed by scaling the whole action vector (keeps direction) instead of clipping each joint; rerun the speed-cap validation.
3. If held-out numbers fall behind training numbers after longer training, add demonstrations.
4. Rerun matched validation on the new checkpoint; keep the 0/15 vs 0/15 tables above as the baseline.
5. Gripper command review: done, see "Gripper review" below.

## Operational notes
- Submit Alpine jobs with `sbatch --export=ALL --account=ucb-general ...`; without `--export=ALL` the exported variables do not reach the job.
- The demo `.npz` files (45 MB) had to be copied to Alpine for the teacher comparison; the matched evaluation needed only the manifest.
- New files: `render_demo_video.py`, `alpine_speedcap_validation.slurm`, `alpine_teacher_compare.slurm`, `compare_checkpoint_to_teacher.py`; `evaluate_pi05.py` gained `--max-joint-speed-rad-s` (default 0.1, unchanged behavior).

---

# Next experiments in flight (11/29/26)

## Speed-scale validation (job 36599852, pending)
Limits speed by scaling the whole action vector to at most 0.035 rad/s, keeping its direction, instead of clipping each joint. New: `speed_limit_mode` in `integrations/rollout.py` (default `clip`, unchanged), `--speed-limit-mode` in `evaluate_pi05.py`, `alpine_speedscale_validation.slurm`. The earlier attempt (job 36599246, node c3gpu-a9-u35-1) failed because the original server wrote no output for 10 minutes; the retry excludes that node. To compare with: original 3 dropped / 9 force_limit and fine-tuned 8 dropped / 5 force_limit at the per-joint clip, both 0/15. The matched-validation tests were fixed to pin the evaluator they stage (they had pinned the old file hash).

## Longer fine-tuning (job 36600048, pending)
Why: the 100-step smoke run saw only 200 samples (batch 2), about 12% of one pass over the 1,641 training frames, and the pinned OpenPI schedule warms up over 1,000 steps, so the learning rate never exceeded about 10% of its peak (2.5e-5). This matches the per-frame comparison: right direction, wrong scale.

Setup: `alpine_pi05_train.slurm`, 3,000 steps, batch 4, 2 GPUs, 150 GB RAM, checkpoint every 500 steps, pinned 1,000-step warmup (unchanged recipe), experiment name `oracle-3000step-b4-20261129`, final checkpoint `checkpoints/peg_oracle_pi05_droid/oracle-3000step-b4-20261129/2999`. `run_oracle_finetune.py` gained `--save-interval` (default 50). Time limit lowered from 12 h to 5 h with `scontrol update`.

Timing evidence from the smoke runs: job 35997090 (1 GPU, 64 GB) ended OUT_OF_MEMORY after 27 min; job 35998562 (2 GPUs, 150 GB) completed in 20 min 40 s, of which about 16 min was startup. Steady speed was about 1 s per step at batch 2, and each checkpoint save added about 30 s. Host RAM peaked at about 105 GiB. Estimate for the new run: about 1.5 to 2.5 hours (not measured at batch 4). If it ends OUT_OF_MEMORY, resubmit with `--mem=200G`; if GPU memory runs out, resubmit with `BATCH_SIZE=2`.

Both jobs were waiting on `QOSGrpGRES` (the GPU quota). At 21:22 UTC both still pending with the same estimated start, 2026-11-30T00:47 cluster time (about 10 hours away); the estimate assumes running jobs use their full time limits, so the real start may be earlier.

## After training
1. Make the checkpoint path a setting in `alpine_teacher_compare.slurm` and `alpine_matched_validation.slurm` (both hardcode the old `oracle-smoke-2gpu-...-135446/99`).
2. Run the teacher comparison on the new checkpoint first. Target: joint error near 0.003 and speed ratio near 1 on the training frames.
3. Then run matched validation on the new checkpoint and compare with the 0/15 baselines.

Update: the evaluation scripts (`alpine_checkpoint_inference.slurm`, `alpine_matched_validation.slurm`, `alpine_speedcap_validation.slurm`, `alpine_speedscale_validation.slurm`, `alpine_teacher_compare.slurm`) now read the checkpoint from `CHECKPOINT_DIR` (default unchanged: checkpoint 99). It must be an absolute path inside `PRIVATE_WORK_DIR`. Copy the updated scripts to Alpine with plain `rsync` (not `--ignore-existing`). For the new run: `export CHECKPOINT_DIR="$PRIVATE_WORK_DIR/checkpoints/peg_oracle_pi05_droid/oracle-3000step-b4-20261129/2999"`.

---

# Where the failures end: trial geometry (11/29/26)

Tool: `summarize_trial_geometry.py` (median end-of-trial geometry by outcome, from the recorded trajectories; `--trials` prints each trial). Run on `matched-validation-36597801` (cap 0.1 rad/s) and `speedcap-validation-36598585` (cap 0.035 rad/s).

Reference points: the peg starts within 0.1 mm of the hole axis and 0.1 degrees of upright, about 13 mm above the hole entrance. The teacher ends at a median lateral error of 0.03 mm (max 0.04 mm), tilt 0.05 degrees, and about 20 mm into the hole.

Force-limit trials (the peg reaches the entrance and presses the fixture up to the 5 N limit), medians:

| Run | n | Lateral error | Tilt | Peg slip in hand |
|---|---|---|---|---|
| Original, cap 0.1 | 1 | 12.9 mm | 5.7 deg | 4.9 mm |
| Original, cap 0.035 | 9 | 14.1 mm | 6.8 deg | 4.6 mm |
| Fine-tuned, cap 0.1 | 3 | 12.2 mm | 8.5 deg | 11.1 mm |
| Fine-tuned, cap 0.035 | 5 | 14.6 mm | 6.8 deg | 4.1 mm |

## Findings
- Every force-limit group ends 12 to 15 mm off sideways and tilted 6 to 8 degrees, whatever the model or speed cap, although the peg starts aligned. The policy's own motion during the roughly 13 mm descent creates the offset.
- Slowing the arm reduced the grasp loss (the original's dropped pegs fell from 9 to 3; the fine-tuned model's slip in force-limit trials fell from 11.1 to 4.1 mm) but not the lateral error. Speed explains the slipping peg; it does not explain the lateral error.
- The most likely cause of the lateral error is direction accuracy (direction similarity about 0.77 after fine-tuning). This is a lead, not proven. The speed-scale run (job 36599852) keeps the direction and helps separate the two.
- In dropped-peg trials the geometry describes where the peg fell (tilt 85 to 96 degrees, slip near 20 mm), not the approach.
- Groups are small (1 to 9 trials).

Success test for the longer-trained checkpoint: lateral error at the entrance falling from about 14 mm toward the teacher's 0.03 mm.

---

# Where the fine-tuned model's actions go wrong (11/29/26)

Source: saved predictions from `results/teacher-comparison-36598696/` (fine-tuned checkpoint 99, one stochastic sample per recorded frame) and the DROID normalization statistics (`norm_stats.json` from the pretrained model's assets). Per-frame comparison with the teacher's next 15 actions.

## Findings
- The teacher's actions are tiny and use only three joints. Per-joint std is at most 0.004, against DROID's 0.15 to 0.31 (about 100 to 1000 times smaller). Joints 1, 3, 5 and 7 are exactly zero; only joints 2, 4 and 6 move (a straight descent). In OpenPI's quantile-normalized units the teacher's values are about 0.001 to 0.07 on a scale of roughly -1 to 1.
- The model learned the pattern but not the size. Mean action on the training frames:

| Joint | Teacher | Fine-tuned | Ratio |
|---|---|---|---|
| 2 | -0.004 | -0.017 | 4x |
| 4 | -0.008 | -0.070 | 9x |
| 6 | +0.009 | +0.084 | 9x |
| 7 | 0.000 | -0.039 | spurious |
| 5 | 0.000 | -0.011 | spurious |

  Signs on joints 2, 4 and 6 match the teacher, the amplitude is 4 to 9 times too large, and joints 5 and 7 move although the teacher never moves them (joint 7 prediction std about 0.04).
- Most of the error is a constant offset plus noise. The constant offset is about 70% of the squared error on joints 4 and 6 and about 45% on joint 7. Frame-to-frame change in the first predicted action: teacher 0.0001, fine-tuned 0.038, original 0.143. Fine-tuning cut the jitter about 4 times, but the output is still mostly noise around a biased mean.
- It is underfitting, not overfitting. Training, validation and test frames give nearly identical errors, and the error is flat across all 15 chunk steps and across the episode (MAE 0.036 to 0.041).
- This is consistent with the 12 to 15 mm lateral error and 6 to 8 degree tilt measured at the hole entrance: extra rotation on joints 5 and 7 and oversized motion on joints 4 and 6 tilt the hand and shift the peg. This is a likely link, not a tested cause.

## What to expect from the queued jobs
- Speed-scale (job 36599852): it scales the whole action so its largest component is 0.0117 (about 10 times down). By arithmetic this brings joints 4 and 6 to about -0.007 and +0.008, close to the teacher's -0.008 and +0.009. The spurious motion on joints 5 and 7 shrinks but does not vanish. This is an expectation from arithmetic, not a result.
- Longer training (job 36600048): needs to remove the offsets and the noise. Whether 3,000 steps suffice is unknown, since the targets are very close to zero in normalized units. If joints 5 and 7 still show large offsets in the new teacher comparison, consider changing the data so the actions use a more natural scale (for example a faster scripted teacher), not before seeing the result.

Tools and data: `summarize_trial_geometry.py`, `compare_checkpoint_to_teacher.py`; local copies in `results/teacher-comparison-36598696/` and `results/norm_stats/norm_stats.json`.

---

# Gripper review (11/29/26)

Code read: `integrations/pi05_droid.py` (`preview_actions`) and `integrations/rollout.py`; `envs/peg_in_hole.py`.

- The model's gripper output is only compared with 0.5 (above means closed). Its value is never used as a grip strength.
- The policy does not drive the fingers at all. The environment sets the gripper actuator command to 0 at reset and the rollout never changes it, so the grip is constant and independent of the model. The fine-tuned model's 0.915 against the teacher's 1.0 therefore has no effect on the grip. This corrects an earlier suspicion that a weaker command might loosen the grip. The peg slips because arm motion acts on a fixed grip, not because of the gripper channel.
- The only effect of the gripper output is the stop rule: the first executed action (of up to 8 per query) whose gripper value is 0.5 or below ends the trial as `release_requested`. The simulated gripper never opens, so this is an abort rule, not a physical release.
- Frequency: on the demonstration frames, an open prediction is rare (fine-tuned 0.2 to 0.6% of 8-step chunks; original 1.0 to 1.8%). With 8 to 14 queries per trial that predicts well under one release stop in 15 trials from that alone, but 1 to 3 of 15 were observed in each run (original 2 and 3; fine-tuned 3 and 1). So release requests mostly come from states the model has not seen (after the peg has drifted), not from random noise on familiar frames. This is an inference from rates on demonstration frames.
- Impact: this is a minor failure channel (1 to 3 of 15 trials per run), and it is a legitimate policy output in sim. No change to the rollout is proposed. The paper's methods now describe it.

---

# Teacher feasibility sweep: wider fixture variation (11/29/26)

Question: can the existing scripted teacher still insert the peg if the demonstrations vary more? Method: a throwaway script (not kept in the repo) ran the same teacher loop as `collect_scripted_teacher.py` (no changes to the teacher or collector) on a grid of fixture lateral offset and tilt ranges, 2 seeds per cell, 18 trials plus a default-range check that reproduced the known numbers (depth 20.3 mm, lateral 0.02 mm, tilt 0.05 degrees, 0.7 N). About 25 s per successful trial.

| Lateral range | Tilt ±0.03 deg | Tilt ±0.5 deg | Tilt ±2 deg |
|---|---|---|---|
| ±0.5 mm | 2/2 success | 1 success, 1 dropped peg | 2 timeouts |
| ±2 mm | 2/2 success | 1 success, 1 dropped peg | 2 timeouts |
| ±5 mm | 2/2 success | 2 dropped pegs | 2 timeouts |

Initial peg offsets actually reached 0.3 to 4.5 mm in these trials.

## Findings
- Lateral variation alone is feasible with the teacher unchanged. At tilt ±0.03 degrees, all 6 trials from ±0.5 to ±5 mm succeeded with the same end accuracy as the default (lateral 0.02 to 0.03 mm, peak force 0.4 to 0.7 N).
- Tilt is where the teacher fails: 3 of 6 trials succeeded at ±0.5 degrees and 0 of 6 at ±2 degrees. This is consistent with the code, which holds the hand's starting orientation and does not read the fixture's tilt. The cause was not examined in the trajectories, and each cell has only 2 trials.
- Wider lateral variation does not change the action scale. The largest normalized joint speed stays at about 0.011 and the episode length barely changes (5.4 s to 5.6 s), because the lateral correction is small next to the 5 mm/s descent. Demonstrations with larger lateral offsets would add variety and corrective motion, but would not fix the "tiny actions" scale issue.

## Consequences for the plan (E9)
- A lateral-only variation dataset needs no code change: `collect_scripted_teacher.py --lateral-range-mm 2` (or up to 5) with the tilt range left at 0.03, into a new output folder.
- Tilt variation needs a teacher that aligns the hand to the fixture's axis. The collector aborts on the first failed teacher trial, so it cannot be used with tilt ranges where the teacher fails. A finer sweep (for example 0.1 to 0.3 degrees) would find the current limit.
- Keep the existing validation and test seeds and their narrow ranges as the comparison set; add a wider evaluation set for generalization.