# Fine-Tuning a Vision-Language-Action Model for Simulated Peg-in-Hole Insertion: Baselines, Failure Diagnosis, and Planned Experiments

*Working draft, 11/29/26. Simulation only. Sections marked **[PENDING]** depend on experiments that have been submitted but have not finished. No number in this draft comes from a real robot.*

## Abstract

We study whether a pretrained vision-language-action (VLA) model, π₀.₅-DROID, can be adapted to a precision insertion task in MuJoCo: inserting an 8 mm peg, already grasped by a Franka Panda, into an 8.16 mm hole with a success tolerance of 0.08 mm lateral offset and 0.2° tilt. We build a simulated benchmark with three classical controllers (position, hybrid position/force, and Cartesian impedance), a scripted oracle teacher that produces demonstrations from privileged simulator state, and a matched evaluation protocol that runs the original and fine-tuned models on identical fixtures.

The classical controllers solve the benchmark in most trials (position 8/10, hybrid 10/10, impedance 9/10 on the main evaluation seeds). The original π₀.₅-DROID checkpoint and a first fine-tuned checkpoint (100 steps on 20 demonstrations) both succeed in **0 of 15** matched trials. A series of diagnostics localizes the failure: the peg starts aligned to within 0.1 mm but ends 12 to 15 mm off the hole axis; the fine-tuned model reproduces the *direction* of the teacher's motion (median cosine similarity 0.76 to 0.78 across the train, validation and test frames, against -0.13 to -0.31 for the original) but at roughly 13 times the teacher's speed, with offsets and noise on joints the teacher never moves. The fine-tuning run was very small (200 samples, reaching only about 10% of the peak learning rate), so we interpret the result as underfitting, not as evidence that fine-tuning cannot work. **[PENDING]** A 3,000-step run and a direction-preserving speed limit are in progress; their results will replace the final paragraph of this abstract.

## 1. Introduction

### 1.1 Problem

Insertion with sub-millimetre clearance is a standard test of manipulation skill. Classical controllers solve it when they are given accurate knowledge of the hole's pose, tuned compliance, and force feedback. Learned policies are attractive because they could use cameras and language instead, but precision is exactly where learned policies are weakest: our success criterion allows 0.08 mm of lateral error, which is far below what a 224 × 224 camera image resolves directly and far below the noise in a sampled action chunk.

### 1.2 Approach and scope

We take a generalist VLA that has already been trained on a large corpus of real robot manipulation data (π₀.₅ with DROID joint-velocity actions) and ask how far a small amount of task-specific fine-tuning moves it. Everything runs in simulation. There is no real robot in this study, and nothing here establishes hardware safety.

Our approach has four parts:

1. **A simulated insertion benchmark** with exact ground-truth geometry and three classical controllers as references.
2. **A scripted oracle teacher** that generates demonstrations from privileged simulator state.
3. **Fine-tuning of π₀.₅-DROID** on those demonstrations, using the pinned OpenPI recipe.
4. **A matched evaluation and diagnosis workflow** that runs the original and fine-tuned models on identical fixtures and records full trajectories, so failures can be traced to specific causes.

### 1.3 Contributions

- A reproducible, regression-tested peg-in-hole benchmark with classical baselines and explicit success, force, and provenance rules.
- An end-to-end pipeline from scripted demonstrations to OpenPI fine-tuning to simulated closed-loop evaluation of a VLA.
- A negative result with a diagnosis: neither the original nor a minimally fine-tuned π₀.₅-DROID inserts the peg; the diagnosis separates grasp loss, speed, action scale, and alignment error.
- Diagnostic tools that apply to any checkpoint: a per-frame comparison of predicted and teacher actions, and a summary of where trials end relative to the hole.

### 1.4 Why a negative result is informative here

The pipeline fails in an instructive way. The teacher's actions are about two to three orders of magnitude smaller than DROID's typical actions, and the demonstrations barely vary. Both properties are consequences of how the task was posed, and both affect what any fine-tuned model can learn. We report them so that other attempts to fine-tune a large pretrained policy on slow, precise tasks can check for them early.

### 1.5 Related work

Classical insertion relies on compliance and force feedback, as in impedance control (Hogan, 1985). Learning from demonstrations goes back to behavioral cloning (Pomerleau, 1989) and its known weakness: a policy that drifts off the demonstrated path reaches states the data never covers, and errors compound. DAgger (Ross et al., 2011) addresses this by collecting corrective data from the learner's own states. Large VLA models such as π₀ (Black et al., 2024) and π₀.₅ (Physical Intelligence, 2025) are trained on broad robot data, including DROID (Khazatsky et al., 2024), and are designed to be fine-tuned for new tasks. Our experiments use MuJoCo (Todorov et al., 2012) and the OpenPI implementation. Full citations are in the References section and should be verified before submission.

## 2. Methods

### 2.1 Task and simulator

**Scene.** A Franka Emika Panda (from MuJoCo Menagerie) holds an 8 mm diameter, 60 mm long peg. The fixture has a nominal 8.16 mm diameter, 30 mm deep hole (a 64-wall faceted approximation, so about 0.08 mm of clearance per side). The scene includes a collidable table, two fixed workspace cameras, and a hand-mounted wrist camera. MuJoCo 3.14.0 is used throughout.

**Episode.** Each trial starts with the peg already grasped. The simulation settles for 0.5 s and requires contact on both fingers. The scored episode then runs for at most 12 s. The peg starts about 13 mm above the hole entrance.

**Randomization.** Fixture X/Y offsets are sampled independently from ±0.05 mm and fixture tilt about the world X/Y axes from ±0.03°. The table stays horizontal and lighting is fixed.

**Success.** A trial succeeds only if the peg actually crosses the entrance plane, reaches 20 to 25 mm insertion depth, has at most 0.08 mm peg-axis offset at the entrance and at most 0.2° angular error, holds valid geometry for 0.1 s, and passes the evaluator's clearance check. Geometry is measured from MuJoCo ground truth in the hole frame.

**Termination and force accounting.** A trial ends in failure on a 5 N peg/environment contact force (checked after each physics step, so it can overshoot; it is not a force cap), a dropped peg, a release request, a workspace-bound violation, or the 12 s timeout. Force is the sum of peg/fixture and peg/table contact magnitudes, excluding finger contacts. A 1 N analysis reference is used for reporting time above reference.

### 2.2 Classical baselines

Three controllers run in the same benchmark: a **position** controller (position-only, no force feedback), a **hybrid** position/force controller (position tracking with force feedback along the sensor's Z axis), and a **Cartesian impedance** controller (a virtual spring-damper tracking a world-frame pose). All use a nominal 0.005 m/s downward command, simulated force noise (0.05 N) and torque noise (0.005 N·m), and a two-step sensing latency. Trials are paired across controllers by seed.

### 2.3 Policy interface for π₀.₅-DROID

**Observation.** Each policy query sends the OpenPI `pi05_droid` inputs: an exterior RGB image and a wrist RGB image (uint8, padded to 224 × 224), seven joint positions in radians, the gripper closed fraction (0 open, 1 closed), and the language prompt *"Insert the peg into the hole."* No force observation is added. Camera placement is provisional and not calibrated to DROID's.

**Action.** The model returns a 15-step chunk of eight values: seven normalized joint velocities and a gripper command, at 15 Hz. The adapter validates shape and finiteness, converts velocities to joint deltas using DROID's 0.2 rad per unit command, and treats the gripper as closed above 0.5. The gripper output does not drive the simulated fingers: they are held by a constant command, and the only effect of the output is that the first executed action with a value of 0.5 or below ends the trial as a *release request*.

**Execution in simulation.** In evaluation, the policy is queried every 8 actions (open-loop horizon 8). Each executed joint delta is limited to a per-joint speed of 0.1 rad/s (0.0067 rad per step) by default, and can optionally be limited differently (Section 2.6). Inference is synchronous: the simulation pauses during inference, so the results do not show real-time performance. The policy server runs on localhost, and the client verifies the server's reported configuration and checkpoint before each evaluation.

### 2.4 Oracle teacher and demonstration data

**Teacher.** The scripted teacher is a feedback controller with privileged inputs (peg tip pose, hole entrance pose, fixture pose). At the start of a trial it computes the lateral shift that puts the peg tip over the hole, then lowers a Cartesian target straight down at 5 mm/s until the peg is 14 mm in, while holding the hand's initial orientation. Each step it converts the target into joint commands with damped least-squares inverse kinematics on the current state and clips them to small steps. It does not use force feedback and does not read the fixture's tilt. The teacher is a simulation oracle and not a human demonstration.

**Dataset.** The collector ran 30 trials with seeds 0 to 19 (train), 100 to 104 (validation) and 200 to 204 (test). All 30 succeeded. Together they hold 2,466 samples (1,641 in the training split) at 15 Hz, each with both camera views, joint positions, gripper state, prompt, and the teacher's action. The teacher's peak contact force had a median of 0.66 N and a maximum of 0.90 N.

**Properties relevant to learning.** Because the peg already starts within 0.05 mm of the hole axis, each demonstration is a nearly constant straight descent. The demonstrations therefore differ very little from one another (Section 4.2), and the teacher's actions are small in OpenPI's normalized units.

### 2.5 Fine-tuning

We use the pinned OpenPI revision (`215abfb2…`) and its `pi05_droid_finetune` configuration: full fine-tuning from the `pi05_droid` weights on the converted training split only, with the pretrained DROID normalization statistics reused unchanged. Fine-tuning predicts a 16-step action window (the inference checkpoint uses 15), and the evaluation server returns the first 15. OpenPI's default learning-rate schedule is a cosine decay with a 1,000-step warmup to a peak of 2.5e-5.

Training runs on the CU Boulder Alpine cluster on two 80 GB A100 GPUs. The first run (a pipeline smoke test) used 100 steps at batch size 2, which is 200 samples, about 12% of one pass over the training split, with the learning rate reaching only about 10% of its peak by the end. It produced checkpoint 99, which we call the *fine-tuned model* in Section 4. The operator acknowledged the checkpoint terms through the launcher's required flag before training.

### 2.6 Evaluation protocol

**Matched validation.** The original and fine-tuned models run on the five validation fixtures (seeds 100 to 104) with three repeats each, 15 trials per model, from the same server code, the same fixture conditions, the same open-loop horizon, and the same time limit. The evaluator checks that both reports share their settings, fixture poses and provenance before the comparison is accepted. Policy sampling is stochastic and its random state is not reset between trials, so repeats measure within-server variation. Full trajectories are recorded for every trial.

**Speed-limit variants.** The default clips each joint's executed delta separately to 0.1 rad/s (*clip*). To test whether speed alone explains failures, we also run a lower cap of 0.035 rad/s (about the teacher's fastest motion), and a *scale* mode that shrinks the whole action vector so its largest joint equals the cap, preserving the action's direction.

**Diagnostics.** (a) A per-frame comparison feeds each recorded demonstration frame to a model and compares its predicted 15-step chunk with the teacher's, reporting error against a zero-action baseline, speed ratio, direction similarity (cosine similarity of the flattened chunk), and gripper command. It uses one stochastic sample per frame and never executes an action. (b) A geometry summary reports, per outcome, where each trial ends: depth, lateral error, tilt and peg slip in the hand. (c) Replay videos re-render recorded trajectories without running the policy.

**Held-out data.** The test seeds (200 to 204) are reserved for a final evaluation, and model selection uses the validation seeds only.

### 2.7 Reproducibility

Every job records the pinned OpenPI revision, hashes of the evaluator, server and manifest, and MuJoCo and scene provenance, and refuses to overwrite existing results. The appendix lists the result folders behind each table.

## 3. Planned Experiments

Status as of 11/29/26. "Submitted" means queued or running on the cluster with no result yet.

| # | Experiment | Question | Status |
|---|---|---|---|
| E1 | Classical baselines | Is the benchmark solvable, and how do controllers compare? | Done (Section 4.1) |
| E2 | Original π₀.₅-DROID, matched validation | Does the pretrained model insert the peg zero-shot? | Done (4.3) |
| E3 | Fine-tuned checkpoint 99 (100 steps), matched validation | Does minimal fine-tuning help? | Done (4.4) |
| E4 | Speed-cap run (0.035 rad/s, per-joint clip) | Is speed the main cause of failure? | Done (4.5) |
| E5 | Per-frame comparison with the teacher | Does the model reproduce the teacher's actions? | Done (4.6) |
| E6 | Speed-scale run (0.035 rad/s, direction-preserving) | Does the failure disappear when direction is preserved? | Submitted **[PENDING]** |
| E7 | Longer fine-tuning: 3,000 steps, batch 4 | Does more training remove the oversized, noisy actions? | Submitted **[PENDING]** |
| E8 | Re-run E5 and the matched validation on the E7 checkpoint | Does a longer-trained model insert the peg? | Planned, after E7 |
| E9 | Varied demonstrations (wider lateral and tilt ranges, more demos) | Does broader data improve robustness and precision? | Planned, conditional on E8 |
| E10 | Recovery data from perturbed states (DART/DAgger style) | Does corrective data teach the model to return to the line? | Planned, conditional on E9 |
| E11 | Final evaluation on the held-out test split | Report the selected model's result. | Planned |
| E12 | Stage D: learned residual force correction on top of the policy | Can force feedback help the VLA insert? | Optional, not started |

### 3.1 Hypotheses and decision rules

- **H1 (E7, E8).** The 100-step run underfit. If true, the longer run reduces the median joint error toward the teacher's scale (0.003 against 0.038 now), brings the speed ratio from about 13 toward 1, and removes the offsets on joints 5 and 7. Lateral error at the hole entrance should move from about 14 mm toward the teacher's 0.03 mm.
- **H2 (E6).** If direction accuracy and not speed is what matters, the scale mode should reduce lateral drift relative to per-joint clipping. By arithmetic it should bring joints 4 and 6 near the teacher's values, but the spurious motion on joints 5 and 7 would remain.
- **H3 (E9, E10).** If H1 holds but precision is still short of 0.08 mm, the remaining error comes from demonstrations that never show recovery. Varied and perturbed demonstrations should reduce it.
- **Decision rule.** If E8 shows the offsets are gone, proceed to E9. If large offsets remain on joints that the teacher does not move, change the data scale first (for example a faster teacher) before collecting more of the same data. We will change one factor at a time.

### 3.2 Success criteria

We report the matched validation success rate (successes of 15 trials per model), outcome counts, lateral error and tilt at the entrance, peak force and inference timing. With 15 trials per model, only large differences are meaningful, and we will not claim an improvement from a one-trial difference. A model that reaches the hole but fails on alignment counts as a partial improvement in the diagnosis but not as a success.

## 4. Results

### 4.1 Classical baselines (E1)

Main evaluation, seeds 10 to 19 (10 trials per controller), fixture randomization as in Section 2.1.

| Controller | Success | Other outcomes | Median peak force (N) | Max peak force (N) |
|---|---|---|---|---|
| Position | 8/10 | 1 force limit, 1 timeout | 0.62 | 44.9 |
| Hybrid | 10/10 | none | 0.38 | 0.78 |
| Impedance | 9/10 | 1 timeout | 2.06 | 2.44 |

On a stress set (seeds 20 to 24, lateral offsets ±0.5 mm and tilt ±0.1°) the position controller succeeded in 4 of 5 trials (one force-limit stop) and both the hybrid and impedance controllers in 5 of 5. Median final lateral error was about 0.07 mm in all cases. The position controller's 44.9 N peak shows that the 5 N termination is checked after a physics step and can overshoot. These runs establish that the benchmark is solvable by classical methods and are not a statistically conclusive controller comparison.

### 4.2 Oracle demonstrations

All 30 teacher trials succeeded (20 train, 5 validation, 5 test), with a median peak contact force of 0.66 N. The teacher ends at a median lateral error of 0.03 mm (maximum 0.04 mm), tilt 0.05°, and about 20 mm inside the hole.

The demonstrations barely differ: fixture offsets of ±0.05 mm and tilt of ±0.03°, and an identical starting arm pose. The teacher's actions are tiny and use three joints. Per-joint standard deviation is at most 0.004, against DROID's 0.15 to 0.31 (100 to 1000 times smaller), and joints 1, 3, 5 and 7 are exactly zero. In OpenPI's quantile-normalized units, the teacher's values lie between about 0.001 and 0.07 on a scale of roughly -1 to 1.

### 4.3 Original π₀.₅-DROID (E2)

The original model succeeded in **0 of 15** matched trials. Outcomes: 9 dropped peg, 1 force limit, 2 release requested, 3 timeout. An earlier five-trial pilot gave the same result (4 drops and 1 early release request).

### 4.4 Fine-tuned checkpoint 99 (E3)

The checkpoint restores and returns finite 15-step chunks, confirmed by a direct inference test with no action executed. In the matched validation it also succeeded in **0 of 15** trials: 9 dropped peg, 3 force limit, 3 release requested, 0 timeout.

### 4.5 Speed cap (E4)

Lowering the per-joint cap to 0.035 rad/s did not produce a success for either model.

| Model, cap | Success | Dropped peg | Force limit | Release requested | Timeout |
|---|---|---|---|---|---|
| Original, 0.1 rad/s | 0/15 | 9 | 1 | 2 | 3 |
| Original, 0.035 rad/s | 0/15 | 3 | 9 | 3 | 0 |
| Fine-tuned, 0.1 rad/s | 0/15 | 9 | 3 | 3 | 0 |
| Fine-tuned, 0.035 rad/s | 0/15 | 8 | 5 | 1 | 1 |

For the original model, slowing down converted most dropped pegs into force-limit stops. The fine-tuned model still dropped the peg in 8 of 15 trials, so speed alone does not explain its failures.

### 4.6 Where the failures come from (E5 and geometry)

**Where trials end.** In force-limit trials, the peg reaches the hole entrance but ends laterally off the hole axis, whatever the model or speed cap (medians over each group):

| Run | n | Lateral error | Tilt | Peg slip in hand |
|---|---|---|---|---|
| Original, 0.1 rad/s | 1 | 12.9 mm | 5.7° | 4.9 mm |
| Original, 0.035 rad/s | 9 | 14.1 mm | 6.8° | 4.6 mm |
| Fine-tuned, 0.1 rad/s | 3 | 12.2 mm | 8.5° | 11.1 mm |
| Fine-tuned, 0.035 rad/s | 5 | 14.6 mm | 6.8° | 4.1 mm |

Every trial starts with the peg within 0.1 mm of the hole axis and 0.1° of upright, about 13 mm above the entrance. The misalignment therefore arises during the descent, from the policy's own motion. Lowering the speed reduced slip in the hand (the fine-tuned model's slip fell from 11.1 to 4.1 mm) but did not reduce lateral error. In dropped-peg trials, the end geometry describes where the peg fell (tilt 85° to 96° for the fine-tuned model) and not the approach. Groups are small, one to nine trials.

**Predicted against teacher actions.** On the demonstration frames (medians; train, validation and test splits agree):

| Quantity | Original | Fine-tuned (checkpoint 99) | Reference |
|---|---|---|---|
| Direction similarity (train) | -0.30 | 0.76 | 1.0 |
| Joint error vs teacher | 0.105 | 0.038 | 0.003 (predicting zero) |
| Speed ratio, predicted/teacher | 31 | 13 | 1 |
| Predicted steps above the 0.1 rad/s cap | 93% | 99% | |
| Gripper command (teacher 1.0) | 0.94 | 0.915 | 1.0 |

The fine-tuned model learned the *pattern* of the teacher's motion but not its *size*. Mean predicted action per joint on the training frames:

| Joint | Teacher | Fine-tuned | Ratio |
|---|---|---|---|
| 2 | -0.004 | -0.017 | 4× |
| 4 | -0.008 | -0.070 | 9× |
| 6 | +0.009 | +0.084 | 9× |
| 7 | 0.000 | -0.039 | spurious |
| 5 | 0.000 | -0.011 | spurious |

Signs on joints 2, 4 and 6 match the teacher, but the amplitude is 4 to 9 times too large, and joints 5 and 7 move although the teacher never moves them. About 70% of the squared error on joints 4 and 6 (45% on joint 7) is a constant offset, and the rest is noise: the frame-to-frame change in the first predicted action is 0.038 for the fine-tuned model, 0.143 for the original, and 0.0001 for the teacher. Errors are almost identical on training, validation and test frames and flat across the 15 chunk steps and the episode (mean absolute error 0.036 to 0.041), which indicates underfitting and not overfitting.

**Likely link.** Oversized motion on joints 4 and 6, and unwanted rotation on joints 5 and 7, would tilt the hand and shift the peg sideways. This matches the 12 to 15 mm lateral error and 6° to 8° tilt measured at the entrance. We state this as a likely connection, not a tested cause.

**Why the speed cap did not help the fine-tuned model.** With 99% of predicted steps above the cap, per-joint clipping saturates almost every joint, which distorts the direction of the motion. This explanation is an inference, and E6 tests it.

### 4.7 Speed-scale and longer training (E6 to E8) **[PENDING]**

*Results for E6 (speed-scale, 0.035 rad/s) and E7/E8 (3,000-step checkpoint: per-frame comparison, matched validation, and geometry at the hole entrance) will be added here. Reporting format: the same tables as Sections 4.5 and 4.6, with the 0/15 baselines for comparison.*

## 5. Limitations

- **Simulation only.** Nothing here establishes real-robot performance or hardware safety. Contact dynamics, sensing and camera appearance are simplified, and camera placement is not calibrated to DROID's.
- **Oracle teacher.** The demonstrations come from a controller with privileged knowledge of the hole's pose. They are not human demonstrations and may not transfer to settings without that information.
- **Narrow data.** The demonstrations vary by only ±0.05 mm and ±0.03°, with an identical starting pose, and show no recovery from error. This limits what any model trained on them can learn, and it makes the validation and test fixtures nearly identical to the training ones.
- **Small samples.** There are 15 trials per model, and the geometry groups hold between one and nine trials. The per-frame comparison uses one stochastic sample per frame.
- **Stochastic policy.** The policy's random state is not reset between trials, and repeated seeds measure within-server variation only.
- **Minimal fine-tuning.** The first checkpoint saw 200 samples with the learning rate reaching only about 10% of its peak. Its failure should not be read as a limit of fine-tuning.
- **Synchronous inference.** The simulation pauses during inference, so latency effects are not represented.
- **Open-loop horizon and clipping.** The evaluator executes eight actions per query and limits joint speed, and both choices affect results. The speed-limit variants are diagnostics, not a tuned controller.
- **Force termination.** The 5 N threshold is checked after a physics step and can be overshot, so reported peak forces can exceed it.

## Appendix A. Provenance of the reported results

| Result | Location |
|---|---|
| Classical baselines | `results/stage_b_evaluation.jsonl`, `results/stage_b_stress.jsonl` |
| Oracle demonstrations | `results/stage_c_oracle_v2/` (manifest and per-trial files) |
| Matched validation, 0.1 rad/s | `results/matched-validation-36597801/` |
| Speed cap, 0.035 rad/s | `results/speedcap-validation-36598585/` |
| Per-frame teacher comparison | `results/teacher-comparison-36598696/` |
| DROID normalization statistics | `results/norm_stats/norm_stats.json` |
| Geometry summaries | `summarize_trial_geometry.py` run on the reports above |
| Replay videos | `replay_pi05_video.py`, `render_demo_video.py` |

Pinned OpenPI revision: `215abfb217dbac7d5f1273282331b9b1866c0479`. MuJoCo 3.14.0.

## References

*Verify each entry against the original source before submission.*

- Black, K., et al. (2024). π₀: A Vision-Language-Action Flow Model for General Robot Control. arXiv:2410.24164.
- Physical Intelligence (2025). π₀.₅: a Vision-Language-Action Model with Open-World Generalization. arXiv:2504.16054.
- Khazatsky, A., et al. (2024). DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset. Robotics: Science and Systems. arXiv:2403.12945.
- Ross, S., Gordon, G., and Bagnell, D. (2011). A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning. AISTATS.
- Pomerleau, D. (1989). ALVINN: An Autonomous Land Vehicle in a Neural Network. NeurIPS.
- Hogan, N. (1985). Impedance Control: An Approach to Manipulation. Journal of Dynamic Systems, Measurement, and Control.
- Todorov, E., Erez, T., and Tassa, Y. (2012). MuJoCo: A physics engine for model-based control. IROS.
- OpenPI. Physical Intelligence. https://github.com/Physical-Intelligence/openpi (revision `215abfb217dbac7d5f1273282331b9b1866c0479`).
