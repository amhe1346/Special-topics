# Fine-Tuning a Vision-Language-Action Model for Simulated Peg-in-Hole Insertion: Baselines, Failure Diagnosis, and Planned Experiments

*Working draft, 11/30/26. Simulation only. Sections marked **[PENDING]** depend on experiments that have been submitted but have not finished; none is marked at present. Experiments E9 to E12 are prepared or planned and have not been trained or evaluated. No number in this draft comes from a real robot.*

## Abstract

We study whether a pretrained vision-language-action (VLA) model, π₀.₅-DROID, can be adapted to a precision insertion task in MuJoCo: inserting an 8 mm peg, already grasped by a Franka Panda, into an 8.16 mm hole with a success tolerance of 0.08 mm lateral offset and 0.2° tilt. We build a simulated benchmark with three classical controllers (position, hybrid position/force, and Cartesian impedance), a scripted oracle teacher that produces demonstrations from privileged simulator state, and a matched evaluation protocol that runs the original and fine-tuned models on identical fixtures.

The classical controllers solve the benchmark in most trials (position 8/10, hybrid 10/10, impedance 9/10 on the main evaluation seeds). The original π₀.₅-DROID checkpoint and a first fine-tuned checkpoint (100 steps on 20 demonstrations) both succeed in **0 of 15** matched trials. A series of diagnostics localizes the failure: the peg starts aligned to within 0.1 mm but ends 12 to 15 mm off the hole axis; the fine-tuned model reproduces the *direction* of the teacher's motion (median cosine similarity 0.76 to 0.78 across the train, validation and test frames, against -0.13 to -0.31 for the original) but at roughly 13 times the teacher's speed, with offsets and noise on joints the teacher never moves. The fine-tuning run was very small (200 samples, reaching only about 10% of the peak learning rate), so we interpret the result as underfitting, not as evidence that fine-tuning cannot work. A longer run (3,000 steps, batch 4) also succeeds in **0 of 15** trials, but its failure mode changes: all 15 trials time out with the peg at the hole entrance, a median 8 mm off the axis, and none drops the peg or reaches the force limit. Its executed joint motion on the three joints the teacher uses matches the teacher's sign and size, with small residual motion on the joints the teacher never moves; the peg is already a median 2.1 mm off the axis on arrival, against 0.08 mm of clearance. We therefore read the remaining failure as a precision problem, not a scale problem. A per-frame comparison with the teacher confirms the scale is now right (speed ratio 1.5 against 13 before, joint error 0.0028 against 0.038) but the direction is only moderately accurate (median cosine 0.82) and the joint error is close to that of predicting zero. A direction-preserving speed-limit run (E6) was planned but not run.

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
- A negative result with a diagnosis: neither the original nor a minimally or longer fine-tuned π₀.₅-DROID inserts the peg; the diagnosis separates grasp loss, speed, action scale, and alignment error.
- Diagnostic tools that apply to any checkpoint: a per-frame comparison of predicted and teacher actions, and a summary of where trials end relative to the hole.
- Prepared data and measurement tools for the next experiments: a recovery-demonstration collector with a peg-servoing expert, and a sampling-noise measurement (Section 3.3 and 3.4); neither has produced a result yet.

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

Training runs on the CU Boulder Alpine cluster on two 80 GB A100 GPUs. The first run (a pipeline smoke test) used 100 steps at batch size 2, which is 200 samples, about 12% of one pass over the training split, with the learning rate reaching only about 10% of its peak by the end. It produced checkpoint 99, which we call the *100-step checkpoint* or *checkpoint 99* in Section 4. The second run (E7, job 36644127, experiment `oracle_run1`) used the same recipe with 3,000 steps at batch size 4 across the two GPUs (12,000 samples, about 7.3 passes over the 1,641 training samples) and the same 20 training demonstrations, took 54 minutes, and kept only its final checkpoint (step 2999), which we call the *3,000-step checkpoint*. Each run used one seed. The operator acknowledged the checkpoint terms through the launcher's required flag before training.

### 2.6 Evaluation protocol

**Matched validation.** The original and fine-tuned models run on the five validation fixtures (seeds 100 to 104) with three repeats each, 15 trials per model, from the same server code, the same fixture conditions, the same open-loop horizon, and the same time limit. The evaluator checks that both reports share their settings, fixture poses and provenance before the comparison is accepted. Policy sampling is stochastic and its random state is not reset between trials, so repeats measure within-server variation. Full trajectories are recorded for every trial.

**Speed-limit variants.** The default clips each joint's executed delta separately to 0.1 rad/s (*clip*). To test whether speed alone explains failures, we also run a lower cap of 0.035 rad/s (about the teacher's fastest motion), and a *scale* mode that shrinks the whole action vector so its largest joint equals the cap, preserving the action's direction.

**Diagnostics.** (a) A per-frame comparison feeds each recorded demonstration frame to a model and compares its predicted 15-step chunk with the teacher's, reporting error against a zero-action baseline, speed ratio, direction similarity (cosine similarity of the flattened chunk), and gripper command. It uses one stochastic sample per frame and never executes an action. (b) A geometry summary reports, per outcome, where each trial ends: depth, lateral error, tilt and peg slip in the hand. (c) Replay videos re-render recorded trajectories without running the policy.

**Held-out data.** The test seeds (200 to 204) are reserved for a final evaluation, and model selection uses the validation seeds only.

### 2.7 Reproducibility

Every job records the pinned OpenPI revision, hashes of the evaluator, server and manifest, and MuJoCo and scene provenance, and refuses to overwrite existing results. The appendix lists the result folders behind each table.

## 3. Planned Experiments

Status as of 11/30/26. "Prepared" means code and, where noted, data exist but nothing has been trained or evaluated; "Planned" means not started.

| # | Experiment | Question | Status |
|---|---|---|---|
| E1 | Classical baselines | Is the benchmark solvable, and how do controllers compare? | Done (Section 4.1) |
| E2 | Original π₀.₅-DROID, matched validation | Does the pretrained model insert the peg zero-shot? | Done (4.3) |
| E3 | Fine-tuned checkpoint 99 (100 steps), matched validation | Does minimal fine-tuning help? | Done (4.4) |
| E4 | Speed-cap run (0.035 rad/s, per-joint clip) | Is speed the main cause of failure? | Done (4.5) |
| E5 | Per-frame comparison with the teacher | Does the model reproduce the teacher's actions? | Done (4.6) |
| E6 | Speed-scale run (0.035 rad/s, direction-preserving) | Does the failure disappear when direction is preserved? | Not run. Two attempts failed for infrastructure reasons, and we chose not to resubmit it because the 3,000-step model (E7) already moves at about the teacher's speed |
| E7 | Longer fine-tuning: 3,000 steps, batch 4 | Does more training remove the oversized, noisy actions? | Trained; checkpoint passes the inference test (4.7) |
| E8 | Re-run E5 and the matched validation on the E7 checkpoint | Does a longer-trained model insert the peg? | Done: 0/15, 15 timeouts; scale fixed (speed ratio 1.5, joint error 0.0028), direction cosine 0.82 (4.7) |
| E9 | Varied demonstrations (wider lateral and tilt ranges, more demos) | Does broader data improve robustness and precision? | Data prepared for lateral variation only (±5 mm, Section 3.3); not trained |
| E10 | Recovery data from perturbed states (DART/DAgger style) | Does corrective data teach the model to return to the line? | Collector built and tested; data prepared (Section 3.3); not trained |
| E11 | Final evaluation on the held-out test split | Report the selected model's result. | Planned |
| E12 | Stage D: learned residual force correction on top of the policy | Can force feedback help the VLA insert? | Optional, not started. A force probe on the E8 trials (4.7) found contact force carries no hole-direction information at 2 to 10 mm offset, so the case for it rests on the final capture stage |

### 3.1 Hypotheses and decision rules

- **H1 (E7, E8).** The 100-step run underfit. If true, the longer run reduces the median joint error toward the teacher's scale (0.003 against 0.038 now), brings the speed ratio from about 13 toward 1, and removes the offsets on joints 5 and 7. Lateral error at the hole entrance should move from about 14 mm toward the teacher's 0.03 mm.
- **H2 (E6).** If direction accuracy and not speed is what matters, the scale mode should reduce lateral drift relative to per-joint clipping. By arithmetic it should bring joints 4 and 6 near the teacher's values, but the spurious motion on joints 5 and 7 would remain. This hypothesis was not tested; see E6 in Section 3.
- **H3 (E9, E10).** If H1 holds but precision is still short of 0.08 mm, the remaining error comes from demonstrations that never show recovery. Varied and perturbed demonstrations should reduce it.
- **Decision rule.** If E8 shows the offsets are gone, proceed to E9. If large offsets remain on joints that the teacher does not move, change the data scale first (for example a faster teacher) before collecting more of the same data. We will change one factor at a time.

### 3.2 Success criteria

We report the matched validation success rate (successes of 15 trials per model), outcome counts, lateral error and tilt at the entrance, peak force and inference timing. With 15 trials per model, only large differences are meaningful, and we will not claim an improvement from a one-trial difference. A model that reaches the hole but fails on alignment counts as a partial improvement in the diagnosis but not as a success.

### 3.3 Preparation of E9 and E10 data (feasibility results)

Both experiments need a teacher that still succeeds on the new data, so we tested the scripted teacher first (four seeds per setting; the teacher's own success criteria; 12 s limit). These are small samples that show feasibility, not rates.

| Fixture variation (lateral, tilt) | Teacher successes |
|---|---:|
| ±0.05 mm, ±0.03° (current data) | 4/4 |
| ±1, ±2, ±4 and ±8 mm, ±0.03° | 4/4 at each |
| ±0.05 mm, ±0.1° | 4/4 |
| ±0.5 mm, ±0.3° | 2/4 |
| ±2 mm, ±1° | 1/4 |
| ±4 mm, ±2° and ±8 mm, ±4° | 0/4 at each |

The teacher keeps the hand's starting orientation and never aligns to a tilted fixture, which is consistent with tilt, not lateral offset, being what it cannot handle; the tilt-only settings above 0.1° were not run, so this is an inference. **E9** therefore varies only the lateral offset (±5 mm, 60 training, 5 validation and 5 test demonstrations, tilt unchanged at ±0.03°); this isolates the factor that matches the observed failure (the peg arrives a median 2.1 mm off the axis) and keeps to the one-factor-at-a-time rule of Section 3.1. The fixture, and not the peg, is displaced, so the model must locate the hole from the images instead of replaying one trajectory.

**E10** needs states off the demonstrated path with corrective labels. The collector (`collect_perturbed_teacher.py`) executes the teacher's action plus a lateral hand disturbance for the first 22 control ticks (about 1.5 s) and stores the clean teacher action at the state actually reached as the label. Two properties of the teacher mattered:

- The base teacher cannot recover. Its lateral target is fixed at the start, and a disturbance of 0.4 mm per tick made the peg slide 0.15 to 0.2 mm in the grasp. The hand returned to its target within 0.1 mm, but the peg stayed 0.25 mm off the axis, above the 0.08 mm clearance, and the trial ended at the 5 N force limit (2 of 5 trials rejected on this ground, with the peg at most 0.5 mm off axis).
- A recovery expert has to servo on the peg, so for E10 only we use a subclass that re-aims the hand each tick from the lateral error that the success criterion measures (the axis crossing at the hole entrance), and waits above the entrance until that error is below 0.05 mm. Servoing on the tip alone was not enough: with it the peg was inserted but ended as a dropped peg at the 0.08 mm limit, because the peg was slightly tilted in the grasp.

With this expert, disturbed episodes recovered and succeeded in every run we tried after the final change (5 runs on 3 distinct seeds from the E10 range, so this shows feasibility and not a success rate): a disturbance of 1 mm per tick reached 1.0 to 1.1 mm off axis, 2 mm reached 2.0 to 2.3 mm, and 3 mm reached 3.7 mm. The E10 dataset draws the strength per episode from 0.5 to 3 mm per tick (40 training, 5 validation and 5 test demonstrations). Chunk labels stack the next 15 clean labels, which are taken at later disturbed states, so their later steps are not what the teacher would output from the first state. This is a known approximation of DART-style labeling. The expert differs slightly from the one that produced the original and E9 data, and the label distribution therefore differs too.


**Collection status.** Neither dataset is complete. The first E10 run accepted all 11 episodes it wrote (none rejected) before its process was terminated, and the E9 run wrote 5 of its 70 episodes before it was terminated; the Codespace had under 1 GB of free memory and repeated runs ended with SIGTERM after 3 to 11 episodes. These partial outputs are marked unfinished in their manifests and must not be used for training or reported as results. We have not trained on any E9 or E10 data.

### 3.4 Prepared diagnostics and planned work

- **Sampling noise (not run).** The per-frame comparison (Section 4.7) shows the remaining action error is scatter and not bias, but it used one sample per frame and does not say how much averaging would remove. `measure_sampling_noise.py` draws several samples per frame and reports the scatter and the error of the k-sample average, for the whole chunk and for the mean over the eight actions the evaluator executes. Its calculations are unit-tested on synthetic data; it has not been run on a checkpoint. If averaging removes most of the error, a cheaper change than new data (averaging at inference) becomes worth testing; if the error is mostly systematic, it does not.
- **Force-triggered retry (not built).** Contact is detectable (the peg is in contact in 98% of post-arrival samples, Section 4.7), so a rule that backs up and re-approaches when the axial force rises while the depth stays near zero is possible. The force probe shows it would carry no information about where the hole is, so it would act as a retry with a fresh sample, not as a correction. Testing it needs the closed-loop evaluation with a policy server.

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

**Why the speed cap did not help the fine-tuned model.** With 99% of predicted steps above the cap, per-joint clipping saturates almost every joint, which distorts the direction of the motion. This explanation is an inference and remains untested, because E6 was not run.

### 4.7 Longer training (E7, E8)

**Matched validation of the 3,000-step checkpoint (E7, E8).** The checkpoint (`oracle_run1`, step 2999) completed 3,000 steps at batch size 4 on 2 GPUs in 53 minutes (job 36644127); the logged loss was about 0.003 at step 1,700. A direct inference test passed (16 finite actions, none executed). The matched validation (job 36656667, same five validation fixtures, three repeats, 0.1 rad/s limit, eight actions per query) gave **0 of 15** successes for both models:

| Model | Successes | Dropped peg | Force limit | Release requested | Timeout | Peak force range (N) |
|---|---:|---:|---:|---:|---:|---|
| Original π₀.₅-DROID (re-run) | 0/15 | 8 | 3 | 3 | 1 | 0.60 to 5.82 |
| Fine-tuned, 3,000 steps | 0/15 | 0 | 0 | 0 | 15 | 0.68 to 2.50 |

The fine-tuned model's failure mode changed. Compared with the 100-step checkpoint (9 dropped peg, 3 force limit, 3 release requested, 0 timeout), it never dropped the peg, never reached the force limit and never requested a release. It held the peg until the 12 s time limit in all 15 trials, with lower peak forces. Per-query latency was about 77 ms for both models.

**Where the fine-tuned trials end.** All 15 trials start with the peg within 0.06 mm of the hole axis. At the 12 s timeout:

| Quantity (15 timeouts) | Minimum | Median | Maximum |
|---|---:|---:|---:|
| Depth below the hole entrance (mm) | -0.27 | -0.12 | -0.02 |
| Lateral error (mm) | 3.63 | 8.05 | 13.19 |
| Tilt (degrees) | 0.82 | 2.02 | 5.50 |
| Peg slip in hand (mm) | 0.34 | 4.25 | 7.82 |

A depth of about zero means the peg reached the entrance plane without going in. The timeline from the recorded trajectories (median, with the range over the 15 trials in brackets) shows the trials do not stall:

- The peg reaches the entrance plane at 2.1 s [1.8 to 2.6 s], already 2.1 mm [1.2 to 4.9 mm] off the hole axis. Lateral error passes 1 mm at about 1.0 s, so the offset grows during the descent, not only afterwards.
- The hand then keeps moving down (a further 8.2 mm [3.2 to 12.2 mm]) and drifts sideways by 4.9 mm [3.5 to 8.4 mm] for the remaining 10 s, while the peg does not go deeper than 0.06 mm. The peg is blocked by the fixture top and slides in the hand (median slip 4.3 mm), and contact force stays low (median force 0.37 N after the first 2 s). The recorded hand never stops: idle time at the end is 0 s in every trial.
- Median hand speed is 2.5 mm/s [2.0 to 3.0], against the teacher's configured 5 mm/s, and the episode runs 12 s against the teacher's 5.9 s.

For reference, the teacher succeeds in all 30 demonstrations (20 train, 5 validation, 5 test) with 0.03 mm median lateral error, 0.05° median tilt, 20.3 mm depth and 0.66 N median peak force. It moves only joints 2, 4 and 6 (mean absolute action 0.004, 0.008, 0.009 in normalized units) and never joints 1, 3, 5 and 7. Its largest per-step joint action is 0.011 (median 0.0106), below the evaluator cap of 0.033, so none of its steps is clipped. These are the targets for the pending per-frame comparison. A replay of the fine-tuned trial for seed 103, repeat 2 (`results/replay_36656667/finetuned_seed103_r2.mp4`) shows the peg over the fixture at 2.7 s and displaced upward in the gripper by 12 s, consistent with the slip above.

**Executed joint motion.** The trajectories contain the full simulator state, so the executed arm motion can be compared with the teacher's without running the model again (net joint displacement in radians, medians over trials; the fine-tuned model is shown at 5.9 s, the teacher's episode length, and at the 12 s timeout):

| Joint | Teacher (30 demos) | Fine-tuned, at 5.9 s | Fine-tuned, at 12 s | Original, at trial end |
|---|---:|---:|---:|---:|
| 2 | -0.012 | -0.012 | -0.029 | 0.085 |
| 4 | -0.064 | -0.055 | -0.088 | 0.063 |
| 6 | +0.053 | +0.059 | +0.110 | 0.077 |
| 1, 3, 5, 7 (each) | 0.000 | 0.002 to 0.006 | 0.004 to 0.014 | 0.021 to 0.099 |

Magnitudes for the original are absolute values and signs are mixed across trials. For the fine-tuned model, the signs on joints 2, 4 and 6 match the teacher's and the displacement at 5.9 s is within about 15% of the teacher's on each of the three joints. Joints 1, 3, 5 and 7, which the teacher never moves, account for a median 12% of the fine-tuned model's total joint motion (range 7% to 24% at 5.9 s), against 0% for the teacher and 46% for the original. The offsets on these joints are 0.002 to 0.006 rad at 5.9 s. As an order-of-magnitude estimate only (we did not compute the arm's kinematics), a few milliradians acting through an arm of roughly half a metre is a few millimetres at the hand, the size of the lateral error at arrival (median 2.1 mm). After 5.9 s the model keeps driving joints 4 and 6 (0.088 and 0.110 rad at 12 s), which matches the hand moving down against the fixture. These are executed displacements after the evaluator's 0.1 rad/s clip and its eight-action open loop, so they do not measure the model's raw output amplitude, and the speed ratio of Section 4.6 cannot be read from them.

**Per-frame comparison with the teacher (E8, job 36657062).** The checkpoint was fed the recorded demonstration frames and its predicted 15-step chunks were compared with the teacher's, as in Section 4.6 (one stochastic sample per frame; the output records the checkpoint as `oracle_run1/2999`). Medians:

| Quantity | 100-step checkpoint (train) | 3,000-step, train | 3,000-step, validation | 3,000-step, test | Reference |
|---|---:|---:|---:|---:|---|
| Direction similarity of the chunk | 0.76 | 0.82 | 0.81 | 0.83 | 1.0 |
| Direction similarity, first step | not recorded | 0.89 | 0.88 | 0.88 | 1.0 |
| Joint error vs teacher | 0.038 | 0.0028 | 0.0028 | 0.0028 | 0.0030 (predicting zero) |
| Speed ratio, predicted/teacher | 13 | 1.46 | 1.47 | 1.51 | 1 |
| Predicted steps above the 0.1 rad/s cap | 99% | 0.015% | 0% | 0.04% | 0% |
| Gripper command (teacher 1.0) | 0.915 | 1.001 | 1.001 | 1.001 | 1.0 |

The oversized actions are gone: the joint error fell by a factor of about 13 and the speed ratio from 13 to about 1.5, and the clip no longer saturates. The model's median per-chunk peak speed (0.0106) equals the teacher's (0.0106). H1's prediction about scale therefore holds. The joint error, however, is now only about 7% below the error of predicting zero (0.0028 against 0.0030). The model's error is about as large as the teacher's whole action, so the model reproduces the teacher's direction only approximately (median cosine 0.81 to 0.83, about 35 degrees). The three splits agree, but validation and test fixtures are nearly identical to the training ones (Section 5), so this shows no generalization gap and says nothing about broader generalization.

Mean predicted action per joint on the training frames, with the standard deviation of the per-step error (the saved chunks, 1,361 frames):

| Joint | Teacher mean | 3,000-step mean | 100-step mean (Section 4.6) | 3,000-step error std |
|---|---:|---:|---:|---:|
| 2 | -0.0038 | -0.0021 | -0.017 | 0.0038 |
| 4 | -0.0083 | -0.0078 | -0.070 | 0.0052 |
| 6 | +0.0086 | +0.0090 | +0.084 | 0.0044 |
| 5 | 0 | -0.0002 | -0.011 | 0.0033 |
| 7 | 0 | +0.0009 | -0.039 | 0.0037 |
| 1 | 0 | +0.0002 | not listed | 0.0020 |
| 3 | 0 | +0.0007 | not listed | 0.0022 |

The constant offsets are gone: the mean on joints 4 and 6 is within 6% of the teacher's, the spurious means on joints 5 and 7 fell from -0.011 and -0.039 to -0.0002 and +0.0009, and the mean error (bias) is under 0.002 on every joint (at most 17% of the squared error on joint 2, and 8% or less on the others). What remains is per-step scatter of 0.002 to 0.005, the same size as the teacher's action on joints 2, 4 and 6 (0.004 to 0.009). Joints the teacher never moves account for 35% of the squared error. On joints 2, 4 and 6 the median component along the teacher's direction is 0.0122 against the teacher's 0.0154, and the median component perpendicular to it is 0.0042. The policy draws one stochastic sample per frame, so this scatter is partly sampling noise; the evaluator executes eight actions per query, which can average part of it, and we have not measured how much. For the original model the same calculation gives a mean error of 0.09 and 0.12 on joints 2 and 4 and 0.07 on joint 7, with a median component along the teacher's direction of -0.038, that is, against it.

Two points limit what this implies for closed-loop behavior. First, these are open-loop frames taken from the teacher's own trajectories. In closed loop the model's small direction errors move the peg off the demonstrated path, and the training data contains no states with more than 0.06 mm of lateral offset, so it has no examples of how to correct the 2 mm offset reached on arrival. Second, with a clearance of 0.08 mm, an action error comparable to the teacher's own action is large for the task, even though the speed is now correct. We state both as likely explanations, not tested ones.

**Does contact force say where the hole is? (probe for Stage D).** We replayed the saved states of the 15 fine-tuned trials (5,204 samples, every 0.075 s from arrival to the timeout) and read the peg-fixture contact force; the reconstructed magnitude matches the recorded one (median ratio 1.00). The peg is in contact in 98% of these samples, with a median axial force of 0.35 N and a median lateral force of only 0.09 N, at a median 4.0 mm tip offset from the hole axis. The lateral force points toward the hole in 88% of samples (median cosine 0.81), but it also opposes the peg's own sliding velocity in 99% of samples (median cosine 0.89), and the peg drifts away from the hole (cosine of offset and velocity 0.90). When the peg is not drifting away (558 samples), the force points toward the hole only 29% of the time (median cosine -0.33). The lateral force magnitude is uncorrelated with the offset size (r = 0.03). We read this as friction against the fixture top, not information about the hole's position. Two limits apply: this is the force on the peg, whereas a hand load cell sees it only through the grasp (the peg slips a median 4.3 mm), and the probe covers the failure regime, where the peg is 2 to 10 mm off the axis on a flat surface. Force may carry information within the hole's capture range, which these trials never reach. The lateral error also accrues during the descent, before any contact (2.1 mm at arrival), so a contact-based correction would act after the fact.

What this does and does not show:

- It does **not** show insertion: there are no successes. The timeouts are not hovering: the peg reaches the entrance plane about 2 mm off the axis, against an 0.08 mm clearance, and is then pushed against the fixture top.
- H1 is supported for scale and not for precision. The per-frame comparison shows the oversized actions are gone (speed ratio 1.5, joint error 13 times lower), and the executed motion matches the teacher's sign and size. Direction accuracy is only moderate (cosine 0.82) and the joint error is close to that of predicting zero. The few-millimetre lateral error at arrival (median 2.1 mm, against 0.03 mm for the teacher) is a plausible consequence, which is an inference.
- The lower forces and absence of drops are consistent with smaller, steadier actions, but this is an inference. The per-frame comparison with the teacher (E5) on this checkpoint has not been run.
- The re-run of the original model gave different outcome counts from Section 4.3 (8 dropped peg, 3 force limit, 3 release requested, 1 timeout against 9, 1, 2, 3), with the same 0/15 success count. This is expected, because the policy is stochastic and its random state is not reset between runs. Counts of non-success outcomes from 15 trials should not be over-interpreted.

**Not done.** The per-frame comparison does not say how much of the sampling scatter averages out over the eight executed actions, and a repeated-sample measurement has not been run. E6 (speed-scale, 0.035 rad/s) was not run: its two Alpine attempts failed before any trial ran (the model server did not start in time, then a source file was missing on the cluster), and we did not resubmit it because the 3,000-step model already moves at about the teacher's speed. H2 therefore stays untested.

## 5. Limitations

- **Simulation only.** Nothing here establishes real-robot performance or hardware safety. Contact dynamics, sensing and camera appearance are simplified, and camera placement is not calibrated to DROID's.
- **Oracle teacher.** The demonstrations come from a controller with privileged knowledge of the hole's pose. They are not human demonstrations and may not transfer to settings without that information.
- **Narrow data.** The demonstrations vary by only ±0.05 mm and ±0.03°, with an identical starting pose, and show no recovery from error. This limits what any model trained on them can learn, and it makes the validation and test fixtures nearly identical to the training ones.
- **Small samples.** There are 15 trials per model, and the geometry groups hold between one and nine trials. The per-frame comparison uses one stochastic sample per frame.
- **Stochastic policy.** The policy's random state is not reset between trials, and repeated seeds measure within-server variation only.
- **Limited fine-tuning.** The first checkpoint saw 200 samples with the learning rate reaching only about 10% of its peak, and its failure should not be read as a limit of fine-tuning. The second saw 3,000 steps at batch size 4 (12,000 samples) on the same 20 demonstrations, with a single run and seed. It also failed, so the result concerns this data and recipe, not fine-tuning in general. Only the final checkpoint was kept, so we cannot say how behavior changed during training.
- **Synchronous inference.** The simulation pauses during inference, so latency effects are not represented.
- **Open-loop horizon and clipping.** The evaluator executes eight actions per query and limits joint speed, and both choices affect results. The speed-limit variants are diagnostics, not a tuned controller.
- **Baselines not re-run here.** The classical baseline numbers come from the recorded results in `results/stage_b_*.jsonl`. In the current Codespace (Python 3.14, MuJoCo 3.14.0) the regression test that runs the hybrid controller on seed 0 ends at the force limit instead of succeeding, and it does so at an earlier commit as well, so the failure is not a recent regression. We have not investigated it or re-run the baselines, and the hybrid 10/10 result should be read as that of the recorded runs.
- **Feasibility samples.** The teacher sweep in Section 3.3 uses four seeds per setting, and the recovery expert was tried on five runs; these show that data collection is possible, not how often it succeeds. The tilt-only limit (above 0.1°) is inferred from combined settings and was not measured separately.
- **Force probe scope.** The force analysis (Section 4.7) covers the failure regime of one checkpoint, with the force on the peg and not on a hand sensor. It does not say whether force helps within the hole's capture range.
- **Force termination.** The 5 N threshold is checked after a physics step and can be overshot, so reported peak forces can exceed it.

## Appendix A. Provenance of the reported results

| Result | Location |
|---|---|
| Classical baselines | `results/stage_b_evaluation.jsonl`, `results/stage_b_stress.jsonl` |
| Oracle demonstrations | `results/stage_c_oracle_v2/` (manifest and per-trial files) |
| Matched validation, 0.1 rad/s | `results/matched-validation-36597801/` |
| Speed cap, 0.035 rad/s | `results/speedcap-validation-36598585/` |
| Matched validation, 3,000-step checkpoint (E7, E8) | `results/matched-validation-36656667/` (reports only; copied from Alpine job 36656667) |
| Per-frame teacher comparison | `results/teacher-comparison-36598696/` |
| Per-frame teacher comparison, 3,000-step checkpoint | Alpine job 36657062, `results/teacher-comparison-36657062/` (`summary.json` files are committed; the per-frame `.npz` chunks used for the per-joint table are kept locally and not committed) |
| DROID normalization statistics | `results/norm_stats/norm_stats.json` |
| Geometry summaries | `summarize_trial_geometry.py` run on the reports above |
| Replay videos | `replay_pi05_video.py`, `render_demo_video.py` |
| Executed joint motion | `analyze_executed_motion.py` on the saved trajectories of `results/matched-validation-36656667/`, whose `.npz` files stay local and are not committed; the committed `report.json` files hold the trial results only |
| Contact-force probe | `probe_force_direction.py` on the same trajectories |
| Replay of one fine-tuned trial | `results/replay_36656667/finetuned_seed103_r2.mp4` |
| Teacher feasibility sweep, E9/E10 collectors | `sweep_teacher_feasibility.py`, `collect_scripted_teacher.py` (existing), `collect_perturbed_teacher.py`; the partial outputs `results/stage_c_e9_lateral5mm/` and `results/stage_c_e10_recovery/` are unfinished, uncommitted and unused. The sweep settings in Section 3.3 were run in two batches with an earlier version of the same code; the committed script reproduces one setting exactly |
| Sampling-noise measurement | `measure_sampling_noise.py`, `alpine_sampling_noise.slurm` (not run) |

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
