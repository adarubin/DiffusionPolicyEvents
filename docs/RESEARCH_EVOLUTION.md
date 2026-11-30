# From an OOD failure to controlled improvements

**Adar Rubin · research snapshot: 30 November 2026**

This project investigates a practical Physical AI question: how does a robot policy
depend on what its visual representation makes observable? The task is simulated
RoboMimic Lift. RGB and synthetic Events condition the same compact Diffusion Policy
design. The work spans data reconstruction, sensor simulation, training, closed-loop
control, matched evaluation and evidence verification.

## 1. Establish the failure before proposing a fix

The original spatial study contains 1,500 episodes: two modalities × three trained
models × five initial-position bands × 50 matched reset/noise groups. Displacement is
**L-infinity XY offset from the reference center**, not distance to the camera.
The 0–3 cm band is the near-training reference. No change was made to the original
study when later experiments were added.

RGB achieved 541/750 sustained successes; Events achieved 219/750. The largest
absolute gap was in the intermediate 6–9 cm band: 134/150 versus 32/150.
At 12–18 cm both performed poorly. A smaller gap there does not mean Events recovered.

The original normal/dark 600-episode evaluation is a different, frozen study.
Its digital gain 0.25 result favors Events, whereas normal lighting favors RGB.
The color-family study is separate again. None of these denominators are pooled.

## 2. Hypothesis: access to cube-position evidence

A stationary external Events camera and a stationary cube can produce little direct
brightness-change evidence about the cube. Wrist/EE motion supplies another source
of evidence, but moving the initial cube can make its wrist view less useful.
The wrist camera is hypothesized to be a **major, not exclusive**, location cue.

We checked three complementary questions:

1. **External input collisions:** saved early external Events tensors were often
   exactly identical for different cube starting locations. Such a tensor alone
   cannot distinguish those locations; this is local to the checked observations.
2. **Wrist-region sensitivity:** masking the estimated cube region changed predicted
   action sequences more than a comparable control region in many checked cases.
   This demonstrates input sensitivity, not semantic recognition or task causation.
3. **Visibility:** failures also occurred when some of the cube was in the wrist frame.
   Therefore, being outside the frame cannot be the complete explanation. Visibility,
   usable event contrast, spatial detail and learned representation are different things.

An all-black initial Events observation is expected at a static start and also occurs
in-distribution. It is not by itself an explanation for the additional OOD decline.
Sparse Events do not universally contain less task information than RGB; the relevant
question is whether this representation exposes the cues needed for this task.

## 3. Active sensing: external-camera micro-motion

We simulated small, smooth rotations of **only the external policy camera**:

\[
\theta_x (t)=0.5^\circ\sin (2\pi\,5 t+\phi_x),\quad
\theta_y (t)=0.5^\circ\sin (2\pi\,5 t+\phi_y).
\]

Phases are deterministic hashes of camera/axis and the fixed schedule seed 20261116.
The amplitude is ±0.5 degrees on each local axis, not a random draw between 0 and 0.5.
Five hertz means five complete sinusoidal cycles per second. The camera pose is
updated at each 200 Hz render before V2E; this is geometric camera motion, not blur.
The baseline pose is restored after each complete guarded logical read. Robot/task
physics, wrist-camera pose and 20 Hz action control remain unchanged. This is a simulated
active-sensing intervention, not a calibrated physical vibration mechanism.

Original Events models with test-time jitter achieved 265/750 versus 219/750 without it.
Three freshly trained jitter models achieved 270/750. Retraining did not provide a
consistent descriptive advantage over adding jitter at test time.

In **one static scene**, a post-hoc 14×14 pixel box around the rendered cube contained
1,182 raw events over 0.4 s with jitter, versus 0 without jitter. This counts individual
timestamped brightness-change events, not 1,182 independent pixels.74 pixels were active.
The approximate box includes surroundings; its same-size table control was not
matched for event activity. This establishes cube-vicinity activity, not that cube
events caused the closed-loop improvement. A cube-localized closed-loop intervention
was not completed; it must not be described as a demonstrated causal mechanism.

## 4. Temporal representation:50,100 and 200 ms

Longer windows preserve a longer event history while retaining the **same 50 ms stride**,
two observation times and 20 Hz robot control. They do not reduce the action frequency.
Counts use positive/negative log-count channels; the last-event time surface retains
its original 50 ms decay constant. Startup history is not fabricated.

| Stage4 encoder, train+test jitter | Successes /750 | Rate |
|---|---:|---:|
|50 ms|270|36.00%|
|100 ms|284|37.87%|
|200 ms|289|38.53%|

The 200 ms-minus 50 ms differences by training seed were+21,−8,+6 successes.
Longer temporal support helped some cases but did not improve every seed or band.
All five bands, including 12–18 cm, are retained in the final comparison.

## 5. Adapt the visual encoder, not only its final stage

The baseline fine-tuned only ResNet18 Stage4. In the new arm, **all existing encoder
parameters** are trainable, along with the diffusion policy. BatchNorm running
statistics remain frozen; affine parameters can learn. Architecture size stays
**33,894,535 parameters**; enabling gradients does not add network capacity.
The original Stage4 recipe had 28,328,967 trainable parameters.

Training retains the same 200 demonstrations,160/40 split,7,460/1,806 overlapping train/val
windows,4,500 updates, microbatch 16×4 accumulation, AdamW policy LR 5 e−5 and encoder
LR 5 e−6,500-step warmup,10,000-step LR horizon, weight decay 1 e−6, and fixed EMA
evaluation. Fresh independent models use training seeds 42/43/44. Native preflights
checked nonzero early-layer gradients and actual parameter changes while protecting
BatchNorm statistics.

| Training seed | Stage4,50 ms+jitter | Full ResNet18,50 ms+jitter | Difference |
|---|---:|---:|---:|
|42|89/250|122/250|+33|
|43|87/250|115/250|+28|
|44|94/250|122/250|+28|
|**Total**|**270/750 (36.0%)**|**359/750 (47.9%)**|**+89 (+11.9 pp)**|

The aggregate improvement is present in all three training seeds. In the 0–3 cm band,
success rises from 114/150 (76.0%) to 140/150 (93.3%); the seed 42 pilot was 48/50 (96%).
This is the clearest replicated improvement among these completed development arms.

Combining full-encoder training with 200 ms achieved 358/750 versus 359/750 for full 50 ms.
Seed differences were+6,−5,−2. The combination did not supply a consistent additional
gain. A longer window and a better-adapted encoder should not be assumed additive.

## 6. Continue training: preserve state and evaluate fixed endpoints

The working hypothesis is that adapting an ImageNet-initialized visual representation
to Events may need more optimization. RGB success demonstrates that the shared design
can solve many tested cases; it does not prove the encoder is the sole bottleneck.

One accepted FullResNet 50 ms seed 42 model is continued from 4,500 updates. This restores
raw/EMA weights, AdamW moments/counters, scaler, RNG, sampler and the cumulative LR
schedule. The next research update is 4,501. The original parent is immutable.
A disposable actual-policy GPU next-update comparison passed bitwise equivalence.
Fixed 7,500 and 10,000 snapshots are kept separately from rolling and validation-best files.

| Band (cm) | RGB reference | Full 50 ms 4,500 | Full 50 ms 7,500 |
|---|---:|---:|---:|
|0–3|50/50 (100%)|48/50 (96%)|49/50 (98%)|
|3–6|50/50 (100%)|37/50 (74%)|43/50 (86%)|
|6–9|45/50 (90%)|24/50 (48%)|30/50 (60%)|
|9–12|24/50 (48%)|11/50 (22%)|17/50 (34%)|
|12–18|10/50 (20%)|2/50 (4%)|5/50 (10%)|
|**Total**|**179/250 (71.6%)**|**122/250 (48.8%)**|**144/250 (57.6%)**|

The 7,500 point improved all five band totals:35 previous failures became successes,
while 13 previous successes became failures, net +22 (+8.8 pp). The comparison uses the
same seed 42/cases, not the three-seed RGB aggregate. **The 10,000 evaluation is running
as of this snapshot; no final 10,000 result is published.** Interim peeks are not used
to choose an endpoint. No continuation results for seeds 43/44 are claimed.

## Interpretation and boundaries

The evidence supports investigating **both observability and representation/optimization**.
Jitter creates scene evidence; full-encoder adaptation gives a larger replicated gain;
longer training yields a promising single-seed improvement. This sequence does not
identify a unique causal mechanism. Both the encoder and policy learn during continuation.

Later work reuses exposed reset groups for exploratory development. It is not a new
untouched test set. Results condition on a small number of fixed models and a shared-reset
design. RGB uses the original Stage4/no-jitter recipe; comparing it with optimized Events
is a benchmark reference, not a controlled modality-only ablation. Physical event cameras,
sensor noise, other manipulation tasks and wall-clock real-time deployment remain untested.

See [evidence status](EVIDENCE_AND_REPRODUCIBILITY.md), the
[aggregate CSV](../results/robustness_20261130/spatial_ablation.csv) and
[implementation reference](../experiments/source_reference/README.md).
