# Diffusion Policy with RGB & Event Vision

**Physical AI · robot imitation learning · active event sensing · visual representation learning**
Master's research project by **Adar Rubin** · [Personal GitHub](https://github.com/adarubin)

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Diffusion_Policy-EE4C2C?logo=pytorch&logoColor=white)
![Evaluation](https://img.shields.io/badge/Original_spatial_study-1%2C500_episodes-2b7a58)
![Ablations](https://img.shields.io/badge/Development-750_episodes_per_arm-167e87)
![Replication](https://img.shields.io/badge/Training_replications-3_pairs-596579)

I built two vision-conditioned Diffusion Policies for robotic manipulation and studied how they behave when the visual input changes. The project covers demonstration processing, synthetic Events generation, paired model training, closed-loop simulation, evidence auditing and statistical reporting.

**Can a robot act reliably when its visual input describes change rather than appearance?** I investigated why an Events-conditioned Diffusion Policy loses spatial robustness, then tested active camera sensing, temporal history, full visual-encoder adaptation and longer training under matched closed-loop evaluation.

**Key result:** training all ResNet18 layers improved Events success from **76.0% to 93.3% in the 0–3 cm band**, across three fixed training seeds, with the same 50 ms+jitter recipe and 4,500 updates. Across all five bands, success rose from 270/750 to 359/750. A subsequent single-seed continuation to 7,500 updates reached 144/250 (57.6%), versus 122/250 (48.8%) at 4,500. The 10,000-update evaluation is still running in this dated snapshot.

The original RGB/Events comparison, darkening results, color study and OOD failure remain visible below. These are **simulator results with synthetic Events**, not physical event-camera measurements. [Research narrative](docs/RESEARCH_EVOLUTION.md) · [Evidence and reproduction](docs/EVIDENCE_AND_REPRODUCIBILITY.md) · [Implementation records](experiments/source_reference/README.md)

![Matched robustness experiments](assets/robustness/robustness_overview.png)

*Later ablations reuse previously exposed reset groups. Curves are descriptive rates over three fixed models; the full-encoder results do not establish RGB parity or a unique causal mechanism.*

[**Watch lighting and color examples (2:22)**](assets/research_gallery/lighting_and_color_full.mp4) · [**Watch spatial OOD examples (10:20)**](assets/research_gallery/spatial_ood_batch1_full.mp4) · [**Architecture**](#architecture) · [**Results**](#results-across-the-locked-600-episodes)

## See RGB and Events in action

The animations are short excerpts from recorded simulations; follow the video links for full selected episodes, including successes and failures. Each panel shows the **external observer view on the left**, with the **policy’s external camera and wrist camera on the right**. RGB panels show images; Events panels visualize positive, negative and time-surface channels. Videos play at 0.5× simulated time.

<table>
<tr><th>Condition</th><th>RGB</th><th>Events</th></tr>
<tr><td>Normal</td><td><img src="assets/research_gallery/normal_rgb.gif" alt="RGB, normal condition" width="480"></td><td><img src="assets/research_gallery/normal_events.gif" alt="Events, normal condition" width="480"></td></tr>
<tr><td>Digital darkening</td><td><img src="assets/research_gallery/dark_rgb.gif" alt="RGB, digital darkening" width="480"></td><td><img src="assets/research_gallery/dark_events.gif" alt="Events, digital darkening" width="480"></td></tr>
<tr><td>Bold blue / yellow appearance</td><td><img src="assets/research_gallery/color_rgb.gif" alt="RGB, blue and yellow appearance" width="480"></td><td><img src="assets/research_gallery/color_events.gif" alt="Events, blue and yellow appearance" width="480"></td></tr>
<tr><td>Spatial OOD: cube 12–18 cm from the reference center</td><td><img src="assets/research_gallery/spatial_rgb.gif" alt="RGB, extreme cube position" width="480"></td><td><img src="assets/research_gallery/spatial_events.gif" alt="Events, extreme cube position" width="480"></td></tr>
</table>

The animations show selected excerpts, not aggregate performance. The lighting/color video is an illustrative selection made after outcomes; the OOD video shows preselected batch-one examples and is not the complete 1,500-trial study. Examples and their file hashes are documented in [gallery provenance](assets/research_gallery/PROVENANCE.md).

## Results across the locked 600 episodes

| Condition | RGB sustained success | Events sustained success | Events minus RGB |
|---|---:|---:|---:|
| Normal | **148/150 · 98.67%** | 107/150 · 71.33% | -27.33 pp |
| Digital darkening gain 0.25 | 88/150 · 58.67% | **110/150 · 73.33%** | **+14.67 pp** |

![Success by training replication and condition](assets/01_success_by_training_seed.png)

RGB drops 40 percentage points under darkening; Events changes by +2 points. Dark Events advantages are 26, 14 and 4 points across training seeds 42,43 and 44. The primary dark difference has a **conditional 95% paired shared-reset bootstrap interval of [+2.67,+26.67] pp**. Normal contrast: [-38.00,-17.33] pp. These intervals condition on six fixed models and 50 shared reset/noise pairs; they do not represent training-population or physical-sensor uncertainty. There are three trained models per modality, not 150.

**Metric:** cube height above the table exceeds 0.04 m for 10 consecutive 20 Hz control steps. Evaluation horizon: 300 steps. All 12 groups are reported; no final-seed tuning or successful-seed substitution.

## Spatial OOD: moving the initial cube

A separate study evaluated **1,500 episodes** across five bands of initial cube XY displacement, two modalities and three fixed training-seed pairs. Each band has 150 episodes per modality, using 50 shared reset groups. The bands use L-infinity distance: the largest absolute XY offset from the reference center.

| Cube displacement | RGB sustained success | Events sustained success |
|---|---:|---:|
| 0–3 cm | 150/150 · 100.0% | 107/150 · 71.3% |
| 3–6 cm | 148/150 · 98.7% | 78/150 · 52.0% |
| 6–9 cm | 134/150 · 89.3% | 32/150 · 21.3% |
| 9–12 cm | 82/150 · 54.7% | 1/150 · 0.7% |
| 12–18 cm | 27/150 · 18.0% | 1/150 · 0.7% |

The Events policy declines sharply; RGB also declines in the wider bands. These rates are conditional on the three fixed training pairs and shared resets, not 150 independently trained models. Initial observation and camera-visibility analyses suggest possible information limitations but do not establish a causal explanation. [Machine-readable results and conditional intervals](results/spatial_ood_summary.json).

## Improving Events robustness

**Completed development snapshot · 30 November 2026**

The follow-up work asks whether the failure comes from **limited visual evidence, the learned encoder, or optimization**. These are complementary hypotheses, not a proven decomposition.

### Active sensing: make static scene structure generate Events

The external camera rotates sinusoidally by **±0.5° on each of two local axes at 5 Hz**, with fixed deterministic phases. Its pose updates at each 200 Hz render before V2E. This is simulated micro-motion, not image blur; robot physics and the wrist camera stay unchanged.

|50 ms Stage4 model condition|Successes across five bands|
|---|---:|
|Original Events, no jitter|219/750 (29.2%)|
|Original Events, test-time jitter only|265/750 (35.3%)|
|Fresh Events training and testing with jitter|270/750 (36.0%)|

Jitter increased counts in every band; retraining on jitter did not add a consistent advantage. A single static-scene check found 1,182 raw events in an approximate cube-vicinity box over 0.4 s, versus 0 without jitter. This confirms new sensory activity, **not that cube events caused the task improvement**.

### Temporal history and encoder adaptation

Longer windows retain the 50 ms observation stride and 20 Hz action control. With Stage4-only training and jitter, 50/100/200 ms produced 270/284/289 successes per 750. Gains were small and not consistent across training seeds.

Enabling **all ResNet18 parameter gradients** had a larger replicated effect: seed 42/43/44 improved from 89/87/94 to 122/115/122 successes per 250. BatchNorm running statistics stayed frozen. The diffusion policy also trained; network size remained **33.89 M parameters**.

| XY band (cm) | RGB reference | Events original | Events Stage4+jitter | Events full 50 ms+jitter | Events full 200 ms+jitter |
|---|---:|---:|---:|---:|---:|
| 0–3 | 150/150 (100.0%) | 107/150 (71.3%) | 114/150 (76.0%) | 140/150 (93.3%) | 137/150 (91.3%) |
| 3–6 | 148/150 (98.7%) | 78/150 (52.0%) | 90/150 (60.0%) | 111/150 (74.0%) | 111/150 (74.0%) |
| 6–9 | 134/150 (89.3%) | 32/150 (21.3%) | 45/150 (30.0%) | 69/150 (46.0%) | 66/150 (44.0%) |
| 9–12 | 82/150 (54.7%) | 1/150 (0.7%) | 15/150 (10.0%) | 31/150 (20.7%) | 34/150 (22.7%) |
| 12–18 | 27/150 (18.0%) | 1/150 (0.7%) | 6/150 (4.0%) | 8/150 (5.3%) | 10/150 (6.7%) |
| **All bands** | **541/750 (72.1%)** | **219/750 (29.2%)** | **270/750 (36.0%)** | **359/750 (47.9%)** | **358/750 (47.7%)** |

RGB is the original Stage4/no-jitter reference. All optimized Events arms use jitter; this table compares tested systems, not modality alone. Every arm retains all five bands and three fixed training seeds. [All eight arms and exact percentages](results/robustness_20261130/spatial_ablation.csv).

![Window length and encoder adaptation](assets/robustness/window_and_encoder.png)

Full 200 ms achieved 358/750 versus 359/750 for Full 50 ms. Combining a longer history with full-encoder adaptation did **not** provide a consistent additional gain.

### Longer training: fixed checkpoints, full-state continuation

One Full 50 ms+jitter model (seed 42) was continued from 4,500 updates with optimizer, EMA, RNG, sampler and cumulative LR schedule restored. An actual-GPU next-update parity check passed. The parent remains unchanged; 7,500 and 10,000 are fixed endpoints, not validation-best choices.

|Same 250 cases, seed 42|RGB reference|Events 4,500|Events 7,500|
|---|---:|---:|---:|
|Sustained successes|179/250 (71.6%)|122/250 (48.8%)|**144/250 (57.6%)**|

The 7,500 point improves all five band totals, net +22 successes (+8.8 pp), with 35 gained and 13 lost cases. **10,000 evaluation: RUNNING as of 30 November 2026; final result pending.** This one-seed development result supports longer optimization, without proving the encoder is the only bottleneck.

![Fixed-checkpoint continuation](assets/robustness/continuation_seed42.png)

**Evidence status:** completed reports and paired counts are reconciled to the extent documented; some full archive/per-step audits remain pending, particularly final Full200 final 500-episode archive and continuation 7,500. [Exact audit boundaries](docs/EVIDENCE_AND_REPRODUCIBILITY.md). No synthetic confidence intervals or unmeasured speed claims are added.

## Bold-color appearance study

In a separate prospective 300-episode color-family study, RGB succeeded in 68/150 episodes and Events in 84/150 across a fixed mix of green–magenta, blue–yellow and orange–blue appearances. Per-palette results were 23/51 vs 26/51, 27/51 vs 40/51 and 18/48 vs 18/48, respectively (RGB vs Events). These are separate conditions and are not pooled with the lighting or spatial studies.

## Training budget and learning curves

![Recorded validation learning curves](results/training/validation_learning_curves.png)

The final policies were compared under an equal **4500 optimizer-update budget**, equivalent to about **38.6 passes through the training windows**. An audit of all six archived training histories found that every model still achieved its best observed validation loss at the final update. The last 500 updates reduced validation epsilon-MSE by **0.465%–0.714%**. Improvement slowed, but these logs do **not** establish convergence or that further training would be useless. Validation loss is not a curve of robot success.

See the [training-budget review](docs/TRAINING_BUDGET_REVIEW.md), [six-run summary](results/training/training_budget_summary.csv) and [source audit](results/training/TRAINING_HISTORY_AUDIT.json). This read-only CPU audit adds no training, rollouts or GPU use. A separate matched seed-42 continuation and development screen were later completed; they do not alter the original final models or the locked 600 results.

To regenerate the figures from the included logs:

```bash
python scripts/plot_training_curves.py
```

## Architecture

![Architecture of the independently trained policies](assets/architecture.png)

Both policies use the same design, with independently trained weights:

| Component | Configuration |
|---|---|
| Visual encoder | Two ResNet18 encoders per policy, one per camera, initialized from ImageNet |
| Fine-tuning | Original: Stage4 only. New ablations: all encoder parameters trainable; BatchNorm running statistics frozen in both |
| Inputs | Two observation times; agentview and wrist cameras; 36D robot-only proprioception |
| Events | Positive/negative log counts and time surface; 50 ms baseline, 100/200 ms ablations |
| Policy | SMALL conditional temporal U Net with FiLM, widths 128/256/512 |
| Action generation | 100-step FP32 DDPM; EMA checkpoint 4500; train-range x0 projection |
| Control | Predict 16 seven-dimensional actions; execute first 8 at 20 Hz, then replan (every 0.4 simulated seconds) |

Stage4-only describes the original visual baseline; the later full-encoder arm also enables earlier visual-layer gradients. The policy network learns in both recipes. Encoder weights are shared over time, but not across cameras or modalities. DINO was an initial alternative, not an evaluated baseline. Matching the encoder design controls a variable; it does not establish that either representation is optimally encoded.

## Engineering and research work

The pipeline connects sensor-level interventions to closed-loop behavior rather than relying on image metrics alone.


- Built the synchronized RGB/Events data pipeline from 200 demonstrations, with 160 training and 40 validation demonstrations.
- Reconstructed visual streams at 200 Hz from interpolated recorded states and generated synthetic Events with V2E. This is not recorded 200 Hz physics.
- Diagnosed incomplete late-demonstration coverage and implemented the TAIL export contract; retained the original development history and its limitations.
- Stabilized the paired training/inference contract, including frozen BatchNorm statistics, EMA handling and bounded action sampling.
- Evaluated three independent RGB/Events training pairs under matched reset/noise assignments.
- Independently rescored 600 episodes from 73,446 control rows and verified 9,204 core payloads, then reproduced the predeclared paired bootstrap and six figure sets.
- Published the original frozen analysis from Colab CPU without changing its models or simulations.
- Implemented deterministic active-camera sensing, matching offline/online event history, and source-pinned full-encoder ablations.
- Built resumable episode queues with durable completion pointers, artifact hashes, failure preservation and explicit runtime-release checks.
- Continued a full training state under immutable parent lineage, verified native next-update parity, and evaluated fixed checkpoints on matched cases.

## Reproduce and inspect

### Inspect the included results without a GPU

```bash
python scripts/show_results.py
python scripts/show_robustness_results.py
python scripts/validate_research_release.py
```

This reads the published summary tables; it does not claim to rerun the original simulations or repeat the step-level audit.

### Reproduce the full CPU analysis with the pinned evidence archive

```bash
pip install -r requirements-analysis.txt
python scripts/run_analysis.py --evidence /path/to/final_evaluation_core_evidence.zip --output analysis_outputs
```

The pinned core archive is an external research artifact and is not bundled in this public repository. Expected SHA256:

`e88a08e3552519567a90165d463737345ba9f04df1fcf1e15bbeb5914b8a8315`

Notebook 09 is the canonical Colab CPU analysis/publication workflow. Training and simulation notebooks are research records requiring their documented Drive data/checkpoints and a compatible Colab runtime. **Do not Run all 00–09:** 00/01 are historical snapshots, 06 is a planned unexecuted sweep, 02–08 document completed stages, and 09 analyzes the completed evaluation. The public notebooks have outputs and account metadata removed, while cell sources remain unchanged; see [release provenance](RELEASE_PROVENANCE.json).

## Repository map

```text
notebooks/       Original research notebooks 00–09; CPU evidence-inspection Notebook10
src/             Frozen original evaluator reference modules
experiments/     Readable jitter/window/encoder/continuation implementation records
analysis/        Pinned CPU analysis engine
configs/         Actual frozen final evaluation protocol and freeze record
results/         Summary tables and six PNG/PDF figure pairs
assets/          Architecture, animated preview and full demonstration video
docs/            Supervisor progress report and editable report content
scripts/         Small CPU entry points for inspection and analysis
```

The original legacy D50 base YAML is intentionally not presented as the final D200 configuration. The final protocol in configs/ is the authoritative published evaluation contract. Datasets, checkpoint binaries, private conversation/context archives and credentials are not included.

## Progress and next questions

The original lighting, color and spatial studies are complete. Follow-up sensing, temporal-window and encoder ablations are documented above. The completed 7,500 point is promising; the 10,000 evaluation is still running in the 30 November snapshot. The exact OOD mechanism remains open, and later comparisons are exploratory on exposed cases. A short-paper draft and thesis work are in progress; no accepted publication, physical-robot deployment or completed Can experiment is claimed.

## Scientific scope

Current evidence is limited to simulated RoboMimic Lift, three fixed training replications per modality, the documented spatial and appearance settings, and synthetic noiseless V2E. The digital-darkening comparison uses gain 0.25. It does not establish physical Events-camera performance, a universal advantage for Events, or successful generalization to another task. Checkpoint identities are recorded; this public release is not a fresh audit of the original weight tensors or a complete Drive backup.

## References and acknowledgments

- [Diffusion Policy by Chi et al.](https://diffusion-policy.cs.columbia.edu/)
- [RoboMimic datasets and benchmark](https://robomimic.github.io/study/)
- [RoboSuite simulator](https://robosuite.ai/)
- [V2E by SensorsINI](https://github.com/SensorsINI/v2e)
- [Event-based Vision A Survey by Gallego et al.](https://arxiv.org/abs/1904.08405)

**Author:** Adar Rubin · [github.com/adarubin](https://github.com/adarubin)
