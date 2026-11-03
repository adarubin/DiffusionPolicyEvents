# Diffusion Policy RGB and Events

**Robot imitation learning with RGB and synthetic Events vision**  
Master's research project by **Adar Rubin** · [Personal GitHub](https://github.com/adarubin)

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Diffusion_Policy-EE4C2C?logo=pytorch&logoColor=white)
![Evaluation](https://img.shields.io/badge/Locked_evaluation-600_episodes-2b7a58)
![Replication](https://img.shields.io/badge/Training_replications-3_pairs-596579)

I built two vision-conditioned Diffusion Policies for robotic manipulation and studied how they behave when the visual input changes. The project covers demonstration processing, synthetic Events generation, paired model training, closed-loop simulation, evidence auditing and statistical reporting.

**What we found:** the RGB policy performed better in the normal Lift setting, while Events had an advantage under the tested digital darkening. A separate spatial out-of-distribution (OOD) study found substantially lower success for Events as the cube was moved away from the training region. These are simulator results using synthetic Events, not measurements from physical event cameras.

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

RGB drops 40 percentage points under darkening; Events changes by +2 points. Dark Events advantages are 26, 14 and 4 points across training seeds 42,43 and44. The primary dark difference has a **conditional 95% paired shared-reset bootstrap interval of [+2.67,+26.67] pp**. Normal contrast: [-38.00,-17.33] pp. These intervals condition on six fixed models and 50 shared reset/noise pairs; they do not represent training-population or physical-sensor uncertainty. There are three trained models per modality, not 150.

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
| Fine-tuning | Visual Stage4 trainable; earlier visual layers and BatchNorm running statistics frozen |
| Inputs | Two observation times; agentview and wrist cameras; 36D robot-only proprioception |
| Events | Positive polarity, negative polarity and time surface in 50 ms windows |
| Policy | SMALL conditional temporal U Net with FiLM, widths 128/256/512 |
| Action generation | 100-step FP32 DDPM; EMA checkpoint 4500; train-range x0 projection |
| Control | Predict 16 seven-dimensional actions; execute first 8 at 20 Hz, then replan (every 0.4 simulated seconds) |

Stage4-only applies to the visual encoders; the policy network also learns. Encoder weights are shared over time, but not across cameras or modalities. DINO was an initial alternative, not an evaluated baseline. Matching the encoder design controls a variable; it does not establish that either representation is optimally encoded.

## Engineering and research work

- Built the synchronized RGB/Events data pipeline from 200 demonstrations, with 160 training and 40 validation demonstrations.
- Reconstructed visual streams at 200 Hz from interpolated recorded states and generated synthetic Events with V2E. This is not recorded 200 Hz physics.
- Diagnosed incomplete late-demonstration coverage and implemented the TAIL export contract; retained the original development history and its limitations.
- Stabilized the paired training/inference contract, including frozen BatchNorm statistics, EMA handling and bounded action sampling.
- Evaluated three independent RGB/Events training pairs under matched reset/noise assignments.
- Independently rescored 600 episodes from 73,446 control rows and verified 9,204 core payloads, then reproduced the predeclared paired bootstrap and six figure sets.
- Published the analysis from Colab CPU without retraining or new simulation.

## Reproduce and inspect

### Inspect the included results without a GPU

```bash
python scripts/show_results.py
```

This reads the published summary tables; it does not claim to rerun the original simulations or repeat the step-level audit.

### Reproduce the full CPU analysis with the pinned evidence archive

```bash
pip install -r requirements-analysis.txt
python scripts/run_analysis.py --evidence /path/to/final_evaluation_core_evidence.zip --output analysis_outputs
```

The pinned core archive is an external research artifact and is not bundled in this public repository. Expected SHA256:

`e88a08e3552519567a90165d463737345ba9f04df1fcf1e15bbeb5914b8a8315`

Notebook09 is the canonical Colab CPU analysis/publication workflow. Training and simulation notebooks are research records requiring their documented Drive data/checkpoints and a compatible Colab runtime. **Do not Run all 00–09:** 00/01 are historical snapshots, 06 is a planned unexecuted sweep, 02–08 document completed stages, and 09 analyzes the completed evaluation. The public notebooks have outputs and account metadata removed, while cell sources remain unchanged; see [release provenance](RELEASE_PROVENANCE.json).

## Repository map

```text
notebooks/       Colab research notebooks 00 through 09
src/             Frozen evaluator reference modules
analysis/        Pinned CPU analysis engine
configs/         Actual frozen final evaluation protocol and freeze record
results/         Summary tables and six PNG/PDF figure pairs
assets/          Architecture, animated preview and full demonstration video
docs/            Supervisor progress report and editable report content
scripts/         Small CPU entry points for inspection and analysis
```

The original legacy D50 base YAML is intentionally not presented as the final D200 configuration. The final protocol in configs/ is the authoritative published evaluation contract. Datasets, checkpoint binaries, private conversation/context archives and credentials are not included.

## Progress and next questions

The locked lighting study, prospective color-family study and spatial OOD study are complete. A four-page short paper is in preparation. The spatial OOD mechanism remains an open research question; the exploratory analyses are not proof of causation. A more complex manipulation task such as Can is a possible future extension, not a completed result.

## Scientific scope

Current evidence is limited to simulated RoboMimic Lift, three fixed training replications per modality, the documented spatial and appearance settings, and synthetic noiseless V2E. The digital-darkening comparison uses gain 0.25. It does not establish physical Events-camera performance, a universal advantage for Events, or successful generalization to another task. Checkpoint identities are recorded; this public release is not a fresh audit of the original weight tensors or a complete Drive backup.

## References and acknowledgments

- [Diffusion Policy by Chi et al.](https://diffusion-policy.cs.columbia.edu/)
- [RoboMimic datasets and benchmark](https://robomimic.github.io/study/)
- [RoboSuite simulator](https://robosuite.ai/)
- [V2E by SensorsINI](https://github.com/SensorsINI/v2e)
- [Event-based Vision A Survey by Gallego et al.](https://arxiv.org/abs/1904.08405)

**Author:** Adar Rubin · [github.com/adarubin](https://github.com/adarubin)
