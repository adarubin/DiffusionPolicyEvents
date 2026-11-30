# Evidence and reproducibility

The public repository separates the original locked evaluation from later development.
Original notebooks 00–09, media, protocols and results are preserved. New files are a
dated research release, not a replacement for earlier artifacts.

## What can be checked from a clean clone?

```bash
python scripts/show_results.py
python scripts/show_robustness_results.py
python scripts/validate_research_release.py
pip install -r requirements-figures.txt
python scripts/plot_robustness_ablations.py
```

The first three commands use the standard library and do not allocate a GPU, mount
Drive, load checkpoints or run a simulator. The plot command uses only the included
tables. Notebook 10 offers the same CPU-only evidence inspection interactively.

| Evidence | Public files | Verification boundary |
|---|---|---|
|Locked 600 normal/dark|`results/tables/`, original provenance|Original independent step rescoring and pinned core archive; full CPU analysis needs that external archive|
|Original spatial 1500|`results/spatial_ood_summary.json`|Previously validated main study; unchanged|
|Jitter comparison|`results/robustness_20261130/spatial_ablation.csv`|Accepted recorded counts; full archive audit not implied|
|50/100/200 ms|`window_paired2250.csv`|All 2250 CSV identities/counts/frozen assignments reconciled; one 250 episode complete archive audit, not every source archive|
|Full 50 ms|`fullresnet50_paired750.csv`, `full_encoder_per_seed.csv`|750 paired assignments/report counts reconciled; not certification of every underlying payload|
|Full 200 ms|`full_encoder_per_seed.csv`|750 aggregate report counts reconciled; independent audit of final 500 archive remains pending|
|Full 50 ms 7,500|`continuation_paired250.csv`, `continuation_seed42_250.csv`|All 250 unique durable stdout results reconcile with the completion report; independent full ZIP/per-step audit pending|
|Full 50 ms 10,000|`summary.json`|Running at publication snapshot; no final result|

`source_provenance.json` records hashes of the source records used for this release.
`experiments/source_reference/SOURCE_MANIFEST.json` records exact source origins and
published-byte hashes. Hashes support provenance; they do not turn a pending archive
audit into a completed one. The old `RELEASE_PROVENANCE.json` continues to describe
the original release only; the dated manifest describes these additions.

## Synthetic contract tests

Small contract tests exercise deterministic bounded camera motion, pose restoration
after a failed guarded read, and offline/online window-history parity:

```bash
pip install numpy
python -m unittest discover -s experiments/source_reference/jitter_20261116 -p test_camera_jitter.py
python -m unittest discover -s tests -p 'test_*.py'
```

These tests do not replace native rendering, model-quality or external archive audits.
Historical test files inside the source reference may require external recorded
fixtures; the commands above use only self-contained synthetic fixtures.

## Metric and paired design

Tables report sustained task success, not classification accuracy or validation loss.
The robot must satisfy the frozen success condition for ten consecutive 20 Hz control
observations within a 300-step horizon. All failures remain in denominators.
Each band combines 50 matched reset/noise groups and three trained models. The same
group is reused across conditions/bands.750 episodes are not 750 independent policies.
Conditional bootstrap intervals from the original study cannot be copied to new arms.
No new significance claim is made for the later descriptive comparisons.

## Running training or simulation

Readable implementation records include the jitter transform and renderer hook,
window constructors and train/runtime adapters, full-encoder gradient changes,
training reference, guarded evaluator, resumable episode manager, and full-state
continuation/parity checks. They are **not a turnkey installation**: original dataset
bindings, normalization manifests, model checkpoints, source fingerprints, simulator
assets and the pinned runtime are external. Build-time adapters require that exact
context; do not weaken identity gates or execute all reference files sequentially.

The successful continuation uses a matching native TeslaT4 runtime. The jitter-data
and initial jitter-training history also includes an L4 allocation; hardware identity
is preserved in the original execution records. No cross-device bitwise equivalence
or exact wall-clock reproducibility is claimed. Control 20 Hz describes simulated
action timing, not measured inference throughput.

## What is intentionally excluded?

Private chat/context archives, account credentials, OAuth records, personal machine
paths, internal workplace material, downloaded dependency environments, transient
authorization failures, large raw datasets and checkpoint tensors. The repository is
Adar Rubin's personal academic project. Authoring paths on a work computer do not
create a workplace affiliation. Paper/thesis drafts and private meeting materials
are not silently relabeled as an up-to-date publication.

Third-party components retain their upstream terms. See [credits](THIRD_PARTY.md).
This release does not introduce a blanket license over third-party code or data.
