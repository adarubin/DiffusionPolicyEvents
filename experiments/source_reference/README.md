# Inspectable implementation records

These files expose the research implementation rather than hiding it in packed
Colab cells. They are versioned **source references**, not a promise of a standalone
training package. Do not run all files in order. In particular, the numbered training
reference modules are designed to share a namespace inside the guarded original engine.

| Directory | What to inspect |
|---|---|
|`jitter_20261116/`|Deterministic sinusoidal camera quaternion perturbation; complete guarded reads; physical-state restoration; training/data bindings|
|`window100_20261123/`|100 ms event tensors,50 ms-stride observation history, normalization/export/runtime adapters|
|`window200_20261125/`|200 ms counterpart with the original 50 ms time-surface decay|
|`fullfinetune_20261127/`|Source-pinned full-ResNet gradient enablement and early-layer update checks; seed expansion|
|`full200_20261128/`, `full200_expand_20261129/`|Full-encoder 200 ms training and evaluation adapters|
|`full50_continuation_20261130/`|Full-state parent import, disposable GPU parity, fixed endpoint preservation and evaluation workflow|
|`training_reference/`|Original 12-module training math targeted by strict source-identity adapters|
|`evaluation_runtime/`|Exact logical modules carried by the continuation evaluator descriptor: contracts, renderer, input acquisition, scoring, durable pointers, resumption and reporting|

`training_driver_reference/` additionally preserves the exact training driver/adapter
dependency records carried by the continuation source package.

`SOURCE_MANIFEST.json` identifies original working-file or descriptor hashes and the
published UTF-8/LF bytes. Historical docstrings such as “candidate”, “prepared” or
“unarmed” are retained as source evidence; consult the dated results for actual
execution status. In particular, some per-seed source wrappers inherit historical
labels: use result/model ownership contracts, not an old display label, for identities.

External dependencies include the exact 200 demonstration data export, TRAIN-only
normalization, source manifests, checkpoint payloads, native renderer assets and pinned
Torch/torchvision/CUDA environment. Original relative artifact paths are deliberate
identity contracts. They are not files secretly bundled in this repository.

For usable CPU-only entry points, start with
[`scripts/show_robustness_results.py`](../../scripts/show_robustness_results.py) and
[Notebook 10 ](../../notebooks/10_Inspect_Robustness_Ablations.ipynb).
