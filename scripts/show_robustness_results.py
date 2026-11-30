"""Inspect accepted aggregate tables without a simulator, Torch or GPU."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results/robustness_20261130'
summary = json.loads((DATA/'summary.json').read_text())
for arm in summary['conditions']:
    k, n = arm['successes'], arm['trials']
    print(f"{arm['label']:<43} {k:3}/{n} ({100*k/n:5.2f}%)")
print('\nSeed42 continuation (250 matched cases):')
with (DATA/'continuation_seed42_250.csv').open(newline='') as f:
    for r in csv.DictReader(f):
        print(f"{r['band']:<14} RGB={r['rgb_original_success']:>3} 4500={r['events4500_success']:>3} 7500={r['events7500_success']:>3} /{r['n']}")
print('10000: RUNNING at publication snapshot; no final result.')
print('Counts/assignments inspection only. See docs/EVIDENCE_AND_REPRODUCIBILITY.md for audit boundaries.')
