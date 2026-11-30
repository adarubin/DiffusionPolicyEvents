"""Check published evidence identities/counts and safe inspection artifacts. CPU/std-lib only."""
import ast
import csv
import hashlib
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'results/robustness_20261130'
read=lambda name:list(csv.DictReader((DATA/name).open(encoding='utf-8-sig',newline='')))
summary=json.loads((DATA/'summary.json').read_text())
rows=read('spatial_ablation.csv')
assert len(rows)==40
for arm in summary['conditions']:
    group=[r for r in rows if r['arm']==arm['arm']]
    assert len(group)==5 and len({r['band_cm'] for r in group})==5
    assert sum(int(r['successes']) for r in group)==arm['successes']
    assert sum(int(r['trials']) for r in group)==750
    for r in group:
        assert 0<=int(r['successes'])<=150 and int(r['trials'])==150
        assert abs(float(r['success_pct'])-int(r['successes'])/1.5)<1e-5
window=read('window_paired2250.csv')
assert len(window)==2250
assert len({(r['window_ms'],r['training_seed'],r['band'],r['environment_seed'],r['policy_seed']) for r in window})==2250
for ms,arm in [('50','events_stage4_50'),('100','events_stage4_100'),('200','events_stage4_200')]:
    matching=[r for r in window if r['window_ms']==ms]
    assert len(matching)==750
    assert sum(int(r['success']) for r in matching)==next(a['successes'] for a in summary['conditions'] if a['arm']==arm)
full=read('fullresnet50_paired750.csv')
assert len(full)==len({(r['seed'],r['band'],r['environment_seed'],r['policy_seed']) for r in full})==750
assert sum(int(r['Stage4']) for r in full)==270
assert sum(int(r['FullResNet18']) for r in full)==359
for seed,expected in [('42',122),('43',115),('44',122)]:
    assert sum(int(r['FullResNet18']) for r in full if r['seed']==seed)==expected
cont=read('continuation_paired250.csv')
assert len(cont)==len({(r['band'],r['environment_seed'],r['policy_seed']) for r in cont})==250
assert sum(int(r['step4500']) for r in cont)==122
assert sum(int(r['step7500']) for r in cont)==144
assert sum(int(r['step7500'])>int(r['step4500']) for r in cont)==35
assert sum(int(r['step7500'])<int(r['step4500']) for r in cont)==13
assert summary['continuation']['step10000_status']=='RUNNING_NO_FINAL_RESULT'
source=json.loads((ROOT/'experiments/source_reference/SOURCE_MANIFEST.json').read_text())
for entry in source['files']:
    p=ROOT/entry['path'];assert hashlib.sha256(p.read_bytes()).hexdigest()==entry['published_sha256'],p
    ast.parse(p.read_text(encoding='utf8'),filename=str(p))
nb=json.loads((ROOT/'notebooks/10_Inspect_Robustness_Ablations.ipynb').read_text())
for cell in nb['cells']:
    if cell['cell_type']=='code':
        assert cell['outputs']==[] and cell['execution_count'] is None
        ast.parse(''.join(cell['source']))
for doc in [ROOT/'README.md',ROOT/'docs/RESEARCH_EVOLUTION.md',ROOT/'docs/EVIDENCE_AND_REPRODUCIBILITY.md',ROOT/'experiments/source_reference/README.md']:
    text=doc.read_text(encoding='utf8')
    for target in re.findall(r'\]\(([^)]+)\)|\bsrc="([^"]+)"',text):
        target=next(x for x in target if x).split('#')[0]
        if not target or re.match(r'https?://|mailto:',target):continue
        assert (doc.parent/target).exists(),(doc,target)
release=json.loads((ROOT/'RESEARCH_RELEASE_20261130.json').read_text())
for entry in release['included_files']:
    content=(ROOT/entry['path']).read_bytes()
    assert len(content)==entry['bytes']
    assert hashlib.sha256(content).hexdigest()==entry['sha256'],entry['path']
print(f'PASS: 40 aggregate cells, 2250 window cases, 750 full-encoder pairs, 250 continuation pairs, {len(source["files"])} source hashes/ASTs, Notebook10 and local documentation links.')
print('This verifies the published release, not the outstanding independent external ZIP/per-step audits.')
