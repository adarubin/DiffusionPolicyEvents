"""Validate and collect durable completions from the exact same experiment."""
from pathlib import Path

def collect(root, protocol_hash, jobs, verify, activate, paired):
    root = Path(root)
    by_key = {job['key']: job for job in jobs}
    assert len(by_key) == len(jobs), 'Duplicate job keys'
    pointers = list((root / 'episodes').glob('*.json'))
    assert {p.stem for p in pointers} <= set(by_key), 'Unexpected completed pointer'
    rows = []
    for job in jobs:
        if not (root / 'episodes' / (job['key'] + '.json')).exists():
            continue
        activate(job['training_seed'])
        row = verify(root, protocol_hash, job)
        if row is None:
            raise ValueError('Invalid saved completion: ' + job['key'])
        paired(job, row, rows)
        rows.append(row)
    return rows
