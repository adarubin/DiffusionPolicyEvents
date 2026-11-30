"""New study contract helpers; strict historical model/scoring validators intact."""
from pathlib import Path
import base64
import hashlib
import io
import json
import numpy as np

CAMERA = dict(amplitude_deg=.5, frequency_hz=5., seed=20261116, camera='agentview')


def audit_frozen(package, workspace):
    records = package['jitter_frozen_batch']
    assert len(records) == 250 and len({r['source_key'] for r in records}) == 250
    folder = Path(workspace) / 'frozen_initial'; folder.mkdir(exist_ok=False)
    result = {}
    for r in records:
        data = base64.b64decode(r['initial_npy_b64'], validate=True)
        assert hashlib.sha256(data).hexdigest() == r['initial_npy_sha256']
        value = np.load(io.BytesIO(data), allow_pickle=False)
        assert value.shape == (32,) and np.isfinite(value).all()
        assert value[10:12].tolist() == r['cube_xy_world_m']
        assert r['environment_seed'] == 8610000 + r['ood_group']
        assert r['policy_seed'] == 9610000 + r['ood_group']
        path = folder / (r['source_key'] + '.npy'); path.write_bytes(data)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == r['initial_npy_sha256']
        result[r['source_key']] = dict(record=r, path=str(path))
    return result


def validate_jitter_row(root, row, source):
    assert row['source_key'] == source['record']['source_key']
    assert row['camera_jitter'] == dict(CAMERA, adapter='camera-jitter-hook-v1')
    for field in ['training_seed', 'environment_seed', 'policy_seed', 'ood_group', 'ood_level', 'cube_xy_world_m']:
        assert row[field] == source['record'][field]
    artifacts = row['artifacts']
    initial = next(name for name in artifacts if Path(name).name == 'initial_state.npy')
    np.testing.assert_array_equal(np.load(Path(root)/initial, allow_pickle=False), np.load(source['path'], allow_pickle=False))
    audit_name = next(name for name in artifacts if Path(name).name == 'camera_jitter_audit.json')
    assert artifacts[audit_name] == row['camera_jitter_audit_sha256']
    audit = json.loads((Path(root)/audit_name).read_text())
    assert audit['recorded_schedule_sha256'] == row['camera_jitter_recorded_schedule_sha256']
    assert hashlib.sha256(json.dumps(audit['reads'], sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest() == audit['recorded_schedule_sha256']
    assert audit['spec'] == {k: CAMERA[k] for k in ['amplitude_deg', 'frequency_hz', 'seed']}
    reads = audit['reads']; assert len(reads) == 10*row['steps']+2
    assert all(r['status'] == 'COMPLETED' and r['camera'] == 'agentview' for r in reads)
    assert [r['timestamp_s'] for r in reads] == [0., 0.] + [i/200. for i in range(1,10*row['steps']+1)]
    return True
