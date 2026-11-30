"""Old-model+jitter episode entry only; nominal preflights remain untouched.

Requires original embedded modules in the same disposable payload directory.
No launch on import and no new-checkpoint/model-contract adaptation.
"""
import json
from pathlib import Path
import sys
import hashlib
import numpy as np
import ood_worker095
from camera_jitter import JitterSpec
from eval_camera_hook import install

base = ood_worker095.base
_initialize = base.initialize
_publish = base.publish_episode
_hook = None
SPEC = JitterSpec(amplitude_deg=.5, frequency_hz=5., seed=20261116)


def initialize(request, folder):
    global _hook
    ctx = _initialize(request, folder)
    if request['task'] == 'episode':
        assert request['modality'] == 'events'
        assert request['job']['modality'] == 'events'
        assert request['job']['training_seed'] in [42, 43, 44]
        # New package manager must require the frozen extraction/schedule and old
        # checkpoint identities before dispatch. No automatic model discovery.
        assert request['camera_jitter'] == dict(amplitude_deg=.5, frequency_hz=5., seed=20261116, camera='agentview')
        frozen = Path(request['frozen_initial_state'])
        assert hashlib.sha256(frozen.read_bytes()).hexdigest() == request['frozen_initial_state_sha256']
        expected = np.load(frozen, allow_pickle=False)
        assert expected.shape == (32,) and np.isfinite(expected).all()
        original_make = ctx['make_env']
        def make(seed):
            env = original_make(seed)
            try:
                np.testing.assert_array_equal(env.sim.get_state().flatten(), expected)
                return env
            except BaseException:
                env.close()
                raise
        ctx['make_env'] = make
        _hook = install(ctx, SPEC)
    return ctx


def publish(root, attempt, local, row):
    if _hook is not None:
        path = Path(local) / 'camera_jitter_audit.json'
        audit = _hook.save(path)
        row['camera_jitter_audit_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        row['camera_jitter_recorded_schedule_sha256'] = audit['recorded_schedule_sha256']
        row['camera_jitter'] = dict(amplitude_deg=.5, frequency_hz=5., seed=20261116,
                                    camera='agentview', adapter='camera-jitter-hook-v1')
        row['camera_jitter_logical_reads'] = len(_hook.audit)
    return _publish(root, attempt, local, row)


base.initialize = initialize
base.publish_episode = publish

if __name__ == '__main__':
    ood_worker095.resume_worker.main(json.loads(Path(sys.argv[1]).read_text()))
