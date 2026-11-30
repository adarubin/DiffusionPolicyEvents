"""Isolated sensing adapter; no engine/model/guard edits and no launch on import.

Install AFTER canonical guard installation. Historical advance_event_stream must
resolve get_observation from the same ctx dictionary (verified before binding).
Only repair_make_environment renderers are admitted; physical make_env is intact.
"""
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from camera_jitter import JitterSpec, angles_at, render_with_jitter


class CameraHook:
    def __init__(self, ctx, spec):
        if ctx.get('_camera_jitter_hook') is not None:
            raise ValueError('Camera hook already installed')
        self.ctx, self.spec = ctx, spec
        self.raw_read = ctx['get_observation']  # Entire already-guarded logical read.
        self.raw_advance = ctx['advance_event_stream']
        if self.raw_advance.__globals__ is not ctx:
            raise ValueError('advance_event_stream globals do not resolve this ctx')
        self.renderers, self.audit = [], []
        self.active = None
        original_factory = ctx['repair_make_environment']

        def factory(*args, **kwargs):
            env = original_factory(*args, **kwargs)
            self.renderers.append(env)
            return env

        ctx.update(repair_make_environment=factory, get_observation=self.observe,
                   advance_event_stream=self.advance, _camera_jitter_hook=self)

    def _registered(self, env):
        if not any(env is renderer for renderer in self.renderers):
            raise ValueError('Only separate factory-created renderer environments admitted')

    def observe_at(self, env, timestamp, purpose='explicit_source_read'):
        """Explicit source-generation hook; caller owns original acquisition time."""
        self._registered(env)
        stamp = float(timestamp)
        if not math.isfinite(stamp) or stamp < 0:
            raise ValueError('Invalid acquisition timestamp')
        sim = env.sim
        agent = int(sim.model.camera_name2id('agentview'))
        wrist = int(sim.model.camera_name2id('robot0_eye_in_hand'))
        if agent < 0 or wrist < 0 or agent == wrist:
            raise ValueError('Expected distinct external and wrist cameras')
        before = dict(qpos=np.asarray(sim.data.qpos).copy(), qvel=np.asarray(sim.data.qvel).copy(),
                      time=float(sim.data.time), cam_pos=np.asarray(sim.model.cam_pos).copy(),
                      cam_quat=np.asarray(sim.model.cam_quat).copy())
        row = dict(timestamp_s=stamp, purpose=purpose, camera='agentview', camera_id=agent,
                   angles_rad=list(angles_at(stamp, 'agentview', self.spec)), status='RUNNING')
        self.audit.append(row)
        def logical_read():
            row['base_camera_pos'] = before['cam_pos'][agent].tolist()
            row['base_camera_quat_wxyz'] = before['cam_quat'][agent].tolist()
            row['actual_camera_quat_wxyz'] = np.asarray(sim.model.cam_quat[agent]).tolist()
            row['actual_camera_world_pos'] = np.asarray(sim.data.cam_xpos[agent]).tolist()
            row['actual_camera_world_mat'] = np.asarray(sim.data.cam_xmat[agent]).tolist()
            return self.raw_read(env)
        try:
            result = render_with_jitter(sim, {'agentview': agent}, stamp,
                                       logical_read, self.spec)
            row['status'] = 'COMPLETED'
            return result
        except BaseException as exc:
            row.update(status='FAILED', error=repr(exc))
            raise
        finally:
            # Camera adapter restores even on native-read failure; don't relax guard.
            for name in ['qpos', 'qvel']:
                np.testing.assert_array_equal(getattr(sim.data, name), before[name])
            assert float(sim.data.time) == before['time']
            for name in ['cam_pos', 'cam_quat']:
                np.testing.assert_array_equal(getattr(sim.model, name), before[name])

    def observe(self, env):
        if self.active is not None:
            active = self.active
            if env is not active['renderer'] or active['count'] >= 10:
                raise ValueError('Unexpected renderer/read count inside control acquisition')
            sub = active['count'] + 1
            stamp = ((active['step'] - 1) * 10 + sub) / 200.
            result = self.observe_at(env, stamp, 'control_subframe')
            active['count'] = sub
            return result
        # Original initial stream feed and un-fed warmup both occur at t0. Never
        # silently infer a moving-stream timestamp from accumulated sim floats.
        if abs(float(env.sim.data.time)) > 1e-12:
            raise ValueError('Nonzero-time observation requires explicit acquisition timestamp')
        return self.observe_at(env, 0., 'initial_or_unfed_warmup')

    def advance(self, renderer, stream, a, b, step):
        self._registered(renderer)
        if self.active is not None or type(step) is not int or step < 1:
            raise ValueError('Invalid/nested control acquisition')
        self.active = dict(renderer=renderer, step=step, count=0)
        try:
            result = self.raw_advance(renderer, stream, a, b, step)
            if self.active['count'] != 10:
                raise ValueError('Original acquisition must have exactly10 logical subframe reads')
            return result
        finally:
            self.active = None

    def save(self, path):
        value = dict(version='camera-jitter-hook-v1', spec=asdict(self.spec),
                     guards_unchanged=True, external_camera_only=True,
                     reads=self.audit, scope='Observation adapter audit, not GPU/source gate proof')
        value['recorded_schedule_sha256'] = hashlib.sha256(json.dumps(self.audit, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf8')
        return value


def install(ctx, spec=JitterSpec()):
    return CameraHook(ctx, spec)
