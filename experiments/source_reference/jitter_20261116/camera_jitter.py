"""Candidate sensory-only camera jitter; no simulator, training or launch on import.

MuJoCo camera quaternions are wxyz. Changes are relative to each camera's
unchanged local/body pose. The callback MUST be the entire guarded logical
read (three draws), never one native draw. Caller supplies acquisition time
and renderer-only simulator. This module does not change protected sources.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import math


@dataclass(frozen=True)
class JitterSpec:
    amplitude_deg: float = .5
    frequency_hz: float = 5.
    seed: int = 20261116

    def __post_init__(self):
        if not math.isfinite(self.amplitude_deg) or self.amplitude_deg < 0:
            raise ValueError('Amplitude must be finite and nonnegative')
        if not math.isfinite(self.frequency_hz) or self.frequency_hz <= 0:
            raise ValueError('Frequency must be finite and positive')
        if not isinstance(self.seed, int):
            raise ValueError('Seed must be an integer')


def angles_at(timestamp, camera_name, spec=JitterSpec()):
    """Bounded local X/Y radians, continuous in acquisition time; no shared RNG.

    Independent stable phases per camera/axis. Frequency and amplitude are
    candidate protocol parameters, not a calibrated physical sensor model.
    """
    if not math.isfinite(timestamp) or timestamp < 0:
        raise ValueError('Acquisition timestamp must be finite and nonnegative')
    amplitude = math.radians(spec.amplitude_deg)
    phases = []
    for axis in ('x', 'y'):
        key = f'camera-jitter-v1|{spec.seed}|{camera_name}|{axis}'.encode('utf8')
        unit = int.from_bytes(hashlib.sha256(key).digest()[:8], 'big') / 2**64
        phases.append(2 * math.pi * unit)
    return tuple(amplitude * math.sin(2*math.pi*spec.frequency_hz*timestamp + p) for p in phases)


def _multiply(a, b):
    w, x, y, z = map(float, a); v, i, j, k = map(float, b)
    return (w*v-x*i-y*j-z*k, w*i+x*v+y*k-z*j,
            w*j-x*k+y*v+z*i, w*k+x*j-y*i+z*v)


def local_quaternion(base, angle_x, angle_y):
    """q_base * q_x * q_y: incremental axes are local, never world axes."""
    values = tuple(map(float, base))
    if len(values) != 4 or not all(math.isfinite(x) for x in values + (angle_x, angle_y)):
        raise ValueError('Expected finite wxyz base and angles')
    norm = math.sqrt(sum(x*x for x in values))
    if norm == 0:
        raise ValueError('Base quaternion must be nonzero')
    if angle_x == angle_y == 0:
        return values  # Preserve original floating-point bytes for the no-op.
    qx = (math.cos(angle_x/2), math.sin(angle_x/2), 0., 0.)
    qy = (math.cos(angle_y/2), 0., math.sin(angle_y/2), 0.)
    result = _multiply(_multiply(tuple(x/norm for x in values), qx), qy)
    scale = math.sqrt(sum(x*x for x in result))
    return tuple(x/scale for x in result)


@contextmanager
def temporary_pose(sim, camera_ids, timestamp, spec=JitterSpec()):
    """Apply poses for one complete logical read; restore poses/derived data.

    `camera_ids` maps stable camera names to model camera indices. Call only
    after restoring/interpolating renderer state and before its guarded read.
    Each call derives from the baseline and restores it even on callback error.
    sim.forward() recomputes derived arrays; it never advances physics time.
    Native integration must verify qpos/qvel/time and derived camera restoration.
    """
    rotations = {name: angles_at(timestamp, name, spec) for name in camera_ids}
    if len(set(camera_ids.values())) != len(camera_ids):
        raise ValueError('Camera indices must be unique')
    for camera_id in camera_ids.values():
        if not isinstance(camera_id, int) or camera_id < 0 or camera_id >= len(sim.model.cam_quat):
            raise ValueError('Invalid camera index')
    if spec.amplitude_deg == 0 or not camera_ids:
        yield
        return
    saved = {i: (sim.model.cam_pos[i].copy(), sim.model.cam_quat[i].copy())
             for i in camera_ids.values()}
    try:
        for name, camera_id in camera_ids.items():
            sim.model.cam_quat[camera_id] = local_quaternion(saved[camera_id][1], *rotations[name])
        sim.forward()
        yield
    finally:
        for camera_id, (position, quaternion) in saved.items():
            sim.model.cam_pos[camera_id] = position
            sim.model.cam_quat[camera_id] = quaternion
        sim.forward()


def render_with_jitter(sim, camera_ids, timestamp, guarded_read, spec=JitterSpec()):
    with temporary_pose(sim, camera_ids, timestamp, spec):
        return guarded_read()
