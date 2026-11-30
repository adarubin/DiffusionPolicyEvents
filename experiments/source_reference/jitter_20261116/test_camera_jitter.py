import random
import unittest
from types import SimpleNamespace
import numpy as np
from camera_jitter import JitterSpec, angles_at, local_quaternion, render_with_jitter


class FakeSim:
    def __init__(self):
        self.model = SimpleNamespace(cam_pos=np.array([[1., 2., 3.], [4., 5., 6.]]),
                                     cam_quat=np.array([[.7071067811865476, 0., 0., .7071067811865476], [1., 0., 0., 0.]]))
        self.data = SimpleNamespace(qpos=np.array([.3]), qvel=np.array([.4]), time=1.,
                                    cam_xpos=self.model.cam_pos.copy(), cam_xmat=self.model.cam_quat.copy())
        self.calls = 0
    def forward(self):
        self.calls += 1
        self.data.cam_xpos[:] = self.model.cam_pos
        self.data.cam_xmat[:] = self.model.cam_quat


class CameraJitterTests(unittest.TestCase):
    def test_protocol_seed_independent_of_model_seeds(self):
        self.assertEqual(JitterSpec().seed, 20261116)

    def test_deterministic_smooth_without_shared_rng(self):
        py = random.getstate(); nr = np.random.get_state()
        spec = JitterSpec(seed=123)
        times = np.arange(201) / 200
        a = np.array([angles_at(t, 'agentview', spec) for t in times])
        np.testing.assert_array_equal(a, [angles_at(t, 'agentview', spec) for t in times])
        self.assertLessEqual(abs(a).max(), np.deg2rad(.5))
        self.assertLessEqual(abs(np.diff(a, axis=0)).max(), 2*np.deg2rad(.5)*np.sin(np.pi*5/200)+1e-14)
        self.assertEqual(py, random.getstate())
        for old, new in zip(nr, np.random.get_state()): np.testing.assert_equal(old, new)

    def test_local_axes_composition(self):
        # Base 90deg around Z: local X rotates into world Y.
        base = np.array([np.sqrt(.5), 0., 0., np.sqrt(.5)])
        q = local_quaternion(base, np.pi/2, 0.)
        np.testing.assert_allclose(q, [.5, .5, .5, .5], atol=1e-15)

    def test_guard_reads_hold_pose_and_restore_on_exception(self):
        sim = FakeSim(); pos = sim.model.cam_pos.copy(); quat = sim.model.cam_quat.copy()
        dpos = sim.data.cam_xpos.copy(); dmat = sim.data.cam_xmat.copy()
        seen = []
        def guarded():
            for _ in range(3): seen.append(sim.model.cam_quat.copy())
            self.assertFalse(np.array_equal(seen[0][0], quat[0]))
            np.testing.assert_array_equal(sim.model.cam_pos, pos)
            np.testing.assert_array_equal(sim.model.cam_quat[1], quat[1])
            raise RuntimeError('native read failure')
        with self.assertRaisesRegex(RuntimeError, 'native read failure'):
            render_with_jitter(sim, {'agentview': 0}, .005, guarded, JitterSpec())
        for q in seen: np.testing.assert_array_equal(q, seen[0])
        np.testing.assert_array_equal(sim.model.cam_pos, pos)
        np.testing.assert_array_equal(sim.model.cam_quat, quat)
        np.testing.assert_array_equal(sim.data.cam_xpos, dpos)
        np.testing.assert_array_equal(sim.data.cam_xmat, dmat)
        np.testing.assert_array_equal(sim.data.qpos, [.3]); np.testing.assert_array_equal(sim.data.qvel, [.4])
        self.assertEqual(sim.data.time, 1.)

    def test_zero_amplitude_exact_noop(self):
        sim = FakeSim(); original = sim.model.cam_quat.copy()
        self.assertEqual(render_with_jitter(sim, {'agentview': 0}, 0., lambda: 'ok', JitterSpec(amplitude_deg=0)), 'ok')
        self.assertEqual(sim.calls, 0)
        np.testing.assert_array_equal(sim.model.cam_quat, original)

    def test_no_cumulative_rotation_and_return_value(self):
        sim = FakeSim(); base = sim.model.cam_quat.copy(); poses=[]
        for _ in range(2):
            result = render_with_jitter(sim, {'agentview': 0}, .1, lambda: sim.model.cam_quat.copy(), JitterSpec())
            poses.append(result)
            np.testing.assert_array_equal(sim.model.cam_quat, base)
        np.testing.assert_array_equal(*poses)

    def test_invalid_time_rejected_before_render(self):
        for value in [-.1, float('nan'), float('inf')]:
            with self.assertRaises(ValueError): angles_at(value, 'agentview', JitterSpec())


if __name__ == '__main__': unittest.main()
