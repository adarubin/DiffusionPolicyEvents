"""Prospective render-only floor reflection experiment; no rollout permission."""
import numpy as np
MODES=('matte_floor0','matte_floor1','matte_floor2')
def apply_floor_profile(reflectance,floor_id,mode):
 assert mode in MODES
 before=np.asarray(reflectance).copy();assert abs(float(before[floor_id])-.01)<1e-8
 if mode.startswith('matte_floor'):reflectance[floor_id]=0.
 expected=before.copy()
 if mode.startswith('matte_floor'):expected[floor_id]=0.
 np.testing.assert_array_equal(reflectance,expected)
 return dict(mode=mode,floor_material='floorplane',floor_id=int(floor_id),before=float(before[floor_id]),after=float(reflectance[floor_id]),changed_indices=np.flatnonzero(before!=reflectance).tolist(),scope='Only floor material optical reflectance; MSAA4, geometry, physics, cameras, lights unchanged')
def judge(modes):
 assert tuple(m['mode']for m in modes)==MODES
 assert all(m['logical_reads']==2352 and m['state_unchanged_during_reads'] and m['context_offsamples']==4 and m['dither_after_reads']==[False] for m in modes)
 passed=all(m['rgb_max_abs_observed']<=1 and m['rgb_bound_violations']==0 for m in modes)
 return dict(decision='MATTE_CONFIRMATION_PASS'if passed else'MATTE_CONFIRMATION_FAILED',positive_control_reference='CTX-20261022-078-MATTE-FLOOR-TRACE-PASSED-RELEASED',policy_evaluation_authorized=False)
