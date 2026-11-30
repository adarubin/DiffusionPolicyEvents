import sys, numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent));from window100 import event_tensor_100,two_observations
x=np.array([[0.01,3,4,1],[0.06,3,4,1],[0.09,8,2,-1],[0.1,3,4,1]],dtype=np.float32)
t=event_tensor_100(x,.1);assert np.isclose(t[0,4,3],np.log(3));assert np.isclose(t[1,2,8],np.log(2));assert np.isclose(t[2,4,3],np.exp(-(.1-.06)/.05))
a,b=two_observations(x,.1);assert np.isclose(a[0,4,3],np.log(2));assert np.array_equal(b,t)
assert np.count_nonzero(event_tensor_100(np.empty((0,4),np.float32),.05))==0
p=Path('_codex_intake/jitter_20261116/recovered001/sensor_output/sensor_arrays.npz')
with np.load(p) as z:
 e=z['jitter_events']; t=event_tensor_100(e,.2);n=int(((e[:,0]>=np.float32(.1))&(e[:,0]<np.float32(.2))).sum());assert round(float(np.expm1(t[:2]).sum()))==n;print('PASS synthetic boundaries/empty/surface; real static scene 100ms events:',n,'active pixels:',np.count_nonzero(t[2]))
