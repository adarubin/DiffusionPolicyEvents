import unittest, numpy as np
from history200 import WindowHistory200, training_pair
class TestHistory(unittest.TestCase):
 def test_online_agrees_with_export_and_keeps_boundary(self):
  e=np.array([[.01,3,4,1],[.05,4,5,-1],[.10,5,6,1],[.15,6,7,-1]],np.float32)
  h=WindowHistory200();h.add(e[e[:,0]<np.float32(.1)]);a,b=h.windows(.1)
  x,y=training_pair(e,.1);np.testing.assert_array_equal(a,x);np.testing.assert_array_equal(b,y)
  h.add(e[(e[:,0]>=np.float32(.1))&(e[:,0]<=np.float32(.15))]);a,b=h.windows(.15);x,y=training_pair(e,.15)
  np.testing.assert_array_equal(a,x);np.testing.assert_array_equal(b,y)
 def test_real_stream_across_all_windows(self):
  with np.load('_codex_intake/jitter_20261116/recovered001/sensor_output/sensor_arrays.npz') as z:e=z['jitter_events']
  h=WindowHistory200(); prev=np.float32(0.)
  for i in range(1,9):
   t=np.float32(i*.05);h.add(e[(e[:,0]>=prev)&(e[:,0]<t)]);a,b=h.windows(float(t));x,y=training_pair(e,float(t));np.testing.assert_array_equal(a,x);np.testing.assert_array_equal(b,y);prev=t
if __name__=='__main__': unittest.main()
