"""Candidate shared offline/online 100 ms window implementation; unarmed."""
import numpy as np
from window100 import two_observations

def training_pair(events,end):
 return two_observations(events,end)
class WindowHistory100:
 def __init__(self):self.events=np.empty((0,4),np.float32);self.last_end=None
 def add(self,events):
  a=np.asarray(events,dtype=np.float32)
  if a.ndim!=2 or a.shape[1]!=4 or not np.isfinite(a).all():raise ValueError('expected finite Nx4')
  self.events=np.concatenate((self.events,a))
 def windows(self,end):
  if self.last_end is not None and end<=self.last_end:raise ValueError('time must increase')
  out=training_pair(self.events,end);self.events=self.events[self.events[:,0]>=np.float32(end-.100001)];self.last_end=end
  return out

