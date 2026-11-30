"""Candidate wrapper for original runtime; install only after original context is built."""
import numpy as np
from window200 import two_observations

def install(ctx):
 if ctx.get('_window200_installed'):raise ValueError('already installed')
 base=ctx['EventStream'];cams=tuple(ctx['CAMERAS'])
 class EventStream200(base):
  def windows(self,end):
   if self.last_frame_time is None or abs(self.last_frame_time-end)>=1e-8:raise ValueError('last frame mismatch')
   for cam in cams:
    events=self.pending[cam];self.previous[cam],self.current[cam]=two_observations(events,end)
    step=round(end*20);self.last_counts[cam]=int(np.sum((events[:,0]>=np.float32((step-1)/20.))&(events[:,0]<np.float32(step/20.))))
    self.pending[cam]=events[events[:,0]>=np.float32(end-.200001)]
   return self.previous,self.current
 ctx['EventStream']=EventStream200;ctx['_window200_installed']=True
 return EventStream200
