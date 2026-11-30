"""Unarmed in-memory 100ms export candidate; not a training-ready dataset."""
import numpy as np
from window100 import event_tensor_100
CAMERAS=('agentview','robot0_eye_in_hand')
def derive_events100(raw, metadata):
 steps=np.asarray(metadata['control_steps']); timestamps=np.asarray(raw['timestamps'])
 if steps.ndim!=1 or not np.issubdtype(steps.dtype,np.integer) or len(steps)==0 or np.any(steps<2):raise ValueError('control steps must be integer >=2')
 if timestamps.ndim!=1 or len(timestamps)==0 or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps)<=0):raise ValueError('invalid source times')
 if np.any(steps/20.>timestamps[-1]+1e-8):raise ValueError('source does not cover observation times')
 out={k:np.asarray(v).copy() for k,v in metadata.items()}
 for camera in CAMERAS:
  events=np.asarray(raw[camera+'_events'])
  if events.ndim!=2 or events.shape[1]!=4 or not np.isfinite(events).all() or (len(events)>1 and np.any(np.diff(events[:,0]) < 0)):raise ValueError('invalid event stream')
  for suffix,off in [('previous',-1),('current',0)]:
   out[camera+'_'+suffix]=np.stack([event_tensor_100(events,(int(step)+off)/20.,(int(step)+off-2)/20.) for step in steps])
 return out

