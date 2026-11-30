"""Train-only event statistics with original estimator; isolated prototype."""
import numpy as np
from export100 import CAMERAS

def fit_event_stats(demos):
 state={c:{'n':0,'sum':np.zeros(3,np.float64),'square':np.zeros(3,np.float64)} for c in CAMERAS}
 for role,data in demos:
  if role not in ('train','validation'):raise ValueError('unknown dataset role')
  if role!='train':continue
  for c in CAMERAS:
   for suffix in ('previous','current'):
    v=np.asarray(data[c+'_'+suffix]);
    if v.dtype!=np.float32 or v.ndim!=4 or v.shape[1:]!=(3,84,84) or not np.isfinite(v).all():raise ValueError('bad event tensor')
    st=state[c];st['n']+=v.shape[0]*84*84
    st['sum']+=np.asarray([v[:,k].sum(dtype=np.float64) for k in range(3)])
    st['square']+=np.asarray([np.square(v[:,k],dtype=np.float64).sum() for k in range(3)])
 out={}
 for c,st in state.items():
  if not st['n']:raise ValueError('no training data')
  mean=st['sum']/st['n'];std=np.sqrt(np.maximum(st['square']/st['n']-mean*mean,0))
  out[c]={'mean':mean.astype(np.float32).tolist(),'std':np.maximum(std,1e-3).astype(np.float32).tolist(),'unclamped_std':std.tolist(),'pixels_per_channel':st['n']}
 return out
