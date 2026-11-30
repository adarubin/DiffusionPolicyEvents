"""100 ms candidate representation, offline prototype only; no original files changed."""
import numpy as np

def event_tensor_100(events, end, start=None):
    """Positive/negative log counts and last-event surface; [end-.1,end)."""
    e=np.asarray(events)
    if e.ndim!=2 or e.shape[1]!=4 or not np.isfinite(e).all() or not np.isfinite(end):
        raise ValueError('expected finite Nx4 (timestamp,x,y,polarity)')
    lo,hi=np.float32(end-.1 if start is None else start),np.float32(end)
    chosen=e[(e[:,0]>=lo)&(e[:,0]<hi)]
    out=np.zeros((3,84,84),dtype=np.float32)
    if not len(chosen):return out
    xy=chosen[:,1:3]; x=xy[:,0].astype(np.int64); y=xy[:,1].astype(np.int64)
    if not np.array_equal(xy,xy.astype(np.int64)) or np.any(x<0) or np.any(x>=84) or np.any(y<0) or np.any(y>=84) or not np.isin(chosen[:,3],[-1,1]).all():raise ValueError('invalid event')
    for ch,pol in [(0,1),(1,-1)]:
        mask=chosen[:,3]==pol; counts=np.zeros((84,84),np.float32);np.add.at(counts,(y[mask],x[mask]),1);out[ch]=np.log1p(counts)
    latest=np.full((84,84),-np.inf,np.float64);np.maximum.at(latest,(y,x),chosen[:,0]);valid=np.isfinite(latest)
    out[2,valid]=np.exp(-(hi-latest[valid])/.05)
    return out

def two_observations(events,end):
    """Previous/current 100ms windows ending 50ms apart. Startup has no fabricated events."""
    step=round(end*20)
    if abs(end-step/20.)>1e-6: raise ValueError('expected 20Hz control timestamp')
    return event_tensor_100(events,(step-1)/20.,(step-3)/20.),event_tensor_100(events,step/20.,(step-2)/20.)

