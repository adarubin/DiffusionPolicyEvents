"""Bounded renderer diagnostic, not an evaluation protocol."""
import hashlib,math,time
import numpy as np
WALL_SECONDS=900
RELEASE_SECONDS=60
UNIT_CAP=.5

def checked_asset(root,relative,expected):
 root=root.resolve();target=(root/relative).resolve()
 assert target.is_relative_to(root),'Asset path escaped verified root'
 key=target.relative_to(root).as_posix()
 verify_bytes(target.read_bytes(),expected[key])
 return target

def save_checkpoint(folder,name,rows,frames,read_ids):
 assert len(read_ids)==len(frames)
 import csv,os
 folder.mkdir(exist_ok=True)
 if not rows:return
 table=folder/(name+'_reads.csv');temporary=folder/(name+'_reads.csv.tmp')
 with temporary.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 os.replace(temporary,table)
 target=folder/(name+'_native_draws.npz');temporary=folder/(name+'_native_draws.npz.tmp')
 with temporary.open('wb') as f:np.savez_compressed(f,frames=np.asarray(frames),sampled_read_ids=np.asarray(read_ids,dtype=np.int64))
 os.replace(temporary,target)

def verify_bytes(data,expected):
 assert hashlib.sha256(data).hexdigest()==expected,'Input SHA mismatch'
 return data

def validate_gate(gate,now=None):
 now=time.time() if now is None else now
 rate=float(gate['rate']);balance=float(gate['balance']);age=now-float(gate['observed_utc_seconds'])
 assert math.isfinite(rate) and 0<rate<=1.15,'Native rate outside reviewed ceiling'
 assert math.isfinite(balance) and balance>=4,'Native balance insufficient'
 assert 0<=age<=300,'Native observation stale or future'
 allocation_age=now-float(gate['allocated_utc_seconds'])
 assert age<=allocation_age<=300,'Allocation start must be observed and no more than five minutes old'
 assert gate['active_sessions']==1 and gate['gpu']=='Tesla T4','Require one T4 only'
 maximum=(WALL_SECONDS+RELEASE_SECONDS+allocation_age)*rate/3600
 assert maximum<=UNIT_CAP
 return {'maximum_units':maximum,'native_observation_age_seconds':age,'prior_pilot_reserve_units':1,'total_pilot_cap_units':4}

def observation_sequence(states,interpolator):
 assert states.shape==(236,32) and np.isfinite(states).all()
 np.testing.assert_allclose(states[:,0],np.arange(236)/20,atol=1e-7,rtol=0)
 sequence=[{'source_index':None,'timestamp':None,'state':states[0].copy()},
           {'source_index':0,'timestamp':0.,'state':states[0].copy()}]
 for i in range(1,236):
  for sub in range(1,11):
   index=(i-1)*10+sub
   s=states[i].copy() if sub==10 else interpolator(states[i-1],states[i],sub/10)
   sequence.append({'source_index':index,'timestamp':index/200,'state':s})
 return sequence
