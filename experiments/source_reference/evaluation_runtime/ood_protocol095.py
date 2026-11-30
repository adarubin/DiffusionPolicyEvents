"""Frozen main107 batch protocol, no training or automatic retry."""
import copy,json,hashlib,math
from datetime import datetime,timezone
from panel095 import PANEL
WALL_SECONDS=35580
RELEASE_SECONDS=120
UNIT_CAP=16.0
MAX_RATE=1.5
MAX_ALLOCATION_SECONDS=300
FROZEN=json.dumps(PANEL,sort_keys=True,separators=(',',':'))

def conditions():
 return [dict(id='normal',kind='none',palette={},scene_transform='Unchanged normal scene plus declared matte floor profile',scope='No color/light change; cube initialXY only')]

def make_jobs(panel):
 if json.dumps(panel,sort_keys=True,separators=(',',':'))!=FROZEN:raise ValueError('Frozen main107 panel changed')
 condhash=hashlib.sha256(json.dumps(conditions()[0],sort_keys=True,separators=(',',':')).encode()).hexdigest();jobs=[]
 for p in panel['positions']:
  for seed in [42]:
   for modality in ['events']:
    jobs.append(dict(source_key=f"train{seed}__ood107__{p['level']}__{modality}_seed_{p['environment_seed']}",key=f"fullresnet50_continue10000_eval250__train{seed}__ood107__{p['level']}__{modality}_seed_{p['environment_seed']}",training_seed=seed,checkpoint_step=4500,stage='best',environment_seed=p['environment_seed'],policy_seed=p['policy_seed'],modality=modality,condition_id='normal',condition_hash=condhash,ood_group=p['group'],ood_level=p['level'],cube_xy_world_m=[p['cube_x_world_m'],p['cube_y_world_m']]))
 return jobs
def video_jobs(jobs):return [dict(j)for j in jobs if j['ood_group']==0]

def validate_native_gate(gate,now=None):
 now=now or datetime.now(timezone.utc);rate=float(gate['units_per_hour']);balance=float(gate['available_units'])
 age=(now-datetime.fromisoformat(gate['observed_utc'].replace('Z','+00:00'))).total_seconds();allocation=now.timestamp()-float(gate['allocation_epoch_seconds'])
 assert gate['native_rate_observed']is True and gate['active_sessions']==1
 assert all(math.isfinite(v)for v in[rate,balance,age,allocation])
 assert 0<rate<=MAX_RATE and balance>=UNIT_CAP and 0<=age<=300 and 0<=allocation<=MAX_ALLOCATION_SECONDS
 bound=(allocation+WALL_SECONDS+RELEASE_SECONDS)*rate/3600;assert bound<=UNIT_CAP
 return dict(wall_cap_seconds=WALL_SECONDS,release_seconds=RELEASE_SECONDS,allocation_seconds=allocation,whole_operation_bound_units=bound,native_rate=rate,native_balance=balance,observation_age_seconds=age)
