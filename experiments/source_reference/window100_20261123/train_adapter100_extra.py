"""100ms training-engine candidate; unarmed and bound to a verified new dataset only."""
import copy,hashlib
from training_mountfix_adapter import build_engine
from training_adapter import canonical

def build_engine100(source_root,binding,seed):
 if seed not in (43,44):raise ValueError('only expansion seeds 43 and 44')
 p=copy.deepcopy(build_engine(source_root,binding,seed));m=p['modules'];oldid=p['code_sha256']
 def once(name,old,new):
  if m[name].count(old)!=1:raise ValueError('expected single guard anchor '+name+': '+old)
  m[name]=m[name].replace(old,new)
 once('01_setup.py',"'event_window_ms': 50.0", "'event_window_ms': 100.0")
 once('02_data.py','math.exp(-1)-1e-4','math.exp(-2)-1e-4')
 once('01_setup.py','artifacts/checkpoints/camera_jitter_20261116/events','artifacts/checkpoints/window100_20261123/events')
 once('02_data.py','camera_jitter_events_fixed4500_seed','window100_events_fixed4500_seed')
 once('01_setup.py',oldid,'__WINDOW100_CODE_SHA__')
 new=canonical(dict(amendment='window100_pilot_v1',modules=m,binding=p['binding'],prior_code_sha256=oldid,seed=seed))
 once('01_setup.py','__WINDOW100_CODE_SHA__',new)
 for name,source in m.items():compile(source,name,'exec')
 p.update(code_sha256=new,module_sha256={name:hashlib.sha256(s.encode()).hexdigest() for name,s in m.items()},window100_amendment={'window_ms':100,'tau_s':.05,'seed':seed,'prior_code_sha256':oldid,'scope':'prepared not executed'})
 return p
