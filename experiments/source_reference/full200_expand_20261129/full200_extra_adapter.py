"""Compose accepted full50 trainability with accepted200ms representation."""
import hashlib
from fullfinetune_extra_adapter import build_full
from training_adapter import canonical
def build_full200(source_root,binding,seed):
 p=build_full(source_root,binding,seed);m=p['modules'];prior=p['code_sha256']
 def once(n,a,b):
  assert m[n].count(a)==1,(n,a)
  m[n]=m[n].replace(a,b)
 once('01_setup.py',"'event_window_ms': 50.0","'event_window_ms': 200.0")
 once('02_data.py','math.exp(-1)-1e-4','math.exp(-4)-1e-4')
 once('01_setup.py','artifacts/checkpoints/fullresnet50_20261127/events','artifacts/checkpoints/fullresnet200_20261128/events')
 once('01_setup.py','fullresnet50_jitter_fixed4500_20261127_v1','fullresnet200_jitter_fixed4500_20261128_v1')
 once('02_data.py','fullresnet50_events_fixed4500_seed','fullresnet200_events_fixed4500_seed')
 once('01_setup.py',prior,'__FULL200_SHA__')
 code=canonical(dict(amendment='fullresnet200_seed42_v1',modules=m,binding=p['binding'],seed=seed,prior_code_sha256=prior))
 once('01_setup.py','__FULL200_SHA__',code)
 p.update(code_sha256=code,module_sha256={n:hashlib.sha256(s.encode()).hexdigest()for n,s in m.items()})
 p['fullresnet_amendment'].update(window_ms=200,prior_code_sha256=prior,tau_s=.05,stride_ms=50)
 return p
