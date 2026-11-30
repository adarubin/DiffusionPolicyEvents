"""Prepared worker for a single 100 ms seed42 model; never dispatch on import."""
import json
from pathlib import Path
import jitter_eval_worker
from eval_binding100 import bind_runtime_identity
from runtime_adapter100 import install as install100

base=jitter_eval_worker.base
_old_initialize=base.initialize
_old_guard=base.install_guard

def guarded_install100(context,folder):
 # Install before the acquisition guard so both primary and shadow streams
 # use 100 ms and the original dual-stream checks remain active.
 install100(context)
 return _old_guard(context,folder)

def initialize100(request,folder):
 if request.get('representation_window_ms')!=100 or request.get('training_seed')!=42:
  raise ValueError('Explicit single seed42 100ms request required')
 context=_old_initialize(request,folder)
 if context['CFG']['event_window_ms']!=100.0 or context['CFG']['time_surface_tau_s']!=.05:
  raise ValueError('100ms and original tau required')
 return context

def main(request):
 adapter=request['new_eval_adapter']
 if request.get('representation_window_ms')!=100 or request.get('training_seed')!=42:raise ValueError('Invalid 100ms request')
 bind_runtime_identity(base,adapter,42)
 jitter_eval_worker.ood_worker095.resume_worker.lighting_worker._original_publish=base.new_identity_publish_episode
 if request['task']=='new_model_preflight':
  from preflight100 import run
  return run(base,request,Path(request['output']))
 base.install_guard=guarded_install100
 base.initialize=initialize100
 return jitter_eval_worker.ood_worker095.resume_worker.main(request)

if __name__=='__main__':
 import sys;main(json.loads(Path(sys.argv[1]).read_text()))
