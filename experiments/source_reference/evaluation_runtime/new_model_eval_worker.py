"""Actual new-model worker, no default lineage/model fallback."""
import hashlib
import json
from pathlib import Path
import sys
import jitter_eval_worker
from new_model_eval_binding import bind_runtime_identity

base=jitter_eval_worker.base


def main(request):
    adapter=request['new_eval_adapter']
    assert adapter['binding']['dataset_id'].startswith('camera_jitter200_')
    bind_runtime_identity(base,adapter,request['training_seed'])
    # Keep all jitter, reset and lighting wrappers; replace only their captured
    # innermost persistence function with the matching new-model contract.
    jitter_eval_worker.ood_worker095.resume_worker.lighting_worker._original_publish = base.new_identity_publish_episode
    if request['task']=='new_model_preflight':
        from new_model_preflight import run
        return run(base,request,Path(request['output']))
    return jitter_eval_worker.ood_worker095.resume_worker.main(request)


if __name__=='__main__':main(json.loads(Path(sys.argv[1]).read_text()))
