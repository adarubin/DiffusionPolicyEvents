"""Separate entry point; original inference/acquisition/scoring modules unchanged."""
import json
from pathlib import Path
import shutil
import sys
import stress_conditions
from lighting_protocol import conditions
from lighting_runtime import prepare_context

stress_conditions.CONDITIONS=conditions()
import live_worker as base

_original_initialize=base.initialize
_original_publish=base.publish_episode
_evidence_folder=None
_profile_ctx=None


def initialize(request,folder):
    global _evidence_folder,_profile_ctx
    _evidence_folder=Path(folder)
    ctx=_original_initialize(request,folder)
    name=request.get('job',{}).get('condition_id',request.get('condition_id','normal'))
    condition=stress_conditions.condition_by_id(name)
    prepare_context(ctx,condition,folder)
    _profile_ctx=ctx
    return ctx


def publish_episode(root,attempt,local,row):
    for name in ['original_scene.xml','lighting_scene.xml','lighting_identity_gate.json'] + sorted(p.name for p in _evidence_folder.glob('appearance062__*.png')):
        if (_evidence_folder/name).is_file():shutil.copyfile(_evidence_folder/name,Path(local)/name)
    if _profile_ctx is not None:
        _profile_ctx['_save_renderer_profile']()
        row['renderer_profile']='matte_floor_dither_off_msaa4_v2'
        shutil.copyfile(_evidence_folder/'renderer_profile_audit.json',Path(local)/'renderer_profile_audit.json')
    for name in _evidence_folder.glob('fatal_native_read_*'):
        if name.is_file():shutil.copyfile(name,Path(local)/name.name)
    return _original_publish(root,attempt,local,row)


base.initialize=initialize
base.publish_episode=publish_episode

if __name__=='__main__':
    request=json.loads(Path(sys.argv[1]).read_text())
    result=base.main(request)
    gate=Path(request['output'])/'lighting_identity_gate.json'
    if gate.exists():
        result['lighting_identity_gate']=json.loads(gate.read_text())
        base.atomic_json(Path(request['output'])/'worker_result.json',result)
