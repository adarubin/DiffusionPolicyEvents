"""Separate v3 worker; original source gate is a different untouched process."""
import json,sys,traceback
from pathlib import Path
import lighting_worker
from canonical_guard import load_guard
from static_readiness import run_static

base=lighting_worker.base
guard=load_guard((Path(__file__).parent/'acquisition_guard.py').read_text())
from renderer_profile079 import install_profile_guard
def install(ctx,folder):return install_profile_guard(ctx,folder,guard['install_guard'])
base.install_guard=install;base.save_guard=guard['save_guard']
from domain_preflight082 import run_domain_preflight
_original_preflight082=base.preflight
def _domain_preflight082(ctx,folder):return run_domain_preflight(ctx,folder,_original_preflight082,base.stress_preflight)
base.preflight=_domain_preflight082


def main(request):
    folder=Path(request['output']);folder.mkdir(parents=True,exist_ok=True)
    base.atomic_json(folder/'acquisition_amendment.json',guard['SOURCE_IDENTITIES'])
    if request['task']!='canonical_static':
        result=base.main(request)
    else:
        ctx=None;result={'status':'FAILED','task':'canonical_static','scored_episodes':0}
        try:
            base.select_training_seed(request['training_seed'])
            ctx=base.initialize(request,folder)
            result.update(run_static(ctx,folder,base))
        except BaseException as exc:
            result.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
        finally:
            if ctx is not None:
                result['render_stability']=ctx['helper'].save_render_stability_audit(ctx,folder)
                result['acquisition_guard']=base.save_guard(ctx,folder)
                if result['acquisition_guard']['status']!='PASS' or any(result['render_stability'][k] for k in ['reads_outside_rgb_bound','reads_with_state_change','reads_with_proprio_change']):
                    result.update(status='FAILED',quality_gate_error='Static acquisition/render audit failed; no episodes permitted')
            base.atomic_json(folder/'worker_result.json',result)
    gate=folder/'lighting_identity_gate.json'
    if gate.exists():result['lighting_identity_gate']=json.loads(gate.read_text())
    base.atomic_json(folder/'worker_result.json',result)
    print('Canonical worker ended:',request['id'],result['status'],flush=True)
    return result


if __name__=='__main__':main(json.loads(Path(sys.argv[1]).read_text()))
