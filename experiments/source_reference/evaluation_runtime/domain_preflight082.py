"""Independent same-domain TRAIN replay; frozen exports remain read-only."""
import hashlib,json
from pathlib import Path
import numpy as np
CAMERAS=('agentview','robot0_eye_in_hand')

def json_value(value):
 if isinstance(value,np.ndarray):return value.tolist()
 if isinstance(value,np.generic):return value.item()
 if isinstance(value,Path):return str(value)
 raise TypeError('Unsupported report value: '+type(value).__name__)

def dump(path,value):
 text=json.dumps(value,indent=2,default=json_value,allow_nan=False)
 Path(path).write_text(text,encoding='utf8')

def build_reference(ctx,folder,warm=None):
 if warm is None:
  from live_worker import warm_renderer
  warm=warm_renderer
 folder=Path(folder);folder.mkdir(exist_ok=False)
 request=ctx['request'];source=Path(request['source_folder']);original=Path(request['export_folder'])
 with np.load(source/'control_state_action.npz',allow_pickle=False)as z:states=z['states'].copy();actions=z['actions'].copy()
 assert len(states)>=3 and len(actions)>=18 and np.isfinite(states).all()and np.isfinite(actions).all()
 env=stream=None;observations=[];provenance=[]
 try:
  env=ctx['repair_make_environment'](ctx['SCENE_XML'],'pilot');ctx['verify_environment'](env);warm(ctx,env)
  env.sim.set_state_from_flattened(states[0]);env.sim.forward()
  stream=ctx['EventStream']();stream.feed(ctx['get_observation'](env),0.)
  for step in[1,2]:
   ctx['advance_event_stream'](env,stream,states[step-1],states[step],step)
   observations.append(dict(rgb={c:ctx['_last_images'][c].copy()for c in CAMERAS},events={c:stream.current[c].copy()for c in CAMERAS}))
  for modality in['rgb','events']:
   path=original/(modality+'_policy_samples.npz');before=hashlib.sha256(path.read_bytes()).hexdigest()
   with np.load(path,allow_pickle=False)as old:
    assert int(old['control_steps'][0])==2
    np.testing.assert_array_equal(old['action_targets'][0],actions[2:18])
    fields={k:old[k][:1].copy()for k in['control_steps','action_targets','proprio_previous','proprio_current']}
    for suffix,step in[('previous',1),('current',2)]:
     np.testing.assert_allclose(fields['proprio_'+suffix][0],np.r_[states[step,1:10],states[step,17:26]],atol=1e-6,rtol=1e-6)
     for cam in CAMERAS:fields[cam+'_'+suffix]=observations[step-1][modality][cam][None].copy()
   np.savez_compressed(folder/path.name,**fields)
   assert hashlib.sha256(path.read_bytes()).hexdigest()==before
   provenance.append(dict(modality=modality,original_export=str(path),original_sha256=before,reference_sha256=hashlib.sha256((folder/path.name).read_bytes()).hexdigest()))
  dump(folder/'reference_provenance.json',dict(scope='Independent saved-TRAIN-state replay BEFORE tested preflight; no reference copied from tested observations; original action/proprio targets retained.',scene_sha256=hashlib.sha256(ctx['SCENE_XML'].encode()).hexdigest(),reference_steps=[1,2],env_steps=0,files=provenance))
 finally:
  if stream is not None:stream.close()
  if env is not None:env.close()

def run_domain_preflight(ctx,folder,original_preflight,stress_preflight,reference_builder=build_reference):
 folder=Path(folder);gate=ctx.get('_lighting_identity_gate',{}).get('floor_profile',{})
 assert gate.get('profile')=='matte_floor_dither_off_msaa4_v2'
 assert float(gate['before']['reflectance'])==.01 and float(gate['after']['reflectance'])==0
 request=ctx['request'];fidelity=ctx['source_input_fidelity'];checks=[];reference=folder/'domain_reference082'
 def measured(*args,**kwargs):
  result=fidelity(*args,**kwargs);checks.append(dict(result));dump(folder/'domain_fidelity_checks.json',checks)
  return result
 try:
  print('STAGE: independent matte TRAIN reference',request.get('condition_id'),request.get('modality'),flush=True)
  reference_builder(ctx,reference)
  ctx['request']={**request,'export_folder':str(reference)};ctx['source_input_fidelity']=measured
  print('STAGE: unchanged strict preflight against independent matte reference',flush=True)
  result=original_preflight(ctx,folder)
  assert result['status']=='PASS'
  ctx['request']=request;ctx['source_input_fidelity']=fidelity
  print('STAGE: unchanged24endpoint model and observer probe',flush=True)
  stress=stress_preflight(ctx,folder);assert stress['status']=='PASS'
  result.update(domain_reference='independent_matte_TRAIN_replay082',original_exports='READ_ONLY; original full source gate separately required',stress_preflight=stress)
  dump(folder/'domain_preflight_summary.json',result)
  return result
 finally:
  ctx['request']=request;ctx['source_input_fidelity']=fidelity
