"""One bounded spatial80 queue using unchanged evaluator and six frozen models."""
from pathlib import Path
from environment098 import prepare_environment
print('STAGE: original dependency bootstrap then exact OpenCV4.14 lock',flush=True)
prepare_environment(Path(__file__).parent/'session/environment098')
# Restore the validated NumPy version after setup (the original setup can upgrade it).
import subprocess, sys
requirements=Path(__file__).parent/'session/numpy_fix_requirements.txt'
requirements.write_text('numpy==2.1.3 --hash=sha256:5641516794ca9e5f8a4d17bb45446998c6554704d888f86df9b200e66bdcce56\n')
subprocess.run([sys.executable,'-m','pip','install','--no-deps','--force-reinstall','--only-binary=:all:','--require-hashes','-r',str(requirements)],check=True,timeout=180)
subprocess.run([sys.executable,'-c',"import importlib.metadata as m,numpy,cv2; assert m.version('numpy')=='2.1.3' and numpy.__version__=='2.1.3'; assert cv2.__version__=='4.14.0'; print('NUMPY_FIX_PASS',numpy.__version__,cv2.__version__,flush=True)"],check=True,timeout=30)
_source=(Path(__file__).parent/'lighting_manager.py').read_text()
assert _source.count("if __name__=='__main__':run()") == 1
exec(compile(_source.replace("if __name__=='__main__':run()",''),'preserved_lighting_manager_definitions','exec'),globals())
from appearance_protocol import make_jobs,conditions,video_jobs
from ood_reporting095 import summarize
from ood_reset095 import compare_states
from jitter_eval_contract750 import audit_frozen,validate_jitter_row,CAMERA
FROZEN_INITIAL=audit_frozen(PACKAGE,WORKSPACE)
_original_verified_episode=verified_episode
def verified_episode(root,protocol_hash,job):
 row=_original_verified_episode(root,protocol_hash,job)
 if row is not None:validate_jitter_row(root,row,FROZEN_INITIAL[job['source_key']])
 return row

BY_SEED={}
from new_model_runtime import activate as activate_actual_new_models

def activate_seed088(seed):
 global CACHED,RUN_RECORDS
 select_training_seed(seed)
 RUN_RECORDS=BY_SEED[seed]['records'];CACHED=BY_SEED[seed]['cached']

def audit_extra_pair088(seed):
 select_training_seed(seed);records={}
 for modality,identity in SOURCES.items():
  run=PROJECT_ROOT/'artifacts/checkpoints'/modality/identity['run_id']
  rec=load_json(run/'run_config.json');validate_run_record(rec,modality)
  assert canonical(load_json(run/'normalization.json'))==NORM_HASH
  status=load_json(run/'status.json')
  assert status['run_id']==identity['run_id'] and status['status']=='COMPLETED' and status['durable_step']==4500 and status['stop_reason']=='budget_exhausted'
  records[modality]=rec
 a=records['rgb']['config'].copy();b=records['events']['config'].copy()
 for k in ['modality','visual_normalization']:a.pop(k,None);b.pop(k,None)
 assert a==b,'Paired training recipe mismatch'
 return records

def publish_appearance(rows,status,error=None):
 report=dict(status=status,protocol_hash=PROTOCOL_HASH,completed_episodes=len(rows),planned_episodes=250,training_seeds=[42],checkpoint_step=10000,renderer_profile='matte_floor_dither_off_msaa4_v2',error=error,updated_utc=utc(),historical_rows_included=0,study_role='existing_events_camera_jitter',limitations=['One full-encoder seed42 model; fifty fixed exposed reset groups per band;250 cases. Jitter is .5deg/axis5Hz200Hz, not a physical sensor calibration.','Only initial cubeXY changes; original yaw/robot reset noise shared within groups.','All five bands reported; historical600/300 not pooled.'],**summarize(rows))
 atomic_json(OUTPUT/'appearance_summary.json',report)
 for k in ['groups','paired_modalities','training_pair_overall']:write_csv(OUTPUT/(k+'.csv'),report[k])
 write_csv(OUTPUT/'episode_summary.csv',[{k:r[k]for k in['key','training_seed','modality','condition_id','ood_group','ood_level','cube_xy_world_m','checkpoint_step','environment_seed','policy_seed','steps','sustained_success','any_success','wall_seconds','renderer_profile']}for r in rows])
 return report

def delivery(rows):
 selected={j['key']for j in video_jobs(make_jobs(PANEL))};members={};coverage=[];videos=[]
 for p in OUTPUT.iterdir():
  if p.is_file()and p.suffix in['.json','.csv']:members[p.name]=p
 for row in rows:
  members['episodes/'+row['key']+'.json']=OUTPUT/'episodes'/(row['key']+'.json')
  for name,digest in row['artifacts'].items():
   leaf=Path(name).name
   keep=(leaf.startswith('appearance062__')and leaf.endswith('.png'))or leaf.startswith('fatal_native_read_')or leaf in['camera_jitter_audit.json','policy_inputs.npz','event_stats.csv','ood_reset_audit.json','ood_original_initial_state.npy','renderer_profile_audit.json','initial_state.npy','steps.csv','trajectory.npz','reset_contract.json','acquisition_guard_summary.json','render_stability_summary.json','stress_audit.json','lighting_identity_gate.json','lighting_scene.xml','original_scene.xml','presentation_audit.json']or(row['key']in selected and leaf=='rollout.mp4')
   coverage.append(dict(key=row['key'],path=name,sha256=digest,included=keep))
   if keep:
    p=safe_child(OUTPUT,name);assert sha_file(p)==digest;members[name]=p
    if leaf=='rollout.mp4':videos.append(dict(key=row['key'],path=name,sha256=digest))
 atomic_json(OUTPUT/'montage_sources.json',dict(selection='Global first reset group, allfive bands and three Events models; failures retained',episodes=videos,target_speed=.5,expected_when_complete=len(selected)))
 atomic_json(OUTPUT/'delivery_coverage.json',coverage)
 for n in ['montage_sources.json','delivery_coverage.json']:members[n]=OUTPUT/n
 for p in (OUTPUT/'runtime_confirmations').rglob('*'):
  if p.is_file():members[p.relative_to(OUTPUT).as_posix()]=p
 for path in (OUTPUT/'new_source_preflights').rglob('*'):
  if path.is_file():members[path.relative_to(OUTPUT).as_posix()]=path
 tmp=WORKSPACE/'appearance_analysis_and_video_sources.zip';manifest=[]
 with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED)as z:
  for name,p in sorted(members.items()):z.write(p,name);manifest.append(dict(path=name,sha256=sha_file(p),bytes=p.stat().st_size))
  z.writestr('delivery_manifest.json',json.dumps(dict(files=manifest,selected_video_count=len(videos),complete_panel=len(rows)==250),indent=2))
 with zipfile.ZipFile(tmp)as z:assert z.testzip()is None
 dst=OUTPUT/tmp.name;shutil.copyfile(tmp,dst);assert sha_file(tmp)==sha_file(dst)
 return dict(path=str(dst),sha256=sha_file(dst),bytes=dst.stat().st_size,selected_videos=len(videos),partial=len(rows)!=250)

def run():
 global OUTPUT,PROTOCOL_HASH,GPU_ENV,GPU_INDEX,GPU_LIBRARY,GRAPHICS,CACHED,RUN_RECORDS
 rows=[];outcome=dict(status='FAILED',completed_episodes=0);start=time.perf_counter();signal.signal(signal.SIGTERM,interrupted)
 try:
  jobs=make_jobs(PANEL);assert len(jobs)==250
  identity=dict(version='fullresnet50-eval250-v1',panel=PANEL,jobs=jobs,options=OPTIONS,historical_source_gate_checkpoints=SOURCE_CATALOG,new_actual_binding=PACKAGE['new_eval_binding'],build_sha256=BUILD_SHA,renderer_profile='matte_floor_dither_off_msaa4_v2',video_selection=PACKAGE['video_selection'])
  PROTOCOL_HASH=canonical(identity);candidate=PROJECT_ROOT/'results/appearance_development'/('fullresnet50_continue10000_eval250_'+PROTOCOL_HASH[:12])
  OUTPUT=candidate
  if OUTPUT.exists():
   assert load_json(OUTPUT/'protocol.json')==identity,'Existing output belongs to another protocol or models'
   assert (OUTPUT/'episodes').is_dir(),'Missing completion directory'
   print('RESUME_EXISTING_EXACT_PROTOCOL',PROTOCOL_HASH,flush=True)
  else:
   OUTPUT.mkdir(parents=True);(OUTPUT/'episodes').mkdir();atomic_json(OUTPUT/'protocol.json',identity)
  atomic_json(WORKSPACE/'publication_root.json',dict(output_directory=str(OUTPUT),protocol_hash=PROTOCOL_HASH,selected_video_keys=[j['key']for j in video_jobs(jobs)]))
  print('STAGE: dependency setup',flush=True);runtime=prepare_dependencies();assert runtime['opencv']=='4.14.0';atomic_json(SESSION/'runtime.json',runtime)
  atomic_json(OUTPUT/'environment_lock098.json',load_json(SESSION/'environment098/environment_lock098.json'))
  select_training_seed(42);print('STAGE: unchanged200paireddata and firstpair4500audit',flush=True);audit_inputs()
  # Historical read-only audit/source gate first; no historical model cache used for new-model episodes.

  GPU_ENV,GPU_INDEX,GPU_LIBRARY,probe=hardware_selection();GRAPHICS=probe['graphics'];assert GRAPHICS['hardware_nvidia_verified']is True
  print('STAGE: THREE_FRESH_MATTE_SAVED_TRACE_CONFIRMATIONS',flush=True)
  from confirmation079 import run_confirmation
  confirmation_root=OUTPUT/'runtime_confirmations'/SESSION.name;confirmation_root.mkdir(parents=True,exist_ok=False)
  confirmation=run_confirmation(WORKSPACE,SESSION,confirmation_root,GPU_ENV)
  assert len(confirmation['modes'])==3 and all(m['rgb_max_abs_observed']<=1 and m['rgb_bound_violations']==0 and m['context_offsamples']==4 and m['state_unchanged_during_reads']for m in confirmation['modes'])
  atomic_json(OUTPUT/'renderer_confirmation.json',confirmation)
  select_training_seed(42)
  print('STAGE: ORIGINAL untouched full Linux source gate',flush=True)
  req=source_request(OPTIONS['scene_demo'],'train',SCENE_SOURCE_PROTOCOL_HASH,GPU_INDEX,GPU_LIBRARY)
  gate=run_process(PRODUCTION_WORKER_PATH,{**req,'id':'original_source_gate088','task':'online','offline_directory':str(SOURCE_FOLDER)},GPU_ENV,SESSION/'source_gate088',900)
  assert gate['parity']['status']==gate['physics_noninterference']['status']==gate['physics']['status']=='PASS'and gate['parity']['event_max_abs']<=1e-5
  atomic_json(OUTPUT/'runtime_source_gate.json',dict(source_gate=gate,runtime=runtime,graphics=GRAPHICS))
  new_binding_receipt=activate_actual_new_models(globals())
  atomic_json(OUTPUT/'actual_new_binding_receipt.json',new_binding_receipt)
  atomic_json(OUTPUT/'checkpoint_metadata.json',dict(sources=SOURCE_CATALOG,by_training_seed=BY_SEED))
  new_model_checks=[]
  for c in conditions():
   activate_seed088(42)
   print('STAGE: staticzeroEvents2TRAINposes',c['id'],flush=True)
   r=run_process(NEW_MODEL_EVAL_WORKER_PATH,live_request('canonical_static','events','best',condition_id=c['id'],new_eval_adapter=PACKAGE['new_eval_adapter']),GPU_ENV,SESSION/('static_'+c['id']),600);assert r['status']=='PASS'
   for seed in [42]:
    activate_seed088(seed)
    for m in ['events']:
     print('STAGE: model/appearancepreflight',seed,c['id'],m,flush=True)
     request=live_request('new_model_preflight',m,'best',condition_id=c['id'],new_eval_adapter=PACKAGE['new_eval_adapter'],checkpoint_sha256=CACHED['events_best']['sha256']);request['id']=f'new_preflight_{seed}'
     r=run_process(NEW_MODEL_EVAL_WORKER_PATH,request,GPU_ENV,SESSION/f'preflight_{seed}_{c["id"]}_{m}',600)
     assert r['status']=='PASS' and r['canonical_dual_stream_status']=='PASS' and r['event_input_max_abs']<=1e-5
     preflight_directory=SESSION/f'preflight_{seed}_{c["id"]}_{m}'
     durable_preflight=OUTPUT/'new_source_preflights'/SESSION.name/str(seed);shutil.copytree(preflight_directory,durable_preflight)
     assert all(sha_file(f)==sha_file(durable_preflight/f.relative_to(preflight_directory)) for f in preflight_directory.rglob('*') if f.is_file())
     new_model_checks.append(dict(seed=seed,checkpoint_sha256=r['checkpoint_sha256'],status='PASS',parameter_count=r['parameter_count'],fp32_ema_strict_load=r['fp32_ema_strict_load'],event_input_max_abs=r['event_input_max_abs'],native_pixel_source_parity=r['native_pixel_source_parity']))
  from new_model_eval_binding import Binding,Model,Artifact,require_new_source_preflight
  record=PACKAGE['new_eval_binding']
  actual_binding=Binding(**{k:v for k,v in record.items() if k not in ['index','dataset','normalization','source_protocol','training_report','models']},**{k:Artifact(**record[k]) for k in ['index','dataset','normalization','source_protocol','training_report']},models=tuple(Model(**{k:v for k,v in m.items() if k not in ['checkpoint','run_config']},checkpoint=Artifact(**m['checkpoint']),run_config=Artifact(**m['run_config'])) for m in record['models']))
  new_receipt=dict(status='PASS_ACTUAL_FULLRESNET50_TRAIN_SOURCE_AND_SEED42',scored_episodes=0,dataset_id=record['dataset_id'],data_fingerprint=record['data_fingerprint'],normalization_hash=record['normalization_hash'],camera_jitter=CAMERA,identity_contract_sha256=PACKAGE['new_eval_adapter']['contract_sha256'],source_scene_policy='ORIGINAL_TRAIN_XML_MATERIALS_PRESERVED',canonical_dual_stream_status='PASS',model_checks=new_model_checks)
  atomic_json(OUTPUT/'new_source_model_preflight.json',new_receipt)
  require_new_source_preflight(actual_binding,PACKAGE['new_eval_adapter'],OUTPUT/'new_source_model_preflight.json',sha_file(OUTPUT/'new_source_model_preflight.json'))
  print('STAGE: ALL_NEW_MODEL_READINESS_GATES_PASS; exact250fullresnet50',flush=True)
  from new750_resume import collect
  rows=collect(OUTPUT,PROTOCOL_HASH,jobs,verified_episode,activate_seed088,verify_paired_reset)
  completed_keys={row['key'] for row in rows}
  print('RESUME_VERIFIED',len(rows),'/250; remaining',250-len(rows),flush=True)
  for job in jobs:
   if job['key'] in completed_keys: continue
   activate_seed088(job['training_seed'])
   reference=FROZEN_INITIAL[job['source_key']]['path']
   print('RUN_EPISODE',len(rows)+1,'/250',job['key'],flush=True)
   result=run_process(NEW_MODEL_EVAL_WORKER_PATH,live_request('episode',job['modality'],'best',job=job,initial_reference=reference,camera_jitter=CAMERA,frozen_initial_state=reference,frozen_initial_state_sha256=FROZEN_INITIAL[job['source_key']]['record']['initial_npy_sha256'],new_eval_adapter=PACKAGE['new_eval_adapter']),GPU_ENV,SESSION/('worker_'+job['key']),1200)
   row=verified_episode(OUTPUT,PROTOCOL_HASH,job);assert result['status']=='COMPLETED'and row is not None
   assert row['renderer_profile']=='matte_floor_dither_off_msaa4_v2'and row['acquisition_guard']['contract']['version']=='fixed-three-native-draws-one-level-canonical-dual-v2e-v3'
   verify_paired_reset(job,row,rows);rows.append(row);publish_appearance(rows,'RUNNING')
   print('DURABLE_EPISODES',len(rows),'/250',job['key'],'sustained',row['sustained_success'],flush=True)
  outcome=publish_appearance(rows,'COMPLETED')
 except BaseException as exc:
  outcome=dict(status='FAILED',completed_episodes=len(rows),error=repr(exc),traceback=traceback.format_exc());print(outcome['traceback'],flush=True)
  if 'OUTPUT'in globals():publish_appearance(rows,'FAILED',outcome['error'])
 finally:
  outcome.update(ended_utc=utc(),elapsed_seconds=time.perf_counter()-start)
  if 'OUTPUT'in globals():
   try:outcome['delivery']=delivery(rows)
   except BaseException as exc:outcome['delivery_error']=repr(exc)
   outcome['output_directory']=str(OUTPUT);atomic_json(OUTPUT/'execution_result.json',outcome)
   assert load_json(OUTPUT/'execution_result.json')==outcome;outcome['remote_result_sha256']=sha_file(OUTPUT/'execution_result.json')
  atomic_json(WORKSPACE/'operation_result.json',outcome);print('APPEARANCE_RESULT',json.dumps(outcome,default=json_default),flush=True)
 if outcome['status']!='COMPLETED':raise RuntimeError('Main107batchincomplete; preserve/release, no automatic retry')
def verify_paired_reset(job,row,previous_rows):
 name=next(n for n in row['artifacts'] if Path(n).name=='initial_state.npy')
 initial=np.load(safe_child(OUTPUT,name),allow_pickle=False)
 for other in previous_rows:
  if other['status']=='COMPLETED' and other['environment_seed']==job['environment_seed']:
   ref=next(n for n in other['artifacts']if Path(n).name=='initial_state.npy')
   compare_states(initial,np.load(safe_child(OUTPUT,ref),allow_pickle=False),same_level=other['ood_level']==job['ood_level'])


if __name__=='__main__':run()
