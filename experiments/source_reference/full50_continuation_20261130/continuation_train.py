"""FullResNet50 child continuation, preserving4500 parent and fixed endpoints."""
import copy,hashlib,json,shutil
from pathlib import Path
PARENT_SHA='c41c44b33b3b24be4ddc923a1fbaffb65f6af7c9b048238f7ea6c02b102447a2'
PARENT_PATH='artifacts/checkpoints/fullresnet50_20261127/events/fullresnet50_events_fixed4500_seed42_c60cc6d0ff7d/resume/step_004500_01795796465654342385_55caa7b0.ckpt'
VERSION='fullresnet50-jitter-continuation10000-v1'

def assert_runtime(parent,runtime):
 for key in ['torch','torchvision','cuda','gpu','capability']:
  if key in parent and parent[key]!=runtime.get(key):raise ValueError('Runtime changed: '+key)

def transform_parent(parent,digest,*,config,run_id,config_hash,code_sha256,code_version,runtime,parent_run_id,parent_config_hash,parent_code_sha256):
 if digest!=PARENT_SHA or parent.get('kind')!='full_resume' or parent.get('global_step')!=4500:raise ValueError('Exact accepted full4500 parent required')
 if (parent['run_id'],parent['config_hash'],parent['code_sha256'])!=(parent_run_id,parent_config_hash,parent_code_sha256):raise ValueError('Parent identity mismatch')
 cfg=parent['config'];changed={k for k in set(cfg)|set(config)if cfg.get(k)!=config.get(k)}
 if changed-{'max_steps','experiment'} or cfg['max_steps']!=4500 or config['max_steps']!=10000 or config['lr_schedule_steps']!=10000:raise ValueError('Only continuation target/experiment may change')
 if cfg['seed']!=42 or cfg['event_window_ms']!=50 or cfg['encoder_trainability']!='all_resnet18_parameters' or cfg['early_stop_enabled']:raise ValueError('Wrong parent recipe')
 state=parent['training_state']
 if state['step']!=4500 or state['status']!='COMPLETED' or state['stop_reason']!='budget_exhausted':raise ValueError('Completed4500 parent required')
 for k in ['model','ema','optimizer','scaler','rng','sampler','early_stopping']: 
  if k not in parent:raise ValueError('Missing full state: '+k)
 assert_runtime(parent['runtime'],runtime)
 for state0 in parent['optimizer']['state'].values():
  if float(state0['step'])!=4500:raise ValueError('Adam counter not4500')
 child=copy.deepcopy(parent)
 lineage=dict(parent_run_id=parent_run_id,parent_config_hash=parent_config_hash,parent_checkpoint_sha256=digest,parent_code_sha256=parent_code_sha256,parent_step=4500,history_policy='Inherited rows retain parent IDs;new rows use child',counter_policy='optimizer/EMA/RNG/sampler/LR cumulative;next update4501')
 child.update(run_id=run_id,config_hash=config_hash,config=copy.deepcopy(config),code_sha256=code_sha256,code_version=code_version,lineage=lineage)
 child['training_state'].update(status='RUNNING',stop_reason=None,ended_utc=None,lineage=copy.deepcopy(lineage))
 return child

def import_parent(ns,expected):
 """Called after data/model preflight but before unchanged production training."""
 source=ns['PROJECT_ROOT']/PARENT_PATH
 if ns['sha256_file'](source)!=PARENT_SHA:raise ValueError('Parent checkpoint byte SHA mismatch')
 if ns['checkpoint_candidates']('last'):
  path,saved=ns['load_latest_verified']('last')
  if saved.get('lineage',{}).get('parent_checkpoint_sha256')!=PARENT_SHA:raise ValueError('Wrong existing child lineage')
  if saved['training_state']['status'] not in ['RUNNING','COMPLETED']:raise ValueError('Failed child needs explicit recovery')
  # Repair a disconnect between durable endpoint save and pointer publication.
  for step in [7500,10000]:
   if saved['global_step']>=step:
    pin=ns['RUN_DIR']/f'fixed_endpoint_{step:06d}.json'
    if not pin.exists():
     candidates=[p for p in ns['checkpoint_candidates']('last')if int(p.name.split('_')[1])==step]
     if not candidates:raise RuntimeError('Missing fixed endpoint;refuse to silently replace it: '+str(step))
     exact=candidates[0];endpoint=ns['load_verified'](exact)
     preserve_endpoint(dict(ns,load_latest_verified=lambda kind:(exact,endpoint)),step)
  print('CONTINUATION_RESUME_VERIFIED',saved['global_step'],str(path),flush=True);return
 marker=ns['RUN_DIR']/'lineage_import_complete.json'
 if marker.exists():raise RuntimeError('Child import marker exists but no valid checkpoint;never restart4500 silently')
 parent=ns['torch'].load(source,map_location='cpu',weights_only=False)
 if parent['data_fingerprint']!=ns['DATA_FINGERPRINT'] or parent['paired_normalization_hash']!=ns['NORMALIZATION_HASH']:raise ValueError('Data/normalization lineage mismatch')
 child=transform_parent(parent,PARENT_SHA,config=ns['CFG'],run_id=ns['RUN_ID'],config_hash=ns['CONFIG_HASH'],code_sha256=ns['CODE_SHA256'],code_version=ns['CODE_VERSION'],runtime=ns['RUNTIME'],**expected)
 from continuation_gpu_parity import check_actual_policy
 parity=check_actual_policy(ns,parent,child,ns['torch'])
 ns['atomic_json'](ns['EVIDENCE_DIR']/'actual_parent_child_next_update_parity.json',parity)
 print('CONTINUATION_GPU_PARITY',json.dumps(parity,default=str),flush=True)
 path=ns['RUN_DIR']/'resume/step_004500_lineage_import.ckpt';d=ns['atomic_torch_save'](child,path)
 loaded=ns['load_verified'](path);assert loaded['global_step']==4500 and loaded['training_state']['status']=='RUNNING'
 ns['publish_pointer']('last',path,d,4500)
 state=child['training_state'];ns['atomic_json'](ns['RUN_DIR']/'status.json',dict(run_id=ns['RUN_ID'],status='RUNNING',stop_reason=None,durable_step=4500,best_step=state['best_step'],best_metric=state['best_metric']))
 # Retain actual parent validation-best weights, even when best_step<4500.
 parent_dir=source.parent.parent;best_pin=json.loads((parent_dir/'best.json').read_text())
 best_source=(parent_dir/best_pin['relative_path']).resolve();assert best_source.is_relative_to(parent_dir.resolve())
 assert ns['sha256_file'](best_source)==best_pin['sha256'] and best_pin['step']==state['best_step']
 baseline=ns['torch'].load(best_source,map_location='cpu',weights_only=False)
 assert baseline['run_id']==parent['run_id'] and baseline['global_step']==state['best_step']
 for k in ['run_id','config_hash','config','code_sha256','code_version','lineage']:baseline[k]=copy.deepcopy(child[k])
 bp=ns['RUN_DIR']/f"best/step_{state['best_step']:06d}_imported_parent_best.ckpt";bd=ns['atomic_torch_save'](baseline,bp);ns['publish_pointer']('best',bp,bd,state['best_step'])
 if ns['sha256_file'](source)!=PARENT_SHA:raise RuntimeError('Parent changed during import')
 ns['atomic_json'](marker,dict(child['lineage'],child_run_id=ns['RUN_ID'],parent_bytes_unchanged=True))
 print('CONTINUATION_IMPORTED_FULL_STATE',4500,ns['RUN_ID'],flush=True)

def preserve_endpoint(ns,step):
 if step not in [7500,10000]:return
 path,saved=ns['load_latest_verified']('last');assert saved['global_step']==step
 if saved['training_state']['status']!=('RUNNING'if step==7500 else'COMPLETED'):raise ValueError('Unexpected endpoint state')
 target=ns['RUN_DIR']/f'fixed_endpoints/step_{step:06d}_full.ckpt';target.parent.mkdir(exist_ok=True)
 digest=ns['sha256_file'](path)
 if target.exists():
  if ns['sha256_file'](target)!=digest:raise RuntimeError('Preserved fixed endpoint differs;no overwrite')
 else:
  tmp=target.with_suffix('.tmp');shutil.copyfile(path,tmp)
  if ns['sha256_file'](tmp)!=digest:raise IOError('Fixed endpoint transfer mismatch')
  tmp.rename(target);ns['atomic_json'](target.with_suffix('.ckpt.sha256.json'),dict(sha256=digest,bytes=target.stat().st_size))
 ns['atomic_json'](ns['RUN_DIR']/f'fixed_endpoint_{step:06d}.json',dict(step=step,path=str(target),sha256=digest,kind='full_resume',state_status=saved['training_state']['status'],run_id=ns['RUN_ID']))
 print('CONTINUATION_FIXED_ENDPOINT_SAVED',step,str(target),digest,flush=True)

def build_continuation(source_root,binding,seed):
 from fullfinetune_adapter import build_full
 from fullfinetune_audited_driver import expected_run
 from training_adapter import canonical
 parent=build_full(source_root,binding,seed);runid,confighash,_=expected_run(parent)
 if runid!='fullresnet50_events_fixed4500_seed42_c60cc6d0ff7d':raise ValueError('Actual full50 parent binding/config differs')
 p=copy.deepcopy(parent);m=p['modules'];old=p['code_sha256']
 def once(n,a,b):
  if m[n].count(a)!=1:raise ValueError('Continuation exact source anchor '+n+': '+a[:60])
  m[n]=m[n].replace(a,b)
 once('01_setup.py',"'max_steps': 4500","'max_steps': 10000")
 once('01_setup.py',"'experiment': 'fullresnet50_jitter_fixed4500_20261127_v1'","'experiment': 'fullresnet50_continue10000_v1'")
 once('01_setup.py','artifacts/checkpoints/fullresnet50_20261127/events','artifacts/checkpoints/fullresnet50_continue_20261130/events')
 once('01_setup.py',"CODE_VERSION = 'camera-jitter-events-fixed4500-20261116-v1'",'CODE_VERSION = '+repr(VERSION))
 once('02_data.py','fullresnet50_events_fixed4500_seed','fullresnet50_continuation10000_seed')
 # Carry lineage into every subsequent generation, not just the imported4500.
 once('06_checkpoints.py',"'config': CFG, 'normalization': NORMALIZATION, 'global_step': step", "'lineage': {'parent_checkpoint_sha256': '"+PARENT_SHA+"', 'parent_step': 4500}, 'config': CFG, 'normalization': NORMALIZATION, 'global_step': step")
 once('01_setup.py',old,'__CONTINUATION_SHA__')
 args=dict(parent_run_id=runid,parent_config_hash=confighash,parent_code_sha256=old)
 once('09_train.py','TRAINING_STATE = train_run()',"from continuation_train import import_parent as _import_parent\n_import_parent(globals(),"+repr(args)+")\nTRAINING_STATE = train_run()")
 once('09_train.py',"                checkpoint_seconds = time.perf_counter()-checkpoint_start","                from continuation_train import preserve_endpoint\n                preserve_endpoint(globals(),step)\n                checkpoint_seconds = time.perf_counter()-checkpoint_start")
 identity=canonical(dict(version=VERSION,modules=m,continuation_helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),parent_checkpoint_sha256=PARENT_SHA,parent_code_sha256=old,binding=p['binding']))
 once('01_setup.py','__CONTINUATION_SHA__',identity)
 for n,s in m.items():compile(s,n,'exec')
 p.update(code_sha256=identity,module_sha256={n:hashlib.sha256(s.encode()).hexdigest()for n,s in m.items()},continuation_parent=args)
 return p
