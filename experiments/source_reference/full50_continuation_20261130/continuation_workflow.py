"""One explicit allocation:resumeFull50,freeze7500/10000,evaluate250+250."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,math,signal,time,traceback
from continuation_train import PARENT_PATH,PARENT_SHA

def digest(path):
 with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()

def stable_json(path,value):
 path=Path(path);data=json.dumps(value,sort_keys=True,indent=2,allow_nan=False).encode()
 if path.exists():
  if path.read_bytes()!=data:raise ValueError('Existing deterministic identity/report differs: '+str(path))
 else:
  path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_bytes(data);assert tmp.read_bytes()==data;tmp.rename(path)
 return digest(path)

def endpoint_report(project,run_dir,target):
 """Deterministic reports keep evaluation identity stable across explicit reruns."""
 pointer=json.loads((run_dir/f'fixed_endpoint_{target:06d}.json').read_text())
 assert pointer['step']==target and pointer['kind']=='full_resume'
 checkpoint=Path(pointer['path']).resolve();assert checkpoint.is_relative_to(run_dir.resolve())
 assert digest(checkpoint)==pointer['sha256']
 summary=run_dir/'evidence'/f'fixed_endpoint_{target:06d}_summary.json'
 record=json.loads((run_dir/'run_config.json').read_text())
 sh=stable_json(summary,dict(run_id=record['run_id'],durable_step=target,pipeline_status='VERIFIED_FIXED_CHECKPOINT',parent_step=4500,continuation_target=10000,selection='Prospective fixed endpoint,not validationbest'))
 value=dict(status='COMPLETED',operation='VERIFIED_CONTINUATION_FIXED_ENDPOINT',encoder_trainability='all_parameters_both_cameras_bn_stats_frozen',selected_endpoint=target,training_target=10000,parent_checkpoint_sha256=PARENT_SHA,seeds=[dict(seed=42,status='COMPLETED_VERIFIED',run_id=record['run_id'],config_hash=record['config_hash'],checkpoint_path=str(checkpoint),checkpoint_sha256=pointer['sha256'],summary_path=str(summary),summary_sha256=sh,durable_step=target,ema_kind='FP32_FULL_RESUME_EMA')])
 path=run_dir/'endpoint_reports'/f'step_{target:06d}.json';return path,stable_json(path,value)

def native_gate(gate):
 if not isinstance(gate,dict):raise ValueError('Actual native Resources receipt missing;default unarmed')
 now=datetime.now(timezone.utc);age=(now-datetime.fromisoformat(gate['observed_utc'].replace('Z','+00:00'))).total_seconds();allocation=now.timestamp()-gate['allocation_epoch_seconds'];rate=gate['active_gpu_rate_units_hour'];balance=gate['remaining_balance_units']
 if not all(math.isfinite(x)for x in [age,allocation,rate,balance]):raise ValueError('Invalid native receipt')
 if not(0<=age<=300 and 0<=allocation<=300 and 0<rate<=1.5 and balance>=40):raise ValueError('Fresh native T4 receipt/rate/balance required')
 if gate['active_sessions']!=1 or gate['renderer_target']!='T4' or not gate.get('observation_reference'):raise ValueError('One actual T4 and native evidence required')
 bound=86400*rate/3600
 if bound>40:raise ValueError('Whole allocation exceeds40units')
 return dict(native_rate=rate,native_balance=balance,allocation_seconds=allocation,whole_operation_bound_units=bound)

def run(local,gate,descriptors,*,armed=False):
 from google.colab import drive,runtime
 project=Path('/content/drive/MyDrive/DiffusionPolicyEvents');mounted=False
 result=dict(status='STARTING',training_seed=42,window_ms=50,targets=[7500,10000],planned_new_cases=500,evaluations={})
 def expired(*args):raise TimeoutError('Whole continuation+500 deadline;preserve durable outputs/release')
 try:
  if armed is not True:raise RuntimeError('Notebook unarmed;fresh actual native gate required')
  native=native_gate(gate);deadline=gate['allocation_epoch_seconds']+86400-120
  signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,deadline-time.time())
  print('CONTINUATION_NATIVE_GATE',json.dumps(native),flush=True)
  drive.mount('/content/drive',timeout_ms=300000);mounted=True;print('CONTINUATION_DRIVE_MOUNTED',flush=True)
  source=project/PARENT_PATH;assert digest(source)==PARENT_SHA
  parent_record=json.loads((source.parent.parent/'run_config.json').read_text());binding=parent_record['study_binding']
  bindingpath=Path(local)/'actual_parent_training_binding.json';stable_json(bindingpath,binding)
  from continuation_driver import run_training3
  training=run_training3(Path(local)/'reference',str(bindingpath),gate,armed=True,dataset_root=None,native_prevalidated=True)
  assert training['status']=='COMPLETED'and len(training['seeds'])==1
  row=training['seeds'][0];assert row['durable_step']==10000
  run_dir=Path(row['checkpoint_path']).parent.parent;assert run_dir.is_relative_to((project/'artifacts/checkpoints/fullresnet50_continue_20261130/events').resolve())
  result['training']=row
  for target in [7500,10000]:
   path,sha=endpoint_report(project,run_dir,target)
   print('CONTINUATION_POINT_EVALUATION_START',target,'250 frozen cases',sha,flush=True)
   config=dict(inputs=dict(training_report_relative=path.relative_to(project).as_posix(),training_report_sha256=sha,training_index_relative=binding['source_index_relative']),native_gate=native,gate=gate,deadline=deadline,descriptor=descriptors[str(target)])
   script=Path(local)/f'eval_point_{target}.py';script.with_suffix('.json').write_text(json.dumps(config));stage=(Path(local)/'continuation_eval_stage.py').read_text();script.write_text(stage)
   signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,deadline-time.time())
   scope=dict(__file__=str(script),__name__='__main__');exec(compile(stage,str(script),'exec'),scope)
   outcome=scope['R'];assert outcome['status']=='COMPLETED'and outcome['completed_episodes']==250
   result['evaluations'][str(target)]=outcome
   print('CONTINUATION_POINT_COMPLETED',target,json.dumps(outcome,default=str),flush=True)
  assert digest(source)==PARENT_SHA
  result.update(status='COMPLETED',completed_new_cases=500,parent_bytes_unchanged=True)
  print('CONTINUATION_ALL500_COMPLETED',json.dumps(result,default=str),flush=True)
  return result
 except BaseException as error:
  result.update(status='FAILED',error=repr(error),traceback=traceback.format_exc());print(result['traceback'],flush=True);raise
 finally:
  try:
   signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,108)
   result['ended_utc']=datetime.now(timezone.utc).isoformat();path=Path(local)/'workflow_result.json';path.write_text(json.dumps(result,indent=2,default=str))
   if mounted:
    dest=project/'results/fullresnet50_continue_20261130/workflow'/result['ended_utc'].replace(':','').replace('+','_')/'workflow_result.json';dest.parent.mkdir(parents=True,exist_ok=False);dest.write_bytes(path.read_bytes());assert digest(dest)==digest(path);print('CONTINUATION_WORKFLOW_REPORT',str(dest),digest(dest),flush=True)
  finally:
   signal.setitimer(signal.ITIMER_REAL,0);runtime.unassign()
