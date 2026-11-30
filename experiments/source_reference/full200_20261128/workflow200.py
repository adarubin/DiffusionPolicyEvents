"""One bounded T4 allocation: one full200 seed42 model then250 fixed cases."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,time,math,signal,traceback
from google.colab import drive,runtime
from full200_driver import run_training3,digest
def run(local,gate,descriptor,stage):
 project=Path('/content/drive/MyDrive/DiffusionPolicyEvents');mounted=False
 result=dict(status='STARTING',seed=42,window_ms=200,planned_cases=250)
 def expired(*args):raise TimeoutError('Full200pilot whole allocation deadline')
 try:
  now=datetime.now(timezone.utc);age=(now-datetime.fromisoformat(gate['observed_utc'].replace('Z','+00:00'))).total_seconds()
  allocation=now.timestamp()-gate['allocation_epoch_seconds'];rate=gate['active_gpu_rate_units_hour']
  assert all(math.isfinite(x)for x in [age,allocation,rate,gate['remaining_balance_units']])
  assert 0<=age<=300 and 0<=allocation<=300 and 0<rate<=1.5 and gate['remaining_balance_units']>=24
  assert gate['active_sessions']in[1,2] and gate['renderer_target']=='T4'
  assert gate['active_sessions']==1 or gate.get('other_session_verified_cpu')is True
  assert (allocation+57180+120)*rate/3600<=24
  native=dict(native_rate=rate,native_balance=gate['remaining_balance_units'],allocation_seconds=allocation,whole_operation_bound_units=(allocation+57180+120)*rate/3600)
  print('FULL200_NATIVE_GATE',json.dumps(native),flush=True)
  deadline=gate['allocation_epoch_seconds']+57600-120
  signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,deadline-time.time())
  drive.mount('/content/drive',timeout_ms=300000);mounted=True
  pointer=project/'configs/fullresnet200_20261128/SEED42_FIXED4500_TRAIN_REPORT.json'
  binding=project/'results/window200_20261125/training_seed42/44750f42f85ceac15ee37ead185ad834329c2e0d8f7005600192c2b26f8169cd/20261125T092537Z_ebc952cc/binding.json'
  if pointer.exists():
   pin=json.loads(pointer.read_text());assert pin['eval_package_sha256']==descriptor['package_sha256']
   reportpath=(project/pin['training_report_relative']).resolve();assert reportpath.is_relative_to(project.resolve())
   reportsha=digest(reportpath);assert reportsha==pin['training_report_sha256']
   report=json.loads(reportpath.read_text());print('REUSE_PINNED_COMPLETED_FULL200_MODEL',reportsha,flush=True)
  else:
   report=run_training3(Path(local)/'reference',str(binding),gate,armed=True,dataset_root=None)
   assert report['status']=='COMPLETED'
   reportpath=Path(report['operation_root'])/'operation_report.json';reportsha=digest(reportpath)
   pin=dict(eval_package_sha256=descriptor['package_sha256'],training_report_relative=reportpath.relative_to(project).as_posix(),training_report_sha256=reportsha)
   pointer.parent.mkdir(exist_ok=True,parents=True)
   with pointer.open('x')as f:json.dump(pin,f,sort_keys=True)
   assert json.loads(pointer.read_text())==pin
  assert report['status']=='COMPLETED'and len(report['seeds'])==1
  model=report['seeds'][0];assert model['seed']==42 and model['durable_step']==4500 and model['status']in['COMPLETED_VERIFIED','VERIFIED_COMPLETED_SKIP']
  assert digest(Path(model['checkpoint_path']))==model['checkpoint_sha256']
  result.update(status='MODEL_SAVED_STARTING_EVAL250',training_report=str(reportpath),training_report_sha256=reportsha)
  print('FULL200_MODEL_DURABLE',json.dumps(model),reportsha,flush=True)
  # Actual pinned binding identifies the verified200ms dataset index; never guess it.
  actual_binding=json.loads(binding.read_text())
  config=dict(inputs=dict(training_report_relative=reportpath.relative_to(project).as_posix(),training_report_sha256=reportsha,training_index_relative=actual_binding['source_index_relative']),native_gate=native,gate=gate,deadline=deadline,descriptor=descriptor)
  script=Path(local)/'full200_eval250_stage.py';script.with_suffix('.json').write_text(json.dumps(config));script.write_text(stage,encoding='utf8')
  signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,deadline-time.time())
  scope={'__file__':str(script),'__name__':'__main__'}
  exec(compile(stage,str(script),'exec'),scope)
  outcome=scope['R'];assert outcome['status']=='COMPLETED'and outcome['completed_episodes']==250
  result.update(status='COMPLETED',evaluation=outcome)
  print('FULL200_TRAIN_AND250_COMPLETED',json.dumps(result,default=str),flush=True)
  return result
 except BaseException as error:
  result.update(status='FAILED',error=repr(error),traceback=traceback.format_exc());print('FULL200_FAILURE',result['traceback'],flush=True);raise
 finally:
  try:
   signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,108)
   result['ended_utc']=datetime.now(timezone.utc).isoformat()
   path=Path('/content/full200_workflow_report.json');path.write_text(json.dumps(result,indent=2,default=str))
   if mounted:
    folder=project/'results/fullresnet200_20261128/workflow';folder.mkdir(parents=True,exist_ok=True)
    dest=folder/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'.json');dest.write_bytes(path.read_bytes());assert digest(dest)==digest(path)
    print('FULL200_WORKFLOW_DURABLE',str(dest),digest(dest),flush=True)
  finally:signal.setitimer(signal.ITIMER_REAL,0);runtime.unassign()
