"""One bounded T4 allocation: one full200 seed42 model then250 fixed cases."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,time,math,signal,traceback
from google.colab import drive,runtime
from full200_extra_driver import digest
def run(local,gate,descriptor,stage):
 project=Path('/content/drive/MyDrive/DiffusionPolicyEvents');mounted=False
 result=dict(status='EVAL_ONLY_STARTING',seeds=[43,44],window_ms=200,planned_cases=500)
 def expired(*args):raise TimeoutError('Full200pilot whole allocation deadline')
 try:
  now=datetime.now(timezone.utc);age=(now-datetime.fromisoformat(gate['observed_utc'].replace('Z','+00:00'))).total_seconds()
  allocation=now.timestamp()-gate['allocation_epoch_seconds'];rate=gate['active_gpu_rate_units_hour']
  assert all(math.isfinite(x)for x in [age,allocation,rate,gate['remaining_balance_units']])
  assert gate.get('observation_reference'),'Actual native observation receipt required'
  assert 0<=age<=300 and 0<=allocation<=300 and 0<rate<=1.5 and gate['remaining_balance_units']>=40
  assert gate['active_sessions']in[1,2] and gate['renderer_target']=='T4'
  assert gate['active_sessions']==1 or gate.get('other_session_verified_cpu')is True
  assert (allocation+85980+120)*rate/3600<=40
  native=dict(native_rate=rate,native_balance=gate['remaining_balance_units'],allocation_seconds=allocation,whole_operation_bound_units=(allocation+85980+120)*rate/3600)
  print('FULL200_NATIVE_GATE',json.dumps(native),flush=True)
  deadline=gate['allocation_epoch_seconds']+86400-120
  signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,deadline-time.time())
  drive.mount('/content/drive',timeout_ms=300000);mounted=True
  binding=project/'results/window200_20261125/training_seed42/44750f42f85ceac15ee37ead185ad834329c2e0d8f7005600192c2b26f8169cd/20261125T092537Z_ebc952cc/binding.json'
  reportpath=project/'results/fullresnet200_20261128/training_seed43_44/44750f42f85ceac15ee37ead185ad834329c2e0d8f7005600192c2b26f8169cd/20261129T073926Z_68ce0831/operation_report.json';reportsha=digest(reportpath)
  assert reportsha=='267c7917e234bdeddedb600474989455707fbbfeca82b879a99aa27dde0f9796','Exact completed two-model report required'
  report=json.loads(reportpath.read_text())
  assert report['status']=='COMPLETED'and sorted(m['seed']for m in report['seeds'])==[43,44]
  for model in report['seeds']:
   assert model['durable_step']==4500 and model['status']in['COMPLETED_VERIFIED','VERIFIED_COMPLETED_SKIP']
   assert digest(Path(model['checkpoint_path']))==model['checkpoint_sha256']
  result.update(status='MODELS_SAVED_STARTING_EVAL500',training_report=str(reportpath),training_report_sha256=reportsha)
  print('FULL200_MODEL_DURABLE',json.dumps(model),reportsha,flush=True)
  # Actual pinned binding identifies the verified200ms dataset index; never guess it.
  actual_binding=json.loads(binding.read_text())
  config=dict(inputs=dict(training_report_relative=reportpath.relative_to(project).as_posix(),training_report_sha256=reportsha,training_index_relative=actual_binding['source_index_relative']),native_gate=native,gate=gate,deadline=deadline,descriptor=descriptor)
  script=Path(local)/'full200_eval500_stage.py';script.with_suffix('.json').write_text(json.dumps(config));script.write_text(stage,encoding='utf8')
  signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,deadline-time.time())
  scope={'__file__':str(script),'__name__':'__main__'}
  exec(compile(stage,str(script),'exec'),scope)
  outcome=scope['R'];assert outcome['status']=='COMPLETED'and outcome['completed_episodes']==500
  result.update(status='COMPLETED',evaluation=outcome)
  print('FULL200_TRAIN43_44_AND500_COMPLETED',json.dumps(result,default=str),flush=True)
  return result
 except BaseException as error:
  result.update(status='FAILED',error=repr(error),traceback=traceback.format_exc());print('FULL200_FAILURE',result['traceback'],flush=True);raise
 finally:
  try:
   signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,108)
   result['ended_utc']=datetime.now(timezone.utc).isoformat()
   path=Path('/content/full200_expand_workflow_report.json');path.write_text(json.dumps(result,indent=2,default=str))
   if mounted:
    folder=project/'results/fullresnet200_20261128/workflow';folder.mkdir(parents=True,exist_ok=True)
    dest=folder/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'.json');dest.write_bytes(path.read_bytes());assert digest(dest)==digest(path)
    print('FULL200_WORKFLOW_DURABLE',str(dest),digest(dest),flush=True)
  finally:signal.setitimer(signal.ITIMER_REAL,0);runtime.unassign()
