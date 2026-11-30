"""One bounded, explicitly armed Events4500ֳ—3 operation; never auto-retries."""
import argparse
import ast
from dataclasses import asdict
from datetime import datetime,timezone
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
from training_mountfix_adapter import (DatasetIdentity,TrainingBinding,canonical,
                              load_binding_metadata,run_engine,validate_binding,validate_runtime)

from full200_extra_adapter import build_full200 as build_full
WALL_SECONDS=21600
ALLOCATION_RESERVE_SECONDS=300
RELEASE_RESERVE_SECONDS=120
WORK_SECONDS=WALL_SECONDS-ALLOCATION_RESERVE_SECONDS-RELEASE_RESERVE_SECONDS
UNIT_CAP=12.


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def write_once(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    data=json.dumps(value,sort_keys=True,indent=2,allow_nan=False).encode()
    if path.exists():raise FileExistsError(str(path))
    temp=path.with_name(path.name+'.tmp-'+uuid.uuid4().hex);temp.write_bytes(data)
    if temp.read_bytes()!=data:raise IOError('Report local readback failed')
    temp.rename(path)
    if path.read_bytes()!=data:raise IOError('Report publication readback failed')
    return digest(path)


def validate_native_gate(gate,now=None):
    now=now or datetime.now(timezone.utc)
    observed=datetime.fromisoformat(gate['observed_utc'].replace('Z','+00:00'))
    age=(now-observed).total_seconds()
    allocation_age=now.timestamp()-gate['allocation_epoch_seconds']
    rate=gate['active_gpu_rate_units_hour']
    if not 0<=age<=600:raise ValueError('Fresh native observation required within10minutes')
    if not 0<=allocation_age<=ALLOCATION_RESERVE_SECONDS:raise ValueError('Actual allocation epoch within300seconds required')
    if not 0<rate<=1.5:raise ValueError('Native GPU rate must be positive and <=1.5units/hour')
    if not math.isfinite(gate['remaining_balance_units'])or gate['remaining_balance_units']<UNIT_CAP:raise ValueError('Native balance below12-unit ceiling')
    if gate['active_sessions'] not in [1,2] or gate['renderer_target']!='T4':raise ValueError('Exactly this one T4 required')
    if gate['active_sessions']==2 and gate.get('other_session_verified_cpu') is not True:raise ValueError('Other session must be verified CPU and preserved')
    if not gate['observation_reference']:raise ValueError('Actual native observation receipt required')
    if WALL_SECONDS*rate/3600>UNIT_CAP:raise ValueError('Wall ceiling exceeds native cap')


def expected_run(package):
    tree=ast.parse(package['modules']['01_setup.py'])
    assignments={t.id:n.value for n in tree.body if isinstance(n,ast.Assign)for t in n.targets if isinstance(t,ast.Name)}
    cfg=eval(compile(ast.Expression(assignments['CFG']),'reviewed-config','eval'),{'__builtins__':{}},{'MODALITY':'events'})
    version=ast.literal_eval(assignments['CODE_VERSION'])
    identity=package['binding']['identity']
    config_hash=canonical(dict(code=version,code_sha256=package['code_sha256'],config=cfg,
                               data=identity['fingerprint'],normalization=identity['normalization_hash']))
    return f"fullresnet200_events_fixed4500_seed{cfg['seed']}_{config_hash[:12]}",config_hash,cfg


def verify_completed(root,package):
    """Skip completed runs only after exact artifact and full-state identity checks."""
    import torch
    runid,config_hash,cfg=expected_run(package)
    folder=Path(root)/'artifacts/checkpoints/fullresnet200_20261128/events'/runid
    if not folder.exists():return None
    record=json.loads((folder/'run_config.json').read_text())
    identity=package['binding']['identity']
    assert record['run_id']==runid and record['config_hash']==config_hash and record['config']==cfg
    assert record['code_sha256']==package['code_sha256'] and record['study_binding']==package['binding']
    assert record['data_fingerprint']==identity['fingerprint'] and record['normalization_hash']==identity['normalization_hash']
    status=json.loads((folder/'status.json').read_text())
    if status['status']!='COMPLETED' or status['durable_step']!=4500 or status['stop_reason']!='budget_exhausted':
        raise RuntimeError('Existing noncompleted same-ID run: no automatic retry/resume in this bounded operation')
    pointer=json.loads((folder/'last.json').read_text());assert pointer['run_id']==runid and pointer['step']==4500
    checkpoint=(folder/pointer['relative_path']).resolve();assert checkpoint.is_relative_to(folder.resolve())
    meta=json.loads(checkpoint.with_suffix(checkpoint.suffix+'.sha256.json').read_text())
    checkpoint_sha=digest(checkpoint);assert checkpoint_sha==pointer['sha256']==meta['sha256']
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert saved['run_id']==runid and saved['config_hash']==config_hash and saved['global_step']==4500
    assert saved['data_fingerprint']==identity['fingerprint'] and saved['paired_normalization_hash']==identity['normalization_hash']
    assert saved['kind']=='full_resume' and saved['code_sha256']==package['code_sha256']
    assert all(key in saved for key in ['model','ema','optimizer','scaler','rng','sampler'])
    assert saved['training_state']['status']=='COMPLETED' and saved['training_state']['step']==4500
    assert all(torch.isfinite(v).all()and v.dtype==torch.float32 for v in saved['ema'].values()if v.is_floating_point())
    del saved;gc.collect()
    summary=folder/'evidence/run_summary.json';summary_record=json.loads(summary.read_text())
    assert summary_record['run_id']==runid and summary_record['durable_step']==4500
    assert summary_record['pipeline_status']=='COMPLETED'
    return dict(run_id=runid,config_hash=config_hash,checkpoint_path=str(checkpoint),checkpoint_sha256=checkpoint_sha,
                summary_path=str(summary),summary_sha256=digest(summary),durable_step=4500,ema_kind='FP32_FULL_RESUME_EMA')


def request_release():
    from google.colab import runtime
    print('TRAINING_PHASE_SAVED_PARENT_OWNS_RELEASE',flush=True)


def finalize_operation(*,report,process,log,local_log,operation,start,prior_handler,release=request_release):
    # Entire finalization, including child termination and first Drive copy, is
    # inside the release finally and one45s deadline within120s release reserve.
    signal.alarm(45)
    try:
        try:
            if process is not None and process.poll()is None:
                process.terminate()
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:process.kill();process.wait(timeout=10)
            if log is not None:
                log.close()
                if operation is not None and local_log.exists():
                    shutil.copyfile(local_log,operation/(local_log.name+'.interrupted'))
        except TimeoutError:
            raise # Never continue remote I/O after the one-shot deadline fired.
        except BaseException as exc:
            report['cleanup_error']=repr(exc)
        report.update(ended_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-start,
                      release_status='TRAINING_SUBPHASE_PARENT_OWNS_RELEASE')
        local_report=Path('/content')/('training3_'+uuid.uuid4().hex+'.json');write_once(local_report,report)
        if operation is not None:
            shutil.copyfile(local_report,operation/'operation_report.json')
            assert digest(local_report)==digest(operation/'operation_report.json')
            print('TRAINING3_REPORT_SHA256',digest(local_report),str(operation/'operation_report.json'),flush=True)
        else:print('TRAINING3_LOCAL_FAILURE_REPORT',str(local_report),digest(local_report),flush=True)
    except BaseException as exc:
        report['finalization_error']=repr(exc)
        if report['status']=='COMPLETED':report['status']='PARTIAL_FINALIZATION'
        print('TRAINING3_FINALIZATION_FAILED',repr(exc),'original_error',report.get('error'),flush=True)
        # Best-effort local-only fallback while the SAME finalization alarm is
        # still armed. A timeout goes straight to release with no further I/O.
        if not isinstance(exc,TimeoutError):
            try:
                fallback=Path('/content')/('training3_local_fallback_'+uuid.uuid4().hex+'.json')
                write_once(fallback,report)
                print('TRAINING3_LOCAL_FALLBACK',str(fallback),flush=True)
            except BaseException as fallback_exc:print('TRAINING3_FALLBACK_FAILED',repr(fallback_exc),flush=True)
    finally:
        signal.alarm(0);signal.signal(signal.SIGALRM,prior_handler)
        release() # Actual0sessions/usage0 still requires independent UI verification.


def run_training3(source_root,binding_path,gate,*,armed=False,dataset_root=None):
    if armed is not True:raise RuntimeError('Training3 is unarmed')
    start=time.monotonic();deadline=start+WORK_SECONDS
    report=dict(status='RUNNING',started_utc=datetime.now(timezone.utc).isoformat(),seeds=[],
                wall_seconds=WALL_SECONDS,unit_cap=UNIT_CAP,gate=gate,release_status='NOT_REQUESTED',
                robot_rollouts=False,training_updates_planned=4500,target_gpu='T4',baseline_training_hardware='SEE_PRESERVED_BASELINE50MS_REPORT_NOT_ASSUMED_IDENTICAL',
                hardware_change_only=False,encoder_trainability='all_parameters_both_cameras_bn_stats_frozen',cross_gpu_deterministic_equivalence_claimed=False)
    project=Path('/content/drive/MyDrive/DiffusionPolicyEvents');operation=None;process=None;log=None
    def deadline_error(signum,frame):raise TimeoutError('Whole training3 operation deadline')
    if not hasattr(signal,'SIGALRM'):raise RuntimeError('Bounded operation requires native ColabLinux alarm')
    prior_handler=signal.signal(signal.SIGALRM,deadline_error)
    signal.alarm(WORK_SECONDS)
    try:
        validate_native_gate(gate)
        # Official CUDA13.0 wheel index; runs before importing torch/torchvision.
        subprocess.run([sys.executable,'-m','pip','install','--index-url','https://download.pytorch.org/whl/cu130',
                        'torch==2.11.0+cu130','torchvision==0.26.0+cu130'],check=True,timeout=min(900,deadline-time.monotonic()))
        import torch,torchvision
        validate_runtime(torch.__version__,torchvision.__version__,torch.version.cuda,torch.cuda.is_available())
        if torch.cuda.get_device_name(0).split()[-1]!='T4':raise RuntimeError('T4 native device required')
        from google.colab import drive
        drive.mount('/content/drive') # Human OAuth may be required; no claim of automatic authorization.
        if binding_path is None:
            if dataset_root is None:raise ValueError('Actual completed dataset root or published binding required')
            from publish_training_binding import publish
            bridge=publish(project,dataset_root);binding_path=bridge['binding_path'];report['binding_publication']=bridge
        raw_binding=json.loads(Path(binding_path).read_text())
        binding=TrainingBinding(identity=DatasetIdentity(**raw_binding['identity']),
            **{k:v for k,v in raw_binding.items()if k!='identity'})
        validate_binding(binding)
        index_path=project/binding.source_index_relative;index=json.loads(index_path.read_text())
        dataset_root=(project/index['relative_root']).resolve()
        assert dataset_root.is_relative_to((project/'data/processed/camera_jitter_20261116').resolve())
        dataset_path=dataset_root/'paired_dataset.json';assert digest(dataset_path)==index['dataset_manifest_sha256']
        dataset=json.loads(dataset_path.read_text());norm_path=(dataset_root/dataset['normalization_file']).resolve()
        assert norm_path.is_relative_to(dataset_root)and digest(norm_path)==dataset['normalization_sha256']
        normalization=json.loads(norm_path.read_text());assert canonical(normalization)==binding.identity.normalization_hash
        for seed in [42,43,44]:load_binding_metadata(project,binding,normalization,seed)
        operation=project/'results/fullresnet200_20261128/training_seed43_44'/canonical(raw_binding)/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8])
        operation.mkdir(parents=True,exist_ok=False);write_once(operation/'binding.json',raw_binding)
        report['operation_root']=str(operation);report['native_runtime']=dict(torch=torch.__version__,torchvision=torchvision.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0))
        packages=[build_full(source_root,binding,seed)for seed in [43,44]]
        for package in packages:
            runid,_,_=expected_run(package)
            existing=verify_completed(project,package)
            if existing is not None:
                report['seeds'].append(dict(seed=package['seed'],status='VERIFIED_COMPLETED_SKIP',**existing));continue
            if time.monotonic()>=deadline:raise TimeoutError('Bounded operation deadline')
            package_path=operation/f"seed{package['seed']}_engine.json";write_once(package_path,package)
            local_log=Path('/content')/(runid+'.log');log=local_log.open('w')
            process=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--child',str(package_path)],stdout=log,stderr=subprocess.STDOUT)
            while process.poll()is None:
                remaining=deadline-time.monotonic()
                if remaining<=0:raise TimeoutError('Bounded operation deadline; preserving last durable checkpoint')
                try:process.wait(timeout=min(20,remaining))
                except subprocess.TimeoutExpired:pass
                log.flush()
                tail=local_log.read_text(errors='replace').splitlines()[-2:]
                print('TRAINING_PROGRESS',package['seed'],round(time.monotonic()-start,1),tail,flush=True)
            log.close();log=None;shutil.copyfile(local_log,operation/local_log.name)
            assert digest(local_log)==digest(operation/local_log.name)
            if process.returncode:raise RuntimeError('Training child failed; no automatic retry: '+str(process.returncode))
            completed=verify_completed(project,package)
            if completed is None:raise RuntimeError('Child exited without verified completed checkpoint')
            result=dict(seed=package['seed'],status='COMPLETED_VERIFIED',**completed)
            write_once(operation/f"seed{package['seed']}_verification.json",result)
            report['seeds'].append(result);print('TRAINING_SEED_DURABLE',result,flush=True)
        report['status']='COMPLETED'
    except BaseException as exc:
        report.update(status='FAILED',error=str(exc),traceback=traceback.format_exc())
        raise
    finally:
        finalize_operation(report=report,process=process,log=log,
            local_log=locals().get('local_log'),operation=operation,start=start,prior_handler=prior_handler)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--child',required=True);args=parser.parse_args()
    run_engine(json.loads(Path(args.child).read_text()),armed=True)
