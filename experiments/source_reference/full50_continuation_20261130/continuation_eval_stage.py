import json
from pathlib import Path
C=json.loads(Path(__file__).with_suffix(".json").read_text())
ACTUAL_INPUTS=C["inputs"]
SHARED_NATIVE_GATE=C["native_gate"]
GLOBAL_DEADLINE=C["deadline"]
"""Small external-package bootstrap; no Drive access before native budget gate."""
import base64
from datetime import datetime,timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback


def sha(data):return hashlib.sha256(data).hexdigest()


def load_package(path,descriptor):
    compressed=Path(path).read_bytes()
    assert len(compressed)==descriptor['compressed_bytes']
    assert sha(compressed)==descriptor['compressed_sha256'],'Compressed package SHA mismatch'
    raw=gzip.decompress(compressed)
    assert len(raw)==descriptor['package_bytes'] and sha(raw)==descriptor['package_sha256'],'Exact package bytes changed'
    package=json.loads(raw)
    assert package['build_sha256']==descriptor['build_sha256']
    assert sha(json.dumps({k:v for k,v in package.items() if k!='build_sha256'},sort_keys=True,separators=(',',':')).encode())==descriptor['build_sha256']
    assert package['options']['planned_episodes']==250 and len(package['jitter_frozen_batch'])==250
    assert len(package['original_module_sha256'])==17
    for name,digest in package['original_module_sha256'].items():assert sha(package['modules'][name].encode())==digest
    return package,raw


def persist_report(work,project,mounted,report):
    if work is None:return
    path=work/'slim_launcher_result.json'
    path.write_text(json.dumps(report,indent=2,default=str),encoding='utf8')
    print('SLIM_LAUNCHER_REPORT_SHA256',sha(path.read_bytes()),str(path),flush=True)
    if mounted:
        destination=project/'diagnostics/camera_jitter_existing750_slim'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        destination.mkdir(parents=True,exist_ok=False)
        target=destination/path.name;shutil.copyfile(path,target)
        assert target.read_bytes()==path.read_bytes()
        print('SLIM_DURABLE_REPORT',str(target),sha(target.read_bytes()),flush=True)
        if (work/'appearance_preservation.py').is_file():
            sys.path.insert(0,str(work))
            from appearance_preservation import preserve_attempt
            print('SLIM_DURABLE_ATTEMPT',json.dumps(preserve_attempt(work,project,report,timeout=25)),flush=True)


def run_slim(*,armed,gate,descriptor,gate_source,drive,runtime,
             project_root='/content/drive/MyDrive/DiffusionPolicyEvents',workspace_parent='/content'):
    work=None;process=None;log=None;mounted=False;start=time.monotonic()
    project=Path(project_root)
    report=dict(operation='FULLRESNET50_CONTINUATION_FIXED250',status='NOT_STARTED',
                package_sha256=descriptor['package_sha256'],release_status='NOT_REQUESTED')
    def deadline(*unused):raise TimeoutError('Bounded existing750 bootstrap/work deadline')
    try:
        assert armed is True,'Unarmed; actual native Resources observation required'
        # User authorizes consumption of the available Colab balance. Detect the
        # actual GPU on every run; do not fabricate a rate or balance reading.
        gpu=subprocess.run(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],
                           capture_output=True,text=True,check=True,timeout=20).stdout.strip()
        assert len(gpu.splitlines())==1 and 'T4' in gpu, 'One T4 GPU required by the original renderer gates'
        report['native_gate']=SHARED_NATIVE_GATE
        assert time.time()<GLOBAL_DEADLINE
        report.update(status='RUNNING',gpu_observed=gpu,billing_rate='NOT_READ_IN_NOTEBOOK')
        print('ACTUAL_GPU',gpu,'fresh run; billing rate not read by notebook',flush=True)
        # Absolute allocation deadline includes package access, setup and allwork.
        assert hasattr(signal,'SIGALRM'),'Colab Linux alarm required'
        signal.signal(signal.SIGALRM,deadline)
        remaining=GLOBAL_DEADLINE-time.time()
        assert remaining>0
        signal.setitimer(signal.ITIMER_REAL,remaining)
        work=Path(tempfile.mkdtemp(prefix='existing750-slim-',dir=workspace_parent))
        # Gate and alarm precede mount and any payload read/install/native call.
        drive.mount('/content/drive',timeout_ms=300000)
        mounted=True;print('SLIM_DRIVE_MOUNTED',flush=True)
        package,raw=load_package(project/descriptor['drive_filename'],descriptor)
        (work/'package.json').write_bytes(raw)
        assert (work/'package.json').read_bytes()==raw
        for name,source in package['modules'].items():
            assert Path(name).name==name and name.endswith('.py')
            path=work/name;path.write_text(source,encoding='utf8')
            assert sha(path.read_bytes())==sha(source.encode())
        (work/'inputs').mkdir()
        for name,encoded in package['inputs_b64'].items():
            assert Path(name).name==name
            data=base64.b64decode(encoded,validate=True)
            assert sha(data)==package['input_sha256'][name]
            path=work/'inputs'/name;path.write_bytes(data);assert path.read_bytes()==data
        print('SLIM_EXACT_PACKAGE_VERIFIED',descriptor['package_sha256'],len(raw),'250jobs/original17 unchanged',flush=True)
        # Binding uses a separate interpreter so a previously loaded NumPy cannot
        # survive the pinned installation in the notebook kernel.
        req=work/'binding_numpy_requirements.txt'
        req.write_text('numpy==2.1.3 --hash=sha256:5641516794ca9e5f8a4d17bb45446998c6554704d888f86df9b200e66bdcce56\n')
        subprocess.run([sys.executable,'-m','pip','install','--no-deps','--force-reinstall','--only-binary=:all:','--require-hashes','-r',str(req)],check=True,timeout=180)
        binding_script=work/'bind_actual.py'
        binding_script.write_text('import json\nfrom pathlib import Path\nfrom new_model_runtime import materialize\nprint("ACTUAL_BINDING",json.dumps(materialize(Path(__file__).parent / "package.json",'+repr(ACTUAL_INPUTS)+')),flush=True)\n')
        binding_run=subprocess.run([sys.executable,'-u',str(binding_script)],cwd=str(work),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=1800)
        print('BINDING_DIAGNOSTIC_OUTPUT',binding_run.stdout,flush=True)
        (work/'binding_diagnostic.log').write_text(binding_run.stdout,encoding='utf8')
        if binding_run.returncode:
            report['binding_diagnostic_output']=binding_run.stdout[-12000:]
            raise RuntimeError('Model binding failed; see BINDING_DIAGNOSTIC_OUTPUT')
        # Narrow administrative repair: SESSION.name is always "session" and
        # collides on resume. Keep the exact scientific package and protocol ID.
        manager_path=work/'appearance_manager.py'
        manager=manager_path.read_text(encoding='utf8')
        old1="OUTPUT/'new_source_preflights'/SESSION.name/str(seed)"
        old2="OUTPUT/'runtime_confirmations'/SESSION.name"
        assert manager.count(old1)==1 and manager.count(old2)==1
        manager=manager.replace(old1,"OUTPUT/'new_source_preflights'/WORKSPACE.name/str(seed)")
        manager=manager.replace(old2,"OUTPUT/'runtime_confirmations'/WORKSPACE.name")
        anchor="   print('RESUME_EXISTING_EXACT_PROTOCOL',PROTOCOL_HASH,flush=True)"
        assert manager.count(anchor)==1
        archive='''   archive=OUTPUT/'prior_snapshots'/WORKSPACE.name
   archive.mkdir(parents=True,exist_ok=False)
   for previous in OUTPUT.iterdir():
    if previous.is_file():
     target=archive/previous.name;shutil.copy2(previous,target)
     assert sha_file(previous)==sha_file(target)
   print('RESUME_PRIOR_FILES_ARCHIVED',str(archive),flush=True)
'''
        manager=manager.replace(anchor,anchor+'\n'+archive.rstrip())
        patched_path=work/'appearance_manager_resume_patched.py'
        compile(manager,str(patched_path),'exec')
        patched_path.write_text(manager,encoding='utf8')
        assert sha(manager_path.read_bytes())==sha(package['modules']['appearance_manager.py'].encode())
        report['administrative_resume_patch']='unique-workspace-dir-v1'
        report['patched_manager_sha256']=sha(patched_path.read_bytes())
        print('RESUME_ADMIN_PATCH',report['patched_manager_sha256'],flush=True)
        log=open(work/'manager.log','w',encoding='utf8');position=0;last_progress=time.monotonic();seen=set()
        process=subprocess.Popen([sys.executable,'-u',str(work/'appearance_manager_resume_patched.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        while process.poll() is None:
            try:process.wait(timeout=20)
            except subprocess.TimeoutExpired:pass
            with open(work/'manager.log',encoding='utf8',errors='replace') as stream:
                stream.seek(position);chunk=stream.read();position=stream.tell()
            if chunk:
                print(chunk,end='',flush=True)
                for line in chunk.splitlines():
                    token=None
                    if any(x in line for x in ['STAGE:','Verified tail exports:','Verified exact checkpoint:','RUN_EPISODE','DURABLE_EPISODES','RESUME_VERIFIED']):token=line.strip()
                    match=re.search(r"^(\S+).*?'step':\s*(\d+)",line)
                    if match:token=match.group(1)+':step:'+match.group(2)
                    if token and token not in seen:seen.add(token);last_progress=time.monotonic()
            if process.poll() is None and time.monotonic()-last_progress>600:
                raise TimeoutError('No meaningful setup/robot progress for ten minutes; preserve and release')
        log.close();log=None
        result=work/'operation_result.json';assert result.is_file(),'Manager result absent; manager.log retained'
        report.update(json.loads(result.read_text()));report['manager_exit_code']=process.returncode
        assert process.returncode==0 and report['status']=='COMPLETED' and report['completed_episodes']==250
    except BaseException as exc:
        report.update(status='FAILED',error=repr(exc),launcher_traceback=traceback.format_exc())
        print(report['launcher_traceback'],flush=True)
    finally:
        try:
            # Everything including failure publication is inside bounded release.
            signal.signal(signal.SIGALRM,deadline);signal.setitimer(signal.ITIMER_REAL,108)
            if process is not None and process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=75)
                except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL)
            if log is not None:log.close()
            report.update(elapsed_seconds_total=time.monotonic()-start,release_status='REQUESTED_NOT_ACTUAL_RELEASE_VERIFIED')
            persist_report(work,project,mounted,report)
        except BaseException as final_error:
            report['finalization_error']=repr(final_error)
            print('SLIM_FINALIZATION_ERROR',repr(final_error),flush=True)
        finally:
            try:signal.setitimer(signal.ITIMER_REAL,0)
            finally:pass # Shared parent always releases the one allocation
    return report


from google.colab import drive
R=run_slim(armed=True,gate=C["gate"],descriptor=C["descriptor"],gate_source="",drive=drive,runtime=None)
Path(__file__).with_suffix(".result.json").write_text(json.dumps(R,default=str))
assert R["status"]=="COMPLETED",R
