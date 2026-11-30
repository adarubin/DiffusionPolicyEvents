"""Bounded development-only lighting orchestration over the preserved evaluator."""
import ast, base64, csv, hashlib, importlib, importlib.util, importlib.metadata
import json, math, os, shutil, signal, subprocess, sys, tempfile, time, traceback, uuid, zipfile
from pathlib import Path
from datetime import datetime, timezone
import numpy as np

WORKSPACE=Path(__file__).parent
PACKAGE=json.loads((WORKSPACE/'package.json').read_text())
PROJECT_ROOT=Path('/content/drive/MyDrive/DiffusionPolicyEvents')
SESSION=WORKSPACE/'session';SESSION.mkdir(exist_ok=True)
MODULES=PACKAGE['modules'];OPTIONS=PACKAGE['options'];PANEL=PACKAGE['panel']
BUILD_SHA=PACKAGE['build_sha256']
for filename,text in MODULES.items():
    assert hashlib.sha256((WORKSPACE/filename).read_bytes()).hexdigest()==hashlib.sha256(text.encode()).hexdigest()
    globals()[filename[:-3].upper()+'_PATH']=WORKSPACE/filename
FROZEN_PATH=VERIFIED_VERIFIED_PAIRED_V4_PATH
LIBRARY_WORKER_PATH=VERIFIED_LIBRARY_WORKER_PATH
sys.path.insert(0,str(WORKSPACE))
for name in ['common.py','d200_contract.py','contracts.py']:
    exec(compile(MODULES[name],name,'exec'),globals())
body=[n for n in ast.parse(MODULES['source_controller.py']).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]
exec(compile(ast.Module(body=body,type_ignores=[]),'source_controller.py','exec'),globals())
exec(compile(MODULES['controller.py'],'controller.py','exec'),globals())
import stress_conditions
from lighting_protocol import make_jobs, conditions, video_jobs
stress_conditions.CONDITIONS=conditions()


def interrupted(*_):raise KeyboardInterrupt('Bounded lighting manager was stopped.')


def publish(rows,status,error=None):
    groups=[];paired=[];condition_changes=[]
    for condition in conditions():
        name=condition['id']
        for modality in ['rgb','events']:
            group=[r for r in rows if r['modality']==modality and r['condition_id']==name]
            n=len(group);s=sum(r['sustained_success'] for r in group)
            groups.append({'condition_id':name,'modality':modality,'checkpoint_step':4500,
                'completed':n,'planned':10,'sustained_success':s,'rate':s/n if n else None,
                'any_success':sum(r['any_success'] for r in group)})
        a={r['environment_seed']:r for r in rows if r['modality']=='rgb' and r['condition_id']==name}
        b={r['environment_seed']:r for r in rows if r['modality']=='events' and r['condition_id']==name}
        common=sorted(a.keys()&b.keys())
        pairs=[(bool(a[s]['sustained_success']),bool(b[s]['sustained_success'])) for s in common]
        paired.append({'condition_id':name,'paired_n':len(pairs),'both_success':sum(x and y for x,y in pairs),
            'rgb_only':sum(x and not y for x,y in pairs),'events_only':sum(y and not x for x,y in pairs),
            'both_fail':sum(not x and not y for x,y in pairs),
            'events_minus_rgb_pp':100*sum(int(y)-int(x) for x,y in pairs)/len(pairs) if pairs else None})
    for modality in ['rgb','events']:
        for reference in ['normal','uniform_reference_matched']:
            a={r['environment_seed']:r for r in rows if r['modality']==modality and r['condition_id']==reference}
            b={r['environment_seed']:r for r in rows if r['modality']==modality and r['condition_id']=='side_moderate'}
            common=sorted(a.keys()&b.keys());diff=[int(b[s]['sustained_success'])-int(a[s]['sustained_success']) for s in common]
            condition_changes.append({'modality':modality,'reference':reference,'paired_n':len(diff),
                'gained':sum(x==1 for x in diff),'lost':sum(x==-1 for x in diff),
                'side_minus_reference_pp':100*sum(diff)/len(diff) if diff else None})
    report={'status':status,'study_role':'development_only','protocol_hash':PROTOCOL_HASH,
        'completed_episodes':len(rows),'planned_episodes':60,'training_seed':42,'checkpoint_step':4500,
        'training_performed':False,'groups':groups,'paired_modalities':paired,'paired_condition_changes':condition_changes,
        'error':error,'updated_utc':utc(),'video_selection':PACKAGE['video_selection'],
        'limitations':['One fixed trained pair; ten paired resets; not confirmatory.','Approximate TRAIN-only RGB mean-matched control, not calibrated lux/HDR/exposure.','Synthetic noiseless Events; uint8 source can already lose information.','Frozen600/continuation160 remain separate and unchanged.']}
    atomic_json(OUTPUT/'lighting_summary.json',report)
    write_csv(OUTPUT/'condition_summary.csv',groups)
    write_csv(OUTPUT/'paired_modalities.csv',paired)
    write_csv(OUTPUT/'paired_condition_changes.csv',condition_changes)
    write_csv(OUTPUT/'episode_summary.csv',[{k:r[k] for k in ['key','modality','condition_id','checkpoint_step','environment_seed','policy_seed','steps','sustained_success','any_success','wall_seconds']} for r in rows])
    return report


def make_delivery(rows):
    chosen={j['key'] for j in video_jobs(make_jobs(PANEL))}
    whitelist={'steps.csv','initial_state.npy','trajectory.npz','reset_contract.json',
               'acquisition_guard_summary.json','render_stability_summary.json',
               'stress_audit.json','presentation_audit.json','presentation_frames.csv',
               'lighting_identity_gate.json','lighting_scene.xml','original_scene.xml'}
    members={str(p.relative_to(OUTPUT)) for p in OUTPUT.iterdir() if p.is_file() and p.suffix in ['.json','.csv']}
    selected=[]
    for row in rows:
        members.add('episodes/'+row['key']+'.json')
        for name,digest in row['artifacts'].items():
            base=Path(name).name
            if base in whitelist or (row['key'] in chosen and base=='rollout.mp4'):
                assert sha_file(safe_child(OUTPUT,name))==digest
                members.add(name)
                if row['key'] in chosen and base=='rollout.mp4':
                    selected.append({'key':row['key'],'relative_video':name,'sha256':digest,
                        'modality':row['modality'],'condition_id':row['condition_id'],
                        'environment_seed':row['environment_seed'],'policy_seed':row['policy_seed'],
                        'steps':row['steps'],'sustained_success':row['sustained_success']})
    assert len(selected)==12
    atomic_json(OUTPUT/'montage_sources.json',{'selection':PACKAGE['video_selection'],'episodes':selected,
        'target_playback_multiplier':.5,'source_playback_multiplier':1.,
        'scope':'Full preselected episodes, including failures; final montage generated on local CPU after GPU release.'})
    members.add('montage_sources.json')
    target=OUTPUT/'lighting_analysis_and_video_sources.zip'
    temporary=WORKSPACE/'lighting_analysis_and_video_sources.zip'
    manifest=[]
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as z:
        for name in sorted(members):
            p=safe_child(OUTPUT,name);z.write(p,name)
            manifest.append({'path':name,'sha256':sha_file(p),'bytes':p.stat().st_size})
        z.writestr('delivery_manifest.json',json.dumps({'files':manifest,'weights_included':False,'selected_videos':12},indent=2))
    with zipfile.ZipFile(temporary) as z:assert z.testzip() is None
    shutil.copyfile(temporary,target);assert sha_file(temporary)==sha_file(target)
    return {'path':str(target),'sha256':sha_file(target),'bytes':target.stat().st_size,'selected_videos':12}


def run():
    global OUTPUT,PROTOCOL_HASH,GPU_ENV,GPU_INDEX,GPU_LIBRARY,GRAPHICS,CACHED
    rows=[];outcome={'status':'FAILED','completed_episodes':0};start=time.perf_counter()
    signal.signal(signal.SIGTERM,interrupted)
    try:
        jobs=make_jobs(PANEL);assert len(jobs)==60
        identity={'version':'lift-side-lighting-development60-v1','panel':PANEL,
            'jobs':jobs,'options':OPTIONS,'selected_checkpoints':SOURCES,
            'build_sha256':BUILD_SHA,'data_fingerprint':DATA_HASH,'normalization_hash':NORM_HASH,
            'video_selection':PACKAGE['video_selection']}
        PROTOCOL_HASH=canonical(identity)
        candidate=PROJECT_ROOT/'results/lighting_development'/('seed42_lighting60_'+PROTOCOL_HASH[:12])
        if (candidate/'execution_result.json').is_file() and load_json(candidate/'execution_result.json')['status']=='COMPLETED':
            raise RuntimeError('Study already completed; no rerun or overwrite is permitted.')
        OUTPUT=candidate;OUTPUT.mkdir(parents=True,exist_ok=True);(OUTPUT/'episodes').mkdir(exist_ok=True)
        if (OUTPUT/'protocol.json').exists():assert canonical(load_json(OUTPUT/'protocol.json'))==PROTOCOL_HASH
        else:atomic_json(OUTPUT/'protocol.json',identity)
        print('STAGE: dependency setup',flush=True)
        runtime=prepare_dependencies();atomic_json(SESSION/'runtime.json',runtime)
        assert sha_file(FROZEN_PATH)==FROZEN_SHA and sha_file(VERIFIED_SOURCE_WORKER_PATH)==SOURCE_SHA
        print('STAGE: audit unchanged paired TRAIN source and parent4500 models',flush=True)
        audit_inputs();CACHED=cache_checkpoints()
        assert all(r['step']==4500 for r in CACHED.values())
        atomic_json(OUTPUT/'checkpoint_metadata.json',{'sources':SOURCES,'records':RUN_RECORDS})
        GPU_ENV,GPU_INDEX,GPU_LIBRARY,probe=hardware_selection();GRAPHICS=probe['graphics']
        assert GRAPHICS['hardware_nvidia_verified'] is True
        print('STAGE: original unmodified source gate',flush=True)
        request=source_request(OPTIONS['scene_demo'],'train',SCENE_SOURCE_PROTOCOL_HASH,GPU_INDEX,GPU_LIBRARY)
        source_gate=run_process(PRODUCTION_WORKER_PATH,{**request,'id':'fresh_complete_source_gate','task':'online','offline_directory':str(SOURCE_FOLDER)},GPU_ENV,SESSION/'fresh_complete_source_gate',900)
        assert source_gate['parity']['status']==source_gate['physics_noninterference']['status']==source_gate['physics']['status']=='PASS'
        assert source_gate['parity']['event_max_abs']<=1e-5
        atomic_json(OUTPUT/'runtime_source_gate.json',{'runtime':runtime,'graphics':GRAPHICS,'source_gate':source_gate})
        for modality in ['rgb','events']:
            print('STAGE: original4500 model preflight',modality,flush=True)
            result=run_process(LIGHTING_WORKER_PATH,live_request('preflight',modality,'best'),GPU_ENV,SESSION/('normal_preflight_'+modality),600)
            assert result['status']=='PASS'
        for condition in conditions()[1:]:
            for modality in ['rgb','events']:
                print('STAGE: declared lighting and persistent V2E gate',condition['id'],modality,flush=True)
                request=live_request('stress_preflight',modality,'best',condition_id=condition['id'])
                result=run_process(LIGHTING_WORKER_PATH,request,GPU_ENV,SESSION/('lighting_preflight_'+condition['id']+'_'+modality),600)
                assert result['status']=='PASS' and result['lighting_identity_gate']['status']=='PASS'
        print('STAGE: ALL_LIGHTING_AND_SOURCE_GATES_PASS; beginning registered60 episodes',flush=True)
        for job in jobs:
            row=verified_episode(OUTPUT,PROTOCOL_HASH,job)
            if row is None:
                reference=next((str(safe_child(OUTPUT,next(n for n in x['artifacts'] if Path(n).name=='initial_state.npy'))) for x in rows if x['environment_seed']==job['environment_seed']),None)
                print('RUN_EPISODE',len(rows)+1,'/60',job['key'],flush=True)
                result=run_process(LIGHTING_WORKER_PATH,live_request('episode',job['modality'],'best',job=job,initial_reference=reference),GPU_ENV,SESSION/('worker_'+job['key']),1200)
                row=verified_episode(OUTPUT,PROTOCOL_HASH,job)
                assert result['status']=='COMPLETED' and row is not None
            verify_paired_reset(job,row,rows);rows.append(row)
            publish(rows,'RUNNING')
            print('DURABLE_EPISODES',len(rows),'/60',job['key'],'sustained',row['sustained_success'],flush=True)
        outcome=publish(rows,'COMPLETED')
        print('STAGE: publishing compact evidence and twelve complete video sources',flush=True)
        outcome['delivery']=make_delivery(rows)
    except BaseException as exc:
        outcome={'status':'ABORTED' if isinstance(exc,KeyboardInterrupt) else 'FAILED',
                 'completed_episodes':len(rows),'error':repr(exc),'traceback':traceback.format_exc()}
        if 'OUTPUT' in globals():publish(rows,outcome['status'],outcome['error'])
        print(outcome['traceback'],flush=True)
    finally:
        outcome.update(ended_utc=utc(),elapsed_seconds=time.perf_counter()-start)
        if 'OUTPUT' in globals():
            outcome['output_directory']=str(OUTPUT)
            atomic_json(OUTPUT/'execution_result.json',outcome)
            shutil.copytree(SESSION,OUTPUT/'sessions'/WORKSPACE.name,dirs_exist_ok=False)
            saved=OUTPUT/'execution_result.json';assert load_json(saved)==outcome
            outcome['remote_result_sha256']=sha_file(saved)
        atomic_json(WORKSPACE/'operation_result.json',outcome)
        print('LIGHTING_SCREEN_RESULT',json.dumps(outcome,default=json_default),flush=True)
    if outcome['status']!='COMPLETED':raise RuntimeError('Lighting screen incomplete; preserve all attempts and do not change seeds.')


if __name__=='__main__':run()
