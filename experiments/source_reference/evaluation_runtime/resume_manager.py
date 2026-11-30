"""Amended side-only continuation; all historical controls remain read-only."""
from pathlib import Path

# Import the preserved manager definitions into this namespace. Its main is never run.
_source=(Path(__file__).parent/'lighting_manager.py').read_text()
assert _source.count("if __name__=='__main__':run()") == 1
exec(compile(_source.replace("if __name__=='__main__':run()",''),'preserved_lighting_manager_definitions','exec'),globals())
from lighting_protocol import make_jobs as historical_jobs
from resume_protocol import make_jobs
from history_audit import audit_history,verify_history_unchanged

HISTORICAL_ROOT=PROJECT_ROOT/'results/lighting_development/seed42_lighting60_eab9d888b619'
_old_publish=publish


def publish_combined(old,new,status,error=None):
    report=_old_publish(old+new,status,error)
    report.update(completed_episodes=len(new),planned_episodes=20,
                  historical_control_episodes=len(old),combined_episodes=len(old)+len(new),
                  acquisition_contracts={'historical40':'v2 distinct-render tensor gate','new_side20':'v3 same-canonical-input computational gate'},
                  comparability='Primary native draw3/inference/scoring preserved; quality contract differs. Exploratory comparison, not one homogeneous 60-episode protocol.')
    report['limitations']+=['Native 1LSB renderer instability is not fixed; static gates cover only two TRAIN poses.',
                            'Synthetic Events from uint8 renderings; findings do not establish physical sensor superiority.']
    atomic_json(OUTPUT/'lighting_summary.json',report)
    return report


def delivery(old,new):
    selection=[];members={};coverage=[]
    for label,root,rows in [('historical030',HISTORICAL_ROOT,old),('side041',OUTPUT,new)]:
        for row in rows:
            pointer=root/'episodes'/(row['key']+'.json')
            members[label+'/episodes/'+row['key']+'.json']=pointer
            selected=row['environment_seed'] in [8100000,8100001]
            for relative,digest in row['artifacts'].items():
                name=Path(relative).name
                keep=name in {'initial_state.npy','trajectory.npz','steps.csv','acquisition_guard_summary.json','acquisition_read_audit.csv','event_equivalence.csv','render_stability_summary.json','render_stability.csv','stress_audit.json','presentation_audit.json','presentation_frames.csv','lighting_identity_gate.json','lighting_scene.xml','original_scene.xml','reset_contract.json'}
                coverage.append({'lineage':label,'key':row['key'],'original_relative_path':relative,
                                 'sha256':digest,'included_in_delivery':keep or (selected and name=='rollout.mp4'),
                                 'drive_root':str(root)})
                if keep or (selected and name=='rollout.mp4'):
                    path=safe_child(root,relative);assert sha_file(path)==digest
                    target=label+'/'+relative.replace('\\','/');members[target]=path
                    if selected and name=='rollout.mp4':selection.append({k:row[k] for k in ['key','modality','condition_id','environment_seed','policy_seed','sustained_success']}|{'path':target,'sha256':digest})
    assert len(selection)==12
    atomic_json(OUTPUT/'artifact_coverage.json',{'artifacts':coverage,'scope':'Original episode pointers retained. Included artifact hashes verified. Large unselected videos and policy_inputs remain on Drive and are explicitly listed; this is not a complete Drive backup.'})
    members['artifact_coverage.json']=OUTPUT/'artifact_coverage.json'
    for p in OUTPUT.iterdir():
        if p.is_file() and p.suffix in ['.json','.csv']:members['analysis041/'+p.name]=p
    atomic_json(OUTPUT/'montage_sources.json',{'episodes':selection,'playback_multiplier':.5,'selection':'Prospective first two resets, all conditions/modalities, including failures.','layout':'external observer left; agentview/wrist right','contracts':'40 v2 controls plus20 v3 side episodes, explicitly labelled'})
    members['montage_sources.json']=OUTPUT/'montage_sources.json'
    local=WORKSPACE/'lighting_analysis_and_video_sources.zip'
    manifest=[]
    with zipfile.ZipFile(local,'w',zipfile.ZIP_DEFLATED) as z:
        for name,p in sorted(members.items()):
            z.write(p,name);manifest.append({'path':name,'sha256':sha_file(p),'bytes':p.stat().st_size})
        z.writestr('delivery_manifest.json',json.dumps({'files':manifest,'selected_videos':12,'weights_included':False},indent=2))
    with zipfile.ZipFile(local) as z:assert z.testzip() is None
    target=OUTPUT/local.name;shutil.copyfile(local,target);assert sha_file(target)==sha_file(local)
    return {'path':str(target),'sha256':sha_file(target),'bytes':target.stat().st_size,'selected_videos':12}


def run():
    global OUTPUT,PROTOCOL_HASH,GPU_ENV,GPU_INDEX,GPU_LIBRARY,GRAPHICS,CACHED
    old=[];rows=[];history=None;start=time.perf_counter();outcome={'status':'FAILED','completed_episodes':0}
    signal.signal(signal.SIGTERM,interrupted)
    try:
        jobs=make_jobs(PANEL)
        identity={'version':'side20-canonical-audit-amendment041','panel':PANEL,'jobs':jobs,
                  'options':OPTIONS,'build_sha256':BUILD_SHA,'selected_checkpoints':SOURCES,
                  'amendment':PACKAGE['amendment'],'historical_root':str(HISTORICAL_ROOT),
                  'video_selection':PACKAGE['video_selection']}
        PROTOCOL_HASH=canonical(identity)
        candidate=PROJECT_ROOT/'results/lighting_development'/('seed42_side20_canonical_'+PROTOCOL_HASH[:12])
        assert not candidate.exists(), 'One authorized operation only; existing target requires reconciliation, no automatic retry'
        OUTPUT=candidate
        OUTPUT.mkdir(parents=True);(OUTPUT/'episodes').mkdir()
        atomic_json(OUTPUT/'protocol.json',identity)
        print('STAGE: READ_ONLY historical40 complete artifact validation; never reschedule controls',flush=True)
        old,history=audit_history(HISTORICAL_ROOT,PANEL,globals())
        atomic_json(OUTPUT/'historical40_readonly_audit.json',history)
        print('STAGE: dependency setup',flush=True)
        runtime=prepare_dependencies();atomic_json(SESSION/'runtime.json',runtime)
        print('STAGE: unchanged TRAIN/data/4500 checkpoint audit',flush=True)
        audit_inputs();CACHED=cache_checkpoints()
        assert all(r['step']==4500 for r in CACHED.values())
        GPU_ENV,GPU_INDEX,GPU_LIBRARY,probe=hardware_selection();GRAPHICS=probe['graphics']
        assert GRAPHICS['hardware_nvidia_verified'] is True
        print('STAGE: ORIGINAL unmodified full source gate',flush=True)
        request=source_request(OPTIONS['scene_demo'],'train',SCENE_SOURCE_PROTOCOL_HASH,GPU_INDEX,GPU_LIBRARY)
        source_gate=run_process(PRODUCTION_WORKER_PATH,{**request,'id':'original_source_gate041','task':'online','offline_directory':str(SOURCE_FOLDER)},GPU_ENV,SESSION/'source_gate041',900)
        assert source_gate['parity']['status']==source_gate['physics_noninterference']['status']==source_gate['physics']['status']=='PASS'
        assert source_gate['parity']['event_max_abs']<=1e-5
        atomic_json(OUTPUT/'runtime_source_gate.json',{'runtime':runtime,'graphics':GRAPHICS,'source_gate':source_gate})
        for condition in conditions():
            print('STAGE: STATIC_READINESS before any policy episode',condition['id'],flush=True)
            result=run_process(RESUME_WORKER_PATH,live_request('canonical_static','rgb','best',condition_id=condition['id']),GPU_ENV,SESSION/('static_'+condition['id']),600)
            assert result['status']=='PASS'
        for modality in ['rgb','events']:
            print('STAGE: unchanged normal model/packed input preflight',modality,flush=True)
            result=run_process(RESUME_WORKER_PATH,live_request('preflight',modality,'best'),GPU_ENV,SESSION/('normal_preflight_'+modality),600)
            assert result['status']=='PASS'
            print('STAGE: side model/V2E/scene identity preflight',modality,flush=True)
            result=run_process(RESUME_WORKER_PATH,live_request('stress_preflight',modality,'best',condition_id='side_moderate'),GPU_ENV,SESSION/('side_preflight_'+modality),600)
            assert result['status']=='PASS' and result['lighting_identity_gate']['status']=='PASS'
        print('STAGE: ALL_READINESS_GATES_PASS; registered missing20 only',flush=True)
        for job in jobs:
            reference_row=next(r for r in old if r['environment_seed']==job['environment_seed'] and r['condition_id']=='normal' and r['modality']=='rgb')
            reference=str(safe_child(HISTORICAL_ROOT,next(n for n in reference_row['artifacts'] if Path(n).name=='initial_state.npy')))
            print('RUN_EPISODE',len(rows)+1,'/20',job['key'],flush=True)
            result=run_process(RESUME_WORKER_PATH,live_request('episode',job['modality'],'best',job=job,initial_reference=reference),GPU_ENV,SESSION/('worker_'+job['key']),1200)
            row=verified_episode(OUTPUT,PROTOCOL_HASH,job)
            assert result['status']=='COMPLETED' and row is not None
            assert row['acquisition_guard']['contract']['version']=='fixed-three-native-draws-one-level-canonical-dual-v2e-v3'
            verify_paired_reset(job,row,rows);rows.append(row)
            publish_combined(old,rows,'RUNNING')
            print('DURABLE_EPISODES',len(rows),'/20',job['key'],'sustained',row['sustained_success'],flush=True)
        verify_history_unchanged(history,sha_file)
        outcome=publish_combined(old,rows,'COMPLETED')
        print('STAGE: save twelve preselected full video sources and analysis',flush=True)
        outcome['delivery']=delivery(old,rows)
    except BaseException as exc:
        outcome={'status':'FAILED','completed_episodes':len(rows),'error':repr(exc),'traceback':traceback.format_exc()}
        print(outcome['traceback'],flush=True)
        if 'OUTPUT' in globals():publish_combined(old,rows,'FAILED',outcome['error'])
    finally:
        if history is not None:
            try:outcome['historical40_unchanged']=verify_history_unchanged(history,sha_file)
            except BaseException as exc:outcome.update(status='FAILED',historical_integrity_error=repr(exc))
        outcome.update(ended_utc=utc(),elapsed_seconds=time.perf_counter()-start)
        atomic_json(WORKSPACE/'operation_result.json',outcome)
        if 'OUTPUT' in globals():
            outcome['output_directory']=str(OUTPUT)
            atomic_json(OUTPUT/'execution_result.json',outcome)
            shutil.copytree(SESSION,OUTPUT/'sessions'/WORKSPACE.name,dirs_exist_ok=False)
            assert load_json(OUTPUT/'execution_result.json')==outcome
            outcome['remote_result_sha256']=sha_file(OUTPUT/'execution_result.json')
        atomic_json(WORKSPACE/'operation_result.json',outcome)
        print('SIDE20_CANONICAL_RESULT',json.dumps(outcome,default=json_default),flush=True)
    if outcome['status']!='COMPLETED':raise RuntimeError('Readiness or side20 failed; preserve and release, no automatic retry')


if __name__=='__main__':run()
