"""Append-only camera-jitter200 source/export. No policy, env.step or training.

Exact original metadata, window and TRAIN-stat functions arrive as hashed source
references; original notebooks/data/checkpoints/config indices are read-only.
"""
import argparse, ast, atexit, hashlib, json, logging, math, os, pickle, random
import sys, tempfile, time, traceback, uuid, zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
import numpy as np
from camera_jitter import JitterSpec, render_with_jitter, angles_at
from static_sensor_worker import unpack, guarded_third

CAMERAS=['agentview','robot0_eye_in_hand']
RAW_SHA='68f2a8cfe2502de1224f0708fb82e46da07abce108c63e721d72fc1618272f37'
SPLIT_SHA='b08af1b501db1420ad95191fdba3d75c248e8e85481254172bb69bed91540dcf'
SPEC=JitterSpec(amplitude_deg=.5,frequency_hz=5.,seed=20261116)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def canonical(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def once(path, value):
    data=json.dumps(value,sort_keys=True,indent=2,allow_nan=False).encode()
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():assert path.read_bytes()==data;return
    temporary=path.with_name(path.name+'.tmp-'+uuid.uuid4().hex);temporary.write_bytes(data)
    assert temporary.read_bytes()==data
    # Single-worker new study: no overwrite of any accepted object.
    assert not path.exists();temporary.rename(path);assert path.read_bytes()==data


def definitions(source, names, context):
    tree=ast.parse(source)
    for name in names:
        found=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name]
        assert len(found)==1,name
        exec(compile(ast.get_source_segment(source,found[0]),'verified-reference-'+name,'exec'),context)


def state_at(states,frame,interpolate):
    control,sub=divmod(frame,10)
    if sub==0:return states[control].copy()
    return interpolate(states[control],states[control+1],sub/10.)


def save_npz(path,arrays):
    np.savez_compressed(path,**arrays)
    with np.load(path,allow_pickle=False) as z:
        assert set(z.files)==set(arrays)
        for k,v in arrays.items():np.testing.assert_array_equal(z[k],v)


def verify_nominal_segment(project, segment):
    """One true TRAIN orientation/render gate against preserved original RGB."""
    index=json.loads((project/'configs/processed_sources/paired_gpu_d200_tail_training_ready.json').read_text())
    assert index['paired_data_fingerprint']=='7e86659ebc890c6ce6aa7ec6907b3bfa63d0045ed30a580aac475b89384e15c7'
    root=(project/index['relative_root']).resolve();assert root.is_relative_to(project.resolve())
    assert sha(root/'paired_dataset.json')==index['dataset_manifest_sha256']
    dataset=json.loads((root/'paired_dataset.json').read_text());record=next(r for r in dataset['demos'] if r['demo_id']=='demo_10')
    folder=(root/record['relative_directory']).resolve();assert folder.is_relative_to(root)
    assert sha(folder/'manifest.json')==record['manifest_sha256'] and sha(folder/'rgb_policy_samples.npz')==record['rgb_sha256']
    result={'status':'PASS','reference_dataset_id':index['dataset_id'],'reference_rgb_sha256':record['rgb_sha256'],'demo':'demo_10','role':'TRAIN','bound_lsb':1,'comparisons':{}}
    with np.load(folder/'rgb_policy_samples.npz',allow_pickle=False) as original,np.load(segment/'raw_source.npz',allow_pickle=False) as generated:
        np.testing.assert_array_equal(original['control_steps'][:9],np.arange(2,11))
        for camera in CAMERAS:
            for suffix,offset in [('previous',-1),('current',0)]:
                expected=original[camera+'_'+suffix][:9];actual=generated[camera+'_frames'][(np.arange(2,11)+offset)*10]
                assert expected.dtype==actual.dtype==np.uint8 and expected.shape==actual.shape
                delta=np.abs(expected.astype(np.int16)-actual.astype(np.int16));maximum=int(delta.max())
                result['comparisons'][camera+'_'+suffix]={'max_lsb':maximum,'different_channels':int(np.count_nonzero(delta))}
                assert maximum<=1,('Nominal TRAIN RGB parity failed',camera,suffix,maximum)
    once(segment/'original_rgb_parity.json',result)
    return result


def reference_context(reference_root):
    manifest=json.loads((reference_root/'reference_manifest.json').read_text())
    for name,digest in manifest.items():assert sha(reference_root/name)==digest
    common=(reference_root/'02_cell4_payload0.py').read_text()
    tail=(reference_root/'03_cell4_payload3.py').read_text()
    context={'np':np,'Path':Path,'time':time,'S':SimpleNamespace(CAMERAS=CAMERAS),'HORIZON':16}
    tree=ast.parse(tail)
    policy=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='POLICY' for t in n.targets))
    context['POLICY']=ast.literal_eval(policy.value)
    definitions(common,['event_tensor','event_tensor_sorted'],context)
    definitions(tail,['make_metadata','Moments','fit_normalization'],context)
    return context,manifest


def verify_generation(root,pointer,protocol):
    p=json.loads(pointer.read_text());assert p['protocol_hash']==protocol
    folder=(root/p['relative_directory']).resolve();assert folder.is_relative_to(root.resolve())
    assert sha(folder/'manifest.json')==p['manifest_sha256']
    record=json.loads((folder/'manifest.json').read_text());assert record['protocol_hash']==protocol and record['status']=='COMPLETED'
    for name,identity in record['files'].items():
        path=folder/name;assert path.is_file() and path.stat().st_size==record['file_bytes'][name] and sha(path)==identity
    with np.load(folder/'rgb_policy_samples.npz',allow_pickle=False) as rgb,np.load(folder/'events_policy_samples.npz',allow_pickle=False) as ev:
        common=['control_steps','control_timestamps','action_targets','action_is_recorded','action_source_indices','proprio_previous','proprio_current']
        for key in common:np.testing.assert_array_equal(rgb[key],ev[key])
        assert len(rgb['control_steps'])==record['samples']
        with np.load(folder/'raw_source.npz',allow_pickle=False) as source:
            actions=source['actions'];states=source['states'];steps=np.arange(2,len(actions),dtype=np.int64)
            assert record['samples']==len(actions)-2 and len(states)==len(actions)
            np.testing.assert_array_equal(rgb['control_steps'],steps)
            requested=steps[:,None]+np.arange(16,dtype=np.int64);indices=np.minimum(requested,len(actions)-1)
            np.testing.assert_array_equal(rgb['action_source_indices'],indices)
            np.testing.assert_array_equal(rgb['action_is_recorded'],requested<len(actions))
            np.testing.assert_array_equal(rgb['action_targets'],actions[indices])
            props=np.c_[states[:,1:10],states[:,17:26]].astype(np.float32)
            np.testing.assert_array_equal(rgb['proprio_previous'],props[steps-1]);np.testing.assert_array_equal(rgb['proprio_current'],props[steps])
        for c in CAMERAS:
            for suffix in ['previous','current']:
                value=ev[c+'_'+suffix];assert value.dtype==np.float32 and value.shape==(len(steps),3,84,84) and np.isfinite(value).all() and (value>=0).all()
    return {'demo_id':record['demo_id'],'dataset_role':record['dataset_role'],'samples':record['samples'],
            'relative_directory':str(folder.relative_to(root)),'absolute_directory':str(folder),
            'manifest_sha256':p['manifest_sha256'],'rgb_sha256':record['files']['rgb_policy_samples.npz'],
            'events_sha256':record['files']['events_policy_samples.npz'],
            'source_candidate_fingerprint':record['source_candidate_fingerprint']}


def render_demo(raw, demo, role, destination, assets_root, ctx, protocol_hash, limit=None, amplitude=.5):
    import xml.etree.ElementTree as ET
    import h5py,mujoco,torch,cv2
    assert mujoco.__version__=='3.3.0' and np.__version__=='2.1.3' and cv2.__version__.startswith('4.14.'),(mujoco.__version__,np.__version__,cv2.__version__)
    with h5py.File(raw,'r') as h:
        group=h['data/'+demo];states=np.asarray(group['states'][:],np.float64);actions=np.asarray(group['actions'][:],np.float32)
        xml=group.attrs['model_file'];xml=xml.decode() if isinstance(xml,bytes) else xml
        assert len(states)==len(actions)==int(group.attrs['num_samples']) and len(states)>=18
    assert states.shape==(len(actions),32) and actions.shape[1:]==(7,)
    assert np.isfinite(states).all() and np.isfinite(actions).all() and (np.abs(actions)<=1+1e-6).all()
    np.testing.assert_allclose(states[:,0],np.arange(len(states))/20.,atol=1e-7,rtol=0)
    tree=ET.fromstring(xml);used={}
    for element in tree.iter():
        file=element.get('file')
        if file:
            rel=file.split('/robosuite/models/assets/',1)[1];path=(assets_root/rel).resolve()
            assert path.is_relative_to(assets_root.resolve()) and path.is_file();element.set('file',str(path));used[rel]=sha(path)
    assert len(used)==69
    model=mujoco.MjModel.from_xml_string(ET.tostring(tree,encoding='unicode'));data=mujoco.MjData(model)
    assert (model.nq,model.nv)==(16,15)
    class Sim:
        def __init__(self):self.model=model;self.data=data
        def forward(self):mujoco.mj_forward(model,data)
    sim=Sim();agent=int(mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_CAMERA,'agentview'));wrist=int(mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_CAMERA,'robot0_eye_in_hand'))
    assert min(agent,wrist)>=0
    renderer=None;emulators={};started=time.monotonic();render_s=emulator_s=0.;maximum=0
    count=(len(states)-1)*10+1 if limit is None else limit;assert 1<count<=(len(states)-1)*10+1
    times=np.arange(count,dtype=np.float64)/200.;images={c:np.empty((count,84,84,3),np.uint8) for c in CAMERAS};blocks={c:[] for c in CAMERAS};angle_history=[]
    frozen={k:getattr(model,k).copy() for k in ['body_pos','body_mass','body_inertia','geom_friction','geom_size','geom_pos','geom_quat','geom_rgba','mat_rgba','cam_pos','cam_quat','cam_fovy']}
    try:
        renderer=mujoco.Renderer(model,84,84);renderer._gl_context.make_current()
        from OpenGL import GL
        GL.glDisable(GL.GL_DITHER);vendor=GL.glGetString(GL.GL_VENDOR).decode();gpu=GL.glGetString(GL.GL_RENDERER).decode()
        assert 'nvidia' in vendor.lower() and 't4' in gpu.lower(),(vendor,gpu)
        opt=mujoco.MjvOption();opt.geomgroup[:]=[0,1,1,0,0,0]
        def draw(c):renderer.update_scene(data,camera=c,scene_option=opt);return renderer.render()
        random.seed(9218);np.random.seed(9218);torch.manual_seed(9218)
        emulators={c:ctx['new_emulator']() for c in CAMERAS}
        spec=JitterSpec(amplitude_deg=amplitude,frequency_hz=5.,seed=20261116)
        for frame,stamp in enumerate(times):
            state=state_at(states,frame,ctx['interpolated_state']);data.time=float(state[0]);data.qpos[:]=state[1:17];data.qvel[:]=state[17:];sim.forward()
            qp=data.qpos.copy();qv=data.qvel.copy();wp=data.cam_xpos[wrist].copy();wm=data.cam_xmat[wrist].copy()
            if frame==0:
                for _ in range(3):
                    for c in CAMERAS:draw(c)
            def read():
                nonlocal maximum
                output={}
                for c in CAMERAS:output[c],bound=guarded_third(lambda:draw(c));maximum=max(maximum,bound)
                np.testing.assert_array_equal(data.cam_xpos[wrist],wp);np.testing.assert_array_equal(data.cam_xmat[wrist],wm)
                return output
            begin=time.monotonic();observations=render_with_jitter(sim,{'agentview':agent},float(stamp),read,spec);render_s+=time.monotonic()-begin
            np.testing.assert_array_equal(data.qpos,qp);np.testing.assert_array_equal(data.qvel,qv);assert data.time==state[0]
            for key,value in frozen.items():np.testing.assert_array_equal(getattr(model,key),value)
            angle_history.append(angles_at(float(stamp),'agentview',spec))
            for c in CAMERAS:
                images[c][frame]=observations[c];begin=time.monotonic()
                ev=emulators[c].generate_events(cv2.cvtColor(observations[c],cv2.COLOR_RGB2GRAY),float(stamp));emulator_s+=time.monotonic()-begin
                if ev is not None and len(ev):blocks[c].append(np.asarray(ev,dtype=np.float32).copy())
            if frame and frame%1000==0:print('SOURCE_PROGRESS',demo,frame,count,flush=True)
    except BaseException as exc:
        if hasattr(exc,'reads'):save_npz(destination/'native_failure_reads.npz',{'reads':np.stack(exc.reads)})
        once(destination/'failure.json',{'demo':demo,'error':repr(exc),'traceback':traceback.format_exc(),'frame':locals().get('frame')})
        raise
    finally:
        for emulator in emulators.values():emulator.cleanup()
        if renderer is not None:renderer.close()
    once(destination/'scene_identity.json',{'original_xml_sha256':hashlib.sha256(xml.encode()).hexdigest(),'assets':used,'vendor':vendor,'renderer':gpu,'original_materials_preserved':True,
        'runtime':{'numpy':np.__version__,'torch':torch.__version__,'opencv':cv2.__version__,'mujoco':mujoco.__version__},'vopt_geomgroup':[0,1,1,0,0,0],'offscreen_samples':int(model.vis.quality.offsamples),'resolution':[84,84],'orientation':'direct MuJoCo Renderer top-origin; firstTRAIN compared to originalRGB source'})
    (destination/'original_scene.xml').write_text(xml,encoding='utf8')
    raw_events={c:(np.concatenate(blocks[c]) if blocks[c] else np.empty((0,4),np.float32)) for c in CAMERAS}
    for c in CAMERAS:
        events=raw_events[c];assert np.isfinite(events).all()
        if len(events):assert np.all(np.diff(events[:,0])>=-1e-7)
        raw_events[c]=events[np.argsort(events[:,0],kind='stable')] if len(events) and np.any(np.diff(events[:,0])<0) else events
    arrays={'timestamps':times,'states':states,'actions':actions,'agentview_angles_rad':np.asarray(angle_history)}
    arrays.update({c+'_frames':images[c] for c in CAMERAS});arrays.update({c+'_events':raw_events[c] for c in CAMERAS})
    save_npz(destination/'raw_source.npz',arrays)
    if limit is not None:
        once(destination/'segment_result.json',{'status':'COMPLETED','demo':demo,'role':role,'frames':count,'amplitude':amplitude,'physics_unchanged':True,'wrist_pose_unchanged':True,'max_same_pose_lsb':maximum,'event_counts':{c:len(v) for c,v in raw_events.items()},'render_seconds':render_s,'emulator_seconds':emulator_s,'elapsed_seconds':time.monotonic()-started})
        return
    props=np.c_[states[:,1:10],states[:,17:26]].astype(np.float32);metadata=ctx['make_metadata'](actions,props);steps=metadata['control_steps']
    rgb=dict(metadata);events=dict(metadata)
    for c in CAMERAS:
        for suffix,offset in [('previous',-1),('current',0)]:
            rgb[c+'_'+suffix]=images[c][(steps+offset)*10].copy()
            starts=(steps+offset-1)/20.;ends=(steps+offset)/20.
            events[c+'_'+suffix]=np.stack([ctx['event_tensor_sorted'](raw_events[c],float(a),float(b)) for a,b in zip(starts,ends)])
            # Independent full-scan interval path checks every exported window.
            for i,(a,b) in enumerate(zip(starts,ends)):
                np.testing.assert_array_equal(events[c+'_'+suffix][i],ctx['event_tensor'](raw_events[c],float(a),float(b)))
    for k in metadata:np.testing.assert_array_equal(rgb[k],events[k])
    save_npz(destination/'rgb_policy_samples.npz',rgb);save_npz(destination/'events_policy_samples.npz',events)
    files={p.name:sha(p) for p in destination.iterdir() if p.is_file()};file_bytes={p.name:p.stat().st_size for p in destination.iterdir() if p.is_file()}
    identity={'demo':demo,'raw':RAW_SHA,'scene':hashlib.sha256(xml.encode()).hexdigest(),'protocol_hash':protocol_hash,'source_sha256':files['raw_source.npz']}
    record={'status':'COMPLETED','schema':3,'demo_id':demo,'dataset_role':role,'samples':len(steps),'protocol_hash':protocol_hash,
            'dataset_id':ctx['dataset_id'],'export_code_sha256':ctx['export_code_sha256'],'export_protocol_hash':ctx['export_protocol_hash'],
            'source_candidate_fingerprint':canonical(identity),'files':files,'file_bytes':file_bytes,'visual_validation':{'jitter_source_prefix_parity':'PASS','scope':'new jitter pack versus new raw jitter source; not original nominal parity','all_event_windows_independently_rebuilt':'PASS','all_source_window_reconstruction':'PASS','independent_event_max_abs':0.},
            'coverage':{'demo_id':demo,'samples':len(steps),'total_actions':len(actions),'first_control_step':2,'last_control_step':len(actions)-1,'endpoint_repeat_slots':int((~metadata['action_is_recorded']).sum()),'metadata_parity':'PASS'},
            'timing':{'render_seconds':render_s,'emulator_seconds':emulator_s,'total_seconds':time.monotonic()-started},'max_same_pose_lsb':maximum,'tail_target_policy':ctx['POLICY']}
    once(destination/'manifest.json',record)
    return record


def run(payload, output, reference_root, dataset_base):
    import h5py,torch,cv2
    from screeninfo import get_monitors
    output.mkdir(parents=True,exist_ok=False);report={'status':'RUNNING','scope':'data only; zero policy/physics steps/training'}
    try:
        project=Path('/content/drive/MyDrive/DiffusionPolicyEvents');raw=project/'data/raw/lift_ph_raw.hdf5';split=json.loads((project/'configs/training/d200_rgb_event_train_val.json').read_text())
        assert canonical(split)==SPLIT_SHA and len(split['train_demos'])==160 and len(split['validation_demos'])==40
        assert set(split['train_demos']).isdisjoint(split['validation_demos'])
        print('RAW_METADATA',raw.stat().st_size,flush=True);begin=time.monotonic();assert sha(raw)==RAW_SHA;report['raw_hash_seconds']=time.monotonic()-begin
        ctx,reference_manifest=reference_context(reference_root)
        protocol={'version':'external-camera-jitter200-source-v1','raw_sha256':RAW_SHA,'split_canonical_sha256':SPLIT_SHA,'source_hz':200,'control_hz':20,'external_camera':'agentview','wrist_unchanged':True,'amplitude_deg':.5,'frequency_hz':5.,'motion_seed':20261116,'trajectory_time':'per-demo starts0; shared deterministic phase','materials':'original per-demo XML unchanged','canonical_read':'third of3 same-pose reads, all pairwise RGB max1LSB','policy':ctx['POLICY'],'reference_manifest':reference_manifest,'source_code_sha256':sha(Path(__file__)),'export_code_sha256':sha(Path(__file__)),'camera_module_sha256':sha(Path(__file__).with_name('camera_jitter.py')),'envelope_helper_sha256':sha(Path(__file__).with_name('full200_envelope.py')),'native_guard_helper_sha256':sha(Path(__file__).with_name('static_sensor_worker.py'))}
        protocol_hash=canonical(protocol);root=dataset_base/protocol_hash;root.mkdir(parents=True,exist_ok=True);once(root/'source_protocol.json',protocol)
        report.update(dataset_root=str(root),source_protocol_hash=protocol_hash)
        from full200_envelope import make_export_protocol
        export_protocol=make_export_protocol(protocol);once(root/'protocol.json',export_protocol)
        ctx.update(dataset_id='camera_jitter200_'+protocol_hash[:12],export_code_sha256=protocol['export_code_sha256'],export_protocol_hash=canonical(export_protocol))
        with tempfile.TemporaryDirectory(prefix='jitter200_') as tmp:
            unpack(payload,Path(tmp));assets=Path(tmp)/'assets';frozen=(Path(tmp)/'source/frozen.py').read_text()
            emulator_context={'__name__':'jitter200','atexit':atexit,'logging':logging,'math':math,'os':os,'pickle':pickle,'random':random,'sys':sys,'Optional':Optional,'np':np,'torch':torch,'cv2':cv2,'get_monitors':get_monitors,'logger':logging.getLogger('jitter200')}
            exec(compile((Path(tmp)/'source/emulator_utils.py').read_text(),'verified-utils','exec'),emulator_context)
            definitions((Path(tmp)/'source/emulator_source.py').read_text(),['EventEmulator'],emulator_context)
            emulator_context.update(EVENT_DEVICE='cpu',EVENT_OPTIONS={'tau_s':.05})
            definitions(frozen,['new_emulator','slerp_quaternion','interpolated_state'],emulator_context);ctx.update({k:emulator_context[k] for k in ['new_emulator','interpolated_state']})
            # One bounded true TRAIN integration inside this run, never an OOD seed.
            nominal=root/'train_integration'/('nominal_'+uuid.uuid4().hex);nominal.mkdir(parents=True,exist_ok=False)
            render_demo(raw,'demo_10','train',nominal,assets,ctx,protocol_hash,limit=101,amplitude=0.)
            nominal_gate=verify_nominal_segment(project,nominal)
            segment=root/'train_integration'/('jitter_'+uuid.uuid4().hex);segment.mkdir(parents=True,exist_ok=False)
            render_demo(raw,'demo_10','train',segment,assets,ctx,protocol_hash,limit=101,amplitude=.5)
            with np.load(nominal/'raw_source.npz',allow_pickle=False) as a,np.load(segment/'raw_source.npz',allow_pickle=False) as b:
                np.testing.assert_array_equal(a['states'],b['states']);np.testing.assert_array_equal(a['actions'],b['actions'])
                wrist_delta=int(np.abs(a['robot0_eye_in_hand_frames'].astype(np.int16)-b['robot0_eye_in_hand_frames'].astype(np.int16)).max());assert wrist_delta<=1
            once(segment/'gate.json',{'status':'PASS_TRUE_TRAIN_NATIVE_INTEGRATION','original_rgb_parity':nominal_gate,'jitter_wrist_vs_nominal_max_lsb':wrist_delta,'next':'full200 source generation','not_robot_success':True})
            records=[]
            for role,ids in [('train',split['train_demos']),('validation',split['validation_demos'])]:
                for demo in ids:
                    pointer=root/'paired_exports'/demo/'complete.json'
                    if pointer.exists():records.append(verify_generation(root,pointer,protocol_hash));print('REUSED_VERIFIED',demo,flush=True);continue
                    generation=root/'paired_exports'/demo/'generations'/uuid.uuid4().hex;generation.mkdir(parents=True,exist_ok=False)
                    render_demo(raw,demo,role,generation,assets,ctx,protocol_hash)
                    once(pointer,{'status':'COMPLETED','schema':3,'kind':'paired_tail_export','dataset_id':ctx['dataset_id'],'demo_id':demo,'protocol_hash':protocol_hash,'relative_directory':str(generation.relative_to(root)),'manifest_sha256':sha(generation/'manifest.json')})
                    records.append(verify_generation(root,pointer,protocol_hash));print('DURABLE_DEMO',len(records),'/200',demo,records[-1]['samples'],flush=True)
            # Second complete manifest/hash/readback pass independently of loop bookkeeping.
            checked=[verify_generation(root,root/'paired_exports'/r['demo_id']/'complete.json',protocol_hash) for r in records]
            assert checked==records and len(records)==200 and len({r['demo_id'] for r in records})==200
            totals={role:sum(r['samples'] for r in records if r['dataset_role']==role) for role in ['train','validation']};assert totals=={'train':7460,'validation':1806} and sum(totals.values())==9266
            normalization=ctx['fit_normalization'](records,split['train_demos']);assert normalization['proprio_sample_count']==7460 and normalization['action_target_count']==7460*16
            assert sha(raw)==RAW_SHA,'Original raw bytes changed during source construction'
            parent_index=json.loads((project/'configs/processed_sources/paired_gpu_d200_tail_training_ready.json').read_text())
            assert parent_index['paired_data_fingerprint']=='7e86659ebc890c6ce6aa7ec6907b3bfa63d0045ed30a580aac475b89384e15c7'
            parent_root=(project/parent_index['relative_root']).resolve();assert parent_root.is_relative_to(project.resolve())
            parent_norm=json.loads((parent_root/'paired_normalization.json').read_text())
            assert canonical(parent_norm)=='8cfb1b1d216f5c0c9752628ef745fa601c7ee1667c445e5c0d7b5a6dfc1355a5'
            for key in ['proprio_mean','proprio_std','action_mean','action_std','proprio_sample_count','action_target_count','endpoint_repeat_action_target_count']:
                np.testing.assert_array_equal(normalization[key],parent_norm[key],err_msg='Common-array normalization changed: '+key)
            once(root/'paired_normalization.json',normalization)
            from full200_envelope import build_envelope
            envelope=build_envelope(protocol=protocol,records=records,normalization=normalization,split=split,normalization_file_sha256=sha(root/'paired_normalization.json'),dataset_relative_root=str(root.relative_to(project)))
            dataset=envelope['dataset'];assert envelope['export_protocol']==export_protocol
            once(root/'paired_dataset.json',dataset);once(root/'training_ready_index.json',envelope['index'])
            for name in ['source_protocol.json','protocol.json','paired_normalization.json','paired_dataset.json','training_ready_index.json']:
                blob=(root/name).read_bytes();(output/name).write_bytes(blob);assert sha(output/name)==sha(root/name)
            report.update(status='COMPLETED',dataset_root=str(root),dataset_id=dataset['dataset_id'],dataset_manifest_sha256=sha(root/'paired_dataset.json'),normalization_sha256=sha(root/'paired_normalization.json'),totals=totals,demo_count=200,training_status='NOT_RUN')
    except BaseException as exc:report.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc());raise
    finally:
        once(output/'native_result.json',report);print('FULL200_RESULT',json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('payload',type=Path);p.add_argument('output',type=Path);p.add_argument('references',type=Path);p.add_argument('dataset_base',type=Path);a=p.parse_args();run(a.payload,a.output,a.references,a.dataset_base)
