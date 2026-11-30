"""Unscored static scene sensor diagnostic. No policy, env.step or optimizer.

Default requires NVIDIA T4. --allow-cpu is a separately labelled local check.
"""
import argparse, ast, atexit, hashlib, json, logging, math, os, pickle, random
import sys, tempfile, time, zipfile
from pathlib import Path
from typing import Optional
import numpy as np
from camera_jitter import JitterSpec, render_with_jitter, angles_at

PAYLOAD_SHA = 'a1ec3338410c08c53091ba8eba5a72cbb299ddda1f5ebf9b4e9dbfac64fc03a5'


class NativeReadFailure(AssertionError):
    def __init__(self, maximum, reads):
        super().__init__('native same-pose read exceeded 1LSB',maximum)
        self.reads=reads


def guarded_third(draw):
    reads = [draw().copy() for _ in range(3)]
    assert all(a.dtype == np.uint8 and a.shape == (84,84,3) for a in reads)
    maximum = max(int(np.abs(a.astype(np.int16)-b.astype(np.int16)).max())
                  for a,b in [(reads[0],reads[1]),(reads[0],reads[2]),(reads[1],reads[2])])
    if maximum>1:raise NativeReadFailure(maximum,reads)
    return reads[2], maximum


def unpack(payload, root):
    assert hashlib.sha256(payload.read_bytes()).hexdigest() == PAYLOAD_SHA
    with zipfile.ZipFile(payload) as z:
        assert z.testzip() is None
        manifest = json.loads(z.read('manifest.json'))
        for name, sha in manifest.items():
            target = (root/name).resolve(); assert target.is_relative_to(root.resolve())
            blob = z.read(name); assert hashlib.sha256(blob).hexdigest() == sha
            target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(blob)
    return manifest


def run(payload, output, allow_cpu=False):
    import xml.etree.ElementTree as ET
    import mujoco, torch, cv2
    from screeninfo import get_monitors
    started = time.monotonic(); output.mkdir(parents=True,exist_ok=False)
    report = {'status':'RUNNING','scope':'one static saved scene/state, sensory-only; zero policy/physics steps/training',
              'payload_sha256':PAYLOAD_SHA,'frames_per_arm':81,'source_hz':200,'duration_s':.4,
              'floor_reflectance':0.,'scientific_fix':False,'arms':{},'limitations':[
                  'Static one-scene diagnostic, not robot success or training feasibility.',
                  'All-image event activity is not attribution to cube motion.',
                  'Same-pose 1LSB guard does not establish distinct-render Event invariance.']}
    renderer = None
    try:
        with tempfile.TemporaryDirectory(prefix='static_sensor_') as tmp:
            root=Path(tmp);manifest=unpack(payload,root)
            tree=ET.parse(root/'pilot/original_scene.xml');assets=set()
            for element in tree.iter():
                file=element.get('file')
                if file:
                    rel=file.split('/robosuite/models/assets/',1)[1]
                    asset=(root/'assets'/rel).resolve();assert asset.is_relative_to((root/'assets').resolve()) and asset.is_file()
                    element.set('file',str(asset));assets.add(rel)
            assert len(assets)==69
            floor=next(e for e in tree.iter('material') if e.get('name')=='floorplane')
            assert float(floor.get('reflectance'))==.01;floor.set('reflectance','0')
            model=mujoco.MjModel.from_xml_string(ET.tostring(tree.getroot(),encoding='unicode'));data=mujoco.MjData(model)
            with np.load(root/'pilot/trajectory.npz',allow_pickle=False) as z:state=z['states'][0].copy()
            assert state.shape==(32,) and (model.nq,model.nv)==(16,15)
            data.time=state[0];data.qpos[:]=state[1:17];data.qvel[:]=state[17:];mujoco.mj_forward(model,data)
            class Sim:
                def __init__(self):self.model=model;self.data=data
                def forward(self):mujoco.mj_forward(model,data)
            sim=Sim();agent=int(mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_CAMERA,'agentview'))
            wrist=int(mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_CAMERA,'robot0_eye_in_hand'));assert min(agent,wrist)>=0
            frozen={k:getattr(model,k).copy() for k in ['body_mass','body_inertia','geom_friction','geom_size','geom_pos','geom_quat','cam_pos','cam_quat']}
            qpos=data.qpos.copy();qvel=data.qvel.copy();initial_time=data.time
            wrist_pos=data.cam_xpos[wrist].copy();wrist_mat=data.cam_xmat[wrist].copy()
            renderer=mujoco.Renderer(model,84,84);renderer._gl_context.make_current()
            from OpenGL import GL
            GL.glDisable(GL.GL_DITHER)
            vendor=GL.glGetString(GL.GL_VENDOR).decode();gpu=GL.glGetString(GL.GL_RENDERER).decode()
            native='nvidia' in vendor.lower() and 't4' in gpu.lower()
            report.update(vendor=vendor,renderer=gpu,native_t4_verified=native,
                          execution_kind='ACTUAL_NATIVE_T4' if native else 'LOCAL_CPU_DIAGNOSTIC',
                          runtime={'mujoco':mujoco.__version__,'torch':torch.__version__,'numpy':np.__version__,'opencv':cv2.__version__},asset_count=69)
            assert native or allow_cpu, ('NVIDIA T4 required',vendor,gpu)
            opt=mujoco.MjvOption();opt.geomgroup[:]=[0,1,1,0,0,0]
            def draw(camera):
                renderer.update_scene(data,camera=camera,scene_option=opt)
                return renderer.render()
            # Warm the renderer without feeding the emulator.
            for _ in range(3):draw('agentview');draw('robot0_eye_in_hand')
            baseline_direct,_=guarded_third(lambda:draw('agentview'))
            baseline_zero,_=render_with_jitter(sim,{'agentview':agent},0.,lambda:guarded_third(lambda:draw('agentview')),JitterSpec(amplitude_deg=0))
            report['zero_vs_direct_max_lsb']=int(np.abs(baseline_direct.astype(np.int16)-baseline_zero.astype(np.int16)).max())
            assert report['zero_vs_direct_max_lsb']<=1
            ctx={'__name__':'static_sensor','atexit':atexit,'logging':logging,'math':math,'os':os,'pickle':pickle,'random':random,
                 'sys':sys,'Optional':Optional,'np':np,'torch':torch,'cv2':cv2,'get_monitors':get_monitors,'logger':logging.getLogger('sensor')}
            exec(compile((root/'source/emulator_utils.py').read_text(encoding='utf8'),'verified-utils','exec'),ctx)
            source=(root/'source/emulator_source.py').read_text(encoding='utf8')
            node=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='EventEmulator')
            exec(compile(ast.get_source_segment(source,node),'verified-v2e','exec'),ctx)
            ctx.update(EVENT_DEVICE='cpu',EVENT_OPTIONS={'tau_s':.05})
            source=(root/'source/frozen.py').read_text(encoding='utf8')
            for name in ['new_emulator','build_event_tensor']:
                node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
                exec(compile(ast.get_source_segment(source,node),'verified-'+name,'exec'),ctx)
            saved={'timestamps':np.arange(81,dtype=np.float64)/200.,'static_state':state}
            for label,amplitude in [('zero',0.),('jitter',.5)]:
                spec=JitterSpec(amplitude_deg=amplitude,frequency_hz=5.,seed=20261116)
                random.seed(9218);np.random.seed(9218);torch.manual_seed(9218)
                emulator=ctx['new_emulator']();images=[];wrists=[];events=[];angles=[];guard_max=0;arm_start=time.monotonic()
                try:
                    for stamp in saved['timestamps']:
                        def complete_read():
                            a,ma=guarded_third(lambda:draw('agentview'))
                            w,mw=guarded_third(lambda:draw('robot0_eye_in_hand'))
                            np.testing.assert_array_equal(data.cam_xpos[wrist],wrist_pos);np.testing.assert_array_equal(data.cam_xmat[wrist],wrist_mat)
                            return a,w,max(ma,mw)
                        a,w,maximum=render_with_jitter(sim,{'agentview':agent},float(stamp),complete_read,spec)
                        images.append(a);wrists.append(w);angles.append(angles_at(float(stamp),'agentview',spec));guard_max=max(guard_max,maximum)
                        ev=emulator.generate_events(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY),float(stamp))
                        if ev is not None and len(ev):events.append(np.asarray(ev,dtype=np.float32).copy())
                        for key,value in frozen.items():np.testing.assert_array_equal(getattr(model,key),value)
                        np.testing.assert_array_equal(data.qpos,qpos);np.testing.assert_array_equal(data.qvel,qvel);assert data.time==initial_time
                finally:emulator.cleanup()
                raw=np.concatenate(events) if events else np.empty((0,4),np.float32)
                tensors=np.stack([ctx['build_event_tensor'](raw,float(end)-.05,float(end)) for end in np.arange(1,9)/20.])
                saved[label+'_frames']=np.stack(images);saved[label+'_wrist_frames']=np.stack(wrists)
                saved[label+'_events']=raw;saved[label+'_tensors']=tensors;saved[label+'_angles_rad']=np.asarray(angles)
                report['arms'][label]={'amplitude_deg':amplitude,'frequency_hz':5.,'motion_seed':20261116,
                    'events_total':len(raw),'events_positive':int(np.count_nonzero(raw[:,3]>0)),
                    'events_negative':int(np.count_nonzero(raw[:,3]<=0)),
                    'active_pixels_per_50ms':[int(np.count_nonzero((t[0]+t[1])>0)) for t in tensors],
                    'same_pose_max_lsb':guard_max,'elapsed_seconds':time.monotonic()-arm_start}
            delta=np.abs(saved['zero_wrist_frames'].astype(np.int16)-saved['jitter_wrist_frames'].astype(np.int16))
            report['wrist_cross_arm_max_lsb']=int(delta.max());assert delta.max()<=1
            np.savez_compressed(output/'sensor_arrays.npz',**saved)
            with np.load(output/'sensor_arrays.npz',allow_pickle=False) as z:
                for k,v in saved.items():np.testing.assert_array_equal(z[k],v)
            tiles=[]
            for label in ['zero','jitter']:
                tiles.append(np.concatenate([saved[label+'_frames'][i] for i in [0,10,20,40,60,80]],axis=1))
            contact=np.concatenate(tiles,axis=0);assert cv2.imwrite(str(output/'contact_sheet.png'),cv2.cvtColor(contact,cv2.COLOR_RGB2BGR))
            report.update(status='COMPLETED',physics_unchanged=True,camera_pose_restored=True,
                          npz_sha256=hashlib.sha256((output/'sensor_arrays.npz').read_bytes()).hexdigest())
    except BaseException as exc:
        import traceback
        report.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
        if hasattr(exc,'reads'):np.savez_compressed(output/'native_failure_reads.npz',reads=np.stack(exc.reads))
        partial={}
        for key in ['state','images','wrists','angles']:
            if key in locals() and len(locals()[key]):partial[key]=np.asarray(locals()[key])
        if partial:np.savez_compressed(output/'partial_failure_arrays.npz',**partial)
        raise
    finally:
        if renderer is not None:renderer.close()
        report['elapsed_seconds']=time.monotonic()-started
        (output/'native_result.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
        print('STATIC_SENSOR_RESULT',json.dumps(report,allow_nan=False),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('payload',type=Path);parser.add_argument('output',type=Path);parser.add_argument('--allow-cpu',action='store_true')
    args=parser.parse_args();run(args.payload,args.output,args.allow_cpu)
