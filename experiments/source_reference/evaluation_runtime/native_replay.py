"""Replay saved states using native Robosuite offscreen reads. No policy or stepping."""
import ast,csv,hashlib,importlib.metadata,json,os,signal,sys,time,traceback,xml.etree.ElementTree as ET
from pathlib import Path
os.environ['MUJOCO_GL']='egl';os.environ['PYOPENGL_PLATFORM']='egl'
import numpy as np
import mujoco,cv2,robosuite
from robosuite.utils.binding_utils import MjSim,MjRenderContextOffscreen
from OpenGL import GL
from probe_contract import verify_bytes,observation_sequence,save_checkpoint,checked_asset
from graphics_evidence import persist_and_require
from floor_profile079 import MODES,apply_floor_profile,judge
from material_lookup076 import floor_material_id

ROOT=Path(__file__).parent;IDENTITY_ONLY=os.environ.get('DIAGNOSTIC_IDENTITY_ONLY')=='1';OUT=ROOT/'session'/'renderer_confirmation079';OUT.mkdir(parents=True,exist_ok=True)
PACKAGE=json.loads((ROOT/'package.json').read_text());D=ROOT/'inputs'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for name,expected in PACKAGE['input_sha256'].items():verify_bytes((D/name).read_bytes(),expected)
for name in ['mujoco','robosuite','numpy']:
 assert importlib.metadata.version(name)=={'mujoco':'3.3.0','robosuite':'1.5.1','numpy':'2.1.3'}[name]
assert cv2.__version__=='4.14.0'
worker=json.loads((D/'worker_result.json').read_text());xml=D/'lighting_scene.xml'
original_trajectory_sha=next(v for k,v in worker['artifacts'].items() if Path(k).name=='trajectory.npz')
assert sha(D/'trajectory.npz')==original_trajectory_sha=='406ab37f83c04b458233255bfa5c4a384ed60660cb65e69cdb833499a2299416'
assert sha(xml)==worker['lighting_identity_gate']['variant_scene_sha256']
assets=Path(robosuite.__file__).parent/'models/assets';tree=ET.fromstring(xml.read_text());verified={}
for element in tree.iter():
 name=element.get('file')
 if name:
  if '/robosuite/models/assets/' in name:
   relative=name.split('/robosuite/models/assets/',1)[1];p=checked_asset(assets,relative,PACKAGE['assets'])
   key=p.relative_to(assets.resolve()).as_posix();verified[key]=sha(p)
  else:
   p=D/Path(name).name;assert p.name in PACKAGE['input_sha256'];verify_bytes(p.read_bytes(),PACKAGE['input_sha256'][p.name])
  element.set('file',str(p))
scene=ET.tostring(tree,encoding='unicode')
ctx={'np':np};source=(D/'interpolation_source.py').read_text()
exec(compile(source,'preserved-interpolation','exec'),ctx)
states=np.load(D/'trajectory.npz',allow_pickle=False)['states'];sequence=observation_sequence(states,ctx['interpolated_state'])
report={'status':'RUNNING','scope':'Saved incident native-image diagnostic only; no policy/V2E/newrobot episode. Fresh wrapper context, not all original environment history.','input_sha256':PACKAGE['input_sha256'],'asset_count':len(verified),'modes':[],
 'runtime':{name:importlib.metadata.version(name) for name in ['mujoco','robosuite','numpy']},'opencv':cv2.__version__,'render_only':True}

def save():
 (OUT/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')

def stop(*_):raise KeyboardInterrupt('Native renderer diagnostic termination requested; checkpoint partial evidence')
signal.signal(signal.SIGTERM,stop)

def mode_replay(mode):
 sim=MjSim.from_xml_string(scene)
 floor_id=floor_material_id(sim.model);floor_profile=apply_floor_profile(sim.model.mat_reflectance,floor_id,mode)
 assert int(sim.model.vis.quality.offsamples)==4
 render=MjRenderContextOffscreen(sim,device_id=0)
 # Robosuite MujocoEnv._reset_internal visual-only defaults (base.py334-335).
 render.vopt.geomgroup[0]=0;render.vopt.geomgroup[1]=1
 compiled={name:hashlib.sha256(np.asarray(getattr(sim.model,name)).tobytes()).hexdigest() for name in worker['lighting_identity_gate']['compiled_array_sha256']}
 assert compiled==worker['lighting_identity_gate']['compiled_array_sha256']
 graphics={}
 for k,v in [('vendor',GL.GL_VENDOR),('renderer',GL.GL_RENDERER),('version',GL.GL_VERSION)]:
  value=GL.glGetString(v);graphics[k]=value.decode(errors='replace') if value is not None else None
 import robosuite.utils.binding_utils as binding
 provenance={'context_class':type(render.gl_ctx).__name__,'context_module':type(render.gl_ctx).__module__,'device_id':render.device_id,'binding_mujoco_gl':getattr(binding,'_MUJOCO_GL',None),'binding_sha256':sha(Path(binding.__file__)),'environment':{k:os.environ.get(k) for k in ['MUJOCO_GL','PYOPENGL_PLATFORM','MUJOCO_EGL_DEVICE_ID','CUDA_VISIBLE_DEVICES','__EGL_VENDOR_LIBRARY_FILENAMES','__EGL_VENDOR_LIBRARY_DIRS','LD_LIBRARY_PATH','LIBGL_ALWAYS_SOFTWARE','GALLIUM_DRIVER','MESA_LOADER_DRIVER_OVERRIDE']}}
 (OUT/'actual_binding_utils.py').write_bytes(Path(binding.__file__).read_bytes())
 report['identity_file']=str(OUT/(mode+'_graphics_identity.json'));save()
 try:identity=persist_and_require(OUT/(mode+'_graphics_identity.json'),graphics,provenance,require=not IDENTITY_ONLY)
 except BaseException:sim.free();raise
 if IDENTITY_ONLY:
  sim.free();return {'mode':mode,'graphics':graphics,'logical_reads':0,'render_calls':0,'gray_ambiguous_camera_pairs':0,'identity_only':True}
 before_dither=bool(GL.glIsEnabled(GL.GL_DITHER));rows=[];frames=[];saved_read_ids=[];dither_observed=set()
 report['active_visual_profile']={'mode':mode,'offsamples':int(sim.model.vis.quality.offsamples),'scope':'Controlled floor reflectance hypothesis; DITHERoff/MSAA4 in ALL modes; no policy evaluation'};save()
 try:
  for read,item in enumerate(sequence):
   sim.set_state_from_flattened(item['state']);sim.forward();state_before=sim.get_state().flatten().copy();draws=[]
   for draw in range(3):
    images=[]
    for camera in ['agentview','robot0_eye_in_hand']:
     render.gl_ctx.make_current()
     GL.glDisable(GL.GL_DITHER)
     if mode=='finish':GL.glFinish()
     image=np.ascontiguousarray(sim.render(height=84,width=84,camera_name=camera)[::-1])
     if mode=='finish':GL.glFinish()
     dither_observed.add(bool(GL.glIsEnabled(GL.GL_DITHER)));images.append(image)
    draws.append(images)
   np.testing.assert_array_equal(state_before,sim.get_state().flatten())
   for camera_index,camera in enumerate(['agentview','robot0_eye_in_hand']):
    a,b=draws[1][camera_index],draws[2][camera_index]
    delta=np.abs(a.astype(np.int16)-b.astype(np.int16));gray=np.abs(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY).astype(np.int16)-cv2.cvtColor(b,cv2.COLOR_RGB2GRAY).astype(np.int16))
    rows.append({'logical_read':read,'source_index':item['source_index'],'canonical_timestamp':item['timestamp'],'simulation_time':float(item['state'][0]),'camera':camera,'rgb_changed_values':int(np.count_nonzero(delta)),'rgb_max_abs':int(delta.max()),'gray_changed_pixels':int(np.count_nonzero(gray)),'gray_max_abs':int(gray.max())})
   if read in [0,801,2341,2342,2343,2344,2351] or (len(frames)<40 and any(r['rgb_max_abs']>1 for r in rows[-2:])):
    frames.append(np.asarray(draws));saved_read_ids.append(read)
   if read%200==0:
    save_checkpoint(OUT,mode,rows,frames,saved_read_ids);report['active_mode']={'mode':mode,'completed_logical_reads':read+1};save()
    print('RENDER_PROGRESS',mode,read,'/2352',flush=True)
  result={'mode':mode,'graphics':graphics,'model_offsamples':int(sim.model.vis.quality.offsamples),'context_offsamples':int(render.con.offSamples),'floor_profile':floor_profile,'initial_dither':before_dither,'dither_after_reads':sorted(dither_observed),'geomgroup':render.vopt.geomgroup.tolist(),'logical_reads':len(sequence),'render_calls':len(sequence)*6,'rgb_max_abs_observed':max(r['rgb_max_abs']for r in rows),'rgb_bound_violations':sum(r['rgb_max_abs']>1 for r in rows),'saved_read_ids':saved_read_ids,'rgb_ambiguous_camera_pairs':sum(r['rgb_changed_values']>0 for r in rows),'gray_ambiguous_camera_pairs':sum(r['gray_changed_pixels']>0 for r in rows),'compiled_array_sha256':compiled,'state_unchanged_during_reads':True}
  return result
 finally:
  try:save_checkpoint(OUT,mode,rows,frames,saved_read_ids)
  finally:sim.free()

try:
 if IDENTITY_ONLY:
  report['modes'].append(mode_replay('matte_floor0'));report['status']='IDENTITY_ONLY_NO_IMAGE_SEQUENCE'
 else:
  for mode in MODES:
   report['modes'].append(mode_replay(mode));save()
  report['decision']=judge(report['modes']);report['status']='COMPLETED_RENDER_PROFILE_DIAGNOSTIC'

 report['interpretation']='No validated repair. Context/history differences remain; any candidate requires unchanged V2E gates and comparability validation before new rollouts.'
except BaseException:
 report.update(status='FAILED',error=traceback.format_exc());raise
finally:
 report['output_sha256']={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='report.json'};save()
 print('NATIVE_RENDER_DIAGNOSTIC_RESULT',json.dumps(report),flush=True)
