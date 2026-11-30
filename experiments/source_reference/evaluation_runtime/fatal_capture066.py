"""Diagnostic-only preservation overlay; original rejection and draw selection unchanged."""
import hashlib,json
from pathlib import Path
import numpy as np
ORIGINAL_SHA='ee77cb475a9589ab21634c16b7316dfdec5abe95625fef29213335a0c28c0079'

def save_safely(folder,row,draws,before,state_after,metadata):
 try:
  folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
  stem=folder/('fatal_native_read_'+str(row['logical_read']).zfill(6));assert not stem.with_suffix('.npz').exists()
  assert len(draws)==3
  arrays={'flattened_state_after':np.asarray(state_after).copy()}
  for i,images in enumerate(draws,1):
   for camera,image in images.items():arrays[camera+'_draw'+str(i)]=np.asarray(image).copy()
  target=stem.with_suffix('.npz');np.savez_compressed(target,**arrays)
  per_camera={}
  for camera in draws[1]:
   if camera=='proprio':continue
   delta=draws[2][camera].astype(np.int16)-draws[1][camera].astype(np.int16)
   per_camera[camera]={'rgb_max_abs_uint8':int(np.abs(delta).max()),'rgb_changed_color_values':int(np.count_nonzero(delta))}
  record=dict(row=row,before_state_digests=before,per_camera=per_camera,metadata=metadata,npz_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),scope='Exact already captured native draws at fatal read; no additional observation, retry, image transform or accepted Event feed.')
  stem.with_suffix('.json').write_text(json.dumps(record,indent=2,default=lambda x:x.tolist()if hasattr(x,'tolist')else str(x)),encoding='utf8')
  return {'path':str(target),'sha256':record['npz_sha256']}
 except BaseException as exc:return {'error':repr(exc),'scope':'Secondary diagnostic export failure; original acquisition exception must remain primary.'}

def instrument(source):
 assert hashlib.sha256(source.encode()).hexdigest()==ORIGINAL_SHA,'Original source identity mismatch'
 anchor="        if not all(states_unchanged) or not row['last_two_rgb_within_bound'] or not prop_exact:\n"
 assert source.count(anchor)==1
 extra="            from fatal_capture066 import save_safely\n            ctx['_fatal_capture_result']=save_safely(ctx['_render_stability_folder'],row,draws,before,env.sim.get_state().flatten(),ctx.get('_fatal_capture_metadata',{}))\n"
 return source.replace(anchor,anchor+extra)
