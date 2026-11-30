"""Apply the approved appearance after original source/checkpoint initialization."""
import hashlib,json
from pathlib import Path
import numpy as np
from appearance_scene import appearance_xml, verify_transform
from appearance_protocol import conditions
MODEL_ARRAYS=['body_mass','body_inertia','body_pos','body_quat','jnt_type','jnt_pos','jnt_axis','dof_damping','geom_friction','geom_size','geom_pos','geom_quat','geom_rgba','geom_matid','mesh_vert','mesh_face','cam_pos','cam_quat','cam_fovy','cam_bodyid','qpos0','actuator_gainprm','actuator_biasprm','light_pos','light_dir','light_diffuse','light_ambient','light_active']
def prepare_context(ctx,condition,folder):
 assert condition == next(c for c in conditions() if c['id']==condition['id'])
 folder=Path(folder);original=ctx['SCENE_XML'];variant,audit=appearance_xml(original,condition['id'],folder)
 verify_transform(original,variant,audit)
 if variant!=original:
  a=ctx['mujoco'].MjModel.from_xml_string(original);b=ctx['mujoco'].MjModel.from_xml_string(variant)
  for key in ['nq','nv','ngeom','nbody','ncam','nu']:assert getattr(a,key)==getattr(b,key)
  assert a.opt.timestep==b.opt.timestep
  for key in MODEL_ARRAYS:np.testing.assert_array_equal(getattr(a,key),getattr(b,key),err_msg='Appearance altered '+key)
  audit['compiled_array_sha256']={k:hashlib.sha256(np.asarray(getattr(a,k)).tobytes()).hexdigest()for k in MODEL_ARRAYS}
  del a,b
 audit.update(condition_definition=condition,original_scene_sha256=hashlib.sha256(original.encode()).hexdigest(),variant_scene_sha256=hashlib.sha256(variant.encode()).hexdigest(),source_scene_verified_before_variant=True)
 (folder/'original_scene.xml').write_text(original,encoding='utf8');(folder/'lighting_scene.xml').write_text(variant,encoding='utf8')
 (folder/'lighting_identity_gate.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
 ctx['SCENE_XML']=variant;ctx['_lighting_identity_gate']=audit
 return audit
