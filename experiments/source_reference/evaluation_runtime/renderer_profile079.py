"""Explicit provisional GL profile; no pixel transformation or acceptance relaxation."""
import ast,hashlib,json
from pathlib import Path
from fatal_capture066 import instrument
from material_lookup076 import floor_material_id
PROFILE='matte_floor_dither_off_msaa4_v2'
def install_profile_guard(ctx,folder,original_install,gl=None):
 if gl is None:
  from OpenGL import GL as gl
 helper=ctx['helper'];source=Path(helper.__file__).read_text()
 changed=instrument(source);node=next(n for n in ast.parse(changed).body if isinstance(n,ast.FunctionDef)and n.name=='install_render_stability')
 exec(compile(ast.Module(body=[node],type_ignores=[]),'fatal_capture066_observational_overlay','exec'),helper.__dict__)
 raw=ctx['get_observation'];state={'profile':PROFILE,'observations':0,'pixel_edits':0,'adaptive_retries':0,'msaa_required':4,'source_guard_max_rgb':1}
 ctx['_renderer_profile']=state
 def controlled_observation(env):
  material=floor_material_id(env.sim.model)
  assert float(env.sim.model.mat_reflectance[material])==0.,'Matte floor required before native observation'
  state.update(floor_material_id=material,floor_reflectance=0.)
  render=env.sim._render_context_offscreen;assert render is not None
  render.gl_ctx.make_current();assert int(render.con.offSamples)==4,'MSAA4 required; no silent visual-domain switch'
  vendor=gl.glGetString(gl.GL_VENDOR);vendor=vendor.decode()if isinstance(vendor,bytes)else str(vendor)
  assert 'NVIDIA'in vendor,'Native NVIDIA renderer required'
  gl.glDisable(gl.GL_DITHER);assert not bool(gl.glIsEnabled(gl.GL_DITHER))
  value=raw(env)
  assert not bool(gl.glIsEnabled(gl.GL_DITHER)),'DITHER unexpectedly re-enabled'
  state.update(observations=state['observations']+1,vendor=vendor,context_offsamples=int(render.con.offSamples),dither_enabled=False)
  ctx['_fatal_capture_metadata']=dict(state)
  if state['observations']==1 or state['observations']%200==0:save_profile()
  return value
 ctx['get_observation']=controlled_observation
 original_install(ctx,folder)
 def save_profile():
  target=Path(folder)/'renderer_profile_audit.json';target.write_text(json.dumps(state,indent=2),encoding='utf8')
 ctx['_save_renderer_profile']=save_profile
 save_profile()
