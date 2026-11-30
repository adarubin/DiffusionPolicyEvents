"""Fail-closed GL identity evidence and explicit EGL environment selection."""
import json, os
from pathlib import Path

def persist_and_require(path,graphics,provenance,require=True):
 vendor=str(graphics.get('vendor') or '').lower();renderer=str(graphics.get('renderer') or '').lower()
 valid='nvidia' in vendor and 't4' in renderer and not any(x in renderer for x in ['llvmpipe','softpipe','software','swrast'])
 record={'graphics':graphics,'provenance':provenance,'hardware_t4_verified':valid,'scope':'Current fresh diagnostic context; not a recovered038identity or a scientific repair.'}
 path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
 temporary.write_text(json.dumps(record,indent=2),encoding='utf8');os.replace(temporary,path)
 print('ACTUAL_GL_IDENTITY',json.dumps(record),flush=True)
 if require:assert valid,'Native NVIDIA/T4 identity required; actual identity saved before rejection'
 return record

def selected_environment(parent,library,vendor_file):
 library=Path(library);assert library.is_file() and library.name.startswith('libEGL_nvidia.so'),'Existing NVIDIA vendor library required'
 resolved=library.resolve();vendor_file=Path(vendor_file)
 vendor_file.write_text(json.dumps({'file_format_version':'1.0.0','ICD':{'library_path':str(resolved)}}),encoding='utf8')
 env=dict(parent);env.update(MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',MUJOCO_EGL_DEVICE_ID='0')
 for key in ['LIBGL_ALWAYS_SOFTWARE','MESA_LOADER_DRIVER_OVERRIDE','GALLIUM_DRIVER','__EGL_VENDOR_LIBRARY_DIRS']:env.pop(key,None)
 env['LD_LIBRARY_PATH']=':'.join(dict.fromkeys([str(library.parent),str(resolved.parent)]+[x for x in env.get('LD_LIBRARY_PATH','').split(':') if x]))
 env['__EGL_VENDOR_LIBRARY_FILENAMES']=str(vendor_file.resolve())
 return env
