"""Exact OpenCV lock in a disposable fresh Colab manager before any data audit."""
from pathlib import Path
import json,subprocess,sys,time
FAMILIES=['opencv-python','opencv-contrib-python','opencv-python-headless','opencv-contrib-python-headless']
REQUIREMENT=('opencv-python-headless==4.14.0.94 '
 '--hash=sha256:5e02669eac0ba67b2a22d7245af1e8ee1a2ef1185ee526a063d8f0555224bd52 '
 '--hash=sha256:211e581f5a4670acbbe08fff36a35e9946039d2eea28b80394632d036d1be527\n')
VERIFY_SCRIPT='''import cv2,numpy,json,importlib.metadata as m
families=['opencv-python','opencv-contrib-python','opencv-python-headless','opencv-contrib-python-headless']
installed={}
for name in families:
 try:installed[name]=m.version(name)
 except m.PackageNotFoundError:pass
assert installed=={'opencv-python-headless':'4.14.0.94'},installed
assert cv2.__version__=='4.14.0',cv2.__version__
a=numpy.array([[[255,0,0],[0,255,0],[0,0,255]]],dtype=numpy.uint8)
gray=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
assert gray.tolist()==[[76,150,29]],gray
print(json.dumps({'cv2':cv2.__version__,'numpy':numpy.__version__,'cv2_file':cv2.__file__,'installed_opencv':installed,'rgb_primary_gray':gray.tolist()}))
'''
BOOTSTRAP_SCRIPT='''import lighting_manager,json
value=lighting_manager.prepare_dependencies()
print('ORIGINAL_DEPENDENCY_BOOTSTRAP',json.dumps(value))
'''

def bootstrap_dependencies(folder,runner=subprocess.run,module_directory=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    module_directory=Path(__file__).resolve().parent if module_directory is None else Path(module_directory).resolve()
    # Complete original optional dependencies first: their transitive requirements
    # can install another OpenCV flavour. The bootstrap process then exits.
    try:
        bootstrap=runner([sys.executable,'-c',BOOTSTRAP_SCRIPT],cwd=str(module_directory),check=True,timeout=360,capture_output=True,text=True)
    except BaseException as exc:
        (folder/'bootstrap_failure098.json').write_text(json.dumps(dict(error=repr(exc),stdout=str(getattr(exc,'stdout','')),stderr=str(getattr(exc,'stderr',''))),indent=2),encoding='utf8')
        raise
    (folder/'original_dependency_bootstrap.log').write_text(bootstrap.stdout,encoding='utf8')
    return bootstrap

def prepare_environment(folder,runner=subprocess.run,loaded_modules=None):
    loaded_modules=sys.modules if loaded_modules is None else loaded_modules
    if 'cv2'in loaded_modules:raise RuntimeError('Fresh manager required before dependency bootstrap')
    bootstrap_dependencies(folder,runner=runner)
    return lock_opencv(folder,runner=runner,loaded_modules=loaded_modules)

def lock_opencv(folder,runner=subprocess.run,loaded_modules=None):
    loaded_modules=sys.modules if loaded_modules is None else loaded_modules
    if 'cv2'in loaded_modules:raise RuntimeError('Require fresh manager: cv2 already imported; do not replace a live imported module')
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    requirement=folder/'opencv098_requirements.txt';requirement.write_text(REQUIREMENT,encoding='utf8')
    result=dict(status='FAILED',scope='Disposable runtime only; exact Linux headless wheel hashes, no dependency upgrade, no guard relaxation',started_epoch=time.time())
    def run(args,timeout):
        return runner(args,check=True,timeout=timeout,capture_output=True,text=True)
    try:
        run([sys.executable,'-m','pip','uninstall','-y',*FAMILIES],90)
        run([sys.executable,'-m','pip','install','--disable-pip-version-check','--only-binary=:all:','--no-deps','--require-hashes','-r',str(requirement)],120)
        value=json.loads(run([sys.executable,'-c',VERIFY_SCRIPT],30).stdout.strip())
        assert value['cv2']=='4.14.0',value
        result.update(status='PASS',verified_import=value)
        return result
    except BaseException as exc:
        result['error']=repr(exc)
        if hasattr(exc,'stdout'):result['stdout']=exc.stdout
        if hasattr(exc,'stderr'):result['stderr']=exc.stderr
        raise
    finally:
        result['ended_epoch']=time.time()
        (folder/'environment_lock098.json').write_text(json.dumps(result,indent=2),encoding='utf8')
