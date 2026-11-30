"""Separate child bootstrap fix; mount is owned by authenticated parent kernel.

Base sources/adapter are read-only. Only child mount statement and resulting
code identity change. Every model/math/data/checkpoint guard remains intact.
"""
import copy
import hashlib
import training_adapter as original
from training_adapter import (DatasetIdentity,TrainingBinding,canonical,load_binding_metadata,
                              run_engine,validate_binding,validate_runtime)

MOUNT_GUARD="""# Parent kernel alone owns Colab Drive OAuth; children inherit its mounted filesystem.
_parent_drive = Path('/content/drive')
_parent_project = _parent_drive/'MyDrive/DiffusionPolicyEvents'
if not os.path.ismount(_parent_drive) or not _parent_project.is_dir():
    raise RuntimeError('Expected actual parent-mounted Drive; child must not invoke OAuth')
_child_index = _parent_project/BINDING.source_index_relative
if not _child_index.is_file():
    raise RuntimeError('Actual parent-mounted jitter source index missing')
_child_dataset = (_parent_project/json.loads(_child_index.read_text())['relative_root']).resolve()
if not _child_dataset.is_relative_to((_parent_project/'data/processed/camera_jitter_20261116').resolve()) or not (_child_dataset/'paired_dataset.json').is_file():
    raise RuntimeError('Actual parent-mounted jitter dataset missing or outside new namespace')
"""


def build_engine(source_root,binding,seed):
    package=copy.deepcopy(original.build_engine(source_root,binding,seed))
    old=package['modules']['01_setup.py'];anchor="drive.mount('/content/drive')"
    if old.count(anchor)!=1:raise ValueError('Exactly one original child mount required')
    prior_code=package['code_sha256']
    if old.count(prior_code)!=1:raise ValueError('Expected exactly one original code identity')
    template=old.replace(anchor,MOUNT_GUARD.rstrip()).replace(prior_code,'__MOUNT_FIX_CODE_SHA256__')
    modules=dict(package['modules']);modules['01_setup.py']=template
    identity=canonical(dict(amendment='parent_mounted_child_no_oauth_v1',modules=modules,
                            prior_code_sha256=prior_code,binding=package['binding'],seed=seed,
                            original_source_hashes=package['original_source_hashes']))
    modules['01_setup.py']=template.replace('__MOUNT_FIX_CODE_SHA256__',identity)
    for name,source in modules.items():compile(source,name,'exec')
    package.update(modules=modules,code_sha256=identity,
                   module_sha256={name:hashlib.sha256(source.encode()).hexdigest()for name,source in modules.items()},
                   bootstrap_amendment=dict(id='parent_mounted_child_no_oauth_v1',
                       prior_code_sha256=prior_code,changed_original_source_files=[],
                       child_mount_replacements=1,math_modules_03_to_11_unchanged=True,
                       failed_prior_run_paths_read_only=True))
    package['replacements'].append(dict(module='01_setup.py',old=anchor,new=MOUNT_GUARD.rstrip(),expected_occurrences=1))
    return package
