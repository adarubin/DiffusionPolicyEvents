"""Counted, source-pinned Events-only binding of the original 12-module engine.

Import/build performs no training. A real published dataset binding is required;
no default or fabricated production data identity is supplied. Original math,
fresh initialization, preflight, checkpoint lifecycle and terminal guards remain.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

OLD_DATASET = 'd200_paired_tail_v1_88bac96f5257'
OLD_DATA_HASH = '7e86659ebc890c6ce6aa7ec6907b3bfa63d0045ed30a580aac475b89384e15c7'
OLD_NORM_HASH = '8cfb1b1d216f5c0c9752628ef745fa601c7ee1667c445e5c0d7b5a6dfc1355a5'
SOURCE_HASHES = {
 '01_setup.py':'ba4c98f8d810be5d77382696ee497002c292ef2ee19d38f091162c9048df1eb6',
 '02_data.py':'690155613c35d6f13bc1e43f9a6265eb64456b29e43b55d2016140b32a9787cc',
 '03_model.py':'0a5b176a9ee40aacd361988e09478d42b711c0efca3cef0a77e32bfb10fce06c',
 '04_diffusion.py':'97a85cda954c910fa14c33c1572197d5cc4a8502e824abcfe224644ca45f7e54',
 '05_validation.py':'72bd3774b1fd1b3058c5bfa121fe4badcb3465a649846a99661c8dbadaac84a2',
 '06_checkpoints.py':'b09919c50fe1fae80ee0fa6c9ba579a1fa62940e8c3f118dc59f185b0d14366d',
 '07_preflight.py':'2bff2dc16ea78fe44786f90bcf0817c15bc30af1be68f084e22030052cd75f23',
 '08_evidence.py':'c2b5b2efc33cdc2f6ae8da6899c8b767b902d680c3a38a1ce8e1c6e5d3a8b990',
 '09_train.py':'4510c9b8533fc6e04f86d179eafdf644f274fd66e5944e1fed0329f99f7ca02e',
 '10_diagnostics.py':'cabfb7d8e4a39c07f6e1e92528330fe4cd32dabb4627ba12debfcd3756d99110',
 '11_sampling.py':'3f0a96baced967cae428c3d83263c51a882e697e898428e9350edf90ecb8e373',
 '12_summary.py':'69e97ba70479235c01537a35d44b0dfdfa0be9ea7d70bca55f009f2b60fc851d'}


def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


@dataclass(frozen=True)
class DatasetIdentity:
    dataset_id: str
    parent_dataset_id: str
    fingerprint: str
    normalization_hash: str
    source_protocol_hash: str
    preparation_build: str
    export_protocol_hash: str
    export_build: str
    parent_fingerprint: str
    parent_normalization_hash: str
    export_version: str


@dataclass(frozen=True)
class TrainingBinding:
    identity: DatasetIdentity
    source_index_relative: str
    original_normalization_relative: str
    original_normalization_file_sha256: str
    historical_rgb_relative: str
    historical_rgb_file_sha256: str


def _relative(value, prefix):
    path=PurePosixPath(value)
    if path.is_absolute() or '..' in path.parts or '\\' in value or not value.startswith(prefix):
        raise ValueError('Unsafe or historical namespace: '+value)


def validate_binding(binding):
    identity=asdict(binding.identity)
    if not identity['dataset_id'].startswith(('camera_jitter200_','d200_camera_jitter_20261116_')):
        raise ValueError('New jitter dataset namespace required')
    if identity['parent_dataset_id']!=OLD_DATASET and not identity['parent_dataset_id'].startswith('d200_camera_jitter_20261116_'):
        raise ValueError('Explicit lineage parent required')
    if not identity['export_version'].startswith('camera-jitter-tail-export-'):
        raise ValueError('Explicit jitter export version required')
    for key,value in identity.items():
        if key in ['dataset_id','parent_dataset_id','export_version']: continue
        if not re.fullmatch('[0-9a-f]{64}',value) or (key not in ['parent_fingerprint','parent_normalization_hash'] and value in [OLD_DATA_HASH,OLD_NORM_HASH]):
            raise ValueError('New explicit digest required: '+key)
    for value in [binding.original_normalization_file_sha256,binding.historical_rgb_file_sha256]:
        if not re.fullmatch('[0-9a-f]{64}',value): raise ValueError('SHA256 required')
    _relative(binding.source_index_relative,'configs/processed_sources/camera_jitter_20261116/')
    _relative(binding.original_normalization_relative,'artifacts/checkpoints/')
    _relative(binding.historical_rgb_relative,'configs/camera_jitter_20261116/')


def validate_runtime(torch_version, torchvision_version, cuda_version, cuda_available):
    if (torch_version,torchvision_version,cuda_version,cuda_available) != ('2.11.0+cu130','0.26.0+cu130','13.0',True):
        raise RuntimeError('Pinned native training runtime required: Torch2.11.0+cu130/torchvision0.26.0+cu130/CUDA13.0')


def validate_shared_normalization(new, original):
    if canonical(original) != OLD_NORM_HASH:
        raise ValueError('Original normalization identity mismatch')
    # Canonical JSON values are compared, not rounded arrays or a second fit.
    keys=['proprio_mean','proprio_std','action_mean','action_std']
    if any(new[key] != original[key] for key in keys):
        raise ValueError('Original proprio/action normalization changed')


def load_binding_metadata(project_root,binding,new_normalization,seed):
    root=Path(project_root).resolve()
    def read_verified(relative,digest):
        path=(root/relative).resolve()
        if not path.is_relative_to(root): raise ValueError('Escaping metadata path')
        data=path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=digest: raise ValueError('Metadata file SHA mismatch')
        return json.loads(data)
    original=read_verified(binding.original_normalization_relative,binding.original_normalization_file_sha256)
    validate_shared_normalization(new_normalization,original)
    comparator=read_verified(binding.historical_rgb_relative,binding.historical_rgb_file_sha256)
    if comparator['role']!='HISTORICAL_RGB_COMPARATOR_ONLY_NOT_NEW_DATASET_MATCH':
        raise ValueError('Historical comparator role must be explicit')
    if comparator['dataset_id']!=OLD_DATASET or comparator['normalization_hash']!=OLD_NORM_HASH or comparator['data_fingerprint']!=OLD_DATA_HASH:
        raise ValueError('Historical comparator dataset identity mismatch')
    rows=comparator['models']
    if sorted(row['training_seed']for row in rows)!=[42,43,44]: raise ValueError('Three historical RGB seeds required')
    for row in rows:
        if row['modality']!='rgb' or row['checkpoint_step']!=4500 or row['checkpoint_kind']!='FP32_EMA':
            raise ValueError('Historical comparator checkpoint contract mismatch')
        if not row['run_id'].startswith('d200_rgb_paired_gpu_tail_fixed4500_v1_seed'+str(row['training_seed'])+'_'):
            raise ValueError('Historical RGB run namespace mismatch')
        if not re.fullmatch('[0-9a-f]{64}',row['checkpoint_sha256']): raise ValueError('Historical checkpoint SHA required')
    return next(row for row in rows if row['training_seed']==seed)


def build_engine(source_root,binding,seed):
    validate_binding(binding)
    if seed not in [42,43,44]: raise ValueError('Only original independent seeds42/43/44')
    modules={}
    for name,digest in SOURCE_HASHES.items():
        source=(Path(source_root)/name).read_text(encoding='utf8')
        if hashlib.sha256(source.encode()).hexdigest()!=digest: raise ValueError('Source hash mismatch: '+name)
        modules[name]=source
    replacements=[]
    def swap(name,old,new,count=1):
        actual=modules[name].count(old)
        if actual!=count: raise ValueError(f'Replacement occurrence mismatch {name}: expected{count}, observed{actual}: {old[:80]}')
        modules[name]=modules[name].replace(old,new)
        replacements.append(dict(module=name,old=old,new=new,expected_occurrences=count))
    i=binding.identity
    swap('01_setup.py',"'configs/processed_sources/paired_gpu_d200_tail_training_ready.json'",repr(binding.source_index_relative))
    swap('01_setup.py',"PROJECT_ROOT / 'artifacts/checkpoints' / MODALITY", "PROJECT_ROOT / 'artifacts/checkpoints/camera_jitter_20261116/events'")
    swap('01_setup.py',"'notebook04-05-paired-gpu-d200-tail-v1'","'camera-jitter-events-fixed4500-20261116-v1'")
    swap('01_setup.py',"'paired_gpu_d200_tail_fixed4500_v1'","'camera_jitter_events_fixed4500_20261116_v1'")
    swap('01_setup.py',"'seed': 42", "'seed': "+str(seed))
    swap('01_setup.py',OLD_DATASET,i.dataset_id,2)
    for old,new in [(OLD_DATA_HASH,i.fingerprint),(OLD_NORM_HASH,i.normalization_hash),
      ('93f4f6bf54a9469be3ae4e41e2d98dda71850f41a4ca863e865f152a052e3ab3',i.source_protocol_hash),
      ('0dba021949ead3a91c4c40bf9ffe20e79b067061ae7c202c5e3188d09c28ae2d',i.preparation_build),
      ('88bac96f525758fdee4b2f059324bc90cce81f1255af30352fb8d6ecea49820e',i.export_protocol_hash),
      ('91f30c3f7c12b3b7ba79a2b4667f8613167ef6c1d0e1a8bd55ea2107b9757302',i.export_build),
      ('79257cd4b409d4125f682ee8517006d65ca3ff54dae9803aae06b480e2e3623b',i.parent_fingerprint),
      ('65a31662ca4501984c1f40d7226a70c5d5e5b9752718f91c2e1f27e6ca34d193',i.parent_normalization_hash)]:
        swap('01_setup.py',old,new)
    swap('01_setup.py',"assert torch.cuda.is_available(),", "validate_runtime(torch.__version__, torchvision.__version__, torch.version.cuda, torch.cuda.is_available())\nassert torch.cuda.is_available(),")
    swap('02_data.py',"'paired-gpu-tail-export-d200-v1'",repr(i.export_version))
    swap('02_data.py',"'d200_paired_gpu_v2_93f4f6bf54a9'",repr(i.parent_dataset_id))
    swap('02_data.py',"['historical_prefix_parity']","['jitter_source_prefix_parity']")
    swap('02_data.py',"DATASET_ROOT = safe_child(PROJECT_ROOT,SOURCE_RECORD['relative_root'])",
         "DATASET_ROOT = safe_child(PROJECT_ROOT,SOURCE_RECORD['relative_root'])\nassert DATASET_ROOT.is_relative_to((PROJECT_ROOT/'data/processed/camera_jitter_20261116').resolve()), 'New dataset namespace required'")
    swap('02_data.py','return f"d200_{config[\'modality\']}_paired_gpu_tail_fixed4500_v1_seed{config[\'seed\']}_{config_identity(config)[:12]}"',
         'return f"camera_jitter_events_fixed4500_seed{config[\'seed\']}_{config_identity(config)[:12]}"')
    start=modules['02_data.py'].index('RGB_CONFIG=copy.deepcopy(CFG)')
    stop=modules['02_data.py'].index('RUN_DIR=CHECKPOINT_ROOT/RUN_ID;',start)
    old=modules['02_data.py'][start:stop]
    swap('02_data.py',old,"assert MODALITY=='events'\nHISTORICAL_RGB_COMPARATOR=load_binding_metadata(PROJECT_ROOT,BINDING,NORMALIZATION,CFG['seed'])\nREFERENCE_RUN_ID=None\nREFERENCE_CONFIG_HASH=None\nRGB_HISTORY=[]\n")
    swap('02_data.py',"'rgb_reference_run_id':REFERENCE_RUN_ID if MODALITY=='events' else None}",
         "'rgb_reference_run_id':None,'historical_rgb_comparator':HISTORICAL_RGB_COMPARATOR,'study_binding':BINDING_RECORD,'original_training_math_unchanged':True}")
    swap('12_summary.py','Review both NEW matched training runs; update Notebook07 to these exact dataset/checkpoint/normalization identities and the validated NVIDIA source before development rollouts.',
         'Review three Events-only jitter4500 models and historical comparator ownership; use only frozen prior750 comparative cases with explicit new sensing lineage.')
    swap('12_summary.py','— NEW paired NVIDIA D200 TAIL execution','— Events-only camera-jitter D200 TAIL execution')
    for name,source in modules.items():compile(source,name,'exec')
    # Hash the unfilled template plus all original sources/binding and exact substitutions.
    identity=canonical(dict(modules=modules,binding=asdict(binding),seed=seed,original_source_hashes=SOURCE_HASHES))
    swap('01_setup.py','__BUILD_CODE_SHA256__',identity)
    return dict(status='PREPARED_NOT_EXECUTED',modules=modules,binding=asdict(binding),seed=seed,
                code_sha256=identity,original_source_hashes=SOURCE_HASHES,replacements=replacements,
                module_sha256={name:hashlib.sha256(s.encode()).hexdigest()for name,s in modules.items()})


def run_engine(package, *, armed=False):
    """Explicitly gated execution; Colab driver must additionally enforce native cost/release."""
    if armed is not True: raise RuntimeError('Training adapter is unarmed')
    record=package['binding'];binding=TrainingBinding(identity=DatasetIdentity(**record['identity']),
        **{k:v for k,v in record.items()if k!='identity'})
    validate_binding(binding)
    if package['seed'] not in [42,43,44]:raise ValueError('Invalid packaged seed')
    for name,source in package['modules'].items():
        if hashlib.sha256(source.encode()).hexdigest()!=package['module_sha256'][name]:raise ValueError('Packaged module SHA mismatch')
    namespace=dict(__name__='camera_jitter_training',MODALITY='events',BINDING=binding,
                   BINDING_RECORD=asdict(binding),validate_runtime=validate_runtime,
                   load_binding_metadata=load_binding_metadata)
    for name in SOURCE_HASHES:
        exec(compile(package['modules'][name],name,'exec'),namespace)
    return namespace['SUMMARY']
