"""Fail-closed actual-artifact binding for FUTURE new-model+jitter evaluation.

No default identities/checkpoints, training, simulation or launch. This module
builds a separate identity contract; it never edits the protected17 sources.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

OLD_DATA='7e86659ebc890c6ce6aa7ec6907b3bfa63d0045ed30a580aac475b89384e15c7'
OLD_NORM='8cfb1b1d216f5c0c9752628ef745fa601c7ee1667c445e5c0d7b5a6dfc1355a5'
VERSION='fullresnet50-jitter-continuation10000-v1'
CAMERA=dict(amplitude_deg=.5,frequency_hz=5.,seed=20261116,camera='agentview')


def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda:stream.read(8*1024*1024),b''):h.update(data)
    return h.hexdigest()


@dataclass(frozen=True)
class Artifact:
    relative_path: str
    sha256: str


@dataclass(frozen=True)
class Model:
    seed: int
    run_id: str
    config_hash: str
    code_sha256: str
    checkpoint: Artifact
    run_config: Artifact
    step: int=10000
    kind: str='full_resume'
    ema_dtype: str='float32'


@dataclass(frozen=True)
class Binding:
    dataset_id: str
    data_fingerprint: str
    normalization_hash: str
    dataset_root: str
    index: Artifact
    dataset: Artifact
    normalization: Artifact
    source_protocol: Artifact
    training_report: Artifact
    models: tuple
    status: str='ACTUAL_ARTIFACTS_VERIFIED_PREFLIGHT_PENDING'


def safe(root,relative):
    pure=PurePosixPath(relative)
    if pure.is_absolute() or '..' in pure.parts or '\\' in relative:
        raise ValueError('Project-relative POSIX path required')
    path=(Path(root)/relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):raise ValueError('Path escaped project')
    return path


def validate(binding):
    if not binding.dataset_id.startswith('camera_jitter200_'):
        raise ValueError('Actual new jitter dataset lineage required')
    if not binding.dataset_root.startswith('data/processed/camera_jitter_20261116/'):
        raise ValueError('New source namespace required')
    for value in [binding.data_fingerprint,binding.normalization_hash]:
        if not re.fullmatch('[0-9a-f]{64}',value) or value in [OLD_DATA,OLD_NORM]:
            raise ValueError('Distinct new dataset/normalization digest required')
    if sorted(m.seed for m in binding.models)!=[42]:raise ValueError('Exactly one completed seed42 required')
    for model in binding.models:
        if (model.step,model.kind,model.ema_dtype)!=(10000,'full_resume','float32'):
            raise ValueError('Fixed10000 full-resume FP32 EMA required')
        if not model.run_id.startswith(f'fullresnet50_continuation10000_seed{model.seed}_'):
            raise ValueError('New run namespace required')
        for value in [model.config_hash,model.code_sha256]:
            if not re.fullmatch('[0-9a-f]{64}',value):raise ValueError('Exact model/config code digests required')
        if not model.checkpoint.relative_path.startswith('artifacts/checkpoints/fullresnet50_continue_20261130/events/'+model.run_id+'/'):
            raise ValueError('New checkpoint namespace required')
    for ref in [binding.index,binding.dataset,binding.normalization,binding.source_protocol,binding.training_report]+[r for m in binding.models for r in [m.checkpoint,m.run_config]]:
        safe(Path.cwd(),ref.relative_path)
        if not re.fullmatch('[0-9a-f]{64}',ref.sha256):raise ValueError('Artifact SHA256 required')
    if binding.status!='ACTUAL_ARTIFACTS_VERIFIED_PREFLIGHT_PENDING':raise ValueError('Unsupported/unverified binding status')


def collect_actual(project_root,training_report_path,index_path,*,training_report_sha256):
    """Read actual completed report/index and actual full checkpoints on CPU."""
    import torch
    root=Path(project_root).resolve()
    def ref(path):
        path=Path(path).resolve();relative=path.relative_to(root).as_posix()
        safe(root,relative)
        return Artifact(relative,digest(path))
    def read(path):return json.loads(Path(path).read_text())
    if digest(training_report_path)!=training_report_sha256:raise ValueError('Actual training3 report readback SHA mismatch')
    report=read(training_report_path)
    if report['status']!='COMPLETED' or len(report['seeds'])!=1:
        raise ValueError('Actual complete seed42 training report required')
    if report.get('encoder_trainability')!='all_parameters_both_cameras_bn_stats_frozen':raise ValueError('Full encoder training report required')
    index=read(index_path);folder=safe(root,index['relative_root']);dataset_path=folder/'paired_dataset.json'
    if digest(dataset_path)!=index['dataset_manifest_sha256']:raise ValueError('Actual dataset SHA mismatch')
    data=read(dataset_path);norm_path=safe(folder,data['normalization_file']);norm=read(norm_path)
    if index['dataset_id']!=data['dataset_id'] or index['paired_data_fingerprint']!=data['paired_data_fingerprint']:
        raise ValueError('Index/dataset ownership mismatch')
    if (data['status'],data['schema'],data['train_samples'],data['validation_samples'],len(data['demos']))!=('COMPLETED',3,7460,1806,200):
        raise ValueError('Actual full200 dataset required')
    if digest(norm_path)!=data['normalization_sha256'] or canonical(norm)!=data['normalization_hash'] or canonical(norm)!=index['normalization_hash']:
        raise ValueError('Actual normalization identity mismatch')
    source=read(folder/'source_protocol.json')
    if canonical(source)!=data['source_protocol_sha256']:raise ValueError('New source identity mismatch')
    if {k:source[k] for k in ['amplitude_deg','frequency_hz','motion_seed','external_camera']}!={'amplitude_deg':.5,'frequency_hz':5.,'motion_seed':20261116,'external_camera':'agentview'}:
        raise ValueError('Frozen source camera method mismatch')
    models=[]
    for result in report['seeds']:
        if result['status'] not in ['COMPLETED_VERIFIED','VERIFIED_COMPLETED_SKIP'] or result['durable_step']!=10000:
            raise ValueError('All actual10000 training completions required')
        if result.get('ema_kind')!='FP32_FULL_RESUME_EMA':raise ValueError('Actual full-resume EMA ownership required')
        summary_path=Path(result['summary_path']).resolve();ref(summary_path)
        if digest(summary_path)!=result['summary_sha256']:raise ValueError('Actual model summary readback SHA mismatch')
        summary=read(summary_path)
        if summary['run_id']!=result['run_id'] or summary['durable_step']!=10000 or summary['pipeline_status']!='VERIFIED_FIXED_CHECKPOINT':
            raise ValueError('Actual completed model summary required')
        checkpoint=Path(result['checkpoint_path']).resolve();checkpoint_ref=ref(checkpoint)
        if checkpoint_ref.sha256!=result['checkpoint_sha256']:raise ValueError('Actual checkpoint bytes mismatch')
        record_path=checkpoint.parent
        while record_path!=root and not (record_path/'run_config.json').is_file():record_path=record_path.parent
        if record_path.name!=result['run_id']:raise ValueError('Actual checkpoint run-directory ownership mismatch')
        if canonical(read(record_path/'normalization.json'))!=canonical(norm):raise ValueError('Actual run normalization mismatch')
        record_path=record_path/'run_config.json';record=read(record_path)
        if record['run_id']!=result['run_id'] or record['config_hash']!=result['config_hash']:
            raise ValueError('Report/run-config ownership mismatch')
        cfg=record['config'];seed=result['seed']
        if cfg['event_window_ms']!=50.0 or cfg['seed']!=seed or cfg['max_steps']!=10000 or record['modality']!='events' or record['code_version']!=VERSION:
            raise ValueError('Actual training recipe mismatch')
        if cfg.get('encoder_trainability')!='all_resnet18_parameters':raise ValueError('Actual full encoder training config required')
        if record['data_fingerprint']!=data['paired_data_fingerprint'] or record['normalization_hash']!=canonical(norm) or record['dataset_id']!=data['dataset_id']:
            raise ValueError('Actual model data lineage mismatch')
        if record['config_hash']!=canonical(dict(code=record['code_version'],code_sha256=record['code_sha256'],config=cfg,data=data['paired_data_fingerprint'],normalization=canonical(norm))):
            raise ValueError('Actual model config identity mismatch')
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if saved['kind']!='full_resume' or saved['global_step']!=10000 or saved['training_state']['status']!='COMPLETED' or saved['training_state']['step']!=10000:
            raise ValueError('Actual completed full10000 payload required')
        for key in ['run_id','config_hash','code_sha256','code_version','data_fingerprint','dataset_id']:
            if saved[key]!=record[key]:raise ValueError('Actual payload/record mismatch '+key)
        if saved['config']!=cfg or canonical(saved['normalization'])!=canonical(norm):raise ValueError('Payload config/normalization mismatch')
        if not all(k in saved for k in ['model','ema','optimizer','scaler','rng','sampler']):raise ValueError('Full payload incomplete')
        if not saved['ema'] or any(v.is_floating_point() and (v.dtype!=torch.float32 or not bool(torch.isfinite(v).all())) for v in saved['ema'].values()):
            raise ValueError('Finite FP32 EMA required')
        models.append(Model(seed,record['run_id'],record['config_hash'],record['code_sha256'],checkpoint_ref,ref(record_path)))
        del saved
    binding=Binding(data['dataset_id'],data['paired_data_fingerprint'],canonical(norm),folder.relative_to(root).as_posix(),ref(index_path),ref(dataset_path),ref(norm_path),ref(folder/'source_protocol.json'),ref(training_report_path),tuple(models))
    validate(binding)
    return binding


def build_identity_adapter(original_package,binding):
    """Separate counted identity-only contract source; original17 remain exact."""
    validate(binding)
    modules=original_package['modules']
    for name,expected in original_package['original_module_sha256'].items():
        if hashlib.sha256(modules[name].encode()).hexdigest()!=expected:raise ValueError('Protected source changed '+name)
    source=modules['contracts.py'];changes=[]
    def assignment(name,value):
        nonlocal source
        pattern=r'^'+name+r' = .+$';replacement=name+' = '+repr(value)
        source,count=re.subn(pattern,lambda _:replacement,source,flags=re.MULTILINE)
        if count!=1:raise ValueError('Identity assignment occurrence mismatch '+name)
        changes.append(dict(identity=name,occurrences=count))
    catalog={str(m.seed):{'events':dict(run_id=m.run_id,config_hash=m.config_hash,code_sha256=m.code_sha256,
        best=dict(step=10000,relative=m.checkpoint.relative_path.split(m.run_id+'/',1)[1],sha256=m.checkpoint.sha256))} for m in binding.models}
    assignment('DATASET_ID',binding.dataset_id);assignment('DATA_HASH',binding.data_fingerprint)
    assignment('NORM_HASH',binding.normalization_hash);assignment('TRAIN_CODE',VERSION)
    assignment('TRAIN_CODE_SHA',next(m.code_sha256 for m in binding.models if m.seed==42));assignment('SOURCE_CATALOG',catalog)
    def once(old,new):
        nonlocal source
        if source.count(old)!=1:raise ValueError('Exact adapter anchor mismatch '+old)
        source=source.replace(old,new);changes.append(dict(anchor=old,occurrences=1))
    once("cfg['max_steps']==4500","cfg['max_steps']==10000")
    once('global TRAINING_SEED','global TRAINING_SEED, TRAIN_CODE_SHA')
    once('TRAINING_SEED=seed','TRAINING_SEED=seed\n    TRAIN_CODE_SHA=SOURCE_CATALOG[str(seed)]["events"]["code_sha256"]')
    once("assert stage=='best' and saved['kind']=='best_raw_ema_fp32'",
         "assert stage=='best' and saved['kind']=='full_resume'\n    assert saved['training_state']['status']=='COMPLETED' and saved['training_state']['step']==10000\n    assert all(k in saved for k in ['model','ema','optimizer','scaler','rng','sampler'])")
    compile(source,'new_model_identity_contract.py','exec')
    return dict(status='IDENTITY_ADAPTER_ONLY_NEW_SOURCE_PREFLIGHT_PENDING',binding=asdict(binding),
        contract_source=source,contract_sha256=hashlib.sha256(source.encode()).hexdigest(),identity_substitutions=changes,
        original17_sha256=dict(original_package['original_module_sha256']),
        initializer='Original live_worker.initialize code unchanged; isolated runtime identity namespace must bind this contract before call.',
        preflight_requirement='Dedicated actual jitter TRAIN-source context preserving original training XML/materials; do not use old nominal/matte0 model preflight. Actual new source/model receipt required before executable750 pack.')


def bind_runtime_identity(base,adapter,seed):
    """Explicit per-worker identity binding; no inference/guard code replacement."""
    if seed not in [42]:raise ValueError('Invalid seed')
    if hashlib.sha256(adapter['contract_source'].encode()).hexdigest()!=adapter['contract_sha256']:
        raise ValueError('Adapter source SHA mismatch')
    namespace=dict(base.__dict__)
    exec(compile(adapter['contract_source'],'new_model_identity_contract.py','exec'),namespace)
    namespace['select_training_seed'](seed)
    names=['DATASET_ID','DATA_HASH','NORM_HASH','TRAIN_CODE','TRAIN_CODE_SHA','SOURCE_CATALOG','SOURCES','TRAINING_SEED',
           'select_training_seed','validate_run_record','validate_checkpoint','validate_episode_files']
    base.__dict__.update({name:namespace[name] for name in names})
    # The wrapper chain captured the original publisher at import time. Its
    # globals still refer to the historical contracts module; explicitly expose
    # the unchanged publisher compiled with the new identity catalog.
    base.__dict__['new_identity_publish_episode']=namespace['publish_episode']
    # Caller must invoke base.initialize only after the new-source native/model
    # preflight. Deliberately no automatic call, catalog discovery or launch.
    return base


def require_new_source_preflight(binding,adapter,receipt_path,expected_sha256):
    """Fail closed before any scored new-model queue; no nominal fallback."""
    if digest(receipt_path)!=expected_sha256:raise ValueError('Actual new-source receipt SHA mismatch')
    receipt=json.loads(Path(receipt_path).read_text())
    if receipt.get('status')!='PASS_ACTUAL_FULLRESNET50_TRAIN_SOURCE_AND_SEED42':
        raise ValueError('Actual new jitter TRAIN source/model preflight required')
    if receipt.get('scored_episodes')!=0 or receipt.get('dataset_id')!=binding.dataset_id or receipt.get('data_fingerprint')!=binding.data_fingerprint or receipt.get('normalization_hash')!=binding.normalization_hash:
        raise ValueError('New-source receipt ownership mismatch')
    if receipt.get('camera_jitter')!=CAMERA or receipt.get('identity_contract_sha256')!=adapter['contract_sha256']:
        raise ValueError('Frozen sensing/adapter receipt mismatch')
    if receipt.get('source_scene_policy')!='ORIGINAL_TRAIN_XML_MATERIALS_PRESERVED' or receipt.get('canonical_dual_stream_status')!='PASS':
        raise ValueError('TRAIN context/canonical acquisition receipt required')
    expected={(m.seed,m.checkpoint.sha256) for m in binding.models}
    checks=receipt.get('model_checks',[])
    if len(checks)!=1 or {(c['seed'],c['checkpoint_sha256']) for c in checks}!=expected:
        raise ValueError('Actual seed42 checkpoint preflight required')
    for check in checks:
        if check.get('status')!='PASS' or check.get('parameter_count')!=33894535 or check.get('fp32_ema_strict_load') is not True:
            raise ValueError('Actual strict architecture/model preflight required')
        pixels=check.get('native_pixel_source_parity',{})
        if set(pixels)!={'agentview','robot0_eye_in_hand'} or not all(0<=p['max_lsb']<=1 for p in pixels.values()):
            raise ValueError('Actual new TRAIN native/stored RGB source bound required')
        error=check.get('event_input_max_abs')
        if not isinstance(error,(int,float)) or not 0<=error<=1e-5:
            raise ValueError('Actual jitter-source input parity required')
    return receipt
