"""CPU-only actual-artifact bridge, run AFTER full200 publication; no training."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from training_adapter import (DatasetIdentity,TrainingBinding,canonical,validate_binding,
    validate_shared_normalization,load_binding_metadata,OLD_DATASET,OLD_DATA_HASH,OLD_NORM_HASH)

RGB={
42:('d200_rgb_paired_gpu_tail_fixed4500_v1_seed42_f4221f88a689','09ca161ee0a231146faaf7a5dc0c482a73bfbd30f81b286dd550fcc0cac02a13'),
43:('d200_rgb_paired_gpu_tail_fixed4500_v1_seed43_85f45fcb540b','cd8da3e1b127737b9e5a1adecdd5c2d796007a355f560ea1832cb085579fba95'),
44:('d200_rgb_paired_gpu_tail_fixed4500_v1_seed44_a0fe3c3db462','4cff99b364f5420142b1a9b40c3d81b685d40179dd92f15d41d378ea5745da11')}
ORIGINAL_NORM='artifacts/checkpoints/events/d200_events_paired_gpu_tail_fixed4500_v1_seed42_78e67b2b54a1/normalization.json'


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def once(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    data=json.dumps(value,sort_keys=True,indent=2,allow_nan=False).encode()
    if path.exists():
        if path.read_bytes()!=data:raise FileExistsError('Preserve different existing publication: '+str(path))
    else:
        with path.open('xb')as f:f.write(data)
    if path.read_bytes()!=data:raise IOError('Publication readback failed')
    return digest(path)


def publish(project_root,dataset_root,original_normalization_relative=ORIGINAL_NORM):
    root=Path(project_root).resolve();dataset_root=Path(dataset_root).resolve()
    if not dataset_root.is_relative_to(root/'data/processed/camera_jitter_20261116'):
        raise ValueError('Actual new dataset root required')
    index=json.loads((dataset_root/'training_ready_index.json').read_text())
    dataset_path=dataset_root/'paired_dataset.json'
    if digest(dataset_path)!=index['dataset_manifest_sha256']:raise ValueError('Dataset manifest SHA mismatch')
    data=json.loads(dataset_path.read_text());export=json.loads((dataset_root/'protocol.json').read_text())
    source=json.loads((dataset_root/'source_protocol.json').read_text())
    if (data['status'],data['schema'],len(data['demos']),data['train_samples'],data['validation_samples'])!=('COMPLETED',3,200,7460,1806):
        raise ValueError('Full actual200 corpus required')
    if data['dataset_id']!=index['dataset_id']or not data['dataset_id'].startswith('camera_jitter200_'):
        raise ValueError('New dataset identity required')
    if canonical(export)!=index['export_protocol_hash']or canonical(source)!=data['source_protocol_sha256']:
        raise ValueError('Source/export identity mismatch')
    if index['relative_root']!=dataset_root.relative_to(root).as_posix():raise ValueError('Source root mismatch')
    norm_path=(dataset_root/data['normalization_file']).resolve();assert norm_path.is_relative_to(dataset_root)
    if digest(norm_path)!=data['normalization_sha256']:raise ValueError('Normalization file SHA mismatch')
    normalization=json.loads(norm_path.read_text())
    if canonical(normalization)!=data['normalization_hash']:raise ValueError('Normalization identity mismatch')
    original=(root/original_normalization_relative).resolve();assert original.is_relative_to(root)
    validate_shared_normalization(normalization,json.loads(original.read_text()))
    # Verify exactly the artifacts that the Events training loader will consume.
    for record in data['demos']:
        folder=(dataset_root/record['relative_directory']).resolve();assert folder.is_relative_to(dataset_root)
        if digest(folder/'manifest.json')!=record['manifest_sha256']:raise ValueError('Demo manifest SHA mismatch')
        manifest=json.loads((folder/'manifest.json').read_text())
        if manifest['dataset_id']!=data['dataset_id']or manifest['status']!='COMPLETED':raise ValueError('Demo ownership mismatch')
        for modality in ['rgb','events']:
            name=modality+'_policy_samples.npz'
            actual_digest=digest(folder/name)
            if actual_digest!=manifest['files'][name]or actual_digest!=record[modality+'_sha256']:
                raise ValueError('Actual companion data SHA mismatch')
    comparators=[]
    for seed,(runid,expected_sha)in RGB.items():
        folder=root/'artifacts/checkpoints/rgb'/runid
        config=json.loads((folder/'run_config.json').read_text());status=json.loads((folder/'status.json').read_text())
        pointer=json.loads((folder/'best.json').read_text())
        if config['run_id']!=runid or config['data_fingerprint']!=OLD_DATA_HASH or config['normalization_hash']!=OLD_NORM_HASH:
            raise ValueError('Actual historical RGB ownership mismatch')
        if status['status']!='COMPLETED'or status['durable_step']!=4500 or pointer['step']!=4500:
            raise ValueError('Actual historical RGB4500 completion required')
        checkpoint=(folder/pointer['relative_path']).resolve();assert checkpoint.is_relative_to(folder.resolve())
        if pointer['sha256']!=expected_sha or digest(checkpoint)!=expected_sha:
            raise ValueError('Actual historical RGB checkpoint SHA mismatch')
        comparators.append(dict(training_seed=seed,modality='rgb',checkpoint_step=4500,
                                checkpoint_kind='FP32_EMA',run_id=runid,checkpoint_sha256=expected_sha,
                                checkpoint_relative=checkpoint.relative_to(root).as_posix()))
    comparator=dict(role='HISTORICAL_RGB_COMPARATOR_ONLY_NOT_NEW_DATASET_MATCH',dataset_id=OLD_DATASET,
                    data_fingerprint=OLD_DATA_HASH,normalization_hash=OLD_NORM_HASH,models=comparators)
    label=data['dataset_id'];comparator_relative='configs/camera_jitter_20261116/'+label+'_historical_rgb.json'
    comparator_sha=once(root/comparator_relative,comparator)
    index_relative='configs/processed_sources/camera_jitter_20261116/'+label+'.json'
    once(root/index_relative,index)
    identity=DatasetIdentity(dataset_id=label,parent_dataset_id=export['parent_dataset_id'],
        fingerprint=data['paired_data_fingerprint'],normalization_hash=data['normalization_hash'],
        source_protocol_hash=canonical(source),preparation_build=source['source_code_sha256'],
        export_protocol_hash=canonical(export),export_build=export['build_sha256'],
        parent_fingerprint=export['parent_data_fingerprint'],parent_normalization_hash=export['parent_normalization_hash'],
        export_version=export['version'])
    binding=TrainingBinding(identity,index_relative,original_normalization_relative,digest(original),comparator_relative,comparator_sha)
    validate_binding(binding)
    for seed in [42,43,44]:load_binding_metadata(root,binding,normalization,seed)
    relative='configs/camera_jitter_20261116/'+label+'_ACTUAL_PUBLISHED_TRAINING_BINDING.json'
    sha=once(root/relative,asdict(binding))
    return dict(status='ACTUAL_BINDING_PUBLISHED_READBACK_VERIFIED',binding_path=str(root/relative),
                binding_sha256=sha,dataset_id=label,dataset_manifest_sha256=digest(dataset_path),
                training_status='NOT_RUN',historical_rgb_checkpoint_hashes_verified=3,
                consumed_policy_companion_files_verified=400)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--project-root',required=True);parser.add_argument('--dataset-root',required=True)
    args=parser.parse_args();print(json.dumps(publish(args.project_root,args.dataset_root),indent=2))
