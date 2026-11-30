"""New source/export envelopes satisfying the unchanged baseline data guards."""
import hashlib
import json
from pathlib import PurePosixPath

PARENT_ID='d200_paired_tail_v1_88bac96f5257'
PARENT_DATA='7e86659ebc890c6ce6aa7ec6907b3bfa63d0045ed30a580aac475b89384e15c7'
PARENT_NORM='8cfb1b1d216f5c0c9752628ef745fa601c7ee1667c445e5c0d7b5a6dfc1355a5'


def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def serialized_bytes(value):
    # Must exactly match full200_data_worker.once serialization.
    return json.dumps(value,sort_keys=True,indent=2,allow_nan=False).encode()


def dataset_id(protocol):return 'camera_jitter200_'+canonical(protocol)[:12]


def make_export_protocol(protocol):
    return dict(version='camera-jitter-tail-export-d200-v1',
                build_sha256=protocol['export_code_sha256'],
                source_protocol_hash=canonical(protocol),raw_sha256=protocol['raw_sha256'],
                parent_data_fingerprint=PARENT_DATA,parent_normalization_hash=PARENT_NORM,
                policy=protocol['policy'],parent_dataset_id=PARENT_ID)


def build_envelope(*,protocol,records,normalization,split,normalization_file_sha256,dataset_relative_root):
    root=PurePosixPath(dataset_relative_root)
    if root.is_absolute()or'..'in root.parts or not dataset_relative_root.startswith('data/processed/camera_jitter_20261116/'):
        raise ValueError('New dataset namespace required')
    if len(records)!=200 or len({r['demo_id']for r in records})!=200:
        raise ValueError('Complete unique200 corpus required')
    train=split['train_demos'];val=split['validation_demos']
    if len(train)!=160 or len(val)!=40 or set(train)&set(val):raise ValueError('Original160/40 split required')
    if {r['demo_id']for r in records}!=set(train+val):raise ValueError('Demo role coverage mismatch')
    for record in records:
        role='train'if record['demo_id']in train else'validation'
        if record['dataset_role']!=role:raise ValueError('Demo role mismatch')
        for key in ['manifest_sha256','rgb_sha256','events_sha256','source_candidate_fingerprint']:
            if not isinstance(record[key],str)or len(record[key])!=64:raise ValueError('Required record digest '+key)
    totals={role:sum(r['samples']for r in records if r['dataset_role']==role)for role in ['train','validation']}
    if totals!={'train':7460,'validation':1806}:raise ValueError('Original window count mismatch')
    if normalization['train_demos']!=train or set(normalization['train_export_manifest_sha256'])!=set(train):
        raise ValueError('TRAIN-only normalization ownership mismatch')
    exports=make_export_protocol(protocol);export_hash=canonical(exports);norm_hash=canonical(normalization)
    # Absolute paths do not belong in portable scientific identities.
    identity=dict(export_protocol=export_hash,export_schema=3,parent_data_fingerprint=PARENT_DATA,
                  demos=[{k:v for k,v in r.items()if k not in ['absolute_directory','relative_directory']}for r in records],
                  normalization=norm_hash,split=split)
    fingerprint=canonical(identity)
    dataset=dict(status='COMPLETED',schema=3,dataset_id=dataset_id(protocol),
                 code_version=exports['version'],export_code_sha256=protocol['export_code_sha256'],
                 export_protocol_hash=export_hash,source_protocol_sha256=canonical(protocol),
                 parent_dataset_id=PARENT_ID,normalization_file='paired_normalization.json',
                 normalization_sha256=normalization_file_sha256,normalization_hash=norm_hash,
                 split=split,common_validation_demos=split['common_validation_demos'],
                 tail_target_policy=protocol['policy'],train_samples=7460,validation_samples=1806,
                 total_samples=9266,state_per_observation=18,state_total=36,observation_horizon=2,
                 prediction_horizon=16,action_dim=7,demos=records,fingerprint_basis=identity,
                 paired_data_fingerprint=fingerprint,trained_models=0,
                 provenance='New jitter source/export; original nominal dataset is read-only lineage parent, not equivalent sensor input.')
    index=dict(status='COMPLETED',schema=3,dataset_id=dataset['dataset_id'],
               relative_root=dataset_relative_root,
               dataset_manifest_sha256=hashlib.sha256(serialized_bytes(dataset)).hexdigest(),
               export_protocol_hash=export_hash,normalization_hash=norm_hash,
               paired_data_fingerprint=fingerprint,tail_target_policy=protocol['policy'])
    return dict(export_protocol=exports,dataset=dataset,index=index)
