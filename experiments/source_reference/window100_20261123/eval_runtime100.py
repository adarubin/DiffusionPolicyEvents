"""Actual-artifact late binding and source staging; no launch on import."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from eval_binding100 import collect_actual,build_identity_adapter,canonical,digest,safe


def materialize(package_path,actual_inputs):
    path=Path(package_path);p=json.loads(path.read_text())
    project=Path('/content/drive/MyDrive/DiffusionPolicyEvents')
    report=safe(project,actual_inputs['training_report_relative'])
    index=safe(project,actual_inputs['training_index_relative'])
    binding=collect_actual(project,report,index,training_report_sha256=actual_inputs['training_report_sha256'])
    adapter=build_identity_adapter(p,binding)
    p['new_eval_adapter']=adapter
    p['new_eval_binding']=asdict(binding)
    p['build_sha256']=canonical({k:v for k,v in p.items() if k!='build_sha256'})
    # Only disposable notebook payload package is replaced, never historical data.
    encoded=json.dumps(p)
    path.write_text(encoded,encoding='utf8')
    assert json.loads(path.read_text(encoding='utf8'))==json.loads(encoded)
    return dict(status='ACTUAL_SEED42_WINDOW100_BOUND_SOURCE_PREFLIGHT_PENDING',build_sha256=p['build_sha256'],dataset_id=binding.dataset_id)


def activate(namespace):
    """Run AFTER original full Linux source gate, before new-source preflight."""
    p=namespace['PACKAGE'];project=namespace['PROJECT_ROOT'];workspace=namespace['WORKSPACE']
    binding=p['new_eval_binding'];adapter=p['new_eval_adapter']
    def read_ref(record):
        path=safe(project,record['relative_path'])
        assert digest(path)==record['sha256']
        return path
    dataset=json.loads(read_ref(binding['dataset']).read_text())
    norm=json.loads(read_ref(binding['normalization']).read_text())
    assert canonical(norm)==binding['normalization_hash']
    record=next(r for r in dataset['demos'] if r['demo_id']=='demo_10')
    assert record['dataset_role']=='train'
    folder=safe(safe(project,binding['dataset_root']),record['relative_directory'])
    assert digest(folder/'manifest.json')==record['manifest_sha256']
    manifest=json.loads((folder/'manifest.json').read_text())
    for name in ['rgb_policy_samples.npz','events_policy_samples.npz']:
        assert digest(folder/name)==manifest['files'][name]
    old_dataset=project/'data/processed/camera_jitter_20261116/4a86968b03e812442377e990443f93a12e8217709d2c556edd68365ba9bf7b91'
    old_index=old_dataset/'paired_dataset.json'
    source_record=json.loads(read_ref(binding['source_protocol']).read_text())
    assert digest(old_index)==source_record['parent_jitter_manifest_sha256']
    old_record=next(r for r in json.loads(old_index.read_text())['demos'] if r['demo_id']=='demo_10')
    original=safe(old_dataset,old_record['relative_directory'])
    assert digest(original/'manifest.json')==old_record['manifest_sha256']
    original_manifest=json.loads((original/'manifest.json').read_text())
    for name in ['raw_source.npz','original_scene.xml']:
        assert digest(original/name)==original_manifest['files'][name]
    old_source=Path(namespace['SOURCE_FOLDER'])
    parent=json.loads((old_source/'manifest.json').read_text())['provenance']
    xml=(original/'original_scene.xml').read_text()
    assert parent['demo_id']=='demo_10' and parent['raw_sha256']=='68f2a8cfe2502de1224f0708fb82e46da07abce108c63e721d72fc1618272f37'
    assert hashlib.sha256(xml.encode()).hexdigest()==parent['raw_scene_xml_sha256']
    staged=workspace/'actual_new_train_source';staged.mkdir(exist_ok=False)
    shutil.copyfile(original/'raw_source.npz',staged/'raw_source.npz')
    assert digest(staged/'raw_source.npz')==original_manifest['files']['raw_source.npz']
    with np.load(staged/'raw_source.npz',allow_pickle=False) as z:
        states=z['states'].copy();actions=z['actions'].copy()
    common=dict(states=states,actions=actions,robot_proprio=np.c_[states[:,1:10],states[:,17:26]].astype(np.float32),control_timestamps=states[:,0].copy())
    np.savez_compressed(staged/'control_state_action.npz',**common)
    with np.load(staged/'control_state_action.npz',allow_pickle=False) as z:
        for key,value in common.items():np.testing.assert_array_equal(z[key],value)
    (staged/'recorded_scene.xml').write_text(xml,encoding='utf8')
    provenance=dict(parent,new_jitter_dataset_id=binding['dataset_id'],new_jitter_data_fingerprint=binding['data_fingerprint'],
                    new_jitter_manifest_sha256=record['manifest_sha256'],new_raw_source_sha256=original_manifest['files']['raw_source.npz'],
                    derived_control_state_action_sha256=digest(staged/'control_state_action.npz'))
    (staged/'manifest.json').write_text(json.dumps(dict(provenance=provenance)),encoding='utf8')
    # New identity functions only: original inference/physics/acquisition files stay exact.
    manager_verified=namespace['verified_episode']
    exec(compile(adapter['contract_source'],'actual_new_model_contract','exec'),namespace)
    namespace['verified_episode']=manager_verified # Retain jitter/initialstate checks around new identity validator.
    namespace.update(SOURCE_FOLDER=staged,EXPORT_FOLDER=folder,NORMALIZATION=norm,NEW_SOURCE_RAW_SHA=original_manifest['files']['raw_source.npz'])
    by_seed={}
    for model in binding['models']:
        seed=model['seed'];namespace['select_training_seed'](seed)
        config=json.loads(read_ref(model['run_config']).read_text())
        checkpoint=read_ref(model['checkpoint'])
        local=workspace/f'new_events_{seed}_full4500.ckpt';shutil.copyfile(checkpoint,local)
        assert digest(local)==model['checkpoint']['sha256']
        namespace['validate_run_record'](config,'events')
        by_seed[seed]=dict(records={'events':config},cached={'events_best':dict(local=str(local),source=str(checkpoint),
            step=4500,relative=checkpoint.name,sha256=model['checkpoint']['sha256'])})
    namespace['BY_SEED']=by_seed
    namespace['activate_seed088'](42)
    return dict(status='ACTUAL_NEW_DATA_AND_MODELS_BOUND',dataset_id=binding['dataset_id'],source_context=str(staged),
                source_raw_sha256=original_manifest['files']['raw_source.npz'],training_materials='original TRAIN XML; evaluation matte0 remains separate')
