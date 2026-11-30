"""Publish a separate, auditable schema-3 100 ms training corpus; no training."""
import hashlib, json, shutil
from pathlib import Path
import numpy as np
from full200_envelope import canonical, serialized_bytes, dataset_id, make_export_protocol, build_envelope

CAMERAS=('agentview','robot0_eye_in_hand')
COMMON=('control_steps','control_timestamps','proprio_previous','proprio_current','action_targets','action_is_recorded','action_source_indices')

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()

def put(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);data=serialized_bytes(value)
 if path.exists():
  if path.read_bytes()!=data:raise ValueError('existing different artifact: '+str(path))
 else:path.write_bytes(data)
 return sha(path)

def child(root,relative):
 p=(root/relative).resolve()
 if not p.is_relative_to(root.resolve()):raise ValueError('unsafe path')
 return p

def verify100(events,step,observed):
 lo=np.float32((step-2)/20.);hi=np.float32(step/20.)
 e=events[(events[:,0]>=lo)&(events[:,0]<hi)]
 x=e[:,1].astype(np.int64);y=e[:,2].astype(np.int64);idx=y*84+x
 if np.any(x<0) or np.any(x>=84) or np.any(y<0) or np.any(y>=84):raise ValueError('invalid coordinate')
 for ch,pol in ((0,1),(1,-1)):
  counts=np.bincount(idx[e[:,3]==pol],minlength=84*84).reshape(84,84)
  np.testing.assert_array_equal(np.rint(np.expm1(observed[ch])).astype(np.int64),counts)
 last=np.full(84*84,-np.inf);np.maximum.at(last,idx,e[:,0]);active=np.isfinite(last)
 surface=np.zeros(84*84);surface[active]=np.exp(-(hi-last[active])/.05)
 return float(np.max(np.abs(surface.reshape(84,84)-observed[2])))

def publish(project,parent,candidate):
 project=Path(project).resolve();parent=Path(parent).resolve();candidate=Path(candidate).resolve()
 original=json.loads((parent/'paired_dataset.json').read_text()); report=json.loads((candidate/'corpus100_report.json').read_text())
 if report['status']!='CANDIDATE_100MS_DATA_NOT_YET_TRAINING_READY' or report['source_dataset_sha256']!=sha(parent/'paired_dataset.json') or (report['train_samples'],report['validation_samples'])!=(7460,1806):raise ValueError('candidate corpus incomplete or wrong source')
 if canonical({k:v for k,v in report.items() if k!='dataset_fingerprint'})!=report['dataset_fingerprint']:raise ValueError('candidate report fingerprint mismatch')
 if len(report['records'])!=200 or len({r['demo_id'] for r in report['records']})!=200:raise ValueError('candidate coverage mismatch')
 source=json.loads((parent/'source_protocol.json').read_text())
 source.update(version='external-camera-jitter200-window100-source-v1',window_ms=100,stride_ms=50,tau_ms=50,parent_jitter_manifest_sha256=sha(parent/'paired_dataset.json'),candidate_fingerprint=report['dataset_fingerprint'],source_code_sha256=sha(__file__),export_code_sha256=sha(__file__))
 protocol=make_export_protocol(source); dataset_name=dataset_id(source); base=project/'data/processed/camera_jitter_20261116'/('window100_'+canonical(source)[:12]);base.mkdir(parents=True,exist_ok=True)
 put(base/'source_protocol.json',source);put(base/'protocol.json',protocol)
 records=[];receipts={r['demo_id']:r for r in report['records']}
 for i,row in enumerate(original['demos'],1):
  demo=row['demo_id'];src=child(parent,row['relative_directory']);old=json.loads((src/'manifest.json').read_text());r=receipts[demo]
  if sha(src/'manifest.json')!=row['manifest_sha256'] or r['parent_manifest_sha256']!=row['manifest_sha256']:raise ValueError('parent mismatch')
  for name in ('raw_source.npz','rgb_policy_samples.npz'):
   if sha(src/name)!=old['files'][name]:raise ValueError('source hash mismatch')
  ptr=json.loads((candidate/'demos'/demo/'complete.json').read_text());prepared=child(candidate,ptr['relative_directory'])
  if sha(prepared/'receipt.json')!=ptr['receipt_sha256'] or sha(prepared/'events_policy_samples_100.npz')!=r['output_sha256']:raise ValueError('derived hash mismatch')
  with np.load(src/'raw_source.npz',allow_pickle=False) as raw,np.load(src/'rgb_policy_samples.npz',allow_pickle=False) as rgb,np.load(prepared/'events_policy_samples_100.npz',allow_pickle=False) as ev:
   for k in COMMON:np.testing.assert_array_equal(rgb[k],ev[k])
   steps=ev['control_steps'];maximum=0.
   for cam in CAMERAS:
    events=raw[cam+'_events']
    for suffix,off in (('previous',-1),('current',0)):
     values=ev[cam+'_'+suffix]
     for j,step in enumerate(steps):maximum=max(maximum,verify100(events,int(step)+off,values[j]))
   if maximum>1e-5:raise ValueError('independent reconstruction mismatch')
  dest=base/'exports'/demo;dest.mkdir(parents=True,exist_ok=True)
  for srcfile,name in ((src/'rgb_policy_samples.npz','rgb_policy_samples.npz'),(prepared/'events_policy_samples_100.npz','events_policy_samples.npz')):
   target=dest/name
   if not target.exists():shutil.copyfile(srcfile,target)
   if sha(srcfile)!=sha(target):raise ValueError('copy verification failed')
  fingerprint=canonical({'parent_manifest_sha256':row['manifest_sha256'],'derived_events_sha256':r['output_sha256'],'window_ms':100,'tau_ms':50})
  files={name:sha(dest/name) for name in ('rgb_policy_samples.npz','events_policy_samples.npz')}
  manifest={'status':'COMPLETED','schema':3,'dataset_id':dataset_name,'demo_id':demo,'dataset_role':row['dataset_role'],'samples':row['samples'],'source_candidate_fingerprint':fingerprint,'export_code_sha256':source['export_code_sha256'],'export_protocol_hash':canonical(protocol),'tail_target_policy':source['policy'],'files':files,'coverage':old['coverage'],'visual_validation':{'jitter_source_prefix_parity':old['visual_validation']['jitter_source_prefix_parity'],'all_source_window_reconstruction':'PASS','independent_event_max_abs':maximum,'scope':'independently reconstructed 100ms tensors; parent jitter prefix check inherited'}}
  manifest_sha=put(dest/'manifest.json',manifest);relative=dest.relative_to(base).as_posix()
  put(base/'paired_exports'/demo/'complete.json',{'status':'COMPLETED','schema':3,'kind':'paired_tail_export','dataset_id':dataset_name,'demo_id':demo,'relative_directory':relative,'manifest_sha256':manifest_sha})
  records.append({'demo_id':demo,'dataset_role':row['dataset_role'],'samples':row['samples'],'relative_directory':relative,'manifest_sha256':manifest_sha,'rgb_sha256':files['rgb_policy_samples.npz'],'events_sha256':files['events_policy_samples.npz'],'source_candidate_fingerprint':fingerprint})
  print('BRIDGE100',i,'/',len(original['demos']),demo,flush=True)
 normalization=json.loads((parent/original['normalization_file']).read_text())
 if sha(parent/original['normalization_file'])!=original['normalization_sha256']:raise ValueError('normalization mismatch')
 normalization['event_pixel_zscore']=report['event_pixel_zscore'];normalization['train_export_manifest_sha256']={r['demo_id']:r['manifest_sha256'] for r in records if r['dataset_role']=='train'}
 norm_sha=put(base/'paired_normalization.json',normalization)
 env=build_envelope(protocol=source,records=records,normalization=normalization,split=original['split'],normalization_file_sha256=norm_sha,dataset_relative_root=base.relative_to(project).as_posix())
 put(base/'paired_dataset.json',env['dataset']);put(base/'training_ready_index.json',env['index'])
 return {'status':'BRIDGE_DATASET_READY_NOT_TRAINED','dataset_root':str(base),'dataset_id':dataset_name,'dataset_manifest_sha256':sha(base/'paired_dataset.json')}

if __name__=='__main__':
 import sys
 print(json.dumps(publish(*sys.argv[1:]),indent=2),flush=True)
