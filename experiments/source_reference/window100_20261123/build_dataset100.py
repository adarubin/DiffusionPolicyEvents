"""Generate isolated 100ms corpus with recoverable per-demo commits; unarmed."""
import json,hashlib,uuid,os
from pathlib import Path
import numpy as np
from publish_demo100 import publish_one
from normalization100 import fit_event_stats

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def safe(root,rel):
 p=(root/rel).resolve()
 if not p.is_relative_to(root):raise ValueError('path escape')
 return p
def prepare_corpus(dataset_path,dataset_sha,out,expected_roles=None):
 dataset_path=Path(dataset_path).resolve();root=dataset_path.parent;out=Path(out).resolve()
 if out==root or out.is_relative_to(root):raise ValueError('target must not be inside historical dataset')
 if sha(dataset_path)!=dataset_sha:raise ValueError('parent index sha mismatch')
 d=json.loads(dataset_path.read_text(encoding='utf8'));rows=d['demos']
 if d['status']!='COMPLETED' or d['dataset_id']!='camera_jitter200_4a86968b03e8' or len({r['demo_id'] for r in rows})!=len(rows):raise ValueError('invalid parent dataset')
 roles=expected_roles or {'train':160,'validation':40}
 if any(sum(r['dataset_role']==role for r in rows)!=n for role,n in roles.items()) or sum(roles.values())!=len(rows):raise ValueError('dataset role coverage mismatch')
 out.mkdir(parents=True,exist_ok=True);receipts=[];paths={}
 for i,row in enumerate(rows,1):
  parent=safe(root,row['relative_directory']);demo=safe(out,'demos/'+row['demo_id']);pointer=demo/'complete.json'
  if sha(parent/'manifest.json')!=row['manifest_sha256']:raise ValueError('parent manifest mismatch')
  if pointer.exists():
   p=json.loads(pointer.read_text(encoding='utf8'));target=safe(out,p['relative_directory']);rpath=target/'receipt.json'
   if sha(rpath)!=p['receipt_sha256']:raise ValueError('resume receipt mismatch')
   r=json.loads(rpath.read_text(encoding='utf8'))
   if r['parent_manifest_sha256']!=row['manifest_sha256'] or sha(target/'events_policy_samples_100.npz')!=r['output_sha256']:raise ValueError('resume content mismatch')
  else:
   target=demo/'generations'/uuid.uuid4().hex;r=publish_one(parent,target,expected_manifest_sha=row['manifest_sha256'])
   p={'relative_directory':str(target.relative_to(out)),'receipt_sha256':sha(target/'receipt.json')};tmp=demo/('pointer_'+uuid.uuid4().hex+'.tmp');tmp.write_text(json.dumps(p,sort_keys=True),encoding='utf8');os.replace(tmp,pointer)
  if r['samples']!=row['samples'] or r['role']!=row['dataset_role'] or r['demo_id']!=row['demo_id']:raise ValueError('demo metadata mismatch')
  receipts.append(r);paths[r['demo_id']]=target;print('DEMO_100',i,'/',len(rows),row['demo_id'],flush=True)
 def iter_training():
  for r in receipts:
   if r['role']!='train':continue
   with np.load(paths[r['demo_id']]/'events_policy_samples_100.npz',allow_pickle=False) as z:yield 'train',{k:z[k] for k in z.files}
 stats=fit_event_stats(iter_training());train=sum(r['samples'] for r in receipts if r['role']=='train');val=sum(r['samples'] for r in receipts if r['role']=='validation')
 data={'status':'CANDIDATE_100MS_DATA_NOT_YET_TRAINING_READY','source_dataset_sha256':dataset_sha,'train_samples':train,'validation_samples':val,'window_ms':100,'stride_ms':50,'tau_ms':50,'event_pixel_zscore':stats,'records':receipts}
 data['dataset_fingerprint']=hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()
 report=out/'corpus100_report.json';blob=json.dumps(data,indent=2,sort_keys=True).encode()
 if report.exists() and report.read_bytes()!=blob:raise ValueError('existing corpus report differs')
 if not report.exists():report.write_bytes(blob)
 return data
if __name__=='__main__':
 import sys;result=prepare_corpus(sys.argv[1],sys.argv[2],sys.argv[3]);print('CORPUS100_REPORT',json.dumps({k:v for k,v in result.items() if k not in ['records','event_pixel_zscore']}),flush=True)
