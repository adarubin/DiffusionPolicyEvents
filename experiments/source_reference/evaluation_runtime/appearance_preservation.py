"""Independent bounded worker-evidence rescue before runtime deletion."""
import json,subprocess,sys
from pathlib import Path


def preserve_attempt(work,root,report,timeout=40):
    work=Path(work)
    (work/'launcher_result.json').write_text(json.dumps(report,indent=2,default=str),encoding='utf8')
    destination=Path(root)/'results/appearance_development/attempts'/work.name
    script=r'''import hashlib,json,shutil,sys,zipfile
from pathlib import Path
source,target=map(Path,sys.argv[1:]);target.mkdir(parents=True,exist_ok=False)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
files=[];omitted=[]
for name in ['launcher_result.json','manager.log','operation_result.json']:
 p=source/name
 if p.is_file():files.append(p)
session=source/'session'
if session.is_dir():
 for p in sorted(session.rglob('*')):
  if not p.is_file():continue
  assert not p.is_symlink() and p.resolve().is_relative_to(source.resolve())
  if p.suffix.lower() in ['.mp4','.ckpt','.pt','.pth']:
   omitted.append({'path':str(p.relative_to(source)),'bytes':p.stat().st_size,'reason':'Video/weights excluded from compact diagnostic fallback; episode artifacts remain under their published Drive attempt.'})
  else:files.append(p)
published=[];publication_errors=[]
marker=source/'publication_root.json'
if marker.is_file():
 info=json.loads(marker.read_text());published_root=Path(info['output_directory']).resolve()
 assert published_root.is_relative_to((target.parents[2]/'appearance_development').resolve())
 for pointer in sorted((published_root/'episodes').glob('*.json')):
  row=json.loads(pointer.read_text())
  assert row['status']=='COMPLETED' and row['protocol_hash']==info['protocol_hash']
  published.append(('published/episodes/'+pointer.name,pointer))
  for relative,digest in row['artifacts'].items():
   p=(published_root/relative).resolve();assert p.is_relative_to(published_root)
   leaf=p.name
   keep=(leaf.startswith('appearance062__') and leaf.endswith('.png')) or leaf.startswith('fatal_native_read_') or leaf in ['renderer_profile_audit.json','appearance_bluewood.png','lighting_identity_gate.json','original_scene.xml','lighting_scene.xml','initial_state.npy','steps.csv','reset_contract.json'] or (row['key'] in info['selected_video_keys'] and leaf=='rollout.mp4')
   if keep:
    assert p.is_file() and sha(p)==digest
    published.append(('published/'+relative,p))
 for name in ['execution_result.json','appearance_summary.json','episode_summary.csv','protocol.json']:
  p=published_root/name
  if p.is_file():published.append(('published/'+name,p))

local=source/'independent_worker_evidence.zip';manifest=[]
with zipfile.ZipFile(local,'w',zipfile.ZIP_DEFLATED) as z:
 for p in files:
  name=p.relative_to(source).as_posix();z.write(p,name)
  manifest.append({'path':name,'sha256':sha(p),'bytes':p.stat().st_size})
 for name,p in published:
  z.write(p,name);manifest.append({'path':name,'sha256':sha(p),'bytes':p.stat().st_size})
 z.writestr('preservation_manifest.json',json.dumps({'files':manifest,'omitted':omitted,'manager_finalization_independent':True},indent=2))
with zipfile.ZipFile(local) as z:assert z.testzip() is None
remote=target/local.name;shutil.copyfile(local,remote);assert sha(local)==sha(remote)
with zipfile.ZipFile(remote) as z:
 assert z.testzip() is None
 for item in manifest:assert hashlib.sha256(z.read(item['path'])).hexdigest()==item['sha256']
print(json.dumps({'bundle_path':str(remote),'sha256':sha(remote),'bytes':remote.stat().st_size,'files':len(manifest),'omitted':omitted,'readback_verified':True}))
'''
    completed=subprocess.run([sys.executable,'-c',script,str(work),str(destination)],capture_output=True,text=True,timeout=timeout,check=True)
    return json.loads(completed.stdout)
