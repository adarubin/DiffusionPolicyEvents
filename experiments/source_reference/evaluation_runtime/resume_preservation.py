"""Independent bounded worker-evidence rescue before runtime deletion."""
import json,subprocess,sys
from pathlib import Path


def preserve_attempt(work,root,report,timeout=40):
    work=Path(work)
    (work/'launcher_result.json').write_text(json.dumps(report,indent=2,default=str),encoding='utf8')
    destination=Path(root)/'results/lighting_development/attempts'/work.name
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
local=source/'independent_worker_evidence.zip';manifest=[]
with zipfile.ZipFile(local,'w',zipfile.ZIP_DEFLATED) as z:
 for p in files:
  name=p.relative_to(source).as_posix();z.write(p,name)
  manifest.append({'path':name,'sha256':sha(p),'bytes':p.stat().st_size})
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
