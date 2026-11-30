"""Bounded independent Drive fallback before deleting a failed runtime."""
import json, subprocess, sys
from pathlib import Path

def preserve_attempt(work, root, report, timeout=20):
    work=Path(work)
    (work/'launcher_result.json').write_text(json.dumps(report,indent=2,default=str),encoding='utf8')
    destination=Path(root)/'results/lighting_development/attempts'/work.name
    script='''import hashlib,json,shutil,sys
from pathlib import Path
source,target=map(Path,sys.argv[1:])
target.mkdir(parents=True,exist_ok=False)
files={}
for name in ['launcher_result.json','manager.log','operation_result.json']:
 p=source/name
 if p.is_file():
  shutil.copyfile(p,target/name)
  digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
  assert digest(p)==digest(target/name)
  files[name]=digest(target/name)
print(json.dumps({'path':str(target),'files':files,'readback_verified':True}))
'''
    completed=subprocess.run([sys.executable,'-c',script,str(work),str(destination)],
                             capture_output=True,text=True,timeout=timeout,check=True)
    return json.loads(completed.stdout)
