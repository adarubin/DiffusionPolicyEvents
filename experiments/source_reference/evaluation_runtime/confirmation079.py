"""Preserve full incremental native evidence before any confirmation assertion.

SESSION is always included by the independent launcher rescue, even if the
manager is killed before normal delivery. A bounded, hash-verified snapshot is
also copied into OUTPUT for the normal delivery manifest.
"""
import hashlib,json,subprocess,sys
from pathlib import Path


def run_confirmation(work,session,output,env,runner=subprocess.run):
    work,session,output=map(Path,[work,session,output])
    source=session/'renderer_confirmation079'
    destination=output/'renderer_confirmation_native'
    try:
        runner([sys.executable,'-u',str(work/'native_replay.py')],env=env,check=True,timeout=300)
    finally:
        # Evidence remains in SESSION even if Drive copying fails or is killed.
        if source.is_dir():
            script=r'''import hashlib,json,shutil,sys
from pathlib import Path
source,dest=map(Path,sys.argv[1:]);dest.mkdir(exist_ok=False)
manifest=[]
for p in sorted(source.rglob('*')):
 if not p.is_file():continue
 assert not p.is_symlink() and p.resolve().is_relative_to(source.resolve())
 relative=p.relative_to(source);q=dest/relative;q.parent.mkdir(parents=True,exist_ok=True)
 shutil.copyfile(p,q)
 digest=hashlib.sha256(p.read_bytes()).hexdigest()
 assert hashlib.sha256(q.read_bytes()).hexdigest()==digest
 manifest.append(dict(path=relative.as_posix(),sha256=digest,bytes=q.stat().st_size))
(dest/'snapshot_manifest.json').write_text(json.dumps(dict(files=manifest),indent=2))
'''
            subprocess.run([sys.executable,'-c',script,str(source),str(destination)],check=True,timeout=60)
    report=json.loads((source/'report.json').read_text())
    for name,digest in report['output_sha256'].items():
        assert Path(name).name==name
        assert hashlib.sha256((source/name).read_bytes()).hexdigest()==digest
        assert hashlib.sha256((destination/name).read_bytes()).hexdigest()==digest
    return report
