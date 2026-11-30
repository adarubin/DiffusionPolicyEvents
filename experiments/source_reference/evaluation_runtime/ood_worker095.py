"""Install explicit initialXY intervention around preserved v3 evaluator."""
from pathlib import Path
import json,sys,shutil
import resume_worker
from ood_reset095 import install
base=resume_worker.base
_initialize=base.initialize
_publish=base.publish_episode
_reset=base.save_reset_contract
evidence=None

def initialize(request,folder):
 global evidence
 evidence=Path(folder);ctx=_initialize(request,folder);install(ctx,folder);return ctx

def reset_contract(ctx,env,folder):
 result=_reset(ctx,env,folder)
 if '_ood_reset_audit'in ctx:
  result.update(ood_intervention=ctx['_ood_reset_audit'],reset_protocol='Original seeded reset followed by explicit cubeXY replacement before first sensor feed; sampler limits are not final XY bounds')
  base.atomic_json(Path(folder)/'reset_contract.json',result)
 return result

def publish(root,attempt,local,row):
 for name in ['ood_reset_audit.json','ood_original_initial_state.npy']:
  p=evidence/name
  if p.is_file():shutil.copyfile(p,Path(local)/name)
 p=evidence/'ood_reset_audit.json'
 audit=json.loads(p.read_text())if p.is_file()else dict(status='UNAVAILABLE',scope='Reset failed before intervention audit; preserve FAILED episode evidence')
 if row['status']=='COMPLETED':assert audit['status']=='PASS' and audit['level']==row['ood_level']
 row['ood_intervention']=audit
 return _publish(root,attempt,local,row)

base.initialize=initialize;base.save_reset_contract=reset_contract;base.publish_episode=publish
if __name__=='__main__':resume_worker.main(json.loads(Path(sys.argv[1]).read_text()))
