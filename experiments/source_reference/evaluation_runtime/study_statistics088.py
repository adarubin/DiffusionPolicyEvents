"""Pair by BOTH training replication and reset; missing is never a failure."""
from appearance_protocol import PANEL,PALETTE_ORDER,make_jobs
def summarize(rows):
 allowed={j['key']:j for j in make_jobs(PANEL)};index={}
 for r in rows:
  if r['key']not in allowed:raise ValueError('Unregistered scored job')
  j=allowed[r['key']]
  for k in ['training_seed','environment_seed','policy_seed','modality','condition_id','checkpoint_step']:
   if r[k]!=j[k]:raise ValueError('Scored identity changed: '+k)
  key=(r['training_seed'],r['environment_seed'],r['modality'])
  if key in index:raise ValueError('Duplicate scored episode')
  index[key]=r
 groups=[];paired=[];overall=[]
 for seed in PANEL['training_seeds']:
  for c in PALETTE_ORDER:
   for m in ['rgb','events']:
    rs=[r for r in rows if r['training_seed']==seed and r['condition_id']==c and r['modality']==m]
    groups.append(dict(training_seed=seed,condition_id=c,modality=m,completed=len(rs),planned=PANEL['palette_assignment'].count(c),sustained=sum(bool(r['sustained_success'])for r in rs),any_success=sum(bool(r['any_success'])for r in rs)))
   pairs=[(bool(index[seed,s,'rgb']['sustained_success']),bool(index[seed,s,'events']['sustained_success']))for s,cid in zip(PANEL['reset_seeds'],PANEL['palette_assignment'])if cid==c and all((seed,s,m)in index for m in['rgb','events'])]
   paired.append(dict(training_seed=seed,condition_id=c,paired_n=len(pairs),both_success=sum(x and y for x,y in pairs),rgb_only=sum(x and not y for x,y in pairs),events_only=sum(y and not x for x,y in pairs),both_fail=sum(not x and not y for x,y in pairs)))
  ps=[(s,index[seed,s,'rgb'],index[seed,s,'events'])for s in PANEL['reset_seeds']if all((seed,s,m)in index for m in['rgb','events'])]
  overall.append(dict(training_seed=seed,paired_n=len(ps),events_minus_rgb_pp=100*sum(int(b['sustained_success'])-int(a['sustained_success'])for s,a,b in ps)/len(ps)if ps else None))
 allpairs=[(seed,s,index[seed,s,'rgb'],index[seed,s,'events'])for seed in PANEL['training_seeds']for s in PANEL['reset_seeds']if all((seed,s,m)in index for m in['rgb','events'])]
 primary=dict(paired_model_reset_n=len(allpairs),independent_reset_n=len({s for _,s,_,_ in allpairs}),planned_model_reset_pairs=150,events_minus_rgb_pp=100*sum(int(b['sustained_success'])-int(a['sustained_success'])for _,s,a,b in allpairs)/len(allpairs)if allpairs else None,estimand='Empirical17/17/16palette mixture; equal weight to3fixed training pairs; complete paired rows only until completion',complete=len(rows)==300)
 return dict(groups=groups,paired_modalities=paired,training_pair_overall=overall,primary=primary)
