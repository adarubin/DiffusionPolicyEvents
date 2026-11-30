"""Exploratory paired screening summaries; missing jobs are never scored as failures."""
from appearance_protocol import conditions

def summarize(rows):
    index={(r['environment_seed'],r['condition_id'],r['modality']):r for r in rows}
    assert len(index)==len(rows), 'Duplicate scored episode'
    groups=[]; paired=[]; changes=[]; interactions=[]
    seeds=sorted({r['environment_seed'] for r in rows})
    score=lambda s,c,m:int(index[s,c,m]['sustained_success'])
    for c in conditions():
        name=c['id']
        for m in ['rgb','events']:
            rs=[r for r in rows if r['condition_id']==name and r['modality']==m]
            groups.append(dict(condition_id=name,modality=m,completed=len(rs),planned=5,
                sustained=sum(r['sustained_success'] for r in rs),any_success=sum(r['any_success'] for r in rs)))
        common=[s for s in seeds if all((s,name,m) in index for m in ['rgb','events'])]
        pair=[(score(s,name,'rgb'),score(s,name,'events')) for s in common]
        paired.append(dict(condition_id=name,paired_n=len(pair),both_success=sum(x and y for x,y in pair),
            rgb_only=sum(x and not y for x,y in pair),events_only=sum(y and not x for x,y in pair),
            both_fail=sum(not x and not y for x,y in pair)))
        if name=='normal':continue
        for m in ['rgb','events']:
            common=[s for s in seeds if (s,'normal',m) in index and (s,name,m) in index]
            delta=[score(s,name,m)-score(s,'normal',m) for s in common]
            changes.append(dict(condition_id=name,modality=m,paired_n=len(common),
                gained=sum(d==1 for d in delta),lost=sum(d==-1 for d in delta),
                changed_minus_normal_pp=100*sum(delta)/len(delta) if delta else None))
        common=[s for s in seeds if all((s,c,m) in index for c in ['normal',name] for m in ['rgb','events'])]
        delta=[(score(s,name,'events')-score(s,'normal','events'))-(score(s,name,'rgb')-score(s,'normal','rgb')) for s in common]
        interactions.append(dict(condition_id=name,complete_quadruples=len(common),
            events_minus_rgb_change_pp=100*sum(delta)/len(delta) if delta else None))
    return dict(groups=groups,paired_modalities=paired,paired_condition_changes=changes,paired_robustness_changes=interactions)
