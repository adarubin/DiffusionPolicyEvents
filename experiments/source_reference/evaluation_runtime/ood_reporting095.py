LEVELS=['id_0_3cm','ood_3_6cm','ood_6_9cm','ood_9_12cm','ood_12_18cm']
def summarize(rows):
 groups=[]
 for level in LEVELS:
  for seed in [42]:
   a=[r for r in rows if r['ood_level']==level and r['training_seed']==seed]
   groups.append(dict(ood_level=level,training_seed=seed,modality='events',completed=len(a),planned=50,sustained=sum(r['sustained_success'] for r in a),any_success=sum(r['any_success'] for r in a)))
 return dict(groups=groups,paired_modalities=[],training_pair_overall=[])
