"""Separate fresh50ms jitter arm: all ResNet18 weights trainable, BN stats frozen."""
import copy
import hashlib
from training_mountfix_adapter import build_engine
from training_adapter import canonical

def build_full(source_root,binding,seed):
 if seed not in [43,44]:raise ValueError('Authorized expansion permits seeds43/44 only')
 p=copy.deepcopy(build_engine(source_root,binding,seed));m=p['modules'];oldid=p['code_sha256']
 def once(name,old,new):
  if m[name].count(old)!=1:raise ValueError(f'Exact source anchor required {name}: {old[:70]}')
  m[name]=m[name].replace(old,new)
 old='''def freeze_resnet_except_layer4(backbone):
    for parameter in backbone.parameters():
        parameter.requires_grad = False
    for parameter in backbone.layer4.parameters():
        parameter.requires_grad = True
    return backbone'''
 new='''def unfreeze_resnet_all(backbone):
    for parameter in backbone.parameters():
        parameter.requires_grad = True
    return backbone'''
 once('03_model.py',old,new)
 once('03_model.py','freeze_resnet_except_layer4(backbone)','unfreeze_resnet_all(backbone)')
 old="    assert all(p.requires_grad == ('.layer4.' in n) for n, p in probe.named_parameters()\n               if n.startswith(('agentview_encoder', 'wrist_encoder')))"
 # Preserve exact indentation in the reviewed engine.
 if old not in m['07_preflight.py']:
  lines=m['07_preflight.py'].splitlines();start=next(i for i,s in enumerate(lines)if 'assert all(p.requires_grad ==' in s);old='\n'.join(lines[start:start+2])
 new="    assert all(p.requires_grad for n, p in probe.named_parameters()\n               if n.startswith(('agentview_encoder', 'wrist_encoder')))"
 once('07_preflight.py',old,new)
 once('07_preflight.py',"    before_bn = bn_snapshot(probe)","""    before_bn = bn_snapshot(probe)
    early_weights = {n:p.detach().clone() for n,p in probe.named_parameters()
        if n.startswith(('agentview_encoder','wrist_encoder')) and n.endswith('conv1.weight')}
    assert any('.backbone.conv1.weight' in n for n in early_weights)
    assert any('.backbone.layer1.' in n for n in early_weights)
    assert any('.backbone.layer2.' in n for n in early_weights)
    assert any('.backbone.layer3.' in n for n in early_weights)""")
 once('07_preflight.py',"    scaler_probe.unscale_(optimizer_probe)","""    scaler_probe.unscale_(optimizer_probe)
    for n,p in probe.named_parameters():
        if n in early_weights:
            assert p.grad is not None and torch.isfinite(p.grad).all() and bool(p.grad.abs().sum()>0), n
    report['checks']['early_encoder_gradients'] = 'PASS'""")
 once('07_preflight.py',"    scaler_probe.step(optimizer_probe); scaler_probe.update()","""    scaler_probe.step(optimizer_probe); scaler_probe.update()
    for n,p in probe.named_parameters():
        if n in early_weights: assert not torch.equal(p.detach(),early_weights[n]), n
    report['checks']['early_encoder_parameter_updates'] = 'PASS'
    del early_weights""")
 # Total architecture unchanged; now all existing parameters participate in AdamW.
 assert m['07_preflight.py'].count('28328967')==2
 m['07_preflight.py']=m['07_preflight.py'].replace('28328967','33894535')
 once('07_preflight.py',"report['parameter_count_matches_rgb_run4'] = True","report['parameter_count_matches_rgb_run4'] = True\n    report['full_resnet_trainable_all_parameters'] = True\n    report['bn_running_statistics_policy'] = 'Frozen as baseline; affine parameters trainable'")
 once('01_setup.py','artifacts/checkpoints/camera_jitter_20261116/events','artifacts/checkpoints/fullresnet50_20261127/events')
 once('01_setup.py',"'experiment': 'camera_jitter_events_fixed4500_20261116_v1'","'experiment': 'fullresnet50_jitter_fixed4500_20261127_v1', 'encoder_trainability': 'all_resnet18_parameters'")
 once('02_data.py','camera_jitter_events_fixed4500_seed','fullresnet50_events_fixed4500_seed')
 once('02_data.py',"'original_training_math_unchanged':True","'original_training_math_unchanged':False,'training_change':'All ResNet18 parameter gradients enabled; BN running statistics frozen; optimizer/settings unchanged'")
 once('01_setup.py',oldid,'__FULLRESNET_CODE_SHA__')
 code=canonical(dict(amendment='fullresnet50_seed42_v1',modules=m,binding=p['binding'],seed=seed,prior_code_sha256=oldid))
 once('01_setup.py','__FULLRESNET_CODE_SHA__',code)
 for n,s in m.items():compile(s,n,'exec')
 p.update(code_sha256=code,module_sha256={n:hashlib.sha256(s.encode()).hexdigest()for n,s in m.items()},
  fullresnet_amendment={'status':'PREPARED_NOT_EXECUTED','seed':42,'window_ms':50,'encoder_trainability':'all_parameters_both_cameras','bn_running_stats':'frozen','expected_parameters_total':33894535,'expected_parameters_trainable':33894535,'baseline_trainable':28328967,'encoder_lr':5e-6,'prior_code_sha256':oldid})
 return p
