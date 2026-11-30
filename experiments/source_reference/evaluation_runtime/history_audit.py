"""Read-only historical validation. Missing/corrupt controls abort, never reschedule."""
from pathlib import Path
from lighting_protocol import make_jobs


def audit_history(root,panel,api):
    root=Path(root);protocol=api['load_json'](root/'protocol.json')
    digest=api['canonical'](protocol)
    assert digest.startswith('eab9d888b619'), 'Wrong historical pilot'
    files={};rows=[]
    def retain(path):
        relative=str(Path(path).relative_to(root));files[relative]=api['sha_file'](path)
    retain(root/'protocol.json');retain(root/'execution_result.json')
    for job in make_jobs(panel):
        if job['condition_id']=='side_moderate':
            assert not (root/'episodes'/(job['key']+'.json')).exists(), 'Unexpected existing side result; stop for reconciliation'
            continue
        row=api['verified_episode'](root,digest,job)
        assert row is not None, 'Historical control invalid: STOP without rerun '+job['key']
        assert row['acquisition_guard']['contract']['version']=='fixed-three-native-draws-one-level-dual-v2e-v2'
        retain(root/'episodes'/(job['key']+'.json'))
        for name in row['artifacts']:retain(api['safe_child'](root,name))
        rows.append(row)
        print('STAGE: historical control verified',len(rows),'/40',job['key'],flush=True)
    assert len(rows)==40
    for condition,modality,expected in [('normal','rgb',10),('normal','events',6),('uniform_reference_matched','rgb',9),('uniform_reference_matched','events',6)]:
        group=[r for r in rows if r['condition_id']==condition and r['modality']==modality]
        assert len(group)==10 and sum(r['sustained_success'] for r in group)==expected
    return rows,{'status':'PASS','root':str(root),'protocol_hash':digest,'files':files,
                 'episodes':40,'scope':'Exact original validators/artifact hashes; old40 remain v2, not re-executed or relabelled v3.'}


def verify_history_unchanged(audit,sha_file):
    root=Path(audit['root'])
    for name,digest in audit['files'].items():
        assert sha_file(root/name)==digest, 'Historical artifact modified: '+name
    return True
