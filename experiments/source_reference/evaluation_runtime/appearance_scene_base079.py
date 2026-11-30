"""Exact062 intervention with independent fail-closed XML/asset verification."""
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from appearance_scene062 import build_scene, restore_original, PRESETS, PALETTES, _pattern

def sha_file(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def appearance_xml(original,condition,folder):
    changed,audit=build_scene(original,condition,folder)
    audit['condition']=condition
    verify_transform(original,changed,audit)
    audit['status']='PASS'
    return changed,audit

def verify_transform(original,changed,audit):
    preset=audit['condition']
    assert preset in PRESETS and audit['preset']==preset
    if preset=='normal':
        assert original==changed and not audit['assets'] and not audit['materials_before'] and not audit['added_texture_names']
        return True
    ref=ET.fromstring(original); test=ET.fromstring(changed)
    assert set(audit['materials_before'])==set(PALETTES[preset])
    expected_assets=[]
    for material,(a,b) in PALETTES[preset].items():
        before=ref.find("./asset/material[@name='"+material+"']")
        after=test.find("./asset/material[@name='"+material+"']")
        assert before is not None and after is not None
        assert audit['materials_before'][material]==dict(before.attrib)
        expected_attributes=dict(before.attrib)
        if preset!='normal' and material!='cube_redwood_mat':
            expected_attributes['rgba']=' '.join(map(str,[*a,1]))
            assert dict(after.attrib)==expected_attributes
            continue
        name='appearance062__'+preset+'__'+material
        expected_assets.append(name)
        expected_attributes.update(texture=name,rgba='1 1 1 1')
        assert dict(after.attrib)==expected_attributes
        tex=test.find("./asset/texture[@name='"+name+"']")
        source=ref.find("./asset/texture[@name='"+before.get('texture')+"']")
        assert tex is not None and source is not None
        items=[v for v in audit['assets'] if Path(v['path']).stem==name]
        assert len(items)==1
        item=items[0]
        assert item['source']==source.get('file') and tex.attrib==dict(name=name,type=source.get('type','2d'),file=item['path'])
        assert sha_file(item['source'])==item['source_sha256'] and sha_file(item['path'])==item['sha256']
        if preset!='normal':
            im=np.asarray(Image.open(item['source']).convert('RGB'),dtype=np.float32)
            lum=im.mean(axis=2); scale=.5+.5*(lum-lum.min())/max(float(lum.max()-lum.min()),1)
            expected=np.uint8(np.clip(scale[...,None]*np.asarray(a)*255,0,255))
        else: expected=_pattern(material,preset,a,b)
        np.testing.assert_array_equal(np.asarray(Image.open(item['path']).convert('RGB')),expected)
    assert len(audit['assets'])==len(expected_assets) and audit['added_texture_names']==expected_assets
    assert ET.tostring(ET.fromstring(restore_original(changed,audit)))==ET.tostring(ref), 'Changes outside visual allowlist'
    return True
