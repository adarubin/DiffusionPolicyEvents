"""Reversible optical material amendment; no geometry, physics or pixel edits."""
import copy
import xml.etree.ElementTree as ET
PROFILE='matte_floor_dither_off_msaa4_v2'

def apply_matte_xml(original):
    root=ET.fromstring(original)
    matches=root.findall("./asset/material[@name='floorplane']")
    assert len(matches)==1,'Require exactly one floorplane material'
    material=matches[0];before=dict(material.attrib)
    assert abs(float(before.get('reflectance','0'))-.01)<1e-8,'Unexpected source floor reflectance'
    material.set('reflectance','0')
    audit=dict(profile=PROFILE,material='floorplane',before=before,after=dict(material.attrib),changed_attribute='reflectance',expected_source=.01,target=0.,scope='Floor optical reflectance only; no pixel edits or physics changes')
    changed=ET.tostring(root,encoding='unicode')
    assert ET.tostring(ET.fromstring(restore_matte_xml(changed,audit)))==ET.tostring(ET.fromstring(original))
    return changed,audit

def restore_matte_xml(changed,audit):
    assert audit['profile']==PROFILE and audit['material']=='floorplane'
    assert audit['changed_attribute']=='reflectance' and audit['expected_source']==.01 and audit['target']==0.
    expected=copy.deepcopy(audit['before'])
    assert abs(float(expected.get('reflectance','0'))-.01)<1e-8
    expected['reflectance']='0';assert audit['after']==expected
    root=ET.fromstring(changed);matches=root.findall("./asset/material[@name='floorplane']")
    assert len(matches)==1 and dict(matches[0].attrib)==expected,'Additional material mutation'
    matches[0].attrib.clear();matches[0].attrib.update(copy.deepcopy(audit['before']))
    return ET.tostring(root,encoding='unicode')
