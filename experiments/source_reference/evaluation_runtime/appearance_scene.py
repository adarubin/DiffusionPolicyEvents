"""Exact062 palettes plus an explicitly verified matte floor in every condition."""
import copy
import xml.etree.ElementTree as ET
from appearance_scene_base079 import appearance_xml as original_appearance_xml,verify_transform as original_verify
from matte_floor079 import apply_matte_xml,restore_matte_xml

def appearance_xml(original,condition,folder):
    colored,audit=original_appearance_xml(original,condition,folder)
    changed,floor=apply_matte_xml(colored)
    audit=copy.deepcopy(audit);audit['floor_profile']=floor
    verify_transform(original,changed,audit)
    return changed,audit

def verify_transform(original,changed,audit):
    restored=restore_matte_xml(changed,audit['floor_profile'])
    legacy=copy.deepcopy(audit);legacy.pop('floor_profile')
    if legacy['condition']=='normal':
        assert ET.tostring(ET.fromstring(restored))==ET.tostring(ET.fromstring(original))
        return original_verify(original,original,legacy)
    return original_verify(original,restored,legacy)
