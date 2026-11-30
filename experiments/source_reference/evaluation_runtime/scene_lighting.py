"""Prospective renderer-only lighting presets; no policy or rollout entry point.

These parameters are preview candidates, not a frozen scored protocol. MuJoCo
Phong intensities are not calibrated lux or a physical HDR sensor simulation.
"""
import copy
import hashlib
import json
import xml.etree.ElementTree as ET

PRESETS = {
    'side_moderate': {'ambient': '0.08 0.08 0.08', 'diffuse': '0.85 0.85 0.85'},
    'side_strong': {'ambient': '0.025 0.025 0.025', 'diffuse': '0.85 0.85 0.85'},
}
SPOT = {'name': 'prospective_side_light', 'pos': '-0.45 -0.35 1.5',
        'dir': '0.29 0.35 -0.68', 'directional': 'false',
        'castshadow': 'true', 'active': 'true', 'cutoff': '24',
        'exponent': '8', 'attenuation': '1 0 0', 'specular': '0 0 0'}


def nonlighting_signature(xml):
    """Hash all XML structure/attributes other than lights and headlight."""
    root = ET.fromstring(xml)
    def node(element):
        return [element.tag, sorted(element.attrib.items()),
                (element.text or '').strip(),
                [node(child) for child in element if child.tag not in ('light', 'headlight')]]
    return hashlib.sha256(json.dumps(node(root), separators=(',', ':')).encode()).hexdigest()


def lighting_xml(original, condition):
    if condition not in ('normal', *PRESETS):
        raise ValueError('Only explicitly declared preview conditions are allowed.')
    root = ET.fromstring(original)
    if root.find('.//light[@name="prospective_side_light"]') is not None:
        raise ValueError('Always derive a variant from the unchanged original scene.')
    if condition == 'normal':
        return original
    world = root.find('worldbody')
    visual = root.find('visual')
    if world is None or visual is None:
        raise ValueError('Expected the recorded Lift worldbody and visual sections.')
    for light in world.iter('light'):
        light.set('active', 'false')
    headlight = visual.find('headlight')
    if headlight is None:
        headlight = ET.SubElement(visual, 'headlight')
    headlight.set('active', '0')
    attrs = copy.deepcopy(SPOT)
    attrs.update(PRESETS[condition])
    ET.SubElement(world, 'light', attrs)
    result = ET.tostring(root, encoding='unicode')
    if nonlighting_signature(original) != nonlighting_signature(result):
        raise ValueError('A change outside the lighting allowlist was detected.')
    return result
