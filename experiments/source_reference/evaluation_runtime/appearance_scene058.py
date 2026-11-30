"""Deterministic visual-only presets. Original XML/assets are never written."""
import copy,hashlib
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from PIL import Image

PRESETS=('normal','bold_colors','patterned_room','full_remix')
MATERIALS=('cube_redwood_mat','table_ceramic','table_legs_metal','floorplane','walls_mat')
PALETTES={
 'bold_colors':{'cube_redwood_mat':([.98,.10,.85],None),'table_ceramic':([.15,1,.90],None),'table_legs_metal':([1,.15,.7],None),'floorplane':([.55,.70,1],None),'walls_mat':([1,.58,.18],None)},
 'patterned_room':{'table_ceramic':([.17,.22,.24],[.95,.95,.87]),'floorplane':([.33,.42,.55],[.78,.82,.87]),'walls_mat':([.82,.62,.98],[.98,.89,.38])},
 'full_remix':{'cube_redwood_mat':([.12,.30,.95],[.95,.95,.95]),'table_ceramic':([.12,.88,.67],[.96,.95,.83]),'table_legs_metal':([.9,.20,.75],[.95,.85,.4]),'floorplane':([.9,.38,.16],[.15,.72,.75]),'walls_mat':([.53,.20,.88],[.98,.64,.12])}}

def _pattern(material,preset,a,b,size=256):
 y,x=np.mgrid[:size,:size]
 if material=='cube_redwood_mat':mask=((x+y)//32)%2
 elif material=='walls_mat':mask=((x+y)//24)%2 if preset=='full_remix'else(x//32)%2
 else:mask=((x//32)+(y//32))%2
 rgb=np.where(mask[...,None],np.asarray(a),np.asarray(b))
 return np.uint8(np.clip(rgb*255,0,255))

def build_scene(original,preset,asset_dir):
 if preset not in PRESETS:raise ValueError('Unknown prospective preset')
 audit={'preset':preset,'assets':[],'materials_before':{},'added_texture_names':[],'scope':'Visual material/texture changes only; no lighting/camera/geometry/physics changes.'}
 if preset=='normal':return original,audit
 root=ET.fromstring(original);assets=root.find('asset');asset_dir=Path(asset_dir);asset_dir.mkdir(parents=True,exist_ok=True)
 for material,(a,b)in PALETTES[preset].items():
  mat=assets.find("material[@name='"+material+"']");assert mat is not None
  audit['materials_before'][material]=dict(mat.attrib)
  if preset=='bold_colors'and material!='cube_redwood_mat':
   mat.set('rgba',' '.join(map(str,[*a,1])));continue
  texture_name='appearance058__'+preset+'__'+material
  old=assets.find("texture[@name='"+mat.get('texture')+"']");assert old is not None
  path=asset_dir/(texture_name+'.png')
  if path.exists():raise FileExistsError(str(path))
  source=Path(old.get('file'))
  if preset=='bold_colors':
   im=np.asarray(Image.open(source).convert('RGB'),dtype=np.float32)
   lum=im.mean(axis=2);scale=.5+.5*(lum-lum.min())/max(float(lum.max()-lum.min()),1)
   pix=np.uint8(np.clip(scale[...,None]*np.asarray(a)*255,0,255))
  else:pix=_pattern(material,preset,a,b)
  Image.fromarray(pix).save(path)
  attrs={'name':texture_name,'type':old.get('type','2d'),'file':str(path.resolve())}
  assets.append(ET.Element('texture',attrs));audit['added_texture_names'].append(texture_name)
  mat.set('texture',texture_name);mat.set('rgba','1 1 1 1')
  audit['assets'].append({'path':str(path.resolve()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'pattern':'wood luminance recolor'if preset=='bold_colors'else'deterministic coarse stripes/checks','size':list(pix.shape)})
 xml=ET.tostring(root,encoding='unicode')
 assert ET.tostring(ET.fromstring(restore_original(xml,audit)))==ET.tostring(ET.fromstring(original))
 return xml,audit

def restore_original(changed,audit):
 root=ET.fromstring(changed);assets=root.find('asset')
 for name,before in audit['materials_before'].items():
  mat=assets.find("material[@name='"+name+"']");mat.attrib.clear();mat.attrib.update(copy.deepcopy(before))
 for name in audit['added_texture_names']:
  tex=assets.find("texture[@name='"+name+"']");assert tex is not None;assets.remove(tex)
 return ET.tostring(root,encoding='unicode')
