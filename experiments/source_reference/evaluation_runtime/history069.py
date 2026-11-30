"""Import a fixed verified13 snapshot without reading or modifying parent run files."""
import hashlib,json,zipfile,csv
from pathlib import Path
EXPECTED_SHA='1b1ac9a1f588bbc6a06e5d6f03146867c316c7a511b4d35981ca7a3a838e72e2'
PARENT_RELATIVE='results/appearance_development/seed42_appearance40_063_517a6696d9d9/appearance_analysis_and_video_sources.zip'
def load_history(archive,destination,panel):
 from appearance_protocol import HISTORICAL_KEYS
 archive=Path(archive);destination=Path(destination)
 assert hashlib.sha256(archive.read_bytes()).hexdigest()==EXPECTED_SHA,'Historical ZIP identity mismatch'
 with zipfile.ZipFile(archive)as z:
  assert z.testzip()is None and len(z.namelist())==len(set(z.namelist()))
  manifest=json.loads(z.read('delivery_manifest.json'));assert manifest['complete_panel']is False and manifest['selected_video_count']==8
  assert set(z.namelist())=={r['path']for r in manifest['files']}|{'delivery_manifest.json'}
  for r in manifest['files']:
   b=z.read(r['path']);assert len(b)==r['bytes']and hashlib.sha256(b).hexdigest()==r['sha256']
  protocol=json.loads(z.read('protocol.json'));assert json.dumps(protocol['panel'],sort_keys=True)==json.dumps(panel,sort_keys=True)
  assert hashlib.sha256(json.dumps(protocol,sort_keys=True,separators=(',',':')).encode()).hexdigest().startswith('517a6696d9d9')
  rows=[json.loads(z.read(n))for n in z.namelist()if n.startswith('episodes/')and n.endswith('.json')]
  assert len(rows)==13 and {r['key']for r in rows}==set(HISTORICAL_KEYS)
  for r in rows:
   assert r['status']=='COMPLETED'and r['acquisition_guard']['status']=='PASS'and r['checkpoint_step']==4500 and r['training_seed']==42
   steps=list(csv.DictReader(z.read(next(n for n in r['artifacts']if n.endswith('steps.csv'))).decode().splitlines()))
   assert len(steps)==r['steps'];streak=peak=0;any_ok=False
   for s in steps:
    ok=s['success']=='True';streak=streak+1 if ok else 0;peak=max(peak,streak);any_ok|=ok;assert streak==int(s['consecutive_success'])
   assert any_ok==r['any_success']and(peak>=10)==r['sustained_success']
  destination.mkdir(parents=True,exist_ok=False)
  for item in z.infolist():
   dest=(destination/item.filename).resolve();assert dest.is_relative_to(destination.resolve())and((item.external_attr>>16)&0o170000)!=0o120000
   dest.parent.mkdir(parents=True,exist_ok=True)
   if not item.is_dir():dest.write_bytes(z.read(item))
 return rows
