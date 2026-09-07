#!/usr/bin/env python3
"""Read-only card audit with conservative token detection; never stores values."""
from __future__ import annotations
import argparse,hashlib,json,re
from pathlib import Path
TOKEN=re.compile(r'(?<![A-Za-z0-9_])hf_[A-Za-z0-9]{30,}(?![A-Za-z0-9_])')
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();rows=[];links=[]
 for family in ('geometry','image_backbones','ensembles'):
  for card in (Path('experiments')/family/'reports').glob('20260907_*'):
   if not any(x in card.name for x in ('paqa','twelve','surface_boundary')):continue
   ep=card/'experiment.json'
   if ep.exists():
    x=json.loads(ep.read_text());
    for k,v in x.get('artifacts',{}).items():
     if isinstance(v,str) and v.startswith(('experiments/','scripts/','data/','src/')): links.append({'card':str(card),'artifact':k,'exists':Path(v).exists()})
   for f in card.rglob('*'):
    if f.is_file() and f.suffix in ('.json','.md','.txt','.log') and TOKEN.search(f.read_text(errors='ignore')):rows.append({'path':str(f),'pattern':'conservative_hf_token_30plus','value_retained':False})
 report={'scope':'current paqa/twelve/surface cards including ensembles','correction':'Prior hf_[a-z0-9]{8,} scan was false-positive: it matched baseline_id text 20260907_3d_quality_hf_candidate_audit_r01. No card was edited by this audit agent.','token_matches':rows,'artifact_link_checks':links,'all_checked_links_exist':all(x['exists'] for x in links),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
 a.output.write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
