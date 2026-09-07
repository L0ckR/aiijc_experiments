import json
from pathlib import Path
def test_pointsam_package_is_inert_and_fail_closed():
 m=json.loads((Path(__file__).resolve().parents[1]/'reports/single19_pointsam_t4_smoke_package/manifest.json').read_text())
 assert m['status']=='PREPARED_NOT_DISPATCHED' and m['priority'][-1]=='Point-SAM'
 assert m['grouping']['source_faithful']==[1024,256] and m['gates']['free_gib']==11
