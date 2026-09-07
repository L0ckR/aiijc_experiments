import json
from pathlib import Path
def test_pointsam_audit_is_fail_closed():
 r=json.loads((Path(__file__).resolve().parents[1]/'reports/single19_pointsam_t4_smoke_package_audit/manifest.json').read_text())
 assert r['decision']=='NO_GO_PREPARATION_CONTRACT_NOT_EXECUTABLE_SMOKE'
 assert r['executed'] is False and len(r['fail_closed_gaps'])>=6
