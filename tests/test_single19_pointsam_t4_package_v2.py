import ast
import hashlib
import importlib.util
import json
import tempfile
from pathlib import Path


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def load_runner(root):
    spec = importlib.util.spec_from_file_location('pointsam_v2_runner', root / 'run_smoke.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pointsam_v2_is_hashed_inert_and_executable_contract():
    root = Path(__file__).resolve().parents[1] / 'reports/single19_pointsam_t4_smoke_package_v2'
    manifest = json.loads((root / 'manifest.json').read_text())
    assert manifest['status'] == 'PREPARED_NOT_DISPATCHED'
    assert manifest['priority'] == ['Giant', 'EVA', 'TRELLIS', 'TripoSG', 'PointNeXt-v2', 'Point-SAM-v2']
    assert manifest['checkpoint']['strict_tensor_count'] == 484
    assert manifest['grouping']['source_faithful'] == [1024, 256]
    assert manifest['gates']['external_timeout_seconds'] == 300
    assert manifest['gates']['free_gib'] == 11
    assert manifest['lease']['required_path'] == '/content/reports/single19_gpu_start.lease'
    assert all(x['status'] == 'COMPLETE' and len(x['artifact_sha256']) == 64 for x in manifest['trusted_priority_binding'])
    assert manifest['secure_provenance']['algorithm'] == 'Ed25519'
    actual = {str(p.relative_to(root)): sha(p) for p in root.rglob('*') if p.is_file() and p.name != 'manifest.json'}
    assert actual == manifest['package_sha256']
    source = manifest['source_pins']
    assert source['torkit3d']['commit'] == '235ecf60497271136f5552cb45bb7cf75ab1cb09'
    assert source['apex']['commit'] == 'a7de60e57f0534266841e1733262601ad76aaa74'
    assert source['torkit3d']['wheel_artifact']['compiled_extension'] == 'torkit3d._C'
    tree = ast.parse((root / 'run_smoke.py').read_text())
    calls = [node.func.attr for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)]
    assert 'load_state_dict' in calls


def test_pointsam_v2_rejects_alternate_lease_and_fabricated_proof():
    root = Path(__file__).resolve().parents[1] / 'reports/single19_pointsam_t4_smoke_package_v2'
    runner = load_runner(root)
    manifest = json.loads((root / 'manifest.json').read_text())
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        lease = temp / 'single19_gpu_start.lease'; lease.touch()
        proof = temp / 'fabricated.json'; proof.write_text(json.dumps({'schema': 'single19.gpu.priority.v2', 'binding': manifest['trusted_priority_binding'], 'next_candidate': 'Point-SAM-v2', 'secure_provenance': manifest['secure_provenance']}))
        signature = temp / 'fabricated.ed25519'; signature.write_bytes(b'not a trusted signature')
        try:
            runner.verify_priority_and_lock(lease, proof, signature, manifest)
        except RuntimeError as error:
            assert 'canonical' in str(error)
        else:
            raise AssertionError('alternate /tmp lease must fail closed')
        try:
            runner.verify_trusted_binding(proof, signature, manifest)
        except RuntimeError as error:
            assert 'signature' in str(error)
        else:
            raise AssertionError('fabricated JSON must fail trusted-signature verification')
