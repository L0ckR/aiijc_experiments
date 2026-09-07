import json,tempfile,unittest,subprocess,sys
from pathlib import Path
from scripts.single19_giant_collect import validate_manifest,audit,sha,SMALL,ADAPTERS
class CollectorTests(unittest.TestCase):
    def test_saved_prediction_roundtrip_and_label_tamper(self):
        import numpy as np
        from sklearn.metrics import average_precision_score
        from src.metrics import optimize_quality_blend,enforce_quality_consistency,competition_score
        package=Path('reports/single19_giant_compact_package');data=np.load(package/'data.npz',allow_pickle=False);truth=data['y'][1553:];ids=data['ids'][1553:]
        cfg=json.loads((package/'config.json').read_text())
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);rows=[]
            for model in ('so400m','giant'):
                (root/(model+'_smoke.json')).write_text(json.dumps({'smoke_updates_and_frozen_invariance':True,'steps':2,'peak_bytes':1000}))
                for seed in (42,43):
                    old=np.load(f'reports/single19_view_pool/zero/selected_{seed}.npz',allow_pickle=False);probs=old['probabilities'][1553:]
                    a,r,t,_=optimize_quality_blend(truth[:500],probs[:500]);metrics=competition_score(truth[500:],enforce_quality_consistency(probs[500:],a,r)>=t)
                    rows.append({'model':model,'seed':seed,'metrics':metrics,'quality_ap':float(average_precision_score(truth[500:,-1],probs[500:,-1]))})
                    np.savez_compressed(root/f'{model}_{seed}.npz',probabilities=probs,labels=truth,ids=ids,thresholds=t,quality_alpha=a,quality_rule=r)
            for name,value in {'results.json':rows,'decision.json':{'advance':False,'score_deltas':[0.,0.],'mean_quality_ap_delta':0.},'paired_ci.json':{'percentile_95':[0.,0.]},'status.json':{'stage':'complete'},'provenance.json':{'package_manifest_sha256':sha(package/'manifest.json'),'config':cfg}}.items():(root/name).write_text(json.dumps(value))
            files={name:{'bytes':(root/name).stat().st_size,'sha256':sha(root/name)} for name in SMALL};files.update({name:{'bytes':1,'sha256':'0'*64} for name in ADAPTERS})
            manifest={'complete':True,'package_manifest_sha256':sha(package/'manifest.json'),'source_sha256':sha(package/'scripts/single19_giant_compact.py'),'package_archive_sha256':sha(Path(str(package)+'.tar.gz')),'files':files};(root/'artifacts_manifest.json').write_text(json.dumps(manifest))
            result=audit(root,package);self.assertTrue(result['audit_pass']);self.assertFalse(result['advance']);self.assertEqual(result['mean_delta'],0.)
            name='giant_42.npz';p=np.load(root/name,allow_pickle=False);arrays={k:p[k] for k in p.files};arrays['labels']=arrays['labels'].copy();arrays['labels'][0,0]=1-arrays['labels'][0,0];np.savez_compressed(root/name,**arrays)
            manifest['files'][name]={'bytes':(root/name).stat().st_size,'sha256':sha(root/name)};(root/'artifacts_manifest.json').write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):audit(root,package)
    def test_default_is_inert(self):
        p=subprocess.run([sys.executable,'scripts/single19_giant_collect.py'],capture_output=True,text=True,check=True)
        self.assertTrue(json.loads(p.stdout)['inert'])
    def test_incomplete_manifest_or_traversal_rejected(self):
        package=Path('reports/single19_giant_compact_package')
        files={name:{'bytes':1,'sha256':'0'*64} for name in SMALL+ADAPTERS}
        manifest={'complete':True,'package_manifest_sha256':sha(package/'manifest.json'),'source_sha256':sha(package/'scripts/single19_giant_compact.py'),'package_archive_sha256':sha(Path(str(package)+'.tar.gz')),'files':files}
        self.assertEqual(validate_manifest(manifest,package),files)
        files['unexpected.json']={'bytes':1,'sha256':'0'*64}
        with self.assertRaises(ValueError):validate_manifest(manifest,package)
        del files['unexpected.json']
        files['../escape']={'bytes':1,'sha256':'0'*64}
        with self.assertRaises(ValueError):validate_manifest(manifest,package)
        del files['../escape'];del files[SMALL[0]]
        with self.assertRaises(ValueError):validate_manifest(manifest,package)
        manifest['complete']=False
        with self.assertRaises(ValueError):validate_manifest(manifest,package)
    def test_local_missing_outputs_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):audit(d,'reports/single19_giant_compact_package')
if __name__=='__main__':unittest.main()
