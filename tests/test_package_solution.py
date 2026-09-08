import hashlib,json,tarfile,tempfile,unittest
from pathlib import Path
from scripts.package_solution import MODEL_DIRS,LABELS,CACHES,inventory,write_archive

class PackageSolution(unittest.TestCase):
    def fixture(self,root):
        def write(p,s='x'):
            q=root/p;q.parent.mkdir(parents=True,exist_ok=True);q.write_text(s)
        for directory in MODEL_DIRS:
            write(directory+'/folds.csv','item_id,fold\na,0\nb,1\nc,2\n')
            write(directory+'/calibration.json',json.dumps({'thresholds':{'OUTPUT:'+x:.5 for x in LABELS},'quality_alpha':.5,'quality_rule':'max'}))
            for fold in range(3):write(directory+f'/fold_{fold}.pt')
        for fold in range(3):
            for label in LABELS:write(MODEL_DIRS[0]+f'/catboost/fold_{fold}/{label}.cbm')
        for name in ['ensemble.json','catboost.json']:write(MODEL_DIRS[0]+'/'+name,'{}')
        for p in (*CACHES,'outputs/fp32_replay/submission.csv','data/AIC_data/train.csv','data/AIC_data/train_features.csv','data/AIC_data/test_features.csv','data/test.csv','README.md','requirements.txt','src/config.py','scripts/reproduce_final.py','scripts/predict.py','scripts/predict_runB_blend.py','scripts/experiment_paths.py','scripts/validate_submission.py'):write(p)
        cal={'thresholds':{'OUTPUT:'+x:.5 for x in LABELS},'quality_alpha':.5,'quality_rule':'max'}
        write(MODEL_DIRS[0]+'/ensemble.json',json.dumps(dict(cal,image_weights={'OUTPUT:'+x:.5 for x in LABELS})))
        write('outputs/fp32_replay/ensemble.json',json.dumps(dict(cal,test_sources=list(CACHES),weights=[[.25]*4 for _ in LABELS])))
        write('data/test.csv','item_id\na\nb\n')
        for cache in CACHES:write(cache,'item_id,'+','.join('p_OUTPUT:'+x for x in LABELS)+'\na,'+','.join(['.5']*11)+'\nb,'+','.join(['.25']*11)+'\n')
        write('outputs/fp32_replay/submission.csv','item_id,'+','.join(LABELS)+'\na,'+','.join(['1']*11)+'\nb,'+','.join(['0']*11)+'\n')

    def test_canonical_manifest_regular_symlink_bytes_and_hashes(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);self.fixture(root);weight=root/MODEL_DIRS[0]/'fold_0.pt';weight.unlink()
            external=root/'externalweight';external.write_bytes(b'actualweight');weight.symlink_to(external)
            mapping,m=inventory(root);self.assertEqual((m['image_checkpoints'],m['catboost_checkpoints']),(9,33))
            self.assertFalse(any(Path(x['path']).parts[0] in ('models','models_runA','models_runB') for x in m['files']))
            out=root/'bundle.tar';write_archive(out,mapping,m)
            with tarfile.open(out) as z:
                for row in m['files']:
                    entry=z.getmember('ai_challenge_solution/'+row['path']);self.assertTrue(entry.isfile());self.assertFalse(entry.issym())
                    self.assertEqual(hashlib.sha256(z.extractfile(entry).read()).hexdigest(),row['sha256'])
                self.assertEqual(json.load(z.extractfile('ai_challenge_solution/bundle_manifest.json')),m)

    def test_missing_required_and_extra_folds_fail(self):
        for case in ['missing','extra','noauthority','conflict','missingcache','missingcbm','extracbm']:
            with self.subTest(case=case),tempfile.TemporaryDirectory() as t:
                root=Path(t);self.fixture(root);d=root/MODEL_DIRS[0]
                if case=='missing':(d/'fold_1.pt').unlink()
                elif case=='extra':(d/'fold_3.pt').write_bytes(b'x')
                elif case=='noauthority':(d/'folds.csv').unlink()
                elif case=='conflict':(d/'training_config.json').write_text('{"folds":4}')
                elif case=='missingcbm':(d/'catboost/fold_0/quality.cbm').unlink()
                elif case=='extracbm':(d/'catboost/fold_0/unknown.cbm').write_bytes(b'x')
                else:(root/CACHES[0]).unlink()
                with self.assertRaises((ValueError,FileNotFoundError)):inventory(root)

    def test_malformed_cached_contract_rejected(self):
        for case in ['duplicate','coverage','nan','range','schema','binary','testduplicate','weights','alpha','threshold']:
            with self.subTest(case=case),tempfile.TemporaryDirectory() as t:
                root=Path(t);self.fixture(root);p=root/CACHES[0];text=p.read_text()
                if case=='duplicate':p.write_text(text.replace('b,','a,'))
                elif case=='coverage':p.write_text(text.replace('b,','c,'))
                elif case=='nan':p.write_text(text.replace('.5','nan',1))
                elif case=='range':p.write_text(text.replace('.5','1.5',1))
                elif case=='schema':p.write_text(text.replace('p_OUTPUT:abstract','abstract'))
                elif case=='binary':
                    p=root/'outputs/fp32_replay/submission.csv';p.write_text(p.read_text().replace('a,1,','a,2,'))
                elif case=='testduplicate':(root/'data/test.csv').write_text('item_id\na\na\n')
                else:
                    p=root/'outputs/fp32_replay/ensemble.json';d=json.loads(p.read_text())
                    if case=='weights':d['weights'][0]=[.5]*4
                    elif case=='alpha':d['quality_alpha']=float('nan')
                    else:d['thresholds'].pop('OUTPUT:abstract')
                    p.write_text(json.dumps(d))
                with self.assertRaises(ValueError):inventory(root)

    def test_shuffled_probability_rows_accepted(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);self.fixture(root)
            for relative in CACHES:
                p=root/relative;lines=p.read_text().splitlines();p.write_text('\n'.join([lines[0],lines[2],lines[1]])+'\n')
            _,m=inventory(root);self.assertEqual(m['csv_validation']['test_rows'],2)

if __name__=='__main__':unittest.main()
