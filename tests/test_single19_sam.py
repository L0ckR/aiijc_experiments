import copy,unittest,torch
from src.single19_sam import sam_step
class SAMTests(unittest.TestCase):
    def test_zero_rho_exact_adamw_and_rng(self):
        torch.manual_seed(9);a=torch.nn.Sequential(torch.nn.Linear(3,5),torch.nn.Dropout(.3),torch.nn.Linear(5,2));b=copy.deepcopy(a);x=torch.randn(8,3);y=torch.randn(8,2)
        oa=torch.optim.AdamW(a.parameters(),lr=.001);ob=torch.optim.AdamW(b.parameters(),lr=.001)
        torch.manual_seed(42);oa.zero_grad();loss=(a(x)-y).square().mean();loss.backward();torch.nn.utils.clip_grad_norm_(a.parameters(),5);oa.step();state=torch.random.get_rng_state()
        torch.manual_seed(42);sam_step(b,ob,lambda:(b(x)-y).square().mean(),0.)
        self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
        for p,q in zip(a.parameters(),b.parameters()):self.assertTrue(torch.equal(p,q))
    def test_exception_restores_perturbed_weights(self):
        m=torch.nn.Linear(3,2);old=copy.deepcopy(m.state_dict());o=torch.optim.AdamW(m.parameters());calls=0
        def closure():
            nonlocal calls
            calls+=1
            if calls==2:raise RuntimeError('fixture')
            return m(torch.ones(2,3)).square().mean()
        with self.assertRaises(RuntimeError):sam_step(m,o,closure,.05)
        for k,v in m.state_dict().items():self.assertTrue(torch.equal(v,old[k]))
        self.assertEqual(len(o.state),0)


    def test_nonfinite_second_pass_rolls_back_and_no_optimizer_step(self):
        m=torch.nn.Linear(3,2);old=copy.deepcopy(m.state_dict());o=torch.optim.AdamW(m.parameters());calls=0
        def closure():
            nonlocal calls
            calls+=1
            return m(torch.ones(2,3)).square().mean()*(float('nan') if calls==2 else 1)
        with self.assertRaises(FloatingPointError):sam_step(m,o,closure,.05)
        for k,v in m.state_dict().items():self.assertTrue(torch.equal(v,old[k]))
        self.assertFalse(o.state)
    def test_positive_radius_uses_perturbed_gradient(self):
        model=torch.nn.Linear(1,1,bias=False);model.weight.data.fill_(1);opt=torch.optim.SGD(model.parameters(),lr=.1)
        first,second=sam_step(model,opt,lambda:model(torch.ones(1,1)).square().mean(),.05)
        self.assertAlmostEqual(first,1.);self.assertAlmostEqual(second,1.1025,places=6);self.assertAlmostEqual(float(model.weight),.79,places=6)
    def test_real_head_zero_radius_smoke(self):
        from scripts.single19_sam_gate import smoke
        result=smoke(torch.randn(4,6,2304),torch.randn(4,6),torch.randint(0,2,(4,11)).float(),torch.ones(11),torch.ones(11)/11)
        self.assertTrue(result['rho0_exact_ordinary_adamw']);self.assertTrue(result['all_finite'])
    def test_artifact_missing_and_tampered_rejected(self):
        import tempfile
        from pathlib import Path
        from scripts.single19_sam_gate import artifact_manifest,verify_artifacts
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            with self.assertRaises(ValueError):artifact_manifest(out,'hash',['missing'])
            (out/'x.json').write_text('{}');record=artifact_manifest(out,'hash',['x.json']);verify_artifacts(out,record)
            (out/'x.json').write_text('[]')
            with self.assertRaises(ValueError):verify_artifacts(out,record)
    def test_split_rejects_fold0_and_duplicates(self):
        import numpy as np
        from scripts.single19_sam_gate import validate_split
        ids=[str(i) for i in range(3074)];folds=np.r_[np.full(1553,2),np.ones(1521)]
        validate_split(ids,folds);folds[0]=0
        with self.assertRaises(ValueError):validate_split(ids,folds)
        with self.assertRaises(ValueError):validate_split(['x']*3074,folds)
