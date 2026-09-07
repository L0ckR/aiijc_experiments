import copy,unittest,torch
from scripts.single19_sam_feasibility import sam_step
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
if __name__=='__main__':unittest.main()
