import copy, math, unittest
from scripts.train_dino_duration_completion_r03 import first_update_comparison, completion_update_check, validate_reused_checkpoint
from src.precision_contract import training_precision_contract

class CompletionContractTests(unittest.TestCase):
    def example(self):
        return {'block_gradient_norms': {str(k): 1.0 for k in range(8,12)}, 'sampled_parameter': 'backbone.blocks.8.norm1.weight', 'parameter_max_update': 1.049041748046875e-5}
    def test_historical_scalar_failure_is_reported_without_rejecting_valid_update(self):
        reference=self.example(); observed=copy.deepcopy(reference); observed['block_gradient_norms']['8']+=0.000017
        check=first_update_comparison(observed,reference,{'norm_rtol':1e-5,'norm_atol':1e-6})
        self.assertFalse(check['pass']); self.assertTrue(completion_update_check(check))
    def test_nonfinite_current_gradient_and_changed_sampled_update_fail(self):
        for field in ('gradient','update'):
            reference=self.example(); observed=copy.deepcopy(reference)
            if field=='gradient': observed['block_gradient_norms']['8']=float('nan')
            else: observed['parameter_max_update']*=2
            check=first_update_comparison(observed,reference,{'norm_rtol':1e-5,'norm_atol':1e-6})
            self.assertFalse(completion_update_check(check))
    def test_reused_checkpoint_wrong_seed_or_fit_is_rejected(self):
        cfg={'recipe':{'pretrained_sha256':'pre'},'reuse_config_sha256':'old'};sc={'columns':['x'],'mean':[0.0]}
        ck={'seed':42,'depth':4,'epochs':6,'training_ids':['a'],'preprocessing':sc,'updates':{'successful':4098,'skipped':0},'precision_contract':training_precision_contract(),'warm_sha256':'warm','pretrained_sha256':'pre','config_sha256':'old'}
        validate_reused_checkpoint(ck,cfg,['a'],sc,'warm')
        for change in ({'seed':43},{'training_ids':['held']},{'config_sha256':'new'}):
            bad=copy.deepcopy(ck);bad.update(change)
            with self.assertRaises(AssertionError):validate_reused_checkpoint(bad,cfg,['a'],sc,'warm')
if __name__=='__main__':unittest.main()
