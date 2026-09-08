import unittest
import numpy as np
import pandas as pd
import torch
from scripts.replay_nested_seven_gpu_producer import apply_saved_state,transform_saved

class CheckpointReplay(unittest.TestCase):
    def test_delta_restores_only_exact_trainable_keys(self):
        model=torch.nn.Sequential(torch.nn.Linear(2,3),torch.nn.Linear(3,1))
        model[0].requires_grad_(False)
        frozen={k:v.clone() for k,v in model[0].state_dict().items()}
        delta={n:torch.ones_like(p)*.7 for n,p in model.named_parameters() if p.requires_grad}
        apply_saved_state(model,delta,'trainable_delta_over_pinned_pretrained')
        for k,v in model[0].state_dict().items():torch.testing.assert_close(v,frozen[k],rtol=0,atol=0)
        for n,p in model.named_parameters():
            if p.requires_grad:torch.testing.assert_close(p,delta[n],rtol=0,atol=0)
        for invalid in [{},dict(delta,**{'0.weight':model[0].weight})]:
            with self.assertRaises(ValueError):apply_saved_state(model,invalid,'trainable_delta_over_pinned_pretrained')

    def test_saved_scaler_used_without_refitting(self):
        frame=pd.DataFrame({'a':[np.nan,1e8],'b':[4.,np.inf]})
        state=dict(columns=['a','b'],kind='all_cleaned_fit_only',median=np.array([2.,4.]),mean=np.array([1.,2.],np.float32),std=np.array([1.,2.],np.float32))
        np.testing.assert_array_equal(transform_saved(frame,state),[[1.,1.],[10.,1.]])

if __name__=='__main__':unittest.main()
