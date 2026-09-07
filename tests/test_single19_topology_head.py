import unittest
import numpy as np,json,tempfile
from pathlib import Path
import torch
from src.single19_topology_head import SingleTopologyHead

class HeadTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(42)
        self.model=SingleTopologyHead(8,5);self.model.eval()
        self.v=torch.randn(2,6,8);self.g=torch.randn(2,5);self.x=torch.randn(2,3,4,10)
        self.mask=torch.ones(2,3,4,dtype=torch.bool)
        self.adj=torch.zeros(2,3,4,4,dtype=torch.bool);self.adj[:,:,0,1]=True;self.adj[:,:,1,0]=True
    def test_zero_invariant_to_every_mesh_input(self):
        a=self.model(self.v,self.g,self.x,self.mask,self.adj,'zero')
        b=self.model(self.v,self.g,self.x*71,~self.mask,~self.adj,'zero')
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    def test_zero_equals_global_even_after_branch_parameter_perturbation(self):
        expected=self.model.global_head(self.v,self.g)
        with torch.no_grad():
            for name,p in self.model.named_parameters():
                if not name.startswith('global_head.'):p.add_(100)
        actual=self.model(self.v,self.g,self.x,self.mask,self.adj,'zero')
        torch.testing.assert_close(expected,actual,rtol=0,atol=0)
    def test_noedges_invariant_to_adjacency_only(self):
        a=self.model(self.v,self.g,self.x,self.mask,self.adj,'noedges')
        b=self.model(self.v,self.g,self.x,self.mask,~self.adj,'noedges')
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        c=self.model(self.v,self.g,self.x+3,self.mask,self.adj,'noedges')
        self.assertFalse(torch.equal(a,c))
    def test_true_edges_change_predictions_and_receive_gradients(self):
        a=self.model(self.v,self.g,self.x,self.mask,self.adj,'adjacency')
        b=self.model(self.v,self.g,self.x,self.mask,self.adj,'noedges')
        self.assertEqual(tuple(a.shape),(2,11));self.assertFalse(torch.equal(a,b))
        a.square().mean().backward()
        for p in [self.model.nodes[0].weight,self.model.message.weight,self.model.global_head.project[1].weight]:
            self.assertTrue(torch.isfinite(p.grad).all());self.assertGreater(float(p.grad.abs().sum()),0)
    def test_empty_and_padding_finite_and_invariant(self):
        mask=torch.zeros_like(self.mask);a=self.model(self.v,self.g,self.x,mask,self.adj)
        self.assertTrue(torch.isfinite(a).all());a.sum().backward()
        for p in self.model.parameters():
            if p.grad is not None:self.assertTrue(torch.isfinite(p.grad).all())
        mask[:,:,0]=True;bad=self.x.clone();bad[:,:,1:]=999
        a=self.model(self.v,self.g,self.x,mask,self.adj)
        # Restrict both compared graphs to no valid off-diagonal edges.
        b=self.model(self.v,self.g,bad,mask,self.adj)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    def test_seeded_models_identical_before_arm_selection(self):
        torch.manual_seed(42);other=SingleTopologyHead(8,5)
        for key,value in self.model.state_dict().items():torch.testing.assert_close(value,other.state_dict()[key],rtol=0,atol=0)
class ProtocolTests(unittest.TestCase):
    def test_node_scaler_ignores_holdout_and_padding(self):
        from scripts.single19_topology_gate import fit_node_scaler
        values=np.array([[[[1.,2.],[3.,4.],[999.,999.]]],[[[1e6,1e6],[1e6,1e6],[1e6,1e6]]]])
        mask=np.array([[[True,True,False]],[[True,True,True]]])
        mean,std=fit_node_scaler(values,mask,[0]);np.testing.assert_array_equal(mean,[2.,3.]);np.testing.assert_array_equal(std,[1.,1.])
        values[1]*=7;values[0,0,2]*=9
        other=fit_node_scaler(values,mask,[0]);np.testing.assert_array_equal(other[0],mean);np.testing.assert_array_equal(other[1],std)
    def test_waiter_terminal_without_complete_stops(self):
        from scripts.single19_topology_gate import wait_for_review
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with self.assertRaises(RuntimeError):wait_for_review(root,root/'review.json',999999999,root/'status.json')
            self.assertFalse((root/'complete.json').exists())
    def test_waiter_requires_matching_review_hash(self):
        from scripts.single19_topology_gate import wait_for_review,file_sha
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);complete=root/'complete.json';review=root/'review.json'
            complete.write_text(json.dumps({'complete':True,'rows':3074}))
            review.write_text(json.dumps({'status':'pass','cache_complete_sha256':'wrong'}))
            with self.assertRaises(RuntimeError):wait_for_review(root,review,999999999,root/'status.json')
            review.write_text(json.dumps({'status':'pass','cache_complete_sha256':file_sha(complete)}))
            wait_for_review(root,review,999999999,root/'status.json')
            self.assertEqual(json.loads((root/'status.json').read_text())['stage'],'independent_review_pass')
    def test_incomplete_and_duplicate_id_cache_rejected(self):
        from scripts.single19_topology_gate import validate_cache
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'complete.json').write_text(json.dumps({'complete':False}))
            with self.assertRaises(ValueError):validate_cache(root,[['a'],['b'],['c']])
            (root/'complete.json').write_text(json.dumps({'complete':True,'rows':3074}));(root/'ids.json').write_text(json.dumps(['a','a','c']))
            with self.assertRaises(ValueError):validate_cache(root,[['a'],['b'],['c']])
if __name__=='__main__':unittest.main()
