import unittest
import torch
from scripts.single19_eval_throughput import evaluation_loader,evaluate_ordered
class Model(torch.nn.Module):
    def forward(self,x,g):return x+g
class EvalTests(unittest.TestCase):
    def test_short_last_batch_order_and_logits(self):
        data=[{'item_id':str(i),'images':torch.tensor([float(i)]),'geometry':torch.tensor([.5])} for i in range(5)]
        a=evaluate_ordered(Model(),evaluation_loader(data,1),torch.device('cpu'),list(map(str,range(5))))
        b=evaluate_ordered(Model(),evaluation_loader(data,3),torch.device('cpu'),list(map(str,range(5))))
        self.assertEqual(a['ids'],b['ids']);self.assertTrue((a['logits']==b['logits']).all())
    def test_wrong_order_and_missing_rows_rejected(self):
        data=[{'item_id':'a','images':torch.tensor([1.]),'geometry':torch.tensor([0.])}]
        for ids in (['b'],['a','b']):
            with self.assertRaises(ValueError):evaluate_ordered(Model(),evaluation_loader(data),torch.device('cpu'),ids)
    def test_invalid_budget(self):
        with self.assertRaises(ValueError):evaluation_loader([],0)
if __name__=='__main__':unittest.main()
