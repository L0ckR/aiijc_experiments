import copy,unittest
import torch
from torch import nn
from torch.nn import functional as F
from scripts.vlm_sft_packed import packed_layout,branch_positions,single_token_ce
from scripts.vlm_sft_feasibility import LoRALinear

class TinyTransformer(nn.Module):
    def __init__(self):
        super().__init__();self.embed=nn.Embedding(30,8);self.position=nn.Embedding(30,8);self.qkv=nn.ModuleList([LoRALinear(nn.Linear(8,24),rank=2,alpha=4) for _ in range(2)]);self.ff=nn.ModuleList([nn.Linear(8,8) for _ in range(2)]);self.output=nn.Linear(8,30,bias=False)
        for module in self.qkv:nn.init.normal_(module.lora_b,std=.05)
    def forward(self,ids,pos,mask):
        x=self.embed(ids)+self.position(pos)
        for layer,ff in zip(self.qkv,self.ff):
            q,k,v=layer(x).chunk(3,-1);a=F.scaled_dot_product_attention(q[:,None],k[:,None],v[:,None],attn_mask=mask,dropout_p=0.)[:,0];x=x+a;x=x+ff(x).tanh()
        return x

class PackedTests(unittest.TestCase):
    def test_packed_matches_unpacked_loss_and_all_gradients(self):
        torch.manual_seed(8);packed=TinyTransformer();unpacked=copy.deepcopy(packed);prefix=torch.tensor([[1,2,3],[5,6,4]]);branches=[torch.randint(0,30,(2,1+j%3)) for j in range(11)];lengths=[x.shape[1] for x in branches];ids=torch.cat([prefix,*branches],1);mask,ends=packed_layout(3,lengths);prefix_pos=torch.arange(3)[None,None,:].expand(3,2,-1);pos=branch_positions(prefix_pos,lengths)[0];h=packed(ids,pos,mask)[:,ends];labels=torch.randint(0,2,(2,11));loss=single_token_ce(h,labels,packed.output.weight);loss.backward()
        outs=[]
        for b in branches:
            x=torch.cat([prefix,b],1);m,_=packed_layout(x.shape[1],[1]);m=m[...,:x.shape[1],:x.shape[1]];outs.append(unpacked(x,torch.arange(x.shape[1])[None].expand(2,-1),m)[:,-1])
        hu=torch.stack(outs,1);lu=single_token_ce(hu,labels,unpacked.output.weight);lu.backward();torch.testing.assert_close(h,hu,atol=1e-6,rtol=1e-5);torch.testing.assert_close(loss,lu,atol=1e-6,rtol=1e-5)
        for a,b in zip(packed.parameters(),unpacked.parameters()):
            if a.requires_grad:torch.testing.assert_close(a.grad,b.grad,atol=2e-6,rtol=1e-5)
        for layer in packed.qkv:
            self.assertGreater(float(layer.lora_a.grad.abs().sum()),0);self.assertGreater(float(layer.lora_b.grad.abs().sum()),0)
    def test_other_branch_tokens_cannot_change_target_branch(self):
        torch.manual_seed(12);m=TinyTransformer().eval();ids=torch.tensor([[1,2,3,4,5,6,7]]);mask,ends=packed_layout(3,[2,2]);pos=branch_positions(torch.arange(3)[None,None].expand(3,1,-1),[2,2])[0]
        with torch.no_grad():
            a=m(ids,pos,mask);changed=ids.clone();changed[:,3:5]=torch.tensor([20,21]);b=m(changed,pos,mask)
        torch.testing.assert_close(a[:,:3],b[:,:3],atol=0,rtol=0);torch.testing.assert_close(a[:,ends[1]],b[:,ends[1]],atol=0,rtol=0);self.assertFalse(torch.equal(a[:,ends[0]],b[:,ends[0]]))
    def test_mask_causality_and_position_resets(self):
        mask,ends=packed_layout(2,[2,3]);allowed=mask[0,0]==0;self.assertEqual(ends,[3,6]);self.assertFalse(allowed[0,1]);self.assertFalse(allowed[4,3]);self.assertTrue(allowed[4,1]);self.assertFalse(allowed[4,5]);pos=branch_positions(torch.tensor([[[5,6]],[[5,6]],[[5,6]]]),[2,3]);self.assertEqual(pos[0,0].tolist(),[5,6,7,8,7,8,9])
