from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
import unittest
from unittest.mock import patch
from scripts import vlm_sft_screen as screen

class ToyDecoder(nn.Module):
    def __init__(self):
        super().__init__();self.embed_tokens=nn.Embedding(12,4);self.seen=[]
    def forward(self,inputs_embeds,attention_mask,position_ids,use_cache,return_dict):
        assert use_cache is False
        self.seen.append((inputs_embeds.detach().clone(),position_ids.detach().clone()))
        hidden=inputs_embeds.cumsum(1)+position_ids.float().mean(0).unsqueeze(-1)*.01
        return SimpleNamespace(last_hidden_state=hidden)

def test_batch_decode_equals_independent_and_encodes_images_once():
    torch.manual_seed(8);model=SimpleNamespace(model=ToyDecoder(),lm_head=nn.Linear(4,12,bias=False));calls=[]
    def prepare(m,x):
        calls.append(len(x.input_ids));position=torch.arange(3)[None,:]+x.offset[:,None]
        return m.model.embed_tokens(x.input_ids),position[None].expand(3,-1,-1)
    original=screen.prepare_inputs;screen.prepare_inputs=prepare
    ids=torch.tensor([[1,4,6],[8,9,2]]);inputs=SimpleNamespace(input_ids=ids,attention_mask=torch.ones_like(ids),offset=torch.tensor([0,7]))
    p,b=screen.decode_full_prefix(model,inputs,[0,1],2);assert calls==[2];assert len(model.model.seen)==11
    for j,(_,positions) in enumerate(model.model.seen):
        assert positions.shape==(3,2,3+2*j)
        if j:assert positions[0,1,-1].item()==9+2*j
    import numpy as np
    for i in range(2):
        x=SimpleNamespace(input_ids=ids[i:i+1],attention_mask=torch.ones_like(ids[i:i+1]),offset=inputs.offset[i:i+1]);q,c=screen.decode_full_prefix(model,x,[0,1],2)
        np.testing.assert_allclose(p[i],q[0],atol=1e-7);np.testing.assert_array_equal(b[i],c[0])

def test_decoder_rejects_padding_before_embedding():
    x=SimpleNamespace(attention_mask=torch.tensor([[1,0]]))
    with unittest.TestCase().assertRaisesRegex(ValueError,'unpadded'):screen.decode_full_prefix(None,x,[0,1],2)

def test_sparse_response_ce_matches_masked_full_vocab_causal_loss():
    torch.manual_seed(3);h=torch.randn(2,8,5,requires_grad=True);w=torch.randn(13,5);labels=torch.tensor([[-100,-100,-100,3,5,2,1,0],[-100,-100,-100,-100,7,2,-100,-100]])
    sparse=screen.sparse_response_ce(h,labels,w);full=F.cross_entropy(F.linear(h[:,:-1],w).reshape(-1,13),labels[:,1:].reshape(-1),ignore_index=-100);assert torch.allclose(sparse,full)
    a=torch.autograd.grad(sparse,h,retain_graph=True)[0];b=torch.autograd.grad(full,h)[0];assert torch.allclose(a,b,atol=1e-7)

class ScreenTests(unittest.TestCase):
    def test_batch(self):
        with patch.object(screen, "prepare_inputs", screen.prepare_inputs):test_batch_decode_equals_independent_and_encodes_images_once()
    def test_padding(self):test_decoder_rejects_padding_before_embedding()
    def test_sparse_ce(self):test_sparse_response_ce_matches_masked_full_vocab_causal_loss()
