"""One global image/geometry head with a learned stored-index mesh branch."""
import torch
from torch import nn
from src.frozen_view_head import FrozenViewHead

class SingleTopologyHead(nn.Module):
    def __init__(self,image_dim,geometry_dim,node_dim=10,node_width=32,patch_width=64):
        super().__init__()
        # Construct the unchanged base first, preserving its seeded initialization.
        self.global_head=FrozenViewHead(image_dim,geometry_dim)
        self.nodes=nn.Sequential(nn.Linear(node_dim,node_width),nn.GELU())
        self.message=nn.Linear(node_width,node_width,bias=False)
        self.node_norm=nn.LayerNorm(node_width)
        self.patch=nn.Sequential(nn.Linear(2*node_width,patch_width),nn.GELU())
        self.queries=nn.Parameter(torch.randn(11,patch_width)*.02)
        self.output_weight=nn.Parameter(torch.randn(11,patch_width)*.02)
        self.output_bias=nn.Parameter(torch.zeros(11))
        self.null=nn.Parameter(torch.zeros(1,1,patch_width))
        self.scale=patch_width**-.5

    def forward(self,views,geometry,features,mask,adjacency,arm='adjacency'):
        if arm not in ('zero','noedges','adjacency'):raise ValueError('Unknown topology arm')
        if features.ndim!=4 or mask.shape!=features.shape[:3] or adjacency.shape!=(*mask.shape,mask.shape[-1]) or len(views)!=len(features):raise ValueError('Invalid mesh tensor shapes')
        # Identical allocated architecture, but strictly zero local logit contribution.
        # There is no branch dropout, so skipping it does not change RNG consumption.
        if arm=='zero':return self.global_head(views,geometry)
        mask=mask.bool()
        if arm=='noedges':adjacency=torch.zeros_like(adjacency)
        # Padding cannot affect either local features or graph messages.
        features=torch.where(mask.unsqueeze(-1),features,torch.zeros_like(features))
        nodes=self.nodes(features)
        edges=adjacency.to(nodes.dtype)*mask.unsqueeze(-1)*mask.unsqueeze(-2)
        neighbors=torch.matmul(edges,nodes)/edges.sum(-1,keepdim=True).clamp_min(1)
        nodes=torch.nn.functional.gelu(self.node_norm(nodes+self.message(neighbors)))
        mean=(nodes*mask.unsqueeze(-1)).sum(-2)/mask.sum(-1,keepdim=True).clamp_min(1)
        maximum=nodes.masked_fill(~mask.unsqueeze(-1),-torch.inf).amax(-2)
        valid=mask.any(-1)
        maximum=torch.where(valid.unsqueeze(-1),maximum,torch.zeros_like(maximum))
        patches=self.patch(torch.cat([mean,maximum],-1))
        memory=torch.cat([patches,self.null.expand(len(views),-1,-1)],1)
        allowed=torch.cat([valid,torch.ones((len(views),1),dtype=torch.bool,device=valid.device)],1)
        scores=torch.einsum('bpd,cd->bpc',memory,self.queries)*self.scale
        weights=scores.masked_fill(~allowed.unsqueeze(-1),-torch.inf).softmax(1)
        context=torch.einsum('bpc,bpd->bcd',weights,memory)
        local=(context*self.output_weight).sum(-1)+self.output_bias
        return self.global_head(views,geometry)+local
