"""Opt-in spatial SigLIP features and one global+dense classifier."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from src.frozen_view_head import FrozenViewHead


def pool_spatial_tokens(tokens, pixel_foreground, grid=8):
    """Foreground-weighted 2D area pooling, retaining raster order and full frame.

    tokens B,N,D contains patches only; pixel_foreground B,1,H,W is in [0,1].
    Empty cells produce zero tokens and zero occupancy (never NaN).
    """
    if tokens.ndim!=3 or pixel_foreground.ndim!=4 or pixel_foreground.shape[:2]!=(tokens.shape[0],1):
        raise ValueError('Expected BND patch tokens and B1HW foreground')
    if not isinstance(grid,int) or grid<1:raise ValueError('Positive integer pooling grid required')
    side=math.isqrt(tokens.shape[1])
    if side*side!=tokens.shape[1] or side%grid:raise ValueError('Patch raster must be square and divisible by pooling grid')
    if not torch.isfinite(tokens).all() or not torch.isfinite(pixel_foreground).all():raise ValueError('Nonfinite spatial input')
    if (pixel_foreground<0).any() or (pixel_foreground>1).any():raise ValueError('Foreground outside [0,1]')
    occupancy=F.adaptive_avg_pool2d(pixel_foreground.float(),(side,side))
    fmap=tokens.float().transpose(1,2).reshape(tokens.shape[0],tokens.shape[2],side,side)
    weight=F.adaptive_avg_pool2d(occupancy,(grid,grid))
    pooled=F.adaptive_avg_pool2d(fmap*occupancy,(grid,grid))/weight.clamp_min(1e-8)
    return pooled.flatten(2).transpose(1,2),weight.flatten(1)


class SingleDenseHead(nn.Module):
    """One learned head: unchanged global branch plus label-wise patch attention."""
    def __init__(self,image_dim,geometry_dim,dense_dim,grid=8,width=128):
        super().__init__();self.global_head=FrozenViewHead(image_dim,geometry_dim)
        self.grid=grid;self.project=nn.Sequential(nn.LayerNorm(dense_dim),nn.Linear(dense_dim,width),nn.GELU())
        # Position and occupancy are concatenated so zeroing all new data is unambiguous.
        self.position=nn.Linear(3,width,bias=False)
        self.queries=nn.Parameter(torch.randn(11,width)*.02)
        self.output_weight=nn.Parameter(torch.randn(11,width)*.02)
        self.output_bias=nn.Parameter(torch.zeros(11))
        self.null=nn.Parameter(torch.zeros(1,1,width))
        coords=torch.linspace(-1,1,grid);yy,xx=torch.meshgrid(coords,coords,indexing='ij')
        self.register_buffer('coordinates',torch.stack([xx,yy],-1).flatten(0,1))
        self.scale=width**-.5

    def forward(self,views,geometry,dense,occupancy,zero_spatial=False):
        if dense.ndim!=4 or dense.shape[:3]!=(len(views),6,self.grid*self.grid) or occupancy.shape!=dense.shape[:3]:
            raise ValueError('Dense shape must be B,6,grid²,D and matching occupancy')
        if zero_spatial:
            dense=torch.zeros_like(dense);occupancy=torch.zeros_like(occupancy)
        b,v,n,_=dense.shape;encoded=self.project(dense)
        coordinates=self.coordinates.expand(b,v,-1,-1)
        condition=torch.cat([coordinates,occupancy.unsqueeze(-1)],-1)
        encoded=encoded+self.position(condition)
        encoded=encoded.flatten(1,2);mass=occupancy.flatten(1,2)
        encoded=torch.cat([encoded,self.null.expand(b,-1,-1)],1)
        # Null guarantees defined softmax even for an entirely empty object/control.
        mass=torch.cat([mass,torch.ones((b,1),device=mass.device,dtype=mass.dtype)],1)
        attention=torch.einsum('bnd,cd->bnc',encoded,self.queries)*self.scale
        attention=attention+mass.clamp_min(1e-8).log().unsqueeze(-1)
        attention=attention.masked_fill((mass==0).unsqueeze(-1),-torch.inf).softmax(1)
        label_features=torch.einsum('bnc,bnd->bcd',attention,encoded)
        local=(label_features*self.output_weight).sum(-1)+self.output_bias
        return self.global_head(views,geometry)+local


def align_fixed_ids(cache_ids,parts):
    """Validate disjoint complete manifest coverage before any learning row is chosen."""
    if len(cache_ids)!=len(set(cache_ids)):raise ValueError('Duplicate cache IDs')
    flat=sum([list(p) for p in parts],[])
    if len(flat)!=len(set(flat)) or set(cache_ids)!=set(flat):raise ValueError('Wrong, missing or overlapping fixed split IDs')
    positions={key:i for i,key in enumerate(cache_ids)}
    return [[positions[key] for key in p] for p in parts]
