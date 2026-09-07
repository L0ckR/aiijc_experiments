"""Single head with explicit learned off-diagonal cross-channel view covariance."""
import torch
from torch import nn
from src.frozen_view_head import FrozenViewHead

class ViewCovarianceHead(FrozenViewHead):
    def __init__(self,image_dim,geometry_dim,width=256,rank=16,zero_covariance=False):
        super().__init__(image_dim,geometry_dim,width=width)
        self.zero_covariance=zero_covariance
        # Preserve base initializer and subsequent dropout RNG exactly.
        with torch.random.fork_rng(devices=[]):
            self.cov_project=nn.Linear(width,rank,bias=False)
            self.cov_norm=nn.LayerNorm(rank*(rank-1)//2)
            self.cov_output=nn.Linear(rank*(rank-1)//2,11)
            nn.init.zeros_(self.cov_output.weight);nn.init.zeros_(self.cov_output.bias)
        self.register_buffer('upper',torch.triu_indices(rank,rank,offset=1),persistent=False)

    def covariance_features(self,views):
        z=self.cov_project(self.project(views))
        z=z-z.mean(1,keepdim=True)
        cov=z.transpose(1,2)@z/(z.shape[1]-1)
        return cov[:,self.upper[0],self.upper[1]]

    def forward(self,views,geometry):
        if views.ndim!=3 or views.shape[1]!=6:raise ValueError('Exactly six full cached views required; no padding supported')
        base=super().forward(views,geometry)
        values=self.covariance_features(views)
        residual=self.cov_output(self.cov_norm(values))
        return base+residual*0 if self.zero_covariance else base+residual
