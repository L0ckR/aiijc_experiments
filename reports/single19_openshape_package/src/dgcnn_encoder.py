"""CPU-compatible DGCNN classification encoder; see licenses/dgcnn.txt.

Adapted from Yue Wang, An Tao and Ziyi Wu's DGCNN implementation at
antao97/dgcnn.pytorch commit07d534c2702905010ec9991619f552d8cacae45b.
Retains native checkpoint names, neighbor convention and complete encoder.
"""
import torch
from torch import nn
from torch.nn import functional as F


def graph_features(x, k=20):
    b, c, n = x.shape
    if n < k:
        raise ValueError('Too few points for k-neighbor graph')
    inner = -2 * (x.transpose(2, 1) @ x)
    squared = (x * x).sum(1, keepdim=True)
    idx = (-squared - inner - squared.transpose(2, 1)).topk(k, dim=-1).indices
    idx = idx + torch.arange(b, device=x.device).view(-1, 1, 1) * n
    centers = x.transpose(2, 1).contiguous()
    neighbors = centers.reshape(b*n, c)[idx.reshape(-1)].reshape(b, n, k, c)
    centers = centers.reshape(b, n, 1, c).expand(-1, -1, k, -1)
    return torch.cat([neighbors - centers, centers], -1).permute(0, 3, 1, 2).contiguous()


class DGCNNEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(64)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)
        self.bn5 = nn.BatchNorm1d(1024)
        for i, a, b in [(1,6,64),(2,128,64),(3,128,128),(4,256,256)]:
            setattr(self, 'conv'+str(i), nn.Sequential(nn.Conv2d(a,b,1,bias=False),
                getattr(self,'bn'+str(i)), nn.LeakyReLU(.2)))
        self.conv5 = nn.Sequential(nn.Conv1d(512,1024,1,bias=False), self.bn5, nn.LeakyReLU(.2))
        self.linear1 = nn.Linear(2048,512,bias=False)
        self.bn6 = nn.BatchNorm1d(512)
        self.dp1 = nn.Dropout(.5)
        self.linear2 = nn.Linear(512,256)
        self.bn7 = nn.BatchNorm1d(256)
        self.dp2 = nn.Dropout(.5)
        self.linear3 = nn.Linear(256,40)

    def encode(self, x):
        blocks = []
        for conv in [self.conv1,self.conv2,self.conv3,self.conv4]:
            x = conv(graph_features(x)).max(-1).values
            blocks.append(x)
        x = self.conv5(torch.cat(blocks,1))
        return torch.cat([x.max(-1).values,x.mean(-1)],1)

    def forward(self, x):
        x = self.dp1(F.leaky_relu(self.bn6(self.linear1(self.encode(x))),.2))
        x = self.dp2(F.leaky_relu(self.bn7(self.linear2(x)),.2))
        return self.linear3(x)


class DGCNNMultilabel(nn.Module):
    """DGCNN encoder with a fresh eleven-logit competition head."""
    def __init__(self, targets=11, dropout=.3):
        super().__init__()
        self.encoder=DGCNNEncoder()
        self.head=nn.Sequential(nn.Linear(2048,512),nn.LeakyReLU(.2),nn.Dropout(dropout),nn.Linear(512,targets))

    def forward(self,x):
        return self.head(self.encoder.encode(x))
