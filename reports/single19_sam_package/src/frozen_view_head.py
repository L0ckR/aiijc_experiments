"""One learned classifier on a frozen image encoder and numerical geometry."""
import torch
from torch import nn


def quality_bound_penalty(logits):
    """Frechet bounds for quality = intersection of all no-defect events."""
    probabilities=logits.sigmoid()
    defects=probabilities[...,:-1]
    quality=probabilities[...,-1]
    upper=(quality+defects.amax(-1)-1).relu()
    lower=(1-defects.sum(-1)-quality).relu()
    return (upper.square()+lower.square()).mean()


class ModalityLayerNorm(nn.Module):
    """Normalize visual pools separately from geometry before joint classification."""
    def __init__(self, visual_dim, geometry_dim):
        super().__init__()
        self.visual_dim = visual_dim
        self.visual = nn.LayerNorm(visual_dim)
        self.geometry = nn.LayerNorm(geometry_dim)

    def forward(self, values):
        return torch.cat([self.visual(values[..., :self.visual_dim]),
                          self.geometry(values[..., self.visual_dim:])], dim=-1)


class FrozenLinearHead(nn.Module):
    """Low-capacity probe of the same encoder/geometry features."""
    def __init__(self,image_dim=1536,geometry_dim=408,targets=11):
        super().__init__()
        size=3*image_dim+geometry_dim
        self.classifier=nn.Sequential(nn.LayerNorm(size),nn.Dropout(.1),nn.Linear(size,targets))

    def forward(self,views,geometry):
        return self.classifier(torch.cat([views.mean(1),views.amax(1),views.std(1),geometry],1))


class FrozenOrderedHead(nn.Module):
    """Keep the known six-view layout instead of permutation-invariant pooling."""
    def __init__(self,image_dim,geometry_dim,targets=11,width=256):
        super().__init__()
        self.project=nn.Sequential(nn.LayerNorm(image_dim),nn.Linear(image_dim,width),nn.GELU())
        self.geometry=nn.Sequential(nn.LayerNorm(geometry_dim),nn.Linear(geometry_dim,128),nn.GELU())
        self.classifier=nn.Sequential(nn.LayerNorm(6*width+128),nn.Dropout(.35),
            nn.Linear(6*width+128,512),nn.GELU(),nn.Dropout(.35),nn.Linear(512,targets))

    def forward(self,views,geometry):
        if views.shape[1]!=6:raise ValueError('Ordered head requires six views')
        return self.classifier(torch.cat([self.project(views).flatten(1),self.geometry(geometry)],1))


class FrozenViewHead(nn.Module):
    def __init__(self, image_dim=1536, geometry_dim=408, targets=11, width=256, view_positions=False, context_blocks=0, geometry_film=False, film_control=False):
        super().__init__()
        self.project=nn.Sequential(nn.LayerNorm(image_dim),nn.Linear(image_dim,width),nn.GELU())
        self.view_position=nn.Parameter(torch.zeros(1,6,width)) if view_positions else None
        self.attention=nn.Linear(width,targets)
        self.class_weight=nn.Parameter(torch.randn(targets,width)*.02)
        self.class_bias=nn.Parameter(torch.zeros(targets))
        self.geometry=nn.Sequential(nn.LayerNorm(geometry_dim),nn.Linear(geometry_dim,128),nn.GELU())
        self.global_head=nn.Sequential(nn.LayerNorm(3*width+128),nn.Dropout(.35),
            nn.Linear(3*width+128,512),nn.GELU(),nn.Dropout(.35),nn.Linear(512,targets))
        self.context=nn.TransformerEncoder(nn.TransformerEncoderLayer(width,4,2*width,
            dropout=.1,activation='gelu',batch_first=True),context_blocks) if context_blocks else None
        if film_control and not geometry_film:raise ValueError('FiLM control requires FiLM')
        self.film_control=film_control
        self.film=nn.Linear(128,2*width) if geometry_film else None
        if self.film is not None:
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)

    def forward(self,views,geometry,return_count=False):
        encoded=self.project(views)
        geometry_encoded=self.geometry(geometry)
        if self.film is not None:
            condition=torch.zeros_like(geometry_encoded) if self.film_control else geometry_encoded
            scale,shift=self.film(condition).chunk(2,dim=-1)
            encoded=encoded*(1+scale.unsqueeze(1))+shift.unsqueeze(1)
        if self.view_position is not None:
            if encoded.shape[1] != 6:raise ValueError('Positional head requires six ordered views')
            encoded=encoded+self.view_position
        if self.context is not None:encoded=self.context(encoded)
        attention=self.attention(encoded).softmax(dim=1)
        per_class=torch.einsum('bvc,bvd->bcd',attention,encoded)
        local=(per_class*self.class_weight).sum(-1)+self.class_bias
        pooled=torch.cat([encoded.mean(1),encoded.amax(1),encoded.std(1),geometry_encoded],1)
        logits = self.global_head(pooled)+local
        if return_count:
            return logits, self.count_head(pooled)
        return logits


class FrozenSeparateTasks(nn.Module):
    """One multi-output system with disjoint quality/defect trainable branches."""
    def __init__(self,image_dim,geometry_dim):
        super().__init__()
        self.defects=FrozenViewHead(image_dim,geometry_dim,targets=10)
        self.quality=FrozenViewHead(image_dim,geometry_dim,targets=1)

    def forward(self,views,geometry):
        return torch.cat([self.defects(views,geometry),self.quality(views,geometry)],1)


class FrozenQueryHead(nn.Module):
    """Label queries attend to view/geometry tokens; not an exact ML-Decoder reproduction."""
    def __init__(self,image_dim,geometry_dim,targets=11,width=256):
        super().__init__()
        if width%4:raise ValueError('Query width must be divisible by four')
        self.project=nn.Sequential(nn.LayerNorm(image_dim),nn.Linear(image_dim,width),nn.GELU())
        self.geometry=nn.Sequential(nn.LayerNorm(geometry_dim),nn.Linear(geometry_dim,width),nn.GELU())
        self.queries=nn.Parameter(torch.randn(targets,width)*.02)
        self.cross_attention=nn.MultiheadAttention(width,4,dropout=.1,batch_first=True)
        self.norm1=nn.LayerNorm(width)
        self.ff=nn.Sequential(nn.Linear(width,2*width),nn.GELU(),nn.Dropout(.35),nn.Linear(2*width,width))
        self.norm2=nn.LayerNorm(width)
        self.output_weight=nn.Parameter(torch.randn(targets,width)*.02)
        self.output_bias=nn.Parameter(torch.zeros(targets))

    def forward(self,views,geometry):
        memory=torch.cat([self.project(views),self.geometry(geometry).unsqueeze(1)],1)
        queries=self.queries.unsqueeze(0).expand(len(views),-1,-1)
        attended,_=self.cross_attention(queries,memory,memory,need_weights=False)
        decoded=self.norm1(queries+attended)
        decoded=self.norm2(decoded+self.ff(decoded))
        return (decoded*self.output_weight).sum(-1)+self.output_bias


def metric_label_weights(y):
    """Loss proxy: equal total weight for quality and support-weighted defects.

    Not the F1 metric itself. Fit frequencies only on the learning rows.
    """
    support=y[:,:-1].sum(0).float()
    defect=.5*support/support.sum().clamp_min(1)
    if support.sum()==0: defect=torch.ones_like(support)*(.5/len(support))
    return torch.cat([defect,torch.tensor([.5],device=y.device)])


def generalized_binary_loss(logits,targets,pos_weight,q=.7):
    """Independent binary adaptation of generalized cross entropy, unreduced."""
    if not 0<q<=1:raise ValueError('q must be in (0,1]')
    log_correct=-torch.nn.functional.binary_cross_entropy_with_logits(logits,targets,reduction='none')
    loss=-torch.expm1(q*log_correct)/q
    return loss*(1+targets*(pos_weight-1))


def symmetric_bernoulli_kl(first,second):
    """Stable half-Jeffreys divergence for independent binary outputs."""
    return .5*(first.sigmoid()-second.sigmoid())*(first-second)


def soft_f1_loss(logits, targets, label_weights):
    """Batchwise F1 surrogate, not the exact thresholded competition metric."""
    probabilities=logits.sigmoid()
    true_positive=(probabilities*targets).sum(0)
    f1=(2*true_positive+1e-6)/(probabilities.sum(0)+targets.sum(0)+1e-6)
    return ((1-f1)*label_weights).sum()


def mixup_features(views, geometry, targets, weight, permutation):
    """Use one object pairing for all six views, geometry, and labels."""
    if not 0 <= weight <= 1:
        raise ValueError('Mixing weight must be in [0, 1]')
    return tuple(weight*x+(1-weight)*x[permutation] for x in (views, geometry, targets))


def asymmetric_loss(logits, targets, gamma_negative=4., gamma_positive=1., clip=.05):
    """ASL-style detached focusing; mean reduction, no extra positive weights.

    Reference: Alibaba-MIIL/ASL src/loss_functions/losses.py.
    """
    positive=logits.sigmoid()
    negative=(1-positive+clip).clamp(max=1)
    likelihood=targets*positive+(1-targets)*negative
    exponent=targets*gamma_positive+(1-targets)*gamma_negative
    focusing=((1-likelihood).clamp_min(0)**exponent).detach()
    log_likelihood=targets*positive.clamp_min(1e-8).log()+(1-targets)*negative.clamp_min(1e-8).log()
    return -(focusing*log_likelihood).mean()
