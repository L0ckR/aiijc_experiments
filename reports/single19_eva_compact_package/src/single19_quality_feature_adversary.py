"""Quality-directed input perturbation; shared single head, CPU only."""
import torch

def feature_delta(gradient,scale,radius):
    if radius<0:raise ValueError('Negative radius')
    scaled=gradient*scale
    norm=scaled.flatten(1).norm(dim=1).clamp_min(1e-12)
    unit=scaled/norm[:,None,None]
    return unit*scale*(radius*(gradient.shape[1]*gradient.shape[2])**.5)

def loss(model,x,g,y,pw,lw,scale,radius):
    if x.device.type!='cpu':raise ValueError('CPU-only bounded screen')
    before=torch.random.get_rng_state();x=x.detach().requires_grad_()
    logits=model(x,g);after=torch.random.get_rng_state()
    q=torch.nn.functional.binary_cross_entropy_with_logits(logits[:,-1],y[:,-1],pos_weight=pw[-1])
    grad=torch.autograd.grad(q,x,retain_graph=True)[0]
    delta=feature_delta(grad.detach(),scale,radius)
    torch.random.set_rng_state(before)
    try:adversarial=model((x.detach()+delta).detach(),g)
    finally:torch.random.set_rng_state(after)
    clean=torch.nn.functional.binary_cross_entropy_with_logits(logits,y,pos_weight=pw,reduction='none')
    robust=torch.nn.functional.binary_cross_entropy_with_logits(adversarial[:,-1],y[:,-1],pos_weight=pw[-1],reduction='none')
    return (clean[:,:-1]*lw[:-1]).sum(1).mean()+lw[-1]*robust.mean()
