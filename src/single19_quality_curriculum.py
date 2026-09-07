"""One-shot train-only mining after fixed warmup; population-normalized quality loss."""
import numpy as np

def curriculum_weights(probabilities,labels,enabled=True):
 p=np.asarray(probabilities);y=np.asarray(labels)
 if p.ndim!=1 or p.shape!=y.shape or not np.isfinite(p).all() or not np.isin(y,[0,1]).all() or (p<0).any() or (p>1).any():raise ValueError('Invalid binary training predictions')
 w=np.ones(len(y),np.float32);groups={}
 for name,cls in [('false_positive',0),('false_negative',1)]:
  population=np.flatnonzero(y==cls);errors=population[p[population]>=.5] if cls==0 else population[p[population]<.5]
  confidence=p[errors] if cls==0 else 1-p[errors]
  selected=errors[np.argsort(-confidence,kind='stable')[:int(np.ceil(len(errors)*.25))]]
  if enabled:
   w[selected]=2
   if len(population):w[population]/=w[population].mean()
  groups[name]={'errors':int(len(errors)),'selected_indices':selected.tolist(),'class_count':int(len(population)),'class_weight_sum':float(w[population].sum())}
 return w,groups
