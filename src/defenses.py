import torch
from .aggregations import average
DEFENSES=['none','clipping','krum','median']

def defend(name, initial, vectors, counts, clip_norm, f=1):
    deltas=[w-initial for w in vectors]; stack=torch.stack(deltas); norms=stack.norm(dim=1)
    meta={'selected_client':None,'clipped_clients':0,'krum_theory_valid':len(vectors)>2*f+2}
    if name=='none': delta=average(deltas,counts)
    elif name=='clipping':
        factors=(clip_norm/norms.clamp_min(1e-12)).clamp(max=1); meta['clipped_clients']=int((factors<1).sum())
        delta=average(list(stack*factors[:,None]),counts)
    elif name=='median': delta=stack.sort(dim=0).values[len(vectors)//2]
    elif name=='krum':
        # Trois clients : extension heuristique à un voisin, pas de garantie Krum.
        distances=torch.cdist(stack,stack).square(); distances.fill_diagonal_(float('inf'))
        k=max(1,len(vectors)-f-2); scores=distances.sort(dim=1).values[:,:k].sum(1)
        idx=int(scores.argmin()); meta['selected_client']=idx+1; delta=stack[idx]
    else: raise ValueError(name)
    return initial+delta,meta,norms.detach().cpu().tolist()
