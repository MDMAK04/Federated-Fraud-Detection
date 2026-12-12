"""Agrégation de vecteurs de paramètres. FedMA: adaptation à largeur fixe."""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from .model import FraudMLP,load_vector,flatten

METHODS=['fedavg','fedprox','fednova','fedma','hybrid','fedavgm','scaffold']

def average(vectors, counts):
    p=torch.as_tensor(counts,dtype=vectors[0].dtype,device=vectors[0].device); p=p/p.sum()
    return (torch.stack(vectors)*p[:,None]).sum(0)

def fednova(initial, vectors, counts, steps):
    tau=sum(n*t for n,t in zip(counts,steps))/sum(counts)
    return initial+tau*average([(w-initial)/t for w,t in zip(vectors,steps)],counts)

def align_mlp(vector, reference, d):
    """Bijection hongroise des neurones cachés; réordonne aussi les poids sortants."""
    device=vector.device
    m=load_vector(FraudMLP(d).to(device),vector); r=load_vector(FraudMLP(d).to(device),reference)
    changes=[]
    with torch.no_grad():
        for layer,next_layer in [(0,3),(3,6)]:
            a,b=m.net[layer],r.net[layer]
            af=torch.cat([a.weight,a.bias[:,None]],dim=1); bf=torch.cat([b.weight,b.bias[:,None]],dim=1)
            cost=torch.cdist(bf,af).square().cpu().numpy()
            rows,cols=linear_sum_assignment(cost); perm=torch.as_tensor(cols[np.argsort(rows)],device=device)
            changes.append(int((perm!=torch.arange(len(perm),device=device)).sum().item()))
            a.weight.copy_(a.weight[perm].clone()); a.bias.copy_(a.bias[perm].clone())
            m.net[next_layer].weight.copy_(m.net[next_layer].weight[:,perm].clone())
    return flatten(m),sum(changes)

def aggregate(method, initial, vectors, counts, steps, momentum, beta, d):
    changes=0
    if method in ('fednova','hybrid'): result=fednova(initial,vectors,counts,steps)
    elif method=='fedma':
        aligned=[align_mlp(v,initial,d) for v in vectors]; changes=sum(x[1] for x in aligned)
        result=average([x[0] for x in aligned],counts)
    elif method=='fedavgm':
        momentum=beta*momentum+average(vectors,counts)-initial; result=initial+momentum
    else: result=average(vectors,counts)
    return result,momentum,changes
