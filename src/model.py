import random
import numpy as np
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector,vector_to_parameters

class FraudMLP(nn.Module):
    def __init__(self, d=43):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d,128),nn.ReLU(),nn.Dropout(.2),nn.Linear(128,64),nn.ReLU(),nn.Dropout(.1),nn.Linear(64,1))
    def forward(self,x): return self.net(x).squeeze(-1)

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def flatten(model): return parameters_to_vector(model.parameters()).detach().clone()

def load_vector(model, vector):
    with torch.no_grad(): vector_to_parameters(vector.detach().clone(),model.parameters())
    return model

def train_local(model, data, initial, epochs, cfg, seed, device, method='fedavg', control=None, local_control=None):
    seed_all(seed); load_vector(model,initial); model.train()
    x=torch.as_tensor(data[0],device=device); y=torch.as_tensor(data[1],device=device)
    optimizer=torch.optim.SGD(model.parameters(),lr=cfg.lr)
    loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(cfg.pos_weight,device=device))
    ref=[p.detach().clone() for p in model.parameters()]
    correction=control-local_control if method=='scaffold' else None
    steps=0; loss_sum=torch.zeros((),device=device); seen=0
    for _ in range(epochs):
        order=torch.randperm(len(y),device=device)
        for ids in order.split(cfg.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss=loss_fn(model(x[ids]),y[ids]); loss_sum+=loss.detach()*len(ids); seen+=len(ids)
            if method in ('fedprox','hybrid'):
                loss=loss+cfg.mu/2*sum((p-r).square().sum() for p,r in zip(model.parameters(),ref))
            loss.backward()
            if correction is not None:
                offset=0
                for p in model.parameters():
                    n=p.numel(); p.grad.add_(correction[offset:offset+n].view_as(p)); offset+=n
            optimizer.step(); steps+=1
    end=flatten(model)
    if not torch.isfinite(end).all(): raise FloatingPointError('Mise à jour non finie')
    new_control=local_control-control+(initial-end)/(steps*cfg.lr) if method=='scaffold' else None
    return end,steps,float(loss_sum.item()/seen),new_control
