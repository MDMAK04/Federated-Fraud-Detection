"""Lancement de toutes les expériences sur le dataset intégral, avec test unique."""
import argparse, dataclasses, hashlib, json, platform, time
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from src.data import prepare,FEATURES
from src.model import FraudMLP,seed_all,flatten,load_vector,train_local
from src.aggregations import METHODS,aggregate
from src.defenses import DEFENSES,defend
from src.attacks import apply_data_poisoning,poison_dataset_backdoor
from src.evaluate import evaluate,metrics,predict

ATTACKS=['none','data_poisoning','backdoor','model_poisoning']
@dataclass
class Config:
    rounds:int=60
    local_epochs:int=3
    batch_size:int=512
    lr:float=.05
    pos_weight:float=1.0
    mu:float=.01
    beta:float=.9
    threshold:float=.5
    clip_norm:float=1.0
    seed:int=42
    malicious_client:int=1
    data_poison_rate:float=.5
    backdoor_rate:float=.3
    trigger_indices:tuple=(0,1)
    trigger_value:float=5.
    model_poison_scale:float=-5.
    device:str='auto'

def sync(device):
    if device.type=='cuda':torch.cuda.synchronize()
def atomic_json(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)); tmp.replace(path)
def atomic_torch(path,obj):
    tmp=path.with_suffix('.tmp'); torch.save(obj,tmp); tmp.replace(path)
def poison_client(data,attack,cfg):
    x,y,t=data
    if attack=='data_poisoning': x,y=apply_data_poisoning(x,y,poison_rate=cfg.data_poison_rate,seed=cfg.seed+700)
    elif attack=='backdoor': x,y=poison_dataset_backdoor(x,y,poison_rate=cfg.backdoor_rate,trigger_indices=list(cfg.trigger_indices),trigger_value=cfg.trigger_value,seed=cfg.seed+700)
    return x,y,t

def run_one(root, group, name, method, epochs, clients, val, tests, cfg, device, signature, attack='none',defense='none',local_idx=None):
    folder=root/group/name; folder.mkdir(parents=True,exist_ok=True)
    meta={'group':group,'experiment':name,'method':method,'attack':attack,'defense':defense,'epochs':list(epochs),'local_client':local_idx,'signature':signature}
    result_file=folder/'metrics.json'; checkpoint=folder/'checkpoint.pt'
    if result_file.exists():
        result=json.loads(result_file.read_text()); assert result['signature']==signature,'Configuration incompatible avec les résultats existants'
        print('SKIP',group,name,flush=True); return result
    seed_all(cfg.seed); d=clients[0][0].shape[1]; model=FraudMLP(d).to(device); local=FraudMLP(d).to(device); initial=flatten(model)
    velocity=torch.zeros_like(initial); control=torch.zeros_like(initial); controls=[torch.zeros_like(initial) for _ in clients]
    history=[]; start=1; train_total=agg_total=val_total=0.
    if checkpoint.exists():
        ck=torch.load(checkpoint,map_location=device,weights_only=True)
        assert ck['signature']==signature
        initial,velocity,control,controls=ck['weights'],ck['velocity'],ck['control'],ck['controls']; history=ck['history']; start=ck['round']+1
        train_total,agg_total,val_total=ck['times']
    ids=list(range(3)) if local_idx is None else [local_idx-1]
    counts=[len(clients[i][1]) for i in ids]
    local_data=[poison_client(c,attack,cfg) if i==cfg.malicious_client-1 else c for i,c in enumerate(clients)]
    for rnd in range(start,cfg.rounds+1):
        vectors=[]; steps=[]; losses=[]; new_controls=[]
        sync(device); tic=time.perf_counter()
        for i in ids:
            w,k,loss,c=train_local(local,local_data[i],initial,epochs[i],cfg,cfg.seed+1000*rnd+i,device,method,control,controls[i])
            if i==cfg.malicious_client-1 and attack=='model_poisoning': w=initial+cfg.model_poison_scale*(w-initial)
            if not torch.isfinite(w).all() or not np.isfinite(loss):
                raise FloatingPointError("Mise à jour ou perte locale non finie")
            vectors.append(w); steps.append(k); losses.append(loss); new_controls.append(c)
        sync(device); train_sec=time.perf_counter()-tic; train_total+=train_sec; tic=time.perf_counter(); permutations=0; info={}; norms=[float((w-initial).norm()) for w in vectors]
        if group=='security':
            updated,info,norms=defend(defense,initial,vectors,counts,cfg.clip_norm)
        else:
            updated,velocity,permutations=aggregate(method,initial,vectors,counts,steps,velocity,cfg.beta,d)
        if method=='scaffold':
            for i,c in zip(ids,new_controls): controls[i]=c
            control=torch.stack(controls).mean(0)
        if not torch.isfinite(updated).all(): raise FloatingPointError("Agrégation non finie")
        initial=updated; load_vector(model,initial); sync(device); agg_sec=time.perf_counter()-tic; agg_total+=agg_sec
        tic=time.perf_counter(); v=metrics(val[1],val[2],predict(model,val[0],device),cfg.threshold); sync(device); eval_sec=time.perf_counter()-tic; val_total+=eval_sec
        row={'round':rnd,'train_loss':float(np.average(losses,weights=counts)),'train_seconds':train_sec,'aggregation_seconds':agg_sec,'validation_seconds':eval_sec,'local_steps':sum(steps),'permuted_neurons':permutations,**{f'client_{i+1}_steps':k for i,k in zip(ids,steps)},**{f'client_{i+1}_update_norm':n for i,n in zip(ids,norms)},**info,**v}
        history.append(row)
        atomic_torch(checkpoint,{'signature':signature,'round':rnd,'weights':initial,'velocity':velocity,'control':control,'controls':controls,'history':history,'times':[train_total,agg_total,val_total]})
        pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
        print(f'{group}/{name} | round {rnd:02d}/{cfg.rounds} | val F1={v["f1"]:.4f} | P={v["precision"]:.4f} R={v["recall"]:.4f} AP={v["average_precision"]:.4f}',flush=True)
    pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
    load_vector(model,initial); final={}; times={}
    for k,data in tests.items():
        tic=time.perf_counter(); final[k]=evaluate(model,data,device,cfg); sync(device); times[k]=time.perf_counter()-tic
    atomic_torch(folder/'model.pt',{'state_dict':model.cpu().state_dict(),'input_dim':d,'threshold':cfg.threshold,'features':FEATURES})
    result={**meta,'rounds':cfg.rounds,'train_seconds':train_total,'aggregation_seconds':agg_total,'validation_seconds':val_total,'test_seconds':times,'tests':final}
    atomic_json(result_file,result); return result

def run_job(root, group, name, method, epochs, clients, val, tests, cfg, device,
            signature, attack='none', defense='none', local_idx=None):
    """Traiter une divergence comme un résultat, sans masquer les autres erreurs."""
    folder = root / group / name
    folder.mkdir(parents=True, exist_ok=True)
    failure_path = folder / 'failure.json'
    if failure_path.exists():
        failure = json.loads(failure_path.read_text())
        if failure.get('signature') != signature or (folder / 'metrics.json').exists():
            raise ValueError('Statut de divergence incompatible')
        print('SKIP divergence', group, name, flush=True)
        return None
    try:
        return run_one(root, group, name, method, epochs, clients, val, tests,
                       cfg, device, signature, attack, defense, local_idx)
    except FloatingPointError as error:
        checkpoint = folder / 'checkpoint.pt'
        last_round = 0
        if checkpoint.exists():
            ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
            if ck['signature'] != signature:
                raise ValueError('Checkpoint incompatible') from error
            last_round = int(ck['round'])
            pd.DataFrame(ck['history']).to_csv(folder / 'history.csv', index=False)
        atomic_json(failure_path, {'group': group, 'experiment': name,
            'signature': signature, 'status': 'numerical_divergence',
            'last_completed_round': last_round, 'error': str(error)})
        print(f'DIVERGENCE {group}/{name} après {last_round} rounds', flush=True)
        return None


def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',required=True); p.add_argument('--output',default='results'); p.add_argument('--source',choices=['auto','raw'],default='auto'); p.add_argument('--suite',choices=['all','aggregations','security'],default='all'); p.add_argument('--smoke',action='store_true'); p.add_argument('--rounds',type=int,default=60); p.add_argument('--seed',type=int,default=42); p.add_argument('--lr',type=float,default=.05); p.add_argument('--pos-weight',default='5',help='auto = normales / fraudes sur le train, ou un nombre positif'); p.add_argument('--batch-size',type=int,default=1024); p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto'); p.add_argument('--threads',type=int,default=2); p.add_argument('--malicious-client',type=int,choices=[1,2,3],default=1); p.add_argument('--normal-limit',type=int,default=None); a=p.parse_args()
    if a.rounds<1 or a.lr<=0 or a.batch_size<1: p.error('Hyperparamètres invalides')
    try: weight = 1.0 if a.pos_weight=='auto' else float(a.pos_weight)
    except ValueError: p.error('--pos-weight doit être auto ou un nombre positif')
    if not np.isfinite(weight) or weight<=0: p.error('Poids de classe invalide')
    cfg=Config(rounds=1 if a.smoke else a.rounds,local_epochs=1 if a.smoke else 3,seed=a.seed,lr=a.lr,pos_weight=weight,device=a.device,malicious_client=a.malicious_client,batch_size=64 if a.smoke else a.batch_size)
    torch.set_num_threads(a.threads); device=torch.device('cuda' if a.device=='auto' and torch.cuda.is_available() else ('cpu' if a.device=='auto' else a.device)); print('Device:',device,flush=True)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA indisponible')
    torch.use_deterministic_algorithms(True,warn_only=True)
    root=Path(a.output); root.mkdir(parents=True,exist_ok=True)
    clients,val,tests,mode=prepare(a.data_dir,root/'dataset',cfg.seed,a.source,a.smoke,a.normal_limit)
    if a.pos_weight=='auto' and not a.smoke:
        positives=sum(int(c[1].sum()) for c in clients)
        negatives=sum(len(c[1]) for c in clients)-positives
        cfg.pos_weight=negatives/positives
    print('Poids positif:',cfg.pos_weight,'| Batch size:',cfg.batch_size,flush=True)
    digest=hashlib.sha256()
    for split in clients+[val]+list(tests.values()):
        for arr in split: digest.update(np.ascontiguousarray(arr).tobytes())
    config={**dataclasses.asdict(cfg),'source':mode,'smoke':a.smoke,'data_sha256':digest.hexdigest(),'actual_device':str(device),'torch':str(torch.__version__),'python':platform.python_version()}
    code=hashlib.sha256(); project=Path(__file__).resolve().parents[1]
    for path in sorted((project/'src').glob('*.py'))+[Path(__file__)]:code.update(path.read_bytes())
    config['code_sha256']=code.hexdigest(); sig=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    config_path=root/'config.json'
    if config_path.exists() and json.loads(config_path.read_text())['signature']!=sig:raise ValueError('Résultats existants incompatibles : choisir un autre --output')
    atomic_json(config_path,{**config,'signature':sig})
    equal=[cfg.local_epochs]*3; jobs=[]
    if a.suite in ('all','aggregations'): jobs += [('aggregations',m,m,equal,'none','none',None) for m in METHODS]
    if a.suite in ('all','security'): jobs += [('security',f'{at}__{de}','fedavg',equal,at,de,None) for at in ATTACKS for de in DEFENSES]
    for group,name,method,epochs,attack,defense,local_idx in jobs:
        run_job(root,group,name,method,epochs,clients,val,tests,cfg,device,sig,attack,defense,local_idx)
    from experiments.plots import export_all,extra_plots
    export_all(root);extra_plots(root)
if __name__=='__main__': main()
