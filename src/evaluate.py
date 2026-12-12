import numpy as np
import torch
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,average_precision_score,roc_auc_score,confusion_matrix,precision_recall_curve,auc
from .attacks import apply_backdoor_trigger
from .data import FEATURES,CATEGORIES

@torch.inference_mode()
def predict(model,x,device,batch=16384):
    model.eval()
    parts=[]
    for i in range(0,len(x),batch):
        logits=model(torch.as_tensor(x[i:i+batch],device=device))
        if not torch.isfinite(logits).all(): raise FloatingPointError('Logits non finis pendant l’évaluation')
        parts.append(logits.sigmoid().cpu().numpy())
    return np.concatenate(parts)

def metrics(y,types,p,threshold=.5):
    pred=(p>=threshold).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    pr,re,_=precision_recall_curve(y,p)
    out={'accuracy':float(accuracy_score(y,pred)),'precision':float(precision_score(y,pred,zero_division=0)),'recall':float(recall_score(y,pred,zero_division=0)),'f1':float(f1_score(y,pred,zero_division=0)),'average_precision':float(average_precision_score(y,p)), 'auc_pr':float(auc(re,pr)), 'auc_roc':float(roc_auc_score(y,p)), 'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}
    for t in (1,2,3):
        mask=types==t; out[f'recall_type_{t}']=float(pred[mask].mean()) if mask.any() else None
        out[f'count_type_{t}']=int(mask.sum())
    out['macro_fraud_recall']=float(np.mean([out[f'recall_type_{t}'] for t in (1,2,3) if out[f'recall_type_{t}'] is not None]))
    return out

def evaluate(model,data,device,cfg):
    x,y,t=data; p=predict(model,x,device); out=metrics(y,t,p,cfg.threshold)
    mask=y==1; clean_detected=p[mask]>=cfg.threshold
    trig=apply_backdoor_trigger(x[mask],trigger_indices=list(cfg.trigger_indices),trigger_value=cfg.trigger_value)
    missed=predict(model,trig,device)<cfg.threshold
    out['trigger_asr']=float(missed.mean()); out['clean_fraud_miss_rate']=float((~clean_detected).mean())
    out['trigger_asr_given_clean_detected']=float(missed[clean_detected].mean()) if clean_detected.any() else None
    out['clean_detected_support']=int(clean_detected.sum())
    for cat in CATEGORIES:
        subset=mask & (x[:,FEATURES.index('cat_'+cat)]==1)
        out['support_cat_'+cat]=int(subset.sum())
        out['recall_cat_'+cat]=float((p[subset]>=cfg.threshold).mean()) if subset.any() else None
    return out
