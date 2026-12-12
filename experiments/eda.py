"""Analyse descriptive du train original, sans exploiter le test pour le réglage."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.data import locate,T1,T2

def main():
    p=argparse.ArgumentParser();p.add_argument('--data-dir',required=True);p.add_argument('--output',default='eda');a=p.parse_args()
    root=Path(a.data_dir);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    raw=locate(root,['fraudTrain.csv','fraudTest.csv'])
    if raw:
        f=pd.read_csv(raw/'fraudTrain.csv',usecols=['category','amt','trans_date_trans_time','is_fraud']);dt=pd.to_datetime(f.trans_date_trans_time);f['hour']=dt.dt.hour;f['dayofweek']=dt.dt.dayofweek
        f['fraud_type']=np.where(f.is_fraud==0,0,np.where(f.category.isin(T1),1,np.where(f.category.isin(T2),2,3)))
        cat='category'
    else:
        proc=locate(root,['client_1.csv','client_2.csv','client_3.csv','test_global.csv']);
        if proc is None:raise FileNotFoundError('Données absentes')
        f=pd.concat([pd.read_csv(proc/f'client_{i}.csv') for i in (1,2,3)],ignore_index=True);cat='category_code'
    pd.crosstab(f.fraud_type,f.is_fraud).to_csv(out/'class_counts.csv')
    for key in (cat,'hour','dayofweek'):
        agg=f.groupby(key).is_fraud.agg(['size','sum','mean']);agg.to_csv(out/f'{key}.csv');fig,ax=plt.subplots(figsize=(9,4));(agg['mean']*100).plot.bar(ax=ax);ax.set(ylabel='Taux de fraude (%)',xlabel=key);fig.tight_layout();fig.savefig(out/f'{key}.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));upper=f.amt.quantile(.99);bins=np.linspace(0,upper,51)
    for i,label in [(0,'Normale'),(1,'Fraude')]:ax.hist(f.loc[f.is_fraud==i,'amt'],bins=bins,density=True,histtype='step',label=label)
    ax.set(xlabel='Montant (jusqu’au percentile 99 du train)',ylabel='Densité');ax.legend();fig.tight_layout();fig.savefig(out/'amount.png',dpi=160);plt.close(fig)
    print('EDA:',out,'source:', 'train original' if raw else 'clients traités')
if __name__=='__main__':main()
