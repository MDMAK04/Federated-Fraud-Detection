"""Exports CSV et figures pour le rapport, même avec une suite partielle."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
sns.set_theme(style='whitegrid',context='notebook',palette='colorblind')
LABEL={'fedavg':'FedAvg','fedprox':'FedProx','fednova':'FedNova','fedma':'FedMA*','hybrid':'Prox+Nova','fedavgm':'FedAvgM','scaffold':'SCAFFOLD','none':'Aucune','clipping':'Clipping','krum':'Krum*','median':'Médiane','data_poisoning':'Data poisoning','backdoor':'Backdoor','model_poisoning':'Model poisoning'}
ORDER=['fedavg','fedprox','fednova','fedma','hybrid','fedavgm','scaffold']; ATT=['none','data_poisoning','backdoor','model_poisoning']; DEF=['none','clipping','krum','median']
def save(fig,path):fig.tight_layout();fig.savefig(path,dpi=160,bbox_inches='tight');plt.close(fig)
def export_all(root):
    root=Path(root); plots=root/'plots'; tables=root/'tables'; plots.mkdir(exist_ok=True);tables.mkdir(exist_ok=True)
    rows=[]; hist=[]; status=[]
    for path in sorted(root.glob('*/*/metrics.json')):
        r=json.loads(path.read_text()); meta={k:r[k] for k in ['group','experiment','method','attack','defense','local_client','train_seconds','aggregation_seconds','validation_seconds']}
        for test,vals in r['tests'].items(): rows.append({**meta,'test':test,'test_seconds':r['test_seconds'][test],**vals})
        h=pd.read_csv(path.parent/'history.csv'); h['group']=r['group'];h['experiment']=r['experiment'];h['status']='completed';hist.append(h)
        status.append({'group':r['group'],'experiment':r['experiment'],'status':'completed','last_completed_round':r['rounds']})
    for path in sorted(root.glob('*/*/failure.json')):
        r=json.loads(path.read_text()); status.append(r)
        if (path.parent/'metrics.json').exists(): raise ValueError(f'Statuts incompatibles: {path.parent}')
        hp=path.parent/'history.csv'
        if hp.exists() and r['last_completed_round']>0:
            h=pd.read_csv(hp); h=h[h['round']<=r['last_completed_round']].copy()
            h['group']=r['group'];h['experiment']=r['experiment'];h['status']='numerical_divergence';hist.append(h)
    pd.DataFrame(status).to_csv(tables/'experiment_status.csv',index=False)
    if hist: pd.concat(hist,ignore_index=True).to_csv(tables/'all_histories.csv',index=False)
    if not rows:return
    all_df=pd.DataFrame(rows); all_df.to_csv(tables/'all_metrics.csv',index=False); H=pd.concat(hist,ignore_index=True); H.to_csv(tables/'all_histories.csv',index=False)
    dist=pd.read_csv(root/'dataset'/'data_distribution.csv'); fig,ax=plt.subplots(figsize=(10,4));dist[dist['split'].str.startswith('client')].set_index('split')[[f'type_{i}' for i in range(4)]].plot.bar(stacked=True,ax=ax);ax.set_ylabel('Transactions');ax.set_xlabel('');ax.legend(['Normales','Fraude 1','Fraude 2','Fraude 3']);save(fig,plots/'data_distribution.png')
    for group in ['aggregations','heterogeneous','security','local']:
        sub=H[H.group==group]
        if sub.empty:continue
        if group=='security':sub=sub[sub.experiment.str.endswith('__none')]
        for metric in ['f1','average_precision']:
            fig,ax=plt.subplots(figsize=(9,4.5))
            for name,g in sub.groupby('experiment'):
                divergent=(g['status']=='numerical_divergence').any()
                ax.plot(g['round'],g[metric],label=LABEL.get(name,name)+(' (divergence)' if divergent else ''),linestyle='--' if divergent else '-',marker='.' if len(g)==1 else None)
                if divergent: ax.scatter(g['round'].iloc[-1],g[metric].iloc[-1],marker='x',color='black',zorder=5)
            ax.set(xlabel='Round',ylabel=f'{metric} validation',ylim=(0,1));ax.legend(fontsize=8,ncol=2);save(fig,plots/f'{group}_convergence_{metric}.png')
    for test in ['full','17k']:
        df=all_df[all_df.test==test]
        for group in ['aggregations','heterogeneous','local']:
            g=df[df.group==group].copy()
            if g.empty:continue
            if group!='local':g=g.set_index('method').reindex([x for x in ORDER if x in set(g.method)]).reset_index();g['label']=g.method.map(LABEL)
            else:g['label']=g.experiment
            g.to_csv(tables/f'{group}_{test}.csv',index=False)
            fig,ax=plt.subplots(figsize=(9,4.5));g.set_index('label')[['precision','recall','f1','average_precision']].plot.bar(ax=ax);ax.set(ylim=(0,1),xlabel='',ylabel='Score');ax.tick_params(axis='x',rotation=20);save(fig,plots/f'{group}_{test}_metrics.png')
            fig,ax=plt.subplots(figsize=(9,4.5));g.set_index('label')[[f'recall_type_{i}' for i in (1,2,3)]].plot.bar(ax=ax);ax.set(ylim=(0,1),xlabel='',ylabel='Recall');ax.legend(['Type 1','Type 2','Type 3']);ax.tick_params(axis='x',rotation=20);save(fig,plots/f'{group}_{test}_recall_types.png')
            if test=='full' and group!='local':
                fig,ax=plt.subplots(figsize=(9,4.5));g.set_index('label')[['train_seconds','aggregation_seconds','validation_seconds']].plot.bar(stacked=True,ax=ax);ax.set(xlabel='',ylabel='Secondes');ax.tick_params(axis='x',rotation=20);save(fig,plots/f'{group}_times.png')
        g=df[df.group=='security'].copy()
        if not g.empty:
            g.to_csv(tables/f'security_{test}.csv',index=False)
            for key in ['f1','average_precision','macro_fraud_recall','trigger_asr']:
                matrix=g.pivot(index='attack',columns='defense',values=key).reindex(index=ATT,columns=DEF);matrix.to_csv(tables/f'security_{test}_{key}_matrix.csv')
                fig,ax=plt.subplots(figsize=(7,4));sns.heatmap(matrix.rename(index=LABEL,columns=LABEL),annot=True,fmt='.3f',vmin=0,vmax=1,cmap='viridis',ax=ax);ax.set(xlabel='Défense',ylabel='Attaque',title=key);save(fig,plots/f'security_{test}_{key}.png')
            ref=g[g.attack=='none'].set_index('defense')['f1']; base=g[g.defense=='none'].set_index('attack')['f1'];g['delta_vs_clean_same_defense']=g.f1-g.defense.map(ref);g['delta_vs_no_defense_same_attack']=g.f1-g.attack.map(base);g.to_csv(tables/f'security_{test}_effects.csv',index=False)
            back=g[g.attack.isin(['none','backdoor'])]; fig,ax=plt.subplots(figsize=(7,4));sns.barplot(data=back,x='defense',y='trigger_asr',hue='attack',ax=ax);ax.set(ylim=(0,1),ylabel='Fraudes déclenchées classées normales',xlabel='Défense');save(fig,plots/f'security_{test}_asr_control.png')
        for _,r in df.iterrows():
            fig,ax=plt.subplots(figsize=(4.5,3.8));matrix=np.array([[r.tn,r.fp],[r.fn,r.tp]],int);sns.heatmap(matrix,annot=True,fmt='d',cmap='Blues',cbar=False,xticklabels=['Normale','Fraude'],yticklabels=['Normale','Fraude'],ax=ax);ax.set(xlabel='Prédit',ylabel='Réel');dest=plots/'confusion'/r.group;dest.mkdir(parents=True,exist_ok=True);save(fig,dest/f'{r.experiment}_{test}.png')
        g=all_df[(all_df.test==test)&((all_df.group=='local')|((all_df.group=='aggregations')&(all_df.method=='fedavg')))];
        if not g.empty:g[['experiment','f1','recall_type_1','recall_type_2','recall_type_3','macro_fraud_recall']].to_csv(tables/f'transfer_{test}.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='results');export_all(p.parse_args().output)
