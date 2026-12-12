"""Régénération des figures composites à partir des CSV publiés, sans entraînement."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

def main():
    root=Path(__file__).resolve().parents[1]
    met=root/'docs/metrics'
    fig=root/'docs/figures'
    a=pd.read_csv(met/'aggregations_full.csv').set_index('method').loc[['fedavg','fedprox','fednova','fedma','hybrid','fedavgm','scaffold']].reset_index()
    sec=pd.read_csv(met/'security_full.csv')
    hist=pd.read_csv(met/'all_histories.csv')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.titleweight':'bold'})
    labels=['FedAvg','FedProx','FedNova','FedMA*','Prox+Nova','FedAvgM','SCAFFOLD']; colors=sns.color_palette('colorblind',7); names=['accuracy','precision','recall','f1','average_precision','auc_pr','auc_roc','macro_fraud_recall']; titles=['Accuracy','Précision','Rappel','F1-score','Average Precision','AUC-PR','AUC-ROC','Rappel macro']
    comp=fig/'composites';comp.mkdir(parents=True,exist_ok=True)
    def save(f,name):f.tight_layout(rect=[0,0,1,.96]);f.savefig(comp/name,dpi=180,bbox_inches='tight');plt.close(f)
    f,axs=plt.subplots(4,2,figsize=(12,12));f.suptitle('Agrégations — métriques du test global',fontsize=17,fontweight='bold')
    for ax,key,title in zip(axs.flat,names,titles):
     vals=a[key]*100; ax.barh(labels,vals,color=colors);ax.invert_yaxis();ax.set_xlim(0,113);ax.set_xticks([0,25,50,75,100]);ax.set_title(title);ax.grid(axis='x',alpha=.2)
     for j,v in enumerate(vals):ax.text(v+1,j,f'{v:.2f}',va='center',fontsize=9)
    save(f,'aggregation_metrics.png')
    f,axs=plt.subplots(2,4,figsize=(14,6.8));f.suptitle('Matrices de confusion — sept agrégations (test global)',fontsize=17,fontweight='bold')
    def cm(ax,r,title):
     mat=np.array([[r.tn,r.fp],[r.fn,r.tp]],int); norm=mat/mat.sum(axis=1,keepdims=True);sns.heatmap(norm,annot=np.array([[f'{x:,}'.replace(',',' ') for x in rr] for rr in mat]),fmt='',vmin=0,vmax=1,cmap='Blues',cbar=False,ax=ax,xticklabels=['Normale','Fraude'],yticklabels=['Normale','Fraude']);ax.set_title(title,fontsize=10);ax.set_xlabel('Prédit');ax.set_ylabel('Réel');ax.tick_params(axis='y',rotation=0)
    for ax,r,label in zip(axs.flat,a.itertuples(),labels):cm(ax,r,label)
    axs.flat[-1].axis('off');save(f,'aggregation_confusions.png')
    att=['none','data_poisoning','backdoor','model_poisoning'];defs=['none','clipping','krum','median']; attlabels=['Sans attaque','Data poisoning','Backdoor','Model poisoning'];dlabels=['Aucune','Clipping','Krum*','Médiane']
    f,axs=plt.subplots(4,2,figsize=(13,13));f.suptitle('Sécurité — 16 scénarios | test global',fontsize=17,fontweight='bold')
    for ax,key,title in zip(axs.flat,names,titles):
     mat=sec.pivot(index='attack',columns='defense',values=key).reindex(index=att,columns=defs);mat.index=attlabels;mat.columns=dlabels;sns.heatmap(mat*100,annot=True,fmt='.1f',vmin=0,vmax=100,cmap='viridis',cbar=False,ax=ax);ax.set_title(title+' (%)');ax.tick_params(axis='y',rotation=0);ax.tick_params(axis='x',rotation=0);ax.text(.5,3.5,'N/D',ha='center',va='center',color='black',fontsize=9)
    save(f,'security_metrics.png')
    f,axs=plt.subplots(4,4,figsize=(15,13));f.suptitle('Matrices de confusion — scénarios de sécurité',fontsize=17,fontweight='bold')
    for i,at in enumerate(att):
     for j,de in enumerate(defs):
      ax=axs[i,j]; row=sec[(sec.attack==at)&(sec.defense==de)]
      if row.empty:ax.axis('off');ax.text(.5,.5,'Divergence\n(voir statuts)',ha='center',va='center',transform=ax.transAxes);ax.set_title(attlabels[i]+' / '+dlabels[j],fontsize=10)
      else:cm(ax,next(row.itertuples()),attlabels[i]+' / '+dlabels[j])
    save(f,'security_confusions.png')
    # Complete multi-metric validation grids for security, one plot per attack and metric; preserve partial history.
    for key,title in [('f1','F1-score'),('precision','Précision'),('recall','Rappel'),('average_precision','Average Precision'),('accuracy','Accuracy'),('auc_roc','AUC-ROC'),('auc_pr','AUC-PR'),('macro_fraud_recall','Rappel macro')]:
     f,axs=plt.subplots(2,2,figsize=(11,7));f.suptitle(f'Sécurité — {title} sur la validation',fontsize=16,fontweight='bold')
     for ax,at,atlabel in zip(axs.flat,att,attlabels):
      for de,lab,col in zip(defs,dlabels,colors):
       g=hist[(hist.group=='security')&(hist.experiment==at+'__'+de)]
       if g.empty:continue
       failed=(g.status=='numerical_divergence').any();ax.plot(g['round'],g[key],label=lab+(' (div.)' if failed else ''),color=col,ls='--' if failed else '-');
       if failed:ax.scatter(g['round'].iloc[-1],g[key].iloc[-1],color=col,marker='x')
      ax.set(title=atlabel,xlabel='Round',ylabel=title,ylim=(0,1.02));ax.legend(fontsize=8);ax.grid(alpha=.2)
     save(f,'security_convergence_'+key+'.png')

if __name__=='__main__':
    main()
