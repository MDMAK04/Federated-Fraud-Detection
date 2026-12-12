"""Caractéristiques temporelles et comportementales causales; partition horizontale.
Inspiré des idées de prétraitement du projet de Salah Eddine EL-MAKHLOUFY,
avec une implémentation propre et une nouvelle définition des groupes.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

GROUPS={1:('grocery_pos','gas_transport','food_dining','travel'),
        2:('shopping_net','misc_net','grocery_net'),
        3:('shopping_pos','misc_pos','entertainment','home','kids_pets','health_fitness','personal_care')}
CATEGORY_TYPE={c:k for k,cats in GROUPS.items() for c in cats}
T1=set(GROUPS[1]); T2=set(GROUPS[2])
CATEGORIES=sorted(CATEGORY_TYPE)
FEATURES=['log_amt','log_city_pop','age','distance_km','hour_sin','hour_cos','hour','night','weekday_sin','weekday_cos','weekend','is_male',
          'category_amount_delta','category_amount_robust','has_history','log_history_count','card_amount_delta','has_category_history','card_category_delta',
          *[f'log_gap_{k}' for k in (1,2,3,5,10)],'previous_amount_delta','recent_amount_delta','recent_mean','log_category_gap','log_merchant_move',
          *['cat_'+c for c in CATEGORIES]]
BINARY={'night','weekend','is_male','has_history','has_category_history',*['cat_'+c for c in CATEGORIES]}
RAW=['trans_date_trans_time','trans_num','cc_num','amt','city_pop','dob','lat','long','merch_lat','merch_long','gender','category','is_fraud']

def locate(root,names):
    root=Path(root)
    for d in [root,root/'raw',root/'data'/'raw']:
        if all((d/n).is_file() for n in names): return d
    hits=sorted({p.parent for p in root.rglob(names[0]) if all((p.parent/n).is_file() for n in names)})
    if len(hits)>1: raise ValueError(f'Plusieurs jeux de données : {hits}')
    return hits[0] if hits else None

def haversine(a,b,c,d):
    a,b,c,d=map(np.radians,(a,b,c,d))
    h=np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2
    return 12742*np.arcsin(np.sqrt(np.clip(h,0,1)))

def behavioral(df, fit):
    # Le dataframe est ordonné par date et identifiant. Les labels sont exclus.
    t=df.trans_date_trans_time; sec=t.to_numpy(dtype='datetime64[s]').astype('int64')
    sec=pd.Series(sec,index=df.index)
    a=np.log1p(df.amt.astype('float64')); cat=df.category; card=df.cc_num
    hour=t.dt.hour+t.dt.minute/60+t.dt.second/3600; dow=t.dt.dayofweek
    q=a[fit].groupby(cat[fit],observed=True).quantile([.25,.5,.75]).unstack()
    fallback=float(a[fit].median())
    median=cat.map(q[.5].to_dict()).astype(float).fillna(fallback)
    iqr=cat.map((q[.75]-q[.25]).clip(lower=.2).to_dict()).astype(float).fillna(1.)
    g=a.groupby(card,sort=False); n=g.cumcount(); mean=((g.cumsum()-a)/n.replace(0,np.nan)).fillna(median)
    gc=a.groupby([card,cat],sort=False,observed=True); nc=gc.cumcount(); mc=((gc.cumsum()-a)/nc.replace(0,np.nan)).fillna(median)
    recent=pd.concat([g.shift(k) for k in range(1,6)],axis=1).mean(axis=1).fillna(mean)
    prev=g.shift(1).fillna(mean)
    v={
       'log_amt':a,'log_city_pop':np.log1p(df.city_pop),'age':(t-pd.to_datetime(df.dob)).dt.days/365.25,
       'distance_km':haversine(df.lat,df.long,df.merch_lat,df.merch_long),
       'hour_sin':np.sin(2*np.pi*hour/24),'hour_cos':np.cos(2*np.pi*hour/24),'hour':hour,'night':(hour>=22)|(hour<6),
       'weekday_sin':np.sin(2*np.pi*dow/7),'weekday_cos':np.cos(2*np.pi*dow/7),'weekend':dow>=5,'is_male':df.gender=='M',
       'category_amount_delta':a-median,'category_amount_robust':(a-median)/iqr,'has_history':n>0,'log_history_count':np.log1p(n),
       'card_amount_delta':a-mean,'has_category_history':nc>0,'card_category_delta':a-mc,
       'previous_amount_delta':a-prev,'recent_amount_delta':a-recent,'recent_mean':recent}
    tg=sec.groupby(card,sort=False)
    for k in (1,2,3,5,10): v[f'log_gap_{k}']=np.log1p((sec-tg.shift(k)).clip(lower=0).fillna(30*86400))
    v['log_category_gap']=np.log1p((sec-sec.groupby([card,cat],sort=False,observed=True).shift(1)).clip(lower=0).fillna(30*86400))
    p_lat=df.merch_lat.groupby(card,sort=False).shift(1).fillna(df.merch_lat); p_lon=df.merch_long.groupby(card,sort=False).shift(1).fillna(df.merch_long)
    v['log_merchant_move']=np.log1p(haversine(p_lat,p_lon,df.merch_lat,df.merch_long))
    for c in CATEGORIES:v['cat_'+c]=cat==c
    x=np.column_stack([np.asarray(v[k],dtype=np.float32) for k in FEATURES]); assert np.isfinite(x).all()
    return x, {'category_median':{str(k):float(w) for k,w in q[.5].items()},'category_iqr':{str(k):float(w) for k,w in (q[.75]-q[.25]).clip(lower=.2).items()},'fallback_median':fallback}

def prepare(root,output,seed=42,source='raw',smoke=False,normal_limit=None):
    root=locate(root,['fraudTrain.csv','fraudTest.csv']); output=Path(output); output.mkdir(parents=True,exist_ok=True)
    if root is None:raise FileNotFoundError('Deux CSV originaux requis')
    if normal_limit is not None and normal_limit<1: raise ValueError('normal_limit doit être positif ou None')
    frames=[]
    for i,name in enumerate(('fraudTrain.csv','fraudTest.csv')):
        f=pd.read_csv(root/name,usecols=RAW,dtype={'cc_num':'string','category':'category','trans_num':'string'},parse_dates=['trans_date_trans_time'])
        assert not f.isna().any().any() and f.trans_num.is_unique
        assert set(f.category.unique())<=set(CATEGORIES) and set(f.is_fraud.unique())=={0,1}
        f['_source']=i; frames.append(f)
    assert frames[0].trans_date_trans_time.max()<frames[1].trans_date_trans_time.min(), 'Chevauchement chronologique train/test'
    assert not set(frames[0].trans_num).intersection(frames[1].trans_num), 'Transactions dupliquées entre train et test'
    nraw=len(frames[0]); df=pd.concat(frames,ignore_index=True); del frames,f
    df['category']=df.category.astype('category'); df=df.sort_values(['trans_date_trans_time','trans_num'],kind='stable').reset_index(drop=True)
    cutoff=df.trans_date_trans_time.iloc[int(nraw*.85)]
    raw_train=df._source.to_numpy()==0; past=raw_train&(df.trans_date_trans_time<cutoff).to_numpy(); valid=raw_train&~past; final=~raw_train
    y=df.is_fraud.to_numpy('float32'); types=np.where(y==0,0,df.category.map(CATEGORY_TYPE).astype(int)).astype('int64')
    rng=np.random.default_rng(seed); normal=rng.permutation(np.flatnonzero(past&(y==0))); chunks=np.array_split(normal,3)
    if normal_limit is not None: chunks=[c[:normal_limit] for c in chunks]
    ids=[rng.permutation(np.r_[chunk,np.flatnonzero(past&(types==i))]) for i,chunk in enumerate(chunks,1)]
    assert len(np.unique(np.concatenate(ids)))==sum(map(len,ids)); assert all(past[i].all() for i in ids)
    if normal_limit is None: assert sum(map(len,ids))==past.sum()
    fit=np.zeros(len(df),dtype=bool);fit[np.concatenate(ids)]=True
    print('Construction de 43 caractéristiques, uniquement à partir du passé...',flush=True)
    x,stats=behavioral(df,fit); del df
    continuous=[i for i,n in enumerate(FEATURES) if n not in BINARY]; scaler=StandardScaler().fit(x[fit][:,continuous]); x[:,continuous]=np.clip(scaler.transform(x[:,continuous]),-8,8).astype('float32')
    def pack(ind):return (x[ind].copy(),y[ind].copy(),types[ind].copy())
    vi=np.flatnonzero(valid); ti=np.flatnonzero(final)
    if smoke:
        def tiny(ind):return np.concatenate([rng.choice(ind[types[ind]==k],min(32,int((types[ind]==k).sum())),replace=False) for k in np.unique(types[ind])])
        ids=[tiny(i) for i in ids];vi=tiny(vi);ti=tiny(ti)
    clients=[pack(i) for i in ids]; val=pack(vi); test=pack(ti)
    for i,c in enumerate(clients,1):assert set(c[2])=={0,i}
    assert set(val[2])==set(test[2])=={0,1,2,3}
    frames={**{f'client_{i+1}_train':c for i,c in enumerate(clients)},'validation':val,'test_full':test}
    pd.DataFrame([{'split':k,'total':len(v[1]),**{f'type_{t}':int((v[2]==t).sum()) for t in range(4)}} for k,v in frames.items()]).to_csv(output/'data_distribution.csv',index=False)
    meta={'source':'behavioral_v4','features':FEATURES,'groups':GROUPS,'cutoff':str(cutoff),'normal_limit':normal_limit,'continuous_indices':continuous,'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist(),'history':'causal, preceding unlabeled transactions across train/validation/test, shared provider','raw_train':nraw,'unused_normals':int(past.sum()-fit.sum()),**stats}
    (output/'preprocessing.json').write_text(json.dumps(meta,indent=2)); return clients,val,{'full':test},'behavioral_v4'
