"""Partitionnement horizontal, validation indépendante et prétraitement commun."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURES = ['amt','lat','long','city_pop','merch_lat','merch_long','hour','dayofweek','dist_km','category_code','gender_code','merchant_freq']
T1 = {'grocery_pos','shopping_pos','misc_pos'}
T2 = {'shopping_net','misc_net','grocery_net'}

def enrich(df):
    df = df.copy()
    dt = pd.to_datetime(df.trans_date_trans_time, errors='raise')
    df['hour'],df['dayofweek'] = dt.dt.hour,dt.dt.dayofweek
    a,b,c,d = [np.radians(df[k].to_numpy(float)) for k in ['lat','long','merch_lat','merch_long']]
    h = np.sin((c-a)/2)**2 + np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2
    df['dist_km'] = 6371*2*np.arcsin(np.sqrt(np.clip(h,0,1)))
    df['fraud_type'] = np.where(df.is_fraud==0,0,np.where(df.category.isin(T1),1,np.where(df.category.isin(T2),2,3)))
    return df

def split(frame, seed):
    return train_test_split(frame,test_size=.15,random_state=seed,stratify=frame.is_fraud)

def load_raw(root, seed):
    cols=['trans_date_trans_time','trans_num','category','gender','merchant','is_fraud','amt','lat','long','city_pop','merch_lat','merch_long']
    train=pd.read_csv(root/'fraudTrain.csv',usecols=cols)
    test=pd.read_csv(root/'fraudTest.csv',usecols=cols)
    if not train.trans_num.is_unique or not test.trans_num.is_unique or set(train.trans_num).intersection(test.trans_num):
        raise ValueError('Identifiants de transaction dupliqués ou train/test en chevauchement')
    train=enrich(train); test=enrich(test)
    normals=train[train.is_fraud==0].sample(36000,random_state=seed)
    parts=[]; vals=[]
    for i in range(3):
        pool=train[train.fraud_type==i+1]
        part=pd.concat([normals.iloc[i*12000:(i+1)*12000],pool.sample(1800,random_state=seed+i+1)])
        a,b=split(part,seed+i); parts.append(a); vals.append(b)
    combined=pd.concat(parts)
    maps={k:{v:i for i,v in enumerate(sorted(combined[k].unique()))} for k in ['category','gender']}
    freq=combined.merchant.value_counts(normalize=True).to_dict()
    def encode(df):
        df=df.copy()
        for k,m in maps.items(): df[k+'_code']=df[k].map(m).fillna(-1)
        df['merchant_freq']=df.merchant.map(freq).fillna(0)
        return df[FEATURES+['is_fraud','fraud_type']].reset_index(drop=True)
    return [encode(x) for x in parts], [encode(x) for x in vals], encode(test), {'category_maps':maps,'merchant_freq':freq}

def locate(root, names):
    for d in [root,root/'raw',root/'processed',root/'data'/'raw',root/'data'/'processed']:
        if all((d/n).is_file() for n in names): return d
    matches=[p.parent for p in root.rglob(names[0]) if all((p.parent/n).is_file() for n in names)]
    if len(matches)==1:return matches[0]
    if len(matches)>1: raise ValueError(f'Plusieurs dossiers possibles : {matches}; préciser --data-dir')
    return None

def prepare(root, output, seed=42, source='auto', smoke=False):
    root=Path(root); output=Path(output); output.mkdir(parents=True,exist_ok=True)
    raw=locate(root,['fraudTrain.csv','fraudTest.csv']) if source!='processed' else None
    proc=None if raw or source=='raw' else locate(root,['client_1.csv','client_2.csv','client_3.csv','test_global.csv'])
    if raw:
        clients,vals,test,enc=load_raw(raw,seed); mode='raw'
    elif proc:
        clients=[]; vals=[]; originals=[]; mode='processed'; enc={}
        for i in range(3):
            f=pd.read_csv(proc/f'client_{i+1}.csv'); originals.append(f)
            a,b=split(f,seed+i); clients.append(a); vals.append(b)
        test=pd.read_csv(proc/'test_global.csv')
        combined=pd.concat(originals,ignore_index=True)
        if combined[FEATURES+['is_fraud','fraud_type']].duplicated().any():
            raise ValueError('Doublons dans les données clients traitées')
    else: raise FileNotFoundError('Ajouter fraudTrain.csv/fraudTest.csv (préféré) ou les quatre CSV traités à --data-dir')
    def validate(df, allowed):
        assert set(df.fraud_type.unique())==set(allowed), f'Types inattendus : {df.fraud_type.unique()}'
        assert np.array_equal(df.is_fraud.to_numpy(),(df.fraud_type!=0).astype(int).to_numpy())
        assert np.isfinite(df[FEATURES].to_numpy(float)).all()
    for i in range(3):
        validate(clients[i],[0,i+1]); validate(vals[i],[0,i+1])
    validate(test,[0,1,2,3])
    # Les deux tests sont évalués avec les mêmes poids; 17k est un sous-ensemble du test complet.
    groups=[test[test.fraud_type==i] for i in (1,2,3)]
    n=min(561,*(len(g) for g in groups)); normal_n=17000-3*n
    if len(test[test.fraud_type==0])<normal_n: raise ValueError('Pas assez de transactions normales pour le test 17k')
    small=pd.concat([test[test.fraud_type==0].sample(normal_n,random_state=seed)]+[g.sample(n,random_state=seed+i) for i,g in enumerate(groups)]).sample(frac=1,random_state=seed)
    if smoke:
        def subset(df,n): return df.groupby('fraud_type',group_keys=False).apply(lambda g:g.sample(min(n,len(g)),random_state=seed)).reset_index(drop=True)
        clients=[subset(f,64) for f in clients]; vals=[subset(f,32) for f in vals]; test=subset(test,64); small=subset(small,32)
    scaler=StandardScaler().fit(pd.concat(clients)[FEATURES])
    def pack(df): return (scaler.transform(df[FEATURES]).astype('float32'),df.is_fraud.to_numpy('float32'),df.fraud_type.to_numpy('int64'))
    frames={**{f'client_{i+1}_train':f for i,f in enumerate(clients)},**{f'client_{i+1}_val':f for i,f in enumerate(vals)},'test_full':test,'test_17k':small}
    counts=pd.DataFrame([{'split':k,'total':len(f),**{f'type_{i}':int((f.fraud_type==i).sum()) for i in range(4)}} for k,f in frames.items()]); counts.to_csv(output/'data_distribution.csv',index=False)
    (output/'preprocessing.json').write_text(json.dumps({'source':mode,'features':FEATURES,'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist(),**enc},indent=2))
    return [pack(f) for f in clients],pack(pd.concat(vals)),{'full':pack(test),'17k':pack(small)},mode
