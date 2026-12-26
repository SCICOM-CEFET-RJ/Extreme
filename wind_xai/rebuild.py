import pandas as pd, numpy as np, zipfile,io,sys
from pathlib import Path
def nested(z, suffix):
    if isinstance(z,Path): return zipfile.ZipFile(z/suffix)
    return zipfile.ZipFile(io.BytesIO(z.read(next(x for x in z.namelist() if x.endswith(suffix)))))
src=Path(sys.argv[1])
t=src if src.is_dir() else nested(zipfile.ZipFile(src),'-001.zip')
a=nested(t,'wind-farm-training-testing.zip')
b=nested(t,'wind-farm-year.zip')
def read(z,term):
    tables=[]
    for f in sorted(z.namelist()):
        if term in f:
            d=pd.read_csv(z.open(f),sep=';',low_memory=False)
            d['Timestamp']=pd.to_datetime(d.Timestamp,utc=True)
            tables.append(d)
    return pd.concat(tables,ignore_index=True)
F=read(b,'failures').sort_values('Timestamp')
K=['Turbine_ID','Component','Timestamp']
assert not F.duplicated(K).any()
print('events',len(F),'training only',len(read(a,'failures').merge(F,on=K,how='left',indicator=True).query('_merge=="left_only"')))
F.to_csv('falhas.csv',index=False)
S=read(a,'-signals-').sort_values(['Turbine_ID','Timestamp']).reset_index(drop=True)
M=read(a,'-metmast-')
print(S.shape,M.shape,S.duplicated(['Turbine_ID','Timestamp']).sum(),M.Timestamp.duplicated().sum())
amb=S.duplicated(["Turbine_ID","Timestamp"],keep=False)
S[amb].to_csv("horarios_ambiguos.csv",index=False)
print(S[amb].Timestamp.value_counts())
S=S[~amb].reset_index(drop=True)
assert not S.duplicated(['Turbine_ID','Timestamp']).any()
assert set(S.Turbine_ID)==set(F.Turbine_ID)
M['metmast_present']=True
D=S.merge(M,on='Timestamp',how='left',validate='many_to_one',suffixes=('','_metmast'))
D.metmast_present=D.metmast_present.eq(True)
D.index.name='obs_id'
D.reset_index(inplace=True)
D.to_parquet('scada.parquet',compression='zstd',index=False)
print('SCADA',D.shape,'missing met',(~D.metmast_present).sum(),D.select_dtypes('object').columns)
D.isna().sum().rename('missing').to_csv('ausentes.csv')
del S,M
parts=[]
h=pd.Timedelta(days=60)
for u,df in D.groupby('Turbine_ID'):
    ts=df.Timestamp
    for c in sorted(F.Component.unique()):
        ev=F.loc[(F.Turbine_ID==u)&(F.Component==c),'Timestamp']
        nxt=pd.merge_asof(ts.to_frame(),ev.rename('Timestamp_failures').to_frame(),left_on='Timestamp',right_on='Timestamp_failures',direction='forward')
        x=df[['obs_id','Turbine_ID','Timestamp']].rename(columns={'Timestamp':'start_date'}).reset_index(drop=True)
        x['Component']=c
        x['Timestamp_failures']=nxt.Timestamp_failures
        delta=x.Timestamp_failures-x.start_date
        x['seconds']=delta.dt.total_seconds().astype('Int64')
        x['days']=delta.dt.days.astype('Int64')
        x['complete_60d']=x.start_date+h<=ts.max()
        pos=delta<h
        x['label_60_days']=pos.astype('Int8').mask(~pos & ~x.complete_60d)
        truth=np.zeros(len(ts),bool)
        for e in ev:
            truth|=((ts<=e)&(ts>e-h)).to_numpy()
        assert np.array_equal(truth,pos.to_numpy())
        assert not (delta<pd.Timedelta(0)).any()
        parts.append(x)
L=pd.concat(parts,ignore_index=True)
assert len(L)==5*len(D) and not L.duplicated(['obs_id','Component']).any()
L.to_parquet('rotulos.parquet',compression='zstd',index=False)
R=pd.read_parquet('rotulos.parquet')
assert R.equals(L)
summary=R.groupby(['Turbine_ID','Component']).label_60_days.value_counts(dropna=False).unstack(fill_value=0)
print(R.label_60_days.value_counts(dropna=False),R.complete_60d.sum(),R.seconds.eq(0).sum())
summary.to_csv('contagens.csv',na_rep='censurado')
