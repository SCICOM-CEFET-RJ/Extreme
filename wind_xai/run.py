"""Run both wind experiments. Only aggregates are exported by default."""
from explain import explain
import sys, numpy as np,pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score,roc_auc_score

def daily(base):
    keys=['Turbine_ID','Timestamp']
    cols=['Gen_Bear_Temp_Avg','Gear_Oil_Temp_Avg','Hyd_Oil_Temp_Avg','HVTrafo_Phase1_Temp_Avg','Amb_Temp_Avg','Grd_Prod_Pwr_Avg','Amb_WindSpeed_Avg']
    s=pd.read_parquet(base/'scada.parquet',columns=keys+cols)
    f=pd.read_csv(base/'falhas.csv',parse_dates=['Timestamp'])
    day=pd.Timedelta('1D')
    s['Timestamp']=s.Timestamp.dt.floor('D')+day
    g=s.groupby(keys)
    a=g[cols].mean().loc[g.size()>=108].reset_index()
    a.columns=keys+['bearing','gearbox','hydraulic','transformer','ambient','power','wind']
    for c in a.columns[2:6]: a[c]-=a.ambient
    names=list(a.columns[2:6])+['power','wind']
    a['next_event']=pd.merge_asof(a.sort_values('Timestamp'),f[keys].rename(columns={'Timestamp':'prox'}).sort_values('prox'),by='Turbine_ID',left_on='Timestamp',right_on='prox',direction='forward',allow_exact_matches=False).set_index(keys).prox.reindex(pd.MultiIndex.from_frame(a[keys])).values
    a.next_event=pd.to_datetime(a.next_event,utc=True)
    end=s.Timestamp.max()
    return a, names, end


def features(a, names):
    def smooth(x):
        return x.groupby(a.Turbine_ID).transform(lambda z: z.rolling(7, min_periods=1).mean())
    v = a[names]
    peer = v - v.groupby(a.Timestamp).transform('median')
    m = smooth(v)
    history = pd.concat([m.add_prefix('mean7_'), (v-m).add_prefix('delta_')], axis=1)
    fleet = pd.concat([peer.add_prefix('fleet_'), smooth(peer).add_prefix('fleet7_')], axis=1)
    return {'original': v, 'history': pd.concat([v, history],axis=1),
            'fleet': pd.concat([v, fleet],axis=1),
            'combined': pd.concat([v, history, fleet],axis=1)}


def split(a, h, end):
    cut = pd.Timestamp('2017-01-01', tz='UTC')
    span = pd.Timedelta(days=h)
    train = a[a.Timestamp + span < cut].copy()
    test = a[(a.Timestamp >= cut) & (a.Timestamp + span <= end)].copy()
    for part in (train, test):
        part['y'] = (part.next_event - part.Timestamp <= span).astype(int)
    return train, test


def run(base, output):
    a, names, end = daily(base)
    output.mkdir(exist_ok=True, parents=True)
    scores, importance = [], []
    for h in (7, 30, 60):
        tr, te = split(a, h, end)
        def record(label, model, p):
            scores.append([h,label,model,len(tr),len(te),te.y.sum(),te.y.mean(),
                           average_precision_score(te.y,p),roc_auc_score(te.y,p)])
        record('baseline','frequency',te.Turbine_ID.map(tr.groupby('Turbine_ID').y.mean()))
        for label, x in features(a, names).items():
            scaler = StandardScaler().fit(x.loc[tr.index])
            X, Z = scaler.transform(x.loc[tr.index]), scaler.transform(x.loc[te.index])
            for name, model in [('LR', LogisticRegression(max_iter=2000)),
                                ('RF', RandomForestClassifier(n_estimators=150,
                                 min_samples_leaf=20,max_depth=5,random_state=42))]:
                model.fit(X,tr.y)
                record(label,name,model.predict_proba(Z)[:,1])
                if name == 'RF' and label in ('history','fleet'):
                    continue
                grouped = name == 'RF' and label == 'combined'
                fields = ['day','history','fleet'] if grouped else x.columns
                phi, _ = explain(model,X,Z,[6,12,12] if grouped else [1]*6)
                for field, value in zip(fields,np.abs(phi).mean(axis=0)):
                    importance.append([h,label,name,field,value])
    pd.DataFrame(scores,columns=['days','features','model','train','test','positive',
                 'prevalence','AP','AUROC']).to_csv(output/'metrics.csv',index=False)
    pd.DataFrame(importance,columns=['days','features','model','field','mean_abs_shap']).to_csv(
        output/'importance.csv',index=False)


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]))
