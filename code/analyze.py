import pandas as pd,numpy as np
from scipy.stats import kendalltau,wilcoxon,spearmanr
rng=np.random.default_rng(0)
def boot(v,f=np.mean,B=2000):
    v=np.asarray(v);return np.percentile([f(rng.choice(v,len(v))) for _ in range(B)],[2.5,97.5]).round(3)
print('=== B forecast protocols');b=pd.read_csv('../out/B_results.csv');print(b.series.nunique(),'series',len(b)//3,'blocks')
g=b.groupby('proto').agg(hit=('hit','mean'),reg=('regret','mean'),nreg=('naive_regret','mean'),ereg=('ets_regret','mean'));print(g.round(3))
for p in['single','roll3','roll10']:
    v=b[b.proto==p].regret.values;print(p,'regret CI',boot(v),'median',np.median(v).round(3))
s=b[b.proto=='single'].regret.values;r=b[b.proto=='roll10'].regret.values;print('single vs roll10 wilcoxon p',wilcoxon(s,r).pvalue)
print('single vs always-ETS wilcoxon p',wilcoxon(s,b[b.proto=='single'].ets_regret.values).pvalue)
print(b[b.proto=='single'].sel.value_counts().to_dict(),b[b.proto=='single'].oracle.value_counts().to_dict())
print('=== C tabular');c=pd.read_csv('../out/C_results.csv')
m=c.groupby(['data','model']).acc.mean().unstack();print(m.round(3))
res=[]
for dn,d in c.groupby('data'):
    P=d.pivot(index='split',columns='model',values='acc');ref=P.mean().rank(ascending=False)
    win=P.mean().idxmax()
    for k in[1,3,5,10,20]:
        t=[];h=[]
        for _ in range(300):
            idx=rng.choice(len(P),k,replace=False);mm=P.iloc[idx].mean();t.append(kendalltau(mm,P.mean())[0]);h.append(mm.idxmax()==win)
        res.append(dict(data=dn,k=k,tau=np.nanmean(t),hit=np.mean(h)))
r=pd.DataFrame(res);print(r.pivot(index='data',columns='k',values='hit').round(2));print(r.pivot(index='data',columns='k',values='tau').round(2))
print('mean hit by k',r.groupby('k').hit.mean().round(2).to_dict());print('mean tau by k',r.groupby('k').tau.mean().round(2).to_dict())
sd=c.groupby(['data','model']).acc.std().mean();print('mean sd of acc across splits',round(sd,4))
top2=m.apply(lambda x:np.sort(x.values)[-1]-np.sort(x.values)[-2],axis=1);print('gap top1-top2',top2.round(4).to_dict())
print('=== D sentiment');d=pd.read_csv('../out/D_results.csv');t=d.groupby(['model','test']).agg(acc=('acc','mean'),flip=('flip','mean')).unstack();print(t.round(3))
print('=== E clustering');e=pd.read_csv('../out/E_results.csv');
for i in['sil','ch','db','dunn','bic']:
    e['ok_'+i]=(e['k_'+i]==e.true_k)
print(e.groupby(['kind','alg'])[[c for c in e if c.startswith('ok_')]].mean().round(2))
ks=e[['k_sil','k_ch','k_db','k_dunn']].values;e['allagree']=(ks==ks[:,[0]]).all(1);print('all four agree share',e.allagree.mean().round(2),'| when agree correct',e[e.allagree].ok_sil.mean().round(2),'n',e.allagree.sum())
e['vote']=[pd.Series(r).mode().iloc[0] for r in ks];print('majority vote acc',(e.vote==e.true_k).mean().round(2),'best single',max((e['ok_'+i].mean()) for i in['sil','ch','db','dunn']).round(2))
print('range of k picked across four indices (mean max-min)',(ks.max(1)-ks.min(1)).mean().round(2))
s_=e[e.kind=='synthetic'];print('sil acc by sd',s_.groupby('sep').ok_sil.mean().round(2).to_dict())
print('=== A');a=pd.read_csv('../out/A_results.csv')
for dt in['random','raw_level','zscore','mp','knn','pca','iforest','iforest_raw']:pass
pa=a.pivot(index='series',columns='det',values='paf1');vu=a.pivot(index='series',columns='det',values='vuspr')
print('PA-F1 random CI',boot(pa.random),'mean',pa.random.mean().round(3));print('VUS random CI',boot(vu.random),vu.random.mean().round(3))
print('random>=best-nonrandom PA share',(pa.random>=pa.drop(columns='random').max(1)).mean().round(2),'VUS',(vu.random>=vu.drop(columns='random').max(1)).mean().round(2))
print('zscore vs random PA wilcoxon',wilcoxon(pa.zscore,pa.random).pvalue,'VUS',wilcoxon(vu.zscore,vu.random).pvalue)
print('mp-vs-random VUS wilcoxon',wilcoxon(vu.mp,vu.random).pvalue)
print('tau per series paf1 vs vuspr median',np.median([kendalltau(pa.loc[s],vu.loc[s])[0] for s in pa.index]).round(2))
print('raw_level best by VUS share',(vu.idxmax(1)=='raw_level').mean().round(2),'iforest_raw',(vu.idxmax(1)=='iforest_raw').mean().round(2))
print('rank of random mean PA',pa.mean().rank(ascending=False)['random'],'of',pa.shape[1])
