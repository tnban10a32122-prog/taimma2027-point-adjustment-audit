import numpy as np,pandas as pd
from scipy.stats import wilcoxon,kendalltau
r=pd.read_csv('../out/A2_results.csv')
g=r.groupby(['series','det'])[['f1','paf1','aucpr','vuspr']].mean().reset_index()
rng=np.random.default_rng(0);S=sorted(g.series.unique());print('recordings',len(S))
P={m:g.pivot(index='series',columns='det',values=m) for m in['f1','paf1','aucpr','vuspr']}
print(pd.DataFrame({m:P[m].mean() for m in P}).round(3));pd.DataFrame({m:P[m].mean() for m in P}).to_csv('../out/A2_means.csv')
real=['zscore','iforest_raw','iforest','knn','pca','mp']
def stat1(idx):
    m=P['paf1'].iloc[idx].mean();return m[real].max()-m['random']
def stat2(idx):
    a=P['paf1'].iloc[idx].mean();b=P['vuspr'].iloc[idx].mean();return kendalltau(a,b)[0]
B=[rng.integers(0,len(S),len(S)) for _ in range(2000)]
d1=[stat1(i) for i in B];d2=[stat2(i) for i in B]
print('H1 diff',round(stat1(np.arange(len(S))),3),'upper95',round(np.percentile(d1,95),3),'<0.05?',np.percentile(d1,95)<0.05)
print('H2 tau',round(stat2(np.arange(len(S))),3),'upper95',round(np.nanpercentile(d2,95),3),'<0.5?',np.nanpercentile(d2,95)<0.5)
V=P['vuspr'];ps=[]
for d in real:
    p=wilcoxon(V[d],V['random'],alternative='greater').pvalue;ps.append(p)
o=np.argsort(ps);h=[0]*6;run=0
for k,i in enumerate(o):
    run=max(run,min(1,(6-k)*ps[i]));h[i]=run
for d,p,hh in zip(real,ps,h):print('H3',d,round(p,4),'Holm',round(hh,4),'mean diff',round((V[d]-V['random']).mean(),3))
print('H4',wilcoxon(V['iforest_raw'],V['iforest'],alternative='greater').pvalue)
print('H5',wilcoxon(V['level' if 'level' in V else 'raw_level'],V['random'],alternative='greater').pvalue)
print('rank adj',P['paf1'].mean().rank(ascending=False).to_dict());print('rank vus',V.mean().rank(ascending=False).to_dict())
print('best-per-recording vus',V.idxmax(axis=1).value_counts().to_dict())
print('random>=all real adj share',(P['paf1']['random']>=P['paf1'][real].max(axis=1)).mean())
