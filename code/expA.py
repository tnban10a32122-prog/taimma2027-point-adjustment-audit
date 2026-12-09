import numpy as np,pandas as pd,glob,os,time,warnings;warnings.filterwarnings("ignore")
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
import stumpy
from metr import *
from scipy.stats import kendalltau
import json
D='../data/nab/';files=sorted(glob.glob(D+'*.csv'));WIN=json.load(open(D+'windows.json'))
MAXN=8000
def win(x,w):
    return np.lib.stride_tricks.sliding_window_view(x,w)
def pad(sc,n,w):
    out=np.zeros(n);out[w-1:]=sc; out[:w-1]=sc[0]; return out
def det(name,x,w,rng):
    n=len(x)
    if name=='random': return rng.random(n)
    if name=='zscore':
        m=pd.Series(x).rolling(w,min_periods=1).mean().values; s=pd.Series(x).rolling(w,min_periods=2).std().fillna(1).values+1e-8
        return np.abs(x-m)/s
    if name=='raw_level': return np.abs(x-np.median(x))
    X=win(x,w); X=(X-X.mean(1,keepdims=True))/(X.std(1,keepdims=True)+1e-8) if name!='iforest_raw' else X
    if name in('iforest','iforest_raw'): sc=-IsolationForest(n_estimators=100,random_state=0).fit(X[::max(1,len(X)//2000)]).score_samples(X)
    elif name=='knn':
        tr=X[::max(1,len(X)//2000)]; nn=NearestNeighbors(n_neighbors=5).fit(tr); sc=nn.kneighbors(X)[0][:,-1]
    elif name=='pca':
        p=PCA(n_components=min(5,w//2)).fit(X[::max(1,len(X)//2000)]); sc=((X-p.inverse_transform(p.transform(X)))**2).sum(1)
    elif name=='mp':
        mp=stumpy.stump(x.astype(float),m=w); sc=mp[:,0].astype(float)
    return pad(sc,n,w) if name!='mp' else pad(sc,n,w)
names=['random','raw_level','zscore','iforest_raw','iforest','knn','pca','mp']
rows=[]
for f in files:
    df=pd.read_csv(f); key=os.path.basename(f).replace('__','/',1); ts=pd.to_datetime(df.timestamp)
    y=np.zeros(len(df),int)
    for a,b in WIN[key]: y[((ts>=pd.to_datetime(a))&(ts<=pd.to_datetime(b))).values]=1
    x=df.value.values.astype(float)[:MAXN]; y=y[:MAXN]
    if y.sum()==0 or y.sum()==len(y): continue
    w=64; L=int(np.median([b-a for a,b in segs(y)]))*2+8
    rng=np.random.default_rng(0)
    for nm in names:
        t=time.time()
        try: s=det(nm,x,w,rng)
        except Exception as e: print('ERR',nm,os.path.basename(f),e); continue
        s=np.nan_to_num(s)
        rows.append(dict(series=os.path.basename(f),src=os.path.basename(f).split('__')[0],n=len(x),events=len(segs(y)),det=nm,
            f1=best_f1(y,s),paf1=best_f1(y,s,True),aucpr=prauc(y,s),vuspr=vus_pr(y,s,L)))
    print(os.path.basename(f),flush=True)
pd.DataFrame(rows).to_csv('../out/A_results.csv',index=False)
