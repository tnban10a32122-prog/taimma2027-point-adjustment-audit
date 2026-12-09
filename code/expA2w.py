import numpy as np,pandas as pd,glob,os,warnings;warnings.filterwarnings("ignore")
import sys;sys.argv=['x']
src=open('expA.py').read().split("names=['random'")[0]
src=src.replace("D='../data/nab/';files=sorted(glob.glob(D+'*.csv'));WIN=json.load(open(D+'windows.json'))","")
exec(src)
names=['random','raw_level','zscore','iforest_raw','iforest','knn','pca','mp']
rows=[]
for f in sorted(glob.glob('../data/skab/*.csv')):
    df=pd.read_csv(f,sep=';');y=df.anomaly.values.astype(int)
    if y.sum()==0 or y.sum()==len(y):continue
    L=int(np.median([b-a for a,b in segs(y)]))*2+8;w=int(os.environ['W'])
    for ch in [c for c in df.columns if c not in('datetime','anomaly','changepoint')]:
        x=df[ch].values.astype(float);rng=np.random.default_rng(0)
        for nm in names:
            s=np.nan_to_num(det(nm,x,w,rng))
            rows.append(dict(series=os.path.basename(f),ch=ch,n=len(x),det=nm,f1=best_f1(y,s),paf1=best_f1(y,s,True),aucpr=prauc(y,s),vuspr=vus_pr(y,s,L)))
    print(os.path.basename(f),flush=True)
pd.DataFrame(rows).to_csv('../out/A2_w'+os.environ['W']+'_results.csv',index=False)
