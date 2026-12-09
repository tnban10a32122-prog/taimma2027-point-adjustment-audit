import sys,os,numpy as np,pandas as pd,glob,warnings;warnings.filterwarnings('ignore')
src=open('expA.py').read().split("names=['random'")[0].replace("D='../data/nab/';files=sorted(glob.glob(D+'*.csv'));WIN=json.load(open(D+'windows.json'))","")
exec(src)
from det_mlp import mlp_score
D=sys.argv[1];N=int(sys.argv[2]) if len(sys.argv)>2 else 25
ref=pd.read_csv('../out/A3_results.csv')
files=sorted(glob.glob(D+'/*_UCR_Anomaly_*.txt'));print('files',len(files))
pick=np.random.default_rng(1).choice(len(files),N,replace=False)
BLOCK=20000;BEFORE=10000;rows=[]
for k in sorted(pick):
    f=files[k];nm=os.path.basename(f);parts=nm[:-4].split('_');tr,a,b=int(parts[-3]),int(parts[-2]),int(parts[-1])
    x=np.array(open(f).read().split(),dtype=float);y=np.zeros(len(x),int);y[a-1:b]=1;start,stop=tr,len(x)
    if stop-start>BLOCK:start=max(tr,min(a-1-BEFORE,len(x)-BLOCK));stop=start+BLOCK
    x,y=x[start:stop],y[start:stop];L=int(np.median([q-p for p,q in segs(y)]))*2+8
    for d in['random','raw_level','zscore','iforest_raw','iforest','knn','pca','mp','mlp']:
        s=np.nan_to_num(mlp_score(x,64) if d=='mlp' else det(d,x,64,np.random.default_rng(0)))
        r=ref[(ref.series==nm)&(ref.det==d)].iloc[0]
        rows.append(dict(series=nm,det=d,paf1=best_f1(y,s,True)-r.paf1,vuspr=vus_pr(y,s,L)-r.vuspr,aucpr=prauc(y,s)-r.aucpr))
    print(nm,flush=True)
R=pd.DataFrame(rows);R.to_csv('spot_diff.csv',index=False)
print(R.groupby('det')[['paf1','aucpr','vuspr']].apply(lambda g:g.abs().max()).round(4))
