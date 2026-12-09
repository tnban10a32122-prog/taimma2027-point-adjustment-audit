import numpy as np
def segs(y):
    d=np.diff(np.r_[0,y.astype(int),0]); return list(zip(np.where(d==1)[0],np.where(d==-1)[0]))
def prauc(y,s,w=None):
    """area under PR curve with optional soft labels w in [0,1] (step-wise, sklearn-style average precision)"""
    y=np.asarray(y,float) if w is None else np.asarray(w,float)
    o=np.argsort(-s,kind='stable'); y=y[o]; ss=s[o]
    tp=np.cumsum(y); k=np.arange(1,len(y)+1)
    last=np.r_[ss[1:]!=ss[:-1],True]
    tp=tp[last]; k=k[last]; P=y.sum()
    if P==0: return 0.0
    prec=tp/k; rec=tp/P
    return float(np.sum(np.diff(np.r_[0,rec])*prec))
def soft(y,l):
    if l==0: return y.astype(float)
    w=y.astype(float).copy(); n=len(y)
    for a,b in segs(y):
        for i in range(1,l+1):
            v=1-i/(l+1)
            if a-i>=0: w[a-i]=max(w[a-i],v)
            if b-1+i<n: w[b-1+i]=max(w[b-1+i],v)
    return w
def vus_pr(y,s,L):
    ls=sorted(set(int(round(x)) for x in np.linspace(0,L,5)))
    return float(np.mean([prauc(y,s,soft(y,l)) for l in ls]))
def best_f1(y,s,pa=False):
    qs=np.unique(np.quantile(s,np.linspace(0.5,0.9995,60)))
    best=0.0; ev=segs(y)
    for t in qs:
        p=s>=t
        if pa:
            p=p.copy()
            for a,b in ev:
                if p[a:b].any(): p[a:b]=True
        tp=(p&(y==1)).sum(); fp=(p&(y==0)).sum(); fn=((~p)&(y==1)).sum()
        if tp==0: continue
        pr=tp/(tp+fp); rc=tp/(tp+fn); best=max(best,2*pr*rc/(pr+rc))
    return float(best)
