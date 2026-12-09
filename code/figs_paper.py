import numpy as np,pandas as pd,matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Rectangle
NAVY='#1F2A44';O='../out/'
plt.rcParams.update({'text.color':NAVY,'axes.labelcolor':NAVY,'xtick.color':NAVY,'ytick.color':NAVY,'axes.edgecolor':NAVY,'font.size':9,'font.family':'DejaVu Sans'})
BLUE='#6FA8E8';ORANGE='#F5A27C';AQUA='#CFE3F8';TEAL='#7DD3C0';YEL='#F6CF6E';PINK='#F4B3CC'
def clean(ax):
    for s in['top','right']:ax.spines[s].set_visible(False)
# ---------- Fig 1 pipeline
FILL={'data':'#D6E8F8','std':'#D3EEDD','add':'#FBD3BF'};EDGE={'data':'#8FBCE6','std':'#8CC9A8','add':'#EE9F7E'}
fig,ax=plt.subplots(figsize=(7.4,5.0));ax.set_xlim(0,100);ax.set_ylim(-6,76);ax.axis('off')
B={}
def box(n,x0,x1,yc,k,t,h=7.4):
    ax.add_patch(FancyBboxPatch((x0,yc-h/2),x1-x0,h,boxstyle="round,pad=0,rounding_size=1.1",fc=FILL[k],ec=EDGE[k],lw=1.0,zorder=3))
    ax.text((x0+x1)/2,yc,t,fontsize=7.6,ha='center',va='center',zorder=4,fontweight='bold' if k=='add' else 'normal');B[n]=(x0,x1,yc,h)
def pt(n,s,dx=0):
    x0,x1,yc,h=B[n];cx=(x0+x1)/2+dx;return {'t':(cx,yc+h/2),'b':(cx,yc-h/2),'l':(x0,yc),'r':(x1,yc)}[s]
def arr(a,b,sa='b',sb='t',da=0,db=0):
    ax.annotate('',xy=pt(b,sb,db),xytext=pt(a,sa,da),arrowprops=dict(arrowstyle='-|>',color=NAVY,lw=0.9,shrinkA=0,shrinkB=0,mutation_scale=8),zorder=2)
def lab(y,t):ax.text(0.5,y,t,fontsize=7.5,style='italic',va='center',ha='left')
lab(72,'Data');lab(57,'Scoring');lab(42,'Measures');lab(27,'Ranking and tests');lab(12,'Robustness checks')
X=[(1,24),(26,49),(51,74),(76,99)];C4=[(a+b)/2 for a,b in X]
for i,(n,t) in enumerate([('nab','NAB, 51 series'),('skab','SKAB, 33 recordings'),('ucr','UCR, 250 series')]):box(n,X[i][0],X[i][1],66,'data',t)
box('lab',X[3][0],X[3][1],66,'data','Published labels')
for n in['nab','skab','ucr']:pass
arr('nab','skab','r','l');arr('skab','ucr','r','l');arr('ucr','lab','r','l')
box('rnd',X[0][0],X[0][1],51,'add','Random scorer');box('lvl',X[1][0],X[1][1],51,'add','Level-only scorer');box('real',X[2][0],X[2][1],51,'std','Real detectors');box('sc',X[3][0],X[3][1],51,'std','Score per time step')
arr('lab','sc');arr('rnd','lvl','r','l');arr('lvl','real','r','l');arr('real','sc','r','l')
box('m1',X[0][0],X[0][1],36,'std','Best F1');box('m2',X[1][0],X[1][1],36,'std','Adjusted F1');box('m3',X[2][0],X[2][1],36,'std','AUC-PR');box('m4',X[3][0],X[3][1],36,'add','Range-buffered PR')
arr('sc','m4');arr('m4','m3','l','r');arr('m3','m2','l','r');arr('m2','m1','l','r')
box('k1',X[0][0],X[0][1],21,'add','Rank correlation');box('k2',X[1][0],X[1][1],21,'add','Wilcoxon with Holm');box('k3',X[2][0],X[2][1],21,'add','Bootstrap bounds');box('k4',X[3][0],X[3][1],21,'add','Per-series winner')
arr('m1','k1',da=8,db=8);arr('k1','k2','r','l');arr('k2','k3','r','l');arr('k3','k4','r','l')
box('r1',X[0][0],X[0][1],6,'add','Digest before run');box('r2',X[1][0],X[1][1],6,'add','Window sensitivity');box('r3',X[2][0],X[2][1],6,'add','Coverage crop');box('r4',X[3][0],X[3][1],6,'add','Fixed thresholds')
arr('k4','r4');arr('r4','r3','l','r');arr('r3','r2','l','r');arr('r2','r1','l','r')
ly=-4
for x,k,t in[(8,'data','Data and labels'),(38,'std','Standard evaluation'),(70,'add','Added references and tests')]:
    ax.add_patch(Rectangle((x,ly-1.2),3.4,2.4,fc=FILL[k],ec=EDGE[k],lw=0.8));ax.text(x+4.6,ly,t,fontsize=8,va='center')
fig.savefig('../figures/fig1_pipeline.png',dpi=300,bbox_inches='tight',facecolor='white');plt.close(fig)
# ---------- Fig 2 ranks
lab_={'random':'Random','raw_level':'Level only','zscore':'Rolling z-score','iforest':'Isol. forest, normalised','iforest_raw':'Isol. forest, raw','pca':'PCA reconstruction','knn':'kNN distance','mp':'Matrix profile','mlp':'MLP forecaster'}
a=pd.read_csv(O+'A_results.csv').groupby('det')[['paf1','vuspr']].mean()
b=pd.read_csv(O+'A2_results.csv').groupby(['series','det'])[['paf1','vuspr']].mean().groupby('det').mean()
c=pd.read_csv(O+'A3_results.csv').groupby('det')[['paf1','vuspr']].mean()
fig,axs=plt.subplots(1,3,figsize=(8.6,4.0))
for k,(D,t) in enumerate([(a,'(a) NAB, 51 series'),(b,'(b) SKAB, 33 recordings'),(c,'(c) UCR, 250 series')]):
    ax=axs[k];ra=D.paf1.rank(ascending=False);rv=D.vuspr.rank(ascending=False);order=rv.sort_values().index.tolist();n=len(order)
    for i,d in enumerate(order):
        y=n-1-i;ax.plot([ra[d],rv[d]],[y,y],color=AQUA,lw=2.5,zorder=1)
        ax.scatter(rv[d],y,s=60,color=BLUE,zorder=3,edgecolor='white',linewidth=0.6,marker='D');ax.scatter(ra[d],y,s=30,color=ORANGE,zorder=4,edgecolor='white',linewidth=0.5)
    ax.set_yticks(range(n));ax.set_yticklabels([lab_[d] for d in order][::-1],fontsize=9);ax.set_xlim(0.5,9.5);ax.set_xticks([1,3,5,7,9]);ax.tick_params(axis='x',labelsize=9);ax.set_xlabel('Rank, 1 is best',fontsize=9);clean(ax)
    ax.text(0.5,-0.25,t,transform=ax.transAxes,ha='center',fontsize=10)
h=[plt.Line2D([],[],marker='o',color='w',markerfacecolor=ORANGE,markersize=7,label='Adjusted F1'),plt.Line2D([],[],marker='D',color='w',markerfacecolor=BLUE,markersize=6.5,label='Range-buffered PR')]
fig.legend(handles=h,loc='upper center',ncol=2,frameon=False,fontsize=9.5,bbox_to_anchor=(0.5,1.05))
fig.subplots_adjust(wspace=1.15,top=0.9);fig.savefig('../figures/fig2_ranks.png',dpi=300,bbox_inches='tight',facecolor='white');plt.close(fig)
# ---------- Fig 3 coverage
r=pd.read_csv(O+'A7_crop_results.csv');real=['zscore','iforest_raw','iforest','knn','pca','mp','mlp']
levels=['0.01','0.05','0.1','0.2','0.35'];xs=[1,5,10,20,35];rng=np.random.default_rng(0)
r['level']=r.level.astype(str)
res={}
for m in['paf1','aucpr']:
    G=[];LO=[];HI=[]
    for lv in levels:
        d=r[r.level==lv].reset_index(drop=True);M=d[[x+'|'+m for x in real]].values;R=d['random_exp|'+m].values;n=len(d)
        g=M.mean(0).max()-R.mean();bs=[]
        for _ in range(2000):
            i=rng.integers(0,n,n);bs.append(M[i].mean(0).max()-R[i].mean())
        G.append(g);LO.append(np.percentile(bs,5));HI.append(np.percentile(bs,95))
    res[m]=(G,LO,HI)
fig,ax=plt.subplots(figsize=(5.0,3.0))
for m,col,mk,name in[('paf1',ORANGE,'o','Adjusted F1'),('aucpr',BLUE,'D','AUC-PR')]:
    G,LO,HI=res[m];ax.fill_between(xs,LO,HI,color=col,alpha=0.22,lw=0);ax.plot(xs,G,color=col,lw=2,marker=mk,ms=6,mec='white')
    ax.text(37.5,G[-1]+(-0.018 if m=='paf1' else 0),name,va='center',fontsize=8.5,color=NAVY)
ax.axhline(0.05,color=YEL,lw=1.2,ls='--');ax.text(1,0.058,'Margin of 0.05',fontsize=8)
for x,g in zip(xs,res['paf1'][0]):ax.text(x,g+0.016,'%.3f'%g,ha='center',fontsize=7.5,fontweight='bold')
ax.set_xticks(xs);ax.set_xticklabels(['1','5','10','20','35']);ax.set_xlabel('Share of the evaluated window labelled anomalous, %');ax.set_ylabel('Best real minus random');ax.set_ylim(0,0.30);ax.set_xlim(-1,44);clean(ax)
fig.savefig('../figures/fig3_coverage.png',dpi=300,bbox_inches='tight',facecolor='white');plt.close(fig)
print({m:[round(v,3) for v in res[m][0]] for m in res})

# ---------- Fig 4 gap per collection and measure
real6=['zscore','iforest_raw','iforest','knn','pca','mp'];sd=pd.read_csv(O+'A_seeds_random.csv')
G={}
for d,f in [('NAB','A_results.csv'),('SKAB','A2_results.csv')]:
    r=pd.read_csv(f if f.startswith('/') else O+f);g=r.groupby(['series','det'])[['paf1','aucpr','vuspr']].mean().groupby('det').mean()
    e=sd[sd.data==d].groupby('series')[['paf1','aucpr','vuspr']].mean().mean()
    G[d]={m:g.loc[real6,m].max()-e[m] for m in['paf1','aucpr','vuspr']}
r=pd.read_csv(O+'A3_results.csv');rs=pd.read_csv(O+'A3_random_seeds.csv');g=r.groupby('det')[['paf1','aucpr','vuspr']].mean();e=rs.groupby('series')[['paf1','aucpr','vuspr']].mean().mean()
G['UCR']={m:g.loc[real6+['mlp'],m].max()-e[m] for m in['paf1','aucpr','vuspr']}
print('gaps',{k:{m:round(v,3) for m,v in G[k].items()} for k in G})
fig,ax=plt.subplots(figsize=(5.4,3.0));W=0.28
cols=[('paf1','Adjusted F1',ORANGE),('aucpr','AUC-PR',TEAL),('vuspr','Range-buffered PR',BLUE)]
names=['NAB','SKAB','UCR'];xl=['NAB\n10% labelled','SKAB\n35% labelled','UCR\n1% labelled']
for j,(m,lab,col) in enumerate(cols):
    xs_=[i+(j-1)*W for i in range(3)];hs=[G[n][m] for n in names]
    bars=ax.bar(xs_,hs,W*0.92,color=col,label=lab,edgecolor='white',linewidth=1)
    for x,h in zip(xs_,hs):ax.text(x,h+0.005,'%.3f'%h,ha='center',va='bottom',fontsize=7.2,fontweight='bold')
ax.set_xticks(range(3));ax.set_xticklabels(xl,fontsize=9.5);ax.set_ylabel('Best real minus expected random');ax.set_ylim(0,0.30);clean(ax)
ax.legend(frameon=False,fontsize=8.5,ncol=3,loc='upper center',bbox_to_anchor=(0.5,1.13))
fig.savefig('../figures/fig4_gaps.png',dpi=300,bbox_inches='tight',facecolor='white');plt.close(fig)
# ---------- Fig 5 winner groups
grp={'iforest_raw':'Level-based','raw_level':'Level-based','mp':'Shape-based','knn':'Shape-based','pca':'Shape-based','mlp':'Trained MLP','zscore':'Normalised local','iforest':'Normalised local','random':'Random'}
order=['Level-based','Shape-based','Trained MLP','Normalised local','Random'];gc={'Level-based':ORANGE,'Shape-based':BLUE,'Trained MLP':TEAL,'Normalised local':YEL,'Random':PINK}
W8=['random','raw_level','zscore','iforest_raw','iforest','knn','pca','mp']
def winners(df,unit,dets):
    V=df.pivot(index=unit,columns='det',values='vuspr')[dets];return V.idxmax(axis=1).map(grp).value_counts(normalize=True)
a=pd.read_csv(O+'A_results.csv');b=pd.read_csv(O+'A2_results.csv').groupby(['series','det']).vuspr.mean().reset_index();c=pd.read_csv(O+'A3_results.csv')
S={'NAB, 51 series':winners(a,'series',W8),'SKAB, 33 recordings':winners(b,'series',W8),'UCR, 250 series':winners(c,'series',W8+['mlp'])}
fig,ax=plt.subplots(figsize=(4.6,2.3))
for i,(k,v) in enumerate(S.items()):
    left=0;y=2-i
    for gname in order:
        w=v.get(gname,0)
        if w<=0: continue
        ax.barh(y,w,left=left,color=gc[gname],edgecolor='white',linewidth=1.5,height=0.62)
        if w>=0.06: ax.text(left+w/2,y,'%d%%'%round(w*100),ha='center',va='center',fontsize=8.5,fontweight='bold',color='#1F2A44')
        left+=w
ax.set_yticks([2,1,0]);ax.set_yticklabels(list(S.keys()),fontsize=9);ax.set_xlim(0,1);ax.set_xticks([0,0.25,0.5,0.75,1]);ax.set_xticklabels(['0%','25%','50%','75%','100%'],fontsize=8.5)
ax.set_xlabel('Share of series won under the range-buffered area',fontsize=9);clean(ax)
h=[Rectangle((0,0),1,1,color=gc[g]) for g in order];ax.legend(h,order,frameon=False,fontsize=8.5,ncol=3,loc='upper center',bbox_to_anchor=(0.4,1.42),handlelength=1.2,columnspacing=1.0)
fig.savefig('../figures/fig5_winners.png',dpi=300,bbox_inches='tight',facecolor='white');plt.close(fig)
print({k:v.round(3).to_dict() for k,v in S.items()})
