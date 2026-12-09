# PHAN TICH PHU da neu trong A_protocol_H6.md ("Secondary, not hypotheses"): VUS-PR bang ma CHINH THUC tren UCR.
# Can:  pip install --no-deps vus==0.0.7  va  pip install tqdm statsmodels  (da cai khi chay expA_vus_official.py)
# Cach chay (trong thu muc code):  python expA3_vus_official.py
# Dau ra: ../out/A3_vus_official.csv va bang tom tat. Khong ghi de file cu.
import numpy as np, pandas as pd, glob, os, time, warnings, sys; warnings.filterwarnings("ignore")
from scipy.stats import wilcoxon, kendalltau
from vus.utils.metrics import metricor
sys.argv = ['x']
src = open('expA.py').read().split("names=['random'")[0]
src = src.replace("D='../data/nab/';files=sorted(glob.glob(D+'*.csv'));WIN=json.load(open(D+'windows.json'))", "")
exec(src)
from det_mlp import mlp_score
BLOCK = 20000; BEFORE = 10000; R = 20
NAMES = ['random', 'raw_level', 'zscore', 'iforest_raw', 'iforest', 'knn', 'pca', 'mp', 'mlp']
REAL = ['zscore', 'iforest_raw', 'iforest', 'knn', 'pca', 'mp', 'mlp']


def load(f):   # giong het expA3.py
    parts = os.path.basename(f)[:-4].split('_')
    tr, a, b = int(parts[-3]), int(parts[-2]), int(parts[-1])
    x = np.array(open(f).read().split(), dtype=float)
    y = np.zeros(len(x), int); y[a - 1:b] = 1
    start, stop = tr, len(x)
    if stop - start > BLOCK:
        start = max(tr, min(a - 1 - BEFORE, len(x) - BLOCK)); stop = start + BLOCK
    return x[start:stop], y[start:stop], b - a + 1


def off(y, s, w):
    return float(metricor().RangeAUC_volume_opt(labels_original=y, score=s, windowSize=int(w), thre=250)[5])


t0 = time.time(); rows = []
files = sorted(glob.glob('../data/ucr/*_UCR_Anomaly_*.txt'))
for k, f in enumerate(files):
    nm = os.path.basename(f); x, y, alen = load(f)
    if y.sum() != alen or y.sum() == 0:
        continue
    L = int(np.median([b - a for a, b in segs(y)])) * 2 + 8; rng = np.random.default_rng(0)
    for d in NAMES:
        s = np.nan_to_num(mlp_score(x, 64) if d == 'mlp' else det(d, x, 64, rng))
        rows.append(dict(series=nm, det=d, own=vus_pr(y, s, L), off_L=off(y, s, L)))
    rows.append(dict(series=nm, det='random_exp', own=np.nan,
                     off_L=np.mean([off(y, np.random.default_rng(sd).random(len(y)), L) for sd in range(R)])))
    print('%3d/%d %s (%.0f giay)' % (k + 1, len(files), nm, time.time() - t0), flush=True)
r = pd.DataFrame(rows); r.to_csv('../out/A3_vus_official.csv', index=False)
V = r.pivot(index='series', columns='det', values='off_L'); O = r[r.det != 'random_exp'].pivot(index='series', columns='det', values='own')
ref = pd.read_csv('../out/A3_results.csv').pivot(index='series', columns='det', values='vuspr')
print('\nkiem tra ban tu viet khop A3_results.csv: chenh lech lon nhat %.2e' % (O - ref[O.columns]).abs().max().max())
T = pd.DataFrame({'own': O.mean(), 'off_L': V.mean()}); T['rank_own'] = T.own.rank(ascending=False); T['rank_off'] = T.off_L.drop('random_exp').rank(ascending=False)
print(T.round(3).to_string())
m9 = T.drop('random_exp'); print('Kendall tau own vs official: %.2f' % kendalltau(m9.own, m9.off_L)[0])
ps = [wilcoxon(V[d], V['random_exp'], alternative='greater').pvalue for d in REAL]
o = np.argsort(ps); h = [0] * len(ps); run = 0
for kk, i in enumerate(o):
    run = max(run, min(1, (len(ps) - kk) * ps[i])); h[i] = run
print('Ban chinh thuc, random ky vong thap hon %d/7 bo (Holm<0.05), Holm lon nhat %.4f' % (sum(x < 0.05 for x in h), max(h)))
print('Ban chinh thuc, mp > raw_level p %.2e' % wilcoxon(V['mp'], V['raw_level'], alternative='greater').pvalue)
print('Bo thang nhieu chuoi nhat:', V.drop(columns='random_exp').idxmax(axis=1).value_counts().head(3).to_dict())
