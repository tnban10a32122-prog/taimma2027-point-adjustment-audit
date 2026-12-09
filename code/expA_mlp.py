# PHAN TICH SAU (post-hoc) tren NAB va SKAB: them bo phat hien co huan luyen (MLP du bao, xem det_mlp.py).
# Khong thuoc 5 gia thuyet da dang ky. Can chay expA_seeds.py truoc (dung random ky vong).
# Cach chay (trong thu muc code):  python expA_mlp.py      (khoang 5-15 phut)
# Dau ra: ../out/A_mlp_results.csv va bang tom tat. Khong ghi de file cu.
import numpy as np, pandas as pd, glob, os, json, time, warnings; warnings.filterwarnings("ignore")
from scipy.stats import wilcoxon
from metr import segs, best_f1, prauc, vus_pr
from det_mlp import mlp_score

MAXN = 8000; t0 = time.time(); rows = []
D = '../data/nab/'; WIN = json.load(open(D + 'windows.json'))
for f in sorted(glob.glob(D + '*.csv')):
    df = pd.read_csv(f); key = os.path.basename(f).replace('__', '/', 1); ts = pd.to_datetime(df.timestamp)
    y = np.zeros(len(df), int)
    for a, b in WIN[key]:
        y[((ts >= pd.to_datetime(a)) & (ts <= pd.to_datetime(b))).values] = 1
    x = df.value.values.astype(float)[:MAXN]; y = y[:MAXN]
    if y.sum() == 0 or y.sum() == len(y):
        continue
    L = int(np.median([b - a for a, b in segs(y)])) * 2 + 8
    s = np.nan_to_num(mlp_score(x, 64))
    rows.append(dict(data='NAB', series=os.path.basename(f), ch='value', f1=best_f1(y, s), paf1=best_f1(y, s, True), aucpr=prauc(y, s), vuspr=vus_pr(y, s, L)))
    print('NAB ', os.path.basename(f), flush=True)
for f in sorted(glob.glob('../data/skab/*.csv')):
    df = pd.read_csv(f, sep=';'); y = df.anomaly.values.astype(int)
    if y.sum() == 0 or y.sum() == len(y):
        continue
    L = int(np.median([b - a for a, b in segs(y)])) * 2 + 8
    for ch in [c for c in df.columns if c not in ('datetime', 'anomaly', 'changepoint')]:
        s = np.nan_to_num(mlp_score(df[ch].values.astype(float), 64))
        rows.append(dict(data='SKAB', series=os.path.basename(f), ch=ch, f1=best_f1(y, s), paf1=best_f1(y, s, True), aucpr=prauc(y, s), vuspr=vus_pr(y, s, L)))
    print('SKAB', os.path.basename(f), flush=True)
r = pd.DataFrame(rows); r.to_csv('../out/A_mlp_results.csv', index=False)
print('\nDa ghi ../out/A_mlp_results.csv,', round(time.time() - t0), 'giay\n')

seeds = pd.read_csv('../out/A_seeds_random.csv')
rng = np.random.default_rng(0)
for nm, fn in [('NAB', '../out/A_results.csv'), ('SKAB', '../out/A2_results.csv')]:
    g = pd.read_csv(fn).groupby(['series', 'det'])[['f1', 'paf1', 'aucpr', 'vuspr']].mean()
    m = r[r.data == nm].groupby('series')[['f1', 'paf1', 'aucpr', 'vuspr']].mean()
    E = seeds[seeds.data == nm].groupby('series')[['f1', 'paf1', 'aucpr', 'vuspr']].mean()
    T = g.groupby('det').mean(); T.loc['mlp (trained)'] = m.mean(); T.loc['random_exp'] = E.mean()
    T['rank_adjF1'] = T.paf1.drop('random_exp').rank(ascending=False); T['rank_vus'] = T.vuspr.drop('random_exp').rank(ascending=False)
    print('=====', nm, '| TB qua', len(m), 'chuoi'); print(T.round(3).to_string())
    idx = [rng.integers(0, len(m), len(m)) for _ in range(2000)]
    for col, lab in [('paf1', 'Adjusted F1'), ('vuspr', 'Range-buffered PR')]:
        d = (m[col] - E[col].reindex(m.index)).values; lo, hi = np.percentile([d[i].mean() for i in idx], [2.5, 97.5])
        p = wilcoxon(m[col], E[col].reindex(m.index), alternative='two-sided').pvalue
        print('  MLP tru random ky vong, %-17s: %.3f [%.3f, %.3f], Wilcoxon hai phia p %.2e' % (lab, d.mean(), lo, hi, p))
    print()
