# PHAN TICH SAU (post-hoc), KHONG thuoc 5 gia thuyet da dang ky.
# Muc dich: bo cham ngau nhien trong expA.py / expA2.py chi dung 1 seed (default_rng(0)).
# Script nay chay lai rieng bo ngau nhien voi nhieu seed de co khoang dao dong cua "muc san ngau nhien".
# Khong ghi de file cu. Dau ra: ../out/A_seeds_random.csv va bang tom tat in ra man hinh.
# Cach chay (trong thu muc code):  python expA_seeds.py      (mac dinh 100 seed; doi bang $env:SEEDS=20)
#
# Ghi chu: trong expA2.py, rng duoc tao lai voi seed 0 cho tung kenh, nen 8 kenh cua mot ban ghi
# nhan cung mot day so ngau nhien (nhan chi phu thuoc ban ghi). Vi vay o day moi ban ghi SKAB chi
# can tinh mot lan cho moi seed, ket qua tuong duong trung binh qua 8 kenh cua ban goc.
import numpy as np, pandas as pd, glob, os, json, time
from scipy.stats import wilcoxon
from metr import segs, best_f1, prauc, vus_pr

S = int(os.environ.get('SEEDS', 100))
MAXN = 8000
REAL = ['zscore', 'iforest_raw', 'iforest', 'knn', 'pca', 'mp']
OTHERS = REAL + ['raw_level']


def score(y, L, seed):
    s = np.random.default_rng(seed).random(len(y))
    return dict(f1=best_f1(y, s), paf1=best_f1(y, s, True), aucpr=prauc(y, s), vuspr=vus_pr(y, s, L))


t0 = time.time()
rows = []

# ---- NAB: doc du lieu giong het expA.py
D = '../data/nab/'
WIN = json.load(open(D + 'windows.json'))
for f in sorted(glob.glob(D + '*.csv')):
    df = pd.read_csv(f)
    key = os.path.basename(f).replace('__', '/', 1)
    ts = pd.to_datetime(df.timestamp)
    y = np.zeros(len(df), int)
    for a, b in WIN[key]:
        y[((ts >= pd.to_datetime(a)) & (ts <= pd.to_datetime(b))).values] = 1
    y = y[:MAXN]
    if y.sum() == 0 or y.sum() == len(y):
        continue
    L = int(np.median([b - a for a, b in segs(y)])) * 2 + 8
    for sd in range(S):
        rows.append(dict(data='NAB', series=os.path.basename(f), seed=sd, **score(y, L, sd)))
    print('NAB ', os.path.basename(f), flush=True)

# ---- SKAB: doc du lieu giong het expA2.py
for f in sorted(glob.glob('../data/skab/*.csv')):
    df = pd.read_csv(f, sep=';')
    y = df.anomaly.values.astype(int)
    if y.sum() == 0 or y.sum() == len(y):
        continue
    L = int(np.median([b - a for a, b in segs(y)])) * 2 + 8
    for sd in range(S):
        rows.append(dict(data='SKAB', series=os.path.basename(f), seed=sd, **score(y, L, sd)))
    print('SKAB', os.path.basename(f), flush=True)

r = pd.DataFrame(rows)
r.to_csv('../out/A_seeds_random.csv', index=False)
print('\nDa ghi ../out/A_seeds_random.csv,', len(r), 'dong,', round(time.time() - t0), 'giay,', S, 'seed\n')

# ---- Tom tat
lo, hi = 2.5, 97.5
for nm, fn in [('NAB', '../out/A_results.csv'), ('SKAB', '../out/A2_results.csv')]:
    o = pd.read_csv(fn).groupby(['series', 'det'])[['paf1', 'vuspr']].mean().reset_index()
    M = o.groupby('det')[['paf1', 'vuspr']].mean()
    per = r[r.data == nm].groupby('seed')[['paf1', 'vuspr']].mean()  # trung binh qua chuoi, moi seed
    pa, vu = per.paf1.values, per.vuspr.values
    bestA = M.paf1[REAL].max()
    gap = bestA - pa
    print('=====', nm, '| so chuoi', r[r.data == nm].series.nunique())
    print('Kiem tra seed 0 khop file goc: paf1 %.3f vs %.3f | vuspr %.3f vs %.3f'
          % (per.paf1[0], M.paf1['random'], per.vuspr[0], M.vuspr['random']))
    print('Adjusted F1 cua random : TB %.3f, khoang %g-%g%%: %.3f den %.3f'
          % (pa.mean(), lo, hi, *np.percentile(pa, [lo, hi])))
    print('  Bo that tot nhat     : %.3f (%s)' % (bestA, M.paf1[REAL].idxmax()))
    print('  Chenh lech (that - random): TB %.4f, khoang %.4f den %.4f, ti le seed co chenh lech < 0.05: %.0f%%'
          % (gap.mean(), *np.percentile(gap, [lo, hi]), 100 * (gap < 0.05).mean()))
    print('  Hang cua random theo adjusted F1 (1 = tot nhat): trung vi %d, tu %d den %d'
          % tuple(np.percentile([1 + (M.paf1[OTHERS] > p).sum() for p in pa], [50, 0, 100])))
    print('Range-buffered PR cua random: TB %.3f, khoang %.3f den %.3f'
          % (vu.mean(), *np.percentile(vu, [lo, hi])))
    print('  Bo thap nhat trong 7 bo con lai: %.3f (%s)' % (M.vuspr[OTHERS].min(), M.vuspr[OTHERS].idxmin()))
    print('  Ti le seed random dung hang cuoi theo range-buffered PR: %.0f%%'
          % (100 * (vu < M.vuspr[OTHERS].min()).mean()))

    # Cung mot seed cho moi chuoi (nhu code goc) lam sai so cua cac chuoi tuong quan voi nhau.
    P = r[r.data == nm].pivot(index='series', columns='seed', values='vuspr').values
    Z = P - P.mean(1, keepdims=True)
    cc = np.corrcoef(Z)
    g = np.random.default_rng(1)
    ind = np.array([P[np.arange(P.shape[0]), g.integers(0, P.shape[1], P.shape[0])].mean() for _ in range(5000)])
    print('  Tuong quan TB giua cac chuoi qua seed: %.2f | neu seed doc lap moi chuoi: %.3f den %.3f | seed 0 nam o phan vi %.1f%%'
          % (cc[np.triu_indices_from(cc, 1)].mean(), *np.percentile(ind, [lo, hi]), 100 * (ind < vu[0]).mean()))

    # H3 va H5 kiem lai voi random ky vong (trung binh S seed cho moi chuoi), cung cach Holm nhu analyzeA2.py
    V = pd.read_csv(fn).groupby(['series', 'det']).vuspr.mean().unstack()
    E = r[r.data == nm].groupby('series').vuspr.mean().reindex(V.index)
    ps = [wilcoxon(V[d], E, alternative='greater').pvalue for d in REAL]
    order = np.argsort(ps); h = [0] * 6; run = 0
    for k, i in enumerate(order):
        run = max(run, min(1, (6 - k) * ps[i])); h[i] = run
    print('  H3 voi random ky vong (TB %.3f):' % E.mean())
    for d, hh in zip(REAL, h):
        print('     %-12s Holm %.4f  chenh lech TB %.3f' % (d, hh, (V[d] - E).mean()))
    print('  H5 level-only vs random ky vong: p %.2e\n' % wilcoxon(V.raw_level, E, alternative='greater').pvalue)
