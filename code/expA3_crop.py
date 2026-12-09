# Thi nghiem co kiem soat ty le bat thuong tren UCR, dung nhu dang ky trong ../out/A_protocol_H7.md.
# Can chay expA_save_scores.py truoc (doc ../out/scores_UCR.npz). Chay SAU khi da ghi SHA-256 cua A_protocol_H7.md.
# Cach chay:  python expA3_crop.py | Out-File -Encoding utf8 ..\out\A7_primary.txt ; Get-Content ..\out\A7_primary.txt
# Dau ra them: ../out/A7_crop_results.csv
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from metr import segs, best_f1, prauc

LEVELS = ['orig', 0.01, 0.05, 0.10, 0.20, 0.35]
REAL = ['zscore', 'iforest_raw', 'iforest', 'knn', 'pca', 'mp', 'mlp']
DETS = ['random', 'raw_level'] + REAL
R = 20; MINLEN = 256

Z = np.load('../out/scores_UCR.npz'); n_series = len(Z['series'])
rows = []
for k in range(n_series):
    y = Z['y_%d' % k].astype(int); n = len(y); (a, b), = segs(y); l = b - a
    for lev in LEVELS:
        if lev == 'orig' or l / n >= lev:
            s0, e0 = 0, n
        else:
            m = min(n, max(MINLEN, int(round(l / lev))))
            s0 = int(round((a + b) / 2 - m / 2)); s0 = min(max(0, s0), n - m); e0 = s0 + m
        yy = y[s0:e0]; rec = dict(series=str(Z['series'][k]), level=str(lev), n=e0 - s0, cov=yy.mean())
        for d in DETS:
            s = Z['%s_%d' % (d, k)][s0:e0].astype(float)
            rec[d + '|paf1'] = best_f1(yy, s, True); rec[d + '|aucpr'] = prauc(yy, s)
        pa, ap = [], []
        for sd in range(R):
            s = np.random.default_rng(sd).random(e0 - s0); pa.append(best_f1(yy, s, True)); ap.append(prauc(yy, s))
        rec['random_exp|paf1'] = np.mean(pa); rec['random_exp|aucpr'] = np.mean(ap)
        rows.append(rec)
    if (k + 1) % 50 == 0:
        print('# %d/%d chuoi' % (k + 1, n_series), flush=True)
r = pd.DataFrame(rows); r.to_csv('../out/A7_crop_results.csv', index=False)


def tab(m, lev):
    return r[r.level == str(lev)].set_index('series')[[d + '|' + m for d in DETS + ['random_exp']]].rename(columns=lambda c: c.split('|')[0])


def gap(T, idx=None):
    t = T if idx is None else T.iloc[idx]
    mu = t.mean(); return mu[REAL].max() - mu['random_exp']


rng = np.random.default_rng(0); N = r.series.nunique(); B = [rng.integers(0, N, N) for _ in range(2000)]
P0, P35, A35 = tab('paf1', 'orig'), tab('paf1', 0.35), tab('aucpr', 0.35)
P35 = P35.reindex(P0.index); A35 = A35.reindex(P0.index)
d_a = [gap(P35, i) - gap(P0, i) for i in B]; g_b = [gap(P35, i) for i in B]; g_c = [gap(A35, i) for i in B]
print('series', N)
print('H7a adjF1 gap35 - gap0 = %.3f, upper95 %.3f, <0? %s' % (gap(P35) - gap(P0), np.percentile(d_a, 95), np.percentile(d_a, 95) < 0))
print('H7b adjF1 gap35 = %.3f, upper95 %.3f, <0.05? %s' % (gap(P35), np.percentile(g_b, 95), np.percentile(g_b, 95) < 0.05))
print('H7c AUC-PR gap35 = %.3f, lower95 %.3f, >0.05? %s' % (gap(A35), np.percentile(g_c, 5), np.percentile(g_c, 5) > 0.05))
print('--- secondary (not registered tests)')
out = []
for lev in LEVELS:
    sub = r[r.level == str(lev)]
    for m in ['paf1', 'aucpr']:
        T = tab(m, lev); mu = T.mean(); rank = mu.drop('random_exp').rank(ascending=False)
        beaten = (T[REAL].lt(T['random_exp'], axis=0)).mean(axis=1).mean()
        rk = mu[['random_exp'] + [d for d in DETS if d != 'random']].rank(ascending=False)['random_exp']
        out.append(dict(level=str(lev), median_cov=round(sub['cov'].median(), 4), measure=m, best_real=mu[REAL].idxmax(),
                        best_real_mean=round(mu[REAL].max(), 3), random_exp=round(mu['random_exp'], 3), gap=round(gap(T), 3),
                        rank_random_exp_of_9=int(rk), share_real_below_random=round(beaten, 3)))
print(pd.DataFrame(out).to_string(index=False))
