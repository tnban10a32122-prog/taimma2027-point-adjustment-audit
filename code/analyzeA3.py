# Phan tich dung nhu da dang ky trong ../out/A_protocol_H6.md. Ban sao analyzeA2.py, them random ky vong.
# Cach chay:  python analyzeA3.py | Out-File -Encoding utf8 ..\out\A3_primary.txt ; Get-Content ..\out\A3_primary.txt
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, kendalltau
r = pd.read_csv('../out/A3_results.csv'); rs = pd.read_csv('../out/A3_random_seeds.csv')
M = ['f1', 'paf1', 'aucpr', 'vuspr']
P = {m: r.pivot(index='series', columns='det', values=m) for m in M}
E = rs.groupby('series')[M].mean()
for m in M:
    P[m]['random_exp'] = E[m].reindex(P[m].index)
S = P['vuspr'].index; n = len(S)
print('series', n, '| median length', int(r.groupby('series').n.first().median()), '| median anomaly length', int(r.groupby('series').alen.first().median()))
means = pd.DataFrame({m: P[m].mean() for m in M}).round(3); print(means); means.to_csv('../out/A3_means.csv')
real = ['zscore', 'iforest_raw', 'iforest', 'knn', 'pca', 'mp', 'mlp']
rng = np.random.default_rng(0); B = [rng.integers(0, n, n) for _ in range(2000)]
eight = ['random', 'raw_level'] + real   # 9 bo


def gap(m, idx):
    a = P[m].iloc[idx].mean(); return a[real].max() - a['random_exp']


def tau(idx):
    a = P['paf1'].iloc[idx].mean()[eight]; b = P['vuspr'].iloc[idx].mean()[eight]; return kendalltau(a, b)[0]


all_ = np.arange(n)
ga = [gap('vuspr', i) for i in B]; gb = [gap('paf1', i) for i in B]; tt = [tau(i) for i in B]
print('H6a VUS gap best real - random_exp', round(gap('vuspr', all_), 3), 'lower95', round(np.percentile(ga, 5), 3), '>0.05?', np.percentile(ga, 5) > 0.05)
print('H6b adjF1 gap best real - random_exp', round(gap('paf1', all_), 3), 'lower95', round(np.percentile(gb, 5), 3), '>0.05?', np.percentile(gb, 5) > 0.05)
V = P['vuspr']; ps = [wilcoxon(V[d], V['random_exp'], alternative='greater').pvalue for d in real]
K = len(real); o = np.argsort(ps); h = [0] * K; run = 0
for k, i in enumerate(o):
    run = max(run, min(1, (K - k) * ps[i])); h[i] = run
for d, p, hh in zip(real, ps, h):
    print('H6c', d, 'p', round(p, 4), 'Holm', round(hh, 4), 'mean diff', round((V[d] - V['random_exp']).mean(), 3), '<0.05?', hh < 0.05)
p6d = wilcoxon(V['mp'], V['raw_level'], alternative='greater').pvalue
print('H6d mp > raw_level p', p6d, 'mean diff', round((V['mp'] - V['raw_level']).mean(), 3), '<0.05?', p6d < 0.05)
print('H6e tau', round(tau(all_), 3), 'lower95', round(np.nanpercentile(tt, 5), 3), '>0?', np.nanpercentile(tt, 5) > 0)
print('--- secondary (not registered tests)')
print('rank adj', P['paf1'].mean()[eight].rank(ascending=False).to_dict())
print('rank vus', V.mean()[eight].rank(ascending=False).to_dict())
print('best-per-series vus', V[eight].idxmax(axis=1).value_counts().to_dict())
print('random_exp >= all real adj share', round((P['paf1']['random_exp'] >= P['paf1'][real].max(axis=1)).mean(), 3))
