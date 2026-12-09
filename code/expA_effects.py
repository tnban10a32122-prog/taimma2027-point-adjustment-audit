# PHAN TICH SAU (post-hoc), KHONG thuoc 5 gia thuyet da dang ky.
# Muc dich: bo sung KICH THUOC HIEU UNG va KHOANG TIN CAY cho chenh lech giua tung bo va bo cham ngau nhien,
# de nguoi doc thay "0.004" nho den muc nao va "random dung cuoi" chac den muc nao.
# Can chay expA_seeds.py truoc (dung ../out/A_seeds_random.csv de lay random ky vong = TB 100 seed moi chuoi).
# Cach chay (trong thu muc code):  python expA_effects.py      (vai giay)
# Dau ra: ../out/A_effects.csv va bang in ra man hinh. Khong ghi de file cu.
#
# Moi dong: chenh lech TB (bo - random ky vong) qua cac chuoi, khoang tin cay bootstrap 95% (2000 lan lay mau
# lai cac chuoi, seed 0), va he so rank-biserial cho cap (r = (W+ - W-)/(W+ + W-), tu -1 den 1).
import numpy as np, pandas as pd

DETS = ['raw_level', 'zscore', 'iforest_raw', 'iforest', 'knn', 'pca', 'mp']
B = 2000


def rank_biserial(d):
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    rk = pd.Series(np.abs(d)).rank().values
    wp, wn = rk[d > 0].sum(), rk[d < 0].sum()
    return (wp - wn) / (wp + wn)


seeds = pd.read_csv('../out/A_seeds_random.csv')
rows = []
for nm, fn in [('NAB', '../out/A_results.csv'), ('SKAB', '../out/A2_results.csv')]:
    g = pd.read_csv(fn).groupby(['series', 'det'])[['paf1', 'vuspr']].mean()
    E = seeds[seeds.data == nm].groupby('series')[['paf1', 'vuspr']].mean()
    rng = np.random.default_rng(0)
    idx = [rng.integers(0, len(E), len(E)) for _ in range(B)]
    for m in ['paf1', 'vuspr']:
        V = g[m].unstack().reindex(E.index)
        for d in DETS:
            diff = (V[d] - E[m]).values
            bs = [diff[i].mean() for i in idx]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            rows.append(dict(data=nm, measure=m, det=d, mean_diff=diff.mean(), ci_lo=lo, ci_hi=hi,
                             rank_biserial=rank_biserial(diff), share_series_above=(diff > 0).mean()))

r = pd.DataFrame(rows)
r.to_csv('../out/A_effects.csv', index=False)
pd.set_option('display.width', 200)
for (nm, m), t in r.groupby(['data', 'measure'], sort=False):
    print('=====', nm, '|', 'Adjusted F1' if m == 'paf1' else 'Range-buffered PR', '| bo tru random ky vong')
    print(t.drop(columns=['data', 'measure']).set_index('det').round(3).to_string(), '\n')
print('Da ghi ../out/A_effects.csv')
