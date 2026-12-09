# PHAN TICH SAU (post-hoc): nguong TRIEN KHAI DUOC, chon KHONG dung nhan, thay cho nguong toi uu biet truoc nhan.
# Dong phan bien so 4 cua Bang 8 ("oracle threshold favours every method").
# Can chay expA_save_scores.py truoc. Cach chay:  python expA_thresholds.py      (vai phut)
# Hai nguong co dinh, khong tinh chinh:
#   top1 : danh dau 1% diem co diem so cao nhat cua moi chuoi
#   top5 : danh dau 5% diem co diem so cao nhat cua moi chuoi
# (Khong dung nguong 'trung binh + 3 do lech chuan' vi diem ngau nhien phan bo deu khong bao gio vuot nguong do,
#  nen random luon bang 0 mot cach gia tao.)
# Dau ra: ../out/A_thresholds.csv va bang tom tat. Random ky vong = TB 20 seed.
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from metr import segs

REAL = ['zscore', 'iforest_raw', 'iforest', 'knn', 'pca', 'mp', 'mlp']
DETS = ['random', 'raw_level'] + REAL
R = 20


def f1_at(y, p, ev, pa):
    if pa:
        p = p.copy()
        for a, b in ev:
            if p[a:b].any():
                p[a:b] = True
    tp = (p & (y == 1)).sum(); fp = (p & (y == 0)).sum(); fn = ((~p) & (y == 1)).sum()
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def flags(s, rule):
    return s >= np.quantile(s, 0.99 if rule == 'top1' else 0.95)


rows = []
for name in ['NAB', 'SKAB', 'UCR']:
    Z = np.load('../out/scores_%s.npz' % name)
    for k in range(len(Z['series'])):
        y = Z['y_%d' % k].astype(int); ev = segs(y)
        for rule in ['top1', 'top5']:
            rec = dict(data=name, series=str(Z['series'][k]), ch=str(Z['ch'][k]), rule=rule)
            for d in DETS:
                p = flags(Z['%s_%d' % (d, k)].astype(float), rule)
                rec[d + '|f1'] = f1_at(y, p, ev, False); rec[d + '|paf1'] = f1_at(y, p, ev, True)
            f, pf = [], []
            for sd in range(R):
                p = flags(np.random.default_rng(sd).random(len(y)), rule); f.append(f1_at(y, p, ev, False)); pf.append(f1_at(y, p, ev, True))
            rec['random_exp|f1'] = np.mean(f); rec['random_exp|paf1'] = np.mean(pf)
            rows.append(rec)
    print('#', name, 'xong', flush=True)
r = pd.DataFrame(rows); r.to_csv('../out/A_thresholds.csv', index=False)

rng = np.random.default_rng(0); out = []
for (name, rule), g in r.groupby(['data', 'rule'], sort=False):
    g = g.drop(columns=['data', 'rule', 'ch']).groupby('series').mean()   # SKAB: TB qua kenh -> ban ghi
    B = [rng.integers(0, len(g), len(g)) for _ in range(2000)]
    for m in ['paf1', 'f1']:
        T = g[[d + '|' + m for d in DETS + ['random_exp']]].rename(columns=lambda c: c.split('|')[0])
        mu = T.mean(); gp = [T.iloc[i].mean()[REAL].max() - T.iloc[i].mean()['random_exp'] for i in B]
        rk = mu[['random_exp'] + [d for d in DETS if d != 'random']].rank(ascending=False)['random_exp']
        out.append(dict(data=name, rule=rule, measure='Adjusted F1' if m == 'paf1' else 'F1', random_exp=round(mu['random_exp'], 3),
                        best_real=mu[REAL].idxmax(), best_real_mean=round(mu[REAL].max(), 3),
                        gap=round(mu[REAL].max() - mu['random_exp'], 3), gap_ci='%.3f to %.3f' % tuple(np.percentile(gp, [2.5, 97.5])),
                        rank_random_of_9=int(rk), real_below_random=int((mu[REAL] < mu['random_exp']).sum())))
pd.set_option('display.width', 250)
print(pd.DataFrame(out).to_string(index=False))
