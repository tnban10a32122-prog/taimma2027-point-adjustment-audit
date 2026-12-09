# Bo du lieu thu ba (UCR Anomaly Archive). Ban sao expA2.py, CHI doi phan doc du lieu va them random nhieu seed,
# dung nhu da dang ky trong ../out/A_protocol_H6.md. Chay SAU khi da ghi ma SHA-256 cua file dang ky.
# Cach chay (trong thu muc code):  python expA3.py      (co the mat 30-90 phut tuy may)
# Dau ra: ../out/A3_results.csv (8 bo, random seed 0) va ../out/A3_random_seeds.csv (random, seed 0-99)
import numpy as np, pandas as pd, glob, os, warnings, time; warnings.filterwarnings("ignore")
import sys; sys.argv = ['x']
src = open('expA.py').read().split("names=['random'")[0]
src = src.replace("D='../data/nab/';files=sorted(glob.glob(D+'*.csv'));WIN=json.load(open(D+'windows.json'))", "")
exec(src)
from det_mlp import mlp_score   # bo phat hien co huan luyen, da dang ky trong A_protocol_H6.md
names = ['random', 'raw_level', 'zscore', 'iforest_raw', 'iforest', 'knn', 'pca', 'mp', 'mlp']
SEEDS = 100; BLOCK = 20000; BEFORE = 10000


def load(f):
    parts = os.path.basename(f)[:-4].split('_')
    tr, a, b = int(parts[-3]), int(parts[-2]), int(parts[-1])      # tinh tu 1, hai dau deu tinh
    x = np.array(open(f).read().split(), dtype=float)               # mot so file ghi nhieu so tren mot dong
    y = np.zeros(len(x), int); y[a - 1:b] = 1
    start, stop = tr, len(x)
    if stop - start > BLOCK:
        start = max(tr, min(a - 1 - BEFORE, len(x) - BLOCK)); stop = start + BLOCK
    return x[start:stop], y[start:stop], b - a + 1


rows, rrows, dropped = [], [], []
t0 = time.time()
files = sorted(glob.glob('../data/ucr/*_UCR_Anomaly_*.txt'))
print('So file:', len(files), flush=True)
for k, f in enumerate(files):
    nm = os.path.basename(f)
    x, y, alen = load(f)
    if y.sum() != alen or y.sum() == 0:
        dropped.append(nm); print('BO (bat thuong khong nam tron trong khoi):', nm, flush=True); continue
    L = int(np.median([b - a for a, b in segs(y)])) * 2 + 8; w = 64
    rng = np.random.default_rng(0)
    for d in names:
        try:
            s = np.nan_to_num(mlp_score(x, w) if d == 'mlp' else det(d, x, w, rng))
        except Exception as e:
            print('ERR', d, nm, e, flush=True); continue
        rows.append(dict(series=nm, n=len(x), alen=alen, det=d, f1=best_f1(y, s), paf1=best_f1(y, s, True), aucpr=prauc(y, s), vuspr=vus_pr(y, s, L)))
    for sd in range(SEEDS):
        s = np.random.default_rng(sd).random(len(x))
        rrows.append(dict(series=nm, seed=sd, f1=best_f1(y, s), paf1=best_f1(y, s, True), aucpr=prauc(y, s), vuspr=vus_pr(y, s, L)))
    print('%3d/%d %s  (%d diem, %.0f giay)' % (k + 1, len(files), nm, len(x), time.time() - t0), flush=True)
    if (k + 1) % 25 == 0:   # luu dan de khong mat ket qua neu bi ngat
        pd.DataFrame(rows).to_csv('../out/A3_results.csv', index=False); pd.DataFrame(rrows).to_csv('../out/A3_random_seeds.csv', index=False)
pd.DataFrame(rows).to_csv('../out/A3_results.csv', index=False)
pd.DataFrame(rrows).to_csv('../out/A3_random_seeds.csv', index=False)
print('Xong. So chuoi dung:', len(files) - len(dropped), '| bo:', len(dropped), dropped)
