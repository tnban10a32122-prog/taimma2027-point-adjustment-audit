# Tinh lai va LUU diem so cua 9 bo (8 bo goc + MLP) tren ca ba bo du lieu, de cac phan tich sau
# (thi nghiem cat cua so H7, nguong trien khai duoc) khong phai chay lai mo hinh.
# Cai dat giong het expA.py / expA2.py / expA3.py. Khong ghi de file ket qua cu.
# Cach chay (trong thu muc code):  python expA_save_scores.py      (khoang 20-40 phut, phan lon la UCR)
# Dau ra: ../out/scores_NAB.npz, ../out/scores_SKAB.npz, ../out/scores_UCR.npz
#   moi file chua: ten chuoi, kenh, nhan y, va diem so tung bo (float32)
import numpy as np, pandas as pd, glob, os, json, time, warnings, sys; warnings.filterwarnings("ignore")
sys.argv = ['x']
src = open('expA.py').read().split("names=['random'")[0]
src = src.replace("D='../data/nab/';files=sorted(glob.glob(D+'*.csv'));WIN=json.load(open(D+'windows.json'))", "")
exec(src)
from det_mlp import mlp_score
NAMES = ['random', 'raw_level', 'zscore', 'iforest_raw', 'iforest', 'knn', 'pca', 'mp', 'mlp']
BLOCK = 20000; BEFORE = 10000


def all_scores(x):
    rng = np.random.default_rng(0)
    return {d: np.nan_to_num(mlp_score(x, 64) if d == 'mlp' else det(d, x, 64, rng)).astype(np.float32) for d in NAMES}


def save(name, items):
    out = {'series': np.array([i[0] for i in items]), 'ch': np.array([i[1] for i in items])}
    for k, it in enumerate(items):
        out['y_%d' % k] = it[2].astype(np.int8)
        for d in NAMES:
            out['%s_%d' % (d, k)] = it[3][d]
    np.savez_compressed('../out/scores_%s.npz' % name, **out)
    print('Da ghi ../out/scores_%s.npz (%d chuoi/kenh)' % (name, len(items)), flush=True)


t0 = time.time()
# NAB
items = []; D = '../data/nab/'; WIN = json.load(open(D + 'windows.json'))
for f in sorted(glob.glob(D + '*.csv')):
    df = pd.read_csv(f); key = os.path.basename(f).replace('__', '/', 1); ts = pd.to_datetime(df.timestamp)
    y = np.zeros(len(df), int)
    for a, b in WIN[key]:
        y[((ts >= pd.to_datetime(a)) & (ts <= pd.to_datetime(b))).values] = 1
    x = df.value.values.astype(float)[:8000]; y = y[:8000]
    if y.sum() == 0 or y.sum() == len(y):
        continue
    items.append((os.path.basename(f), 'value', y, all_scores(x)))
print('NAB xong', round(time.time() - t0), 'giay', flush=True); save('NAB', items)
# SKAB
items = []
for f in sorted(glob.glob('../data/skab/*.csv')):
    df = pd.read_csv(f, sep=';'); y = df.anomaly.values.astype(int)
    if y.sum() == 0 or y.sum() == len(y):
        continue
    for ch in [c for c in df.columns if c not in ('datetime', 'anomaly', 'changepoint')]:
        items.append((os.path.basename(f), ch, y, all_scores(df[ch].values.astype(float))))
print('SKAB xong', round(time.time() - t0), 'giay', flush=True); save('SKAB', items)
# UCR (doc du lieu giong het expA3.py)
items = []; files = sorted(glob.glob('../data/ucr/*_UCR_Anomaly_*.txt'))
for k, f in enumerate(files):
    parts = os.path.basename(f)[:-4].split('_'); tr, a, b = int(parts[-3]), int(parts[-2]), int(parts[-1])
    x = np.array(open(f).read().split(), dtype=float); y = np.zeros(len(x), int); y[a - 1:b] = 1
    start, stop = tr, len(x)
    if stop - start > BLOCK:
        start = max(tr, min(a - 1 - BEFORE, len(x) - BLOCK)); stop = start + BLOCK
    x, y = x[start:stop], y[start:stop]
    if y.sum() != b - a + 1:
        continue
    items.append((os.path.basename(f), 'value', y, all_scores(x)))
    if (k + 1) % 10 == 0:
        print('UCR %d/%d (%.0f giay)' % (k + 1, len(files), time.time() - t0), flush=True)
save('UCR', items)
print('Xong toan bo', round(time.time() - t0), 'giay')
