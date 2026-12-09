# PHAN TICH SAU (post-hoc), KHONG thuoc 5 gia thuyet da dang ky.
# Muc dich: dong phan bien so 1 trong Bang 8 ("range-buffered area la ban tu viet, chua chay code chinh thuc").
# Tinh lai VUS-PR bang ma CHINH THUC cua nhom tac gia (goi `vus` 0.0.7, TheDatumOrg/VUS, ham
# metricor().RangeAUC_volume_opt, chinh la ham ma vus.metrics.get_metrics(metric='vus') goi ben trong),
# roi so thu hang 8 bo voi ban tu viet (cot vuspr trong ../out/A_results.csv va A2_results.csv).
#
# Cai dat mot lan (trong .venv):  pip install --no-deps vus==0.0.7   va   pip install tqdm statsmodels
#   (--no-deps de KHONG cai cac goi nang arch/tsfresh/tslearn va khong doi phien ban numpy/pandas da dung)
# Cach chay (trong thu muc code):  python expA_vus_official.py     (khoang 5-10 phut)
# Dau ra: ../out/A_vus_official.csv va bang tom tat in ra man hinh. Khong ghi de file cu.
#
# Hai cach dat cua so cua VUS chinh thuc:
#   off_L : cua so toi da = L (cung ngan sach dem nhu ban tu viet: 2 x do dai su kien trung vi + 8)
#   off_P : cua so = chu ky uoc luong bang find_length cua goi vus (quy uoc trong TSB-UAD)
# Bo random: seed 0 (giong ban dang ky) va random ky vong = TB cua R seed (mac dinh 20, doi bang $env:RSEEDS).
import numpy as np, pandas as pd, glob, os, json, time, warnings, sys
warnings.filterwarnings("ignore")
from scipy.stats import wilcoxon, kendalltau
from vus.utils.metrics import metricor
from vus.utils.slidingWindows import find_length

# lay ham det() va cac tham so tu expA.py (cung cach expA2.py lam)
sys.argv = ['x']
src = open('expA.py').read().split("names=['random'")[0]
src = src.replace("D='../data/nab/';files=sorted(glob.glob(D+'*.csv'));WIN=json.load(open(D+'windows.json'))", "")
exec(src)

R = int(os.environ.get('RSEEDS', 20))
NAMES = ['random', 'raw_level', 'zscore', 'iforest_raw', 'iforest', 'knn', 'pca', 'mp']
REAL = ['zscore', 'iforest_raw', 'iforest', 'knn', 'pca', 'mp']
MAXN = 8000


def off(y, s, w):
    return float(metricor().RangeAUC_volume_opt(labels_original=y, score=s, windowSize=int(w), thre=250)[5])


def run_series(data, series, ch, x, y, L):
    P = find_length(x)
    out = []
    rng = np.random.default_rng(0)
    for nm in NAMES:
        s = np.nan_to_num(det(nm, x, 64, rng))
        out.append(dict(data=data, series=series, ch=ch, det=nm, own=vus_pr(y, s, L), off_L=off(y, s, L), off_P=off(y, s, P), L=L, P=P))
    # random ky vong: TB qua R seed
    eL, eP = [], []
    for sd in range(R):
        s = np.random.default_rng(sd).random(len(y))
        eL.append(off(y, s, L)); eP.append(off(y, s, P))
    out.append(dict(data=data, series=series, ch=ch, det='random_exp', own=np.nan, off_L=np.mean(eL), off_P=np.mean(eP), L=L, P=P))
    return out


t0 = time.time()
rows = []
D = '../data/nab/'
WIN = json.load(open(D + 'windows.json'))
for f in sorted(glob.glob(D + '*.csv')):
    df = pd.read_csv(f); key = os.path.basename(f).replace('__', '/', 1); ts = pd.to_datetime(df.timestamp)
    y = np.zeros(len(df), int)
    for a, b in WIN[key]:
        y[((ts >= pd.to_datetime(a)) & (ts <= pd.to_datetime(b))).values] = 1
    x = df.value.values.astype(float)[:MAXN]; y = y[:MAXN]
    if y.sum() == 0 or y.sum() == len(y):
        continue
    L = int(np.median([b - a for a, b in segs(y)])) * 2 + 8
    rows += run_series('NAB', os.path.basename(f), 'value', x, y, L)
    print('NAB ', os.path.basename(f), flush=True)

for f in sorted(glob.glob('../data/skab/*.csv')):
    df = pd.read_csv(f, sep=';'); y = df.anomaly.values.astype(int)
    if y.sum() == 0 or y.sum() == len(y):
        continue
    L = int(np.median([b - a for a, b in segs(y)])) * 2 + 8
    for ch in [c for c in df.columns if c not in ('datetime', 'anomaly', 'changepoint')]:
        rows += run_series('SKAB', os.path.basename(f), ch, df[ch].values.astype(float), y, L)
    print('SKAB', os.path.basename(f), flush=True)

r = pd.DataFrame(rows)
r.to_csv('../out/A_vus_official.csv', index=False)
print('\nDa ghi ../out/A_vus_official.csv,', len(r), 'dong,', round(time.time() - t0), 'giay\n')


def holm(ps):
    o = np.argsort(ps); h = [0] * len(ps); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (len(ps) - k) * ps[i])); h[i] = run
    return h


for nm, fn in [('NAB', '../out/A_results.csv'), ('SKAB', '../out/A2_results.csv')]:
    d = r[r.data == nm]
    G = d.groupby(['series', 'det'])[['own', 'off_L', 'off_P']].mean().reset_index()   # TB qua kenh -> ban ghi
    ref = pd.read_csv(fn).groupby(['series', 'det']).vuspr.mean().unstack()
    own = G[G.det != 'random_exp'].pivot(index='series', columns='det', values='own')
    print('=====', nm, '| so chuoi', G.series.nunique(),
          '| kiem tra ban tu viet khop file goc: chenh lech lon nhat %.2e' % (own - ref[own.columns]).abs().max().max())
    T = G.groupby('det')[['own', 'off_L', 'off_P']].mean()
    T['hang_own'] = T.own.rank(ascending=False); T['hang_off_L'] = T.off_L.drop('random_exp').rank(ascending=False)
    T['hang_off_P'] = T.off_P.drop('random_exp').rank(ascending=False)
    print(T.round(3).to_string())
    m8 = T.drop('random_exp')
    print('Kendall tau thu hang 8 bo: own vs off_L %.2f | own vs off_P %.2f | off_L vs off_P %.2f'
          % (kendalltau(m8.own, m8.off_L)[0], kendalltau(m8.own, m8.off_P)[0], kendalltau(m8.off_L, m8.off_P)[0]))
    for col in ['off_L', 'off_P']:
        V = G.pivot(index='series', columns='det', values=col)
        for base in ['random', 'random_exp']:
            h = holm([wilcoxon(V[k], V[base], alternative='greater').pvalue for k in REAL])
            n_ok = sum(x < 0.05 for x in h)
            print('  %s, H3 so voi %-10s: %d/6 bo vuot random (Holm<0.05) | Holm lon nhat %.4f | H5 level vs %s p %.2e'
                  % (col, base, n_ok, max(h), base, wilcoxon(V['raw_level'], V[base], alternative='greater').pvalue))
        win = V.drop(columns=['random_exp']).idxmax(axis=1).value_counts().head(3).to_dict()
        print('  %s, bo thang nhieu chuoi nhat: %s' % (col, win))
    print()
