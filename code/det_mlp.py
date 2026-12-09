# Bo phat hien CO HUAN LUYEN: mang no-ron MLP du bao buoc ke tiep (sklearn MLPRegressor).
# Cai dat co dinh, khong tinh chinh theo ket qua:
#   - chuan hoa toan chuoi bang median va do lech tuyet doi trung vi (robust z-score)
#   - dau vao: cua so w diem truoc do, dau ra: diem ke tiep
#   - huan luyen tren toi da 2000 cua so lay deu tren chuoi (cung cach lay mau voi iforest/knn/pca trong expA.py)
#   - mang 2 lop an (64, 32), ReLU, Adam, toi da 200 vong, dung som theo 10% du lieu kiem tra, random_state=0
#   - diem bat thuong = sai so du bao tuyet doi, cac diem dau chua du cua so lay gia tri dau tien
import numpy as np
from sklearn.neural_network import MLPRegressor


def mlp_score(x, w=64, seed=0):
    x = np.asarray(x, float)
    med = np.median(x); mad = np.median(np.abs(x - med)) * 1.4826
    z = (x - med) / (mad if mad > 1e-8 else (x.std() + 1e-8))
    X = np.lib.stride_tricks.sliding_window_view(z[:-1], w); t = z[w:]
    step = max(1, len(X) // 2000)
    m = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=200, early_stopping=True,
                     validation_fraction=0.1, random_state=seed)
    m.fit(X[::step], t[::step])
    err = np.abs(m.predict(X) - t)
    out = np.empty(len(x)); out[w:] = err; out[:w] = err[0]
    return out
