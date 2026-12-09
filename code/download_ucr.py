"""Tai UCR Time Series Anomaly Archive (Wu va Keogh, IEEE TKDE 35(3), 2023) tu trang chinh thuc va ghi ma SHA-256.
Cach dung (trong thu muc code):  python download_ucr.py
- Tai file zip ve ../data/ucr_raw/ (vai tram MB, chi tai mot lan, lan sau dung lai file da co)
- Giai nen 250 file .txt vao ../data/ucr/
- Ghi duong dan, ngay tai, kich thuoc va SHA-256 cua file zip vao ../data/ucr/SOURCE.txt (dung cho muc Data Availability)
Ten file co dang  NNN_UCR_Anomaly_<ten>_<cuoi doan train>_<bat dau bat thuong>_<ket thuc bat thuong>.txt"""
import os, hashlib, urllib.request, zipfile, datetime, shutil

URL = 'https://www.cs.ucr.edu/~eamonn/time_series_data_2018/UCR_TimeSeriesAnomalyDatasets2021.zip'
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
RAW = os.path.join(ROOT, 'ucr_raw'); OUT = os.path.join(ROOT, 'ucr')
os.makedirs(RAW, exist_ok=True); os.makedirs(OUT, exist_ok=True)
z = os.path.join(RAW, 'UCR_TimeSeriesAnomalyDatasets2021.zip')

if not os.path.exists(z):
    print('Dang tai', URL, '(co the mat vai phut)')
    with urllib.request.urlopen(URL, timeout=600) as r, open(z + '.part', 'wb') as f:
        shutil.copyfileobj(r, f, 1 << 20)
    os.replace(z + '.part', z)
h = hashlib.sha256()
with open(z, 'rb') as f:
    for b in iter(lambda: f.read(1 << 20), b''):
        h.update(b)
digest = h.hexdigest()

n = 0
with zipfile.ZipFile(z) as zf:
    for name in zf.namelist():
        base = os.path.basename(name)
        if 'UCR_Anomaly_FullData' in name and base.endswith('.txt') and '_UCR_Anomaly_' in base:
            with zf.open(name) as src, open(os.path.join(OUT, base), 'wb') as dst:
                shutil.copyfileobj(src, dst)
            n += 1

with open(os.path.join(OUT, 'SOURCE.txt'), 'w') as f:
    f.write('url: %s\ndownloaded: %s\nzip_bytes: %d\nzip_sha256: %s\nfiles: %d\n'
            % (URL, datetime.date.today().isoformat(), os.path.getsize(z), digest, n))
print('Giai nen', n, 'file vao', os.path.abspath(OUT))
print('SHA-256 cua file zip:', digest)
print('Da ghi', os.path.abspath(os.path.join(OUT, 'SOURCE.txt')))
if n != 250:
    print('CANH BAO: mong doi 250 file, nhan duoc', n, '- dung lai va bao lai truoc khi chay tiep')
