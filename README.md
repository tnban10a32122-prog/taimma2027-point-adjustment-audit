# Label coverage and point adjustment: a registered audit on three benchmarks

Code, per-series results and registration files for the paper
**"Label Coverage Largely Drives Point Adjustment Inflation in Time Series Anomaly Detection, a Registered Audit with Random and Level-Only Scorers on Three Benchmarks"**
(submitted to TAIMMA 2027).

The study compares eight unsupervised scorers (random, level only, rolling z-score, two isolation forests,
kNN distance, PCA reconstruction, matrix profile) and one trained MLP forecaster on three public collections
(NAB, SKAB, UCR Anomaly Archive). Every scorer is evaluated with best F1, point-adjusted F1, AUC-PR and a
range-buffered PR area, and the official VUS-PR (`vus` 0.0.7) is reported as a secondary check.

## Repository layout

| Folder | Content |
|---|---|
| `code/` | Download scripts, experiments, analyses and the script that draws the paper figures |
| `out/` | Per-series results (CSV), printed analysis outputs (`*_primary.txt`), registration files and their SHA-256 digests, environment file |
| `figures/` | The five figures of the paper, produced by `code/figs_paper.py` |
| `data/` | Empty. Filled by the download scripts (raw data are not redistributed here) |

## Setup

Python 3.11 was used. Exact versions are in `requirements-exact.txt`.

```bash
pip install -r requirements.txt
# only for the official VUS-PR check
pip install --no-deps vus==0.0.7 && pip install tqdm statsmodels
```

## Data

All data are public and are downloaded from the original sources. Every file is checked against a stored SHA-256 digest.

```bash
cd code
python download_data.py nab skab   # NAB (github.com/numenta/NAB) and SKAB (github.com/waico/SKAB)
python download_ucr.py             # UCR Anomaly Archive 2021, zip SHA-256 ac4b991c701e620a...
```

## Registered hypotheses

Hypotheses and thresholds were written and hashed before the corresponding scores were computed.

| File | SHA-256 (prefix) | Hypotheses |
|---|---|---|
| `out/A_protocol_confirmatory.md` | `e6264835` | H1 to H5 (NAB, SKAB) |
| `out/A_protocol_H6.md` | `35637288` | H6a to H6e (UCR) |
| `out/A_protocol_H7.md` | `ba08736c` | H7a to H7c (controlled label coverage on UCR) |

Check with `sha256sum out/A_protocol_*.md`. H7b did not hold and is reported as such in the paper.

## Reproducing the results

Run inside `code/`. Each script writes to `../out/`.

| Step | Script | Output | Paper |
|---|---|---|---|
| NAB experiment | `expA.py` | `A_results.csv` | Tables 3, 4 |
| SKAB experiment | `expA2.py`, `expA2w.py` (window sensitivity) | `A2_results.csv`, `A2_w32/w128_results.csv` | Tables 3, 4 |
| UCR experiment | `expA3.py` (30 to 90 min) | `A3_results.csv`, `A3_random_seeds.csv` | Tables 3, 4 |
| Registered analyses | `analyze.py`, `analyzeA2.py`, `analyzeA3.py` | `A2_primary.txt`, `A3_primary.txt` | Table 4 |
| Random scorer, 100 seeds | `expA_seeds.py` | `A_seeds_random.csv` | Table 3 |
| Effect sizes | `expA_effects.py` | `A_effects.csv` | Section 5.5 |
| Trained MLP forecaster | `det_mlp.py`, `expA_mlp.py` | `A_mlp_results.csv` | Section 5.5 |
| Saved scores for later steps | `expA_save_scores.py` | `scores_*.npz` (not tracked) | |
| Label-free thresholds | `expA_thresholds.py` | `A_thresholds.csv` | Section 5.5 |
| Coverage experiment (H7) | `expA3_crop.py` | `A7_crop_results.csv`, `A7_primary.txt` | Table 4, Fig. 5, Section 5.4 |
| Official VUS-PR | `expA_vus_official.py`, `expA3_vus_official.py` | `A_vus_official.csv`, `A3_vus_official.csv` | Section 5.5 |
| Random-scorer ceiling, Eq. (1)-(2) | `eq_random_ceiling.py` | printed (0.66, 0.95, 0.99) | Section 3, 5.4 |
| Figures | `figs_paper.py` | `../figures/*.png` | earlier drafts of Figs. 1 to 5 (see below) |

The figures as printed in the paper are in `figures/paper_pdf/` (`fig1_pipeline`, `fig2_gaps`, `fig3_ranks`, `fig4_winners`, `fig5_crop` are Figs. 1 to 5). They were redrawn from the same result files in `out/`; the PNG files in `figures/` are the earlier drafts produced by `figs_paper.py`.

`metr.py` holds the four measures and the point-adjustment routine.

### Independent rerun check

`check_ucr_rerun.py <folder with the 250 UCR .txt files> 250` recomputes all 250 UCR series for the nine scorers and
compares them with `out/A3_results.csv`. The log of this check is in `out/ucr_rerun_check_250_series.txt`
(maximum absolute difference 0.0 on every measure).

Note: some code comments are written in Vietnamese.

## Data licences

NAB, SKAB and the UCR archive remain under the terms set by their authors. Please cite the original papers when using them.
