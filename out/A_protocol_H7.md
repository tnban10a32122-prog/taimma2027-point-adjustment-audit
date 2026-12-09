# Pre-registration, paper A, controlled coverage experiment on the UCR collection (H7)

Written before any result of this experiment was computed. The UCR scores themselves were already seen in the H6 run. After the SHA-256 digest of this file is recorded, nothing below is changed, and every hypothesis is reported whether or not it holds.

## Question
Across NAB, SKAB and UCR, the gap between the best real detector and a random scorer under adjusted F1 is small where labelled events cover a large share of a series and large where they cover a small share. The three collections differ in many ways at once. This experiment changes only the share of the evaluated window that is labelled anomalous, on the same series, the same labels and the same scores.

## Design
- Series: the 250 UCR series and the 20000-point blocks of the H6 run (code/expA3.py), each with its single labelled anomaly of length l.
- Scores: the nine scorers of the H6 run (eight scorers of code/expA.py plus the MLP of code/det_mlp.py), computed once on the full block and then fixed (out/scores_UCR.npz from code/expA_save_scores.py).
- Coverage levels: original (no crop), 1%, 5%, 10%, 20%, 35%.
- Crop rule: for a target coverage c the evaluated window has length n_c = min(block length, max(256, round(l / c))), is centred on the anomaly and shifted only as far as needed to stay inside the block. Labels and scores are sliced from the full block, so labels stay exactly as published and scores are not recomputed. If the original coverage is already above c, the full block is used. The achieved median coverage at each level is reported.
- Random reference: the expected random score, the mean over seeds 0 to 19 of a uniform random scorer drawn on the evaluated window.
- Measures: adjusted F1 (point adjustment) and AUC-PR, both computed exactly as in code/metr.py with the same oracle thresholds. AUC-PR is the control, because it has no point adjustment and no buffer.
- Gap at a level: mean over series of the best real detector (highest mean among zscore, iforest_raw, iforest, knn, pca, mp, mlp at that level) minus the mean of the expected random score.
- Statistics: unit is the series, 2000 bootstrap resamples of series with generator seed 0, the best detector re-chosen inside every resample, one-sided 95% bounds, alpha = 0.05.

## Hypotheses
H7a  Under adjusted F1 the gap at 35% coverage is smaller than the gap at the original coverage (upper 95% bootstrap bound of gap35 minus gap0 below 0).
H7b  Under adjusted F1 the gap at 35% coverage is below 0.05 (upper 95% bootstrap bound below 0.05), which would reproduce on UCR the first registered hypothesis of the SKAB run.
H7c  Under AUC-PR the gap at 35% coverage stays above 0.05 (lower 95% bootstrap bound above 0.05), which would show that the shrinking gap is specific to point adjustment.

## Secondary, not hypotheses
The gap and the rank of the random scorer at every coverage level under both measures, the share of real detectors whose adjusted F1 is below the expected random score on each series, and the same curves for each detector.
