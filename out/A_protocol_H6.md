# Pre-registration, paper A, third collection (UCR Anomaly Archive)

Written before any score was computed on this collection. After the SHA-256 digest of this file is recorded, no threshold, hypothesis, setting or analysis below is changed. Every hypothesis is reported whether or not it holds, with its number.

## Data
UCR Time Series Anomaly Archive (Wu and Keogh, IEEE TKDE 35(3):2421-2429, 2023), file UCR_TimeSeriesAnomalyDatasets2021.zip from https://www.cs.ucr.edu/~eamonn/time_series_data_2018/, all 250 files in UCR_Anomaly_FullData. The download date and the SHA-256 of the zip are stored in data/ucr/SOURCE.txt.
Each file holds one univariate series. The file name gives the end of the training part and the first and last index of the single labelled anomaly (indices counted from 1, both ends inclusive).

## Preprocessing (fixed)
- Only the part after the training part is scored.
- If that part has more than 20000 points, a block of 20000 points is kept, starting 10000 points before the anomaly (or at the end of the training part, or 20000 points before the end of the series, whichever keeps the block inside the test part and the series).
- A series is dropped only if the anomaly is not fully inside the kept block, and the number of dropped series is reported.

## Scorers, window, measures, thresholds
The eight scorers of code/expA.py plus one trained detector, a multilayer perceptron that forecasts the next point from the previous 64 points (code/det_mlp.py, sklearn MLPRegressor, hidden layers 64 and 32, at most 200 iterations, early stopping on 10% of the training windows, random_state 0, trained on at most 2000 windows of the scored series, score is the absolute forecast error). The real detectors are therefore zscore, iforest_raw, iforest, knn, pca, mp and mlp (seven). Window 64, the four measures, the same oracle thresholds and the same buffer rule for the range-buffered measure (twice the median event length plus 8). No tuning.
Random reference: the registered value uses seed 0 as in expA.py. The primary random reference for H6a to H6d is the expected random score, the mean over seeds 0 to 99 of the random scorer on each series.

## Unit and statistics
Unit of analysis: the series (up to 250). Bootstrap: 2000 resamples of series, generator seed 0, one-sided 95% bound. Paired tests: Wilcoxon signed-rank, one-sided. Significance level alpha = 0.05 for every test. Holm correction only where stated.

## Hypotheses
H6a  Under the range-buffered PR area, the best real detector (highest mean among the seven real detectors) exceeds the expected random score by at least 0.05 (lower 95% bootstrap bound of the mean difference above 0.05).
H6b  Under adjusted F1, the best real detector exceeds the expected random score by more than 0.05 (lower 95% bootstrap bound of the mean difference above 0.05). This is the opposite of H1 and tests the claim that point adjustment stops hiding the gap when labelled events are short.
H6c  Under the range-buffered PR area, the expected random score is below each of the seven real detectors (paired Wilcoxon, one-sided, Holm over 7, alpha 0.05).
H6d  Under the range-buffered PR area, the matrix profile beats the level-only scorer (paired Wilcoxon, one-sided, alpha 0.05). This tests whether a collection built to avoid triviality removes the advantage of a level-only rule.
H6e  The Kendall tau between the ranking of the 9 scorers by mean adjusted F1 and by mean range-buffered PR area is above 0 (lower 95% bootstrap bound above 0). This tests whether the two measures agree again when events are short.

## Secondary, not hypotheses
Results with the registered seed 0 random scorer, the official VUS-PR code and per-series winners are reported as secondary analyses.
