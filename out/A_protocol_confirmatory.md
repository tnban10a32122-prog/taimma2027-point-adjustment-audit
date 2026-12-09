# Pre-registration, paper A confirmatory run (written 05/12/2026 before any score was computed on the new data)

Data: SKAB (Katser and Kozitsin), 33 labelled recordings from the authors' GitHub repository (valve1 16, valve2 4, other 13), 8 sensor channels each, anomaly column as the label.
Unit of analysis: recording (score averaged over the 8 channels, each channel scored as a univariate series).
Scorers, window, measures and oracle thresholds: identical to code/expA.py (no tuning, no change after seeing data).
Measures per scorer: best F1, adjusted F1 (point adjustment), AUC-PR, range-buffered PR area (VUS-style, own implementation).

H1  Under adjusted F1 the best real detector exceeds the random scorer by less than 0.05 (mean over recordings, one-sided bootstrap of the mean difference, upper 95% bound below 0.05).
H2  Kendall tau between the ranking of the 8 scorers by mean adjusted F1 and by mean range-buffered PR area is below 0.5 (bootstrap over recordings, upper 95% bound below 0.5).
H3  Under range-buffered PR area the random scorer is below each of the 6 real detectors (paired Wilcoxon, one-sided, Holm over 6).
H4  Raw-value isolation forest beats normalised isolation forest under range-buffered PR area (paired Wilcoxon, one-sided).
H5  The level-only scorer beats the random scorer under range-buffered PR area (paired Wilcoxon, one-sided).
H1 to H5 are separate families, except H3 (Holm over 6). Results are reported whether or not they hold.
