# Premier League prediction baseline

- Model: independent Poisson team attack/defense strengths with five-match shrinkage
- Training seasons: 2122, 2223, 2324, 2425 (1520 matches)
- Sealed test season: 2526 (380 matches)
- 1X2 accuracy: 45.8%
- Majority-class baseline (H): 42.6%
- Multiclass log loss: 1.046
- Multiclass Brier score: 0.630
- Predicted result counts (H/D/A): 250/0/130

The model uses only pre-match team identities and results from earlier seasons. It does not use bookmaker odds or any fields recorded during the held-out match.

The maximum-probability baseline does not select draws on this holdout. That is a known limitation of an independent-Poisson baseline and a concrete target for Dixon-Coles calibration or a separately calibrated 1X2 classifier.
