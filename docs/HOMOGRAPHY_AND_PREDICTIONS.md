# Homography and Premier League prediction baseline

## What is implemented

The homography path uses six labeled pitch landmarks, OpenCV RANSAC fitting, metric reprojection errors, and the bottom-center of each player bounding box as the ground-contact point. The previous implementation mapped arbitrary Hough-line intersections to the four full-pitch corners and used box centers, which could produce plausible-looking but physically invalid coordinates.

The sample output is [analysis/homography_frame_0000.jpg](../backend/analysis/homography_frame_0000.jpg). All 23 frame-0 detections project inside the 105 x 68 m pitch. The fit has 5/6 RANSAC inliers and 1.82 m reprojection RMSE across all six labeled points. This is fit error, not an independently labeled test-set error.

The supplied clip is PSG vs. Real Madrid at the 2025 FIFA Club World Cup. It is not Premier League footage. Its broadcast camera pans and zooms, so the included calibration is intentionally valid only for frame 0. Applying one matrix to the whole clip would be incorrect.

## Reproduce the bird's-eye frame

Run the commands in this document from `backend/` with the `soccerpy311` env active.

```powershell
python homography_demo.py
```

Outputs:

- `analysis/homography_frame_0000.jpg`: side-by-side broadcast and pitch view
- `analysis/homography_frame_0000.csv`: image anchors and projected meter coordinates

To use the calibration in the detector for its valid frame range:

```powershell
$env:PITCH_CALIBRATION = "calibrations/videoplaybacktest_frame_0000.json"
python video_detector.py
```

## Five-season prediction experiment

The project now contains 1,900 completed Premier League matches from 2021/22 through 2025/26. The CSVs come from DataHub's ODC-PDDL-licensed English Premier League dataset. The model trains team home/away attack and defense strengths on the first four seasons and evaluates once on the sealed 2025/26 season.

```powershell
python premier_league_predictions.py
```

Results on 380 held-out matches:

- 1X2 accuracy: 45.8%
- always-home-win baseline: 42.6%
- multiclass log loss: 1.046
- multiclass Brier score: 0.630

The baseline does not predict draws as its maximum-probability class. That limitation is visible in the generated confusion matrix and should be addressed with Dixon-Coles low-score correction or a calibrated 1X2 model before claiming a production predictor.

Outputs:

- `analysis/premier_league_predictions_2526.csv`: per-match probabilities and expected goals
- `analysis/premier_league_metrics.json`: machine-readable evaluation
- `analysis/premier_league_report.md`: short experiment report

## Defensible resume bullets

- Implemented a RANSAC-based broadcast-to-pitch homography pipeline using manually labeled field landmarks and player ground-contact points, projecting YOLO detections into metric coordinates with visible reprojection-error and inlier diagnostics.
- Built and evaluated a leakage-safe Poisson match-outcome baseline across 1,900 Premier League matches, improving held-out 1X2 accuracy from a 42.6% majority baseline to 45.8% while reporting log loss, Brier score, and model limitations.

## Highest-value next work

1. Label pitch keypoints across camera poses and train a keypoint detector; recompute homography per frame or camera segment.
2. Detect camera cuts and reject stale calibrations after pans/zooms.
3. Add independently labeled pitch landmarks for true out-of-sample homography error.
4. Combine pitch coordinates with stable ByteTrack IDs to estimate speed, team shape, pitch control, and transitions.
5. Add Dixon-Coles correction and rolling within-season updates to the match model, then compare through walk-forward validation.
