# Results

I picked settings using three SoccerNet-GSR validation clips (2,250 frames). Then I scored six other
clips, the test clips (4,500 frames), on December 29, 2026. I improved the pitch step after that,
again without tuning on the test clips, and scored it again on December 31. The raw numbers are in
`backend/analysis/`.

| Step | Measure | Validation | Test |
| --- | --- | --- | --- |
| Pitch position | Median error | 0.57 m | 0.45 m |
| | 9 in 10 positions are within | 2.10 m | 1.72 m |
| | Frames mapped | 97.9% | 94.2% |
| Tracking | HOTA | 0.513 | 0.452 |
| | IDF1 | 0.606 | 0.524 |
| | Times a person changed ID | 237 | 453 |
| Teams | Player boxes correct | 95.9% | 96.7% |
| | Players correct over a clip | 61 of 61 | 119 of 121 |
| Ball | Reported positions that are right | 81.5% | 75.4% |
| | Labelled balls found | 43.4% | 35.2% |

How to read these:

- HOTA and IDF1 go from 0 to 1, and higher is better. HOTA covers finding people and keeping their IDs.
  IDF1 is mostly about keeping the same ID on the same person.
- Pitch error comes from 58,783 labelled foot positions on the test clips. Only 5,864 of them are in
  frames where PnLCalib worked out the camera. The rest carry the last camera forward, for up to half a
  second.
- Team scores use the labelled player boxes (9,499 on the test clips), so they do not count mistakes
  from the detection and tracking steps.
- A ball position counts as correct within 15 pixels of the label. 287 of the 1,883 test positions were
  filled in between detections.

## What I compared

**Pitch.** I started with a YOLO model that finds known points on the pitch. Its median error was
5.55 m on the test clips. I tried several ways to clean up its points, and the best got to 5.26 m on
validation, so I switched to PnLCalib.

PnLCalib is slow, so it only runs on every 10th frame. At first the frames in between reused the same
camera, even while it was moving. I fixed that in two steps:

| Test clips | Median error | 9 in 10 within |
| --- | --- | --- |
| Reuse the last camera | 0.80 m | 2.92 m |
| Follow the camera's movement between frames | 0.50 m | 1.78 m |
| Also line the camera up with the white paint | 0.45 m | 1.72 m |

Both steps helped on all six clips. One clip, SNGS-141, still has a bad tail: 1 in 10 of its positions
is more than 4.5 m off. The scores for each clip are in `phase2_metrics_test.json`.

**Tracking.** I picked BoT-SORT because it beat ByteTrack on the validation clips. On the test clips
ByteTrack got a HOTA of 0.366 and changed IDs 1,685 times.

**Teams.** I compared shirt color with SigLIP, a model that turns each player image into numbers
that can be grouped. Learning from only the first 100 frames of each clip, shirt color got the
scores in the table and SigLIP got 84.4% on validation and 77.6% on test. SigLIP needs to see the
whole clip to do well: 94.5% and 91.8%, scored on more of each clip. Shirt color is the default, and
`--team-method siglip` switches.

**Ball.** Taking the best guess in each frame, 53.9% of the reported positions were right and 32.7%
of the balls were found on the test clips. Only keeping positions that form a believable path gave
the numbers in the table. The settings I tried are in `ball_variants_valid.json`.

**People.** The standard YOLOv8s model found people slightly better than the soccer one (0.854
against 0.767 on AP50, a 0 to 1 detection score), but it cannot tell players, goalkeepers and
referees apart.

## Match predictions

The model estimates how many goals each team will score from its past results. It trains on four
Premier League seasons (1,520 matches) and is tested on 2025/26 (380 matches). It gets 45.8% of
results right, against 42.6% for always picking the home team. It predicted none of the 104 draws.
Its log loss is 1.046 and its Brier score is 0.630. Both measure how far off the predicted chances
were, so lower is better.
