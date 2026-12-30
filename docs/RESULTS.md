# Results

I picked settings using three SoccerNet-GSR validation clips (2,250 frames). Then I scored six other
clips, the test clips (4,500 frames), once on December 29, 2026. The raw numbers are in
`backend/analysis/`.

| Step | Measure | Validation | Test |
| --- | --- | --- | --- |
| Pitch position | Median error | 0.88 m | 0.80 m |
| | 9 in 10 positions are within | 3.37 m | 2.92 m |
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
  frames where PnLCalib worked out the camera. The rest reuse the last camera, for up to half a second.
- Team scores use the labelled player boxes (9,499 on the test clips), so they do not count mistakes
  from the detection and tracking steps.
- A ball position counts as correct within 15 pixels of the label. 287 of the 1,883 test positions were
  filled in between detections.

## What I compared

**Pitch.** I started with a YOLO model that finds known points on the pitch. Its median error was
5.51 m on the test clips. I tried several ways to clean up its points, and the best got to 5.26 m on
validation, so I switched to PnLCalib.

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

## Ball experiment

This branch tries three ways to improve the ball step. They are off by default, and I only scored
them on the validation clips.

| Setup | Correct / reported | Reported positions that are right | Labelled balls found |
| --- | --- | --- | --- |
| Default | 940 / 1,154 | 81.5% | 43.4% |
| Drop paths that never move | 940 / 1,047 | 89.8% | 43.4% |
| Same, plus a small network | 943 / 1,050 | 89.8% | 43.6% |

- Dropping still paths helped most. It removed 107 wrong or unlabelled reports, all in SNGS-031, and
  lost no correct ones. It could also hide a real ball left alone at a free kick.
- The small network found only 3 more balls. It trained on 1,062 frames from 45 training clips.
- Running the detector on two halves of the frame found nothing new on SNGS-021 and SNGS-031. On a
  compressed copy of SNGS-041, tiles and the still-path filter together raised the share of balls
  found from 32.5% to 37.2%, but I tuned them on that clip.

Training needs every tenth frame of the 57 training clips, about 2.2 GB:

```powershell
$clips = (python eval/fetch_gsr.py --split train --list) -split " " -like "SNGS-*"
python eval/fetch_gsr.py --split train --stride 10 --sequences $clips
python -m eval.train_small_ball
python vision.py match.mp4 --tiled-ball
python vision.py match.mp4 --small-ball-weights runs/small-ball/small_ball.pt
```

## Match predictions

The model estimates how many goals each team will score from its past results. It trains on four
Premier League seasons (1,520 matches) and is tested on 2025/26 (380 matches). It gets 45.8% of
results right, against 42.6% for always picking the home team. It predicted none of the 104 draws.
Its log loss is 1.046 and its Brier score is 0.630. Both measure how far off the predicted chances
were, so lower is better.
