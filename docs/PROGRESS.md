# Progress

Read this first in a new session, together with [ARCHITECTURE.md](ARCHITECTURE.md) and [SETUP.md](SETUP.md).

## Where things stand

- Branch: `main` only (phase1-cleanup merged 2026-11-29). History rewritten 2026-11-29 to redact the old key and drop Claude co-author lines; the owner must `git push --force-with-lease origin main` once.
- Env: conda `soccerpy311` (Python 3.11.18, torch 2.14.1+cu126, CUDA on the RTX 3050) at `C:\Users\snell\miniconda3\envs\soccerpy311`.
- Secrets: `backend/.env` (gitignored) holds `ROBOFLOW_API_KEY` and `DATABASE_URL=sqlite:///./soccer_analytics.db`. The Roboflow key there is the **old, leaked** one. It still works, and it is still visible in public GitHub history (commit `0b158bf`). Rotate it and paste the new value into `backend/.env`. No commit contains a key.
- Phase 1 done and merged. Phase 2 in progress; the full handoff plan for every phase is [MASTER_PLAN.md](MASTER_PLAN.md).
- Visual status page: claude.ai artifact "Soccer Analytics Status" (https://claude.ai/artifact/ABLfY4oGutnotrKiDscvAo), built from `docs/status/index.html`. Update and republish it at every phase boundary, before the next phase starts.

## Phase 1 – Clean up (2026-11-28)

### What changed
| Commit (after the 2026-11-29 rewrite) | Change |
|---|---|
| `6397856` | Checkpoint: `backend/` + `frontend/` (ClutchQ `2df07a1`) + `docs/` layout. Stopped tracking `football-players-detection-3/`, `detection_results.csv` and the Premier League CSVs (still on disk, now gitignored) |
| `4f49001` | Removed `enhanced_video_detector.py`, `main.py`, `detection_extractor.py`, `process_video_simple.py`, four print-only test scripts and six stale setup docs. Moved `POST /events/test` from `event_api.py` into `unified_soccer_api.py`, then removed `event_api.py`. Renamed the key-dependent scripts to `check_roboflow_api.py`, `check_roboflow_video.py` and `check_sports_package.py` |
| `5f0586d` | Notebook paths now resolve from `backend/notebooks/` |
| `bdf3359` | `environment.yml` pins CUDA 12.6 torch. Default sample video is now `uploads/videoplaybacktest.mp4` (the old `Downloads\samples` path didn't exist). Added `frontend/package-lock.json` |
| `f208edb` | Security and bug fixes in `server.py` and `unified_soccer_api.py` (below), plus SETUP.md, README, ARCHITECTURE.md and this file |

Fixes found while running things:
- **`server.py` served any file on disk, including `backend/.env`.** `GET /uploads/../.env` returned the Roboflow key, and the server listens on all network interfaces. Uploads could also write outside `uploads/`. The file name is now reduced to its basename in all three places. Verified: those requests now return 404, and an upload named `../x.mp4` lands in `uploads/`.
- **`unified_soccer_api.py` `/upload_video`** had the same write problem. Fixed the same way and verified.
- **`server.py` crashed after processing:** it unpacked two return values from `process_video()`, which returns one. Fixed.

### What ran and the results
All Python runs used `soccerpy311`, from `backend/`.

| Command | Result |
|---|---|
| `python -m unittest test_homography test_premier_league_predictions` | 5/5 pass |
| `python premier_league_predictions.py` | 1,520 training / 380 test matches. Accuracy 45.8% vs 42.6% always-home, log loss 1.046, Brier 0.630, 0 draws predicted. Same as before (differences only in the 17th decimal place) |
| `python homography_demo.py` | 23 detections projected, RMSE 1.82 m, 5/6 inliers. Coordinates within 0.3 mm of the committed output |
| `python process_video.py` | 525 frames in 1 min 51 s → `processed_videos/videoplaybacktest_detected_*.mp4`. Exit 0 |
| `python server.py` | :8082. `/` and video serving work, and upload starts processing. Verified: the background run logged "Processing complete" and wrote the video |
| `python unified_soccer_api.py` (SQLite) | :8000. `/`, `/docs`, `/upload_video`, `/events/test` (stored a goal), `/matches/1/events`, `/polling/status` all respond. `/analyze_video` returns 0 detections, because `models/*.pt` don't exist |
| `python check_roboflow_api.py` | Hosted v20 model found 25 objects on frame 0 (one API call) |
| `npm install`, `npm run build`, `npx tsc --noEmit` | All pass (one chunk-size warning; `/index.css` is referenced but missing) |
| `npm run dev` + browser | **Blank page without `GEMINI_API_KEY`**: `geminiService.ts` throws when the app loads. With a dummy key the UI renders, and the key appears in `dist/assets/*.js` |

I removed my test data afterwards: the test event row in `soccer_analytics.db`, the test uploads, and the `runs/` output.

### Corrections to earlier claims
- The local pipelines don't detect the ball or referees with YOLO. `process_video.py` and `video_detector.py` use the stock COCO `person` class; referees and goalkeepers are guessed from colour and position. The ball is detected only by Roboflow's hosted model (`process_video_roboflow.py`, `check_roboflow_*`, notebooks).
- Pitch mapping is frame-0 only (`valid_frame_range: [0, 0]`), as stated before.

### Not verified
- Notebooks: paths fixed but not executed. The training notebooks need the ball and field datasets, which `dataset_download.ipynb` downloads with the Roboflow key.
- `video_detector.py`, `game_2d_recreation.py`, `pitch_2d_visualizer.py`, `jersey_number_detector.py`, `train_*.py`, `process_video_roboflow.py`, `check_roboflow_video.py`, `check_sports_package.py`: not run.
- Live event polling: no football-data.org key.
- `conda env create -f environment.yml`: fails on this machine at Anaconda's Terms-of-Service check, because the user conda config includes `defaults`. The env was built with the two commands in SETUP.md instead.

### Known issues carried forward
- Hosted Gemini key is inlined into the browser bundle (Phase 3).
- The game page on :8082 shows the oldest processed video, and looks for `2d` videos that are no longer produced.
- `/analyze_video` reports success with 0 detections when models are missing, instead of an error.
- Both `opencv-python` and `opencv-python-headless` are installed (ultralytics pulls in the headless one). Nothing broke, but GUI windows (`cv2.imshow`) may fail.

### Decisions needed
1. Rotate the Roboflow key (you, in Roboflow), then paste the new key into `backend/.env`.
2. Optional: remove the old key from git history (rewrites `main`; needs a force-push).
3. Merge `phase1-cleanup` into `main`, or keep it open while Phase 2 runs.

## Phase 2 – plan (awaiting approval, 2026-11-28)

Sample clip: one continuous shot, 525 frames at 25 fps (21 s), no hard cuts. The camera moves from midfield to the penalty box and zooms in, with a fast pan at frames 446–451.

**Measurement (built first, before any vision change):**
| Part | Hand labels | Metric | Before |
|---|---|---|---|
| Pitch mapping | Pitch landmarks on 21 frames (1/s) | Landmark error in metres after mapping; share of 525 frames mapped | 1/525 frames (frame 0, 1.82 m fit error) |
| Team split | Team per ByteTrack track (~50) | Share of player detections with the right team; jersey colour vs SigLIP | not measured |
| Ball | Ball position or "not visible" every 5th frame (105) | Found within a few px; error of gap-filled positions | no local ball detector |
| Detection | none (13 test images on disk) | mAP for player and ball | not measured |

Tune thresholds on frames 0–262, report on 263–524. A second clip would be a stronger held-out test.

**Build order:** labelling page and evaluate script → per-frame 32-point keypoints + RANSAC, with camera-motion carry-forward ≤0.5 s marked "estimated", otherwise "unmapped" → soccer-trained player/ball detector → SigLIP+UMAP+KMeans vs jersey colour → ball tracking with speed-based outlier removal and marked gap filling → radar/Voronoi video + per-frame positions CSV → before/after report.

**Approvals needed:** download roboflow/sports pretrained weights from Google Drive (player 130 MB, ball 130 MB, pitch keypoints 134 MB; MIT repo, ultralytics AGPL), or use the Roboflow hosted API (credits) or train locally; download SigLIP base (813 MB, Hugging Face); add deps supervision, sports (GitHub), transformers, sentencepiece, protobuf, umap-learn, gdown; labelling full (~1 h) or light (~30 min); commit label JSON or not; second clip or not.

## Phase 2 – progress (2026-11-29, in progress)

Approved by the owner: download the three roboflow/sports models and SigLIP, add the vision dependencies, evaluate on public labelled data instead of hand labelling, commit label files (none needed: SoccerNet-GSR labels stay in the gitignored dataset folder).

Done:
- Evaluation data: SoccerNet-GSR (GPL-3.0) fetched with `eval/fetch_gsr.py` by HTTP range reads: valid SNGS-021/031/041 and test SNGS-116/121/126/131/136/141 at full frame rate (1.8 GB), train all 58 sequences at every 10th frame (2.2 GB).
- Models in `backend/models/`: football-player-detection (YOLOv8x, 4 classes), football-ball-detection (YOLOv8x), football-pitch-detection (YOLOv8x-pose, 32 keypoints).
- New code (uncommitted until the owner commits): `vision.py` (pipeline), `eval/evaluate.py` (grading), `eval/fetch_gsr.py`, `test_vision.py`. All 13 backend unit tests pass.
- Pitch mapping on valid: 94.4% of frames mapped (96.7% with a 0.5 s hold), but median error 8.6 m with the FIFA template (10.3 m with the sports package's template), 7.8% within 2 m. Keypoint identities and orientation checked correct; the error is localisation/domain shift. Not good enough; fix plan in MASTER_PLAN.md section 5.2.

Not run yet: detection, team and ball parts of `eval/evaluate.py`; `vision.run_video()` end to end; anything on the test split (kept untouched for the final report).

## §5.1 validation on SoccerNet-GSR (2026-11-29)

Ran from `backend/` in `soccerpy311` on SNGS-021, 031 and 041.

```powershell
python eval/evaluate.py --split valid --parts detection teams ball
python -m unittest test_vision test_game_state test_homography test_premier_league_predictions
```

Detection used every fifth frame (450 frames, 6,917 people and 434 ball boxes). People AP uses IoU ≥ 0.5. Ball AP uses centre distance ≤ 15 px. Precision and recall below use confidence ≥ 0.3.

| Detector | People AP50 | People precision / recall | Ball AP (15 px) | Ball precision / recall |
|---|---:|---:|---:|---:|
| Stock YOLOv8s | .871 | .927 / .860 | .212 | .772 / .101 |
| Soccer player model | .834 | .801 / .835 | .325 | .657 / .304 |
| Dedicated ball model | — | — | .268 | .596 / .286 |

The soccer player model assigned the correct role to 94.8% of matched people at confidence ≥ 0.3. Detector and keypoint outputs use the existing local cache. SigLIP weights were downloaded once from Hugging Face; inference then ran offline.

Teams used the same 5,970 labelled player crops and 61 ground-truth tracks for both methods. Each clip was clustered independently, with the better of the two cluster-label orders used for each metric. The evaluator now counts each track once after majority voting. Previously it counted every detection on that track. Accuracy with jersey colour was 84.7% per detection and 56/61 (91.8%) per track. SigLIP reached 94.5% and 60/61 (98.4%). These measure team assignment with known boxes and IDs. Detector and tracker errors are outside this comparison.

Ball scoring covered all 2,250 frames, including 2,165 with a ball label. For the two frames with two ball labels, either centre within 15 px counts as a hit for the single reported position. This measures proximity to a labelled ball. The labels in these frames do not identify which ball is in play.

| Dedicated ball model at confidence 0.3 | Precision | Recall |
|---|---:|---:|
| Highest-confidence raw position per frame | 67.0% | 28.6% |
| Tracked, including interpolation | 58.7% | 32.2% |

Of the tracker's 865 detected positions, 616 were correct (71.2%). Of 324 interpolated positions, 82 were correct (25.3%). Settings were unchanged for this comparison. The evaluator now records both counts and uses a distance-based name for ball AP.

The combined run exited 0 and wrote [phase2_metrics_valid.json](../backend/analysis/phase2_metrics_valid.json). The unit suite printed `Ran 18 tests` and `OK`. The graph was refreshed with `graphify update .` from the repository root.

Pending owner approval: §5.2 step 1, checking image-foot and pitch-coordinate conventions and measuring a reference homography on held-out players within validation frames. The official test split, full video pipeline and parameter tuning remain pending.

## §5.2 · Pitch reference, input geometry and pose labels (2026-11-29)

Commands run from `backend/` in `soccerpy311`:

```powershell
python -m eval.pitch_reference
python -m eval.pitch_variants
python eval/evaluate.py --split valid --parts pitch
python -m eval.gsr_pitch_labels
```

On 2,250 validation frames, 2,144 had enough labelled people for a per-frame reference fit and 2,140 passed the held-out median threshold of 0.5 m. RANSAC saw only the fit subset. Across 7,487 held-out person observations, the projected foot had median error 0.0232 m against raw annotations and 0.2229 m against the scored positions (p90 0.1629 and 0.8885 m). These are checks of label consistency. On the passing frames, 14,318 visible, confidently predicted keypoints from the original-aspect baseline had median disagreement of 119.7 px with the inverse reference (p90 403.8 px). Extrapolation away from labelled feet can contribute to that difference. [Per-clip reference metrics](../backend/analysis/pitch_reference_valid.json)

| Pretrained model, 0.5 s hold | Coverage | Median error | p90 |
|---|---:|---:|---:|
| Original input | 96.7% | 8.69 m | 33.27 m |
| Confidence-ordered PROSAC | 96.7% | 10.29 m | 46.34 m |
| Confidence-weighted RANSAC (48 proposals) | 96.7% | 9.23 m | 35.85 m |
| At least 6 inliers | 89.6% | 8.22 m | 22.71 m |
| Projected-corner gate | 24.7% | 8.71 m | 66.57 m |
| Temporal keypoint smoothing | 96.7% | 8.74 m | 33.22 m |
| Square 640 input, restore x/y scales | 99.4% | 6.39 m | 19.51 m |
| Square input and corrected penalty arcs | 99.4% | 5.77 m | 16.83 m |

All fits now reject singular matrices. The last row places four landmarks at the intersections of each penalty arc and the penalty area. With the hold disabled this scored 5.74 m median, 16.13 m p90 and 95.5% coverage. With the hold enabled, 8.1% of scored positions fell within 2 m. The 1,382 held positions had a 7.53 m median and a 69.39 m p90. Dropping landmarks within 1 or 8 pixels of the image edge raised pooled median error to 5.81 and 5.83 m. [Ablations](../backend/analysis/pitch_variants_valid.json) · [Normal evaluator output](../backend/analysis/phase2_metrics_valid.json)

With the hold applied to both methods, comparing only frames mapped by both, median person error changed from 7.12 to 4.69 m on SNGS-021 (737 frames), 10.67 to 6.07 m on SNGS-031 (676), and 10.00 to 10.45 m on SNGS-041 (750).

The local train manifest and filesystem both have 57 sequences, 4,275 frames at stride 10. The converter accepted 3,957 train and 214 of 225 sampled validation frames. Each has one pitch box and 32 ordered landmarks; only finite, visible, camera-facing points get visibility 2. Frames require enough people, a passing held-out fit, and four non-collinear visible template points. Image/label counts, field counts, coordinate ranges and visibility values were checked for all 4,171 pairs. The median accepted image exposes eight landmarks. The data and detailed skip counts live in the ignored `backend/datasets/gsr-pitch-pose/` folder. The full phase evaluation still uses all 2,250 validation frames.

### Training and calibration comparison

`python -m eval.train_pitch --epochs 1` finished in 474.3 s including validation. YOLOv8s-pose reached .0028 pose AP50. Scoring its checkpoint with `python eval/evaluate.py --split valid --parts pitch --pitch-weights runs/pose/gsr_pitch_s/weights/best.pt` mapped 0 of 2,250 frames at 0.5 confidence. Lowering confidence to 0.3 yielded 42.09 m median error at 74% coverage. This pilot used a new pose head and the original landmark template. It establishes the cost of an epoch and the first checkpoint's performance.

`python -m eval.pitch_residuals` used the corrected template and 3,953 training frames from 57 clips across three games. Validation comprised three clips from two other games. Both sources of training targets were derived from the player annotations. Independent checks of the projected template against annotated straight-line intersections gave median differences of 3.87, 4.64 and 3.61 px on SNGS-021, 031 and 041 respectively, using 221, 201 and 127 intersections.

| Pitch method with 0.5 s hold | SNGS-021 median | SNGS-031 median | SNGS-041 median | Pooled median / p90 |
|---|---:|---:|---:|---:|
| Corrected geometry | 4.67 m | 5.12 m | 10.15 m | 5.77 / 16.83 m |
| Fixed per-landmark offsets | 4.64 m | 5.55 m | 11.08 m | 6.47 / 18.28 m |
| Per-landmark regression trees | 4.55 m | 4.40 m | 7.11 m | 5.26 / 19.17 m |

All three mapped 99.4% of frames. Trees increased the fraction of positions within 2 m from 8.1% to 17.8%, but p90 reached 24.38 m on SNGS-021 and 22.10 m on SNGS-031. The runtime keeps the geometry correction. On 225 sampled validation frames an image-based alignment to nearby white pixels lowered measured-only median error from 5.70 to 5.15 m and raised p90 from 16.53 to 17.54 m. [Saved regression results](../backend/analysis/pitch_residuals_valid.json)

The PnLCalib evaluation uses Marc Gutiérrez-Pérez's official single-view detectors and geometric refinement. The upstream repository uses GPL-2.0-or-later and the released weights use CC BY 4.0. The comparison scores the same player feet as the YOLO baseline and keeps model predictions between validation runs. The authors report SoccerNet pretraining, so overlap with the upstream training footage has not been ruled out. [Model and weights](https://github.com/mguti97/PnLCalib#weights) · [Licence](https://github.com/mguti97/PnLCalib/blob/main/LICENSE)

## 2026-11-30 · Pitch selection and ball tracking

`python -m eval.pnl_pitch --stride 10` used 225 camera estimates across 2,250 frames. `python eval/evaluate.py --split valid --parts pitch ball` reproduced the selected settings. The 12-frame hold limit applies independently in each clip. PnLCalib is the video default when its two weights and source are installed. The YOLO fallback maps each frame independently with the same hold limit.

| Pitch method | Coverage | Median | p90 | Positions within 2 m |
|---|---:|---:|---:|---:|
| YOLO with corrected geometry | 99.4% | 5.77 m | 16.83 m | 8.1% |
| PnLCalib every tenth frame | 97.9% | 0.88 m | 3.37 m | 80.1% |

PnLCalib scored 3,386 player positions on measured frames and 30,542 on held frames. Their median errors were 0.61 and 0.91 m. Across the three clips the medians were 0.85, 1.04 and 0.82 m. Coverage was 100%, 93.7% and 100%. These clips come from two validation matches. [Per-clip benchmark, timing and hashes](../backend/analysis/pnl_pitch_valid_stride10.json)

| Ball source and tracker | Precision | Recall | Correct interpolations |
|---|---:|---:|---:|
| Dedicated model, 60 px/frame gate | 58.7% | 32.2% | 82/324 |
| Dedicated model, 40 px/frame gate | 62.2% | 32.9% | 93/294 |
| Player model, 40 px/frame gate | 65.8% | 36.1% | 156/337 |
| Both models, 40 px/frame gate | 61.9% | 40.7% | 140/416 |

The runtime reuses the ball class from the existing player pass and keeps its dedicated ball pass. This recovers ball positions on SNGS-041, where dedicated-only tracking had zero correct reports. Combined tracking reached 44.9% precision and 26.4% recall there. On SNGS-031 recall fell to 62.2% from 65.7%. Across all clips direct tracked positions were correct 73.5% of the time, interpolations 33.7%. The CSV marks interpolations separately. [All ball variants](../backend/analysis/ball_variants_valid.json) · [Normal evaluator output](../backend/analysis/phase2_metrics_valid.json)
