# Graph Report - SoccerVisualDetectionAnalytics  (2026-11-29)

## Corpus Check
- 68 files · ~40,764 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 10 file(s) not represented in the graph (top: .ipynb 5, (none) 2, .csv 2)

## Summary
- 707 nodes · 1303 edges · 32 communities (22 shown, 10 thin omitted)
- Extraction: 93% EXTRACTED · 7% INFERRED · 0% AMBIGUOUS · INFERRED: 92 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `87d44fab`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- numpy
- JerseyNumberDetector
- Game2DRecreator
- Premier League Predictions
- build_game_state
- 2D Pitch Visualizer
- Local Web Server
- EnhancedSoccerDetector
- Database and API Startup
- Architecture and roadmap
- App.tsx
- Model Training
- TypeScript Config
- Event Classifier Rules
- Unified System Overview
- get_game_state
- Master plan: Soccer Visual Detection Analytics + ClutchQ
- Upload and Test Endpoints
- Pipeline Outline Flow
- Event Model and Polling
- add_events_from_video
- process_video_file
- Homography Debug Frame
- Conda Environment
- video_detector.py
- HttpFile
- process_video
- test_event
- game_2d_recreation.py
- SoccerAPIClient
- Phase 1 – Clean up (2026-11-28)

## God Nodes (most connected - your core abstractions)
1. `transform_points()` - 26 edges
2. `EnhancedSoccerDetector` - 23 edges
3. `Pitch2DVisualizer` - 19 edges
4. `run_video()` - 19 edges
5. `estimate_homography()` - 18 edges
6. `Game2DRecreator` - 16 edges
7. `JerseyNumberDetector` - 16 edges
8. `compilerOptions` - 16 edges
9. `Master plan: Soccer Visual Detection Analytics + ClutchQ` - 14 edges
10. `3. Codebase map and the graphify knowledge graph` - 14 edges

## Surprising Connections (you probably didn't know these)
- `5.1 Evaluation (validation run completed)` --references--> `get_player_team()`  [INFERRED]
  docs/MASTER_PLAN.md → backend/process_video.py
- `5.7 Radar and Voronoi views` --references--> `run_video()`  [INFERRED]
  docs/MASTER_PLAN.md → backend/vision.py
- `Phase 2 – progress (2026-11-29, in progress)` --references--> `run_video()`  [INFERRED]
  docs/PROGRESS.md → backend/vision.py
- `3. Codebase map and the graphify knowledge graph` --references--> `SoccerAPIClient`  [INFERRED]
  docs/MASTER_PLAN.md → backend/api_client.py
- `3. Codebase map and the graphify knowledge graph` --references--> `EventClassifier`  [INFERRED]
  docs/MASTER_PLAN.md → backend/classifier.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Target pipeline: detection, tracking, homography feed game-state service for frontend** — docs_architecture_yolo_detection, docs_architecture_bytetrack, docs_architecture_homography, docs_architecture_game_state_service, frontend_components_pitstoppredictor [EXTRACTED 0.95]
- **Vision pipeline stages: keypoints, tracking, team split, projection, radar/Voronoi** — docs_pipeline_pipeline_outline_keypoint_detector, docs_pipeline_pipeline_outline_bytetrack, docs_pipeline_pipeline_outline_team_assignment, docs_pipeline_pipeline_outline_line_projection, docs_pipeline_pipeline_outline_radar_voronoi [EXTRACTED 0.95]
- **Broadcast video to pitch-control analytics pipeline** — docs_pipeline_outline_flow_source_video, docs_pipeline_outline_flow_object_detection, docs_pipeline_outline_flow_tracking, docs_pipeline_outline_flow_team_assignment, docs_pipeline_outline_flow_players_projection, docs_pipeline_outline_flow_voronoi_diagram [EXTRACTED 1.00]
- **Pitch keypoints enabling 2D projections** — docs_pipeline_outline_flow_source_video, docs_pipeline_outline_flow_keypoints_detection, docs_pipeline_outline_flow_lines_projection, docs_pipeline_outline_flow_players_projection, docs_pipeline_outline_flow_ball_tracking, docs_pipeline_outline_flow_voronoi_diagram [INFERRED 0.85]
- **Premier League Poisson prediction experiment (data, model, report)** — backend_data_premier_league_readme_season_csvs, backend_premier_league_predictions, backend_analysis_premier_league_report_poisson_model, backend_analysis_premier_league_report_metrics [INFERRED 0.85]

## Communities (32 total, 10 thin omitted)

### Community 0 - "numpy"
Cohesion: 0.05
Nodes (43): ap_pr(), ball_for(), cached(), eval_ball(), eval_detection(), eval_pitch(), eval_teams(), iou() (+35 more)

### Community 2 - "Game2DRecreator"
Cohesion: 0.17
Nodes (3): Game2DRecreator, main(), 3. Codebase map and the graphify knowledge graph

### Community 3 - "Premier League Predictions"
Cohesion: 0.06
Nodes (30): Premier League prediction baseline report, Dixon-Coles calibration, Baseline metrics: 45.8% accuracy vs 42.6% majority, log loss 1.046, Brier 0.630, Independent Poisson attack/defense model with five-match shrinkage, Sealed 2526 test season holdout (train 2122-2425), Premier League match data README, DataHub English Premier League dataset (ODC-PDDL 1.0), Five season CSVs (season-2122 to season-2526, 380 matches each) (+22 more)

### Community 4 - "build_game_state"
Cohesion: 0.13
Nodes (13): build_game_state(), ev(), GameStateTests, 2026-11-28/29 · Consolidation and Phase 1, 2026-11-29 · §5.2 validation and training setup, 2026-11-29 · Phase 2 setup and §5.1, 2026-11-29 · Shared handoff, Integration work still open (+5 more)

### Community 5 - "2D Pitch Visualizer"
Cohesion: 0.10
Nodes (3): main(), Pitch2DVisualizer, animate()

### Community 6 - "Local Web Server"
Cohesion: 0.11
Nodes (6): ensure_dirs(), main(), ReusableTCPServer, SoccerHandler, trigger_processing(), backend/ (vision, predictions, events, APIs)

### Community 8 - "Database and API Startup"
Cohesion: 0.14
Nodes (4): get_db(), init_db(), MySQL events table, lifespan()

### Community 9 - "Architecture and roadmap"
Cohesion: 0.06
Nodes (38): Project handoff, backend requirements.txt, fastapi / uvicorn / python-multipart, opencv-python, pytesseract (OCR), roboflow, conda env soccerpy311 (Python 3.11), sqlalchemy / pymysql (+30 more)

### Community 10 - "App.tsx"
Cohesion: 0.05
Nodes (61): ActiveTab, App(), EarnSection(), EarnSectionProps, LineList(), LineListProps, PitStopPredictor(), PitStopPredictorProps (+53 more)

### Community 12 - "TypeScript Config"
Cohesion: 0.12
Nodes (16): compilerOptions, allowImportingTsExtensions, allowJs, experimentalDecorators, isolatedModules, jsx, lib, module (+8 more)

### Community 14 - "Unified System Overview"
Cohesion: 0.17
Nodes (7): Unified soccer analytics system README, Unified API endpoints (upload_video, analyze_video, add_events, polling, matches events), Rule-based event classification (goals, shots, cards, substitutions), Live event polling, YOLO model files (player.pt, ball.pt, field.pt), Video analysis (players, ball, field detection), .env configuration (DATABASE_URL, ROBOFLOW_API_KEY, SOCCER_API_KEY)

### Community 15 - "get_game_state"
Cohesion: 0.22
Nodes (4): get_game_state(), get_match_events(), get_polling_status(), root()

### Community 16 - "Master plan: Soccer Visual Detection Analytics + ClutchQ"
Cohesion: 0.06
Nodes (33): BallTrackingTests, track_ball(), 0. The goal in one paragraph, 10. Workflow per work session, 11. Commit and push commands for the owner (template), 12. Sources, 1. Rules for whoever continues (from the owner), 2. Where things stand (2026-11-29) (+25 more)

### Community 17 - "Upload and Test Endpoints"
Cohesion: 0.20
Nodes (4): add_events_from_video(), MatchEventRequest, stop_polling(), upload_video()

### Community 18 - "Pipeline Outline Flow"
Cohesion: 0.31
Nodes (10): Ball Tracking (pitch trajectory), Keypoints Detection (pitch), Lines Projection, Object Detection, Soccer Analytics Pipeline Outline Flow, Players Projection (2D pitch), Source Video, Team Assignment (+2 more)

### Community 19 - "Event Model and Polling"
Cohesion: 0.25
Nodes (4): Event, process_match_events(), start_polling(), poll_loop()

### Community 20 - "add_events_from_video"
Cohesion: 0.22
Nodes (4): analyze_video(), EventResponse, PollingStatus, VideoAnalysisResult

### Community 21 - "process_video_file"
Cohesion: 0.29
Nodes (3): draw_detections_on_frame(), load_video_models(), process_video_file()

### Community 22 - "Homography Debug Frame"
Cohesion: 0.47
Nodes (6): Homography debug frame 0000 (broadcast + top-down pitch), Broadcast frame with player boxes and ground-contact anchors (PSG vs RMA, 03:52), Calibration RMSE 1.82m, inliers 5/6, Image-to-pitch homography projection, Detected pitch keypoints (green dots on lines/corners), Top-down 2D pitch map with projected players (blue dots)

### Community 23 - "Conda Environment"
Cohesion: 0.40
Nodes (4): channels, dependencies, pip, name

### Community 24 - "video_detector.py"
Cohesion: 0.07
Nodes (10): assign_teams_stable(), classify_goalie(), classify_referee(), get_player_team(), main(), process_video(), assign_teams_stable(), get_player_team() (+2 more)

### Community 31 - "Phase 1 – Clean up (2026-11-28)"
Cohesion: 0.15
Nodes (13): §5.1 validation on SoccerNet-GSR (2026-11-29), §5.2 · Pitch reference, input geometry and pose labels (2026-11-29), Corrections to earlier claims, Decisions needed, Known issues carried forward, Not verified, Phase 1 – Clean up (2026-11-28), Phase 2 – plan (awaiting approval, 2026-11-28) (+5 more)

## Knowledge Gaps
- **21 isolated node(s):** `BASEBALL`, `FOOTBALL`, `SOCCER`, `BASKETBALL`, `LOW` (+16 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 279 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **10 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `3. Codebase map and the graphify knowledge graph` connect `Game2DRecreator` to `numpy`, `JerseyNumberDetector`, `build_game_state`, `2D Pitch Visualizer`, `EnhancedSoccerDetector`, `Event Classifier Rules`, `Master plan: Soccer Visual Detection Analytics + ClutchQ`, `Event Model and Polling`, `video_detector.py`, `HttpFile`, `SoccerAPIClient`?**
  _High betweenness centrality (0.158) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `transform_points()` (e.g. with `3. Codebase map and the graphify knowledge graph` and `Reference diagnostic and evaluation protocol`) actually correct?**
  _`transform_points()` has 2 INFERRED edges - model-reasoned connections that need verification._
- **What connects `BASEBALL`, `FOOTBALL`, `SOCCER` to the rest of the system?**
  _21 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `numpy` be split into smaller, more focused modules?**
  _Cohesion score 0.050505050505050504 - nodes in this community are weakly interconnected._
- **Why does `Game-state service (phase, score, clock, outcome probabilities)` connect `Architecture and roadmap` to `Database and API Startup`, `App.tsx`?**
  _High betweenness centrality (0.135) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `EnhancedSoccerDetector` (e.g. with `Game2DRecreator` and `3. Codebase map and the graphify knowledge graph`) actually correct?**
  _`EnhancedSoccerDetector` has 2 INFERRED edges - model-reasoned connections that need verification._
- **Should `JerseyNumberDetector` be split into smaller, more focused modules?**
  _Cohesion score 0.1380952380952381 - nodes in this community are weakly interconnected._