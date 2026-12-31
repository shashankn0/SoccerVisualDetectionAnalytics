# Soccer Visual Detection Analytics

This project turns broadcast soccer video into player and ball positions on a pitch map. It also has
a match event API, a fan app that reads from it, and a small model that predicts Premier League
results.

## How it works

`backend/vision.py` runs each video through these steps:

1. YOLO finds the players, goalkeepers, referees and ball in every frame.
2. BoT-SORT follows each person between frames. IDs start over when the camera cuts.
3. Shirt color splits the players into two teams.
4. PnLCalib works out the camera position from the pitch lines, which gives each player a position in
   meters. It runs on every 10th frame. I line its answer up with the white paint, then follow the
   camera's movement until the next one.

It writes a CSV of positions and a video with the detections, a top-down map and a Voronoi view of
the space each team controls.

## Results

I scored the pipeline on six SoccerNet clips (4,500 frames) that I did not use for tuning.

| Step | Result |
| --- | --- |
| Pitch position | 0.45 m median error, with 94.2% of frames mapped |
| Tracking | 0.452 on HOTA, a 0 to 1 tracking score. ByteTrack got 0.366 |
| Teams | 96.7% of player crops correct |
| Ball | 75.4% of the positions it reports are right, and it finds 35.2% of the labelled balls |

The ball is the weak spot: it is found in about a third of the frames, which is too few to estimate
possession. The match model picks 45.8% of results correctly, against 42.6% for always picking the
home team, and it never predicts a draw.

[docs/RESULTS.md](docs/RESULTS.md) has the sample sizes and what I tried along the way.

## Run it

[docs/SETUP.md](docs/SETUP.md) covers the Python environment and model files. From `backend/`:

```powershell
python vision.py match.mp4              # results go to processed_videos/
python api.py                           # http://127.0.0.1:8000/docs
python premier_league_predictions.py
python -m unittest discover -s tests -t .
```

From `frontend/`:

```powershell
npm install
npm run dev                             # http://localhost:3000
```

The API has no login, so it only accepts connections from your own computer. The fan app uses mock
vendors and wait times, and makes up match events unless `GAME_STATE_URL` points at the API.

## Credits

The fan app started from [ClutchQ](https://github.com/srikarvangala02/ClutchQ). The YOLO weights come
from [roboflow/sports](https://github.com/roboflow/sports), pitch calibration from
[PnLCalib](https://github.com/mguti97/PnLCalib), and the labelled clips from SoccerNet-GSR.
