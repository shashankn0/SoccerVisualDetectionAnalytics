# Architecture

```
video       -> vision.py -> positions CSV and annotated video

match feed  -> events/api_client.py -> events/classifier.py -> database
            -> events/game_state.py -> GET /game-state -> fan app
```

The two paths are not connected yet: positions from video do not reach the game state.

## Backend

| Path | What it does |
| --- | --- |
| `vision.py` | The video pipeline: detection, tracking, teams, ball, pitch map and output video |
| `pnl_calibration.py` | Runs PnLCalib every 10th frame. `vision.py` carries the last camera for up to 12 frames |
| `pitch_lines.py` | Lines the camera up with the white paint. Keeps the original if there is too little paint or it would move too far |
| `homography.py` | Converts points in the image to positions on the pitch, and follows the camera between frames |
| `api.py` | FastAPI server for video upload and analysis, match events, live polling and game state |
| `events/` | football-data.org client, event classifier, database tables and game state |
| `premier_league_predictions.py` | Predicts results from how many goals each team usually scores and concedes |
| `eval/` | Scores each step against SoccerNet labels and saves the numbers in `analysis/` |
| `tests/` | Unit tests |

If PnLCalib is not installed, `vision.py` uses a YOLO model that looks for known points on
the pitch, such as the corners of the penalty box. It is much less accurate.

Live polling reads football-data.org and needs an API key. I wrote it from their docs and have not
tested it against a live match. `/polling/status` shows the last feed error.

## Frontend

`App.tsx` holds the tabs and rewards. `components/PitStopPredictor.tsx` polls the game state and asks
Gemini whether now is a good time to leave your seat. The Gemini key is in the page while
`npm run dev` is running, so keep that server local. Production builds leave the key out, which turns
the predictions off.

The original plan for the vision side is in [pipeline/](pipeline/pipeline_outline.md).

## Next

- Find the ball in more frames
- Feed video positions into the game state
- Move the Gemini call to the backend
- Get the match model to predict draws
