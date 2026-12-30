# Setup

Tested on Windows 11 with Python 3.11, Node 24 and an RTX 3050. `vision.py` needs an NVIDIA GPU with
driver 560 or newer.

## Python

From `backend/`:

```powershell
conda create -y -n soccerpy311 --override-channels -c conda-forge python=3.11 pip
conda activate soccerpy311
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu126 torch==2.14.1+cu126 torchvision==0.29.1+cu126 -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```

The last command should print `True`.

## Model files

Put the three YOLO files in `backend/models/`. The download links are in `examples/soccer/setup.sh` in
[roboflow/sports](https://github.com/roboflow/sports). You do not need a Roboflow account.

The SHA-256 values let you check that you have the same files I used (`Get-FileHash models/football-ball-detection.pt`).

| File | SHA-256 |
| --- | --- |
| `football-ball-detection.pt` | `678fbad05134f19c5094cb8d273812ec9c6691228180d46832551ecf99ed2912` |
| `football-pitch-detection.pt` | `28f68f7c4056d6d9b137efd2e7ab5f3c494039380c63831649126ced25628b36` |
| `football-player-detection.pt` | `75b09c377fbf9d0791d23f6cfb689f5aed6eaa43a6818bd1fb884cf7507fffaf` |

PnLCalib is optional, but the results in the README depend on it. The download is about 506 MB:

```powershell
git clone https://github.com/mguti97/PnLCalib.git models/PnLCalib
git -C models/PnLCalib checkout 42088864170f75ea02e76d20e9a9a1db59edb3e3
python -m pip install shapely==2.0.7
curl.exe --fail --location --output models/SV_kp https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_kp
curl.exe --fail --location --output models/SV_lines https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_lines
```

Licenses: the YOLO weights are AGPL-3.0, the PnLCalib code is GPL-2.0 or later, and its weights are
CC BY 4.0.

## Settings

Copy `backend/.env.example` to `backend/.env`. Every value is optional:

- `DATABASE_URL`: defaults to a local SQLite file. Delete a `soccer_analytics.db` made before
  December 29, 2026, because the event table changed.
- `SOCCER_API_KEY`: a football-data.org key for following live matches. The free plan only has delayed scores.
  Goals, cards and substitutions need a plan with [deep data](https://www.football-data.org/pricing).

For the fan app, `frontend/.env.local` can hold `GEMINI_API_KEY` and `GAME_STATE_URL`, for example
`http://127.0.0.1:8000/game-state?match_id=1&home_team=Arsenal`. `home_team` only matters for
events you add yourself, and has to match their team name exactly.

To follow a live match, start the API and tell it which football-data.org match to read:

```powershell
Invoke-RestMethod -Method Post "http://127.0.0.1:8000/polling/start?match_id=330299"
```

## Match data

`premier_league_predictions.py` reads `season-2122.csv` to `season-2526.csv` from
`backend/data/premier_league/`. They come from the
[DataHub Premier League dataset](https://datahub.io/football/english-premier-league) (public domain).

## Evaluation data

To score the pipeline yourself, download the labelled validation clips from SoccerNet and run both
scripts:

```powershell
python eval/fetch_gsr.py --split valid --sequences SNGS-021 SNGS-031 SNGS-041
python eval/evaluate.py --split valid
python -m pip install trackeval==1.3.0
python -m eval.tracking
```
