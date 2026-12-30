import os
from typing import Dict, List

import requests
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("SOCCER_API_BASE_URL", "https://api.football-data.org/v4")
API_KEY = os.getenv("SOCCER_API_KEY", "")
FEED_ID_PREFIX = "feed-"  # Marks events that each poll replaces, so events added by hand are kept


def match_state(match: Dict) -> Dict:
    """Read the status, clock and score from a football-data.org match"""
    full_time = (match.get("score") or {}).get("fullTime") or {}
    return {
        "status": match["status"],
        "minute": match.get("minute"),
        "home_score": full_time.get("home"),
        "away_score": full_time.get("away"),
    }


def match_events(match: Dict) -> List[Dict]:
    """Turn football-data.org goals, bookings and substitutions into one event list"""
    events = []
    for goal in match.get("goals") or []:
        scorer = goal.get("scorer") or {}
        own_goal = goal.get("type") == "OWN"
        events.append(
            {
                "type": "Goal",
                "minute": goal.get("minute"),
                "team": goal.get("team"),
                "player": scorer,
                "description": f"Own goal: {scorer.get('name')}" if own_goal else "",
            }
        )
    for booking in match.get("bookings") or []:
        events.append(
            {
                "type": "Card",
                "detail": f"{booking.get('card') or ''} card".replace("_", " "),
                "minute": booking.get("minute"),
                "team": booking.get("team"),
                "player": booking.get("player"),
            }
        )
    for change in match.get("substitutions") or []:
        events.append(
            {
                "type": "Substitution",
                "minute": change.get("minute"),
                "team": change.get("team"),
                "player": change.get("playerIn"),
            }
        )
    return [{"id": f"{FEED_ID_PREFIX}{i}", **event} for i, event in enumerate(events)]


class SoccerAPIClient:
    """Client for football-data.org. Failed requests raise requests.RequestException."""

    def __init__(self, base_url: str = None, api_key: str = None):
        self.base_url = base_url or API_BASE_URL
        self.api_key = api_key or API_KEY
        # Match lists leave these details out unless asked
        self.headers = {"X-Unfold-Goals": "true", "X-Unfold-Bookings": "true", "X-Unfold-Subs": "true"}
        if self.api_key:
            self.headers["X-Auth-Token"] = self.api_key

    def _get(self, path: str, params: Dict = None) -> Dict:
        response = requests.get(f"{self.base_url}{path}", headers=self.headers, params=params, timeout=10)
        response.raise_for_status()
        return response.json()

    def get_match(self, match_id: int) -> Dict:
        return self._get(f"/matches/{match_id}")

    def get_matches(self, **filters) -> List[Dict]:
        return self._get("/matches", filters).get("matches") or []
