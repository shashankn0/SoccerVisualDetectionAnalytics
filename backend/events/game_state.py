"""Build the frontend's GameState from stored match events"""

# Stoppages long enough for a fan to step away
STOPPAGE_EVENTS = {"substitution", "yellow_card"}
LIVE_STATUSES = {"IN_PLAY", "PAUSED", "EXTRA_TIME", "PENALTY_SHOOTOUT"}
FEED_PHASES = {"PAUSED": "BREAK", "SUSPENDED": "BREAK", "FINISHED": "FINAL", "AWARDED": "FINAL"}


def build_game_state(events, home_team, match=None):
    """Events must be sorted by minute. match is the latest feed status, if this match has been polled.

    Without it, home_team must equal Event.team_name and the clock is the minute of the last event.
    """
    goals = [e for e in events if e.event_type == "goal"]
    home = sum(1 for e in goals if e.team_name == home_team)
    score = {"home": home, "away": len(goals) - home}
    last = events[-1] if events else None
    last_minute = last.minute if last and isinstance(last.minute, int) and not isinstance(last.minute, bool) else None
    stoppage = last is not None and last.event_type in STOPPAGE_EVENTS

    if match is None:
        minute = last_minute or 0
        phase = "PRE" if last is None else "BREAK" if stoppage else "LIVE"
    else:
        minute = match.minute
        if match.home_score is not None and match.away_score is not None:
            score = {"home": match.home_score, "away": match.away_score}
        phase = FEED_PHASES.get(match.status, "LIVE" if match.status in LIVE_STATUSES else "PRE")
        if phase == "LIVE" and stoppage and None not in (minute, last_minute) and 0 <= minute - last_minute <= 1:
            phase = "BREAK"

    if last:
        recent = last.description
        recent = recent or f"{last.event_type.replace('_', ' ').title()}: {last.player_name or last.team_name or ''}"
        recent = recent.strip(": ")
    elif phase == "PRE":
        recent = "Waiting for kickoff"
    else:
        recent = "Event details unavailable" if sum(score.values()) else "No events yet"

    if phase == "FINAL":
        period = "Full Time"
    elif match is not None and match.status == "PAUSED":
        period = "Half Time"
    else:
        period = "1st Half" if (minute or 0) <= 45 else "2nd Half"
    return {
        "sport": "Soccer",
        "currentPeriod": period,
        # Soccer shows elapsed minutes, not a countdown
        "timeRemaining": "0'" if phase == "PRE" else "--" if minute is None else f"{minute}'",
        "recentEvent": recent,
        "isCommercialBreak": phase == "BREAK",
        "score": score,
        "gamePhase": phase,
    }
