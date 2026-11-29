"""Builds the frontend's GameState (frontend/types.ts) from stored match events."""

# stoppages long enough for a fan to step away
STOPPAGE_EVENTS = {"substitution", "yellow_card"}


def build_game_state(events, home_team):
    """events: Event rows sorted by minute. home_team: name matching Event.team_name."""
    goals = [e for e in events if e.event_type == "goal"]
    home = sum(1 for e in goals if e.team_name == home_team)
    state = {
        "sport": "Soccer",
        "currentPeriod": "1st Half",
        "timeRemaining": "0'",
        "recentEvent": "Waiting for kickoff",
        "isCommercialBreak": False,
        "score": {"home": home, "away": len(goals) - home},
        "gamePhase": "PRE",
    }
    if not events:
        return state
    last = events[-1]
    minute = last.minute or 0
    is_break = last.event_type in STOPPAGE_EVENTS
    # shortcut: no match-status feed yet, so FINAL is never reported; add it once the live API exposes full time
    state.update(
        currentPeriod="1st Half" if minute <= 45 else "2nd Half",
        timeRemaining=f"{minute}'",  # soccer shows elapsed minutes, not a countdown
        recentEvent=last.description or f"{last.event_type.replace('_', ' ').title()}: {last.player_name or last.team_name or ''}".strip(": "),
        isCommercialBreak=is_break,
        gamePhase="BREAK" if is_break else "LIVE",
    )
    return state
