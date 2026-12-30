import unittest
from types import SimpleNamespace as E

from events.game_state import build_game_state


def ev(event_type, team, minute, description=None, player=None):
    return E(event_type=event_type, team_name=team, minute=minute, description=description, player_name=player)


class GameStateTests(unittest.TestCase):
    def test_no_events_is_pre_match(self):
        s = build_game_state([], "Arsenal")
        self.assertEqual(s["gamePhase"], "PRE")
        self.assertEqual(s["score"], {"home": 0, "away": 0})

    def test_score_split_by_home_team(self):
        events = [ev("goal", "Arsenal", 10), ev("goal", "Chelsea", 30), ev("goal", "Arsenal", 60)]
        s = build_game_state(events, "Arsenal")
        self.assertEqual(s["score"], {"home": 2, "away": 1})
        self.assertEqual(s["currentPeriod"], "2nd Half")
        self.assertEqual(s["timeRemaining"], "60'")
        self.assertEqual(s["gamePhase"], "LIVE")

    def test_substitution_is_a_break(self):
        s = build_game_state([ev("substitution", "Chelsea", 70, player="Palmer")], "Arsenal")
        self.assertEqual(s["gamePhase"], "BREAK")
        self.assertTrue(s["isCommercialBreak"])
        self.assertEqual(s["recentEvent"], "Substitution: Palmer")

    def test_description_wins_and_missing_minute(self):
        s = build_game_state([ev("shot_on_target", "Arsenal", None, description="Saka shot saved")], "Arsenal")
        self.assertEqual(s["recentEvent"], "Saka shot saved")
        self.assertEqual(s["currentPeriod"], "1st Half")

    def test_malformed_minute_does_not_crash(self):
        for bad in ("abc", True, False):
            s = build_game_state([ev("goal", "Arsenal", bad, description="Goal!")], "Arsenal")
            self.assertEqual(s["currentPeriod"], "1st Half")
            self.assertEqual(s["timeRemaining"], "0'")

    def test_feed_status_sets_phase_clock_and_score(self):
        def feed(status, minute, home=2, away=1):
            return E(status=status, minute=minute, home_score=home, away_score=away)

        live = build_game_state([], "Arsenal", feed("IN_PLAY", 39))
        self.assertEqual((live["gamePhase"], live["timeRemaining"]), ("LIVE", "39'"))
        self.assertEqual(live["score"], {"home": 2, "away": 1})
        self.assertEqual(live["recentEvent"], "Event details unavailable")
        sub = [ev("substitution", "Arsenal", 70)]
        self.assertEqual(build_game_state(sub, "Arsenal", feed("IN_PLAY", 71))["gamePhase"], "BREAK")
        self.assertEqual(build_game_state(sub, "Arsenal", feed("IN_PLAY", 75))["gamePhase"], "LIVE")
        self.assertEqual(build_game_state(sub, "Arsenal", feed("FINISHED", 90))["gamePhase"], "FINAL")
        self.assertEqual(build_game_state(sub, "Arsenal", feed("IN_PLAY", 39))["gamePhase"], "LIVE")
        half_time = build_game_state([], "Arsenal", feed("PAUSED", 45))
        self.assertEqual((half_time["currentPeriod"], half_time["isCommercialBreak"]), ("Half Time", True))
        self.assertEqual(build_game_state([], "Arsenal", feed("TIMED", None, None, None))["gamePhase"], "PRE")


if __name__ == "__main__":
    unittest.main()
