import unittest
from types import SimpleNamespace as E

from game_state import build_game_state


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


if __name__ == "__main__":
    unittest.main()
