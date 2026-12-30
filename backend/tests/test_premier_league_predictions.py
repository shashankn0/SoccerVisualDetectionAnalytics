import unittest

from premier_league_predictions import Match, PoissonTeamModel, evaluate


class PremierLeaguePredictionTests(unittest.TestCase):
    def setUp(self):
        self.matches = [
            Match("0001", "2000-01-01", "Strong", "Weak", 3, 0, "H"),
            Match("0001", "2000-01-02", "Weak", "Strong", 0, 2, "A"),
            Match("0001", "2000-01-03", "Strong", "Average", 2, 0, "H"),
            Match("0001", "2000-01-04", "Average", "Weak", 2, 1, "H"),
        ] * 5

    def test_probabilities_are_normalized(self):
        probabilities, home_xg, away_xg = PoissonTeamModel().fit(self.matches).predict("Strong", "Weak")
        self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=10)
        self.assertGreater(probabilities["H"], probabilities["A"])
        self.assertGreater(home_xg, away_xg)

    def test_evaluation_returns_rows_and_metrics(self):
        metrics, rows = evaluate(self.matches, self.matches[:2])
        self.assertEqual(metrics["test_matches"], 2)
        self.assertEqual(len(rows), 2)
        self.assertTrue(0 <= metrics["accuracy"] <= 1)


if __name__ == "__main__":
    unittest.main()
