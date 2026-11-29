"""Train a leakage-safe Poisson baseline on Premier League season CSVs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


RESULTS = ("H", "D", "A")


@dataclass(frozen=True)
class Match:
    season: str
    date: str
    home_team: str
    away_team: str
    home_goals: int
    away_goals: int
    result: str


def load_matches(data_dir):
    matches = []
    for path in sorted(Path(data_dir).glob("season-*.csv")):
        season_match = re.search(r"season-(\d{4})", path.stem)
        if not season_match:
            continue
        with path.open(newline="", encoding="latin-1") as source:
            reader = csv.DictReader(source)
            required = {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"}
            missing = required - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"{path} is missing columns: {sorted(missing)}")
            for row in reader:
                if not row["FTHG"] or not row["FTAG"] or row["FTR"] not in RESULTS:
                    continue
                matches.append(
                    Match(
                        season_match.group(1),
                        row["Date"],
                        row["HomeTeam"],
                        row["AwayTeam"],
                        int(row["FTHG"]),
                        int(row["FTAG"]),
                        row["FTR"],
                    )
                )
    if not matches:
        raise ValueError(f"no completed matches found in {data_dir}")
    return matches


class PoissonTeamModel:
    """Independent-Poisson goals model with empirical-Bayes team shrinkage."""

    def __init__(self, prior_matches=5.0):
        self.prior_matches = prior_matches

    def fit(self, matches):
        if not matches:
            raise ValueError("training matches cannot be empty")
        self.home_goal_rate = sum(match.home_goals for match in matches) / len(matches)
        self.away_goal_rate = sum(match.away_goals for match in matches) / len(matches)
        totals = defaultdict(lambda: {"home_for": 0, "home_against": 0, "home_n": 0, "away_for": 0, "away_against": 0, "away_n": 0})
        for match in matches:
            home = totals[match.home_team]
            home["home_for"] += match.home_goals
            home["home_against"] += match.away_goals
            home["home_n"] += 1
            away = totals[match.away_team]
            away["away_for"] += match.away_goals
            away["away_against"] += match.home_goals
            away["away_n"] += 1
        self.strengths = {}
        for team, values in totals.items():
            self.strengths[team] = {
                "home_attack": self._ratio(values["home_for"], values["home_n"], self.home_goal_rate),
                "home_defense": self._ratio(values["home_against"], values["home_n"], self.away_goal_rate),
                "away_attack": self._ratio(values["away_for"], values["away_n"], self.away_goal_rate),
                "away_defense": self._ratio(values["away_against"], values["away_n"], self.home_goal_rate),
            }
        return self

    def _ratio(self, goals, matches, league_rate):
        shrunk_rate = (goals + self.prior_matches * league_rate) / (matches + self.prior_matches)
        return shrunk_rate / league_rate

    def predict(self, home_team, away_team, max_goals=10):
        home = self.strengths.get(home_team, {})
        away = self.strengths.get(away_team, {})
        home_xg = self.home_goal_rate * home.get("home_attack", 1.0) * away.get("away_defense", 1.0)
        away_xg = self.away_goal_rate * away.get("away_attack", 1.0) * home.get("home_defense", 1.0)
        home_scores = _poisson_probabilities(home_xg, max_goals)
        away_scores = _poisson_probabilities(away_xg, max_goals)
        probabilities = dict.fromkeys(RESULTS, 0.0)
        for home_goals, home_probability in enumerate(home_scores):
            for away_goals, away_probability in enumerate(away_scores):
                result = "H" if home_goals > away_goals else "A" if home_goals < away_goals else "D"
                probabilities[result] += home_probability * away_probability
        total = sum(probabilities.values())
        return {key: value / total for key, value in probabilities.items()}, home_xg, away_xg


def _poisson_probabilities(rate, max_goals):
    probabilities = [math.exp(-rate)]
    for goals in range(1, max_goals + 1):
        probabilities.append(probabilities[-1] * rate / goals)
    return probabilities


def evaluate(train_matches, test_matches):
    model = PoissonTeamModel().fit(train_matches)
    rows = []
    correct = 0
    log_loss = 0.0
    brier = 0.0
    confusion = {actual: dict.fromkeys(RESULTS, 0) for actual in RESULTS}
    predictions = Counter()
    for match in test_matches:
        probabilities, home_xg, away_xg = model.predict(match.home_team, match.away_team)
        prediction = max(probabilities, key=probabilities.get)
        predictions[prediction] += 1
        confusion[match.result][prediction] += 1
        correct += prediction == match.result
        log_loss -= math.log(max(probabilities[match.result], 1e-15))
        brier += sum((probabilities[result] - (result == match.result)) ** 2 for result in RESULTS)
        rows.append(
            {
                "season": match.season,
                "date": match.date,
                "home_team": match.home_team,
                "away_team": match.away_team,
                "actual_home_goals": match.home_goals,
                "actual_away_goals": match.away_goals,
                "actual_result": match.result,
                "predicted_result": prediction,
                "home_win_probability": probabilities["H"],
                "draw_probability": probabilities["D"],
                "away_win_probability": probabilities["A"],
                "expected_home_goals": home_xg,
                "expected_away_goals": away_xg,
                "correct": prediction == match.result,
            }
        )
    majority = Counter(match.result for match in train_matches).most_common(1)[0][0]
    metrics = {
        "train_matches": len(train_matches),
        "test_matches": len(test_matches),
        "accuracy": correct / len(test_matches),
        "log_loss": log_loss / len(test_matches),
        "brier_score": brier / len(test_matches),
        "majority_class": majority,
        "majority_baseline_accuracy": sum(match.result == majority for match in test_matches) / len(test_matches),
        "train_result_distribution": dict(Counter(match.result for match in train_matches)),
        "test_result_distribution": dict(Counter(match.result for match in test_matches)),
        "predicted_result_distribution": dict(predictions),
        "confusion_matrix": confusion,
    }
    return metrics, rows


def write_outputs(metrics, rows, train_seasons, test_season, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / f"premier_league_predictions_{test_season}.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "model": "independent Poisson team attack/defense baseline",
        "train_seasons": train_seasons,
        "test_season": test_season,
        **metrics,
    }
    (output_dir / "premier_league_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown = f"""# Premier League prediction baseline

- Model: independent Poisson team attack/defense strengths with five-match shrinkage
- Training seasons: {', '.join(train_seasons)} ({metrics['train_matches']} matches)
- Sealed test season: {test_season} ({metrics['test_matches']} matches)
- 1X2 accuracy: {metrics['accuracy']:.1%}
- Majority-class baseline ({metrics['majority_class']}): {metrics['majority_baseline_accuracy']:.1%}
- Multiclass log loss: {metrics['log_loss']:.3f}
- Multiclass Brier score: {metrics['brier_score']:.3f}
- Predicted result counts (H/D/A): {metrics['predicted_result_distribution'].get('H', 0)}/{metrics['predicted_result_distribution'].get('D', 0)}/{metrics['predicted_result_distribution'].get('A', 0)}

The model uses only pre-match team identities and results from earlier seasons. It does not use bookmaker odds or any fields recorded during the held-out match.

The maximum-probability baseline does not select draws on this holdout. That is a known limitation of an independent-Poisson baseline and a concrete target for Dixon-Coles calibration or a separately calibrated 1X2 classifier.
"""
    (output_dir / "premier_league_report.md").write_text(markdown, encoding="utf-8")
    return predictions_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/premier_league")
    parser.add_argument("--test-season", help="four-digit season code such as 2526; defaults to latest")
    parser.add_argument("--output-dir", default="analysis")
    args = parser.parse_args()
    matches = load_matches(args.data_dir)
    seasons = sorted({match.season for match in matches})
    test_season = args.test_season or seasons[-1]
    train_seasons = [season for season in seasons if season < test_season]
    train_matches = [match for match in matches if match.season in train_seasons]
    test_matches = [match for match in matches if match.season == test_season]
    if not train_matches or not test_matches:
        raise ValueError(f"need both earlier training seasons and test matches for {test_season}")
    metrics, rows = evaluate(train_matches, test_matches)
    predictions_path = write_outputs(metrics, rows, train_seasons, test_season, args.output_dir)
    print(f"trained on {len(train_matches)} matches from {', '.join(train_seasons)}")
    print(f"tested on {len(test_matches)} matches from {test_season}")
    print(f"accuracy={metrics['accuracy']:.1%} baseline={metrics['majority_baseline_accuracy']:.1%} log_loss={metrics['log_loss']:.3f} brier={metrics['brier_score']:.3f}")
    print(f"wrote {predictions_path}")


if __name__ == "__main__":
    main()
