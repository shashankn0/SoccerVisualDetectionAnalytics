import unittest

from events.classifier import EventClassifier


class ClassifierTests(unittest.TestCase):
    def check(self, expected, **event):
        self.assertEqual(EventClassifier.classify(event), expected, event)

    def test_real_events(self):
        self.check("goal", type="Goal", detail="Normal Goal")
        self.check("goal", type="but")
        self.check("goal", comment="Smith scored from close range")
        self.check("goal", comment="Son goal! 2-0")
        self.check("goal", comment="Goal! Saka's shot on goal beats the keeper")
        self.check("shot_on_target", type="shot", comment="Shot on goal by Smith")
        self.check("yellow_card", type="Card", detail="Yellow Card")
        self.check("substitution", type="subst", detail="Substitution 1")
        self.check("substitution", comment="Jones subbed off")
        self.check("substitution", comment="Subbing off Kane")

    def test_real_own_and_penalty_goals_still_classify(self):
        self.check("goal", type="Goal", detail="Own Goal")
        self.check("goal", type="Goal", detail="Penalty Goal")
        self.check("goal", detail="Own Goal")
        self.check("goal", detail="Penalty Goal")

    def test_disallowed_and_negated_goals_are_not_goals(self):
        self.check(None, comment="No goal")
        self.check(None, type="goal", comment="No goal, offside")
        self.check(None, type="goal", detail="Goal disallowed")
        self.check(None, type="Goal", comment="Goal ruled out for offside")
        self.check(None, type="Goal", comment="Goal cancelled by VAR")
        self.check(None, type="Goal", comment="Goal overturned by VAR")

    def test_null_fields_do_not_crash(self):
        self.check(None, type=None, detail=None, comment=None)
        self.check("goal", type="Goal", detail=None, comment=None)

    def test_words_that_only_contain_a_keyword(self):
        self.check(None, type="Goal", detail="Missed Penalty")
        self.check(None, comment="Great save by the goalkeeper")
        self.check(None, comment="Good run but the pass is too long")
        self.check(None, comment="Distributes the ball wide")
        self.check(None, comment="Decision subject to review")

    def test_extract_event_details_limits_minute_and_description(self):
        details = EventClassifier.extract_event_details({"id": "1", "minute": True, "comment": "a" * 600})
        self.assertIsNone(details["minute"])
        self.assertEqual(len(details["description"]), 500)
        self.assertIsNone(EventClassifier.extract_event_details({"minute": "abc"})["minute"])
        self.assertIsNone(EventClassifier.extract_event_details({"minute": 151})["minute"])
        self.assertEqual(EventClassifier.extract_event_details({"minute": 45})["minute"], 45)


if __name__ == "__main__":
    unittest.main()
