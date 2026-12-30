"""Classify live match events using provider-independent rules"""

import re
from typing import Dict, Optional

# Whole words only, so "goalkeeper" is not a goal and "subject" is not a substitution
GOAL_WORDS = re.compile(r"\b(goal|scored|scores|gól)\b")
NOT_A_GOAL = re.compile(r"\b(own goal|goal kick|goal attempt|on goal)\b")
DISALLOWED_GOAL = re.compile(r"\b(no goal|disallowed|ruled out|cancell?ed|overturned|annulled)\b")
SUBSTITUTION_WORDS = re.compile(r"\b(sub(s|bed|bing|st|stitut\w*)?|replacement|player change)\b")
MAX_DESCRIPTION_LEN = 500
MIN_MINUTE = 0
MAX_MINUTE = 150


class EventClassifier:
    @staticmethod
    def classify(event_data: Dict) -> Optional[str]:
        """Return the matching event category or None"""
        # Providers use different event field names and may send JSON null or non-strings
        event_type = str(event_data.get("type") or event_data.get("eventType") or "").lower()
        event_detail = str(event_data.get("detail") or event_data.get("eventDetail") or "").lower()
        comment = str(event_data.get("comment") or event_data.get("description") or "").lower()

        combined_text = f"{event_type} {event_detail} {comment}".lower()

        if EventClassifier._is_goal(event_type, event_detail, combined_text):
            return "goal"

        if EventClassifier._is_shot_on_target(event_type, event_detail, combined_text):
            return "shot_on_target"

        if EventClassifier._is_yellow_card(event_type, event_detail, combined_text):
            return "yellow_card"

        if EventClassifier._is_substitution(event_type, event_detail, combined_text):
            return "substitution"

        return None

    @staticmethod
    def _is_goal(event_type: str, event_detail: str, combined_text: str) -> bool:
        if "missed" in event_detail:  # Some providers send a missed penalty as type "Goal"
            return False

        if DISALLOWED_GOAL.search(combined_text):
            return False

        # "but" is French for goal, so it only counts as a whole field
        if event_type in ["goal", "score", "but"]:
            return True

        if event_detail in ["goal", "normal goal", "penalty goal", "own goal", "but"]:
            return True

        return bool(GOAL_WORDS.search(NOT_A_GOAL.sub("", combined_text)))

    @staticmethod
    def _is_shot_on_target(event_type: str, event_detail: str, combined_text: str) -> bool:
        if event_type in ["shot", "attempt"]:
            if "on target" in combined_text or "on goal" in combined_text:
                return True
            if "blocked" not in combined_text and "off target" not in combined_text:
                if event_detail in ["on target", "on goal"]:
                    return True

        if "shot on target" in combined_text or "shot on goal" in combined_text:
            return True

        return False

    @staticmethod
    def _is_yellow_card(event_type: str, event_detail: str, combined_text: str) -> bool:
        card_indicators = ["yellow card", "yellow", "caution", "booking"]

        if event_type in ["card", "yellow card", "caution"]:
            if "yellow" in combined_text or "yellow" in event_detail:
                return True

        if event_detail in ["yellow card", "yellow"]:
            return True

        for indicator in card_indicators:
            if indicator in combined_text:
                # Do not classify red cards as cautions
                if "red card" not in combined_text and "red" not in event_detail:
                    return True

        return False

    @staticmethod
    def _is_substitution(event_type: str, event_detail: str, combined_text: str) -> bool:
        if event_type in ["substitution", "sub", "substitute"]:
            return True

        if event_detail in ["substitution", "substitute"]:
            return True

        return bool(SUBSTITUTION_WORDS.search(combined_text))

    @staticmethod
    def extract_event_details(event_data: Dict) -> Dict:
        """Extract the fields used by event storage"""
        raw_minute = event_data.get(
            "minute",
            event_data.get("time", {}).get("elapsed") if isinstance(event_data.get("time"), dict) else None,
        )
        minute = (
            raw_minute
            if isinstance(raw_minute, int)
            and not isinstance(raw_minute, bool)
            and MIN_MINUTE <= raw_minute <= MAX_MINUTE
            else None
        )
        raw_desc = event_data.get("comment")
        if raw_desc is None:
            raw_desc = event_data.get("description", "")
        description = str(raw_desc)[:MAX_DESCRIPTION_LEN] if raw_desc is not None else ""
        return {
            "event_id": str(event_data.get("id", event_data.get("eventId", ""))),
            "player_name": event_data.get("player", {}).get("name")
            if isinstance(event_data.get("player"), dict)
            else event_data.get("playerName"),
            "team_name": event_data.get("team", {}).get("name")
            if isinstance(event_data.get("team"), dict)
            else event_data.get("teamName"),
            "minute": minute,
            "description": description,
            "raw_data": event_data,
        }
