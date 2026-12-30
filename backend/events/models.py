# SQLAlchemy models for soccer events
from sqlalchemy import JSON, Column, DateTime, Integer, String, Text, UniqueConstraint
from sqlalchemy.sql import func

from events.database import Base


class Event(Base):
    """Database record for a classified match event"""

    __tablename__ = "events"
    __table_args__ = (UniqueConstraint("match_id", "event_id", name="uq_events_match_event"),)

    id = Column(Integer, primary_key=True, index=True)
    match_id = Column(Integer, nullable=False, index=True)
    event_id = Column(String(255), nullable=False, index=True)
    event_type = Column(String(64), nullable=False, index=True)
    player_name = Column(String(255))
    team_name = Column(String(255))
    minute = Column(Integer)
    description = Column(Text)
    raw_data = Column(JSON)  # Original API response for source details
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    def __repr__(self):
        return f"<Event(id={self.id}, match_id={self.match_id}, event_type={self.event_type}, minute={self.minute})>"


class MatchState(Base):
    """Latest status, clock and score from the match feed"""

    __tablename__ = "match_states"

    match_id = Column(Integer, primary_key=True, autoincrement=False)
    status = Column(String(32), nullable=False)
    minute = Column(Integer)
    home_score = Column(Integer)
    away_score = Column(Integer)
