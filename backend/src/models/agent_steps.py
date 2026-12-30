from sqlalchemy import BigInteger, Column, DateTime, String, Text
from sqlalchemy.dialects.postgresql import JSONB

from .base import Base


class AgentStep(Base):
    """One agent or tool execution. The debug panel is built from these rows."""

    __tablename__ = "agent_steps"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    trace_id = Column(String(32), nullable=False, index=True)
    label = Column(String(128), nullable=False)
    input = Column(Text)
    output = Column(Text)
    reasoning = Column(JSONB, nullable=False, default=list)
    status = Column(String(16), nullable=False)
    started_at = Column(DateTime(timezone=True), nullable=False)
    ended_at = Column(DateTime(timezone=True), nullable=False)
