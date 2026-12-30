"""Records what each agent and tool did. The debug panel reads these rows."""

import asyncio
import json
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime

from sqlalchemy import select

from src.agents.runner import first_json
from src.database import Session
from src.logging import logger
from src.models import AgentStep
from src.trace_parser.enums import NodeLabel


@dataclass
class StepResult:
    """Filled by the code inside `record_step`."""

    output: str | None = None
    reasoning: list[str] = field(default_factory=list)
    status: str = "ok"

    def set_agent_output(self, content: str) -> None:
        """Store an agent answer. A "reasoning" list in its JSON is kept separately."""
        self.output = content
        try:
            data = first_json(content)
        except ValueError:
            return
        if isinstance(data, dict):
            reasoning = data.pop("reasoning", [])
            self.reasoning = reasoning if isinstance(reasoning, list) else [str(reasoning)]
        self.output = to_json(data)


def new_trace_id() -> str:
    return uuid.uuid4().hex


def to_json(data) -> str:
    return json.dumps(data, indent=4, ensure_ascii=False, default=str)


@asynccontextmanager
async def record_step(
    trace_id: str,
    label: NodeLabel,
    input: str,
) -> AsyncGenerator[StepResult, None]:
    result = StepResult()
    started_at = datetime.now(UTC)
    try:
        yield result
    except BaseException as exc:  # includes cancellation by the workflow timeout
        result.status = "failed"
        if isinstance(exc, asyncio.CancelledError):
            result.output = "Stopped before it finished, because the whole workflow was stopped"
        else:
            result.output = result.output or f"{type(exc).__name__}: {exc}"
        raise
    finally:
        await _save(
            AgentStep(
                trace_id=trace_id,
                label=label.value,
                input=input,
                output=result.output,
                reasoning=result.reasoning,
                status=result.status,
                started_at=started_at,
                ended_at=datetime.now(UTC),
            ),
        )


async def _save(step: AgentStep) -> None:
    """The debug panel is optional, so a failed write must not stop the workflow."""
    try:
        async with Session.begin() as db:
            db.add(step)
    except Exception:
        logger.exception("Could not save agent step %s", step.label)


async def get_steps(trace_id: str) -> list[AgentStep]:
    async with Session() as db:
        query = (
            select(AgentStep)
            .filter(AgentStep.trace_id == trace_id)
            .order_by(AgentStep.started_at, AgentStep.id)
        )
        return list(await db.scalars(query))
