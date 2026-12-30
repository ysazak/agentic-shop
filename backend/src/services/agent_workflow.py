import asyncio

from fastapi.exceptions import HTTPException

from src.config.ai import AIServices
from src.config.config import settings
from src.database import Session
from src.logging import logger
from src.models.products import PersonalizedProductSection
from src.repository import PersonalizedProductRepository
from src.schemas.enums import EventType, StatusEnum
from src.services.agent_steps import new_trace_id, record_step, to_json
from src.trace_parser.enums import NodeLabel
from src.workflows.multi_agent_workflow import PersonalizationWorkflow
from src.workflows.utils import send_stream_event


class MultiAgentWorkflowService:
    """Runs the personalization workflow for one user and product, and saves the result."""

    def __init__(
        self,
        ai: AIServices,
        user_id: int,
        product_id: int,
        trace_id: str | None = None,
        message_queue: asyncio.Queue | None = None,
        fault_correction: bool = False,
    ):
        self.user_id = user_id
        self.product_id = product_id
        self.trace_id = trace_id or new_trace_id()
        self.message_queue = message_queue
        self.fault_correction = fault_correction
        self.workflow = PersonalizationWorkflow(ai, message_queue)

    async def run(self, user_query: str | None = None) -> PersonalizedProductSection:
        workflow_input = {
            "user_id": self.user_id,
            "product_id": self.product_id,
            "user_msg": user_query,
        }
        try:
            async with record_step(
                self.trace_id,
                NodeLabel.WORKFLOW_COMPLETE,
                to_json(workflow_input),
            ) as step:
                async with asyncio.timeout(settings.MULTIAGENT_WORKFLOW_TIMEOUT):
                    cards = await self.workflow.run(
                        **workflow_input,
                        trace_id=self.trace_id,
                        fault_correction=self.fault_correction,
                    )
                step.output = to_json(cards)
        except Exception as exc:
            logger.exception(
                "Workflow failed for user_id=%s, product_id=%s",
                self.user_id,
                self.product_id,
            )
            await self._save(StatusEnum.failed, None)
            raise HTTPException(status_code=500, detail="Workflow timed out or failed") from exc

        section = await self._save(StatusEnum.done, cards)
        if self.message_queue:
            await send_stream_event(
                {"message": "Your personalized section has been updated"},
                EventType.PERSONALIZATION_WORKFLOW.value,
                self.product_id,
                self.message_queue,
            )
        return section

    async def _save(
        self,
        status: StatusEnum,
        cards: list[dict] | None,
    ) -> PersonalizedProductSection:
        section = PersonalizedProductSection(
            product_id=self.product_id,
            user_id=self.user_id,
            trace_id=self.trace_id,
            status=status,
        )
        if cards is not None:  # a failed run keeps the content of the previous run
            section.personalization = cards
        async with Session() as db:
            return await PersonalizedProductRepository(db).add_or_update(section)
