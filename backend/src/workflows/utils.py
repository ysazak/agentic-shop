import asyncio

from fastapi import BackgroundTasks

from src.config.ai import AIServices
from src.database import Session
from src.logging import logger
from src.repository import (
    PersonalizedProductRepository,
    ProductRepository,
    UserRepository,
)
from src.schemas.enums import StatusEnum
from src.utils.utils import set_personalization_status
from src.workflows.schemas import EventData


async def run_workflows_in_background(
    ai: AIServices,
    user_id: int,
    product_ids: list[int],
    background_tasks: BackgroundTasks,
) -> None:
    """Prepare the personalized sections of search results before the user opens them."""
    for product_id in product_ids:
        async with Session() as db:
            if not await ProductRepository(db).exists(product_id):
                continue
            if not await UserRepository(db).exists(user_id):
                continue
            if await _has_section(db, user_id, product_id):
                continue
            await set_personalization_status(db, user_id, product_id, StatusEnum.running)
        background_tasks.add_task(_run_workflow_for_product, ai, user_id, product_id)
        logger.info("Workflow queued for user_id=%s, product_id=%s", user_id, product_id)


async def _run_workflow_for_product(ai: AIServices, user_id: int, product_id: int) -> None:
    from src.services.agent_workflow import MultiAgentWorkflowService  # circular import

    try:
        await MultiAgentWorkflowService(ai, user_id, product_id).run()
    except Exception:
        # Details are already logged and saved. The next queued product must still run.
        logger.warning("Background personalization of product %s failed", product_id)


async def _has_section(db, user_id: int, product_id: int) -> bool:
    repository = PersonalizedProductRepository(db)
    if not await repository.exists(id=(product_id, user_id)):
        return False
    section = await repository.get_by_id(id=(product_id, user_id))
    return section.status in (StatusEnum.done, StatusEnum.running)


async def send_stream_event(
    data: dict,
    event_type: str,
    product_id: int | None,
    message_queue: asyncio.Queue,
) -> None:
    event = EventData.create_event_data(data=data, event_type=event_type, product_id=product_id)
    await message_queue.put(event.model_dump())
