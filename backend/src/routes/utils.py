import asyncio

from src.config.config import settings
from src.models.products import PersonalizedProductSection
from src.schemas.enums import StatusEnum
from src.services.agent_workflow import MultiAgentWorkflowService
from src.utils.utils import set_personalization_status


async def wait_for_personalization_ready(personalized_section, db):
    """Wait for a workflow that already runs. Returns None when it takes too long or fails."""
    deadline = asyncio.get_running_loop().time() + settings.MULTIAGENT_WORKFLOW_TIMEOUT
    while personalized_section and personalized_section.status is StatusEnum.running:
        if asyncio.get_running_loop().time() > deadline:
            return None
        await asyncio.sleep(2)
        await db.refresh(personalized_section)
    if personalized_section and personalized_section.status is not StatusEnum.done:
        return None
    return personalized_section


async def run_personalization_workflow(
    request,
    product_id,
    db,
    fault_correction,
) -> PersonalizedProductSection:
    user_id = request.state.user_id
    await set_personalization_status(db, user_id, product_id, StatusEnum.running)
    return await MultiAgentWorkflowService(
        request.app.state.ai,
        user_id,
        product_id,
        fault_correction=fault_correction,
    ).run()
