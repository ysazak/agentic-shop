from fastapi import FastAPI
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.config.config import settings
from src.config.memory import seed_user_preferences
from src.logging import logger


async def reset_user_preferences(app: FastAPI, db: AsyncSession) -> bool:
    try:
        async with db.begin():
            logger.info("Deleting personalized sections, debug steps, memory and search history")
            await db.execute(text("DELETE FROM personalized_product_sections"))
            await db.execute(text("DELETE FROM agent_steps"))
            await db.execute(text(f'DELETE FROM "{settings.MEM0_MEMORY_TABLE_NAME}"'))
            await db.execute(text("UPDATE users SET search_history = NULL"))
        await seed_user_preferences(app.state.ai.memory)
        return True
    except Exception:
        logger.exception("Reset failed")
        return False
