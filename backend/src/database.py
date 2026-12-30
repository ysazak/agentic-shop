from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.config.config import settings
from src.logging import logger

engine = create_async_engine(
    settings.get_database_url("postgresql+asyncpg"),
    pool_size=settings.SQLALCHEMY_CONNECTION_POOL_SIZE,
    pool_pre_ping=True,
)

Session = async_sessionmaker(bind=engine, expire_on_commit=False)


async def get_async_db() -> AsyncGenerator[AsyncSession, None]:
    async with Session() as session:
        try:
            yield session
        except Exception:
            logger.exception("Request failed, rolling back the database session")
            await session.rollback()
            raise


DBSession = Annotated[AsyncSession, Depends(get_async_db)]
