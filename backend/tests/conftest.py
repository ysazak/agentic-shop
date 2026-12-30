"""Tests run on a real Postgres with pgvector and AGE: `docker compose up -d db`.

They create their own database, `<DB_NAME>_test`, and never touch the demo data.
"""

import asyncio
import os
import subprocess
import sys

import asyncpg
import pytest
from dotenv import load_dotenv

load_dotenv()
ADMIN_DB = os.environ.get("DB_NAME") or "shop"
os.environ.update(
    DB_NAME=f"{ADMIN_DB}_test",
    LLM_MODEL="fake:chat",
    EMBEDDING_MODEL="fake:embeddings",
    EMBEDDING_DIMS="768",
    PHOENIX_COLLECTOR_ENDPOINT="",
    # Values from your .env must not change the results
    PRODUCT_SEARCH_RESPONSE_SIZE="8",
    MAX_PRODUCTS_FOR_PERSONALIZATION="2",
    MAX_REVIEW_RETRIES="2",
)

import httpx
from sqlalchemy import text

from src.config.ai import AIServices
from src.config.config import settings
from src.database import Session
from tests.fakes import FakeLLM, create_fake_services


async def _recreate_database() -> None:
    connection = await asyncpg.connect(
        host=settings.DB_HOST,
        port=settings.DB_PORT,
        user=settings.DB_USER,
        password=settings.DB_PASSWORD,
        database=ADMIN_DB,
    )
    await connection.execute(f'DROP DATABASE IF EXISTS "{settings.DB_NAME}" WITH (FORCE)')
    await connection.execute(f'CREATE DATABASE "{settings.DB_NAME}"')
    await connection.close()


@pytest.fixture(scope="session")
def database():
    asyncio.run(_recreate_database())
    subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], check=True)


@pytest.fixture(scope="session")
async def seeded_ai(database) -> AIServices:
    """Demo data and AI services with fake models."""
    from src.seed import seed

    return await seed(create_fake_services)


@pytest.fixture
async def ai(seeded_ai) -> AIServices:
    """Same services, with clean answers and no saved results from other tests."""
    seeded_ai.llm.answers = {}
    seeded_ai.llm.calls = []
    async with Session.begin() as db:
        await db.execute(text("DELETE FROM personalized_product_sections"))
        await db.execute(text("DELETE FROM agent_steps"))
    return seeded_ai


@pytest.fixture
def llm(ai) -> FakeLLM:
    return ai.llm


@pytest.fixture
async def client(ai):
    from src.main import app

    app.state.ai = ai
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test/api/v1",
        headers={"X-User-ID": "1"},
    ) as http_client:
        yield http_client
