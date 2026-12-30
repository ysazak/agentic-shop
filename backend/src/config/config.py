from typing import Any

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL

# Provider SDKs read their own variables (ANTHROPIC_API_KEY, OPENAI_API_KEY,
# OLLAMA_HOST, ...) from the process environment, so load .env into it.
load_dotenv()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_ignore_empty=True, extra="ignore")

    # Database
    DB_HOST: str = "localhost"
    DB_PORT: int = 5432
    DB_NAME: str = "shop"
    DB_USER: str = "shop"
    DB_PASSWORD: str = "shop"
    SQLALCHEMY_CONNECTION_POOL_SIZE: int = 20

    # Models, as "<provider>:<model>". Anything provider-specific goes into the
    # *_KWARGS JSON values, so the code stays provider-neutral.
    LLM_MODEL: str = "anthropic:claude-opus-5-6"
    LLM_KWARGS: dict[str, Any] = {}
    EMBEDDING_MODEL: str = "ollama:nomic-embed-text"
    EMBEDDING_KWARGS: dict[str, Any] = {}
    EMBEDDING_DIMS: int = 768
    EMBEDDING_BATCH_SIZE: int = 64

    MEM0_MEMORY_TABLE_NAME: str = "mem0_chatstore"

    PAGE_SIZE: int = 10
    TOP_K: int = 20
    PRODUCT_SEARCH_RESPONSE_SIZE: int = 8
    MAX_PRODUCTS_FOR_PERSONALIZATION: int = 2
    MAX_REVIEW_RETRIES: int = 2

    # Seconds
    MULTIAGENT_WORKFLOW_TIMEOUT: int = 180
    AGENT_TIMEOUT: int = 60

    APP_VERSION: str = "0.2.0"

    # Optional tracing. Empty = off.
    PHOENIX_COLLECTOR_ENDPOINT: str | None = None
    PHOENIX_PROJECT_NAME: str = "Agentic Shop"

    def get_database_url(self, driver: str = "postgresql+psycopg2") -> URL:
        return URL.create(
            driver,
            username=self.DB_USER,
            password=self.DB_PASSWORD,
            host=self.DB_HOST,
            port=self.DB_PORT,
            database=self.DB_NAME,
        )


settings = Settings()
