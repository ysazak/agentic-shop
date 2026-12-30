"""Model access for the whole app. This is the only file that creates models."""

from dataclasses import dataclass

from langchain.chat_models import init_chat_model
from langchain.embeddings import init_embeddings
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from mem0 import AsyncMemory
from mem0.configs.base import MemoryConfig

from src.config.config import settings


@dataclass
class AIServices:
    llm: BaseChatModel
    embeddings: Embeddings
    memory: AsyncMemory


def create_embeddings() -> Embeddings:
    return init_embeddings(settings.EMBEDDING_MODEL, **settings.EMBEDDING_KWARGS)


def create_llm() -> BaseChatModel:
    return init_chat_model(settings.LLM_MODEL, **settings.LLM_KWARGS)


def create_memory(llm: BaseChatModel, embeddings: Embeddings) -> AsyncMemory:
    """Mem0 on the same models and the same Postgres as the rest of the app."""
    database_url = settings.get_database_url("postgresql")
    return AsyncMemory(
        config=MemoryConfig(
            llm={"provider": "langchain", "config": {"model": llm}},
            embedder={"provider": "langchain", "config": {"model": embeddings}},
            vector_store={
                "provider": "pgvector",
                "config": {
                    "connection_string": database_url.render_as_string(hide_password=False),
                    "collection_name": settings.MEM0_MEMORY_TABLE_NAME,
                    "embedding_model_dims": settings.EMBEDDING_DIMS,
                },
            },
        ),
    )


def create_ai_services() -> AIServices:
    llm = create_llm()
    embeddings = create_embeddings()
    return AIServices(llm=llm, embeddings=embeddings, memory=create_memory(llm, embeddings))
