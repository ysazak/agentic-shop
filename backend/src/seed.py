"""Load the demo data. Safe to run again: finished parts are skipped.

Run with `python -m src.seed` after `alembic upgrade head`.
"""

import asyncio
from collections.abc import Callable

from bs4 import BeautifulSoup
from langchain_core.embeddings import Embeddings
from sqlalchemy import delete, func, insert, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from src.config.ai import AIServices, create_ai_services
from src.config.config import settings
from src.config.memory import seed_user_preferences
from src.database import Session, engine
from src.logging import logger
from src.models import (
    Feature,
    Product,
    ProductEmbedding,
    ProductFeature,
    ProductImage,
    Review,
    ReviewEmbedding,
    User,
    Variant,
    VariantAttribute,
)
from src.repository.graph import create_graph, graph_exists
from src.utils import load_csv_data

# Parents before children
TABLES = [
    User,
    Product,
    Feature,
    ProductFeature,
    Review,
    ProductImage,
    Variant,
    VariantAttribute,
]


async def seed_tables(db: AsyncSession) -> None:
    if await db.scalar(select(func.count()).select_from(Product)):
        logger.info("Tables already have data, skipping")
        return
    for model in TABLES:
        columns = {column.name: column for column in model.__table__.columns}
        rows = [
            {
                key: _convert(columns[key], value)
                for key, value in row.items()
                if key in columns  # users.csv also has "preferences", stored in memory
            }
            for row in load_csv_data(f"data/{model.__tablename__}.csv")
        ]
        # Smaller batches keep the statement below asyncpg's parameter limit.
        for start in range(0, len(rows), 1000):
            await db.execute(insert(model), rows[start : start + 1000])
        logger.info("Inserted %s rows into %s", len(rows), model.__tablename__)


def _convert(column, value):
    """load_csv_data parses JSON, so text such as "128" arrives as a number."""
    if value == "":
        return None
    if value is not None and column.type.python_type is str and not isinstance(value, str):
        return str(value)
    return value


def _product_text(product: Product, attributes: dict[str, set[str]]) -> str:
    """Text to embed. Lists each variant option once, not once per variant."""
    description = BeautifulSoup(product.description or "", "html.parser").get_text(" ")
    options = "; ".join(f"{name}: {', '.join(sorted(v))}" for name, v in sorted(attributes.items()))
    return (
        f"{product.name}\nCategory: {product.category}\nBrand: {product.brand}\n"
        f"Options: {options}\nSpecifications: {product.specifications}\n{description}"
    )


async def _embed(embeddings: Embeddings, texts: list[str]) -> list[list[float]]:
    vectors = []
    size = settings.EMBEDDING_BATCH_SIZE
    for start in range(0, len(texts), size):
        vectors += await embeddings.aembed_documents(texts[start : start + size])
        logger.info("Embedded %s of %s texts", len(vectors), len(texts))
    if vectors and len(vectors[0]) != settings.EMBEDDING_DIMS:
        raise ValueError(
            f"{settings.EMBEDDING_MODEL} returns {len(vectors[0])} dimensions, "
            f"but EMBEDDING_DIMS is {settings.EMBEDDING_DIMS}. Set EMBEDDING_DIMS to match.",
        )
    return vectors


async def prepare_for_embedding_model(db: AsyncSession) -> None:
    """Remove all vectors when the embedding model or its size has changed."""
    stored_model = await db.scalar(select(ProductEmbedding.model).limit(1))
    stored_dims = await db.scalar(
        text(
            "SELECT atttypmod FROM pg_attribute "
            "WHERE attrelid = 'product_embeddings'::regclass AND attname = 'embedding'",
        ),
    )
    if stored_dims == settings.EMBEDDING_DIMS and stored_model in (None, settings.EMBEDDING_MODEL):
        return
    logger.warning(
        "Embedding model changed (%s, %s dims -> %s, %s dims). "
        "Creating new embeddings and resetting user memory.",
        stored_model,
        stored_dims,
        settings.EMBEDDING_MODEL,
        settings.EMBEDDING_DIMS,
    )
    dims = int(settings.EMBEDDING_DIMS)
    for model in (ProductEmbedding, ReviewEmbedding):
        await db.execute(delete(model))
        await db.execute(
            text(f"ALTER TABLE {model.__tablename__} ALTER COLUMN embedding TYPE vector({dims})"),
        )
    memory_table = settings.MEM0_MEMORY_TABLE_NAME
    await db.execute(text(f'DROP TABLE IF EXISTS "{memory_table}", "{memory_table}_entities"'))


async def seed_embeddings(db: AsyncSession, embeddings: Embeddings) -> None:
    if not await db.scalar(select(func.count()).select_from(ProductEmbedding)):
        products = list(await db.scalars(select(Product).order_by(Product.id)))
        attributes: dict[int, dict[str, set[str]]] = {}
        for a in await db.scalars(select(VariantAttribute)):
            attributes.setdefault(a.product_id, {}).setdefault(a.attribute_name, set()).add(
                a.attribute_value,
            )
        texts = [_product_text(p, attributes.get(p.id, {})) for p in products]
        vectors = await _embed(embeddings, texts)
        await db.execute(
            insert(ProductEmbedding),
            [
                {
                    "product_id": p.id,
                    "category": p.category,
                    "content": content,
                    "model": settings.EMBEDDING_MODEL,
                    "embedding": vector,
                }
                for p, content, vector in zip(products, texts, vectors, strict=True)
            ],
        )
    if not await db.scalar(select(func.count()).select_from(ReviewEmbedding)):
        reviews = list(await db.scalars(select(Review).order_by(Review.id)))
        vectors = await _embed(embeddings, [r.review for r in reviews])
        await db.execute(
            insert(ReviewEmbedding),
            [
                {
                    "review_id": r.id,
                    "product_id": r.product_id,
                    "content": r.review,
                    "model": settings.EMBEDDING_MODEL,
                    "embedding": vector,
                }
                for r, vector in zip(reviews, vectors, strict=True)
            ],
        )


async def seed_graph(db: AsyncSession) -> None:
    if await graph_exists(db):
        logger.info("Graph already exists, skipping")
        return
    logger.info("Creating the product-review graph...")
    await create_graph(
        db,
        products=list(await db.scalars(select(Product))),
        features=list(await db.scalars(select(Feature))),
        reviews=list(await db.scalars(select(Review))),
        product_features=list(await db.scalars(select(ProductFeature))),
    )


async def _has_memories() -> bool:
    table = settings.MEM0_MEMORY_TABLE_NAME
    async with Session() as db:
        if not await db.scalar(text("SELECT to_regclass(:name)::text"), {"name": table}):
            return False  # Mem0 creates its table on first use
        return bool(await db.scalar(text(f'SELECT count(*) FROM "{table}"')))


async def seed(create_services: Callable[[], AIServices] = create_ai_services) -> AIServices:
    async with Session.begin() as db:
        await seed_tables(db)
    async with Session.begin() as db:
        await seed_graph(db)
    async with Session.begin() as db:
        await prepare_for_embedding_model(db)

    ai = create_services()
    async with Session.begin() as db:
        await seed_embeddings(db, ai.embeddings)
    if not await _has_memories():
        await seed_user_preferences(ai.memory)

    logger.info("Seed finished")
    return ai


async def main() -> None:
    try:
        await seed()
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
