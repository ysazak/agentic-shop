from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.config.config import settings
from src.models import ProductEmbedding, ReviewEmbedding


async def search_product_ids(
    db: AsyncSession,
    vector: list[float],
    category: str | None,
    limit: int,
) -> list[int]:
    query = select(ProductEmbedding.product_id)
    if category:
        query = query.filter(ProductEmbedding.category == category)
    query = query.order_by(ProductEmbedding.embedding.cosine_distance(vector)).limit(limit)
    return list(await db.scalars(query))


async def search_reviews(
    db: AsyncSession,
    vector: list[float],
    product_id: int,
    limit: int,
) -> list[ReviewEmbedding]:
    query = (
        select(ReviewEmbedding)
        .filter(ReviewEmbedding.product_id == product_id)
        .order_by(ReviewEmbedding.embedding.cosine_distance(vector))
        .limit(limit)
    )
    return list(await db.scalars(query))


async def check_embedding_model(db: AsyncSession) -> None:
    """Vectors of different models cannot be compared, so stop early on a mismatch."""
    stored = await db.scalar(select(ProductEmbedding.model).limit(1))
    if stored != settings.EMBEDDING_MODEL:
        raise RuntimeError(
            f"Stored embeddings come from {stored}, but EMBEDDING_MODEL is "
            f"{settings.EMBEDDING_MODEL}. Run `python -m src.seed` to create them again.",
        )
