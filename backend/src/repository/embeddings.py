from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.config.config import settings
from src.models import ProductEmbedding, ReviewEmbedding, Variant, VariantAttribute


async def search_product_ids(
    db: AsyncSession,
    vector: list[float],
    category: str | None,
    limit: int,
    colors: list[str] | None = None,
) -> list[int]:
    """Products closest to the vector. `colors` (lower case) keeps those in stock in any of them."""
    query = select(ProductEmbedding.product_id)
    if category:
        query = query.filter(ProductEmbedding.category == category)
    if colors:
        in_stock = (
            select(Variant.product_id)
            .join(Variant.attributes)
            .filter(
                Variant.in_stock > 0,
                VariantAttribute.attribute_name == "color",
                func.lower(VariantAttribute.attribute_value).in_(colors),
            )
        )
        query = query.filter(ProductEmbedding.product_id.in_(in_stock))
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
