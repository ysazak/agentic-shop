import pytest
from sqlalchemy import func, select, text

from src.config.config import settings
from src.database import Session
from src.models import (
    Feature,
    Product,
    ProductEmbedding,
    ProductFeature,
    Review,
    ReviewEmbedding,
)
from src.repository.embeddings import check_embedding_model
from src.repository.graph import QUOTE, count_reviews_by_sentiment, cypher_literal
from src.seed import seed
from tests.fakes import create_fake_services

# Same result as the graph query. Use this on a Postgres service without AGE.
PLAIN_SQL = text("""
    SELECT r.product_id, count(*)
    FROM product_reviews r
    JOIN features f ON f.id = r.feature_id
    JOIN product_features pf ON pf.product_id = r.product_id AND pf.feature_id = f.id
    WHERE f.feature_name = :feature AND r.sentiment = :sentiment AND r.product_id = ANY(:ids)
    GROUP BY r.product_id
    ORDER BY count(*) DESC, r.product_id
""")


async def table_counts() -> dict[str, int]:
    async with Session() as db:
        counts = {
            model.__tablename__: await db.scalar(select(func.count()).select_from(model))
            for model in (
                Product,
                Feature,
                ProductFeature,
                Review,
                ProductEmbedding,
                ReviewEmbedding,
            )
        }
        for table in (settings.MEM0_MEMORY_TABLE_NAME, 'product_review_graph"."HAS_REVIEW'):
            counts[table] = await db.scalar(text(f'SELECT count(*) FROM "{table}"'))
    return counts


async def test_seed_twice_adds_nothing(ai):
    before = await table_counts()
    assert before["product_embeddings"] == before["products"] > 0
    assert before["review_embeddings"] == before["product_reviews"] > 0
    assert before['product_review_graph"."HAS_REVIEW'] == before["product_reviews"]
    assert before[settings.MEM0_MEMORY_TABLE_NAME] > 0

    await seed(create_fake_services)

    assert await table_counts() == before


async def test_new_embedding_model_replaces_all_vectors(ai, monkeypatch):
    before = await table_counts()
    monkeypatch.setattr(settings, "EMBEDDING_MODEL", "fake:other")
    async with Session() as db:
        with pytest.raises(RuntimeError, match=r"src\.seed"):
            await check_embedding_model(db)

    await seed(create_fake_services)

    async with Session() as db:
        await check_embedding_model(db)
        assert set(await db.scalars(select(ReviewEmbedding.model))) == {"fake:other"}
    assert await table_counts() == before
    monkeypatch.undo()
    await seed(create_fake_services)


async def test_wrong_embedding_size_is_reported(ai, monkeypatch):
    monkeypatch.setattr(settings, "EMBEDDING_DIMS", 512)
    with pytest.raises(ValueError, match="EMBEDDING_DIMS"):
        await seed(create_fake_services)
    monkeypatch.undo()
    await seed(create_fake_services)


async def test_graph_counts_equal_plain_sql(ai):
    async with Session() as db:
        ids = list(await db.scalars(select(Product.id)))
        features = list(await db.scalars(select(Feature.feature_name)))
        total = 0
        for feature in features:
            for sentiment in ("positive", "neutral", "negative"):
                expected = await db.execute(
                    PLAIN_SQL,
                    {"feature": feature, "sentiment": sentiment, "ids": ids},
                )
                expected = [tuple(row) for row in expected]
                assert await count_reviews_by_sentiment(db, ids, feature, sentiment) == expected
                total += len(expected)
        assert total > 0
        assert await count_reviews_by_sentiment(db, [], features[0], "positive") == []


async def test_unsafe_input_cannot_change_the_graph_query(ai):
    attack = "x'}) DETACH DELETE p //\"'"
    async with Session() as db:
        assert await count_reviews_by_sentiment(db, [1, 2], attack, "positive") == []
        with pytest.raises(KeyError):
            await count_reviews_by_sentiment(db, [1], "Bluetooth", "any]->() DELETE p //")
        with pytest.raises(ValueError):
            await count_reviews_by_sentiment(db, ["1] RETURN 1 //"], "Bluetooth", "positive")
    with pytest.raises(ValueError):
        cypher_literal(f"x {QUOTE}) AS (a agtype); DROP TABLE users; --")
