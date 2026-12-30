"""Apache AGE access. All graph queries of the app live in this file.

To run on a Postgres service without AGE, replace `count_reviews_by_sentiment`
with the plain SQL join in tests/test_seed_and_graph.py: the result is the same.
"""

import json

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.models import Feature, Product, ProductFeature, Review

GRAPH_NAME = "product_review_graph"
SENTIMENT_EDGES = {
    "positive": "positive_sentiment",
    "negative": "negative_sentiment",
    "neutral": "neutral_sentiment",
}
# Tag for the dollar-quoted Cypher string. It must not appear inside the query.
QUOTE = "$age_query$"


def cypher_literal(value) -> str:
    """Encode a value for Cypher. Its string, list and null syntax accepts JSON."""
    literal = json.dumps(value, ensure_ascii=False)
    if QUOTE in literal:
        raise ValueError("Value cannot be used in a Cypher query")
    return literal


async def _cypher(db: AsyncSession, query: str, columns: str = "result agtype"):
    # AGE only accepts a literal query string, so bind parameters are not possible.
    # Every value must go through cypher_literal().
    await db.execute(text('SET LOCAL search_path = ag_catalog, "$user", public'))
    connection = await db.connection()
    return await connection.exec_driver_sql(
        f"SELECT * FROM ag_catalog.cypher('{GRAPH_NAME}', {QUOTE} {query} {QUOTE}) AS ({columns})",
    )


async def graph_exists(db: AsyncSession) -> bool:
    query = text("SELECT 1 FROM ag_catalog.ag_graph WHERE name = :name")
    return await db.scalar(query, {"name": GRAPH_NAME}) is not None


async def create_graph(
    db: AsyncSession,
    products: list[Product],
    features: list[Feature],
    reviews: list[Review],
    product_features: list[ProductFeature],
) -> None:
    """Build the product-review-feature graph in the caller's transaction."""
    await db.execute(text('SET LOCAL search_path = ag_catalog, "$user", public'))
    await db.execute(text("SELECT ag_catalog.create_graph(:name)"), {"name": GRAPH_NAME})

    for p in products:
        await _cypher(
            db,
            f"CREATE (:Product {{id: {int(p.id)}, name: {cypher_literal(p.name)}, "
            f"category: {cypher_literal(p.category)}}})",
        )
    for f in features:
        await _cypher(
            db,
            f"CREATE (:Feature {{id: {int(f.id)}, name: {cypher_literal(f.feature_name)}, "
            f"categories: {cypher_literal(f.categories)}}})",
        )
    for r in reviews:
        await _cypher(
            db,
            f"CREATE (:Review {{id: {int(r.id)}, product_id: {int(r.product_id)}, "
            f"feature_id: {cypher_literal(r.feature_id)}, "
            f"sentiment: {cypher_literal(r.sentiment)}, text: {cypher_literal(r.review)}}})",
        )
    for pf in product_features:
        await _cypher(
            db,
            f"MATCH (p:Product {{id: {int(pf.product_id)}}}), (f:Feature {{id: {int(pf.feature_id)}}}) "
            "CREATE (p)-[:HAS_FEATURE]->(f)",
        )
    await _cypher(
        db,
        "MATCH (p:Product), (r:Review) WHERE p.id = r.product_id CREATE (p)-[:HAS_REVIEW]->(r)",
    )
    for sentiment, edge in SENTIMENT_EDGES.items():
        await _cypher(
            db,
            "MATCH (r:Review), (f:Feature) "
            f"WHERE r.feature_id = f.id AND r.sentiment = '{sentiment}' "
            f"CREATE (r)-[:{edge} {{product_id: r.product_id}}]->(f)",
        )


async def count_reviews_by_sentiment(
    db: AsyncSession,
    product_ids: list[int],
    feature_name: str,
    sentiment: str,
) -> list[tuple[int, int]]:
    """Return (product_id, review count), highest count first."""
    if not product_ids:
        return []
    edge = SENTIMENT_EDGES[sentiment]
    result = await _cypher(
        db,
        f"""
        MATCH (p:Product)-[:HAS_FEATURE]->(f:Feature {{name: {cypher_literal(feature_name)}}})
        WHERE p.id IN {cypher_literal([int(i) for i in product_ids])}
        MATCH (f)<-[rel:{edge} {{product_id: p.id}}]-(:Review)
        RETURN p.id, count(rel)
        """,
        "product_id agtype, review_count agtype",
    )
    rows = [(int(row[0]), int(row[1])) for row in result.fetchall()]
    return sorted(rows, key=lambda row: (-row[1], row[0]))
