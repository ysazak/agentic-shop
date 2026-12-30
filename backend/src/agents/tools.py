"""Tools of the inventory and reviews agents.

Every tool is created for one product. The model never chooses the product ID and
never writes SQL.
"""

from langchain_core.embeddings import Embeddings
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from src.config.config import settings
from src.database import Session
from src.repository import VariantRepository
from src.repository.embeddings import search_reviews


class AttributeFilter(BaseModel):
    name: str = Field(description="Attribute name, for example: color")
    values: list[str] = Field(description="Accepted values, for example: [black, grey]")


def create_inventory_tools(product_id: int) -> list[BaseTool]:
    async def load_variants() -> list[dict]:
        async with Session() as db:
            variants = await VariantRepository(db).get_variants_by_product_id(product_id)
        return [
            {
                "price": float(variant.price),
                "in_stock": variant.in_stock,
                "attributes": {a.attribute_name: a.attribute_value for a in variant.attributes},
            }
            for variant in variants
        ]

    @tool
    async def get_product_attributes() -> dict[str, list[str]]:
        """Get all attributes of the current product, each with all its available values."""
        attributes: dict[str, set[str]] = {}
        for variant in await load_variants():
            for name, value in variant["attributes"].items():
                attributes.setdefault(name, set()).add(value)
        return {name: sorted(values) for name, values in attributes.items()}

    @tool
    async def find_variants(filters: list[AttributeFilter]) -> list[dict] | str:
        """Find variants of the current product, with price and stock.

        A variant must match every filter. Within one filter, any value is accepted.
        Upper and lower case do not matter.
        """
        wanted = {f.name.strip().lower(): {v.strip().lower() for v in f.values} for f in filters}
        matches = [
            variant
            for variant in await load_variants()
            if all(
                {k.lower(): v.lower() for k, v in variant["attributes"].items()}.get(name) in values
                for name, values in wanted.items()
            )
        ]
        return matches or "No matching variants."

    return [get_product_attributes, find_variants]


def create_review_tools(product_id: int, embeddings: Embeddings) -> list[BaseTool]:
    @tool
    async def search_product_reviews(query: str) -> str:
        """Find the customer reviews of the current product that are most relevant to a query."""
        vector = await embeddings.aembed_query(query)
        async with Session() as db:
            reviews = await search_reviews(db, vector, product_id, settings.TOP_K)
        if not reviews:
            return "This product has no reviews."
        return "\n\n".join(f"[review_id: {r.review_id}] {r.content}" for r in reviews)

    return [search_product_reviews]
