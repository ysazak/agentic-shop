import traceback

from langchain_core.embeddings import Embeddings
from sqlalchemy import func
from sqlalchemy.future import select
from sqlalchemy.orm import selectinload

from src.config.config import settings
from src.database import Session
from src.logging import logger
from src.models.products import Product
from src.models.reviews import Review
from src.models.users import User
from src.models.variants import Variant
from src.repository.embeddings import search_product_ids
from src.schemas.products import ProductSearchResponseSchema


async def save_user_search(user_id: int, user_search: str) -> None:
    """
    Save the user's search query to the PostgreSQL database.
    Args:
        db (AsyncSession): The database session.
        user_id (int): The user ID.
        user_search (str): The search query string.
    Returns:
        None
    Raises:
        Exception: If there is an error during the database operation.
    """

    try:
        logger.info(
            f"Saving user search query '{user_search}' to database for user ID: {user_id}",
        )

        async with Session() as db:
            user = await db.execute(select(User).filter(User.id == user_id))
            user = user.scalars().one_or_none()
            if not user:
                return

            if user.search_history is None:
                user.search_history = []
            user.search_history = [user_search] + user.search_history
            user.search_history = user.search_history[:5]  # keep only the last 5 searches
            await db.commit()

    except Exception as e:
        logger.error(
            f"Error saving user search query to database: {e}\n{traceback.format_exc()}",
        )
        raise


async def get_products_by_ids(
    product_ids: list[int],
) -> list[ProductSearchResponseSchema]:
    """
    Fetch product details from the PostgreSQL database.
    Args:
        db (AsyncSession): The database session.
        product_ids (List[str]): A list of product IDs to fetch from the database.
    Returns:
        List[Dict]: A list of dictionaries containing the product details.
    """

    if not product_ids:
        logger.info("No product IDs provided for fetching products.")
        return []

    try:
        logger.info(f"Fetching products from database: {product_ids}")

        async with Session() as db:
            # Fetch products with images and rating
            result = await db.execute(
                select(
                    Product,
                    func.coalesce(func.avg(Review.rating), 0).label("average_rating"),
                )
                .outerjoin(Review, Product.id == Review.product_id)
                .options(
                    selectinload(Product.images),
                    selectinload(Product.reviews),
                    selectinload(Product.variants).selectinload(Variant.attributes),
                )
                .filter(Product.id.in_(product_ids))
                .group_by(Product.id),
            )
            products_with_ratings = list(result.all())

        # Extract products and their average ratings
        products = [row[0] for row in products_with_ratings]
        product_ratings = {str(row[0].id): round(row[1], 2) for row in products_with_ratings}

        # creating dictionary for faster lookup
        product_dict = {product.id: product for product in products}

        # Make the order of the retrieved products from the database the same as retrieved from the vector store
        sorted_products = [
            product_dict[prod_id] for prod_id in product_ids if prod_id in product_dict
        ]

        # Pydantic model validation
        products_validated = [
            ProductSearchResponseSchema.model_validate(
                {
                    **product.__dict__,
                    "average_rating": product_ratings[str(product.id)],
                    "colors": product.colors,
                },
                from_attributes=True,
            )
            for product in sorted_products
        ]

        return products_validated
    except Exception as e:
        logger.error(
            f"Error fetching products from database: {e}\n{traceback.format_exc()}",
        )
        raise


async def product_search(
    embeddings: Embeddings,
    query: str,
    user_id: int,
    product_category: str | None = None,
    colors: list[str] | None = None,
) -> list[ProductSearchResponseSchema]:
    """Find the products most similar to the query. No category or color means all of them."""
    vector = await embeddings.aembed_query(query)
    async with Session() as db:
        product_ids = await search_product_ids(
            db,
            vector,
            product_category,
            settings.TOP_K,
            colors,
        )
    logger.info("Vector search found %s products for query: %s", len(product_ids), query)
    if not product_ids:
        return []
    products = await get_products_by_ids(product_ids)
    await save_user_search(user_id=user_id, user_search=query)
    return products
