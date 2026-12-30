import csv
import json

from sqlalchemy.ext.asyncio import AsyncSession

from src.logging import logger
from src.models.products import PersonalizedProductSection
from src.repository.personalized_product_section import PersonalizedProductRepository
from src.schemas.enums import StatusEnum


def load_csv_data(file_path: str) -> list:
    with open(file_path, "r", encoding="utf-8") as file:
        reader = list(csv.DictReader(file))
        data = [parse_json_fields(row) for row in reader]
    return data


def parse_json_fields(row: dict) -> dict:
    for key, value in row.items():
        try:
            row[key] = json.loads(value)
        except json.JSONDecodeError:
            pass
    return row


def extract_json_blocks(content: str) -> list[str]:
    """
    Extracts all top-level JSON-like blocks ({...} or [...]) from a string,
    including nested blocks.
    """
    blocks = []
    stack = []
    start_idx = None
    for idx, char in enumerate(content):
        if char in "{[":
            if not stack:
                start_idx = idx
            stack.append(char)
        elif char in "}]" and stack:
            open_char = stack.pop()
            # Check for matching pairs
            if (open_char == "{" and char != "}") or (open_char == "[" and char != "]"):
                continue  # ignore mismatched
            if not stack and start_idx is not None:
                blocks.append(content[start_idx : idx + 1])
                start_idx = None
    return blocks


def format_variants(variants) -> list:
    formatted_variants = []
    for variant in variants:
        variant_data = {
            "price": f"${variant.price}",
            "in_stock": variant.in_stock,
        }
        for attribute in variant.attributes:
            variant_data[attribute.attribute_name] = attribute.attribute_value
        formatted_variants.append(variant_data)

    return formatted_variants


async def set_personalization_status(
    db: AsyncSession,
    user_id: int,
    product_id: int,
    status: StatusEnum,
) -> None:
    """Set the status of the personalized product section."""
    personalized_section = PersonalizedProductSection(
        product_id=product_id,
        user_id=user_id,
        status=status,
    )
    await PersonalizedProductRepository(db).add_or_update(personalized_section)
    logger.info(
        "Personalized product section status set to %s for user_id=%s, product_id=%s",
        status.value,
        user_id,
        product_id,
    )
