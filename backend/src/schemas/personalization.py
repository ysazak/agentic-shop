from typing import Literal

from pydantic import BaseModel

from src.schemas.enums import StatusEnum


class ListItem(BaseModel):
    type: Literal["list_card"]
    title: str
    items: list[str]


class TextCard(BaseModel):
    type: Literal["text_card"]
    title: str
    content: str


class FeatureCard(BaseModel):
    type: Literal["feature_card"]
    title: str
    value: str
    text: str


class PersonalizationSection(BaseModel):
    personalization: list[ListItem | TextCard | FeatureCard]


class PersonalizationResponseSchema(BaseModel):
    product_id: int
    user_id: int
    # None while the workflow runs or after it failed
    personalization: list[ListItem | TextCard | FeatureCard] | None
    status: StatusEnum


class PersonalizationRequest(BaseModel):
    fault_correction: bool = False
