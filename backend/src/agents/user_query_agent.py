"""Router of the search box: sends each user query to exactly one tool."""

import asyncio
from collections.abc import Awaitable, Callable
from functools import partial
from typing import Any, Literal

from fastapi import BackgroundTasks
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, ValidationError, field_validator
from sqlalchemy import select

from src.agents.prompts import USER_QUERY_AGENT_PROMPT
from src.agents.runner import run_structured
from src.config.ai import AIServices
from src.config.config import settings
from src.database import Session
from src.logging import logger
from src.models import Feature
from src.repository.graph import count_reviews_by_sentiment
from src.schemas.enums import EventType, StatusEnum, UserQueryAgentAction
from src.schemas.products import ProductSearchResponseSchema
from src.services.agent_steps import new_trace_id, record_step, to_json
from src.services.agent_workflow import MultiAgentWorkflowService
from src.services.product_search import product_search
from src.trace_parser.enums import NodeLabel
from src.utils.utils import set_personalization_status
from src.workflows.utils import run_workflows_in_background, send_stream_event

Category = Literal["headphones", "tablets", "smartwatch"]


class AboutProductArgs(BaseModel):
    query: str = Field(description="The command or question of the user")


class SearchArgs(BaseModel):
    product_category: Category | None = Field(
        description="The kind of product the user wants: headphones (also headsets, "
        "earphones and earbuds), "
        "tablets, or smartwatch (also fitness watches). Use null only when the user wants "
        "something else, for example a laptop.",
    )
    colors: list[str] = Field(
        default=[],
        description="Colors the user asks for, as basic English color names, for example "
        '["red"]. Correct clear typing mistakes: "read headset" means red. '
        "Empty when the user names no color.",
    )

    @field_validator("colors", mode="before")
    @classmethod
    def _normalize_colors(cls, value: Any) -> Any:
        if value is None:
            return []
        if isinstance(value, list):
            names = [str(color).strip().lower() for color in value]
            return ["gray" if name == "grey" else name for name in names if name]
        return value


class SentimentSearchArgs(SearchArgs):
    product_feature: str = Field(
        description='The product feature to focus on, for example "noise cancellation"',
    )
    sentiment: Literal["positive", "neutral", "negative"] = Field(
        description="Sentiment of the reviews to look for",
    )


class MatchedFeature(BaseModel):
    feature_name: str | None = Field(description="Exact name from the list, or null")


TOOLS = {
    "query_about_product": (
        NodeLabel.QUERY_ABOUT_PRODUCT,
        AboutProductArgs,
        (
            "Answer a question or follow an instruction about the product the user is viewing, and "
            "update the personalized section. For example: summarize its reviews, regenerate the "
            "personalization, check its availability. This does not search for products.\n"
            'Examples: "Highlight feedback about bluetooth connectivity", '
            '"Show summary of critical reviews about durability", '
            '"Is this product available in red", "Generate a personalized section for me"'
        ),
    ),
    "search_products": (
        NodeLabel.SEARCH_PRODUCTS,
        SearchArgs,
        (
            "Search for products by their description and specifications.\n"
            'Examples: "Wireless headphones", "Red headset", "Tablets with 8GB RAM", "Tablet with fast charging", '
            '"Earphones with bluetooth", "Fitness Smartwatches"'
        ),
    ),
    "query_reviews_with_sentiment": (
        NodeLabel.QUERY_REVIEWS_WITH_SENTIMENTS,
        SentimentSearchArgs,
        (
            "Search for products by what reviews say about one product feature.\n"
            'Examples: "Headphones with positive reviews about noise cancellation", '
            '"Tablet with good fast charging", "Smartwatch with great heart monitoring"'
        ),
    ),
}


class UserQueryAgent:
    def __init__(
        self,
        ai: AIServices,
        user_query: str,
        user_id: int,
        message_queue: asyncio.Queue,
        background_tasks: BackgroundTasks,
        product_id: int | None = None,
    ):
        self.ai = ai
        self.user_query = user_query
        self.user_id = user_id
        self.product_id = product_id
        self.message_queue = message_queue
        self.background_tasks = background_tasks
        self.trace_id = new_trace_id()

    async def run(self) -> None:
        name, args = await self._choose_tool()
        label = TOOLS[name][0]
        handler: Callable[..., Awaitable[dict | None]] = getattr(self, name)
        async with record_step(self.trace_id, label, to_json(args)) as step:
            result = await handler(**args)
            if result:
                step.output = to_json(result)

    async def _choose_tool(self) -> tuple[str, dict[str, Any]]:
        tools = [
            StructuredTool(name=name, description=description, args_schema=schema)
            for name, (_, schema, description) in TOOLS.items()
        ]
        async with record_step(
            self.trace_id,
            NodeLabel.USER_QUERY_AGENT,
            self.user_query,
        ) as step:
            # The tool call is not forced: some models reject that option.
            async with asyncio.timeout(settings.AGENT_TIMEOUT):
                reply = await self.ai.llm.bind_tools(tools).ainvoke(
                    [
                        SystemMessage(USER_QUERY_AGENT_PROMPT),
                        HumanMessage(f"{self._page_context()}\nUser query: {self.user_query}"),
                    ],
                )
            name, args = self._read_tool_call(reply.tool_calls)
            step.output = name
        logger.info("Router chose %s with %s", name, args)
        return name, args

    def _page_context(self) -> str:
        if self.product_id is None:
            return "The user is on the product list. No product is selected."
        return "The user is on the page of one selected product."

    def _read_tool_call(self, tool_calls: list[dict]) -> tuple[str, dict[str, Any]]:
        for call in tool_calls:
            if call["name"] not in TOOLS:
                continue
            try:
                schema = TOOLS[call["name"]][1]
                return call["name"], schema.model_validate(call["args"]).model_dump()
            except ValidationError as exc:
                logger.warning("Router sent invalid arguments: %s", exc)
        # No usable tool call
        if self.product_id is not None:
            return "query_about_product", {"query": self.user_query}
        return "search_products", {"product_category": None, "all_categories": True}

    # --- Tools ---

    async def query_about_product(self, query: str) -> None:
        if self.product_id is None:
            await self._send({}, EventType.PERSONALIZATION_WORKFLOW)
            return

        await self._send(
            {"message": "Your personalized section is being generated"},
            EventType.PERSONALIZATION_WORKFLOW,
        )
        async with Session() as db:
            await set_personalization_status(
                db,
                self.user_id,
                self.product_id,
                StatusEnum.running,
            )
        section = await MultiAgentWorkflowService(
            self.ai,
            self.user_id,
            self.product_id,
            trace_id=self.trace_id,
            message_queue=self.message_queue,
        ).run(self.user_query)
        await self._send(
            {"personalization": section.personalization},
            EventType.PERSONALIZATION_WORKFLOW,
        )

    async def search_products(
        self,
        product_category: str | None,
        colors: list[str] | None = None,
        all_categories: bool = False,
    ) -> dict:
        if not product_category and not all_categories:
            return await self._send_products([])
        products, message = await self._search(product_category, colors)
        return await self._send_products(products, message)

    async def query_reviews_with_sentiment(
        self,
        product_category: str | None,
        product_feature: str,
        sentiment: str,
        colors: list[str] | None = None,
    ) -> dict:
        if not product_category:
            return await self._send_products([])

        found, message = await self._search(product_category, colors)
        feature = await self._match_feature(product_feature)
        if feature:
            async with Session() as db:
                counts = await count_reviews_by_sentiment(
                    db,
                    [product.id for product in found],
                    feature,
                    sentiment,
                )
            by_id = {product.id: product for product in found}
            matches = [by_id[product_id] for product_id, _ in counts]
            if matches:
                return await self._send_products(matches, message)
        return await self._send_products(
            found,
            message or "No sentiment-based matches found. Showing similar products instead.",
        )

    # --- Helpers ---

    async def _search(
        self,
        category: str | None,
        colors: list[str] | None,
    ) -> tuple[list[ProductSearchResponseSchema], str]:
        """Find products, and a message when no product has the wanted color."""
        search = partial(
            product_search,
            self.ai.embeddings,
            self.user_query,
            self.user_id,
            category,
        )
        products = await search(colors)
        if products or not colors:
            return products, ""
        return await search(), (
            f"No products found in {' or '.join(colors)}. Showing similar products instead."
        )

    async def _match_feature(self, product_feature: str) -> str | None:
        """Map the user's words to a feature name that exists in the database."""
        async with Session() as db:
            names = list(await db.scalars(select(Feature.feature_name)))
        by_lower_name = {name.lower(): name for name in names}
        if exact := by_lower_name.get(product_feature.strip().lower()):
            return exact

        async with asyncio.timeout(settings.AGENT_TIMEOUT):
            match = await run_structured(
                self.ai.llm,
                "Choose the product feature from the list that means the same as the user's words. "
                "Use null when none fits. Answer only with JSON: "
                '{"feature_name": "<name or null>"}\n'
                f"Features: {', '.join(sorted(names))}",
                product_feature,
                MatchedFeature,
            )
        # Never trust the model's text: only names from the database go into the graph query.
        return by_lower_name.get((match.feature_name or "").strip().lower())

    async def _send_products(
        self,
        products: list[ProductSearchResponseSchema],
        message: str = "",
    ) -> dict:
        products = products[: settings.PRODUCT_SEARCH_RESPONSE_SIZE]
        await self._send(
            {
                "products": [product.model_dump() for product in products],
                "agent_action": UserQueryAgentAction.PRODUCT_SEARCH.value,
                "trace_id": self.trace_id,
                "message": message,
            },
            EventType.PRODUCT_SEARCH,
        )
        await run_workflows_in_background(
            self.ai,
            self.user_id,
            [product.id for product in products[: settings.MAX_PRODUCTS_FOR_PERSONALIZATION]],
            self.background_tasks,
        )
        return {"products": [product.name for product in products], "message": message}

    async def _send(self, data: dict, event_type: EventType) -> None:
        await send_stream_event(data, event_type.value, self.product_id, self.message_queue)
