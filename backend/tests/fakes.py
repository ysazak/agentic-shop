"""Fake models, so the tests need no API key and no model server."""

import asyncio
import json
import math
import re
import uuid
import zlib
from collections.abc import Callable
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from src.agents import prompts
from src.config.ai import AIServices, create_memory

DIMS = 768
CARDS = [
    {"type": "feature_card", "title": "Sound", "value": "Hi-Res", "text": "Clear audio"},
    {"type": "text_card", "title": "What reviews say", "content": "Buyers like the sound."},
    {"type": "list_card", "title": "Good to know", "items": ["Black in stock", "Light"]},
]


class FakeEmbeddings(Embeddings):
    """Texts that share words get similar vectors."""

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * DIMS
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vector[zlib.crc32(word.encode()) % DIMS] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


def tool_call(name: str, **args) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"call_{name}"}])


class FakeLLM(BaseChatModel):
    """Answers by agent. `answers` maps an agent name to a value or a function.

    A function gets the messages, and may be async or raise.
    """

    answers: dict[str, Any] = Field(default_factory=dict)
    calls: list[tuple[str, list[BaseMessage]]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake"

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=[tool.name for tool in tools])

    def with_structured_output(self, schema, **kwargs):
        raise NotImplementedError  # like a model without JSON schema mode

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return asyncio.run(self._agenerate(messages))  # Mem0 calls models in a thread

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        agent = agent_name(messages)
        self.calls.append((agent, messages))
        answer = self.answers.get(agent, DEFAULT_ANSWERS[agent])
        if isinstance(answer, Callable):
            answer = answer(messages)
            if hasattr(answer, "__await__"):
                answer = await answer
        if not isinstance(answer, AIMessage):
            # Content blocks instead of a string, as some providers return
            answer = AIMessage([{"type": "text", "text": answer}])
        return ChatResult(generations=[ChatGeneration(message=answer)])

    def called(self, agent: str) -> int:
        return sum(name == agent for name, _ in self.calls)

    def prompt_of(self, agent: str) -> str:
        return next(messages[1].text for name, messages in self.calls if name == agent)


AGENTS = {
    "router": prompts.USER_QUERY_AGENT_PROMPT,
    "planning": prompts.PLANNING_AGENT_PROMPT,
    "personalize": prompts.PRODUCT_PERSONALIZATION_AGENT_PROMPT,
    "reviews": prompts.REVIEWS_AGENT_PROMPT,
    "inventory": prompts.INVENTORY_AGENT_PROMPT,
    "evaluation": prompts.EVALUATION_PROMPT,
    "presentation": prompts.PRESENTATION_AGENT_PROMPT,
}


def agent_name(messages: list[BaseMessage]) -> str:
    system = messages[0].text
    for name, prompt in AGENTS.items():
        if system == prompt:
            return name
    return "feature" if system.startswith("Choose the product feature") else "memory"


def _reviews(messages: list[BaseMessage]):
    if not isinstance(messages[-1], ToolMessage):
        return tool_call("search_product_reviews", query="sound quality")
    return json.dumps({"review_summary": "Buyers like the sound.", "reasoning": ["Likes audio"]})


def _inventory(messages: list[BaseMessage]):
    if not isinstance(messages[-1], ToolMessage):
        return tool_call("find_variants", filters=[{"name": "Color", "values": ["black"]}])
    return json.dumps({"message": "Black is in stock.", "reasoning": ["Prefers black"]})


DEFAULT_ANSWERS = {
    "router": lambda _: tool_call("search_products", product_category="headphones"),
    "planning": '["product_personalization", "reviews", "inventory"]',
    "personalize": '{"product_information": {"custom_description": "Nice"}, "reasoning": ["a"]}',
    "reviews": _reviews,
    "inventory": _inventory,
    "evaluation": "ok",
    "presentation": "```json\n" + json.dumps({"personalization": CARDS}) + "\n```",
    "feature": '{"feature_name": "Noise Cancellation"}',
    # Mem0 skips memories that it already has, so each one is new
    "memory": lambda _: json.dumps({"memory": [{"text": f"Prefers {uuid.uuid4().hex}"}]}),
}


def create_fake_services() -> AIServices:
    llm, embeddings = FakeLLM(), FakeEmbeddings()
    return AIServices(llm=llm, embeddings=embeddings, memory=create_memory(llm, embeddings))
