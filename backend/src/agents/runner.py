"""Small helpers to run an agent on any LangChain chat model."""

import json5
from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from src.logging import logger
from src.utils.utils import extract_json_blocks


async def run_agent(
    llm: BaseChatModel,
    system_prompt: str,
    user_message: str,
    tools: list[BaseTool] | None = None,
) -> str:
    """Run one agent and return its final answer as text."""
    if not tools:
        reply = await llm.ainvoke([SystemMessage(system_prompt), HumanMessage(user_message)])
        return reply.text
    agent = create_agent(llm, tools=tools, system_prompt=system_prompt)
    result = await agent.ainvoke(
        {"messages": [HumanMessage(user_message)]},
        config={"recursion_limit": 20},
    )
    return result["messages"][-1].text


async def run_structured[T: BaseModel](
    llm: BaseChatModel,
    system_prompt: str,
    user_message: str,
    schema: type[T],
) -> T:
    """Return a validated `schema` object.

    Uses the provider's JSON schema mode. Falls back to reading JSON from a plain
    answer, for models that do not have this mode or fail to follow the schema.
    """
    messages = [SystemMessage(system_prompt), HumanMessage(user_message)]
    try:
        result = await llm.with_structured_output(schema, method="json_schema").ainvoke(messages)
        if result is not None:
            return schema.model_validate(result)
    except Exception as exc:  # providers raise many different error types here
        logger.warning("Structured output failed, reading JSON from text instead: %s", exc)
    return schema.model_validate(first_json((await llm.ainvoke(messages)).text))


def first_json(content: str):
    """Parse the first JSON object or list in a model answer."""
    blocks = extract_json_blocks(content)
    if not blocks:
        raise ValueError(f"No JSON in the model answer: {content[:200]!r}")
    return json5.loads(blocks[0])
