import asyncio
import itertools
import json

import pytest
from fastapi import HTTPException
from langchain_core.messages import ToolMessage

from src.agents.tools import create_inventory_tools
from src.config.config import settings
from src.database import Session
from src.repository import PersonalizedProductRepository
from src.schemas.enums import StatusEnum
from src.services.agent_steps import get_steps
from src.services.agent_workflow import MultiAgentWorkflowService
from src.trace_parser import build_product_flow
from tests.fakes import CARDS

PRODUCT_ID = 1
USER_ID = 1
AGENTS = {
    "product_personalization": "personalize",
    "reviews": "reviews",
    "inventory": "inventory",
}


async def run(ai, user_query=None, **kwargs):
    service = MultiAgentWorkflowService(ai, USER_ID, PRODUCT_ID, **kwargs)
    section = await service.run(user_query)
    return section, await get_steps(service.trace_id)


def labels(flow: dict, status: str = "triggered") -> list[str]:
    return [node["data"]["label"] for node in flow["nodes"] if node["status"] == status]


@pytest.mark.parametrize(
    "plan",
    [
        ["product_personalization"],
        ["reviews"],
        ["inventory"],
        ["product_personalization", "reviews"],
        ["product_personalization", "inventory"],
        ["reviews", "inventory"],
        ["product_personalization", "reviews", "inventory"],
    ],
)
async def test_only_planned_agents_run(ai, llm, plan):
    llm.answers["planning"] = json.dumps(plan)
    section, steps = await run(ai)

    assert section.status is StatusEnum.done
    assert section.personalization == CARDS
    assert {name for name in AGENTS if llm.called(AGENTS[name])} == set(plan)
    assert [step.label for step in steps].count("Presentation Agent") == 1
    assert llm.called("evaluation") == 0


@pytest.mark.parametrize("answer", ["[]", "no plan", '["unknown_agent"]'])
async def test_unusable_plan_falls_back_to_personalization(ai, llm, answer):
    llm.answers["planning"] = answer
    section, _ = await run(ai)
    assert section.status is StatusEnum.done
    assert llm.called("personalize") == 1
    assert llm.called("reviews") == llm.called("inventory") == 0


async def test_presentation_sees_all_agent_results(ai, llm):
    await run(ai)
    prompt = llm.prompt_of("presentation")
    for text in ("Nice", "Buyers like the sound.", "Black is in stock."):
        assert text in prompt


async def test_agents_get_all_saved_preferences(ai, llm):
    memories = await ai.memory.get_all(filters={"user_id": str(USER_ID)})
    await run(ai)
    prompt = llm.prompt_of("planning")
    assert len(memories["results"]) >= 5
    assert all(memory["memory"] in prompt for memory in memories["results"])


async def test_slow_agent_does_not_stop_the_others(ai, llm, monkeypatch):
    monkeypatch.setattr(settings, "AGENT_TIMEOUT", 0.3)

    async def slow(_):
        await asyncio.sleep(5)

    llm.answers["inventory"] = slow
    section, steps = await run(ai)

    assert section.status is StatusEnum.done
    assert "Inventory Agent timed out" in llm.prompt_of("presentation")
    failed = [step for step in steps if step.status == "failed"]
    assert [step.label for step in failed] == ["Inventory Agent"]
    assert "Inventory Agent" in labels(build_product_flow(steps))


async def test_workflow_timeout_is_saved_and_shown(ai, llm, monkeypatch):
    monkeypatch.setattr(settings, "MULTIAGENT_WORKFLOW_TIMEOUT", 0.3)

    async def slow(_):
        await asyncio.sleep(5)

    llm.answers["personalize"] = slow
    service = MultiAgentWorkflowService(ai, USER_ID, PRODUCT_ID)
    with pytest.raises(HTTPException) as error:
        await service.run()
    assert error.value.status_code == 500

    async with Session() as db:
        section = await PersonalizedProductRepository(db).get_by_id((PRODUCT_ID, USER_ID))
    assert section.status is StatusEnum.failed
    flow = build_product_flow(await get_steps(service.trace_id))
    last = flow["nodes"][-1]["data"]
    assert last["label"] == "Workflow Complete"
    assert "TimeoutError" in last["output"]
    stopped = next(
        n for n in flow["nodes"] if n["data"]["label"] == "Product Personalization Agent"
    )
    assert "workflow was stopped" in stopped["data"]["output"]
    assert "Presentation Agent" not in labels(flow)


async def test_failed_run_keeps_previous_content(ai, llm):
    await run(ai)
    llm.answers["presentation"] = "no JSON here"
    with pytest.raises(HTTPException):
        await run(ai)
    async with Session() as db:
        section = await PersonalizedProductRepository(db).get_by_id((PRODUCT_ID, USER_ID))
    assert section.status is StatusEnum.failed
    assert section.personalization == CARDS


async def test_fault_correction_runs_the_review_again(ai, llm):
    verdicts = iter(["retrigger: contains review_id 7", "ok"])
    llm.answers["evaluation"] = lambda _: next(verdicts)
    llm.answers["planning"] = '["inventory"]'  # reviews must run anyway
    section, steps = await run(ai, fault_correction=True)

    assert section.status is StatusEnum.done
    flow = build_product_flow(steps)
    assert labels(flow) == [
        "Planning Agent",
        "Review Agent",
        "Inventory Agent",
        "Evaluation Agent",
        "Review Agent",
        "Evaluation Agent",
        "Presentation Agent",
        "Workflow Complete",
    ]
    second_review = [step for step in steps if step.label == "Review Agent"][1]
    assert "contains review_id 7" in second_review.input
    assert [step.label for step in steps].count("Presentation Agent") == 1
    # The edges form one path through the review loop
    names = {node["id"]: node["data"]["label"] for node in flow["nodes"]}
    review_ids = [i for i, name in names.items() if name in ("Review Agent", "Evaluation Agent")]
    path = [*review_ids, next(i for i, name in names.items() if name == "Presentation Agent")]
    edges = {(edge["source"], edge["target"]) for edge in flow["edges"]}
    assert set(itertools.pairwise(path)) <= edges


async def test_fault_correction_stops_after_the_retry_limit(ai, llm):
    llm.answers["evaluation"] = "retrigger: still wrong"
    section, steps = await run(ai, fault_correction=True)
    assert section.status is StatusEnum.done
    names = [step.label for step in steps]
    assert names.count("Review Agent") == settings.MAX_REVIEW_RETRIES + 1
    assert names.count("Presentation Agent") == 1


async def test_debug_flow_of_a_normal_run(ai, llm):
    llm.answers["planning"] = '["product_personalization", "inventory"]'
    _, steps = await run(ai)
    flow = build_product_flow(steps)

    assert flow["user_query_agent_flow"] is False
    assert labels(flow, "not_triggered") == ["Review Agent"]
    assert [node["id"] for node in flow["nodes"]] == [str(i + 1) for i in range(6)]
    assert [node["level"] for node in flow["nodes"]] == ["0", "1", "1", "1", "2", "3"]
    data = flow["nodes"][1]["data"]
    assert data["reasoning"] == ["a"]
    assert "reasoning" not in data["output"]
    assert data["time"] >= 0


async def test_user_message_updates_memory(ai, llm):
    queue = asyncio.Queue()
    await run(ai, "I like red headphones", message_queue=queue)
    messages = [(await queue.get())["data"]["message"] for _ in range(queue.qsize())]
    assert messages == ["Memory updated!", "Your personalized section has been updated"]
    assert "I like red headphones" in llm.prompt_of("planning")


@pytest.mark.parametrize("problem", ["slow", "error"])
async def test_memory_problem_does_not_stop_the_answer(ai, llm, monkeypatch, problem):
    monkeypatch.setattr(settings, "AGENT_TIMEOUT", 0.5)

    async def add(*args, **kwargs):
        if problem == "error":
            raise RuntimeError("model is down")
        await asyncio.sleep(5)

    monkeypatch.setattr(ai.memory, "add", add)
    queue = asyncio.Queue()
    section, _ = await run(ai, "show bad reviews", message_queue=queue)

    assert section.status is StatusEnum.done
    assert "show bad reviews" in llm.prompt_of("planning")
    messages = [(await queue.get())["data"]["message"] for _ in range(queue.qsize())]
    assert messages == ["Your personalized section has been updated"]


async def test_inventory_tools_use_only_the_given_product(ai):
    get_attributes, find_variants = create_inventory_tools(PRODUCT_ID)
    attributes = await get_attributes.ainvoke({})
    name, values = next(iter(attributes.items()))

    found = await find_variants.ainvoke(
        {"filters": [{"name": name.upper(), "values": [values[0].upper(), "missing"]}]},
    )
    assert found
    assert all(variant["attributes"][name] == values[0] for variant in found)
    everything = await find_variants.ainvoke({"filters": []})
    assert len(everything) >= len(found)

    nothing = await find_variants.ainvoke({"filters": [{"name": name, "values": ["missing"]}]})
    assert nothing == "No matching variants."
    assert "product_id" not in json.dumps(find_variants.args)


async def test_agents_really_call_their_tools(ai, llm):
    await run(ai)
    last_messages = {name: messages[-1] for name, messages in llm.calls}
    assert isinstance(last_messages["reviews"], ToolMessage)
    assert "review_id" in last_messages["reviews"].text
    assert isinstance(last_messages["inventory"], ToolMessage)
    assert (
        "price" in last_messages["inventory"].text
        or "No matching" in last_messages["inventory"].text
    )
