import json
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage
from sqlalchemy import func, select, text

from src.database import Session
from src.models import AgentStep, User
from src.schemas.enums import StatusEnum
from src.utils.utils import set_personalization_status
from tests.fakes import CARDS, tool_call

PRODUCT = "/products/1"


async def query(client, user_query: str, product_id: int | None = None) -> list[dict]:
    response = await client.post(
        "/agents/query",
        json={"user_query": user_query, "product_id": product_id},
    )
    assert response.status_code == 200
    return [json.loads(line) for line in response.text.splitlines()]


async def debug_nodes(client, path: str) -> list[tuple[str, str]]:
    response = await client.get(path)
    assert response.status_code == 200, response.text
    return [(n["data"]["label"], n["status"]) for n in response.json()["nodes"]]


async def test_search_streams_products_and_prepares_sections(client, llm):
    events = await query(client, "headphones with bluetooth")

    assert [event["type"] for event in events] == ["product_search"]
    assert "No product is selected" in llm.prompt_of("router")
    data = events[0]["data"]
    assert data["agent_action"] == "product_search"
    assert len(data["products"]) == 8
    assert {product["category"] for product in data["products"]} == {"headphones"}

    # The first two results were personalized in the background
    for product in data["products"][:2]:
        section = await client.get(f"/products/{product['id']}/personalizations")
        assert section.json()["status"] == "done"
        assert section.json()["personalization"] == CARDS
    third = await client.get(f"/products/{data['products'][2]['id']}/personalizations")
    assert third.status_code == 404

    assert await debug_nodes(client, f"/products/search/debug?trace_id={data['trace_id']}") == [
        ("Command Routing Agent", "triggered"),
        ("Tool: Query Reviews With Sentiments", "not_triggered"),
        ("Tool: Search Products", "triggered"),
        ("Tool: Query About Product", "not_triggered"),
    ]
    async with Session() as db:
        history = await db.scalar(select(User.search_history).filter(User.id == 1))
    assert history[0] == "headphones with bluetooth"


async def test_sentiment_search_returns_best_reviewed_products(client, llm):
    llm.answers["router"] = lambda _: tool_call(
        "query_reviews_with_sentiment",
        product_category="headphones",
        product_feature="noise cancelling",
        sentiment="positive",
    )
    events = await query(client, "headphones with positive reviews about noise cancelling")
    data = events[0]["data"]
    assert data["products"]
    assert data["message"] == ""
    assert llm.called("feature") == 1

    async with Session() as db:
        rows = await db.execute(
            text(
                "SELECT r.product_id, count(*) FROM product_reviews r "
                "JOIN features f ON f.id = r.feature_id "
                "WHERE f.feature_name = 'Noise Cancellation' AND r.sentiment = 'positive' "
                "GROUP BY 1",
            ),
        )
        counts = dict(rows.tuples().all())
    found = [counts[product["id"]] for product in data["products"]]
    assert found == sorted(found, reverse=True)


@pytest.mark.parametrize("answer", ['{"feature_name": null}', '{"feature_name": "Teleport"}'])
async def test_unknown_feature_shows_similar_products(client, llm, answer):
    llm.answers["router"] = lambda _: tool_call(
        "query_reviews_with_sentiment",
        product_category="tablets",
        product_feature="teleport",
        sentiment="positive",
    )
    llm.answers["feature"] = answer
    data = (await query(client, "tablets with good teleport"))[0]["data"]
    assert data["products"]
    assert "Showing similar products" in data["message"]


async def test_no_category_means_no_products(client, llm):
    llm.answers["router"] = lambda _: tool_call("search_products", product_category=None)
    assert (await query(client, "washing machine"))[0]["data"]["products"] == []


@pytest.mark.parametrize(
    "reply",
    [
        AIMessage("I can help you with that!"),
        tool_call("search_products", product_category="cars"),
        tool_call("unknown_tool"),
    ],
)
async def test_router_fallback(client, llm, reply):
    llm.answers["router"] = lambda _: reply
    data = (await query(client, "something nice"))[0]["data"]
    assert len(data["products"]) == 8

    events = await query(client, "is it good?", product_id=1)
    assert events[0]["type"] == "personalization_workflow"
    assert events[-1]["data"]["personalization"] == CARDS


async def test_question_about_a_product(client, llm):
    llm.answers["router"] = lambda _: tool_call("query_about_product", query="show bad reviews")
    events = await query(client, "always show bad reviews", product_id=1)

    assert events[0]["data"]["message"] == "Your personalized section is being generated"
    assert "page of one selected product" in llm.prompt_of("router")
    assert {"message": "Memory updated!"} in [event["data"] for event in events]
    assert events[-1]["data"]["personalization"] == CARDS
    nodes = await debug_nodes(client, f"{PRODUCT}/debug")
    assert nodes[:3] == [
        ("Command Routing Agent", "triggered"),
        ("Tool: Query About Product", "triggered"),
        ("Planning Agent", "triggered"),
    ]
    assert nodes[-1] == ("Workflow Complete", "triggered")


async def test_model_error_ends_the_stream_with_an_error_event(client, llm):
    def fail(_):
        raise RuntimeError("secret provider detail")

    llm.answers["router"] = fail
    events = await query(client, "headphones")
    assert [event["type"] for event in events] == ["error"]
    assert "secret" not in json.dumps(events)


async def test_personalized_section(client, llm):
    assert (await client.get(f"{PRODUCT}/personalizations")).status_code == 404
    assert (await client.get(f"{PRODUCT}/debug")).status_code == 404

    first = await client.post(f"{PRODUCT}/personalizations", json={})
    assert first.status_code == 200, first.text
    assert first.json()["personalization"] == CARDS
    planned = llm.called("planning")
    await client.post(f"{PRODUCT}/personalizations", json={})
    assert llm.called("planning") == planned  # saved result is used

    await client.post(f"{PRODUCT}/personalizations", json={"fault_correction": True})
    assert llm.called("planning") == planned + 1
    assert ("Evaluation Agent", "triggered") in await debug_nodes(client, f"{PRODUCT}/debug")


async def test_failed_section_is_generated_again(client, llm):
    llm.answers["planning"] = lambda _: 1 / 0
    assert (await client.post(f"{PRODUCT}/personalizations", json={})).status_code == 500
    assert (await client.get(f"{PRODUCT}/personalizations")).json()["status"] == "failed"
    llm.answers = {}
    response = await client.post(f"{PRODUCT}/personalizations", json={})
    assert response.json()["status"] == "done"


async def test_run_interrupted_by_a_restart_is_generated_again(client, llm, monkeypatch):
    from src import main

    async with Session() as db:
        await set_personalization_status(db, 1, 1, StatusEnum.running)
    monkeypatch.setattr(main, "create_ai_services", lambda: main.app.state.ai)
    monkeypatch.setattr(main, "engine", AsyncMock())  # keep the connections of the tests
    async with main.lifespan(main.app):
        response = await client.post(f"{PRODUCT}/personalizations", json={})
    assert response.json()["status"] == "done"
    assert llm.called("planning") == 1


async def test_reset(client, ai):
    await client.post(f"{PRODUCT}/personalizations", json={})
    await ai.memory.add("I like red", user_id="1", infer=False)

    response = await client.post("/reset")

    assert response.json() == {"message": "Database reset successful"}
    assert (await client.get(f"{PRODUCT}/personalizations")).status_code == 404
    async with Session() as db:
        assert await db.scalar(select(func.count()).select_from(AgentStep)) == 0
        assert await db.scalar(select(User.search_history).filter(User.id == 1)) is None
    memories = await ai.memory.get_all(filters={"user_id": "1"})
    texts = [memory["memory"] for memory in memories["results"]]
    assert "I prefer black color" in texts
    assert "I like red" not in texts


async def test_read_endpoints(client):
    assert len((await client.get("/users/")).json()) == 3
    assert (await client.get("/users/me")).json()["id"] == 1
    page = (await client.get("/products/?page_size=5")).json()
    assert page["total"] == 56
    assert len(page["products"]) == 5
    assert (await client.get(PRODUCT)).json()["id"] == 1
    assert (await client.get(f"{PRODUCT}/reviews")).json()["reviews"]
    assert (await client.get("/products/search/debug?trace_id=missing")).status_code == 404


async def test_health_and_images(client):
    assert (await client.get("http://test/health")).json() == {"status": "ok"}
    image = await client.get("http://test/data/images/avatar_user_1.png")
    assert image.status_code == 200
