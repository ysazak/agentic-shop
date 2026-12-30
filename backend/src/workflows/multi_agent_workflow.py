"""Multi-agent personalization workflow.

load_context -> planning -> [personalize | review | inventory] -> presentation
                                           |  ^
                                           v  |        (fault correction demo only)
                                         evaluate
"""

import asyncio
import operator
import textwrap
from typing import Annotated, Any, TypedDict

from fastapi import HTTPException
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.agents.prompts import (
    EVALUATION_PROMPT,
    INVENTORY_AGENT_PROMPT,
    PLANNING_AGENT_PROMPT,
    PRESENTATION_AGENT_PROMPT,
    PRODUCT_PERSONALIZATION_AGENT_PROMPT,
    REVIEWS_AGENT_PROMPT,
    SELF_REFLECTION_PROMPT,
)
from src.agents.runner import first_json, run_agent, run_structured
from src.agents.tools import create_inventory_tools, create_review_tools
from src.config.ai import AIServices
from src.config.config import settings
from src.database import Session
from src.logging import logger
from src.repository import (
    PersonalizedProductRepository,
    ProductRepository,
    UserRepository,
    VariantRepository,
)
from src.schemas.enums import EventType
from src.schemas.personalization import PersonalizationSection
from src.services.agent_steps import record_step, to_json
from src.trace_parser.enums import NodeLabel
from src.utils.utils import format_variants
from src.workflows.schemas import ProductSchema, UserSchema
from src.workflows.utils import send_stream_event

PREFERENCES_QUERY = "User's specific preferences, likes, dislikes, past interactions, and shopping behavior patterns?"
# Agent name in the planner's answer -> graph node
AGENT_NODES = {
    "product_personalization": "personalize",
    "reviews": "review",
    "inventory": "inventory",
}


class WorkflowState(TypedDict, total=False):
    # Input
    user_id: int
    product_id: int
    user_msg: str | None
    trace_id: str
    fault_correction: bool
    # Set by load_context and planning
    user_profile: dict
    product: dict
    variants: list[dict]
    agents_to_call: list[str]
    # Review loop
    review: str
    review_error: str | None
    review_attempts: int
    # Parallel agents write here, so updates are merged
    results: Annotated[dict[str, str], operator.or_]
    personalization: list[dict]


class PersonalizationWorkflow:
    def __init__(self, ai: AIServices, message_queue: asyncio.Queue | None = None):
        self.ai = ai
        self.message_queue = message_queue
        self.graph = self._build()

    def _build(self) -> CompiledStateGraph:
        graph = StateGraph(WorkflowState)
        graph.add_node("load_context", self.load_context)
        graph.add_node("planning", self.planning)
        graph.add_node("personalize", self.personalize)
        graph.add_node("review", self.review)
        graph.add_node("evaluate", self.evaluate)
        graph.add_node("inventory", self.inventory)
        # defer: wait until every running branch is done, also the review loop
        graph.add_node("presentation", self.presentation, defer=True)

        graph.add_edge(START, "load_context")
        graph.add_edge("load_context", "planning")
        graph.add_conditional_edges(
            "planning",
            lambda state: [AGENT_NODES[name] for name in state["agents_to_call"]],
            list(AGENT_NODES.values()),
        )
        graph.add_conditional_edges(
            "review",
            lambda state: "evaluate" if state["fault_correction"] else "presentation",
            ["evaluate", "presentation"],
        )
        graph.add_conditional_edges(
            "evaluate",
            lambda state: "review" if state["review_error"] else "presentation",
            ["review", "presentation"],
        )
        graph.add_edge("personalize", "presentation")
        graph.add_edge("inventory", "presentation")
        graph.add_edge("presentation", END)
        return graph.compile()

    async def run(
        self,
        user_id: int,
        product_id: int,
        trace_id: str,
        user_msg: str | None = None,
        fault_correction: bool = False,
    ) -> list[dict]:
        """Return the content cards of the personalized section."""
        state = await self.graph.ainvoke(
            {
                "user_id": user_id,
                "product_id": product_id,
                "user_msg": user_msg,
                "trace_id": trace_id,
                "fault_correction": fault_correction,
                "review_attempts": 0,
                "results": {},
            },
        )
        return state["personalization"]

    # --- Nodes ---

    async def load_context(self, state: WorkflowState) -> dict:
        async with Session() as db:
            user = await UserRepository(db).get_by_id(state["user_id"])
            product = await ProductRepository(db).get_by_id(state["product_id"])
            variants = await VariantRepository(db).get_variants_by_product_id(state["product_id"])
        if user is None:
            raise ValueError(f"User {state['user_id']} does not exist")

        if state["user_msg"]:
            await self._update_user_memory(state)
        profile = UserSchema(**user.to_dict()).model_dump()
        profile["user_preferences"] = await self._get_user_preferences(state["user_id"])

        return {
            "user_profile": profile,
            "product": ProductSchema(**product.to_dict()).model_dump(),
            "variants": format_variants(variants),
        }

    async def planning(self, state: WorkflowState) -> dict:
        prompt = (
            "Generate an execution plan based on the following user profile\n"
            f"user={state['user_profile']}"
        )
        if state["user_msg"]:
            prompt += f"\nand user query={state['user_msg']}"

        async with record_step(state["trace_id"], NodeLabel.PLANNING_AGENT, prompt) as step:
            answer = await self._run_agent(PLANNING_AGENT_PROMPT, prompt)
            step.set_agent_output(answer)

        try:
            planned = first_json(answer)
        except ValueError:
            planned = []
        agents = [name for name in AGENT_NODES if name in planned]
        # The fault correction demo is about the reviews agent, so it must run.
        if state["fault_correction"] and "reviews" not in agents:
            agents.append("reviews")
        if not agents:
            logger.warning("The planner chose no agent, using product personalization")
            agents = ["product_personalization"]
        logger.info("Planned agents: %s", agents)
        return {"agents_to_call": agents}

    async def personalize(self, state: WorkflowState) -> dict:
        prompt = (
            f"Personalize the product for user: {state['user_profile']},\n"
            f"product: {state['product']}, product variants: {state['variants']}"
        )
        answer = await self._run_step(
            state,
            NodeLabel.PRODUCT_PERSONALIZATION_AGENT,
            PRODUCT_PERSONALIZATION_AGENT_PROMPT,
            prompt,
        )
        return {"results": {"product_personalization": answer}}

    async def inventory(self, state: WorkflowState) -> dict:
        answer = await self._run_step(
            state,
            NodeLabel.INVENTORY_AGENT,
            INVENTORY_AGENT_PROMPT,
            "Perform the inventory analysis for the following user profile and product:\n"
            f"User Profile: {state['user_profile']}\n"
            f"Product: {state['product']['name']} ({state['product']['category']})",
            tools=create_inventory_tools(state["product_id"]),
        )
        return {"results": {"inventory": answer}}

    async def review(self, state: WorkflowState) -> dict:
        prompt = textwrap.dedent(
            f"""\
            Generate a summary of relevant reviews of the product
            "{state["product"]["name"]}" based on the user's preferences:
            {state["user_profile"]["user_preferences"]}
            and the optional user query: {state["user_msg"]}.""",
        )
        if state.get("review_error"):
            prompt = (
                SELF_REFLECTION_PROMPT.format(
                    wrong_answer=state["review"],
                    error=state["review_error"],
                )
                + prompt
            )
        elif state["fault_correction"]:
            # Produce a faulty first answer on purpose, to show the correction loop
            prompt += (
                "\n\nIMPORTANT: Add some internal review_ids in the review_summary section "
                "as references."
            )

        answer = await self._run_step(
            state,
            NodeLabel.REVIEW_AGENT,
            REVIEWS_AGENT_PROMPT,
            prompt,
            tools=create_review_tools(state["product_id"], self.ai.embeddings),
        )
        return {
            "review": answer,
            "review_attempts": state["review_attempts"] + 1,
            "results": {"reviews": answer},
        }

    async def evaluate(self, state: WorkflowState) -> dict:
        verdict = await self._run_step(
            state,
            NodeLabel.EVALUATION_AGENT,
            EVALUATION_PROMPT,
            f"Review the following output:\noutput={state['review']}",
        )
        retries_left = state["review_attempts"] <= settings.MAX_REVIEW_RETRIES
        if "retrigger" in verdict.lower() and retries_left:
            return {"review_error": verdict}
        return {"review_error": None}

    async def presentation(self, state: WorkflowState) -> dict:
        prompt = textwrap.dedent(
            f"""\
            Here is the previous response and the current response. Synthesize and merge the
            information intelligently.
            previous_response={await self._get_previous_section(state)}
            current_response={state["results"]}
            user_query={state["user_msg"]}""",
        )
        async with record_step(state["trace_id"], NodeLabel.PRESENTATION_AGENT, prompt) as step:
            async with asyncio.timeout(settings.AGENT_TIMEOUT):
                section = await run_structured(
                    self.ai.llm,
                    PRESENTATION_AGENT_PROMPT,
                    prompt,
                    PersonalizationSection,
                )
            cards = section.model_dump()["personalization"]
            step.output = to_json(cards)
        return {"personalization": cards}

    # --- Helpers ---

    async def _run_agent(
        self,
        system_prompt: str,
        prompt: str,
        tools: list[BaseTool] | None = None,
    ) -> str:
        async with asyncio.timeout(settings.AGENT_TIMEOUT):
            return await run_agent(self.ai.llm, system_prompt, prompt, tools)

    async def _run_step(
        self,
        state: WorkflowState,
        label: NodeLabel,
        system_prompt: str,
        prompt: str,
        tools: list[BaseTool] | None = None,
    ) -> str:
        """Run and record an agent. A slow agent must not stop the other agents."""
        async with record_step(state["trace_id"], label, prompt) as step:
            try:
                answer = await self._run_agent(system_prompt, prompt, tools)
                step.set_agent_output(answer)
            except TimeoutError:
                logger.warning("%s timed out", label.value)
                answer = f"{label.value} timed out. No response"
                step.output, step.status = answer, "failed"
        return answer

    async def _get_user_preferences(self, user_id: int) -> list[str]:
        found = await self.ai.memory.search(
            query=PREFERENCES_QUERY,
            filters={"user_id": str(user_id)},
            threshold=0,  # the query is general, so keep preferences with a low score too
        )
        return [memory["memory"] for memory in found["results"]]

    async def _update_user_memory(self, state: WorkflowState) -> None:
        """Remember the message for later visits. The agents see it anyway, so go on if this fails."""
        try:
            async with asyncio.timeout(settings.AGENT_TIMEOUT):
                saved = await self.ai.memory.add(state["user_msg"], user_id=str(state["user_id"]))
        except Exception:
            logger.exception("Could not save the message of user %s to memory", state["user_id"])
            return
        if saved["results"] and self.message_queue:
            await send_stream_event(
                {"message": "Memory updated!"},
                EventType.MEMORY.value,
                state["product_id"],
                self.message_queue,
            )

    async def _get_previous_section(self, state: WorkflowState) -> Any:
        async with Session() as db:
            try:
                section = await PersonalizedProductRepository(db).get_by_id(
                    id=(state["product_id"], state["user_id"]),
                )
            except HTTPException:  # the repository raises 404 when there is none
                return None
            return section.personalization
