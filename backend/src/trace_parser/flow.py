"""Turns recorded agent steps into the nodes and edges of the debug panel."""

from itertools import pairwise

from src.models import AgentStep
from src.trace_parser.dataclasses import Edge, Node, NodeData
from src.trace_parser.enums import NodeLabel, NodeStatus

SEARCH_TOOLS = [
    NodeLabel.QUERY_REVIEWS_WITH_SENTIMENTS,
    NodeLabel.SEARCH_PRODUCTS,
    NodeLabel.QUERY_ABOUT_PRODUCT,
]
PARALLEL_AGENTS = [
    NodeLabel.PRODUCT_PERSONALIZATION_AGENT,
    NodeLabel.REVIEW_AGENT,
    NodeLabel.INVENTORY_AGENT,
]


def build_search_flow(steps: list[AgentStep]) -> dict:
    """Flow of a product search: the router and all tools, called or not."""
    flow = Flow(steps)
    flow.add_row([NodeLabel.USER_QUERY_AGENT])
    flow.add_row(SEARCH_TOOLS, show_missing=True)
    flow.connect(NodeLabel.USER_QUERY_AGENT, *SEARCH_TOOLS)
    return flow.to_dict()


def build_product_flow(steps: list[AgentStep]) -> dict:
    """Flow of a personalization workflow, with the router when it started the workflow."""
    flow = Flow(steps)
    flow.add_row([NodeLabel.USER_QUERY_AGENT])
    flow.add_row(SEARCH_TOOLS)
    from_router = bool(flow.nodes)
    flow.add_row([NodeLabel.PLANNING_AGENT])
    flow.add_row(PARALLEL_AGENTS, show_missing=True)
    # Fault correction loop: evaluation 1, review 2, evaluation 2, ...
    reviews = flow.steps_of(NodeLabel.REVIEW_AGENT)
    evaluations = flow.steps_of(NodeLabel.EVALUATION_AGENT)
    for i, evaluation in enumerate(evaluations):
        flow.add_step(evaluation)
        if i + 1 < len(reviews):
            flow.add_step(reviews[i + 1])
    flow.add_row([NodeLabel.PRESENTATION_AGENT])
    flow.add_row([NodeLabel.WORKFLOW_COMPLETE])

    flow.connect(NodeLabel.USER_QUERY_AGENT, *SEARCH_TOOLS)
    flow.connect(NodeLabel.QUERY_ABOUT_PRODUCT, NodeLabel.PLANNING_AGENT)
    flow.connect(NodeLabel.PLANNING_AGENT, *PARALLEL_AGENTS)
    for agent in (NodeLabel.PRODUCT_PERSONALIZATION_AGENT, NodeLabel.INVENTORY_AGENT):
        flow.connect(agent, NodeLabel.PRESENTATION_AGENT)
    review_loop = sorted(
        flow.nodes_of(NodeLabel.REVIEW_AGENT) + flow.nodes_of(NodeLabel.EVALUATION_AGENT),
        key=lambda node: node.level,
    )
    review_chain = review_loop + flow.nodes_of(NodeLabel.PRESENTATION_AGENT)
    for source, target in pairwise(review_chain):
        flow.edges.append(Edge(source=source.id, target=target.id))
    flow.connect(NodeLabel.PRESENTATION_AGENT, NodeLabel.WORKFLOW_COMPLETE)
    return flow.to_dict() | {"user_query_agent_flow": from_router}


class Flow:
    """Nodes are added from top to bottom. One row is one level in the diagram."""

    def __init__(self, steps: list[AgentStep]):
        self.steps = steps
        self.nodes: list[Node] = []
        self.edges: list[Edge] = []
        self.level = 0

    def steps_of(self, label: NodeLabel) -> list[AgentStep]:
        return [step for step in self.steps if step.label == label.value]

    def nodes_of(self, label: NodeLabel) -> list[Node]:
        return [node for node in self.nodes if node.data.label == label]

    def add_row(self, labels: list[NodeLabel], show_missing: bool = False) -> None:
        """Add the first step of every label next to each other."""
        added = False
        for label in labels:
            steps = self.steps_of(label)
            if steps:
                self._add_node(label, steps[0])
            elif show_missing:
                self._add_node(label, None)
            else:
                continue
            added = True
        self.level += added

    def add_step(self, step: AgentStep) -> None:
        """Add one step as its own row."""
        self._add_node(NodeLabel(step.label), step)
        self.level += 1

    def connect(self, source: NodeLabel, *targets: NodeLabel) -> None:
        for source_node in self.nodes_of(source)[:1]:
            for target in targets:
                for target_node in self.nodes_of(target)[:1]:
                    self.edges.append(Edge(source=source_node.id, target=target_node.id))

    def _add_node(self, label: NodeLabel, step: AgentStep | None) -> None:
        data = NodeData(label=label)
        if step:
            data.input = step.input
            data.output = step.output
            data.reasoning = step.reasoning
            data.start_time = step.started_at.isoformat()
            data.end_time = step.ended_at.isoformat()
            data.time = (step.ended_at - step.started_at).total_seconds()
        self.nodes.append(
            Node(
                id=len(self.nodes) + 1,
                data=data,
                level=self.level,
                status=NodeStatus.triggered if step else NodeStatus.not_triggered,
            ),
        )

    def to_dict(self) -> dict:
        edges = sorted(self.edges, key=lambda edge: (int(edge.source), int(edge.target)))
        return {
            "nodes": [node.to_dict() for node in self.nodes],
            "edges": [edge.to_dict() for edge in edges],
        }
