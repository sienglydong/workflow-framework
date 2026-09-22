"""Nodes and edges: a support-ticket router.

  add_edge(a, b)                NORMAL: after a, always b. Fixed at build time.
  add_conditional_edges(a, fn)  CONDITIONAL: fn(state) returns the next node's
                                name, decided at run time.

The routing function is not a node -- it writes nothing to state and appears in
no stream. Here the conditional edge hangs directly off START, so the first
thing the graph does is choose a lane.

Run:  python langgraph/02_nodes_and_edges.py
"""

from typing import TypedDict

from langchain.chat_models import init_chat_model
from langgraph.graph import END, START, StateGraph

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
BASE_URL = "http://localhost:8000/v1"
API_KEY = "EMPTY"

model = init_chat_model(
    f"openai:{MODEL_NAME}",
    base_url=BASE_URL,
    api_key=API_KEY,
    temperature=0.0,
)


class TicketState(TypedDict):
    ticket: str
    category: str
    reply: str


# --- nodes ----------------------------------------------------------------
def billing_node(state: TicketState) -> dict:
    """Handles money questions. Cautious tone, promises no refunds on its own."""
    response = model.invoke(
        "You are a billing support agent. Be precise about money and never "
        "promise a refund -- say it will be reviewed. Two sentences maximum.\n\n"
        f"Ticket: {state['ticket']}"
    )
    return {"category": "billing", "reply": response.content}


def general_node(state: TicketState) -> dict:
    """Handles everything else. Friendlier, more willing to troubleshoot."""
    response = model.invoke(
        "You are a general support agent. Be friendly and suggest one concrete "
        "next step. Two sentences maximum.\n\n"
        f"Ticket: {state['ticket']}"
    )
    return {"category": "general", "reply": response.content}


# --- the routing function -------------------------------------------------
def route_ticket(state: TicketState) -> str:
    """Return the NAME of the node to run next. This is not a node itself."""
    verdict = model.invoke(
        "Classify this support ticket. Reply with exactly one word: "
        "billing or general.\n\n"
        f"Ticket: {state['ticket']}"
    )
    choice = verdict.content.strip().lower()
    # Normalise the model's formatting and keep a safe default.
    return "billing_node" if "billing" in choice else "general_node"


def main() -> None:
    builder = StateGraph(TicketState)
    builder.add_node("billing_node", billing_node)
    builder.add_node("general_node", general_node)

    # The conditional edge hangs off START itself. The dict maps the routing
    # function's return values to node names, and also drives the diagram's
    # dashed branches -- keep it accurate.
    builder.add_conditional_edges(
        START,
        route_ticket,
        {"billing_node": "billing_node", "general_node": "general_node"},
    )

    # Normal edges: both lanes terminate.
    builder.add_edge("billing_node", END)
    builder.add_edge("general_node", END)

    graph = builder.compile()

    tickets = [
        "I was charged twice for my March subscription and want one charge reversed.",
        "The export button spins forever and never downloads anything.",
    ]

    for ticket in tickets:
        print("=" * 70)
        print("TICKET:  ", ticket)
        result = graph.invoke({"ticket": ticket, "category": "", "reply": ""})
        print("ROUTED:  ", result["category"])
        print("REPLY:   ", result["reply"])


if __name__ == "__main__":
    main()
