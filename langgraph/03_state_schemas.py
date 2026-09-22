"""State schemas: what the graph carries between nodes.

State is the shared structure every node reads from and writes to, defined once
when StateGraph(...) is created. What it holds is up to you -- three choices,
one example of each below:

    MessagesState           a conversation is the entire state
    MessagesState subclass  a conversation plus your own fields
    plain TypedDict         no transcript at all, just the fields you need

MessagesState is a TypedDict with exactly one key, pre-wired to a reducer that
appends new messages instead of overwriting the old ones:

    class MessagesState(TypedDict):
        messages: Annotated[list[AnyMessage], add_messages]

Run:  python langgraph/03_state_schemas.py
"""

import re
from typing import TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
BASE_URL = "http://localhost:8000/v1"
API_KEY = "EMPTY"

model = init_chat_model(
    f"openai:{MODEL_NAME}",
    base_url=BASE_URL,
    api_key=API_KEY,
    temperature=0.3,
)


# --- 1. plain MessagesState -----------------------------------------------
def chat_node(state: MessagesState) -> dict:
    """Return the new message only. The reducer appends it to the existing list."""
    response = model.invoke(state["messages"])
    return {"messages": [response]}


def demo_messages_state() -> None:
    builder = StateGraph(MessagesState)
    builder.add_node("chat_node", chat_node)
    builder.add_edge(START, "chat_node")
    builder.add_edge("chat_node", END)
    graph = builder.compile()

    print("=== MessagesState ===")
    # add_messages converts the tuple form to a HumanMessage.
    result = graph.invoke({"messages": [("human", "What is a GPU good at?")]})
    print("messages in state:", len(result["messages"]))
    for message in result["messages"]:
        print(f"  {message.type:<6} {message.content[:70]}")


# --- 2. MessagesState + your own fields -----------------------------------
class ReviewState(MessagesState):
    """Inherits `messages` (with its reducer) and adds two ordinary fields."""
    topic: str
    rating: int


def opinion_node(state: ReviewState) -> dict:
    response = model.invoke(
        [
            SystemMessage("You are a blunt film critic. Two sentences maximum."),
            HumanMessage(f"What do you think of {state['topic']}?"),
        ]
    )
    return {"messages": [response], "topic": state["topic"]}


def rating_node(state: ReviewState) -> dict:
    response = model.invoke(
        "Reply with a single integer from 1 to 10 and nothing else. "
        f"How would this critic rate it?\n\n{state['messages'][-1].content}"
    )
    # First run of digits, so "8/10" reads as 8 rather than 810. Falls back to 5
    # when the model gives no number at all.
    found = re.search(r"\d+", response.content)
    rating = min(int(found.group()), 10) if found else 5
    return {"rating": rating}


def demo_subclass() -> None:
    builder = StateGraph(ReviewState)
    builder.add_node("opinion_node", opinion_node)
    builder.add_node("rating_node", rating_node)
    builder.add_edge(START, "opinion_node")
    builder.add_edge("opinion_node", "rating_node")
    builder.add_edge("rating_node", END)
    graph = builder.compile()

    print("\n=== MessagesState subclass ===")
    review = graph.invoke(
        {"messages": [], "topic": "the third sequel to a film nobody asked for", "rating": 0}
    )
    print("opinion:", review["messages"][-1].content)
    print("rating: ", review["rating"], "/10")
    print("topic:  ", review["topic"])


# --- 3. a custom schema, no chat ------------------------------------------
class ExtractState(TypedDict):
    """No transcript at all. Just the fields this workflow moves between nodes."""

    raw: str
    company: str
    amount: str


def extract_node(state: ExtractState) -> dict:
    response = model.invoke(
        "From the sentence below, output exactly two lines:\n"
        "COMPANY: <name>\nAMOUNT: <amount>\n\n"
        f"{state['raw']}"
    )
    company, amount = "", ""
    for line in response.content.splitlines():
        if line.upper().startswith("COMPANY:"):
            company = line.split(":", 1)[1].strip()
        elif line.upper().startswith("AMOUNT:"):
            amount = line.split(":", 1)[1].strip()
    return {"company": company, "amount": amount}


def demo_custom_schema() -> None:
    builder = StateGraph(ExtractState)
    builder.add_node("extract_node", extract_node)
    builder.add_edge(START, "extract_node")
    builder.add_edge("extract_node", END)
    graph = builder.compile()

    print("\n=== custom TypedDict, no messages ===")
    extracted = graph.invoke(
        {
            "raw": "Northwind Traders invoiced us $4,250 for the January retainer.",
            "company": "",
            "amount": "",
        }
    )
    print(extracted)


def main() -> None:
    demo_messages_state()
    demo_subclass()
    demo_custom_schema()

    print(
        "\nRule of thumb: if the model needs to see the conversation, subclass\n"
        "MessagesState. If it only needs the current values, a plain TypedDict\n"
        "keeps the state small and the debugging easy."
    )


if __name__ == "__main__":
    main()
