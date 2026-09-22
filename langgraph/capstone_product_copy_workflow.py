from typing import Literal
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.graph import MessagesState, StateGraph, START, END

class State(MessagesState):
    attempts: int
    draft: str

llm = init_chat_model(
    "openai:Qwen/Qwen2.5-7B-Instruct",
    base_url="http://localhost:8000/v1",
    api_key="EMPTY",
    temperature=0,
)

draft_prompt = ChatPromptTemplate.from_messages([
    ("system", "Write product descriptions in a {style} tone."),
    MessagesPlaceholder("messages"),
])

review_prompt = ChatPromptTemplate.from_template(
    "Review this product description against two rules: under 30 words, and "
    "mentions the price. Start your reply with exactly one word:\n"
    "APPROVED if it passes both rules\n"
    "TOO_LONG if it's over 30 words but otherwise fine\n"
    "REVISE if it's missing the price or has other problems\n"
    "Then explain what to fix, unless it's APPROVED.\n\nDraft: {draft}"
)

shorten_prompt = ChatPromptTemplate.from_template(
    "Shorten this product description to under 30 words. Keep the price and the "
    "core message intact.\n\nDraft: {draft}"
)

def draft_node(state: State, *, store: BaseStore) -> dict:
    saved_style = store.get(("brand",), "voice")
    style = saved_style.value["style"] if saved_style else "clear and professional"
    formatted = draft_prompt.invoke({"style": style, "messages": state["messages"]})
    response = llm.invoke(formatted)
    return {"messages": [response], "draft": response.content}

def review_node(state: State, *, store: BaseStore) -> dict:
    formatted = review_prompt.invoke({"draft": state["draft"]})
    response = llm.invoke(formatted)
    if response.content.startswith("APPROVED"):
        store.put(("brand",), "last_approved", {"copy": state["draft"]})
    return {"messages": [response], "attempts": state.get("attempts", 0) + 1}

def shorten_node(state: State) -> dict:
    formatted = shorten_prompt.invoke({"draft": state["draft"]})
    response = llm.invoke(formatted)
    return {"messages": [response], "draft": response.content}

def route_after_review(state: State) -> Literal["draft_node", "shorten_node", END]:
    if state["attempts"] >= 3:
        return END
    verdict = state["messages"][-1].content
    if verdict.startswith("APPROVED"):
        return END
    if verdict.startswith("TOO_LONG"):
        return "shorten_node"
    return "draft_node"

builder = StateGraph(State)
builder.add_node("draft_node", draft_node)
builder.add_node("review_node", review_node)
builder.add_node("shorten_node", shorten_node)
builder.add_edge(START, "draft_node")
builder.add_edge("draft_node", "review_node")
builder.add_conditional_edges("review_node", route_after_review, ["draft_node", "shorten_node", END])
builder.add_edge("shorten_node", "review_node")

store = InMemoryStore()
store.put(("brand",), "voice", {"style": "playful and a little cheeky"})

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer, store=store)

config = {"configurable": {"thread_id": "product-copy"}}
result = graph.invoke(
    {
        "messages": [("human", "Write a product description for a 15oz ceramic coffee mug, $12.99.")],
        "attempts": 0,
        "draft": "",
    },
    config=config,
)
print(result["draft"])

print(graph.get_graph().draw_mermaid())
