"""Memory: a checkpointer for short-term, a store for long-term.

  CHECKPOINTER (InMemorySaver)  "what was said in THIS conversation?"
      Snapshots state after every step, filed under a thread_id. Invoke again
      with the same thread_id and the transcript comes back on its own.
  STORE (InMemoryStore)         "what do we know ABOUT this user?"
      A key/value store nodes read and write directly, tied to no thread.

Two nodes: chat_node answers, remember_node saves one fact. The demo runs the
same user across two threads -- thread B starts with an empty transcript
(different thread_id) but still knows thread A's fact (same store).

Both are in-memory here -- swap in the Sqlite/Postgres versions and the node
code does not change.

Run:  python langgraph/05_memory_and_checkpointing.py
"""

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
BASE_URL = "http://localhost:8000/v1"
API_KEY = "EMPTY"

model = init_chat_model(
    f"openai:{MODEL_NAME}",
    base_url=BASE_URL,
    api_key=API_KEY,
    temperature=0.3,
)


class ChatState(MessagesState):
    user_id: str


def chat_node(state: ChatState, store: BaseStore) -> dict:
    """Answer the user, primed with whatever the store knows about them.

    Naming a `store` parameter is what makes LangGraph inject the compiled store.
    """
    saved = store.get(("profile", state["user_id"]), "note")
    known = saved.value["text"] if saved else "nothing yet"

    system = SystemMessage(
        "You are a concise assistant. Two sentences maximum.\n"
        f"Known about this user: {known}"
    )

    # state["messages"] is this thread's transcript, restored by the checkpointer.
    response = model.invoke([system, *state["messages"]])
    return {"messages": [response]}


def remember_node(state: ChatState, store: BaseStore) -> dict:
    """Save one durable fact to the STORE. Runs after every turn."""
    response = model.invoke([
        *state["messages"],
        HumanMessage(
            "Based on the conversation above, state ONE durable fact about the "
            "user in under 10 words. If there is nothing worth remembering, "
            "reply exactly: NONE"
        ),
    ])

    fact = response.content.strip()
    if not fact.upper().startswith("NONE"):
        # namespace, key, value. Each turn overwrites the previous note.
        store.put(("profile", state["user_id"]), "note", {"text": fact})

    return {}  # nothing goes into state -- this node writes only to the store


def main() -> None:
    builder = StateGraph(ChatState)
    builder.add_node("chat_node", chat_node)
    builder.add_node("remember_node", remember_node)
    builder.add_edge(START, "chat_node")
    builder.add_edge("chat_node", "remember_node")
    builder.add_edge("remember_node", END)

    store = InMemoryStore()
    graph = builder.compile(checkpointer=InMemorySaver(), store=store)

    user_id = "u-1"

    def ask(question: str, thread: dict) -> None:
        result = graph.invoke(
            {"messages": [("human", question)], "user_id": user_id}, config=thread
        )
        # Print the whole transcript, not just the reply -- watching it grow
        # (or not) across threads is the point of the demo.
        print(f"transcript: {len(result['messages'])} messages")
        for message in result["messages"]:
            one_line = message.content.replace("\n", " ")
            print(f"  {message.type:<6} {one_line}")

    # --- thread A: two turns, one conversation ---------------------------
    # thread_id is required once a checkpointer is attached -- it is the key
    # every snapshot is filed under.
    thread_a = {"configurable": {"thread_id": "conversation-a"}}

    print("=== thread A, turn 1 -- store empty, nothing known ===")
    ask("I'm Sophea, I do backend work in Phnom Penh.", thread_a)

    print("\n=== thread A, turn 2 -- the CHECKPOINTER supplies turn 1 ===")
    ask("What did I just tell you my name was?", thread_a)
    print("^ the first two came back from the snapshot, not from this call")

    # --- thread B: a second conversation, same user, same store ----------
    thread_b = {"configurable": {"thread_id": "conversation-b"}}

    print("\n=== thread B, turn 1 -- new thread, same user ===")
    ask("Do you remember anything about me?", thread_b)
    print("^ only this turn's pair -- thread A's transcript did NOT carry over,")
    print("  but the reply still knows the fact, because the STORE did")

    print("\n=== the store, which both threads share ===")
    saved = store.get(("profile", user_id), "note")
    print(f"('profile', '{user_id}') / 'note':", saved.value if saved else "(empty)")

    # A different user is a different namespace, so nothing is found there.
    print("('profile', 'u-2') / 'note':", store.get(("profile", "u-2"), "note"))

    print(
        "\nSummary: thread A and thread B share a store but not a checkpoint.\n"
        "Short-term memory is per-thread; long-term memory is per-namespace."
    )


if __name__ == "__main__":
    main()
