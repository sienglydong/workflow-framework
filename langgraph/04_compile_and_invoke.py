"""compile(), invoke(), and stream().

.compile() runs a few structural checks (no orphaned nodes, every path reaches
END) and returns a CompiledStateGraph, which exposes the same invoke / stream
shape as every Runnable from the LangChain lesson.

.stream() yields one update per super-step, not token by token -- useful for
watching which node just ran.

Run:  python langgraph/04_compile_and_invoke.py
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
    temperature=0.4,
)


class PitchState(TypedDict):
    idea: str
    tagline: str
    pitch: str
    critique: str


def write_tagline(state: PitchState) -> dict:
    response = model.invoke(f"Write one punchy tagline (under 8 words) for: {state['idea']}")
    return {"tagline": response.content.strip()}


def write_pitch(state: PitchState) -> dict:
    response = model.invoke(
        f"Idea: {state['idea']}\nTagline: {state['tagline']}\n\n"
        "Write a two-sentence elevator pitch."
    )
    return {"pitch": response.content.strip()}


def critique_pitch(state: PitchState) -> dict:
    response = model.invoke(
        f"In under 20 words, name the weakest thing about this pitch:\n\n{state['pitch']}"
    )
    return {"critique": response.content.strip()}


IDEA = "a laundromat that only takes bookings by carrier pigeon"


def starting_state(idea: str) -> PitchState:
    """The graph needs every key present, so build a fresh state each run."""
    return {"idea": idea, "tagline": "", "pitch": "", "critique": ""}


def main() -> None:
    builder = StateGraph(PitchState)
    builder.add_node("write_tagline", write_tagline)
    builder.add_node("write_pitch", write_pitch)
    builder.add_node("critique_pitch", critique_pitch)
    builder.add_edge(START, "write_tagline")
    builder.add_edge("write_tagline", "write_pitch")
    builder.add_edge("write_pitch", "critique_pitch")
    builder.add_edge("critique_pitch", END)

    graph = builder.compile()
    print("=== compiled ===")
    print("type:", type(graph).__name__)

    # --- invoke: one call, final state ------------------------------------
    print("\n=== invoke ===")
    result = graph.invoke(starting_state(IDEA))
    print(result)
    # for key, value in result.items():
    #     print(f"{key:<10} {value}")

    # --- stream: one chunk per super-step ---------------------------------
    print("\n=== stream ===")
    for chunk in graph.stream(starting_state(IDEA)):
        print(chunk)


if __name__ == "__main__":
    main()
