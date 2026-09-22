"""Visualization: draw_mermaid().

  solid arrow   a normal edge -- always taken
  dashed arrow  a conditional edge -- one of several destinations

Without a path_map, add_conditional_edges must assume the router could return
any node, so the diagram fills with dashed arrows. Passing the dict is what
makes the picture honest -- this file shows both.

Run:  python langgraph/06_visualization.py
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


class EssayState(TypedDict):
    topic: str
    essay: str
    verdict: str
    rounds: int


def draft(state: EssayState) -> dict:
    response = model.invoke(f"Write two sentences about {state['topic']}.")
    return {"essay": response.content.strip(), "rounds": state["rounds"] + 1}


def judge(state: EssayState) -> dict:
    response = model.invoke(
        "Reply with exactly one word, GOOD or WEAK.\n\n" + state["essay"]
    )
    return {"verdict": response.content.strip().upper()}


def polish(state: EssayState) -> dict:
    response = model.invoke(f"Tighten this without changing its meaning:\n\n{state['essay']}")
    return {"essay": response.content.strip()}


def route(state: EssayState) -> str:
    if state["rounds"] >= 3:
        return END
    return "polish" if state["verdict"].startswith("WEAK") else END


def build(with_path_map: bool):
    builder = StateGraph(EssayState)
    builder.add_node("draft", draft)
    builder.add_node("judge", judge)
    builder.add_node("polish", polish)
    builder.add_edge(START, "draft")
    builder.add_edge("draft", "judge")
    if with_path_map:
        # The dict tells the renderer which destinations are possible.
        builder.add_conditional_edges("judge", route, {"polish": "polish", END: END})
    else:
        builder.add_conditional_edges("judge", route)
    builder.add_edge("polish", "judge")
    return builder.compile()


def main() -> None:
    graph = build(with_path_map=True)

    print("=== draw_mermaid() ===")
    print(graph.get_graph().draw_mermaid())

    print("\n=== the same graph WITHOUT a path_map ===")
    print("(note the extra dashed arrows to every node -- the renderer has to guess)")
    print(build(with_path_map=False).get_graph().draw_mermaid())

    print(
        "\nPaste the Mermaid block above into mermaid.live, a GitHub comment, or\n"
        "a Markdown file to see it rendered.\n"
        "\nOther renderers, if you want a PNG:\n"
        "  graph.get_graph().draw_mermaid_png()  -> an image instead of text; use\n"
        "  display(Image(...)) inside a Jupyter notebook to see it inline."
    )


if __name__ == "__main__":
    main()
