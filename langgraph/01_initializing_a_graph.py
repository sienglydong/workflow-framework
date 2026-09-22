"""StateGraph and the state schema: the smallest graph that runs.

One node, one edge in, one edge out.

    builder = StateGraph(State)   # the schema is the only required argument
    builder.add_node(...)         # a node is a plain Python function
    builder.add_edge(...)         # START marks where a run begins, END where it stops
    graph = builder.compile()     # only now is there something to invoke

A builder on its own does nothing -- it cannot be invoked or streamed. It
becomes runnable only after nodes and edges are added and .compile() is called.

No model call here on purpose: this file is about the graph, not the LLM, and
it runs with no server up.

Run:  python langgraph/01_initializing_a_graph.py
"""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class State(TypedDict):
    name: str
    greeting: str


def greet(state: State) -> dict:
    """A node takes the whole state and returns only the keys it changed."""
    return {"greeting": f"Hello, {state['name']}!"}


def main() -> None:
    builder = StateGraph(State)
    builder.add_node("greet", greet)
    builder.add_edge(START, "greet")
    builder.add_edge("greet", END)

    graph = builder.compile()
    print("compiled:", type(graph).__name__)

    print("\n=== run ===")
    result = graph.invoke({"name": "Ada", "greeting": ""})
    print(result)

    # `greet` never touched `name`, so `name` stayed as it was.
    for key, value in result.items():
        print(f"  {key:<10} {value}")


if __name__ == "__main__":
    main()
