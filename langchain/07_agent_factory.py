"""create_agent: letting the model choose the control flow.

You supply tools; the model decides which to call, with what arguments, and when
it has enough to answer. Returns a compiled LangGraph graph, which is why input
and output are both {"messages": [...]}.

vLLM REQUIREMENT: the only script here where the model must *generate* tool
calls, so the server needs tool parsing enabled:

    vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000 --enable-auto-tool-choice --tool-call-parser hermes

Without those flags vLLM returns the tool call as prose and nothing dispatches.

Run:  python langchain/07_agent_factory.py
"""

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
BASE_URL = "http://localhost:8000/v1"
API_KEY = "EMPTY"

model = init_chat_model(
    f"openai:{MODEL_NAME}",
    base_url=BASE_URL,
    api_key=API_KEY,
    temperature=0.0,
)

# A fake catalogue so the tool has something real to look up.
CATALOGUE = {
    "usb-c cable": 8.50,
    "mechanical keyboard": 79.00,
    "laptop stand": 32.25,
}


@tool
def lookup_price(product: str) -> str:
    """Look up the price of a product in the store catalogue.

    Args:
        product: the product name, lowercase, e.g. "laptop stand"
    """
    # @tool sends the docstring to the model as the tool description, and the
    # type hints become the argument schema.
    price = CATALOGUE.get(product.lower().strip())
    if price is None:
        return f"No product named {product!r}. Known products: {', '.join(CATALOGUE)}."
    return f"{product} costs ${price:.2f}"


@tool
def apply_discount(price: float, percent: float) -> str:
    """Apply a percentage discount to a price and return the new price.

    Args:
        price: the original price in dollars
        percent: the discount percentage, e.g. 10 for 10% off
    """
    return f"${price * (1 - percent / 100):.2f}"


def main() -> None:
    # What the model actually receives about a tool.
    print("=== tool as the model sees it ===")
    print("name:       ", lookup_price.name)
    print("description:", lookup_price.description.splitlines()[0])
    print("args schema:", lookup_price.args)

    agent = create_agent(
        model,
        tools=[lookup_price, apply_discount],
        system_prompt=(
            "You are a store assistant. Use the tools to get real prices; "
            "never guess a number. Answer in one short sentence."
        ),
    )

    # One tool call.
    print("\n=== single tool call ===")
    result = agent.invoke({"messages": [("human", "How much is a laptop stand?")]})
    print(result["messages"][-1].content)

    # Chained calls: price first, then discount. Nobody wrote that order down.
    print("\n=== chained tool calls ===")
    chained = agent.invoke(
        {"messages": [("human", "What does a mechanical keyboard cost with 15% off?")]}
    )
    for message in chained["messages"]:
        if message.type == "ai" and message.tool_calls:
            print("ai     -> calls", message.tool_calls)
        elif message.type == "tool":
            print("tool   ", message.content)
    print("\nfinal:", chained["messages"][-1].content)


if __name__ == "__main__":
    main()
