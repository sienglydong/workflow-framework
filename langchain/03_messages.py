"""Message types: System, Human, and AI.

A chat model does not take "a prompt" -- it takes a list of typed messages, and
the type is what tells the model who is speaking:

  SystemMessage  persistent instructions and persona, sent once at the start
  HumanMessage   user input
  AIMessage      the model's own reply, what .invoke() returns

Run:  python langchain/03_messages.py
"""

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
BASE_URL = "http://localhost:8000/v1"
API_KEY = "EMPTY"

model = init_chat_model(
    f"openai:{MODEL_NAME}",
    base_url=BASE_URL,
    api_key=API_KEY,
    temperature=0,
)


def main() -> None:
    # 1. The SystemMessage shapes every reply that follows.
    print("=== system + human ===")
    messages = [
        SystemMessage("You are a terse networking instructor. Never exceed two sentences."),
        HumanMessage("What is a reverse proxy?"),
    ]
    reply = model.invoke(messages)
    print(reply.content)

    # 2. HumanMessage and AIMessage alternate to represent the back-and-forth.
    print("\n=== multi-turn ===")
    conversation = [
        SystemMessage("You are a terse networking instructor. Never exceed two sentences."),
        HumanMessage("What is a reverse proxy?"),
        AIMessage("It forwards client requests to one of several backend servers."),
        HumanMessage("And how is that different from a load balancer?"),
    ]
    print(model.invoke(conversation).content)


if __name__ == "__main__":
    main()
