"""init_chat_model: the provider-agnostic way to build a chat model.

The "provider:model" string names the wire protocol,
 -- vLLM speaks OpenAI, so the provider is "openai". Extra keywords (base_url,
    api_key, temperature) are forwarded to the underlying ChatOpenAI.

Run:  python langchain/02_model_initializers.py
"""

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
BASE_URL = "http://localhost:8000/v1"
API_KEY = "EMPTY"



def main() -> None:
    # 1. The provider-agnostic form.
    model = init_chat_model(
        f"openai:{MODEL_NAME}",
        base_url=BASE_URL,
        api_key=API_KEY,
        temperature=0,
    )

    # 2. The provider subclass imported directly -- same kind of object.
    explicit = ChatOpenAI(
        model=MODEL_NAME,
        base_url=BASE_URL,
        api_key=API_KEY,
        temperature=0,
    )
    print("\n=== init_chat_model & ChatOpenAI (equivalent) ===")
    print("resolved class:", type(explicit).__name__)
    print("same class?   ", type(model) is type(explicit))


if __name__ == "__main__":
    main()
