"""Chat models: ChatOpenAI pointed at a local vLLM server.

    model     the name vLLM serves
    base_url  your vLLM server, not api.openai.com
    api_key   vLLM ignores it, but the client library requires the field

Run:  python langchain/01_chat_models.py
"""

from langchain_openai import ChatOpenAI

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
BASE_URL = "http://localhost:8000/v1"
API_KEY = "EMPTY"

model = ChatOpenAI(
    model=MODEL_NAME,
    base_url=BASE_URL,
    api_key=API_KEY,
)


def main() -> None:
    # 1. invoke() -- run once, return the full result.
    print("=== invoke ===")
    response = model.invoke("In two sentences, what is a vLLM server?")
    print(response.content)

    # 2. stream() -- results arrive incrementally, chunk by chunk.
    print("\n=== stream ===")
    for chunk in model.stream("Name three things vLLM does to speed up serving."):
        print(chunk.content, end="", flush=True)
    print()

    # 3. batch() -- several inputs, run concurrently.
    print("\n=== batch ===")
    answers = model.batch(
        [
            "One sentence: what is a token?",
            "One sentence: what is a context window?",
        ]
    )
    for answer in answers:
        print("-", answer.content)


if __name__ == "__main__":
    main()
