"""Settings: configure the LLM and embedding model once, globally.

Set it once and every index, retriever, and pipeline built afterward uses it
automatically, no need to pass the model into each one individually.

TWO SERVERS, NOT ONE. A single vLLM process serves one model:

    chat        http://localhost:8000/v1   Qwen/Qwen2.5-7B-Instruct
    embeddings  http://localhost:8001/v1   nomic-embed-text:latest

WHY OpenAILike AND NOT OpenAI: the standard OpenAI and OpenAIEmbedding wrappers
validate the model name against a hardcoded list of real OpenAI models and raise
on anything else. OpenAILike skips that check.

WHY context_window=32768: OpenAILike defaults to 3900 regardless of what model
is actually behind it, so responses get truncated for no reason the error
message explains.

Run:  python llamaindex/01_global_model_configuration.py
"""

from llama_index.core import Settings
from llama_index.embeddings.openai_like import OpenAILikeEmbedding
from llama_index.llms.openai_like import OpenAILike

CHAT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
CHAT_BASE_URL = "http://localhost:8000/v1"

EMBED_MODEL = "nomic-embed-text:latest"
EMBED_BASE_URL = "http://localhost:8001/v1"

API_KEY = "EMPTY"

Settings.llm = OpenAILike(
    model=CHAT_MODEL,
    api_base=CHAT_BASE_URL,
    api_key=API_KEY,
    is_chat_model=True,    # routes to /chat/completions, not /completions
    context_window=32768,  # NOT the 3900 default -- see the docstring
)
Settings.embed_model = OpenAILikeEmbedding(
    model_name=EMBED_MODEL,
    api_base=EMBED_BASE_URL,
    api_key=API_KEY,
    embed_batch_size=10,   # how many texts get embedded per request
)


def main() -> None:
    print("=== configured ===")
    print("llm:        ", CHAT_MODEL, "@", CHAT_BASE_URL)
    print("embed_model:", EMBED_MODEL, "@", EMBED_BASE_URL)


if __name__ == "__main__":
    main()
