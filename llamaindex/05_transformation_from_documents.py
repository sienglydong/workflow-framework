"""VectorStoreIndex.from_documents(): split and index in one call.

This single line replaces splitting through indexing entirely, the most common
path for a straightforward setup.

transformations is optional here. Left unset it falls back to
SentenceSplitter(chunk_size=1024, chunk_overlap=200) and nothing else, so no
extractor runs unless you ask for one.

Run:  cd llamaindex && python 05_transformation_from_documents.py
"""

from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.extractors import TitleExtractor
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.openai_like import OpenAILikeEmbedding
from llama_index.llms.openai_like import OpenAILike

CHAT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
CHAT_BASE_URL = "http://localhost:8000/v1"

EMBED_MODEL = "nomic-embed-text:latest"
EMBED_BASE_URL = "http://localhost:8001/v1"

API_KEY = "EMPTY"

DATA_DIR = "./data"

Settings.llm = OpenAILike(
    model=CHAT_MODEL,
    api_base=CHAT_BASE_URL,
    api_key=API_KEY,
    is_chat_model=True,
    context_window=32768,
)
Settings.embed_model = OpenAILikeEmbedding(
    model_name=EMBED_MODEL,
    api_base=EMBED_BASE_URL,
    api_key=API_KEY,
    embed_batch_size=10,
)


def main() -> None:
    documents = SimpleDirectoryReader(
        DATA_DIR, recursive=True, required_exts=[".md"]
    ).load_data()
    print(f"loaded {len(documents)} documents")

    # --- the one-liner ------------------------------------------------------
    print("\n=== VectorStoreIndex.from_documents(documents) ===")
    index = VectorStoreIndex.from_documents(documents)
    print("index class:", type(index).__name__)

    # --- overriding the transformations -------------------------------------
    print("\n=== from_documents(..., transformations=[...]) ===")
    custom_index = VectorStoreIndex.from_documents(
        documents,
        transformations=[
            SentenceSplitter(chunk_size=512, chunk_overlap=50),
            TitleExtractor(nodes=5),
        ],
    )


if __name__ == "__main__":
    main()
