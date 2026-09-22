"""Persisting an index and loading it back.

    index.storage_context.persist(persist_dir=PERSIST_DIR)     # write

    storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
    index = load_index_from_storage(storage_context)           # read

persist() writes the docstore, the index store, and the vector store to JSON
files in persist_dir. Without loading them back, every app restart would mean
re-embedding every document from scratch.

Note the asymmetry: persist() is a method on the index's storage_context, but
loading is a module-level function taking one.

Run:  cd llamaindex && python 06_persisting_and_loading.py
"""

from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.embeddings.openai_like import OpenAILikeEmbedding
from llama_index.llms.openai_like import OpenAILike

CHAT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
CHAT_BASE_URL = "http://localhost:8000/v1"

EMBED_MODEL = "nomic-embed-text:latest"
EMBED_BASE_URL = "http://localhost:8001/v1"

API_KEY = "EMPTY"

DATA_DIR = "./data"
PERSIST_DIR = "./storage"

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
    # --- build ---------------------------------------------------------------
    documents = SimpleDirectoryReader(
        DATA_DIR, recursive=True, required_exts=[".md"]
    ).load_data()
    print(f"loaded {len(documents)} documents")

    print("\n=== building the index (this is the expensive part) ===")
    index = VectorStoreIndex.from_documents(documents)

    # --- persist -------------------------------------------------------------
    print(f"\n=== persist(persist_dir='{PERSIST_DIR}') ===")
    index.storage_context.persist(persist_dir=PERSIST_DIR)
    print(
        "  docstore.json              the node text and metadata\n"
        "  default__vector_store.json the embeddings\n"
        "  index_store.json           the index structure"
    )

    # --- load back -----------------------------------------------------------
    # Two calls, no embedding -- everything comes off disk.
    print("\n=== loading it back ===")
    storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
    reloaded = load_index_from_storage(storage_context)

    print("index class:", type(reloaded).__name__)


if __name__ == "__main__":
    main()
