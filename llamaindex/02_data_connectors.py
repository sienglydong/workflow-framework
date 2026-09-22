"""Data connectors: SimpleDirectoryReader -> list[Document].

    recursive=True        also loads files in subfolders, off by default
    required_exts=[...]   restricts loading to specific file types; left unset
                          it loads every type the reader recognises

A Document is one file's text plus its metadata. Nothing is chunked or embedded
yet. .pdf/.docx support comes from llama-index-readers-file. Every connector
returns the same thing, a list[Document], regardless of source.

Run:  cd llamaindex && python 02_data_connectors.py
"""

from llama_index.core import Settings, SimpleDirectoryReader
from llama_index.embeddings.openai_like import OpenAILikeEmbedding
from llama_index.llms.openai_like import OpenAILike

CHAT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
CHAT_BASE_URL = "http://localhost:8000/v1"

EMBED_MODEL = "nomic-embed-text:latest"
EMBED_BASE_URL = "http://localhost:8001/v1"

API_KEY = "EMPTY"

DATA_DIR = "./data"

def main() -> None:
    # 1. The standard load: one Document per file.
    reader = SimpleDirectoryReader(
        DATA_DIR,
        recursive=True,
        required_exts=[".md"],
    )
    documents = reader.load_data()

    print("=== loaded ===")
    print("documents: ", len(documents))

    # 2. What a Document contains.
    print("\n=== the first document ===")
    first = documents[0]
    print("chars:   ", len(first.text))
    print("metadata:")
    for key, value in first.metadata.items():
        print(f"  {key:<18} {value}")
    print("\ntext preview:")
    print(first.text[:280].strip(), "...")

    # 3. Every file that came through.
    print("\n=== all documents ===")
    for document in documents:
        name = document.metadata.get("file_name", "?")
        print(f"  {name:<32} {len(document.text):>6} chars")

    print(
        "\nNothing has been chunked or embedded yet. These are whole files.\n"
        "File 03 takes them apart."
    )


if __name__ == "__main__":
    main()
