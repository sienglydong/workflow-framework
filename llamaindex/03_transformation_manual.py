"""Transformation by hand: splitter -> extractor -> embeddings -> index.

The long way round, so that the one-liner in file 05 is not a black box.

  1. SentenceSplitter          Documents -> Nodes, at sentence boundaries
  2. TitleExtractor            one LLM call per Document, written to node.metadata
  3. embedding loop            assigns node.embedding, normally hidden
  4. VectorStoreIndex(nodes)   no network calls -- vectors already present

Note the constructor difference: VectorStoreIndex(nodes) takes nodes, while
.from_documents(docs) takes documents (file 05).

Run:  cd llamaindex && python 03_transformation_manual.py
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

    # --- step 1: split documents into nodes -------------------------------
    # chunk_overlap: a sentence on a boundary appears whole in at least one
    # chunk instead of being cut in half in both.
    splitter = SentenceSplitter(chunk_size=512, chunk_overlap=50)
    nodes = splitter.get_nodes_from_documents(documents)

    print(f"\n=== step 1: SentenceSplitter -> {len(nodes)} nodes ===")
    for node in nodes[:3]:
        source = node.metadata.get("file_name", "?")
        print(f"  {node.node_id[:8]}  {source:<28} {len(node.text):>5} chars")
    print(f"  ... {max(0, len(nodes) - 3)} more")

    # --- step 2: extract metadata with the LLM ----------------------------
    # Reads the first few nodes of a Document to guess a title, then writes that
    # one title onto every node from that Document. One LLM call per Document.
    print("\n=== step 2: TitleExtractor (LLM calls, port 8000) ===")
    extractor = TitleExtractor(nodes=5)
    nodes = extractor(nodes)

    for node in nodes[:3]:
        print(f"  {node.node_id[:8]}  title: {node.metadata.get('document_title', '(none)')}")

    # --- step 3: embed each node, by hand ---------------------------------
    # This is what the other two approaches do for you automatically.
    print("\n=== step 3: manual embedding loop (embedding calls, port 8001) ===")
    for node in nodes:
        node.embedding = Settings.embed_model.get_text_embedding(node.get_content())
    print(f"  embedded {len(nodes)} nodes, dim={len(nodes[0].embedding)}")

    # --- step 4: build the index from pre-embedded nodes -------------------
    print("\n=== step 4: VectorStoreIndex(nodes) ===")
    index = VectorStoreIndex(nodes)

if __name__ == "__main__":
    main()
