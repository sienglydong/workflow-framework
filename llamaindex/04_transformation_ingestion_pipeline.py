"""IngestionPipeline: the same steps declared as a transformations list.

transformations runs in order: splitter first, then the title extractor, then
the embed model last. Putting the embed model in that list is what makes the
nodes come out pre-embedded.

THE THING PEOPLE GET WRONG: pipeline.run() returns Sequence[BaseNode] -- nodes,
not an index. Building one is still a separate, required line:

    nodes = pipeline.run(documents=documents)
    index = VectorStoreIndex(nodes)          # <- you must write this yourself

Run:  cd llamaindex && python 04_transformation_ingestion_pipeline.py
"""

from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.extractors import TitleExtractor
from llama_index.core.ingestion import IngestionPipeline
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

    # --- declare the pipeline ---------------------------------------------
    # Order matters -- each transformation receives the previous one's nodes.
    pipeline = IngestionPipeline(
        transformations=[
            SentenceSplitter(chunk_size=512, chunk_overlap=50),
            TitleExtractor(nodes=5),
            Settings.embed_model,
        ]
    )

    # --- run it -------------------------------------------------------------
    print("\n=== pipeline.run() ===")
    nodes = pipeline.run(documents=documents, show_progress=True)

    # The point of the file: nodes came back, not an index.
    print("\nnode count:", len(nodes))

    print("\n=== a node from the pipeline ===")
    sample = nodes[0]
    print("source:   ", sample.metadata.get("file_name"))
    print("title:    ", sample.metadata.get("document_title", "(none)"))
    print("embedded: ", sample.embedding is not None)
    print("text:     ", sample.text[:160].strip(), "...")

    # --- the separate, required line ---------------------------------------
    # The pipeline stopped at nodes; the index is still on you.
    print("\n=== VectorStoreIndex(nodes) -- the step the pipeline does NOT do ===")
    index = VectorStoreIndex(nodes)
    print("index class:", type(index).__name__)


if __name__ == "__main__":
    main()
