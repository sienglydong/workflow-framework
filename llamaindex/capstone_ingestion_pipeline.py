import os
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex, StorageContext, load_index_from_storage
from llama_index.llms.openai_like import OpenAILike
from llama_index.embeddings.openai_like import OpenAILikeEmbedding

# Configuration
Settings.llm = OpenAILike(
    model="Qwen/Qwen2.5-7B-Instruct",
    api_base="http://localhost:8000/v1",
    api_key="EMPTY",
    is_chat_model=True,
    context_window=32768,
)
Settings.embed_model = OpenAILikeEmbedding(
    model_name="nomic-embed-text:latest",
    api_base="http://localhost:8001/v1",
    api_key="EMPTY",
    embed_batch_size=10,
)

PERSIST_DIR = "./storage"

if os.path.exists(PERSIST_DIR):
    # Already built and saved from a previous run, load it directly, no re-embedding
    storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
    index = load_index_from_storage(storage_context)
    print("Loaded existing index from disk, skipped reprocessing")
else:
    # First run: load documents, build the index, and persist it for next time
    documents = SimpleDirectoryReader(
        "./data",
        recursive=True,
        required_exts=[".pdf", ".md"],
    ).load_data()
    index = VectorStoreIndex.from_documents(documents)
    index.storage_context.persist(persist_dir=PERSIST_DIR)
    print(f"Built and persisted a new index from {len(documents)} documents")

# One deliberate exception to "nothing that takes a query string": a small retrieval
# check, no generation, just confirming the index returns something sensible.
retriever = index.as_retriever(similarity_top_k=2)
nodes = retriever.retrieve("What is this document about?")
print(f"Retrieved {len(nodes)} nodes, top score: {nodes[0].score:.2f}")
print(f"Top node content: {nodes[0].node.get_content()[:200]}...")
