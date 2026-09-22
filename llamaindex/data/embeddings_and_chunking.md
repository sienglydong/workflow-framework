# Embeddings and Chunking for Retrieval

An embedding model turns a span of text into a fixed-length vector of floating
point numbers. Texts that mean similar things land near each other in that
vector space, which is what makes semantic search possible: you embed the query,
you embed the documents, and you compare distances.

## Choosing an embedding model

Embedding models are much smaller than chat models. BAAI/bge-small-en-v1.5
produces 384-dimensional vectors from a model of roughly 33 million parameters,
small enough to run comfortably on CPU and fast enough on GPU that embedding is
rarely the bottleneck in an ingestion pipeline.

Two properties matter more than raw benchmark scores. The first is dimension
count, which directly determines index size and search cost. The second is
maximum sequence length: bge-small truncates at 512 tokens, so any chunk longer
than that silently loses its tail. A chunking strategy that ignores the
embedding model's window will quietly degrade retrieval quality in a way that no
error message will warn you about.

## Why chunk at all

Documents are chunked for two independent reasons, and confusing them leads to
bad defaults.

The first reason is mechanical: the embedding model has a fixed input window,
and a document longer than that window cannot be embedded whole.

The second reason is about precision. A single vector has to summarize
everything in its chunk. Embed an entire forty-page manual as one vector and you
get a vector that means "this is a manual", which is useless for answering a
specific question. Smaller chunks produce sharper, more specific vectors.

## Chunk size and overlap

Chunk size is a trade-off with no universally correct answer. Small chunks give
precise matches but may not carry enough surrounding context for the language
model to produce a useful answer. Large chunks preserve context but blur the
embedding and waste tokens on irrelevant text.

A common starting point is 512 tokens with 50 tokens of overlap. The overlap
exists so that a sentence sitting on a chunk boundary appears in full in at
least one chunk, rather than being cut in half in both.

Sentence-aware splitters improve on fixed-size splitting by preferring to break
at sentence and paragraph boundaries, which keeps semantic units intact instead
of severing them at an arbitrary token count.
