# The Ingestion Stage

Retrieval systems are usually described in terms of what happens at query time,
but most of the engineering work and nearly all of the cost sits earlier, in
ingestion. Ingestion is the process that turns a folder of files into a
searchable index.

## The four steps

**Loading.** A reader walks a source and produces Document objects. A Document
holds the text of one file plus metadata about where it came from. LlamaIndex
ships readers for local directories, web pages, databases, and many hosted
services, but the local directory reader is the one most projects start with.

**Transformation.** Documents are split into Nodes, and metadata is attached.
A Node is a chunk of text plus its metadata and its relationships to
neighbouring chunks. This step is where chunk size and overlap are decided, and
where extractors can enrich each node with a generated title, a summary, or
questions the chunk answers.

**Embedding.** Each node's text is sent to an embedding model and the resulting
vector is stored on the node. This is the expensive step. It scales linearly
with the amount of text, and re-running it unnecessarily is the most common
source of wasted time in a retrieval project.

**Indexing.** Nodes and their vectors are loaded into an index structure that
supports similarity search.

## Why persistence matters

Because embedding dominates ingestion cost, an index that is rebuilt on every
process start will re-embed every document on every process start. For a corpus
of any size this turns a one-second startup into a multi-minute one, and it
grows worse as the corpus grows.

Persisting the index writes the nodes, their vectors, and the index structure to
disk. A later run reads them back and skips embedding entirely. The usual
pattern is a conditional on startup: if the storage directory exists, load from
it; otherwise build the index and persist it for next time.

## Where ingestion ends

Ingestion ends with an index in hand. Everything after that point, retrievers,
query engines, chat engines, response synthesis, belongs to the query stage.
Keeping the two stages mentally separate is worthwhile, because they have
different performance characteristics, different failure modes, and usually
different deployment schedules: ingestion runs on a batch schedule, while query
serving runs continuously.
