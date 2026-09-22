# Orchestration Frameworks: LangChain, LangGraph & LlamaIndex on a Local LLM

A demo repository for the AI Systems Engineering course. Every script here runs
against **locally-hosted models** — no cloud provider, no API bill, no data
leaving the machine. The point is to learn orchestration on infrastructure you
control.

Three lessons, one folder each:

| Folder       | Lesson                    | The idea |
|--------------|---------------------------|----------|
| `langchain/` | **Workflow engineering**  | *You* write the control flow. Fixed pipelines built from composable pieces: models, prompts, parsers, runnables. |
| `langgraph/` | **Stateful orchestration**| The control flow becomes a graph with shared state, so it can loop, branch on what the model just said, and remember across calls. |
| `llamaindex/`| **Document ingestion**    | Turning a folder of files into a searchable index: loading, transformation, indexing, persisting. |

Read the first two in order: the LangChain folder ends with `create_agent`, which
returns a compiled LangGraph graph — that is the seam between those two lessons.
`llamaindex/` is independent of the other two and can be taken on its own.

**`llamaindex/` needs two servers, not one:** the same chat server the other
folders use, plus a second one for embeddings. See [Setup](#setup) before running
anything in it.

---

## Setup

### 1. Start your vLLM server(s)

```bash
pip install vllm
```

**How many servers you need depends on the lesson.** One vLLM process serves
exactly one model, so a lesson that needs both a chat model and an embedding
model needs two processes on two ports.

| Lesson | Servers | Port | Model |
|---|---|---|---|
| `langchain/`, `langgraph/` | one | `8000` | `Qwen/Qwen2.5-7B-Instruct` (chat) |
| `llamaindex/` | **two** | `8000` | `Qwen/Qwen2.5-7B-Instruct` (chat) |
|  |  | `8001` | `nomic-embed-text:latest` (embeddings) |

Port `8000` is the chat model in **every** lesson, so one chat server covers all
three folders. `llamaindex/` just adds a second server on `8001` for embeddings.

#### For `langchain/` and `langgraph/`

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000
```

#### For `llamaindex/` — two servers

```bash
# terminal 1 — chat model, port 8000 (the same one the other lessons use)
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000

# terminal 2 — embeddings, port 8001
# Any OpenAI-compatible /v1/embeddings endpoint serving nomic-embed-text:latest.
# vLLM can do it; the setup these scripts were run against uses Ollama.
```

> **Read this before you debug anything in `llamaindex/`.**
>
> Pointing both `Settings.llm` and `Settings.embed_model` at the same port is the
> single most common mistake in this lesson, and the failure is misleading: you
> get a 404 for a model the server has never heard of, not a clear "wrong port"
> message. `Settings.llm` goes to **8000**, `Settings.embed_model` goes to
> **8001**. They are different servers running different models.

Confirm each server is up and note the exact model id it reports:

```bash
curl http://localhost:8000/v1/models
curl http://localhost:8001/v1/models
```

**The `id` in that response must match the model name in the scripts.** vLLM
returns a 404 for a model name it is not serving, so if you are serving a
different checkpoint (`Qwen/Qwen2.5-0.5B-Instruct`, for example), update the
constant at the top of the scripts to match.

#### One script needs extra server flags

`langchain/07_agent_factory.py` is the only file where the model must *generate*
tool calls rather than just receive their results. That requires vLLM's tool
parser:

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000 \
    --enable-auto-tool-choice --tool-call-parser hermes
```

Without those flags, vLLM rejects the request with
`"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set`.
Every other script runs on a stock server.

Structured output (`.with_structured_output(..., method="json_schema")`) needs no
special flags — it uses vLLM's guided-decoding backend, which is on by default.

### 2. Install the Python packages

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` pins nothing on purpose — you get the current LangChain 1.x,
LangGraph 1.x, and LlamaIndex 0.14.x lines, which is what the scripts are
written against.

### 3. Point the scripts at your server(s)

Each `langchain/` and `langgraph/` script carries three constants at the top:

```python
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
BASE_URL = "http://localhost:8000/v1"
API_KEY = "EMPTY"
```

Each `llamaindex/` script carries five, because it addresses two servers:

```python
CHAT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
CHAT_BASE_URL = "http://localhost:8000/v1"

EMBED_MODEL = "nomic-embed-text:latest"
EMBED_BASE_URL = "http://localhost:8001/v1"

API_KEY = "EMPTY"
```

Change the base URLs if vLLM is on another host or port. `API_KEY = "EMPTY"` is
intentional and is not a placeholder to fill in: vLLM does not check the key, but
the OpenAI client library refuses to construct without the field present. There
are no real credentials anywhere in this repo.

---

## Running the scripts

Every file is standalone — no shared imports, no package to install, no ordering
requirement. Run any one of them directly:

```bash
python langchain/01_chat_models.py
python langgraph/03_state_schemas.py
```

### `langchain/` — workflow engineering

| Script | What it shows |
|---|---|
| `01_chat_models.py` | `ChatOpenAI` pointed at vLLM. `invoke` / `stream` / `batch`, and why a response is an `AIMessage` rather than a string. |
| `02_model_initializers.py` | `init_chat_model` as the provider-agnostic alternative — the provider moves from an import line into a string, and resolves to the same class a direct import gives you. |
| `03_messages.py` | `SystemMessage` / `HumanMessage` / `AIMessage`, and how they alternate to represent a multi-turn conversation. |
| `04_prompt_templates.py` | `ChatPromptTemplate` with `{variables}`, and `MessagesPlaceholder` for splicing in real conversation history. |
| `05_output_parsers.py` | `StrOutputParser`, then `.with_structured_output(method="json_schema")`, then `PydanticOutputParser` as the fallback — three levels of strictness, and when each is the right call. |
| `06_lcel_runnables.py` | The five LCEL primitives: `\|` sequences, `RunnableParallel`, `RunnablePassthrough`/`.assign()`, `RunnableLambda`, `RunnableBranch`. |
| `07_agent_factory.py` | `create_agent` with `@tool` functions — the model picks the control flow. **Needs the tool-calling server flags above.** |
| `capstone_review_reply_workflow.py` | The capstone (see below). |

### `langgraph/` — stateful orchestration

| Script | What it shows |
|---|---|
| `01_initializing_a_graph.py` | `StateGraph` and the state schema — the only required argument, and the contract every node reads and writes. |
| `02_nodes_and_edges.py` | A support-ticket router. Normal vs conditional edges, with the conditional edge hanging directly off `START`. |
| `03_state_schemas.py` | The three state choices: `MessagesState`, a `MessagesState` subclass with extra fields, and a plain `TypedDict` with no transcript at all. |
| `04_compile_and_invoke.py` | `.compile()`, `.invoke()`, and `.stream()` yielding one update per super-step. |
| `05_memory_and_checkpointing.py` | `InMemorySaver` (short-term, thread-scoped) alongside `InMemoryStore` (long-term, cross-thread) — and a demo proving the difference. |
| `06_visualization.py` | `graph.get_graph().draw_mermaid()`, how to read the dashed arrows, and why omitting a `path_map` makes the diagram lie. |
| `capstone_product_copy_workflow.py` | The capstone (see below). |

### `llamaindex/` — document ingestion

Scoped to **ingestion only**: loading, transformation, indexing, persisting.
Nothing in this folder builds a query engine or a chat engine — the single
exception is a clearly-marked retrieval check at the end of the capstone.

| Script | What it shows |
|---|---|
| `01_global_model_configuration.py` | `Settings.llm` and `Settings.embed_model` set once, globally. Why `OpenAILike` rather than `OpenAI`, and why `context_window=32768` is not optional. |
| `02_data_connectors.py` | `SimpleDirectoryReader` producing a `list[Document]`, with `recursive=True` and `required_exts` doing real filtering work. |
| `03_transformation_manual.py` | The long way round: `SentenceSplitter` → `TitleExtractor` → a visible per-node embedding loop → `VectorStoreIndex(nodes)`. |
| `04_transformation_ingestion_pipeline.py` | The same steps as an `IngestionPipeline(transformations=[...])` — and the fact that `pipeline.run()` returns `Sequence[BaseNode]`, so `VectorStoreIndex(nodes)` is still a separate line you must write. |
| `05_transformation_from_documents.py` | `VectorStoreIndex.from_documents(documents)`, the one-line path, plus a `transformations=` override that *replaces* the defaults rather than adding to them. |
| `06_persisting_and_loading.py` | `index.storage_context.persist(...)`, then `StorageContext.from_defaults(...)` + `load_index_from_storage(...)` to read it back. |
| `capstone_ingestion_pipeline.py` | The capstone (see below). |

`llamaindex/data/` holds three sample Markdown documents on vLLM serving,
embeddings and chunking, and the ingestion stage — enough real prose that the
capstone's retrieval check returns something meaningful rather than merely
running without error.

**Every** script in this folder uses paths relative to the current directory
(`./data`, `./storage`), so all of them must be run from inside the folder:

```bash
cd llamaindex
python capstone_ingestion_pipeline.py
```

---

## The capstones

### `langchain/capstone_review_reply_workflow.py` — a two-stage LCEL chain

A customer review goes in and a drafted support reply comes out, but never in
one hop. Stage 1 runs the review through `.with_structured_output()` to produce a
`ReviewAnalysis` object with `sentiment` and `main_issue`; a `RunnableLambda`
bridges that object into the dict of template variables stage 2's prompt expects;
stage 2 drafts the reply from those fields. The lesson is the typed checkpoint in
the middle: because the analysis is a real Pydantic object rather than prose, you
can log it, assert on it in a test, route on it, or file it in a ticketing system.
A single prompt that went straight from review to reply would give you nothing to
inspect — if it misread the complaint, you would hear about it from a customer
rather than from a test. The script also shows why "the model" is rarely one
object: stage 1 uses `temperature=0` because classification should be repeatable,
while stage 2 uses `temperature=0.7` because customer-facing prose reads better
with some variation.

### `langgraph/capstone_product_copy_workflow.py` — a draft/review/fix loop

Three nodes and a conditional edge with **three** real destinations, which is
exactly what an LCEL chain cannot express. `draft_node` pulls the brand voice out
of the `Store` and writes copy through a `ChatPromptTemplate` with a
`MessagesPlaceholder("messages")`, so a redraft sees the original request *and*
the feedback that rejected its last attempt. `review_node` checks the draft
against two hard rules — under 30 words, mentions the price — and answers with
`APPROVED`, `TOO_LONG`, or `REVISE`. The routing function then chooses between
ending, a cheap targeted fix in `shorten_node`, and a full redraft back through
`draft_node`. That three-way split is the whole argument for the graph: a
two-way "good / try again" loop can only throw the draft away and start over,
whereas separating "too long" from "actually wrong" lets the workflow trim copy
that is merely verbose and only regenerate copy that is broken. Both memory types
are live — an `InMemorySaver` carries the transcript across the loop, while an
`InMemoryStore` holds the brand voice seeded before the first `invoke()` and
receives the approved copy afterward. The script prints `result["draft"]` rather
than the last message, because the last message is the reviewer's verdict, not
the product description — a distinction that catches people constantly. It ends
by printing the Mermaid diagram of the graph it just ran.

### `llamaindex/capstone_ingestion_pipeline.py` — build once, load thereafter

The other capstones demonstrate a technique; this one demonstrates a *cost*. Its
whole shape is a conditional on startup: if `./storage` exists, rebuild nothing
and load the index straight off disk; otherwise read `./data`, build the index,
and persist it for next time. **Run it twice.** The first run reads the
documents, embeds every chunk against the embedding server, and prints how many
documents it processed; the second prints `Loaded existing index from disk,
skipped reprocessing` and starts effectively instantly. That gap is the entire
argument for persistence — embedding dominates ingestion cost, it scales
linearly with corpus size, and re-doing it on every process start is pure waste.
The pattern generalises directly to production, where ingestion runs on a batch
schedule and query serving runs continuously against what ingestion already
built. The script ends with a small retrieval check — `as_retriever(...)` plus
`.retrieve(...)`, printing the top node's score and a slice of its text — and its
comment marks it as exactly what it is: a **deliberate, scoped exception** to
this lesson's ingestion-only boundary, there to confirm the index actually
returns something sensible. It retrieves; it does not generate. There is no
query engine, no response synthesiser, and no LLM call in it, and adding one
would put it in the next lesson rather than this one.
