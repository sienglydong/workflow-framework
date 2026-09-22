# Serving Models with vLLM

vLLM is an inference and serving engine for large language models. It was built
around a memory management technique called PagedAttention, which borrows the
idea of virtual memory paging from operating systems and applies it to the
attention key-value cache.

## Why PagedAttention matters

A naive serving implementation reserves a contiguous block of GPU memory for
each request's KV cache, sized for the longest output that request might
produce. Most requests finish well short of that limit, so the reserved memory
sits idle. Measurements on early serving stacks put the waste between 60 and 80
percent of allocated cache memory.

PagedAttention splits the KV cache into fixed-size blocks that do not need to be
contiguous. A request grows block by block as it generates tokens, and blocks
are returned to a shared pool the moment a sequence finishes. The practical
effect is that a single GPU can hold many more concurrent sequences, which
raises throughput without changing the model or the output quality.

## Continuous batching

Traditional batching waits for a full batch of requests to arrive, runs them
together, and returns all results at once. Every request in the batch finishes
when the slowest one does. Continuous batching instead operates at the level of
individual decoding steps: as soon as one sequence in the batch emits its final
token, it leaves the batch and a queued request takes its slot immediately.

For a workload with widely varying output lengths, which describes almost every
real chat application, continuous batching is the single largest throughput win
vLLM provides.

## Running a server

The `vllm serve` command starts an OpenAI-compatible HTTP server. Because it
speaks the OpenAI wire protocol, any client library that can be pointed at a
custom base URL will work against it without modification.

    vllm serve Qwen/Qwen2.5-7B-Instruct --port 8001

One vLLM process serves exactly one model. Serving a chat model and an embedding
model at the same time therefore requires two processes on two ports. This is a
common source of confusion for people setting up a retrieval system for the
first time, because a retrieval system needs both.

Useful flags include `--max-model-len` to cap the context window and save memory,
`--gpu-memory-utilization` to control what fraction of the card vLLM claims, and
`--enable-auto-tool-choice` together with `--tool-call-parser` to turn on
function calling for models that support it.
