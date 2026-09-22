"""LCEL primitives: the five pieces workflows are composed from.

  RunnableSequence      a | b | c        run in order, output feeds input
  RunnableParallel      {"x": a, "y": b} same input, branches run concurrently
  RunnablePassthrough   forward input untouched; .assign() adds keys to it
  RunnableLambda        lift a plain Python function into the chain
  RunnableBranch        pick one path based on the input

Control flow here is fixed and written by you. When the model should decide
instead, use an agent (07) or a graph (langgraph/).

Run:  python langchain/06_lcel_runnables.py
"""

from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableBranch,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
BASE_URL = "http://localhost:8000/v1"
API_KEY = "EMPTY"

model = init_chat_model(
    f"openai:{MODEL_NAME}",
    base_url=BASE_URL,
    api_key=API_KEY,
    temperature=0.3,
)


def main() -> None:
    # --- 1. the | operator ------------------------------------------------
    # The pipe operator builds one; you rarely name the class.
    print("=== RunnableSequence (|) ===")
    haiku_chain = (
        ChatPromptTemplate.from_messages([("human", "Write a haiku about {topic}.")])
        | model
        | StrOutputParser()
    )
    print("class:", type(haiku_chain).__name__)
    print(haiku_chain.invoke({"topic": "a cold server room"}))

    # --- 2. RunnableParallel ----------------------------------------------
    # Same input to both branches, run concurrently. Your dict keys become
    # the result keys.
    print("\n=== RunnableParallel ===")
    pros = (
        ChatPromptTemplate.from_messages([("human", "One upside of {topic}. Under 15 words.")])
        | model
        | StrOutputParser()
    )
    cons = (
        ChatPromptTemplate.from_messages([("human", "One downside of {topic}. Under 15 words.")])
        | model
        | StrOutputParser()
    )
    both = RunnableParallel(upside=pros, downside=cons)
    verdict = both.invoke({"topic": "self-hosting your own LLM"})
    print("upside:  ", verdict["upside"])
    print("downside:", verdict["downside"])

    # --- 3. RunnablePassthrough / .assign ---------------------------------
    # .assign() forwards the input AND adds computed keys -- how you keep the
    # original available to a later prompt instead of losing it.
    print("\n=== RunnablePassthrough.assign() ===")
    with_summary = RunnablePassthrough.assign(
        summary=(
            ChatPromptTemplate.from_messages([("human", "Summarise in 8 words: {text}")])
            | model
            | StrOutputParser()
        )
    )
    enriched = with_summary.invoke(
        {"text": "The deploy failed because the container could not reach the model server."}
    )
    print("keys kept:", sorted(enriched))
    print("summary:  ", enriched["summary"])

    # --- 4. RunnableLambda ------------------------------------------------
    # Glue between steps whose shapes do not line up -- the capstone uses one
    # to unpack a Pydantic object into the dict the next prompt expects.
    print("\n=== RunnableLambda ===")
    word_count = RunnableLambda(lambda text: {"text": text, "words": len(text.split())})
    counted_chain = haiku_chain | word_count
    counted = counted_chain.invoke({"topic": "a fan spinning up"})
    print(counted["text"])
    print("words:", counted["words"])

    # --- 5. RunnableBranch ------------------------------------------------
    # if/elif/else over runnables: (condition, runnable) pairs, then a default.
    # Conditions are plain predicates, so routing costs no model call.
    print("\n=== RunnableBranch ===")
    code_chain = (
        ChatPromptTemplate.from_messages(
            [("human", "You are a code reviewer. Comment on: {question}")]
        )
        | model
        | StrOutputParser()
    )
    math_chain = (
        ChatPromptTemplate.from_messages(
            [("human", "You are a maths tutor. Solve, showing one line: {question}")]
        )
        | model
        | StrOutputParser()
    )
    general_chain = (
        ChatPromptTemplate.from_messages([("human", "Answer briefly: {question}")])
        | model
        | StrOutputParser()
    )

    # Conditions can be any callable. Naming them beats inlining a lambda once
    # the test is longer than a few characters.
    def looks_like_code(x):
        return "def " in x["question"] or "import " in x["question"]

    def has_a_number(x):
        for character in x["question"]:
            if character.isdigit():
                return True
        return False

    router = RunnableBranch(
        (looks_like_code, code_chain),
        (has_a_number, math_chain),
        general_chain,  # default
    )

    for question in [
        "def add(a, b): return a - b",
        "What is 17 * 4?",
        "Who maintains vLLM?",
    ]:
        print(f"\nQ: {question}")
        print(f"A: {router.invoke({'question': question})}")


if __name__ == "__main__":
    main()
