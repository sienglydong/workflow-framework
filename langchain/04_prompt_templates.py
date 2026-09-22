"""ChatPromptTemplate and MessagesPlaceholder.

A template is a Runnable, so it pipes straight into a model. .invoke() returns a
ChatPromptValue; .to_messages() unpacks it into the message list a chat model
expects. MessagesPlaceholder is a different kind of blank: it takes a whole list
of prior messages and expands them into real turns at that spot.

Run:  python langchain/04_prompt_templates.py
"""

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
BASE_URL = "http://localhost:8000/v1"
API_KEY = "EMPTY"

model = init_chat_model(
    f"openai:{MODEL_NAME}",
    base_url=BASE_URL,
    api_key=API_KEY,
    temperature=0,
)


def main() -> None:
    # 1. A template is a list of (role, text) tuples with {variables}.
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a {role}. Answer in at most {max_sentences} sentences."),
            ("human", "{question}"),
        ]
    )

    print("=== what the template produces ===")
    value = prompt.invoke(
        {
            "role": "database instructor",
            "max_sentences": 2,
            "question": "Why would I add an index to a column?",
        }
    )
    print(value.to_messages())

    # 2. The template is a Runnable, so it pipes straight into the model.
    print("\n=== template | model ===")
    chain = prompt | model
    answer = chain.invoke(
        {
            "role": "database instructor",
            "max_sentences": 2,
            "question": "Why would I add an index to a column?",
        }
    )
    print(answer.content)

    # 3. MessagesPlaceholder: optional=True returns an empty list instead of
    #    raising when `history` is left out, for a chatbot's first turn.
    chat_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a patient Python tutor. Keep answers under 40 words."),
            MessagesPlaceholder("history", optional=True),
            ("human", "{question}"),
        ]
    )

    history = [
        HumanMessage("What does len() do?"),
        AIMessage("It returns the number of items in a container, like a list or string."),
    ]

    print("\n=== MessagesPlaceholder ===")
    rendered = chat_prompt.invoke({"history": history, "question": "Does it work on a dict?"})
    print(rendered.to_messages())

    print("\n--- model answer with history in scope ---")
    print((chat_prompt | model).invoke(
        {"history": history, "question": "Does it work on a dict?"}
    ).content)


if __name__ == "__main__":
    main()
