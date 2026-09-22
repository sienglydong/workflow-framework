"""StrOutputParser vs .with_structured_output() vs PydanticOutputParser.

  StrOutputParser            extracts .content, nothing more. No validation.
  .with_structured_output()  the current recommended path: the schema goes to
                             the server, no format instructions in the prompt.
  PydanticOutputParser       the fallback: format instructions wired into the
                             prompt by hand, validated after the fact.

method="json_schema" asks vLLM for guided JSON decoding, the local-model
equivalent of a hosted provider's native structured-output mode.

Run:  python langchain/05_output_parsers.py
"""

from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from pydantic import BaseModel, Field

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
BASE_URL = "http://localhost:8000/v1"
API_KEY = "EMPTY"

model = init_chat_model(
    f"openai:{MODEL_NAME}",
    base_url=BASE_URL,
    api_key=API_KEY,
    temperature=0,
)

REVIEW = (
    "Ordered the noodle bowl for delivery. Arrived 40 minutes late and lukewarm, "
    "but the broth was genuinely excellent and the driver was apologetic."
)


class ReviewSummary(BaseModel):
    sentiment: str = Field(description="positive, negative, or mixed")
    main_issue: str = Field(description="the primary complaint, or 'none' if there isn't one")


def main() -> None:
    # 1. A plain string, not an AIMessage.
    print("=== StrOutputParser ===")
    str_chain = (
        ChatPromptTemplate.from_template("Summarise this review in one sentence:\n\n{review}")
        | model
        | StrOutputParser()
    )
    print(str_chain.invoke({"review": REVIEW}))

    # 2. No format instructions, no parser -- the schema travels with the
    #    request and the server constrains decoding.
    print("\n=== .with_structured_output(method='json_schema') ===")
    structured = model.with_structured_output(ReviewSummary, method="json_schema")
    structured_chain = (
        ChatPromptTemplate.from_template("Analyse this customer review:\n\n{review}")
        | structured
    )
    print(structured_chain.invoke({"review": REVIEW}))

    # 3. The fallback: get_format_instructions() goes INTO the prompt, the
    #    parser validates what comes back, raising on non-conforming output.
    print("\n=== PydanticOutputParser ===")
    parser = PydanticOutputParser(pydantic_object=ReviewSummary)

    prompt = PromptTemplate(
        template="Analyse the review.\n{format_instructions}\nReview: {review}",
        input_variables=["review"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )

    parser_chain = prompt | model | parser
    print(parser_chain.invoke({"review": REVIEW}))


if __name__ == "__main__":
    main()
