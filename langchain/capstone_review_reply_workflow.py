from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field

# Two different temperatures for two different jobs. Stage 1 is classification,
# it should give the same answer on the same input every time. Stage 2 is writing
# customer-facing prose, a little variation reads more natural than a rigid temperature=0.
analysis_llm = init_chat_model(
    "openai:Qwen/Qwen2.5-7B-Instruct",
    base_url="http://localhost:8000/v1",
    api_key="EMPTY",
    temperature=0,
)

reply_llm = init_chat_model(
    "openai:Qwen/Qwen2.5-7B-Instruct",
    base_url="http://localhost:8000/v1",
    api_key="EMPTY",
    temperature=0.7,
)

review = (
    "The delivery took two weeks longer than promised and support never answered my emails. "
    "Once it finally arrived though, the product itself works great."
)

# Stage 1: analyze the review into structured fields
class ReviewAnalysis(BaseModel):
    sentiment: str = Field(description="positive, negative, or mixed")
    main_issue: str = Field(description="the primary complaint, or 'none' if there isn't one")

analyze_prompt = ChatPromptTemplate.from_template("Analyze this customer review.\n\nReview: {review}")
analyze_chain = analyze_prompt | analysis_llm.with_structured_output(ReviewAnalysis, method="json_schema")

# Stage 2: draft a reply informed by that analysis
reply_prompt = ChatPromptTemplate.from_template(
    "Write a short, empathetic customer service reply.\nSentiment: {sentiment}\nMain issue: {main_issue}"
)
reply_chain = reply_prompt | reply_llm | StrOutputParser()

# Bridge: stage 1 returns a ReviewAnalysis object with multiple fields, stage 2's
# template needs those fields unpacked into a dict, RunnableLambda handles that.
to_reply_input = RunnableLambda(lambda analysis: {"sentiment": analysis.sentiment, "main_issue": analysis.main_issue})

workflow = analyze_chain | to_reply_input | reply_chain

result = workflow.invoke({"review": review})
print(result)
