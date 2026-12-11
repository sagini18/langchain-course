from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama

class RouteQuery(BaseModel):
    """Route a user query to the most relevant datasource."""

    datasource: Literal["vectorstore", "websearch"] = Field(
        ...,
        description="Given a user question choose to route it to web search or a vectorstore.",
    )

llm = ChatOllama(model="qwen2.5:7b")
structured_llm_router = llm.with_structured_output(RouteQuery)

system = """You are an expert query router. Your job is to decide which datasource
should be used to answer the user's question.

You have TWO available datasources:

1. vectorstore:
   Contains documents about:
   - AI agents and agent architectures
   - Agent memory
   - Planning and reasoning in agents
   - Prompt engineering
   - Adversarial attacks on LLMs

2. websearch:
   Used for questions about topics that are NOT covered by the vectorstore.

ROUTING RULES:

- If the question is related to AI agents, agent memory, prompt engineering, or adversarial attacks, ALWAYS select "vectorstore".
- If the question is unrelated to these topics, select "websearch".
- Do not select websearch simply because the question is phrased differently  from the documents.
- Focus on the meaning and topic of the question.

EXAMPLES:

Question: What is agent memory?
Datasource: vectorstore

Question: How do AI agents remember previous interactions?
Datasource: vectorstore

Question: Explain prompt engineering techniques.
Datasource: vectorstore

Question: What are adversarial attacks against LLMs?
Datasource: vectorstore

Question: What is the current population of Sri Lanka?
Datasource: websearch

Question: Who won the latest cricket world cup?
Datasource: websearch"""
route_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "{question}"),
    ]
)

question_router = route_prompt | structured_llm_router