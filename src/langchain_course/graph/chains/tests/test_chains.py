from dotenv import load_dotenv

load_dotenv()

from langchain_course.graph.chains.generation import generation_chain
from langchain_course.graph.chains.retrieval import (GradeDocuments, retrieval_grader)
from langchain_course.ingestion import retriever


def test_retrieval_grader_yes() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)
    doc_text = docs[0].page_content

    res: GradeDocuments = retrieval_grader.invoke(
        {"document": doc_text, "question": question}
    )

    assert res.binary_score == "yes"


def test_retrieval_grader_no() -> None:
    question = "how to make pizza"
    docs = retriever.invoke(question)
    doc_text = docs[0].page_content

    res: GradeDocuments = retrieval_grader.invoke(
        {"document": doc_text, "question": question}
    )

    assert res.binary_score == "no"


def test_generation_chain() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)
    generation = generation_chain.invoke({"question": question, "context": docs})
    print(generation)
