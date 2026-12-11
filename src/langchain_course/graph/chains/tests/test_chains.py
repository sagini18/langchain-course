from dotenv import load_dotenv

load_dotenv()

from langchain_course.graph.chains.hallucination_grader import hallucination_grader
from langchain_course.graph.chains.generation import generation_chain
from langchain_course.graph.chains.retrieval import (GradeDocuments,
                                                     retrieval_grader)
from langchain_course.ingestion import retriever
from langchain_course.graph.chains.router import question_router


# def test_retrieval_grader_yes() -> None:
#     question = "agent memory"
#     docs = retriever.invoke(question)
#     doc_text = docs[0].page_content

#     res: GradeDocuments = retrieval_grader.invoke(
#         {"document": doc_text, "question": question}
#     )

#     assert res.binary_score == "yes"


# def test_retrieval_grader_no() -> None:
#     question = "how to make pizza"
#     docs = retriever.invoke(question)
#     doc_text = docs[0].page_content

#     res: GradeDocuments = retrieval_grader.invoke(
#         {"document": doc_text, "question": question}
#     )

#     assert res.binary_score == "no"


# def test_generation_chain() -> None:
#     question = "agent memory"
#     docs = retriever.invoke(question)
#     generation = generation_chain.invoke({"question": question, "context": docs})
#     print(generation)


# def test_hallucination_grader_answer_yes() -> None:
#     question = "what is agent memory?"
#     docs = retriever.invoke(question)
#     generation = generation_chain.invoke({"question": question, "context": docs})
#     print(generation)

#     res = hallucination_grader.invoke({"documents": docs, "generation": generation})
#     assert res.binary_score == "yes"

# def test_hallucination_grader_answer_no() -> None:
#     question = "agent memory" 
#     docs = retriever.invoke(question)

#     res = hallucination_grader.invoke({"documents": docs, "generation": "In order to make pizza we need to start with the dough"})
#     assert not res.binary_score

def test_router_to_vectorstore() -> None:
    question = "what is agent memory?"

    res = question_router.invoke({"question": question})
    assert res.datasource == "vectorstore"

def test_router_to_websearch() -> None:
    question = "how to make pizza?"

    res = question_router.invoke({"question": question})
    assert res.datasource == "websearch"
