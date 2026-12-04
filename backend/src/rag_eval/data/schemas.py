"""
The shapes of our evaluation data ("schemas").

WHAT THIS FILE DOES
-------------------
It describes, in code, exactly what our evaluation data looks like.
An evaluation dataset has four parts:

    Document   a piece of text we can search         (the "corpus")
    Query      a question                             (what users ask)
    Qrel       "for this question, this doc is the right one"   (the answer key)
    Reference  the correct answer text(s)             (used later to judge the LLM answer)

WHY
---
These classes act as a CONTRACT. Every part of the system (loader, retriever, metrics,
API, dashboard) agrees on these shapes. Pydantic checks the data automatically: if a
field is missing or has the wrong type, we get a clear error instead of a strange
bug much later.
"""

from pydantic import BaseModel, Field, model_validator


class Document(BaseModel):
    """One searchable piece of text. In SQuAD, one Wikipedia paragraph."""

    doc_id: str  # our own stable id, e.g. "doc-000-003" (article 0, paragraph 3)
    title: str  # the Wikipedia article title, e.g. "Super_Bowl_50"
    text: str  # the paragraph text


class Query(BaseModel):
    """One question to ask the system."""

    query_id: str  # SQuAD's own question id, e.g. "56be4db0acb8001400a502ec"
    text: str  # the question, e.g. "Which NFL team represented the AFC at Super Bowl 50?"


class Qrel(BaseModel):
    """
    One line of the answer key: "for question X, document Y has relevance Z".
    (qrel = "query relevance judgment", the standard name in search evaluation.)
    """

    query_id: str
    doc_id: str
    relevance: int = Field(default=1, ge=0)  # ge=0 means "must be 0 or more"


class Reference(BaseModel):
    """The correct answer(s) to a question, written by humans."""

    query_id: str
    answers: list[str]  # SQuAD often has several acceptable answers, e.g. ["1889", "in 1889"]


class EvalDataset(BaseModel):
    """
    A complete evaluation dataset: documents + questions + answer key + correct answers.

    When an EvalDataset is created, `check_everything_is_connected` runs automatically
    and makes sure all the parts fit together (no answer key pointing to a missing
    document, no question without an answer, and so on).
    """

    name: str  # e.g. "squad-dev-200q-seed42"
    documents: list[Document]
    queries: list[Query]
    qrels: list[Qrel]
    references: list[Reference]

    @model_validator(mode="after")
    def check_everything_is_connected(self) -> "EvalDataset":
        # Collect all known ids, so we can check that every reference points to something real.
        doc_ids = set()
        for document in self.documents:
            if document.doc_id in doc_ids:
                raise ValueError(f"duplicate doc_id: {document.doc_id}")
            doc_ids.add(document.doc_id)

        query_ids = set()
        for query in self.queries:
            if query.query_id in query_ids:
                raise ValueError(f"duplicate query_id: {query.query_id}")
            query_ids.add(query.query_id)

        # Every answer-key line must point to a real question and a real document.
        queries_with_a_relevant_doc = set()
        for qrel in self.qrels:
            if qrel.query_id not in query_ids:
                raise ValueError(f"qrel points to unknown query: {qrel.query_id}")
            if qrel.doc_id not in doc_ids:
                raise ValueError(f"qrel points to unknown document: {qrel.doc_id}")
            if qrel.relevance > 0:
                queries_with_a_relevant_doc.add(qrel.query_id)

        # Every question needs at least one correct document (otherwise recall is impossible).
        for query_id in query_ids:
            if query_id not in queries_with_a_relevant_doc:
                raise ValueError(f"query has no relevant document in qrels: {query_id}")

        # Every question needs a correct answer (used to judge the LLM in later phases).
        queries_with_reference = set()
        for reference in self.references:
            if reference.query_id not in query_ids:
                raise ValueError(f"reference points to unknown query: {reference.query_id}")
            queries_with_reference.add(reference.query_id)
        for query_id in query_ids:
            if query_id not in queries_with_reference:
                raise ValueError(f"query has no reference answer: {query_id}")

        return self

    def qrels_as_dict(self) -> dict[str, dict[str, int]]:
        """
        Return the answer key in the shape that compute_retrieval_metrics() expects:
            {"question_id": {"doc_id": relevance}}
        """
        result: dict[str, dict[str, int]] = {}
        for qrel in self.qrels:
            if qrel.query_id not in result:
                result[qrel.query_id] = {}
            result[qrel.query_id][qrel.doc_id] = qrel.relevance
        return result
