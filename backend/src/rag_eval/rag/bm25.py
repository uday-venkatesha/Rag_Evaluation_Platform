"""
BM25: classic KEYWORD search, our baseline to compare vector search against.

WHY A BASELINE?
---------------
"Vector search gets Recall@5 = 0.90" means nothing on its own. Is that good?
A baseline is a simple, well-known method to compare with. If our fancy method
can't beat it, the fancy method isn't worth its cost. BM25 costs nothing: no
OpenAI, no embeddings, no database. It's what search engines like Elasticsearch
use by default.

HOW BM25 SCORES A DOCUMENT FOR A QUESTION
-----------------------------------------
For every word of the question that appears in the document, add points:

  1. RARE words earn more points than common words ("IDF").
     "Beyoncé" appears in few documents -> very informative -> many points.
     "the" appears in almost all documents -> almost no information -> ~0 points.

  2. A word appearing MORE OFTEN in the document earns more points ("TF"),
     but with diminishing returns: the 10th "Paris" adds much less than the 1st.
     (Controlled by k1.)

  3. LONG documents are penalised a little, since they contain many words just by
     being long. (Controlled by b.)

LIMITATION: it only matches the SAME words. "car" does not match "automobile".
That's exactly the gap that embeddings (meaning, not words) try to close.
"""

import math
import re
from collections import Counter

from rag_eval.data.schemas import Document

# The standard values used almost everywhere.
K1 = 1.5  # how quickly repeated words stop earning extra points
B = 0.75  # how much long documents are penalised (0 = not at all, 1 = fully)


def tokenize(text: str) -> list[str]:
    """Lowercase and split into words: "Who won in 1999?" -> ["who", "won", "in", "1999"]."""
    return re.findall(r"\w+", text.lower())


class BM25Retriever:
    """
    Keyword search over whole documents.

        retriever = BM25Retriever(documents)
        retriever.retrieve("Who wrote Hamlet?", top_k=5)  -> ["doc-...", ...]
    """

    def __init__(self, documents: list[Document]) -> None:
        # Prepare everything once, so each search is fast.
        self.doc_ids: list[str] = []
        self.word_counts: list[Counter[str]] = []  # per document: {"paris": 3, ...}
        self.lengths: list[int] = []  # per document: number of words

        # How many documents contain each word ("document frequency").
        documents_containing: Counter[str] = Counter()

        for document in documents:
            words = tokenize(document.title + " " + document.text)
            counts = Counter(words)
            self.doc_ids.append(document.doc_id)
            self.word_counts.append(counts)
            self.lengths.append(len(words))
            documents_containing.update(counts.keys())  # each word once per document

        number_of_documents = len(documents)
        self.average_length = sum(self.lengths) / max(number_of_documents, 1)

        # IDF ("inverse document frequency"): rare word -> high value, common word -> ~0.
        self.idf: dict[str, float] = {}
        for word, count in documents_containing.items():
            self.idf[word] = math.log((number_of_documents - count + 0.5) / (count + 0.5) + 1)

    def score(self, question_words: list[str], doc_index: int) -> float:
        """The BM25 score of one document for a (tokenized) question."""
        counts = self.word_counts[doc_index]
        length_ratio = self.lengths[doc_index] / self.average_length

        total = 0.0
        for word in question_words:
            times_in_doc = counts.get(word, 0)
            if times_in_doc == 0:
                continue  # word not in the document: no points
            # Points for this word = rarity x (diminishing) frequency, adjusted for length.
            frequency_part = (times_in_doc * (K1 + 1)) / (
                times_in_doc + K1 * (1 - B + B * length_ratio)
            )
            total += self.idf[word] * frequency_part
        return total

    def retrieve(self, question: str, top_k: int) -> list[str]:
        """The `top_k` documents with the highest BM25 score (best first)."""
        question_words = tokenize(question)

        scored = []
        for doc_index, doc_id in enumerate(self.doc_ids):
            scored.append((self.score(question_words, doc_index), doc_id))

        # Highest score first. Ties are broken by doc_id, so results never change randomly.
        scored.sort(key=lambda pair: (-pair[0], pair[1]))

        top = []
        for doc_score, doc_id in scored[:top_k]:
            if doc_score > 0:  # a document sharing NO words with the question isn't a match
                top.append(doc_id)
        return top
