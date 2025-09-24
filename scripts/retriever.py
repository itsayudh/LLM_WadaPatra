from rank_bm25 import BM25Okapi
import re

class BM25Retriever:
    def __init__(self, docs):
        # simple tokenization by whitespace
        self.tokenized_docs = [self._tokenize(d) for d in docs]
        self.docs = docs
        self.bm25 = BM25Okapi(self.tokenized_docs)

    def _tokenize(self, text):
        text = text.lower()
        text = re.sub(r"[^a-zA-Z0-9\u0900-\u097F\s]", "", text)  # keep English + Devanagari
        return text.split()

    def query(self, q, k=3):
        tokenized_q = self._tokenize(q)
        scores = self.bm25.get_scores(tokenized_q)
        top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.docs[i], scores[i]) for i in top_idx]
