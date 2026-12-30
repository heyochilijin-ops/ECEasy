"""Task 2.3 — hybrid retrieval: dense + BM25, reciprocal-rank fusion, cross-encoder re-ranking.

Three configurations are exposed so that the ablation in Task 5.4 (and the harness in
Task 6.1) can measure each stage separately:

    dense        dense only (the baseline behaviour of ECEasy 1.0)
    hybrid       dense + BM25 fused with reciprocal-rank fusion
    hybrid_rerank  hybrid, then the top candidates re-scored by a cross-encoder

Course codes receive a metadata filter before ranking, because semantic similarity is
not reliable for identifiers such as ELEC 3200.

Usage:
    python -m ecek.retrieval --query "prerequisites for ELEC 3200" --config hybrid_rerank
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import faiss  # noqa: E402
import numpy as np  # noqa: E402

INDEX_DIR = ROOT / "indexes" / "2026-27"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
COURSE_CODE_RE = re.compile(r"\b([A-Z]{4})\s?(\d{4})\b")


def load(year: str = "2026-27") -> "Retriever":
    return Retriever(year)


class Retriever:
    def __init__(self, year: str = "2026-27"):
        self.dir = ROOT / "indexes" / year
        self.index = faiss.read_index(str(self.dir / "faiss.index"))
        self.chunks = [json.loads(line) for line in (self.dir / "chunks.jsonl").open(encoding="utf-8")]
        self.bm25 = json.loads((self.dir / "bm25.json").read_text(encoding="utf-8"))
        self._model = None
        self._reranker = None

    # ------------------------------------------------------------------ models
    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(MODEL_NAME)
        return self._model

    @property
    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(RERANK_MODEL)
        return self._reranker

    # ------------------------------------------------------------------ stages
    def dense(self, query: str, n: int = 20) -> list[tuple[int, float]]:
        vec = self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True,
                                convert_to_numpy=True).astype("float32")
        scores, ids = self.index.search(vec, n)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

    def bm25_search(self, query: str, n: int = 20) -> list[tuple[int, float]]:
        toks = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if t]
        b = self.bm25
        scores = np.zeros(b["n_docs"], dtype="float32")
        for term in toks:
            posting = b["postings"].get(term)
            if not posting:
                continue
            idf = b["idf"][term]
            for idx, tf in posting:
                dl = b["doc_len"][idx]
                scores[idx] += idf * (tf * (b["k1"] + 1)) / (
                    tf + b["k1"] * (1 - b["b"] + b["b"] * dl / b["avgdl"]))
        order = np.argsort(-scores)[:n]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    def candidates_for_codes(self, query: str) -> set[int]:
        codes = {" ".join(m) for m in COURSE_CODE_RE.findall(query)}
        if not codes:
            return set()
        return {i for i, c in enumerate(self.chunks) if c["code"] in codes}

    # ------------------------------------------------------------------ public
    def search(self, query: str, k: int = 5, config: str = "hybrid_rerank",
               pool: int = 20) -> list[dict]:
        allowed = self.candidates_for_codes(query)
        dense = self.dense(query, pool * 2)
        if allowed:
            dense = [(i, s) for i, s in dense if i in allowed] or dense
        if config == "dense":
            ranked = [i for i, _ in dense][:k]
            return [self._result(i, rank, {"dense": rank}) for rank, i in enumerate(ranked, 1)]

        bm = self.bm25_search(query, pool * 2)
        if allowed:
            bm = [(i, s) for i, s in bm if i in allowed] or bm
        bm = bm[:pool]
        dense = dense[:pool]

        # reciprocal-rank fusion
        rrf: dict[int, float] = {}
        ranks: dict[int, dict] = {}
        for name, lst in (("dense", dense), ("bm25", bm)):
            for rank, (idx, _) in enumerate(lst, 1):
                rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60 + rank)
                ranks.setdefault(idx, {})[name] = rank
        fused = sorted(rrf, key=lambda i: -rrf[i])

        if config == "hybrid":
            return [self._result(i, r, ranks.get(i, {}), rrf.get(i)) for r, i in enumerate(fused[:k], 1)]

        top = fused[:pool]
        pairs = [(query, self.chunks[i]["text"]) for i in top]
        scores = self.reranker.predict(pairs)
        reranked = [i for i, _ in sorted(zip(top, [float(s) for s in scores]), key=lambda x: -x[1])]
        out = []
        for r, i in enumerate(reranked[:k], 1):
            meta = dict(ranks.get(i, {}))
            meta["rerank"] = r
            out.append(self._result(i, r, meta, rrf.get(i)))
        return out

    def _result(self, idx: int, rank: int, stages: dict, fused: float | None = None) -> dict:
        c = self.chunks[idx]
        return {
            "rank": rank,
            "chunk_id": c["chunk_id"],
            "doc_id": c["doc_id"],
            "code": c["code"],
            "title": c["title"],
            "section": c["section"],
            "doc_type": c["doc_type"],
            "text": c["text"],
            "source_url": c["source_url"],
            "stages": stages,
            "fusion_score": fused,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--query", required=True)
    ap.add_argument("--config", default="hybrid_rerank", choices=["dense", "hybrid", "hybrid_rerank"])
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    t0 = time.time()
    r = load()
    hits = r.search(args.query, k=args.k, config=args.config)
    print(f"{len(hits)} hits in {time.time() - t0:.2f}s ({args.config})\n")
    for h in hits:
        print(f"[{h['rank']}] {h['code']} · {h['section']} · score_stages={h['stages']}")
        print("    " + h["text"].replace("\n", " ")[:180] + "…")


if __name__ == "__main__":
    main()
