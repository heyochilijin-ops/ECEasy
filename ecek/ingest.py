"""Task 2.2 — corpus ingestion: metadata extraction, section-aware chunking, FAISS + BM25.

Reads the manifest produced by :mod:`ecek.fetch`, chunks every document on section
boundaries so that a syllabus subsection (prerequisites, assessment, ILOs) stays intact,
embeds the chunks with the same BGE model the application uses, and writes:

    indexes/<year>/faiss.index     dense index (IndexFlatIP, normalised vectors)
    indexes/<year>/chunks.jsonl    one JSON record per chunk, with citation metadata
    indexes/<year>/bm25.json       inverted index for lexical matching
    indexes/<year>/meta.json       build metadata: model, counts, digests

and a validation report under reports/.

Usage:
    python -m ecek.ingest --year 2026-27
    python -m ecek.ingest --year 2026-27 --validate-only
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
KB = ROOT / "ECEknowledge"
INDEX_ROOT = ROOT / "indexes"
REPORTS = ROOT / "reports"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
MAX_CHARS = 1100
TARGET_CHARS = 700
MIN_CHARS = 120


# --------------------------------------------------------------------------- parsing
def parse_front_matter(text: str) -> tuple[dict, str]:
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---\n", 4)
    if end == -1:
        return {}, text
    head, body = text[4:end], text[end + 5:]
    meta = {}
    for line in head.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, body


def split_sections(body: str) -> list[tuple[str, str]]:
    """Return [(heading, text)] split on '## ' headings; leading text becomes 'Overview'."""
    parts = re.split(r"\n## ", "\n" + body)
    out = []
    for i, part in enumerate(parts):
        part = part.strip()
        if not part:
            continue
        if i == 0:
            # drop the H1 line
            lines = part.splitlines()
            text = "\n".join(lines[1:]).strip()
            if text:
                out.append(("Overview", text))
            continue
        head, _, text = part.partition("\n")
        out.append((head.strip(), text.strip()))
    return out


def chunk_text(text: str, heading: str, code: str, title: str) -> list[str]:
    """Paragraph-aware chunks of roughly TARGET_CHARS, hard-capped at MAX_CHARS."""
    paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    if not paras:
        return []
    chunks, buf = [], ""
    for p in paras:
        if len(p) > MAX_CHARS:
            # flush, then split the long paragraph on sentence boundaries
            if buf:
                chunks.append(buf)
                buf = ""
            sentences = re.split(r"(?<=[.;:])\s+", p)
            cur = ""
            for s in sentences:
                if len(cur) + len(s) + 1 > TARGET_CHARS and cur:
                    chunks.append(cur.strip())
                    cur = s
                else:
                    cur = (cur + " " + s).strip()
            if cur:
                buf = cur
            continue
        if len(buf) + len(p) + 2 > TARGET_CHARS and buf:
            chunks.append(buf.strip())
            buf = p
        else:
            buf = (buf + "\n\n" + p).strip() if buf else p
    if buf:
        chunks.append(buf.strip())
    # prefix each chunk with its document and section so the embedding carries context
    return [f"{code} {title} — {heading}\n\n{c}" for c in chunks]


# --------------------------------------------------------------------------- build
def build(year: str) -> dict:
    manifest = list(csv.DictReader((KB / "manifest.csv").open(encoding="utf-8")))
    docs = [r for r in manifest if r["academic_year"] == year]
    if not docs:
        raise SystemExit(f"no documents for {year} in the manifest")

    chunks = []
    for d in docs:
        path = KB / d["path"]
        meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
        title = meta.get("title") or d.get("title", "")
        code = meta.get("code") or d.get("course_code", "") or d["doc_id"]
        for heading, text in split_sections(body):
            if len(text) < MIN_CHARS and heading not in ("Description", "Overview"):
                # a very short section is still useful (e.g. "3 units"), keep it if non-empty
                if not text:
                    continue
            for i, text_chunk in enumerate(chunk_text(text, heading, code, title)):
                chunks.append({
                    "chunk_id": f"{d['doc_id']}#{re.sub(r'[^a-z0-9]+', '-', heading.lower()).strip('-')}#{i}",
                    "doc_id": d["doc_id"],
                    "doc_type": d["doc_type"],
                    "code": code,
                    "title": title,
                    "subject": d["subject"],
                    "academic_year": year,
                    "level": d["level"],
                    "section": heading,
                    "text": text_chunk,
                    "source_url": d["source_url"],
                })

    print(f"documents: {len(docs)}  chunks: {len(chunks)}")

    from sentence_transformers import SentenceTransformer
    t0 = time.time()
    model = SentenceTransformer(MODEL_NAME)
    vectors = model.encode([c["text"] for c in chunks], batch_size=32, show_progress_bar=True,
                           normalize_embeddings=True, convert_to_numpy=True)
    print(f"embedded in {time.time() - t0:.1f}s  shape={vectors.shape}")

    import faiss
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors.astype("float32"))

    out_dir = INDEX_ROOT / year
    out_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out_dir / "faiss.index"))
    with (out_dir / "chunks.jsonl").open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")

    bm25 = build_bm25([c["text"] for c in chunks])
    (out_dir / "bm25.json").write_text(json.dumps(bm25), encoding="utf-8")

    meta = {
        "year": year,
        "model": MODEL_NAME,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "documents": len(docs),
        "chunks": len(chunks),
        "dimension": int(vectors.shape[1]),
        "doc_types": dict(Counter(d["doc_type"] for d in docs)),
        "subjects": dict(Counter(d["subject"] for d in docs)),
        "chunks_sha256": hashlib.sha256(
            "".join(c["chunk_id"] for c in chunks).encode()).hexdigest()[:32],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("documents", "chunks", "dimension")}, indent=2))
    return meta


# --------------------------------------------------------------------------- BM25
TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def build_bm25(texts: list[str], k1: float = 1.5, b: float = 0.75) -> dict:
    postings: dict[str, list] = defaultdict(list)
    lengths = []
    for i, text in enumerate(texts):
        toks = tokenize(text)
        lengths.append(len(toks))
        tf = Counter(toks)
        for term, n in tf.items():
            postings[term].append([i, n])
    n_docs = len(texts)
    avgdl = sum(lengths) / max(1, n_docs)
    idf = {t: np.log(1 + (n_docs - len(p) + 0.5) / (len(p) + 0.5)) for t, p in postings.items()}
    return {
        "k1": k1, "b": b, "avgdl": avgdl, "n_docs": n_docs,
        "doc_len": lengths,
        "postings": {t: p for t, p in postings.items()},
        "idf": {t: float(v) for t, v in idf.items()},
    }


# --------------------------------------------------------------------------- validation
def validate(year: str) -> dict:
    manifest = list(csv.DictReader((KB / "manifest.csv").open(encoding="utf-8")))
    docs = [r for r in manifest if r["academic_year"] == year]
    codes = [d["course_code"] for d in docs if d["course_code"]]
    duplicate_codes = [c for c, n in Counter(codes).items() if n > 1]

    missing_sections = []
    empty_docs = []
    machine_readable = 0
    for d in docs:
        text = (KB / d["path"]).read_text(encoding="utf-8")
        if len(text.strip()) > 200:
            machine_readable += 1
        meta, body = parse_front_matter(text)
        if not meta:
            missing_sections.append((d["doc_id"], "no front matter"))
        if len(body.strip()) < 200:
            empty_docs.append(d["doc_id"])

    chunk_file = INDEX_ROOT / year / "chunks.jsonl"
    chunk_count = sum(1 for _ in chunk_file.open()) if chunk_file.exists() else 0

    coverage = defaultdict(Counter)
    for d in docs:
        coverage[d["doc_type"]][d["subject"]] += 1

    report = {
        "year": year,
        "documents": len(docs),
        "course_documents": sum(1 for d in docs if d["doc_type"] == "course"),
        "programme_documents": sum(1 for d in docs if d["doc_type"] == "programme"),
        "unique_course_codes": len(set(codes)),
        "duplicate_course_codes": duplicate_codes,
        "documents_over_200_chars": machine_readable,
        "machine_readable_pct": round(100 * machine_readable / max(1, len(docs)), 1),
        "empty_documents": empty_docs,
        "metadata_gaps": missing_sections[:20],
        "chunks": chunk_count,
        "coverage": {k: dict(v) for k, v in coverage.items()},
        "subjects": dict(Counter(d["subject"] for d in docs)),
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"validation_{year}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def year_diff(old: dict, new: dict) -> dict:
    old_map = {r["code"]: r for r in old}
    new_map = {r["code"]: r for r in new}
    added = sorted(set(new_map) - set(old_map))
    removed = sorted(set(old_map) - set(new_map))
    retitled = sorted(c for c in set(old_map) & set(new_map)
                      if old_map[c]["title"].strip() != new_map[c]["title"].strip())
    return {
        "added": [{"code": c, "title": new_map[c]["title"]} for c in added],
        "removed": [{"code": c, "title": old_map[c]["title"]} for c in removed],
        "retitled": [{"code": c, "old": old_map[c]["title"], "new": new_map[c]["title"]} for c in retitled],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--year", default="2026-27")
    ap.add_argument("--validate-only", action="store_true")
    args = ap.parse_args()

    if not args.validate_only:
        build(args.year)
    report = validate(args.year)
    print(json.dumps({k: report[k] for k in (
        "documents", "course_documents", "programme_documents", "unique_course_codes",
        "duplicate_course_codes", "machine_readable_pct", "chunks")}, indent=2))

    old_path, new_path = REPORTS / "catalogue_2025-26.json", REPORTS / "catalogue_2026-27.json"
    if old_path.exists() and new_path.exists():
        diff = year_diff(json.loads(old_path.read_text()), json.loads(new_path.read_text()))
        (REPORTS / "year_diff_2025_26_to_2026_27.json").write_text(json.dumps(diff, indent=2))
        print(f"year diff: +{len(diff['added'])} -{len(diff['removed'])} retitled {len(diff['retitled'])}")


if __name__ == "__main__":
    main()


def build_legacy_index(year: str, out_name: str = "faiss_index_bge-small-en-v1.5") -> Path:
    """Write a LangChain-format FAISS folder so the running application uses the new corpus.

    The application's `faiss_rag` module loads `faiss_index_<model>` with
    `FAISS.load_local`; emitting that bundle is what connects the rebuilt knowledge base to
    the existing chat service without rewriting the service.
    """
    import os
    os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS as LC_FAISS
    from langchain_core.documents import Document

    chunks = [json.loads(line) for line in (INDEX_ROOT / year / "chunks.jsonl").open(encoding="utf-8")]
    docs = [Document(page_content=c["text"], metadata={
        "source": c["source_url"],
        "title": c["title"],
        "code": c["code"],
        "section": c["section"],
        "doc_id": c["doc_id"],
        "doc_type": c["doc_type"],
    }) for c in chunks]
    emb = HuggingFaceEmbeddings(model_name=MODEL_NAME, model_kwargs={"device": "cpu"},
                                encode_kwargs={"normalize_embeddings": True})
    store = LC_FAISS.from_documents(docs, emb)
    out = ROOT / out_name
    store.save_local(str(out))
    print(f"legacy FAISS bundle: {out} ({len(docs)} documents)")
    return out
