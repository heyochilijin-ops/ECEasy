"""Task 2.1b — acquisition of the ECE corpus from the HKUST program & course catalogue.

The catalogue publishes one HTML page per academic year and level that contains every
course record (description, ILOs, prerequisites, exclusions, ...).  We fetch it once,
parse the records, keep the ELEC / CPEG / MEIC subjects, and write one Markdown file per
course plus a manifest that records provenance for every document.

Usage:
    python -m ecek.fetch --year 2026-27
    python -m ecek.fetch --year 2025-26 --metadata-only   # for the year-difference audit

Nothing here guesses: a document is only written if it was fetched successfully, and the
manifest records the URL, the SHA-256 of the file and the retrieval timestamp.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import re
import time
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

BASE = "https://prog-crs.hkust.edu.hk"
SUBJECTS = ("ELEC", "CPEG", "MEIC")
ROOT = Path(__file__).resolve().parent.parent
KB = ROOT / "ECEknowledge"
USER_AGENT = "ECEasy2.0-research-bot/0.1 (HKUST FYP academic corpus; contact: group SQ01a-26)"

# Fields we keep from the course record, in the order they appear in the Markdown.
FIELD_ORDER = [
    "Description",
    "Intended Learning Outcomes",
    "Prerequisite(s)",
    "Corequisite(s)",
    "Exclusion(s)",
    "Co-list with",
    "Alternate code(s)",
    "Previous Course Code(s)",
    "Cross-Campus Equivalent Course",
    "Mode of Delivery",
    "Medium of Instruction",
    "Reading Material",
    "Background",
]


def slug(code: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "", code)


def get(client: httpx.Client, url: str, retries: int = 3) -> str:
    last = None
    for attempt in range(retries):
        try:
            r = client.get(url, headers={"User-Agent": USER_AGENT}, timeout=60.0)
            r.raise_for_status()
            return r.text
        except Exception as exc:  # noqa: BLE001 - retried, then reported
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"fetch failed after {retries} attempts: {url}: {last}")


def parse_courses(html: str, year: str, level: str) -> list[dict]:
    """Return every course record on a catalogue result page."""
    soup = BeautifulSoup(html, "html.parser")
    out = []
    for li in soup.select("li.crse"):
        code_el = li.select_one(".crse-code")
        if code_el is None:
            continue
        code = code_el.get_text(" ", strip=True)
        title_el = li.select_one(".crse-title")
        unit_el = li.select_one(".crse-unit")
        fields = {}
        for row in li.select(".data-row"):
            head = row.select_one(".header")
            data = row.select_one(".data")
            if head is None or data is None:
                continue
            fields[head.get_text(" ", strip=True)] = data.get_text("\n", strip=True)
        subject = code.split()[0] if code.split() else ""
        out.append({
            "code": code,
            "subject": subject,
            "title": title_el.get_text(" ", strip=True) if title_el else "",
            "units": re.sub(r"[^0-9.]", "", unit_el.get_text(" ", strip=True)) if unit_el else "",
            "year": year,
            "level": level,
            "fields": fields,
        })
    return out


def course_markdown(rec: dict, url: str, retrieved: str) -> str:
    lines = [
        "---",
        f"code: {rec['code']}",
        f"title: {rec['title']}",
        f"units: {rec['units']}",
        f"subject: {rec['subject']}",
        f"academic_year: {rec['year']}",
        f"level: {rec['level']}",
        "doc_type: course",
        f"source_url: {url}",
        f"retrieved: {retrieved}",
        "---",
        "",
        f"# {rec['code']} {rec['title']}",
        "",
        f"Subject: {rec['subject']}  ",
        f"Units: {rec['units']}  ",
        f"Academic year: {rec['year']} ({rec['level']})",
        "",
    ]
    for name in FIELD_ORDER:
        value = rec["fields"].get(name)
        if not value:
            continue
        lines.append(f"## {name}")
        lines.append("")
        if name == "Intended Learning Outcomes":
            # Numbered items arrive as "1.\n<text>\n2.\n<text>"; join each number to its text.
            value = re.sub(r"\n(\d+)\.\s*\n\s*", r"\n\1. ", value)
            lines.extend(ln.strip() for ln in value.splitlines() if ln.strip())
        else:
            lines.append(value.strip())
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_if_changed(path: Path, text: str) -> bool:
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return True


def fetch_year(year: str, metadata_only: bool = False) -> dict:
    retrieved = dt.date.today().isoformat()
    records: dict[str, dict] = {}
    log = {"year": year, "retrieved": retrieved, "pages": [], "courses": 0, "subjects": {}}

    with httpx.Client(follow_redirects=True) as client:
        for level, path in (("ug", "ugcourse"), ("pg", "pgcourse")):
            url = f"{BASE}/{path}/{year}/search/?keyword=ELEC"
            html = get(client, url)
            recs = parse_courses(html, year, level)
            ece = [r for r in recs if r["subject"] in SUBJECTS]
            log["pages"].append({"url": url, "bytes": len(html), "parsed": len(recs), "kept": len(ece)})
            for r in ece:
                r["source_url"] = url
                # a course can appear for both levels only if the code repeats; keep the first
                records.setdefault(r["code"], r)
            print(f"  {level} {year}: {len(recs)} parsed, {len(ece)} ECE")

    if metadata_only:
        return {"log": log, "records": list(records.values())}

    manifest_rows = []
    for code, rec in sorted(records.items()):
        rel = Path(year) / "courses" / rec["subject"] / f"{slug(code)}.md"
        md = course_markdown(rec, rec["source_url"], retrieved)
        path = KB / rel
        write_if_changed(path, md)
        manifest_rows.append({
            "doc_id": f"course:{slug(code)}:{year}",
            "path": str(rel),
            "doc_type": "course",
            "subject": rec["subject"],
            "course_code": code,
            "title": rec["title"],
            "academic_year": year,
            "level": rec["level"],
            "units": rec["units"],
            "source_url": rec["source_url"],
            "retrieved": retrieved,
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "redistribution": "link-only",  # derived summary; official text remains at the source
        })
    log["courses"] = len(manifest_rows)
    for row in manifest_rows:
        log["subjects"][row["subject"]] = log["subjects"].get(row["subject"], 0) + 1
    return {"log": log, "manifest": manifest_rows, "records": list(records.values())}


def fetch_programmes(year: str) -> list[dict]:
    """Programme requirement pages for the three ECE majors plus the robotics minor."""
    retrieved = dt.date.today().isoformat()
    rows = []
    with httpx.Client(follow_redirects=True) as client:
        for code in ("ELEC", "CPEG", "MEIC", "MINOR-ROBO"):
            url = f"{BASE}/ugprog/{year}/{code}"
            try:
                html = get(client, url)
            except RuntimeError as exc:
                print(f"  programme {code}: {exc}")
                continue
            soup = BeautifulSoup(html, "html.parser")
            title_el = soup.select_one("h1.page-title, .program-title, title")
            title = title_el.get_text(" ", strip=True) if title_el else code
            main = soup.select_one("main") or soup.body or soup
            text = main.get_text("\n", strip=True)
            text = re.sub(r"\n{3,}", "\n\n", text)
            body = "\n".join([
                "---",
                f"code: {code}",
                f"title: {title}",
                f"academic_year: {year}",
                "doc_type: programme",
                f"source_url: {url}",
                f"retrieved: {retrieved}",
                "---",
                "",
                f"# {title} ({code})",
                "",
                text,
                "",
            ])
            rel = Path(year) / "programmes" / f"{code}.md"
            path = KB / rel
            write_if_changed(path, body)
            rows.append({
                "doc_id": f"programme:{code}:{year}",
                "path": str(rel),
                "doc_type": "programme",
                "subject": code,
                "course_code": "",
                "title": title,
                "academic_year": year,
                "level": "ug",
                "units": "",
                "source_url": url,
                "retrieved": retrieved,
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "redistribution": "link-only",
            })
            print(f"  programme {code}: {path.stat().st_size} bytes")
    return rows


def write_manifest(rows: list[dict]) -> Path:
    path = KB / "manifest.csv"
    fields = ["doc_id", "path", "doc_type", "subject", "course_code", "title", "academic_year",
              "level", "units", "source_url", "retrieved", "bytes", "sha256", "redistribution"]
    # merge with any existing rows for other years
    existing = []
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            existing = [r for r in csv.DictReader(fh)]
    by_id = {r["doc_id"]: r for r in existing}
    for r in rows:
        by_id[r["doc_id"]] = r
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in sorted(by_id.values(), key=lambda x: x["doc_id"]):
            w.writerow({k: r.get(k, "") for k in fields})
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--year", default="2026-27")
    ap.add_argument("--metadata-only", action="store_true", help="parse but do not write corpus files")
    ap.add_argument("--programmes", action="store_true", help="also fetch programme pages")
    args = ap.parse_args()

    print(f"Fetching {args.year}")
    result = fetch_year(args.year, metadata_only=args.metadata_only)
    log = result["log"]
    rows = result.get("manifest", [])
    if args.programmes:
        rows += fetch_programmes(args.year)
    if rows:
        p = write_manifest(rows)
        print(f"manifest: {p} ({len(rows)} rows from this run)")
    out = ROOT / "reports" / f"fetch_{args.year}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"log": log, "documents": len(rows)}, indent=2), encoding="utf-8")
    print(json.dumps(log, indent=2))
    if args.metadata_only:
        # used by the year-difference audit
        meta = ROOT / "reports" / f"catalogue_{args.year}.json"
        meta.write_text(json.dumps([{"code": r["code"], "title": r["title"], "subject": r["subject"]}
                                    for r in result["records"]], indent=2), encoding="utf-8")
        print(f"metadata: {meta}")


if __name__ == "__main__":
    main()
