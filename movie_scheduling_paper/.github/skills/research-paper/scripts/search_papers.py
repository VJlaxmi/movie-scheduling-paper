#!/usr/bin/env python3
"""Zero-dependency academic paper search across OpenAlex, arXiv, and Semantic Scholar.

Outputs deduplicated, verified paper metadata (title, authors, year, venue,
citations, DOI/URL, abstract snippet) and optional BibTeX entries.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

USER_AGENT = "research-paper-skill/1.0 (academic literature lookup)"
DEFAULT_TIMEOUT = 20


def _configure_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _http_get(url: str, timeout: int = DEFAULT_TIMEOUT) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _reconstruct_openalex_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    if not inverted_index:
        return ""
    max_pos = max((max(positions) for positions in inverted_index.values() if positions), default=-1)
    if max_pos < 0:
        return ""
    words = [""] * (max_pos + 1)
    for word, positions in inverted_index.items():
        for pos in positions:
            if 0 <= pos <= max_pos:
                words[pos] = word
    return " ".join(w for w in words if w)


def _clean_text(text: str | None, max_chars: int = 320) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if max_chars > 0 and len(cleaned) > max_chars:
        return cleaned[: max_chars - 3].rstrip() + "..."
    return cleaned


def search_openalex(query: str, limit: int, year_from: int | None) -> list[dict[str, Any]]:
    params: dict[str, str] = {
        "search": query,
        "per-page": str(limit),
    }
    if year_from is not None:
        params["filter"] = f"from_publication_date:{year_from}-01-01"
    url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
    data = json.loads(_http_get(url).decode("utf-8", errors="replace"))
    papers: list[dict[str, Any]] = []
    for item in data.get("results", []):
        title = _clean_text(item.get("display_name") or item.get("title"), max_chars=0)
        if not title:
            continue
        authors = [
            a.get("author", {}).get("display_name", "")
            for a in item.get("authorships", [])
            if a.get("author", {}).get("display_name")
        ]
        loc = item.get("primary_location") or {}
        source_obj = loc.get("source") or {}
        venue = source_obj.get("display_name") or ""
        doi_raw = item.get("doi") or ""
        doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi_raw, flags=re.IGNORECASE)
        oa_url = (item.get("open_access") or {}).get("oa_url") or loc.get("landing_page_url") or doi_raw or item.get("id") or ""
        abstract = _reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
        papers.append(
            {
                "source": "openalex",
                "title": title,
                "authors": authors,
                "year": item.get("publication_year"),
                "venue": venue,
                "citations": item.get("cited_by_count"),
                "doi": doi,
                "arxiv_id": "",
                "url": oa_url,
                "abstract": abstract,
            }
        )
    return papers


def search_arxiv(query: str, limit: int, year_from: int | None) -> list[dict[str, Any]]:
    terms = [t for t in re.findall(r'"[^"]+"|\S+', query) if t]
    search_query = " AND ".join(f"all:{t}" for t in terms) if terms else f"all:{query}"
    params = urllib.parse.urlencode(
        {
            "search_query": search_query,
            "start": 0,
            "max_results": limit,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
    )
    url = f"https://export.arxiv.org/api/query?{params}"
    xml_bytes = _http_get(url)
    root = ET.fromstring(xml_bytes)
    ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    papers: list[dict[str, Any]] = []
    for entry in root.findall("atom:entry", ns):
        title = _clean_text(entry.findtext("atom:title", default="", namespaces=ns), max_chars=0)
        if not title:
            continue
        published = entry.findtext("atom:published", default="", namespaces=ns)
        year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None
        if year_from is not None and year is not None and year < year_from:
            continue
        authors = [
            _clean_text(a.findtext("atom:name", default="", namespaces=ns), max_chars=0)
            for a in entry.findall("atom:author", ns)
        ]
        authors = [a for a in authors if a]
        entry_id = entry.findtext("atom:id", default="", namespaces=ns).strip()
        arxiv_id = entry_id.rsplit("/", 1)[-1] if entry_id else ""
        doi = (entry.findtext("arxiv:doi", default="", namespaces=ns) or "").strip()
        summary = _clean_text(entry.findtext("atom:summary", default="", namespaces=ns), max_chars=0)
        papers.append(
            {
                "source": "arxiv",
                "title": title,
                "authors": authors,
                "year": year,
                "venue": "arXiv",
                "citations": None,
                "doi": doi,
                "arxiv_id": arxiv_id,
                "url": entry_id,
                "abstract": summary,
            }
        )
    return papers


def search_semantic_scholar(query: str, limit: int, year_from: int | None) -> list[dict[str, Any]]:
    params: dict[str, str] = {
        "query": query,
        "limit": str(limit),
        "fields": "title,authors,year,venue,citationCount,externalIds,url,abstract",
    }
    if year_from is not None:
        params["year"] = f"{year_from}-"
    url = "https://api.semanticscholar.org/graph/v1/paper/search?" + urllib.parse.urlencode(params)
    data = json.loads(_http_get(url).decode("utf-8", errors="replace"))
    papers: list[dict[str, Any]] = []
    for item in data.get("data", []):
        title = _clean_text(item.get("title"), max_chars=0)
        if not title:
            continue
        ext = item.get("externalIds") or {}
        authors = [a.get("name", "") for a in item.get("authors", []) if a.get("name")]
        papers.append(
            {
                "source": "semantic_scholar",
                "title": title,
                "authors": authors,
                "year": item.get("year"),
                "venue": item.get("venue") or "",
                "citations": item.get("citationCount"),
                "doi": ext.get("DOI") or "",
                "arxiv_id": ext.get("ArXiv") or "",
                "url": item.get("url") or "",
                "abstract": item.get("abstract") or "",
            }
        )
    return papers


def _norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", title.lower())


def deduplicate(papers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key: dict[str, dict[str, Any]] = {}
    ordered: list[dict[str, Any]] = []
    for paper in papers:
        key = paper["doi"].lower() if paper.get("doi") else _norm_title(paper["title"])
        if key in by_key:
            existing = by_key[key]
            # Merge missing fields from duplicate record
            for field in ("venue", "doi", "arxiv_id", "url", "abstract"):
                if not existing.get(field) and paper.get(field):
                    existing[field] = paper[field]
            if existing.get("citations") is None and paper.get("citations") is not None:
                existing["citations"] = paper["citations"]
            if paper["source"] not in existing["source"]:
                existing["source"] += f",{paper['source']}"
        else:
            by_key[key] = paper
            ordered.append(paper)
    return ordered


def make_bibtex(paper: dict[str, Any], used_keys: set[str] | None = None) -> str:
    first_author = paper["authors"][0] if paper.get("authors") else "unknown"
    last_name = re.sub(r"[^a-zA-Z]", "", first_author.split()[-1]).lower() or "anon"
    year = str(paper.get("year") or "nd")
    stop = {"a", "an", "the", "of", "for", "in", "on", "to", "with", "and", "by", "using"}
    words = [w.lower() for w in re.findall(r"[A-Za-z]+", paper["title"]) if w.lower() not in stop]
    keyword = words[0] if words else "paper"
    base_key = f"{last_name}{year}{keyword}"
    cite_key = base_key
    if used_keys is not None:
        suffix = ord("b")
        while cite_key in used_keys:
            cite_key = f"{base_key}{chr(suffix)}"
            suffix += 1
        used_keys.add(cite_key)

    is_arxiv_only = (paper.get("venue") or "").lower() == "arxiv" and not paper.get("doi")
    entry_type = "misc" if is_arxiv_only else "article"
    authors_str = " and ".join(paper["authors"]) if paper.get("authors") else "Unknown"

    lines = [
        f"@{entry_type}{{{cite_key},",
        f"  title = {{{paper['title']}}},",
        f"  author = {{{authors_str}}},",
    ]
    if paper.get("year"):
        lines.append(f"  year = {{{paper['year']}}},")
    if is_arxiv_only and paper.get("arxiv_id"):
        lines.append(f"  eprint = {{{paper['arxiv_id']}}},")
        lines.append("  archivePrefix = {arXiv},")
    elif paper.get("venue"):
        lines.append(f"  journal = {{{paper['venue']}}},")
    if paper.get("doi"):
        lines.append(f"  doi = {{{paper['doi']}}},")
    if paper.get("url"):
        lines.append(f"  url = {{{paper['url']}}},")
    lines[-1] = lines[-1].rstrip(",")
    lines.append("}")
    return "\n".join(lines)


def main() -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(
        description="Search academic papers across OpenAlex, arXiv, and Semantic Scholar."
    )
    parser.add_argument("query", help="Search query in plain English or keywords")
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=["openalex", "arxiv", "semantic_scholar"],
        default=["openalex", "arxiv"],
        help="Sources to query (default: openalex arxiv)",
    )
    parser.add_argument("--limit", type=int, default=8, help="Max results per source (default: 8)")
    parser.add_argument("--year-from", type=int, default=None, help="Minimum publication year")
    parser.add_argument("--bibtex", action="store_true", help="Print verified BibTeX entries")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print JSON output")
    args = parser.parse_args()

    fetchers = {
        "openalex": search_openalex,
        "arxiv": search_arxiv,
        "semantic_scholar": search_semantic_scholar,
    }

    all_papers: list[dict[str, Any]] = []
    errors: list[str] = []
    for src in args.sources:
        try:
            all_papers.extend(fetchers[src](args.query, args.limit, args.year_from))
        except (urllib.error.URLError, TimeoutError, ET.ParseError, json.JSONDecodeError) as exc:
            errors.append(f"{src}: {exc}")

    papers = deduplicate(all_papers)

    if args.as_json:
        print(json.dumps({"query": args.query, "count": len(papers), "errors": errors, "results": papers}, indent=2, ensure_ascii=False))
        return 0

    if errors:
        for err in errors:
            print(f"[warning] {err}", file=sys.stderr)

    if not papers:
        print("No papers found.")
        return 0

    for idx, p in enumerate(papers, 1):
        authors = ", ".join(p["authors"][:4]) + (" et al." if len(p["authors"]) > 4 else "")
        cites = f" | Citations: {p['citations']}" if p.get("citations") is not None else ""
        venue = p.get("venue") or "N/A"
        year = p.get("year") or "N/A"
        print(f"{idx}. **{p['title']}** ({year})")
        print(f"   Authors: {authors or 'Unknown'}")
        print(f"   Venue: {venue}{cites} | Source: {p['source']}")
        if p.get("doi"):
            print(f"   DOI: https://doi.org/{p['doi']}")
        elif p.get("url"):
            print(f"   URL: {p['url']}")
        snippet = _clean_text(p.get("abstract"), max_chars=260)
        if snippet:
            print(f"   Abstract: {snippet}")
        print()

    if args.bibtex:
        print("=== BibTeX ===")
        used_keys: set[str] = set()
        for p in papers:
            print(make_bibtex(p, used_keys))
            print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
