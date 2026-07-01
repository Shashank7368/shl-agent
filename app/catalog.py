import json
import os
import re
from collections import Counter
from functools import lru_cache
from math import log
from typing import Dict, List, Optional, Set

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "catalog.json")

TEST_TYPE_LEGEND = {
    "A": "Ability & Aptitude",
    "B": "Biodata & Situational Judgement",
    "C": "Competencies",
    "D": "Development & 360",
    "E": "Assessment Exercises",
    "K": "Knowledge & Skills",
    "P": "Personality & Behavior",
    "S": "Simulations",
}

_TOKEN_RE = re.compile(r"[a-z0-9+#]+")

# Common acronyms / shorthand the simulated users or job descriptions may use,
# mapped to extra tokens so lexical retrieval still finds the right items.
SYNONYMS = {
    "js": "javascript",
    "py": "python",
    "oop": "object oriented programming",
    "sjt": "situational judgement test",
    "cognitive": "ability aptitude reasoning",
    "soft skills": "personality behavior competencies",
    "personality test": "personality behavior opq",
    "stakeholder": "stakeholder management communication",
}


def _tokenize(text: str) -> List[str]:
    text = (text or "").lower()
    for k, v in SYNONYMS.items():
        if k in text:
            text += " " + v
    return _TOKEN_RE.findall(text)


@lru_cache(maxsize=1)
def load_catalog() -> List[Dict]:
    with open(DATA_PATH, "r") as f:
        items = json.load(f)
    for it in items:
        it["test_type"] = (it.get("test_type") or "").strip()
        it["_test_type_set"] = set(it["test_type"].split())
        blob = " ".join(
            [
                it.get("name", ""),
                it.get("description", ""),
                it.get("job_levels", ""),
                TEST_TYPE_LEGEND.get(it["test_type"][:1], "") if it["test_type"] else "",
            ]
        )
        it["_tokens"] = _tokenize(blob)
    return items


@lru_cache(maxsize=1)
def _doc_freq() -> Counter:
    df = Counter()
    for it in load_catalog():
        for tok in set(it["_tokens"]):
            df[tok] += 1
    return df


@lru_cache(maxsize=1)
def url_index() -> Dict[str, Dict]:
    return {item["url"]: item for item in load_catalog()}


@lru_cache(maxsize=1)
def name_index() -> Dict[str, Dict]:
    return {item["name"].lower(): item for item in load_catalog()}


def is_valid_catalog_item(name: str, url: str) -> bool:
    """Hard grounding check: an item is only legitimate if both its name and
    url exactly match a record we actually scraped from SHL. Used as the last
    gate before anything is returned to the user, regardless of what the LLM
    proposed."""
    item = url_index().get(url)
    return item is not None and item["name"].strip().lower() == name.strip().lower()


def find_by_name_fuzzy(query: str, limit: int = 5) -> List[Dict]:
    """Cheap substring/token-overlap match used for compare-mode entity
    resolution (e.g. 'OPQ' -> 'Occupational Personality Questionnaire (OPQ32r)')."""
    q = query.lower().strip()
    if not q:
        return []
    catalog = load_catalog()
    exact = [it for it in catalog if q == it["name"].lower()]
    if exact:
        return exact[:limit]
    contains = [it for it in catalog if q in it["name"].lower()]
    if contains:
        return contains[:limit]
    q_tokens = set(re.findall(r"[a-z0-9]+", q))
    scored = []
    for it in catalog:
        name_tokens = set(re.findall(r"[a-z0-9]+", it["name"].lower()))
        overlap = len(q_tokens & name_tokens)
        if overlap:
            scored.append((overlap, it))
    scored.sort(key=lambda x: -x[0])
    return [it for _, it in scored[:limit]]


def search(
    query: str,
    test_type_filter: Optional[Set[str]] = None,
    top_k: int = 10,
) -> List[Dict]:
    """Lightweight TF-IDF-style lexical search over the catalog. No external
    ML dependency so it runs anywhere, including free-tier hosts with tight
    build constraints."""
    catalog = load_catalog()
    df = _doc_freq()
    n_docs = max(len(catalog), 1)

    q_tokens = _tokenize(query)
    if not q_tokens:
        return []
    q_counts = Counter(q_tokens)

    scored = []
    for it in catalog:
        if test_type_filter and not (it["_test_type_set"] & test_type_filter):
            continue
        doc_counts = Counter(it["_tokens"])
        if not doc_counts:
            continue
        score = 0.0
        for tok, qc in q_counts.items():
            if tok not in doc_counts:
                continue
            idf = log(1 + n_docs / (1 + df.get(tok, 0)))
            score += qc * doc_counts[tok] * idf
        # small boost for name matches (most precise signal)
        name_l = it["name"].lower()
        for tok in set(q_tokens):
            if tok in name_l:
                score += 2.0
        if score > 0:
            scored.append((score, it))

    scored.sort(key=lambda x: -x[0])
    return [it for _, it in scored[:top_k]]
