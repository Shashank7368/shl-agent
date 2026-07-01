"""
Scrapes the SHL product catalog at https://www.shl.com/solutions/products/product-catalog/
into data/catalog.json.

The catalog page is paginated and split into two tables:
  type=1 -> "Pre-packaged Job Solutions"
  type=2 -> "Individual Test Solutions"

Each row has: name + detail url, "Remote Testing" (Y/N dot), "Adaptive/IRT" (Y/N dot),
and a "Test Type" cluster of single-letter badges (A,B,C,D,E,K,P,S).

Run this from a machine with normal internet access (this sandbox's egress is
restricted to package registries, so it cannot reach shl.com itself):

    pip install requests beautifulsoup4
    python scripts/scrape_catalog.py

Output: data/catalog.json, a list of:
  {
    "name": str,
    "url": str,                 # absolute catalog detail page url
    "remote_testing": bool,
    "adaptive_irt": bool,
    "test_type": str,           # space-joined letters, e.g. "K P"
    "description": str,         # scraped from the detail page (best effort)
    "job_levels": str,
    "languages": str,
    "duration": str
  }
"""

import json
import re
import time
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

BASE = "https://www.shl.com"
LIST_URL = BASE + "/solutions/products/product-catalog/"
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "catalog.json"

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; catalog-research-bot/1.0)"}

session = requests.Session()
session.headers.update(HEADERS)


def fetch(url, params=None, retries=3):
    for attempt in range(retries):
        try:
            r = session.get(url, params=params, timeout=20)
            r.raise_for_status()
            return r.text
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))


def parse_listing_page(html):
    """Parse one page of the catalog table. Returns list of row dicts (without description)."""
    soup = BeautifulSoup(html, "html.parser")
    rows_out = []
    for table in soup.select("table"):
        for tr in table.select("tbody tr"):
            link = tr.find("a", href=True)
            if not link:
                continue
            name = link.get_text(strip=True)
            url = urljoin(BASE, link["href"])

            tds = tr.find_all("td")
            remote = False
            adaptive = False
            test_type = []

            # Heuristic: look for cells containing "-yes"/"catalogue__circle -yes" style markers
            for td in tds:
                if "yes" in (td.get("class") or []) or td.select_one(".-yes, .catalogue__circle.-yes"):
                    pass

            # More robust: scan all elements with a class list for yes/no indicators in order
            circles = tr.select("span.catalogue__circle, td span")
            yes_flags = [bool(c.select_one(".-yes")) or "yes" in " ".join(c.get("class", [])) for c in circles]

            # Test type badges are typically letters inside spans with class like "product-catalogue__key"
            for badge in tr.select("span.product-catalogue__key, span.key"):
                letter = badge.get_text(strip=True)
                if letter and len(letter) == 1:
                    test_type.append(letter)

            if not test_type:
                # fallback: any single uppercase letters in the last td
                last_td_text = tds[-1].get_text(" ", strip=True) if tds else ""
                test_type = re.findall(r"\b[ABCDEKPS]\b", last_td_text)

            # remote/adaptive: look at td text for explicit markers as fallback
            row_text = tr.get_text(" ", strip=True)
            remote = "Remote Testing" not in row_text and bool(tr.select_one("td:nth-of-type(2) .-yes"))
            adaptive = bool(tr.select_one("td:nth-of-type(3) .-yes"))

            rows_out.append(
                {
                    "name": name,
                    "url": url,
                    "remote_testing": remote,
                    "adaptive_irt": adaptive,
                    "test_type": " ".join(sorted(set(test_type))),
                }
            )
    return rows_out


def discover_pagination(html):
    soup = BeautifulSoup(html, "html.parser")
    last_start = 0
    for a in soup.select("a[href*='start=']"):
        m = re.search(r"start=(\d+)", a["href"])
        if m:
            last_start = max(last_start, int(m.group(1)))
    return last_start


def scrape_type(type_param: int, page_size: int = 12):
    html = fetch(LIST_URL, params={"start": 0, "type": type_param})
    last_start = discover_pagination(html)
    all_rows = parse_listing_page(html)
    seen_urls = {r["url"] for r in all_rows}

    start = page_size
    while start <= last_start:
        html = fetch(LIST_URL, params={"start": start, "type": type_param})
        rows = parse_listing_page(html)
        new_rows = [r for r in rows if r["url"] not in seen_urls]
        if not new_rows:
            break
        for r in new_rows:
            seen_urls.add(r["url"])
        all_rows.extend(new_rows)
        start += page_size
        time.sleep(0.5)

    return all_rows


def enrich_with_description(item):
    """Best-effort scrape of the detail page for a short description / metadata."""
    try:
        html = fetch(item["url"])
    except requests.RequestException:
        item["description"] = ""
        item["job_levels"] = ""
        item["languages"] = ""
        item["duration"] = ""
        return item

    soup = BeautifulSoup(html, "html.parser")

    desc = ""
    desc_node = soup.select_one(".product-catalogue-description, .product-description, main p")
    if desc_node:
        desc = desc_node.get_text(" ", strip=True)
    else:
        meta = soup.find("meta", attrs={"name": "description"})
        if meta and meta.get("content"):
            desc = meta["content"].strip()

    def field(label):
        node = soup.find(string=re.compile(label, re.I))
        if node and node.parent:
            sib = node.parent.find_next_sibling()
            if sib:
                return sib.get_text(" ", strip=True)
        return ""

    item["description"] = desc
    item["job_levels"] = field("Job level")
    item["languages"] = field("Language")
    item["duration"] = field("Assessment length|Completion time|Duration")
    return item


def main():
    print("Scraping pre-packaged job solutions (type=1)...")
    type1 = scrape_type(1)
    print(f"  found {len(type1)} rows")

    print("Scraping individual test solutions (type=2)...")
    type2 = scrape_type(2)
    print(f"  found {len(type2)} rows")

    all_items = {r["url"]: r for r in (type1 + type2)}.values()
    all_items = list(all_items)

    print(f"Enriching {len(all_items)} detail pages (this can take a while)...")
    for i, item in enumerate(all_items):
        enrich_with_description(item)
        if i % 25 == 0:
            print(f"  {i}/{len(all_items)}")
        time.sleep(0.3)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(all_items, f, indent=2, ensure_ascii=False)

    print(f"Wrote {len(all_items)} items to {OUT_PATH}")


if __name__ == "__main__":
    main()
