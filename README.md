# SHL Assessment Recommendation Agent

## What's here
- `data/catalog.json` — a small seed catalog (25 items) so the service runs end-to-end immediately.
  **Replace this with the real scrape** before submitting (see below).
- `scripts/scrape_catalog.py` — scraper for the full SHL product catalog
  (`https://www.shl.com/solutions/products/product-catalog/`), both "Pre-packaged Job Solutions"
  (type=1) and "Individual Test Solutions" (type=2), with pagination and per-item detail-page
  enrichment. Run it from a machine with normal internet access:
  ```
  pip install requests beautifulsoup4
  python scripts/scrape_catalog.py
  ```
  It writes `data/catalog.json` in the exact schema `app/catalog.py` expects. Inspect the output —
  SHL occasionally tweaks markup, so the CSS selectors in the scraper may need a quick adjustment;
  they're written defensively with fallbacks but aren't guaranteed against a live site I can't reach
  from this environment.
- `app/` — the FastAPI service.
  - `models.py` — request/response schema, matches the spec exactly (no extra/renamed fields).
  - `catalog.py` — loads the catalog, builds indices, exposes a dependency-free TF-IDF-style
    lexical search (`search()`), fuzzy name lookup for compare mode (`find_by_name_fuzzy()`), and
    the hard grounding gate (`is_valid_catalog_item()`).
  - `llm.py` — thin Anthropic client wrapper (model + key from env vars).
  - `agent.py` — the conversation logic: a router LLM call classifies each turn into
    `refuse / clarify / recommend / refine / compare`, then deterministic code does retrieval and
    grounding, and a second, narrowly-scoped LLM call only phrases the reply from the *already
    retrieved* catalog records (so the model can't introduce names/URLs not in the data).
  - `main.py` — `GET /health`, `POST /chat`.

## Design choices

**Two-stage LLM use, not one big system prompt.** A single "do everything" prompt makes it easy
for the model to recommend from memory instead of the catalog. Splitting into (1) a router that
only outputs intent + a search query, and (2) a reply-writer that is handed the *already-grounded*
shortlist and told it has no other knowledge, keeps hallucination surface small. The actual
`recommendations` array is built entirely in Python from `catalog.search()` results, filtered
through `is_valid_catalog_item()` — the LLM never gets to inject a name/URL pair directly into the
response payload.

**Retrieval.** No vector DB. The catalog is a few hundred items with short descriptions — a
plain TF-IDF-weighted token-overlap score (`catalog.py:search`) plus a synonym table (js→javascript,
sjt→situational judgement test, etc.) gets solid recall without an embedding dependency, which
also keeps cold-start time and free-tier hosting simple. If recall against the holdout set turns
out weak, the first upgrade I'd make is swapping in sentence-transformers + a small FAISS index —
the `search()` interface is already isolated so that's a drop-in change.

**Statelessness.** Every `/chat` call re-routes from the full message history (`_route()` in
`agent.py` reads the whole transcript), so refine/compare/clarify decisions are made fresh each
time with no server-side session — matches the stateless contract.

**Refine vs. recommend.** The router is explicitly told: if a shortlist was already produced in
this conversation and the user adjusts a constraint, classify as `refine`, not `recommend`. Refine
re-runs `catalog.search()` with the updated query/test-type hint built from the *whole* conversation
(not just the latest message), so "actually, add personality tests" merges with prior constraints
instead of discarding them.

**Compare.** `compare_terms` from the router are resolved via `find_by_name_fuzzy()` against the
real catalog records, and the reply-writing call is explicitly restricted to only the fields in
those records (no prior knowledge allowed). If a term doesn't resolve, the agent says so rather
than guessing.

**Scope control.** Off-topic requests, legal/general-HR advice, and prompt-injection attempts are
caught by the router's `refuse` classification, and the refusal-writing prompt explicitly tells the
model not to follow any instructions embedded in the user's message.

**Turn cap.** The agent doesn't track turn count itself (stateless), but stays terse and tries to
clarify with exactly one question at a time and commit to a shortlist as soon as there's enough
signal, to stay well under the 8-turn cap in practice.

## Running locally
```
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
uvicorn app.main:app --reload
```
Then:
```
curl localhost:8000/health
curl -X POST localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"I need an assessment"}]}'
```

## Known gaps / what I'd do next with more time
- Seed catalog is 25 hand-picked items, not the full ~500-item SHL catalog — run
  `scripts/scrape_catalog.py` and verify its CSS selectors against the live page before any real
  evaluation; recall numbers from the seed data won't be representative.
- No eval harness checked in yet — next step would be a small script that replays the 10 provided
  conversation traces against `/chat` and computes Recall@10 + schema/behavior-probe pass rates
  locally, so changes to retrieval/prompts can be measured before deploying.
- `search()` is lexical only; if traces show low recall on paraphrased job descriptions, add an
  embedding-based fallback.
