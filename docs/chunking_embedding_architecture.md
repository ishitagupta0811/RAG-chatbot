# Chunking & Embedding Architecture: Mutual Fund FAQ Assistant

This document provides a detailed, standalone architecture for the **Chunking & Embedding Pipeline** — the bridge between the raw scraped HTML content from the 5 Groww fund pages and the indexed vectors stored in the vector database. This pipeline directly determines retrieval quality and, therefore, the accuracy of every answer the assistant produces.

> **Companion Document:** This document expands on Section 2.3 of the [RAG Architecture](./rag_architecture.md). Refer to that document for the full system overview, scraping service, scheduler, query pipeline, and guardrails.

---

## 1. Pipeline Overview

```mermaid
flowchart LR
    classDef default fill:#1e1e2e,stroke:#cdd6f4,stroke-width:1px,color:#cdd6f4;
    classDef input fill:#313244,stroke:#89b4fa,stroke-width:2px,color:#cdd6f4;
    classDef process fill:#313244,stroke:#a6e3a1,stroke-width:2px,color:#a6e3a1;
    classDef storage fill:#181825,stroke:#f38ba8,stroke-width:2px,color:#cdd6f4;
    classDef enrich fill:#313244,stroke:#f9e2af,stroke-width:2px,color:#f9e2af;

    RawSections["Raw Scraped Sections <br/> (from Scraping Service)"] --> Cleaner[Text Cleaner <br/> & Normalizer]
    Cleaner --> SectionClassifier[Section Classifier <br/> & Labeler]
    SectionClassifier --> Chunker[Section-Aware <br/> Chunker]
    Chunker --> MetadataEnricher[Metadata <br/> Enrichment]
    MetadataEnricher --> Embedder[Embedding <br/> Generator]
    Embedder --> VectorDB[(Vector DB <br/> Chroma Cloud)]

    class RawSections input;
    class Cleaner,SectionClassifier,Chunker process;
    class MetadataEnricher enrich;
    class Embedder process;
    class VectorDB storage;
```

The pipeline has **6 sequential stages**:

| Stage | Name | Purpose |
| :---: | :--- | :--- |
| 1 | Text Cleaning & Normalization | Strip HTML artifacts, normalize whitespace, convert tables to Markdown |
| 2 | Section Classification & Labeling | Assign a semantic category label to each scraped section |
| 3 | Section-Aware Chunking | Split content into retrieval-optimized chunks respecting section boundaries |
| 4 | Metadata Enrichment | Attach structured metadata (scheme, source URL, category, date, etc.) |
| 5 | Embedding Generation | Convert each chunk into a dense vector using the embedding model |
| 6 | Vector DB Upsert | Store the vector + metadata into Chroma Cloud |

---

## 2. Stage 1 — Text Cleaning & Normalization

The raw output from the Playwright scraper contains residual HTML fragments, inconsistent whitespace, and unstructured tabular data. This stage produces clean, model-ready text.

### 2.1. Cleaning Operations

| Operation | Input Example | Output Example |
| :--- | :--- | :--- |
| Strip HTML tags | `<span class="fc-value">₹26.45</span>` | `₹26.45` |
| Normalize Unicode | `\u20b9` (₹ symbol variants) | `₹` (consistent) |
| Collapse whitespace | `"Expense  Ratio:   0.37%"` | `"Expense Ratio: 0.37%"` |
| Remove navigation/footer noise | "Download App", "Explore all funds" | *(removed)* |
| Convert HTML tables to Markdown | `<table>...<tr><td>Equity</td><td>95.2%</td></tr>...</table>` | `\| Asset Class \| Allocation \|\n\| Equity \| 95.2% \|` |
| Normalize currency | `"Rs. 5,000"`, `"INR 5000"` | `"₹5,000"` |

### 2.2. Table Conversion Detail

Tables are critical in mutual fund data (asset allocation, return tables, exit load slabs). They **must** be preserved structurally, not flattened into prose.

**Raw HTML (from Groww):**
```html
<table>
  <thead><tr><th>Duration</th><th>Exit Load</th></tr></thead>
  <tbody>
    <tr><td>Before 1 year</td><td>1%</td></tr>
    <tr><td>After 1 year</td><td>Nil</td></tr>
  </tbody>
</table>
```

**Cleaned Output (Markdown table):**
```
| Duration | Exit Load |
| :--- | :--- |
| Before 1 year | 1% |
| After 1 year | Nil |
```

This Markdown format preserves the row-column relationship for the embedding model, allowing queries like "What is the exit load if I redeem before 1 year?" to match the correct row.

---

## 3. Stage 2 — Section Classification & Labeling

Each scraped block of text is assigned a **section_category** label. This label is stored as metadata on the chunk and powers the retrieval filtering.

### 3.1. Section Taxonomy

| `section_category` Label | Description | Example Queries It Serves |
| :--- | :--- | :--- |
| `fund_overview` | Fund name, type, AMC, launch date, AUM | "What type of fund is HDFC Defence Fund?" |
| `nav` | Current NAV, NAV date | "What is the latest NAV of HDFC Small Cap Fund?" |
| `returns` | 1Y, 3Y, 5Y, since-inception returns | "What are the 3-year returns of HDFC Equity Fund?" |
| `expense_ratio` | Direct/Regular plan expense ratio | "What is the expense ratio of HDFC Mid-Cap Fund?" |
| `exit_load` | Exit load slabs, conditions | "Is there an exit load on HDFC Silver ETF FoF?" |
| `minimum_investment` | Min SIP, min lumpsum, min additional amounts | "What is the minimum SIP for HDFC Small Cap Fund?" |
| `asset_allocation` | Equity/Debt/Cash/Other breakdowns | "What is the equity allocation in HDFC Equity Fund?" |
| `fund_manager` | Fund manager name, experience, tenure | "Who manages the HDFC Defence Fund?" |
| `risk_rating` | Riskometer classification (Low to Very High) | "What is the risk level of HDFC Mid-Cap Fund?" |
| `benchmark` | Benchmark index name | "What is the benchmark for HDFC Small Cap Fund?" |
| `tax_implications` | STCG, LTCG taxation rules | "What are the tax rules for HDFC Equity Fund?" |
| `holdings` | Top stock/bond holdings | "What are the top holdings of HDFC Defence Fund?" |
| `general_info` | Catch-all for other factual content | Miscellaneous factual lookups |

### 3.2. Classification Method

The section classifier uses a **rule-based keyword mapping** (not an LLM call — to keep latency and cost at zero):

```python
SECTION_RULES = {
    "fund_overview":       ["fund type", "category", "aum", "launch date", "fund house"],
    "nav":                 ["nav", "net asset value"],
    "returns":             ["return", "1y", "3y", "5y", "annualised", "cagr"],
    "expense_ratio":       ["expense ratio", "ter", "total expense"],
    "exit_load":           ["exit load", "redemption"],
    "minimum_investment":  ["minimum", "sip", "lumpsum", "additional investment"],
    "asset_allocation":    ["asset allocation", "equity", "debt", "cash", "allocation"],
    "fund_manager":        ["fund manager", "managed by"],
    "risk_rating":         ["riskometer", "risk", "very high", "moderately high"],
    "benchmark":           ["benchmark", "index", "nifty", "sensex", "bse"],
    "tax_implications":    ["tax", "stcg", "ltcg", "capital gain"],
    "holdings":            ["top holdings", "portfolio", "stock", "holding"],
}

def classify_section(text: str) -> str:
    text_lower = text.lower()
    for category, keywords in SECTION_RULES.items():
        if any(kw in text_lower for kw in keywords):
            return category
    return "general_info"
```

> **Fallback:** If no keywords match, the section is tagged `general_info`. This ensures no data is silently discarded.

---

## 4. Stage 3 — Section-Aware Chunking

This is the most critical stage. Unlike generic recursive text splitting, we use a **section-boundary-first** strategy that respects the natural logical grouping of mutual fund data.

### 4.1. Chunking Strategy Diagram

```mermaid
flowchart TD
    classDef default fill:#1e1e2e,stroke:#cdd6f4,stroke-width:1px,color:#cdd6f4;
    classDef process fill:#313244,stroke:#89b4fa,stroke-width:2px,color:#cdd6f4;
    classDef decision fill:#313244,stroke:#f9e2af,stroke-width:2px,color:#f9e2af;
    classDef output fill:#313244,stroke:#a6e3a1,stroke-width:2px,color:#a6e3a1;

    Input["Cleaned Section Text <br/> + Section Label"] --> TokenCount{Token Count?}

    TokenCount -- "≤ 500 tokens" --> SingleChunk["Keep as Single Chunk <br/> (No Splitting Needed)"]
    TokenCount -- "> 500 tokens" --> ContainsTable{"Contains <br/> Markdown Table?"}

    ContainsTable -- "Yes" --> TableSplit["Split Table from Prose <br/> Store Table as Separate Chunk"]
    ContainsTable -- "No" --> RecursiveSplit["Recursive Character Split <br/> chunk_size=400, overlap=50"]

    TableSplit --> SubChunkCheck{Sub-chunk <br/> > 500 tokens?}
    RecursiveSplit --> SubChunkCheck

    SubChunkCheck -- "Yes" --> RecursiveSplit
    SubChunkCheck -- "No" --> AddPrefix["Prepend Context Header"]
    SingleChunk --> AddPrefix

    AddPrefix --> FinalChunk([Output Chunk + Metadata])

    class TokenCount,ContainsTable,SubChunkCheck decision;
    class SingleChunk,TableSplit,RecursiveSplit,AddPrefix process;
    class FinalChunk output;
```

### 4.2. Chunking Rules

| Rule | Detail |
| :--- | :--- |
| **Primary boundary** | Section boundaries from the Groww page (each section = 1 chunk if it fits). |
| **Max chunk size** | **500 tokens** (measured via Hugging Face `AutoTokenizer` to match BAAI/bge-small-en-v1.5 tokenization). |
| **Min chunk size** | **50 tokens**. Sections smaller than this are merged with the next section of the same scheme. |
| **Overlap** | **50 tokens** overlap between sub-chunks *only* when recursive splitting is applied. No overlap for single-section chunks. |
| **Table isolation** | If a section contains a Markdown table mixed with prose, the table is extracted as its own chunk (with `is_table: true` metadata). This prevents table rows from being split across chunk boundaries. |
| **Context header** | Every chunk is prefixed with a 1-line context header (see Section 4.3) so that each chunk is self-contained even outside of its original page context. |

### 4.3. Context Header Prepending

Individual chunks, taken out of context, can be ambiguous. For example, a chunk containing just `"1%"` is meaningless without knowing which fund and what metric it refers to. To solve this, every chunk is prefixed with a **context header**:

```
[HDFC Mid-Cap Opportunities Fund – Direct Growth | Exit Load]
```

**Format:** `[{scheme_name} | {section_category}]`

This header:
- Provides the embedding model with critical context for a more accurate vector representation.
- Improves semantic search relevance (a query about "HDFC Mid-Cap exit load" will surface this chunk preferentially).
- Adds only ~15–20 tokens of overhead per chunk.

### 4.4. Concrete Chunking Example

**Input:** Scraped "Fund Details" section from the HDFC Small Cap Fund page.

**Raw cleaned text (≈ 350 tokens — fits in single chunk):**
```
Fund Type: Open Ended
Category: Small Cap Fund
Plan: Direct
Risk: Very High
Expense Ratio: 0.58%
Exit Load: If redeemed within 1 year — 1% of applicable NAV. If redeemed after 1 year — Nil.
Minimum SIP: ₹500
Minimum Lumpsum: ₹5,000
Benchmark: Nifty Smallcap 250 TRI
Fund Manager: Chirag Setalvad (since June 2014)
AUM: ₹33,847 Cr (as of May 2026)
Launch Date: April 03, 2008
```

**Output Chunk:**
```
[HDFC Small Cap Fund – Direct Growth | Fund Details]
Fund Type: Open Ended
Category: Small Cap Fund
Plan: Direct
Risk: Very High
Expense Ratio: 0.58%
Exit Load: If redeemed within 1 year — 1% of applicable NAV. If redeemed after 1 year — Nil.
Minimum SIP: ₹500
Minimum Lumpsum: ₹5,000
Benchmark: Nifty Smallcap 250 TRI
Fund Manager: Chirag Setalvad (since June 2014)
AUM: ₹33,847 Cr (as of May 2026)
Launch Date: April 03, 2008
```

Since this is ≤500 tokens, it stays as a **single chunk** — no splitting needed.

### 4.5. Large Section Splitting Example

**Input:** Asset Allocation section with both prose and a table (~1,100 tokens).

**Step 1 — Separate prose from table:**

*Chunk A (Prose, ~300 tokens):*
```
[HDFC Equity Fund – Direct Growth | Asset Allocation]
HDFC Equity Fund follows a multi-cap investment strategy with a predominantly equity-focused allocation.
The fund maintains a diversified portfolio across large-cap, mid-cap, and small-cap stocks.
As of May 2026, the fund has minimal exposure to debt instruments and holds cash equivalents
for liquidity management.
```

*Chunk B (Table, ~400 tokens, `is_table: true`):*
```
[HDFC Equity Fund – Direct Growth | Asset Allocation]
| Asset Class | Allocation (%) |
| :--- | :--- |
| Equity – Large Cap | 58.3 |
| Equity – Mid Cap | 22.1 |
| Equity – Small Cap | 12.4 |
| Debt | 2.8 |
| Cash & Equivalents | 4.4 |
```

Both chunks share the same context header and metadata — only `is_table` differs.

---

## 5. Stage 4 — Metadata Enrichment

Every chunk is paired with a **metadata payload** before embedding. This metadata is stored alongside the vector in Chroma Cloud and is used for pre-retrieval filtering, citation generation, and freshness tracking.

### 5.1. Metadata Schema

```json
{
  "chunk_id": "hdfc-mid-cap__expense_ratio__001",
  "source_url": "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
  "doc_type": "groww_scheme_page",
  "amc": "HDFC Mutual Fund",
  "scheme_name": "HDFC Mid-Cap Opportunities Fund – Direct Growth",
  "scheme_slug": "hdfc-mid-cap-fund-direct-growth",
  "section_category": "expense_ratio",
  "is_table": false,
  "chunk_index": 1,
  "total_chunks_in_section": 1,
  "token_count": 187,
  "content_hash": "a3f2b8c1d9e4f5a6b7c8d9e0f1a2b3c4d5e6f7a8",
  "last_scraped_date": "2026-06-13",
  "created_at": "2026-06-13T09:15:32Z",
  "updated_at": "2026-06-13T09:15:32Z"
}
```

### 5.2. Field Definitions

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `chunk_id` | `string` | Deterministic ID: `{scheme_slug}__{section_category}__{chunk_index}`. Enables idempotent upserts. |
| `source_url` | `string` | The exact Groww URL this data was scraped from. Used for citation generation. |
| `doc_type` | `string` | Always `"groww_scheme_page"` in the current corpus. Future-proofs for PDFs or other sources. |
| `amc` | `string` | Asset Management Company name. Always `"HDFC Mutual Fund"` for this corpus. |
| `scheme_name` | `string` | Full official scheme name. Used for **strict metadata filtering** during retrieval. |
| `scheme_slug` | `string` | URL slug portion for programmatic lookups. |
| `section_category` | `string` | One of the 13 labels from the Section Taxonomy (Stage 2). Powers category-based retrieval boosting. |
| `is_table` | `boolean` | `true` if the chunk content is a Markdown table. Allows special rendering in the UI. |
| `chunk_index` | `integer` | Position of this chunk within its section (1-indexed). Allows ordered reconstruction. |
| `total_chunks_in_section` | `integer` | Total chunks the section was split into. Signals chunking density. |
| `token_count` | `integer` | Token count (cl100k_base). Used for prompt budget management during context assembly. |
| `content_hash` | `string` | SHA-256 hash of the chunk text. Used for deduplication and change detection on re-scrape. |
| `last_scraped_date` | `string` | Date when this data was last scraped (ISO 8601 date). Displayed in the response footer. |
| `created_at` | `string` | Timestamp when the chunk was first created. |
| `updated_at` | `string` | Timestamp of the most recent content update. |

### 5.3. Deterministic Chunk IDs

Using deterministic `chunk_id` values (not random UUIDs) is essential for **idempotent upserts**:
- If the same section is re-scraped with identical content, the same `chunk_id` is generated and the upsert is a no-op in the vector DB.
- If the content changes, the same `chunk_id` is generated but with a different `content_hash` and embedding vector, so it overwrites the stale entry cleanly.
- This eliminates duplicate vectors for the same logical piece of data.

**ID Generation Logic:**
```python
def generate_chunk_id(scheme_slug: str, section_category: str, chunk_index: int) -> str:
    return f"{scheme_slug}__{section_category}__{chunk_index:03d}"

# Example:
# generate_chunk_id("hdfc-small-cap-fund-direct-growth", "exit_load", 1)
# => "hdfc-small-cap-fund-direct-growth__exit_load__001"
```

---

## 6. Stage 5 — Embedding Generation

Each cleaned, chunked, metadata-enriched text block is converted into a dense vector for similarity search.

### 6.1. Model Selection

| Parameter | Value | Rationale |
| :--- | :--- | :--- |
| **Model** | `BAAI/bge-small-en-v1.5` (Local) | State-of-the-art open-source model running locally, no API cost or network latency. |
| **Dimensions** | 384 | Compact vector space optimal for speed and storage on a small corpus. |
| **Max Input Tokens** | 512 tokens | Aligned with our maximum chunk size of 500 tokens. |
| **Cost** | $0.00 (Local Execution) | Zero cost per run, runs entirely on CPU/GPU locally. |

### 6.2. Embedding Input Construction

The embedding model receives the **full chunk text including the context header**:

```
Input to Embedding Model:

"[HDFC Mid-Cap Opportunities Fund – Direct Growth | Expense Ratio]
The expense ratio for HDFC Mid-Cap Opportunities Fund Direct Growth plan is 0.74%
as of May 2026. The Regular plan expense ratio is 1.47%."
```

The context header ensures that the vector encodes **both** the scheme identity and the metric type, improving retrieval precision for queries like:
- "expense ratio HDFC mid cap" → high cosine similarity
- "expense ratio HDFC small cap" → lower similarity (different scheme in header)

### 6.3. Batch Processing Strategy

To optimize API call efficiency and respect rate limits:

```python
from sentence_transformers import SentenceTransformer
from typing import List

BATCH_SIZE = 50

def embed_chunks(chunks: List[dict]) -> List[dict]:
    """Embeds chunks locally in batches and returns chunks with vectors attached."""
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    texts = [chunk["text"] for chunk in chunks]
    
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False
    )
    
    for chunk, vector in zip(chunks, embeddings.tolist()):
        chunk["vector"] = vector
        
    return chunks
```

### 6.4. Estimated Corpus Size

| Metric | Estimate |
| :--- | :--- |
| Number of Groww pages | 5 |
| Sections per page | ~10–12 |
| Avg chunks per section | ~1.3 (slightly higher due to 500 token limit) |
| **Total chunks (est.)** | **~75–85** |
| Avg tokens per chunk | ~300 |
| **Total tokens per full embed run** | **~25,000–28,000** |
| **Embedding API cost per run** | **$0.00 (Local)** |
| **Daily cost (365 days)** | **$0.00 / year** |

> This is an extremely small corpus. Embedding costs are negligible, making it viable to re-embed the entire corpus daily if needed (rather than implementing differential updates), though the content-hash-based change detection is still preferred for correctness.

---

## 7. Stage 6 — Vector DB Upsert & Indexing

The final stage persists the embedded chunks into Chroma Cloud for real-time retrieval.

### 7.1. Chroma Cloud Collection Configuration

```python
import chromadb

# Initialize Chroma Cloud Client
client = chromadb.CloudClient(
    tenant="ishitagupta0811",
    api_key="your-chroma-api-key",
    database="default_database"
)

# Get or create collection (one-time setup)
collection = client.get_or_create_collection(
    name="mutual_fund_chunks",
    metadata={"hnsw:space": "cosine"}  # Cosine similarity matching
)
```

### 7.2. Upsert Operation

Using the deterministic `chunk_id`, every upsert is idempotent:

```python
from typing import List

def upsert_chunks(collection, chunks: List[dict]):
    # Chroma expects lists for ids, embeddings, metadatas, and documents
    ids = [chunk["metadata"]["chunk_id"] for chunk in chunks]
    embeddings = [chunk["vector"] for chunk in chunks]
    metadatas = [chunk["metadata"] for chunk in chunks]
    documents = [chunk["text"] for chunk in chunks]
    
    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        metadatas=metadatas,
        documents=documents
    )
```

### 7.3. Collection Overview (Post-Indexing)

After a full scrape and embed run, the collection looks like:

```
Collection: mutual_fund_chunks
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 Vectors:        ~80 items
 Dimensions:     384
 Distance:       Cosine (hnsw:space)
 Metadata Fields: scheme_name, section_category, is_table
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

 Distribution by scheme_name:
 ├── HDFC Silver ETF FoF – Direct Growth        ~12 chunks
 ├── HDFC Mid-Cap Opportunities Fund – Direct    ~14 chunks
 ├── HDFC Equity Fund – Direct Growth            ~14 chunks
 ├── HDFC Defence Fund – Direct Growth           ~13 chunks
 └── HDFC Small Cap Fund – Direct Growth         ~12 chunks

 Distribution by section_category:
 ├── fund_overview        5 chunks  (1 per fund)
 ├── nav                  5 chunks
 ├── returns              5 chunks
 ├── expense_ratio        5 chunks
 ├── exit_load            5 chunks
 ├── minimum_investment   5 chunks
 ├── asset_allocation    10 chunks  (some have prose + table)
 ├── fund_manager         5 chunks
 ├── risk_rating          5 chunks
 ├── benchmark            5 chunks
 ├── tax_implications     5 chunks
 └── holdings             5 chunks  (table chunks)
```

### 7.4. Chroma Cloud Indexing Mechanics & Tuning

Chroma Cloud abstracts away index management by indexing all features automatically, but key parameters dictate search performance and graph architecture:

1. **Automatic Metadata Indexing**: Chroma Cloud generates search-optimized indexes for all values passed inside the `metadatas` payload list (e.g. `scheme_name`, `section_category`, `is_table`). Queries specifying a `where` clause utilize these indexes for pre-filtering candidate spaces with $O(1)$ lookup speed.
2. **HNSW Construction Tuning**: You can fine-tune the accuracy and retrieval latency trade-off during collection initialization by overriding default HNSW settings in the metadata payload:
   - `hnsw:space`: Set to `cosine` for cosine similarity matching of normalized embedding vectors.
   - `hnsw:construction_ef`: Controls accuracy vs. index building time on upserts (default is `100`, can be increased to `200` for high recall).
   - `hnsw:M`: The maximum number of connection links per node in the graph (default: `16`, can range from `8` to `64`).
   - `hnsw:search_ef`: The size of the dynamic candidate list checked during query execution (default: `10`, higher values improve recall at the cost of latency).
3. **Idempotence & Deduplication**: Vector storage is indexed on the primary unique `ids` list. Upserting a chunk with an already existing `point_id` results in an in-place update of both vector and metadata, preventing duplicate index entries.

### 7.5. Vector Index — Local Chroma (PersistentClient)

For environments where a hosted database is not utilized, the system uses a file-based storage using `chromadb.PersistentClient`.

#### 7.5.1. File Storage Structure
Both vectors and metadata live under a single directory on disk.
- **Path**: Configurable via `INGEST_CHROMA_DIR` (default: `data/chroma/`).
- **Initialization**:
  ```python
  import os
  import chromadb
  
  persist_dir = os.getenv("INGEST_CHROMA_DIR", "data/chroma/")
  os.makedirs(persist_dir, exist_ok=True)
  client = chromadb.PersistentClient(path=persist_dir)
  ```

#### 7.5.2. Collection Setup & Dimensions
- **Collection Name**: Configurable via `INGEST_CHROMA_COLLECTION` (e.g., `mf_faq_chunks`).
- **Properties**: Vectors are 384 dimensions matching `BAAI/bge-small-en-v1.5` embeddings, using Cosine similarity metric (`hnsw:space: cosine`).
  ```python
  collection = client.get_or_create_collection(
      name=os.getenv("INGEST_CHROMA_COLLECTION", "mf_faq_chunks"),
      metadata={"hnsw:space": "cosine"}
  )
  ```

#### 7.5.3. Registry / Operator Manifest
Upon completion of each indexing run, the pipeline writes a JSON manifest to the execution output folder:
```json
{
  "embedding_model_id": "BAAI/bge-small-en-v1.5",
  "run_id": "scrape-run-1781882584",
  "collection_name": "mf_faq_chunks",
  "chroma_persist_path": "data/chroma/",
  "chunk_count": 67,
  "updated_at": "2026-06-20T02:00:00Z",
  "indexed_at": "2026-06-20T02:05:00Z"
}
```
This enables deployment orchestration to know exactly which local data directory needs to be copied or mounted for the runtime query retriever.

---

## 8. End-to-End Walkthrough: From URL to Indexed Vector


```mermaid
flowchart TD
    classDef default fill:#1e1e2e,stroke:#cdd6f4,stroke-width:1px,color:#cdd6f4;
    classDef stage fill:#313244,stroke:#89b4fa,stroke-width:2px,color:#cdd6f4;
    classDef data fill:#313244,stroke:#a6e3a1,stroke-width:2px,color:#a6e3a1;

    URL["groww.in/mutual-funds/hdfc-defence-fund-direct-growth"] --> Scrape["Scraping Service extracts <br/> Exit Load section"]
    Scrape --> Raw["Raw: Exit Load - 1% for <br/> redemption within 1 year"]
    Raw --> Clean["Stage 1: Clean & Normalize <br/> Remove HTML, normalize ₹"]
    Clean --> Classify["Stage 2: Classify → exit_load"]
    Classify --> Chunk["Stage 3: ≤500 tokens → Single Chunk <br/> Prepend: [HDFC Defence Fund | Exit Load]"]
    Chunk --> Meta["Stage 4: Attach Metadata <br/> chunk_id, source_url, scheme_name, etc."]
    Meta --> Embed["Stage 5: bge-small-en-v1.5 <br/> → 384-dim vector"]
    Embed --> Store["Stage 6: Upsert to Chroma Cloud <br/> ID: hdfc-defence-fund__exit_load__001"]

    class Scrape,Clean,Classify,Chunk,Meta,Embed,Store stage;
    class URL,Raw data;
```

### Trace Example

| Stage | Input / Output |
| :--- | :--- |
| **URL** | `https://groww.in/mutual-funds/hdfc-defence-fund-direct-growth` |
| **Stage 1 Output** | `"Exit Load: If units are redeemed within 1 year from the date of allotment — 1% of applicable NAV. If redeemed after 1 year — Nil."` |
| **Stage 2 Output** | `section_category = "exit_load"` |
| **Stage 3 Output** | `"[HDFC Defence Fund – Direct Growth \| Exit Load]\nExit Load: If units are redeemed within 1 year from the date of allotment — 1% of applicable NAV. If redeemed after 1 year — Nil."` (142 tokens, single chunk) |
| **Stage 4 Output** | Metadata payload attached (see Section 5.1) |
| **Stage 5 Output** | `[0.0123, -0.0456, 0.0789, ...]` (384 floats) |
| **Stage 6 Output** | Upserted to Chroma Cloud as item ID `hdfc-defence-fund-direct-growth__exit_load__001` |

---

## 9. Error Handling & Edge Cases

| Scenario | Handling |
| :--- | :--- |
| Section text is empty after cleaning | Skip chunk creation. Log warning: `"Empty section after cleaning: {scheme} / {section}"`. |
| Section has < 50 tokens | Merge with the next section of the same scheme. If it's the last section, keep it as-is with a `"short_chunk": true` metadata flag. |
| Table has no headers | Infer headers from column content or use generic `Col 1, Col 2, ...` headers. Log for manual review. |
| Embedding error (local execution failure) | Retry with exponential backoff. If local inference fails repeatedly, skip block and log error. Already-embedded chunks from this run are NOT rolled back. |
| Chroma upsert fails | Retry up to 3 times. On persistent failure, write the failed chunks to a local JSON fallback file for manual re-ingestion. |
| Duplicate section scraped (e.g., Groww page shows same data twice) | Deterministic `chunk_id` ensures the duplicate overwrites the original — no extra vectors created. |
| A scheme page adds a completely new section type | The section classifier falls back to `"general_info"`. The chunk is still indexed and retrievable; the team should update the taxonomy periodically. |

---

## 10. Technology Summary

| Component | Library / Tool | Version / Notes |
| :--- | :--- | :--- |
| Tokenizer | HuggingFace `AutoTokenizer` | Pretrained `BAAI/bge-small-en-v1.5` tokenizer with `tiktoken` fallback. |
| Embedding Model | `BAAI/bge-small-en-v1.5` | 384 dimensions, runs locally via `sentence-transformers`. |
| Vector DB | `Chroma` (via `chromadb`) | Chroma Cloud (trychroma.com) or local client. Payload indexing is automatic. |
| Chunking | Custom Python module | Section-aware + recursive fallback. Uses model tokenizer for token counting. |
| Table Parser | `BeautifulSoup4` or custom HTML-to-Markdown converter | Converts `<table>` elements to Markdown pipe syntax. |
| Hashing | `hashlib` (SHA-256) | For content deduplication and change detection. |
