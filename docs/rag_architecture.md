# RAG Architecture: Mutual Fund FAQ Assistant (Facts-Only Q&A)

This document outlines the detailed Retrieval-Augmented Generation (RAG) architecture for the Mutual Fund FAQ Assistant. The system is designed to provide objective, verifiable, facts-only responses to user queries about mutual fund schemes, strictly avoiding investment advice, opinions, or speculative comparisons.

---

## 1. Architectural Overview & Data Flow

The assistant operates on a secure, restricted retrieval loop. It processes incoming user queries, filters out potential PII and advisory intent, retrieves relevant context from a curated corpus of official mutual fund documents, synthesizes a concise response adhering to strict formatting guidelines, and validates the output before presentation.

### System Architecture Diagram

```mermaid
flowchart TD
    %% Styling
    classDef default fill:#1e1e2e,stroke:#cdd6f4,stroke-width:1px,color:#cdd6f4;
    classDef process fill:#313244,stroke:#89b4fa,stroke-width:2px,color:#cdd6f4;
    classDef storage fill:#181825,stroke:#f38ba8,stroke-width:2px,color:#cdd6f4;
    classDef guardrail fill:#313244,stroke:#f9e2af,stroke-width:2px,color:#f9e2af;
    
    %% Scheduler
    Scheduler["GitHub Actions <br/> Cron — 9:15 AM IST Daily"] --> ScrapeService

    %% Ingestion Pipeline
    subgraph Ingestion_Pipeline ["Scraping Service & Vectorization Pipeline"]
        ScrapeService[Scraping Service Orchestrator] --> URLLoop["URL Iterator <br/> 5 HDFC Fund URLs"]
        URLLoop --> Scraper[Web Scraper <br/> Playwright Headless Browser]
        Scraper --> HTMLParser[HTML Content Extractor <br/> Structured Section Parser]
        HTMLParser --> ChangeDetector{Content Changed?}
        ChangeDetector -- "Yes" --> Chunker[Metadata-Enriched Chunker]
        ChangeDetector -- "No / Unchanged" --> SkipLog[Skip & Log]
        Chunker --> Embedder[Embedding Generator <br/> bge-small-en-v1.5]
        Embedder --> VectorDB[(Vector DB: Chroma Cloud)]
    end
    
    %% Query & Execution Pipeline
    subgraph Execution_Pipeline ["Query & Execution Pipeline"]
        UserQuery([User Input Query]) --> PIIFilter[PII Redaction Guardrail]
        PIIFilter --> Classifier{Query Classifier}
        
        %% Refusal Path
        Classifier -- "Advisory / Recommendation / Performance Compare" --> RefusalModule[Refusal & Education Generator]
        RefusalModule --> RefusalResponse[Polite Refusal Response <br/> + AMFI/SEBI Link]
        
        %% Factual Path
        Classifier -- "Factual Query" --> QueryRewriter[Query Coreference Rewriter]
        QueryRewriter --> Retriever[Hybrid Retriever]
        
        VectorDB --> Retriever
        Retriever --> Reranker[Cross-Encoder Reranker]
        Reranker --> PromptBuilder[Prompt Orchestrator]
        
        PromptBuilder --> LLM[Factual Synthesis LLM]
        LLM --> OutGuard[Post-Generation Output Guardrail]
        
        OutGuard -- "Valid (<=3 Sentences, Fact-based)" --> FinalOutput([Final Response to User])
        OutGuard -- "Failed Validation" --> Fallback[Fallback: Refuse & Point to Factsheet]
    end
    
    %% Application Storage
    subgraph Storage_Layer ["Session & Auditing Layer"]
        SessionDB[(Session Store: SQLite / Redis)] <--> QueryRewriter
        SessionDB <--> FinalOutput
    end

    class Scheduler guardrail;
    class ScrapeService,URLLoop,Scraper,HTMLParser,ChangeDetector,Chunker,Embedder,SkipLog,PIIFilter,Classifier,QueryRewriter,Retriever,Reranker,PromptBuilder,LLM,RefusalModule,OutGuard,Fallback process;
    class VectorDB,SessionDB storage;
    class PIIFilter,Classifier,OutGuard guardrail;
```

---

## 2. Ingestion & Document Processing Pipeline

The ingestion pipeline runs as an offline or periodically scheduled batch job to sync the vector database with the latest content from the Groww scheme pages. **No PDFs are used in this implementation.** All data is sourced exclusively by scraping the structured HTML content of the Groww mutual fund scheme pages.

### 2.1. Corpus Scope & Selection
For the initial implementation, the corpus will target:
*   **Selected AMC:** HDFC Mutual Fund (via Groww as the product context).
*   **Schemes (5 funds, category-diverse):**

| # | Scheme Name | Category | Source URL |
| :--- | :--- | :--- | :--- |
| 1 | HDFC Silver ETF Fund of Funds – Direct Growth | Commodity / FoF | [Groww Link](https://groww.in/mutual-funds/hdfc-silver-etf-fof-direct-growth) |
| 2 | HDFC Mid-Cap Opportunities Fund – Direct Growth | Mid Cap | [Groww Link](https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth) |
| 3 | HDFC Equity Fund – Direct Growth | Multi Cap / Flexi Cap | [Groww Link](https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth) |
| 4 | HDFC Defence Fund – Direct Growth | Thematic / Sectoral | [Groww Link](https://groww.in/mutual-funds/hdfc-defence-fund-direct-growth) |
| 5 | HDFC Small Cap Fund – Direct Growth | Small Cap | [Groww Link](https://groww.in/mutual-funds/hdfc-small-cap-fund-direct-growth) |

*   **Data Source:** These 5 Groww URLs serve as the **entire corpus**. Each page contains structured sections covering NAV, expense ratio, exit load, minimum investment, fund manager details, asset allocation, risk rating, benchmark, and more.

### 2.2. Scraping Service — Design & Workflow

Since no PDFs are provided, a dedicated **Scraping Service** is responsible for fetching, parsing, and vectorizing data from the 5 Groww scheme URLs. The service is invoked by the daily scheduler (see Section 2.4) and can also be triggered manually via an API endpoint.

#### 2.2.1. Scraping Service Flow

```mermaid
flowchart TD
    classDef default fill:#1e1e2e,stroke:#cdd6f4,stroke-width:1px,color:#cdd6f4;
    classDef step fill:#313244,stroke:#89b4fa,stroke-width:2px,color:#cdd6f4;
    classDef decision fill:#313244,stroke:#f9e2af,stroke-width:2px,color:#f9e2af;
    classDef success fill:#313244,stroke:#a6e3a1,stroke-width:2px,color:#a6e3a1;
    classDef error fill:#313244,stroke:#f38ba8,stroke-width:2px,color:#f38ba8;

    Start([Scraping Service Triggered]) --> LoadURLs[Load URL Registry <br/> 5 Groww URLs]
    LoadURLs --> ForEach["For Each URL"]
    ForEach --> Launch[Launch Playwright <br/> Headless Browser]
    Launch --> Navigate[Navigate to Groww Fund Page]
    Navigate --> WaitRender[Wait for JS Rendering <br/> networkidle]
    WaitRender --> Extract[Extract Sections <br/> NAV, Expense Ratio, Exit Load, <br/> SIP, Asset Alloc, Fund Manager, etc.]
    Extract --> HashCheck{"Compare Content Hash <br/> vs Stored Hash"}
    HashCheck -- "Content Changed" --> Chunk[Section-Aware Chunking]
    HashCheck -- "No Change" --> SkipURL[Skip URL & Log]
    Chunk --> Embed[Generate Embeddings]
    Embed --> Upsert[Upsert to Vector DB <br/> with Metadata]
    Upsert --> LogSuccess[Log: URL Scraped Successfully]
    SkipURL --> NextURL{More URLs?}
    LogSuccess --> NextURL
    NextURL -- "Yes" --> ForEach
    NextURL -- "No" --> Report([Generate Scrape Report])

    Navigate -.-> |Timeout / HTTP Error| Retry{"Retry <= 3?"}
    Retry -- "Yes" --> Navigate
    Retry -- "No" --> LogFail[Log Error & Alert]
    LogFail --> NextURL

    class Launch,Navigate,WaitRender,Extract,Chunk,Embed,Upsert,LoadURLs,ForEach step;
    class HashCheck,NextURL,Retry decision;
    class LogSuccess,Report success;
    class SkipURL,LogFail error;
```

#### 2.2.2. Per-URL Processing Steps
For each of the 5 URLs, the scraping service performs:

| Step | Action | Details |
| :--- | :--- | :--- |
| 1 | **Launch headless browser** | Playwright (Chromium) — required because Groww renders fund data via JavaScript/React. |
| 2 | **Navigate & wait** | Navigate to the URL, wait for `networkidle` event to ensure all dynamic content is loaded. |
| 3 | **Section extraction** | Parse DOM to extract well-defined sections (see target sections below). |
| 4 | **Content hash comparison** | Compute SHA-256 hash of the extracted text. Compare against the previously stored hash for this URL. |
| 5 | **Conditional re-embed** | If hash differs → chunk, embed, upsert. If hash matches → skip (no wasted API calls). |
| 6 | **Status logging** | Record success/failure/skip per URL into the `scrape_runs` log table. |

#### 2.2.3. Target Extraction Sections
Each Groww fund page is organized into well-defined sections. The scraper extracts content **section-by-section**, preserving the logical grouping:
*   Fund overview / NAV
*   Returns (1Y, 3Y, 5Y – *stored for display only, not for advice*)
*   Fund details (expense ratio, exit load, minimum SIP/lumpsum, lock-in period)
*   Asset allocation breakdown (equity, debt, cash percentages)
*   Fund manager information
*   Riskometer / risk classification
*   Benchmark index
*   Tax implications

#### 2.2.4. Output Format
Each extracted section is stored as a clean text block. Tabular data (e.g., asset allocation, return tables) is converted to Markdown table format (`| Col 1 | Col 2 |`) to preserve structure during embedding.

#### 2.2.5. Error Handling & Retries
*   **Retry Policy:** Each URL is retried up to **3 times** on navigation timeout, HTTP 5xx errors, or Playwright crashes, with exponential backoff (2s → 4s → 8s).
*   **Partial Failure Tolerance:** If a URL fails after all retries, the service logs the failure and **continues to the next URL**. The previously stored chunks for the failed URL remain in the vector DB (stale but available).
*   **Alerting:** On any URL failure, an alert is dispatched (console log, or optionally webhook/email) so the team can investigate Groww page structure changes.

### 2.3. Chunking Strategy
*   **Chunking Algorithm:** Section-Aware Chunking (preferred over blind recursive splitting). Each extracted section from a Groww page becomes a natural chunk boundary. If a section exceeds 500 tokens, apply recursive character splitting within the section.
*   **Chunk Size:** Target: ~200–500 tokens per chunk.
*   **Metadata Enrichment:** Every chunk **must** be stored with the following metadata keys:
    ```json
    {
      "source_url": "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
      "doc_type": "groww_scheme_page",
      "amc": "HDFC Mutual Fund",
      "scheme_name": "HDFC Mid-Cap Opportunities Fund – Direct Growth",
      "last_scraped_date": "2026-06-13",
      "section_category": "Exit Load",
      "is_table": false
    }
    ```
    *Note: The `scheme_name` metadata allows strict filtering to prevent mixing information across schemes. The `last_scraped_date` is used for the "Last updated from sources" footer in responses.*

### 2.4. Daily Scheduler & Orchestration — GitHub Actions

The scraping service is triggered automatically by a **GitHub Actions scheduled workflow** and can also be invoked on-demand via `workflow_dispatch`.

#### 2.4.1. Schedule Configuration

| Parameter | Value |
| :--- | :--- |
| **Trigger Time** | **9:15 AM IST** (03:45 UTC) — daily |
| **Scheduler** | GitHub Actions (`schedule` event with cron) |
| **Cron Expression** | `45 3 * * *` (UTC, equivalent to 9:15 AM IST) |
| **Manual Trigger** | `workflow_dispatch` — allows on-demand runs from GitHub UI or API |
| **Rationale for 9:15 AM** | NAV data for mutual funds is typically updated by AMCs after market close (3:30 PM IST) the previous day. By 9:15 AM the next morning, the Groww pages reflect the latest NAV and fund data before market hours begin. |

#### 2.4.2. GitHub Actions Workflow

**File:** `.github/workflows/daily-scraper.yml`

```yaml
name: Daily Groww Fund Page Scraper

on:
  # Scheduled trigger — 9:15 AM IST = 03:45 UTC
  schedule:
    - cron: "45 3 * * *"

  # Manual trigger — run from GitHub Actions UI or via API
  workflow_dispatch:
    inputs:
      urls:
        description: "Comma-separated URLs to scrape (or 'all' for all 5)"
        required: false
        default: "all"

env:
  OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
  CHROMA_API_KEY: ${{ secrets.CHROMA_API_KEY }}
  CHROMA_TENANT: ${{ secrets.CHROMA_TENANT }}
  CHROMA_DATABASE: ${{ secrets.CHROMA_DATABASE }}

jobs:
  scrape-and-embed:
    name: Scrape Groww Pages & Update Vector DB
    runs-on: ubuntu-latest
    timeout-minutes: 15

    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"
          cache: "pip"

      - name: Install dependencies
        run: pip install -r requirements.txt

      - name: Install Playwright browsers
        run: playwright install chromium --with-deps

      - name: Run scraping service
        run: |
          python -m scripts.run_scraper \
            --urls "${{ github.event.inputs.urls || 'all' }}" \
            --log-level INFO

      - name: Upload scrape report artifact
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: scrape-report-${{ github.run_id }}
          path: reports/scrape_report_*.json
          retention-days: 30

      - name: Post failure notification
        if: failure()
        run: |
          echo "::error::Scraping workflow failed. Check logs for details."
          # Optionally: send webhook/Slack/email notification here
```

#### 2.4.3. Workflow Architecture Diagram

```mermaid
flowchart LR
    classDef default fill:#1e1e2e,stroke:#cdd6f4,stroke-width:1px,color:#cdd6f4;
    classDef trigger fill:#313244,stroke:#f9e2af,stroke-width:2px,color:#f9e2af;
    classDef step fill:#313244,stroke:#89b4fa,stroke-width:2px,color:#cdd6f4;
    classDef output fill:#313244,stroke:#a6e3a1,stroke-width:2px,color:#a6e3a1;

    Cron["schedule: cron 45 3 * * *"] --> Job
    Manual["workflow_dispatch <br/> (Manual / API)"] --> Job

    subgraph Job ["GitHub Actions Runner (ubuntu-latest)"]
        Checkout[Checkout Repo] --> SetupPy[Setup Python 3.11]
        SetupPy --> InstallDeps[pip install -r requirements.txt]
        InstallDeps --> InstallPW[playwright install chromium]
        InstallPW --> RunScraper["python -m scripts.run_scraper <br/> --urls all"]
        RunScraper --> UploadReport[Upload Scrape Report Artifact]
    end

    RunScraper --> VectorDB[(Chroma Cloud)]
    UploadReport --> Artifacts[(GitHub Artifacts <br/> 30-day retention)]

    class Cron,Manual trigger;
    class Checkout,SetupPy,InstallDeps,InstallPW,RunScraper step;
    class UploadReport,VectorDB,Artifacts output;
```

#### 2.4.4. Required GitHub Secrets

The following secrets must be configured in the repository's **Settings → Secrets and variables → Actions**:

| Secret Name | Purpose |
| :--- | :--- |
| `OPENAI_API_KEY` | API key for LLM generation (only required if utilizing OpenAI GPT models). |
| `CHROMA_API_KEY` | Chroma Cloud API key (sourced from https://www.trychroma.com/ishitagupta0811/~/apikeys). |
| `CHROMA_TENANT` | Chroma tenant ID (`ishitagupta0811`). |
| `CHROMA_DATABASE` | Chroma database name (e.g., `default_database`). |

#### 2.4.5. Scrape Run Logging & Reports
Every scraping run (scheduled or manual) generates a JSON report artifact stored in GitHub Actions for 30 days:

```json
{
  "run_id": "gh-action-9876543210",
  "trigger_type": "scheduled",
  "started_at": "2026-06-13T03:45:02Z",
  "completed_at": "2026-06-13T03:47:18Z",
  "status": "success",
  "total_urls": 5,
  "urls_updated": 3,
  "urls_skipped": 2,
  "urls_failed": 0,
  "chunks_upserted": 38,
  "error_details": null
}
```

Historical run logs are also available natively in the **GitHub Actions → Workflow runs** tab, providing built-in audit trails without needing a separate database table.

#### 2.4.6. Manual Trigger Options
The workflow can be triggered manually in two ways:

1.  **GitHub UI:** Navigate to **Actions → Daily Groww Fund Page Scraper → Run workflow**, optionally specifying individual URLs.
2.  **GitHub API (programmatic):**
    ```bash
    curl -X POST \
      -H "Authorization: Bearer $GITHUB_TOKEN" \
      -H "Accept: application/vnd.github+json" \
      https://api.github.com/repos/{owner}/{repo}/actions/workflows/daily-scraper.yml/dispatches \
      -d '{"ref": "main", "inputs": {"urls": "all"}}'
    ```

#### 2.4.5. Freshness Guarantee
*   **Metadata Update:** On each successful re-scrape, the `last_scraped_date` field in all affected chunk metadata is updated to the current date.
*   **Response Footer:** The assistant's response footer (`"Last updated from sources: <date>"`) always reflects the `last_scraped_date` from the retrieved chunk, giving users transparency into data freshness.

### 2.5. Vector Database & Indexing Strategy (Chroma Cloud)

The scrapers and chunkers serialize chunks directly into Chroma Cloud:

1. **Similarity Indexing (HNSW)**: The vector similarity space is indexed using the Hierarchical Navigable Small World (HNSW) algorithm. It is configured for Cosine distance in the collection parameters: `metadata={"hnsw:space": "cosine"}`.
2. **HNSW Custom Tuning**: Chroma Cloud collection creation can optionally be customized via HNSW metadata:
   - `"hnsw:construction_ef"`: controls indexing accuracy vs build time (default: 100).
   - `"hnsw:M"`: maximum outgoing links per node in HNSW graph (default: 16).
   - `"hnsw:search_ef"`: controls query time accuracy (default: 10).
3. **Automatic Metadata Indexing**: Chroma Cloud automatically builds indices on all metadata keys (e.g., `scheme_name`, `scheme_slug`, `section_category`, `is_table`). This enables high-performance metadata pre-filtering without manual index schema declarations.
4. **Deduplication ID Index**: Upserts target deterministic primary IDs: `{scheme_slug}__{section_category}__{chunk_index:03d}`. Chroma Cloud uses this ID as the index key to prevent duplicates and handle incremental updates idempotently.

### 2.6. Phase 4.3: Vector Index — Local Chroma (PersistentClient)

For deployment environments where a hosted vector database is not utilized, the system supports local execution using `chromadb.PersistentClient`. Both vectors and metadata live under a single directory on disk, ensuring local indexing runs match query-time retrieval structures.

#### 2.6.1. Client & Directory Path
- **Configuration**: The vector database path is stored in `data/chroma/` by default and is configurable via `INGEST_CHROMA_DIR` environment variables.
- **Initialization**: A `chromadb.PersistentClient(path=INGEST_CHROMA_DIR)` is initialized, which creates the database folder structure automatically if it is missing. This pattern is consistent across local developers' machines and CI workflows.

#### 2.6.2. Collection Setup & Dimensions
- **Collection Name**: Configurable via `INGEST_CHROMA_COLLECTION` (e.g. `mf_faq_chunks`, `mf_faq_dev`).
- **Configuration**: Fetched or initialized via `get_or_create_collection`.
- **Properties**: Vectors are 384 dimensions matching `BAAI/bge-small-en-v1.5` embeddings, using Cosine similarity metric.

#### 2.6.3. Metadata and Record Schema
Every index entry is structured as follows:
- **`id`**: Unique deterministic chunk ID (`{scheme_slug}__{section_category}__{chunk_index:03d}`) enabling idempotent updates.
- **`embedding`**: Dense float vector of length 384.
- **`document`**: Raw chunk text content.
- **`metadata`**: Flat key-value parameters:
  - `source_url`: Scraping origin link.
  - `scheme_id` / `scheme_slug`: Slug of the mutual fund.
  - `scheme_name`: Full fund scheme name.
  - `amc`: Asset management company (always `HDFC Mutual Fund`).
  - `source_type`: Corpus type (`groww_scheme_page`).
  - `fetched_at` / `last_scraped_date`: ISO scrape date.
  - `chunk_index`: Sequence position.
  - `is_table`: Boolean.
  - `run_id`: Unique ingestion run identifier.

#### 2.6.4. Ingestion, Deletion & Purging
- **Upsert Strategy**: Runs on daily scraper schedules. Changed or new items are upserted. To optimize execution, sections with matching `content_hash` vs. the existing index are skipped (no embedding calculation or write).
- **Stale Data Deletion**: If a scheme is removed from the URLs registry, `collection.delete(where={"scheme_slug": scheme_slug})` is called to clean all entries matching that scheme.
- **Operator Manifest**: On each run, a JSON manifest is written: `embedding_model_id`, `run_id`, `collection_name`, `chroma_persist_path`, `chunk_count`, `updated_at`, `indexed_at` so deployments know which directory files to copy/mount.

#### 2.6.5. CI Pipeline Integration
- After page scraping and chunking stages complete in GitHub Actions, the runner executes the vector indexing phase locally.
- The GHA runner creates the persistent database under `data/chroma/` and uploads it (and the chunked outputs) as workflow artifacts.
- Target production nodes mount or sync this persistent directory for local queries.

---

## 3. Query Processing & Multi-Stage Guardrails

To prevent hallucination, advisory leaks, and privacy issues, the query is passed through multiple validation layers.

```
       [User Input Query]
               │
               ▼
   ┌──────────────────────┐
   │ PII Redaction Filter │  Redacts PAN, Aadhaar, Account Numbers, Emails
   └──────────────────────┘
               │
               ▼
   ┌──────────────────────┐
   │   Query Classifier   │  Classifies Query Intent
   └──────────┬───────────┘
              │
              ├──────► Advisory / Out-of-Scope ────► [Polite Refusal Module]
              │
              └──────► Factual / Objective ────────► [Retrieval Pipeline]
```

### 3.1. PII Redaction Filter
Prior to any vector search or LLM processing, queries are scrubbed of Personally Identifiable Information (PII) using regex and named entity recognition:
*   **Redacted Fields:** PAN card details, Aadhaar numbers, bank account numbers, phone numbers, email addresses, and OTPs.
*   **Implementation:** Lightweight regex pre-processor combined with `Microsoft Presidio Analyzer` running locally.

### 3.2. Query Intent Classifier
We use a small, high-accuracy classification prompt (or a lightweight sentence-transformer classifier) to categorize the query into one of three buckets:
1.  `factual_query`: e.g., "What is the exit load of HDFC Mid-Cap Opportunities Fund?" -> **Proceed to retrieval.**
2.  `advisory_query`: e.g., "Should I invest in HDFC Defence Fund?" or "Which fund gives the best return?" -> **Redirect to Refusal Module.**
3.  `out_of_scope`: e.g., general conversation, non-mutual fund queries. -> **Polite refusal with guide rails.**

---

## 4. Hybrid Retrieval & Reranking Strategy

Financial metric retrieval requires high precision. A semantic match might fetch details of the wrong fund if the query is structurally similar, so semantic similarity is combined with hard metadata filtering.

### 4.1. Metadata Extraction & Filtering
*   **Entity Extraction:** Extract the target mutual fund scheme (e.g., "HDFC Mid-Cap") from the user's query using a fast named entity recognition (NER) or utility LLM call.
*   **Strict Pre-filtering:** If a specific scheme is identified, apply a metadata filter (`metadata.scheme_name == "HDFC Mid-Cap Opportunities Fund – Direct Growth"`) in the vector database query. This guarantees that chunks from other funds are never retrieved, eliminating cross-contamination.

### 4.2. Hybrid Search (Dense + Sparse)
To capture both exact terms (like "ELSS", "exit load") and semantic intent:
1.  **Dense Retrieval:** Cosine similarity search using `text-embedding-3-small` (1536-dimensional).
2.  **Sparse Retrieval (BM25):** Full-text search on the document text.
3.  **Reciprocal Rank Fusion (RRF):** Combine the ranked lists from Dense and Sparse searches.

### 4.3. Cross-Encoder Reranking
*   Pass the top 10 candidates from RRF through a reranker (e.g., `cohere-rerank-v3` or a local `bge-reranker-large`).
*   Select the top 3 high-confidence chunks to pass as context to the LLM.

---

## 5. Synthesis, Response Formatting & Post-Guardrails

Once the top 3 chunks are selected, they are formatted into a prompt constraints-heavy context.

### 5.1. Context Assembly Prompt Template
```
You are a facts-only Mutual Fund FAQ Assistant. Your role is to answer factual questions strictly based on the provided context.

CONSTRAINTS:
1. Base your answer ONLY on the provided Context. Do not use outside knowledge.
2. If the answer cannot be verified from the context, refuse politely by stating: "I'm sorry, but I couldn't find that factual information in the official documents."
3. Your answer must not exceed 3 sentences. Be concise and objective.
4. You must never provide investment advice, recommendations, opinions, or performance projections.
5. Provide exactly ONE citation link using the 'source_url' from the context metadata. Use the format: "[Source Name](url)"
6. Always end your response with a footer containing the source's update date using the format: "Last updated from sources: YYYY-MM-DD"

Context:
---
[Chunk 1] Source URL: {url_1}, Date: {date_1}
Text: {text_1}
---
[Chunk 2] Source URL: {url_2}, Date: {date_2}
Text: {text_2}

Query: {user_query}
Answer:
```

### 5.2. Post-Generation Output Guardrails
Before returning the response to the user, the application backend executes the following programmatic checks:
*   **Sentence Count Check:** Split the generated response and ensure it has $\le 3$ sentences (excluding the footer).
*   **PII Check:** Scan the output for any leaked PII.
*   **Factuality Evaluation (Self-Check):** Compare generated answer statements against the raw retrieved chunks using a small local model to ensure high entailment score (no hallucination).
*   **Citation Validation:** Verify that the generated URL matches one of the 5 known Groww source URLs present in the retrieved chunks' metadata. If it doesn't, fallback to displaying the corresponding Groww scheme page URL.

### 5.3. Refusal Scenarios
When the query is classified as an `advisory_query` or if the factuality evaluation fails, the system executes a pre-configured template response:

> "I can only assist with factual and objective questions about mutual fund scheme specifications, load structures, and download guides. I am strictly prohibited from offering investment recommendations, comparisons, or financial advice. For official guidelines, please visit [AMFI Investor Education](https://www.amfiindia.com/investor-corner) or the [SEBI Investor FAQ](https://www.sebi.gov.in/sebi_data/faqfiles/faq_ir.html)."

---

## 6. Multi-Thread / Conversation Management

To support multiple chat threads, we store conversations in a relational schema (SQLite or PostgreSQL) rather than retaining them in memory.

### 6.1. Thread Schema Design
```
    ┌────────────────┐         ┌────────────────────────┐
    │     Threads    │         │        Messages        │
    ├────────────────┤         ├────────────────────────┤
    │ PK  thread_id  │◄────────┤ FK  thread_id          │
    │     user_id    │         │ PK  message_id         │
    │     created_at │         │     role (user/asst)   │
    │                │         │     content            │
    └────────────────┘         │     citations (array)  │
                               │     timestamp          │
                               └────────────────────────┘
```

### 6.2. Conversational Context Resolution
Sending the entire raw history of a multi-turn chat to the RAG pipeline leads to context drift and cross-scheme mixing.
*   **Solution:** Query Condensation.
*   For turn $t > 1$, a lightweight model takes the current query $Q_t$ and the last two turns of history ($H_{t-1}, H_{t-2}$) to synthesize a standalone, context-independent search query $Q'_{t}$.
*   *Example:*
    *   User: "What is the exit load of HDFC Small Cap Fund?" -> Assistant: "... 1% if redeemed within 1 year ..."
    *   User: "And what is the minimum SIP?" -> Rewritten Query: "What is the minimum SIP amount for HDFC Small Cap Fund – Direct Growth?"
*   The rewritten query is then used for the vector search and metadata retrieval, ensuring continuity without context pollution.

---

## 7. Recommended Technology Stack

| Component | Technology / Library | Rationale |
| :--- | :--- | :--- |
| **Frontend UI** | HTML5 / CSS / Vanilla JS (with optional TailwindCSS) | Minimalist chat window, lightweight, high performance, mobile responsive. |
| **Backend API** | FastAPI (Python) | High-speed, native async support, autogenerated OpenAPI docs. |
| **Web Scraping** | `Playwright` (Chromium headless) | Required for JS-rendered Groww pages; reliable full-page rendering. |
| **Scheduler** | GitHub Actions (`schedule` + `workflow_dispatch`) | Serverless cron — no infra to manage; runs at 9:15 AM IST daily; manual trigger via UI/API. |
| **Vector DB** | Chroma Cloud (trychroma.com) | Official managed Chroma Cloud database service for high-availability vector indexing and automatic metadata filtering. |
| **Embeddings** | `bge-small-en-v1.5` (BAAI) | Free, runs locally via sentence-transformers, 384 dimensions. |
| **LLM (Orchestrator)**| `gemini-1.5-flash` or `gpt-4o-mini` | Low latency, low cost, excellent instruction-following capabilities. |
| **PII Redaction** | `Microsoft Presidio` + Custom Regex | Industry-standard local PII detection. |
| **Evaluation** | `ragas` or `TruLens` | Framework for checking retrieval precision (Context Precision, Faithfulness). |

---

## 8. Evaluation & Verification Strategy

To verify facts-only compliance, a suite of evaluation tests will run on a synthetic dataset of ~100 queries:
1.  **Faithfulness Metric:** Measures whether the LLM answer is derived strictly from the retrieved context. (Goal: 1.0)
2.  **Answer Relevance:** Evaluates if the output matches the user's question. (Goal: >0.85)
3.  **Advisory Leak Rate:** Evaluates how many advisory queries are successfully refused. (Goal: 100% refusal on advisory dataset)
4.  **Citations Coverage:** Verifies that 100% of non-refusal outputs have exactly one valid source link.
